"""Training script for JEPA Dots 2 on SO-101 (RTX A4000 cached-feature mode).

Follows §3.4 / §9.1 of JEPA Dots 2:
- Frozen V-JEPA 2.1 features (pre-cached BF16) + Frozen JEPA-WAM Projector & Qwen2.5-0.5B
- Trainable Qwen rank-32 LoRA (LR 2e-5) + Dots 2 downstream (LR 1e-4)
- AdamW, linear warmup + cosine decay, grad norm clip 1.0, BF16 autocast
- L = L_pred + L_flow + 0.04 * L_sub (+ 0.10 * L_region when enabled)
- Fixed validation loss + 8-step Euler action MAE (radians) for checkpoint selection
"""

import argparse
import json
import math
import os
import random
import sys
import time
import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.cached_dataset import CachedDots2Dataset
from data.lerobot_v21_dataset import NormStats
from losses.joint_loss import Dots2JointLoss
from models.backbones import WAMQwenLoRABackbone
from models.dots2 import Dots2Downstream


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ChunkedEpisodeSampler(Sampler[int]):
    """Splits episodes into num_chunks shuffled subsets so each chunk fits 100% in RAM cache (prevents OOM & disk thrash)."""

    def __init__(self, dataset: CachedDots2Dataset, num_chunks: int = 2, seed: int = 7):
        self.dataset = dataset
        self.num_chunks = num_chunks
        self.seed = seed
        self.epoch = 0
        self.ep_to_windows: dict[int, list[int]] = {}
        for wi, (ep, _) in enumerate(dataset.windows):
            self.ep_to_windows.setdefault(int(ep), []).append(wi)
        self.eps = sorted(self.ep_to_windows.keys())

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        eps_shuf = list(self.eps)
        rng.shuffle(eps_shuf)
        chunks = [eps_shuf[i :: self.num_chunks] for i in range(self.num_chunks)]
        order: list[int] = []
        for ep_chunk in chunks:
            wins = []
            for ep in ep_chunk:
                wins.extend(self.ep_to_windows[ep])
            rng.shuffle(wins)
            order.extend(wins)
        return iter(order)

    def __len__(self) -> int:
        return len(self.dataset)


def collate_cached(items: list[dict]) -> dict:
    return {
        "b17_prev": torch.stack([x["b17_prev"] for x in items]),
        "b23_prev": torch.stack([x["b23_prev"] for x in items]),
        "b17_cur": torch.stack([x["b17_cur"] for x in items]),
        "b23_cur": torch.stack([x["b23_cur"] for x in items]),
        "b17_fut": torch.stack([x["b17_fut"] for x in items]),
        "b23_fut": torch.stack([x["b23_fut"] for x in items]),
        "state_prev": torch.stack([x["state_prev"] for x in items]),
        "state_cur": torch.stack([x["state_cur"] for x in items]),
        "actions_8": torch.stack([x["actions_8"] for x in items]),
        "clean_actions_2": torch.stack([x["clean_actions_2"] for x in items]),
        "region_mask": torch.stack([x["region_mask"] for x in items]),
        "region_valid": torch.stack([x["region_valid"] for x in items]),
        "instructions": [x["instruction"] for x in items],
    }


def save_checkpoint(
    path: str,
    vlm: WAMQwenLoRABackbone,
    downstream: Dots2Downstream,
    optimizer: torch.optim.Optimizer,
    scheduler,
    update_step: int,
    best_val_flow: float,
    args_dict: dict,
    norm_stats: NormStats,
):
    lora_sd = {k: v.cpu() for k, v in vlm.named_parameters() if v.requires_grad}
    torch.save(
        {
            "update_step": update_step,
            "best_val_flow": best_val_flow,
            "lora_state_dict": lora_sd,
            "downstream_state_dict": {k: v.cpu() for k, v in downstream.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "args": args_dict,
            "norm_stats": norm_stats.to_dict(),
        },
        path,
    )


@torch.no_grad()
def evaluate(
    vlm: WAMQwenLoRABackbone,
    downstream: Dots2Downstream,
    loss_fn: Dots2JointLoss,
    val_loader: DataLoader,
    norm_stats: NormStats,
    device: torch.device,
    seed: int = 1234,
) -> dict[str, float]:
    vlm.eval()
    downstream.eval()

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    sums = {
        "loss_total": 0.0,
        "loss_pred": 0.0,
        "loss_flow": 0.0,
        "loss_sub": 0.0,
        "loss_var": 0.0,
        "z_std": 0.0,
        "z_cos_sim": 0.0,
        "attn_entropy": 0.0,
    }
    n_batches = 0
    mae_rad_list = []

    for batch in val_loader:
        b17_prev = batch["b17_prev"].to(device, dtype=torch.bfloat16, non_blocking=True)
        b23_prev = batch["b23_prev"].to(device, dtype=torch.bfloat16, non_blocking=True)
        b17_cur = batch["b17_cur"].to(device, dtype=torch.bfloat16, non_blocking=True)
        b23_cur = batch["b23_cur"].to(device, dtype=torch.bfloat16, non_blocking=True)
        b17_fut = batch["b17_fut"].to(device, dtype=torch.bfloat16, non_blocking=True)
        b23_fut = batch["b23_fut"].to(device, dtype=torch.bfloat16, non_blocking=True)
        state_prev = batch["state_prev"].to(device, dtype=torch.bfloat16, non_blocking=True)
        state_cur = batch["state_cur"].to(device, dtype=torch.bfloat16, non_blocking=True)
        clean_2 = batch["clean_actions_2"].to(device, dtype=torch.bfloat16, non_blocking=True)
        actions_8 = batch["actions_8"].to(device, dtype=torch.bfloat16, non_blocking=True)
        instructions = batch["instructions"]

        B = actions_8.shape[0]
        eps = torch.randn(actions_8.shape, generator=gen, device=device, dtype=actions_8.dtype)
        tau = torch.rand((B,), generator=gen, device=device, dtype=torch.float32)
        tau_v = tau.view(B, 1, 1).to(dtype=actions_8.dtype)
        noisy = (1.0 - tau_v) * eps + tau_v * actions_8
        target_vel = actions_8 - eps

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            inst_hidden, inst_mask = vlm.encode_instruction_with_vision(b23_cur, instructions)
            out = downstream.forward_train(
                b17_prev, b23_prev, b17_cur, b23_cur, b17_fut, b23_fut,
                state_prev, state_cur, inst_hidden, clean_2, noisy, tau, inst_mask=inst_mask,
            )
            _, metrics = loss_fn(
                out["pred_z_future"], out["target_z_future"],
                out["pred_velocity"], target_vel,
                out["z_visual_all"], out["attn_weights"],
            )
            # Closed-loop 8-step Euler rollout MAE in real radians
            euler_noise = torch.randn(actions_8.shape, generator=gen, device=device, dtype=torch.bfloat16)
            pred_norm = downstream.sample_actions_euler(out["H"], out["G"], num_steps=8, noise=euler_noise)

        pred_rad = norm_stats.denormalize_action(pred_norm.float().cpu().numpy())
        gt_rad = norm_stats.denormalize_action(actions_8.float().cpu().numpy())
        mae_rad_list.append(np.abs(pred_rad - gt_rad).mean(axis=(0, 1)))  # [6]

        for k in sums:
            sums[k] += metrics[k]
        n_batches += 1

    res = {f"val_{k}": v / max(1, n_batches) for k, v in sums.items()}
    mae_per_dim = np.mean(mae_rad_list, axis=0)
    res["val_action_mae_rad"] = float(mae_per_dim.mean())
    res["val_action_mae_deg"] = float(np.degrees(mae_per_dim.mean()))
    res["val_gripper_mae_rad"] = float(mae_per_dim[5])
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split_json", default="/home/zju/lerobot_datasets/dots2_so101/data_meta/split_1225_v1.json")
    parser.add_argument("--norm_json", default="/home/zju/lerobot_datasets/dots2_so101/data_meta/norm_stats_1225_v1.json")
    parser.add_argument("--cache_dir", default="/home/zju/lerobot_datasets/dots2_so101/cache_vjepa_1225_5hz")
    parser.add_argument("--run_dir", default="/home/zju/lerobot_datasets/dots2_so101/runs/dots2_1225_v1")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--max_updates", type=int, default=5000)
    parser.add_argument("--warmup_updates", type=int, default=250)
    parser.add_argument("--lr_lora", type=float, default=2e-5)
    parser.add_argument("--lr_downstream", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--eval_every", type=int, default=250)
    parser.add_argument("--log_every", type=int, default=25)
    parser.add_argument("--num_views", type=int, default=3)
    parser.add_argument("--cache_maxsize", type=int, default=55)
    parser.add_argument("--num_chunks", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--grad_ckpt", action="store_true", default=False)
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint (.pt) to resume from")
    parser.add_argument("--region_labels", type=str, default=None, help="Optional SAM3 region labels .pt")
    parser.add_argument("--w_region", type=float, default=0.10)
    parser.add_argument("--w_pred", type=float, default=1.0)
    parser.add_argument("--w_sub", type=float, default=0.10)
    parser.add_argument("--w_var", type=float, default=0.25)
    parser.add_argument("--w_attn_ent", type=float, default=0.0)
    parser.add_argument("--no_detach_target_z", action="store_true", default=False)
    parser.add_argument("--feat_noise_std", type=float, default=0.02)
    parser.add_argument("--state_noise_std", type=float, default=0.01)
    parser.add_argument("--swanlab_project", type=str, default="dots2_so101")
    parser.add_argument("--swanlab_name", type=str, default=None)
    parser.add_argument("--swanlab_id", type=str, default=None)
    parser.add_argument("--no_swanlab", action="store_true", default=False)
    args = parser.parse_args()

    os.makedirs(args.run_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda:0")

    split = json.load(open(args.split_json))
    norm_stats = NormStats.from_dict(json.load(open(args.norm_json)))

    train_ds = CachedDots2Dataset(
        split["dataset"], args.cache_dir, split["train"], norm_stats,
        region_labels_path=args.region_labels,
        cache_maxsize=args.cache_maxsize,
    )
    val_ds = CachedDots2Dataset(
        split["dataset"], args.cache_dir, split["val"], norm_stats,
        cache_maxsize=1,
    )
    sample0 = train_ds[0]
    cached_views = int(sample0["b17_cur"].shape[0])
    assert cached_views == args.num_views, f"Cache has {cached_views} views, but --num_views={args.num_views}"
    n_reg_win = sum(1 for ep, fi in train_ds.windows if (int(ep), int(fi[1])) in train_ds.region_labels)
    print(f"Dataset ready: views={cached_views}, train={len(train_ds)} windows (region_labeled={n_reg_win}), val={len(val_ds)} windows")

    train_sampler = ChunkedEpisodeSampler(train_ds, num_chunks=args.num_chunks, seed=args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.microbatch,
        sampler=train_sampler,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_cached,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.microbatch,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_cached,
    )

    vlm = WAMQwenLoRABackbone(lora_r=32, gradient_checkpointing=args.grad_ckpt, dtype=torch.bfloat16).to(device)
    downstream = Dots2Downstream(num_views=args.num_views, state_dim=6, action_dim=6, action_horizon=8).to(device, dtype=torch.bfloat16)
    loss_fn = Dots2JointLoss(
        w_pred=args.w_pred,
        w_sub=args.w_sub,
        w_region=args.w_region,
        w_var=args.w_var,
        w_attn_ent=args.w_attn_ent,
        detach_target_z=not args.no_detach_target_z,
        sigreg_seed=args.seed,
    ).to(device)

    lora_params = [p for p in vlm.parameters() if p.requires_grad]
    down_params = [p for p in downstream.parameters() if p.requires_grad]
    all_train_params = lora_params + down_params
    print(f"Trainable params: LoRA={sum(p.numel() for p in lora_params)/1e6:.2f}M, Downstream={sum(p.numel() for p in down_params)/1e6:.2f}M")

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr_lora, "weight_decay": args.weight_decay},
            {"params": down_params, "lr": args.lr_downstream, "weight_decay": args.weight_decay},
        ]
    )

    def lr_lambda(step: int) -> float:
        if step < args.warmup_updates:
            return float(step + 1) / float(max(1, args.warmup_updates))
        progress = float(step - args.warmup_updates) / float(max(1, args.max_updates - args.warmup_updates))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    with open(os.path.join(args.run_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    swanlab_run = None
    if not args.no_swanlab:
        import swanlab
        exp_name = args.swanlab_name or os.path.basename(os.path.normpath(args.run_dir))
        init_kwargs = dict(
            project=args.swanlab_project,
            name=exp_name,
            config={
                **vars(args),
                "train_windows": len(train_ds),
                "val_windows": len(val_ds),
                "region_labeled_windows": n_reg_win,
                "train_episodes": len(split["train"]),
                "val_episodes": len(split["val"]),
            },
            log_dir=os.path.join(args.run_dir, "swanlog"),
        )
        if args.swanlab_id:
            init_kwargs["id"] = args.swanlab_id
            init_kwargs["resume"] = "allow"
        swanlab_run = swanlab.init(**init_kwargs)

    log_path = os.path.join(args.run_dir, "train_log.jsonl")
    best_val_flow = float("inf")
    update_step = 0

    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        vlm_params = dict(vlm.named_parameters())
        for k, v in ckpt["lora_state_dict"].items():
            vlm_params[k].data.copy_(v.to(device=device, dtype=vlm_params[k].dtype))
        downstream.load_state_dict(ckpt["downstream_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        update_step = int(ckpt["update_step"])
        best_val_flow = float(ckpt.get("best_val_flow", float("inf")))
        print(f"Resumed from {args.resume} at update_step={update_step}, best_val_flow={best_val_flow:.4f}", flush=True)

    micro_step = 0
    t0 = time.time()
    start_update = update_step
    acc_metrics = {
        "loss_total": 0.0,
        "loss_pred": 0.0,
        "loss_flow": 0.0,
        "loss_sub": 0.0,
        "loss_var": 0.0,
        "loss_region": 0.0,
        "region_valid_count": 0.0,
        "z_std": 0.0,
        "z_cos_sim": 0.0,
        "attn_entropy": 0.0,
    }

    vlm.train()
    downstream.train()
    optimizer.zero_grad(set_to_none=True)

    train_iter = iter(train_loader)
    while update_step < args.max_updates:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        b17_prev = batch["b17_prev"].to(device, dtype=torch.bfloat16, non_blocking=True)
        b23_prev = batch["b23_prev"].to(device, dtype=torch.bfloat16, non_blocking=True)
        b17_cur = batch["b17_cur"].to(device, dtype=torch.bfloat16, non_blocking=True)
        b23_cur = batch["b23_cur"].to(device, dtype=torch.bfloat16, non_blocking=True)
        b17_fut = batch["b17_fut"].to(device, dtype=torch.bfloat16, non_blocking=True)
        b23_fut = batch["b23_fut"].to(device, dtype=torch.bfloat16, non_blocking=True)
        state_prev = batch["state_prev"].to(device, dtype=torch.bfloat16, non_blocking=True)
        state_cur = batch["state_cur"].to(device, dtype=torch.bfloat16, non_blocking=True)
        clean_2 = batch["clean_actions_2"].to(device, dtype=torch.bfloat16, non_blocking=True)
        actions_8 = batch["actions_8"].to(device, dtype=torch.bfloat16, non_blocking=True)
        region_mask = batch["region_mask"].to(device, non_blocking=True)
        region_valid = batch["region_valid"].to(device, non_blocking=True)
        instructions = batch["instructions"]

        if args.feat_noise_std > 0.0:
            b17_prev = b17_prev + torch.randn_like(b17_prev) * args.feat_noise_std
            b23_prev = b23_prev + torch.randn_like(b23_prev) * args.feat_noise_std
            b17_cur = b17_cur + torch.randn_like(b17_cur) * args.feat_noise_std
            b23_cur = b23_cur + torch.randn_like(b23_cur) * args.feat_noise_std
        if args.state_noise_std > 0.0:
            state_prev = state_prev + torch.randn_like(state_prev) * args.state_noise_std
            state_cur = state_cur + torch.randn_like(state_cur) * args.state_noise_std

        B = actions_8.shape[0]
        eps = torch.randn_like(actions_8)
        tau = torch.rand((B,), device=device, dtype=torch.float32)
        tau_v = tau.view(B, 1, 1).to(dtype=actions_8.dtype)
        noisy = (1.0 - tau_v) * eps + tau_v * actions_8
        target_vel = actions_8 - eps

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            inst_hidden, inst_mask = vlm.encode_instruction_with_vision(b23_cur, instructions)
            out = downstream.forward_train(
                b17_prev, b23_prev, b17_cur, b23_cur, b17_fut, b23_fut,
                state_prev, state_cur, inst_hidden, clean_2, noisy, tau, inst_mask=inst_mask,
            )
            loss, m = loss_fn(
                out["pred_z_future"], out["target_z_future"],
                out["pred_velocity"], target_vel,
                out["z_visual_all"], out["attn_weights"],
                region_masks=region_mask,
                region_valid=region_valid,
            )
            (loss / args.grad_accum).backward()

        for k in acc_metrics:
            if k == "region_valid_count":
                acc_metrics[k] += m[k]
            else:
                acc_metrics[k] += m[k] / args.grad_accum
        micro_step += 1

        if micro_step % args.grad_accum == 0:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(all_train_params, 1.0))
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            update_step += 1

            if update_step % args.log_every == 0 or update_step == 1:
                elapsed = time.time() - t0
                ups = max(1, update_step - start_update) / max(elapsed, 1e-6)
                peak_gb = torch.cuda.max_memory_allocated() / 1e9
                rec = {
                    "update": update_step,
                    "lr_down": scheduler.get_last_lr()[1],
                    "grad_norm": round(grad_norm, 3),
                    "peak_gb": round(peak_gb, 2),
                    "upd_per_s": round(ups, 2),
                    **{k: round(v, 4) for k, v in acc_metrics.items()},
                }
                with open(log_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                if swanlab_run is not None:
                    swanlab.log(
                        {
                            "train/loss_total": rec["loss_total"],
                            "train/loss_flow": rec["loss_flow"],
                            "train/loss_pred": rec["loss_pred"],
                            "train/loss_sub": rec["loss_sub"],
                            "train/loss_var": rec["loss_var"],
                            "train/loss_region": rec["loss_region"],
                            "train/region_valid_count": rec["region_valid_count"],
                            "train/z_std": rec["z_std"],
                            "train/z_cos_sim": rec["z_cos_sim"],
                            "train/attn_entropy": rec["attn_entropy"],
                            "train/grad_norm": rec["grad_norm"],
                            "train/lr_down": rec["lr_down"],
                            "sys/upd_per_s": rec["upd_per_s"],
                            "sys/peak_gb": rec["peak_gb"],
                        },
                        step=update_step,
                    )
                print(
                    f"[upd {update_step:5d}/{args.max_updates}] "
                    f"tot={rec['loss_total']:.4f} flow={rec['loss_flow']:.4f} "
                    f"pred={rec['loss_pred']:.4f} var={rec['loss_var']:.3f} "
                    f"reg={rec['loss_region']:.3f}(n={int(rec['region_valid_count'])}) "
                    f"z_std={rec['z_std']:.3f} z_cos={rec['z_cos_sim']:.3f} H={rec['attn_entropy']:.2f} "
                    f"gnorm={rec['grad_norm']:.2f} ({rec['upd_per_s']:.2f} upd/s, {rec['peak_gb']:.2f}GB)",
                    flush=True,
                )

            acc_metrics = {k: 0.0 for k in acc_metrics}

            if update_step % args.eval_every == 0 or update_step == args.max_updates:
                val_res = evaluate(vlm, downstream, loss_fn, val_loader, norm_stats, device)
                val_rec = {"update": update_step, **{k: round(v, 4) for k, v in val_res.items()}}
                with open(log_path, "a") as f:
                    f.write(json.dumps(val_rec) + "\n")
                if swanlab_run is not None:
                    swanlab.log(
                        {
                            "val/loss_total": val_res["val_loss_total"],
                            "val/loss_flow": val_res["val_loss_flow"],
                            "val/loss_pred": val_res["val_loss_pred"],
                            "val/loss_sub": val_res["val_loss_sub"],
                            "val/loss_var": val_res["val_loss_var"],
                            "val/z_std": val_res["val_z_std"],
                            "val/z_cos_sim": val_res["val_z_cos_sim"],
                            "val/attn_entropy": val_res["val_attn_entropy"],
                            "val/action_mae_rad": val_res["val_action_mae_rad"],
                            "val/action_mae_deg": val_res["val_action_mae_deg"],
                            "val/gripper_mae_rad": val_res["val_gripper_mae_rad"],
                        },
                        step=update_step,
                    )
                print(
                    f"  >>> [VAL @ {update_step}] flow={val_res['val_loss_flow']:.4f} "
                    f"pred={val_res['val_loss_pred']:.4f} z_std={val_res['val_z_std']:.3f} "
                    f"z_cos={val_res['val_z_cos_sim']:.3f} H={val_res['val_attn_entropy']:.2f} "
                    f"MAE={val_res['val_action_mae_rad']:.4f} rad ({val_res['val_action_mae_deg']:.2f} deg) "
                    f"gripper={val_res['val_gripper_mae_rad']:.4f} rad",
                    flush=True,
                )
                save_checkpoint(
                    os.path.join(args.run_dir, "latest.pt"),
                    vlm, downstream, optimizer, scheduler, update_step, best_val_flow, vars(args), norm_stats,
                )
                if val_res["val_loss_flow"] < best_val_flow:
                    best_val_flow = val_res["val_loss_flow"]
                    save_checkpoint(
                        os.path.join(args.run_dir, "best.pt"),
                        vlm, downstream, optimizer, scheduler, update_step, best_val_flow, vars(args), norm_stats,
                    )
                    print(f"  >>> [NEW BEST] val_loss_flow={best_val_flow:.4f} saved to best.pt", flush=True)

                vlm.train()
                downstream.train()

    if swanlab_run is not None:
        swanlab.finish()


if __name__ == "__main__":
    main()
