"""Paper-aligned Online 20Hz JEPA Dots 2 training for LIBERO-Spatial (RTX 4090 48GB).

Key paper-aligned upgrades over v1/v2:
1. Full 20Hz window coverage (~55k windows, t_prev=t-1, t_cur=t, t_fut=t+2, exact clean_actions_2=a[t:t+2]).
2. Sparse MuJoCo GT region supervision (L_region, w_region=0.10) on CrossViewTaskReadout.
3. Cross-microbatch FIFO Queue Subspace SIGReg (queue_size=64, w_sub=0.04) -> exact N=64 statistics.
4. Model EMA (decay=0.999) for Flow Matching stability, evaluated & saved alongside raw weights.
5. Light online photometric jitter + proprio noise regularization.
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
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.lerobot_v21_dataset import NormStats
from data.libero_hdf5_dataset import LiberoDots2Dataset, load_libero_suite_in_ram
from losses.joint_loss import Dots2JointLoss
from models.backbones import FrozenVJEPA21Backbone, WAMQwenLoRABackbone
from models.dots2 import Dots2Downstream
from models.ema import Dots2EMA


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collate_libero(items: list[dict]) -> dict:
    return {
        "images_prev": torch.stack([x["images_prev"] for x in items]),
        "images_cur": torch.stack([x["images_cur"] for x in items]),
        "images_fut": torch.stack([x["images_fut"] for x in items]),
        "state_prev": torch.stack([x["state_prev"] for x in items]),
        "state_cur": torch.stack([x["state_cur"] for x in items]),
        "actions_8": torch.stack([x["actions_8"] for x in items]),
        "clean_actions_2": torch.stack([x["clean_actions_2"] for x in items]),
        "region_mask": torch.stack([x["region_mask"] for x in items]),
        "region_valid": torch.stack([x["region_valid"] for x in items]),
        "instructions": [x["instruction"] for x in items],
    }


@torch.no_grad()
def encode_vjepa_triplet(
    vjepa: FrozenVJEPA21Backbone,
    img_prev: torch.Tensor,
    img_cur: torch.Tensor,
    img_fut: torch.Tensor,
    chunk: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode prev/cur/fut dual-view images through frozen V-JEPA 2.1 without storing activations."""
    B = img_prev.shape[0]
    all_imgs = torch.cat([img_prev, img_cur, img_fut], dim=0)
    b17_parts, b23_parts = [], []
    for i in range(0, all_imgs.shape[0], chunk):
        b17_c, b23_c = vjepa(all_imgs[i : i + chunk])
        b17_parts.append(b17_c)
        b23_parts.append(b23_c)
    b17_all = torch.cat(b17_parts, dim=0)
    b23_all = torch.cat(b23_parts, dim=0)
    return (
        b17_all[:B], b23_all[:B],
        b17_all[B : 2 * B], b23_all[B : 2 * B],
        b17_all[2 * B :], b23_all[2 * B :],
    )


def save_checkpoint(
    path: str,
    vlm: WAMQwenLoRABackbone,
    downstream: Dots2Downstream,
    ema: Dots2EMA | None,
    optimizer: torch.optim.Optimizer,
    scheduler,
    update_step: int,
    best_val_flow: float,
    args_dict: dict,
    norm_stats: NormStats,
):
    lora_sd = {k: v.cpu() for k, v in vlm.named_parameters() if v.requires_grad}
    payload = {
        "update_step": update_step,
        "best_val_flow": best_val_flow,
        "lora_state_dict": lora_sd,
        "downstream_state_dict": {k: v.cpu() for k, v in downstream.state_dict().items()},
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "args": args_dict,
        "norm_stats": norm_stats.to_dict(),
        "model_cfg": {
            "num_views": downstream.num_views,
            "state_dim": downstream.state_dim,
            "action_dim": downstream.action_dim,
            "action_horizon": downstream.action_horizon,
        },
    }
    if ema is not None:
        ema_lora, ema_down = ema.export_state_dicts(downstream)
        payload["ema_lora_state_dict"] = ema_lora
        payload["ema_downstream_state_dict"] = ema_down
        payload["ema_state_dict"] = ema.state_dict()
    torch.save(payload, path)


@torch.no_grad()
def evaluate(
    vjepa: FrozenVJEPA21Backbone,
    vlm: WAMQwenLoRABackbone,
    downstream: Dots2Downstream,
    loss_fn: Dots2JointLoss,
    val_loader: DataLoader,
    norm_stats: NormStats,
    device: torch.device,
    max_val_batches: int = 20,
    vjepa_chunk: int = 32,
    seed: int = 1234,
) -> dict[str, float]:
    vlm.eval()
    downstream.eval()
    loss_fn.eval()

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    sums = {
        "loss_total": 0.0,
        "loss_pred": 0.0,
        "loss_flow": 0.0,
        "loss_sub": 0.0,
        "z_std": 0.0,
        "z_cos_sim": 0.0,
        "attn_entropy": 0.0,
    }
    n_batches = 0
    mae_list = []

    for bi, batch in enumerate(val_loader):
        if bi >= max_val_batches:
            break
        img_prev = batch["images_prev"].to(device, dtype=torch.bfloat16, non_blocking=True)
        img_cur = batch["images_cur"].to(device, dtype=torch.bfloat16, non_blocking=True)
        img_fut = batch["images_fut"].to(device, dtype=torch.bfloat16, non_blocking=True)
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
            b17_prev, b23_prev, b17_cur, b23_cur, b17_fut, b23_fut = encode_vjepa_triplet(
                vjepa, img_prev, img_cur, img_fut, chunk=vjepa_chunk
            )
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
            euler_noise = torch.randn(actions_8.shape, generator=gen, device=device, dtype=torch.bfloat16)
            pred_norm = downstream.sample_actions_euler(out["H"], out["G"], num_steps=8, noise=euler_noise)

        pred_act = norm_stats.denormalize_action(pred_norm.float().cpu().numpy())
        gt_act = norm_stats.denormalize_action(actions_8.float().cpu().numpy())
        mae_list.append(np.abs(pred_act - gt_act).mean(axis=(0, 1)))

        for k in sums:
            sums[k] += metrics[k]
        n_batches += 1

    loss_fn.train()
    res = {f"val_{k}": v / max(1, n_batches) for k, v in sums.items()}
    mae_per_dim = np.mean(mae_list, axis=0)
    res["val_action_mae"] = float(mae_per_dim.mean())
    res["val_pos_mae"] = float(mae_per_dim[:3].mean())
    res["val_rot_mae"] = float(mae_per_dim[3:6].mean())
    res["val_gripper_mae"] = float(mae_per_dim[6])
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--region_labels", type=str, default=None)
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--val_demos_per_task", type=int, default=5)
    parser.add_argument("--microbatch", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--vjepa_chunk", type=int, default=32)
    parser.add_argument("--max_updates", type=int, default=10000)
    parser.add_argument("--warmup_updates", type=int, default=300)
    parser.add_argument("--lr_lora", type=float, default=2e-5)
    parser.add_argument("--lr_downstream", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--w_pred", type=float, default=1.0)
    parser.add_argument("--w_sub", type=float, default=0.04)
    parser.add_argument("--w_region", type=float, default=0.10)
    parser.add_argument("--w_var", type=float, default=0.0)
    parser.add_argument("--sigreg_queue_size", type=int, default=64)
    parser.add_argument("--detach_target_z", action="store_true", default=False)
    parser.add_argument("--ema_decay", type=float, default=0.999)
    parser.add_argument("--color_jitter", action="store_true", default=False)
    parser.add_argument("--state_noise_std", type=float, default=0.01)
    parser.add_argument("--eval_every", type=int, default=500)
    parser.add_argument("--log_every", type=int, default=25)
    parser.add_argument("--save_steps", type=str, default="3000,6000,10000")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--grad_ckpt", action="store_true", default=False)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--swanlab_project", type=str, default="dots2_libero")
    parser.add_argument("--swanlab_name", type=str, default=None)
    parser.add_argument("--no_swanlab", action="store_true", default=False)
    args = parser.parse_args()

    os.makedirs(args.run_dir, exist_ok=True)
    set_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")

    t_load = time.time()
    train_demos, val_demos, norm_stats = load_libero_suite_in_ram(
        args.dataset_dir, val_demos_per_task=args.val_demos_per_task
    )
    train_ds = LiberoDots2Dataset(
        train_demos, norm_stats, action_horizon=8, image_size=384,
        region_labels_path=args.region_labels, color_jitter=args.color_jitter,
    )
    val_ds = LiberoDots2Dataset(
        val_demos, norm_stats, action_horizon=8, image_size=384,
        region_labels_path=None, color_jitter=False,
    )
    print(
        f"LIBERO-Spatial loaded into RAM in {time.time()-t_load:.1f}s: "
        f"train={len(train_demos)} demos ({len(train_ds)} windows, {train_ds.num_region_windows} region-labeled), "
        f"val={len(val_demos)} demos ({len(val_ds)} windows)",
        flush=True,
    )

    with open(os.path.join(args.run_dir, "norm_stats.json"), "w") as f:
        json.dump(norm_stats.to_dict(), f, indent=2)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.microbatch,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        collate_fn=collate_libero,
    )
    val_gen = torch.Generator()
    val_gen.manual_seed(1234)
    val_loader = DataLoader(
        val_ds,
        batch_size=args.microbatch,
        shuffle=True,
        generator=val_gen,
        drop_last=False,
        num_workers=min(4, args.num_workers),
        pin_memory=True,
        collate_fn=collate_libero,
    )

    vjepa = FrozenVJEPA21Backbone(dtype=torch.bfloat16).to(device).eval()
    vlm = WAMQwenLoRABackbone(lora_r=32, gradient_checkpointing=args.grad_ckpt, dtype=torch.bfloat16).to(device)
    downstream = Dots2Downstream(num_views=2, state_dim=8, action_dim=7, action_horizon=8).to(device, dtype=torch.bfloat16)
    ema = Dots2EMA(vlm, downstream, decay=args.ema_decay) if args.ema_decay > 0.0 else None

    loss_fn = Dots2JointLoss(
        w_pred=args.w_pred,
        w_sub=args.w_sub,
        w_region=args.w_region if args.region_labels else 0.0,
        w_var=args.w_var,
        detach_target_z=args.detach_target_z,
        sigreg_seed=args.seed,
        sigreg_queue_size=args.sigreg_queue_size,
    ).to(device)

    lora_params = [p for p in vlm.parameters() if p.requires_grad]
    down_params = [p for p in downstream.parameters() if p.requires_grad]
    all_train_params = lora_params + down_params
    print(
        f"Trainable params: LoRA={sum(p.numel() for p in lora_params)/1e6:.2f}M, "
        f"Downstream={sum(p.numel() for p in down_params)/1e6:.2f}M, "
        f"eff_bs={args.microbatch * args.grad_accum}, sigreg_queue={args.sigreg_queue_size}, "
        f"w_region={loss_fn.w_region}, ema_decay={args.ema_decay}",
        flush=True,
    )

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
        try:
            import swanlab
            exp_name = args.swanlab_name or os.path.basename(os.path.normpath(args.run_dir))
            swanlab_run = swanlab.init(
                project=args.swanlab_project,
                name=exp_name,
                config={
                    **vars(args),
                    "train_demos": len(train_demos),
                    "val_demos": len(val_demos),
                    "train_windows": len(train_ds),
                    "region_windows": train_ds.num_region_windows,
                    "val_windows": len(val_ds),
                },
                log_dir=os.path.join(args.run_dir, "swanlog"),
            )
        except Exception as e:
            print(f"[WARN] SwanLab init failed ({e}); continuing without SwanLab.", flush=True)
            swanlab_run = None

    log_path = os.path.join(args.run_dir, "train_log.jsonl")
    best_val_flow = float("inf")
    update_step = 0

    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        vlm_params = dict(vlm.named_parameters())
        for k, v in ckpt["lora_state_dict"].items():
            vlm_params[k].data.copy_(v.to(device=device, dtype=vlm_params[k].dtype))
        downstream.load_state_dict(ckpt["downstream_state_dict"], strict=True)
        if ema is not None and "ema_state_dict" in ckpt:
            ema.load_state_dict(ckpt["ema_state_dict"], device=device)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        update_step = int(ckpt["update_step"])
        best_val_flow = float(ckpt.get("best_val_flow", float("inf")))
        print(f"Resumed from {args.resume} at update_step={update_step}, best_val_flow={best_val_flow:.4f}", flush=True)

    save_steps = {int(s.strip()) for s in args.save_steps.split(",") if s.strip()}
    micro_step = 0
    t0 = time.time()
    start_update = update_step
    acc_keys = [
        "loss_total", "loss_pred", "loss_flow", "loss_sub", "loss_region",
        "z_std", "z_cos_sim", "attn_entropy", "region_valid_count", "sigreg_eff_n",
    ]
    acc_metrics = {k: 0.0 for k in acc_keys}

    vlm.train()
    downstream.train()
    loss_fn.train()
    optimizer.zero_grad(set_to_none=True)

    train_iter = iter(train_loader)
    try:
        while update_step < args.max_updates:
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)

            img_prev = batch["images_prev"].to(device, dtype=torch.bfloat16, non_blocking=True)
            img_cur = batch["images_cur"].to(device, dtype=torch.bfloat16, non_blocking=True)
            img_fut = batch["images_fut"].to(device, dtype=torch.bfloat16, non_blocking=True)
            state_prev = batch["state_prev"].to(device, dtype=torch.bfloat16, non_blocking=True)
            state_cur = batch["state_cur"].to(device, dtype=torch.bfloat16, non_blocking=True)
            clean_2 = batch["clean_actions_2"].to(device, dtype=torch.bfloat16, non_blocking=True)
            actions_8 = batch["actions_8"].to(device, dtype=torch.bfloat16, non_blocking=True)
            region_mask = batch["region_mask"].to(device, non_blocking=True)
            region_valid = batch["region_valid"].to(device, non_blocking=True)
            instructions = batch["instructions"]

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
                b17_prev, b23_prev, b17_cur, b23_cur, b17_fut, b23_fut = encode_vjepa_triplet(
                    vjepa, img_prev, img_cur, img_fut, chunk=args.vjepa_chunk
                )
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

            for k in acc_keys:
                acc_metrics[k] += m.get(k, 0.0) / args.grad_accum
            micro_step += 1

            if micro_step % args.grad_accum == 0:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(all_train_params, 1.0))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(vlm, downstream)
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
                        "upd_per_s": round(ups, 3),
                        **{k: round(v, 4) for k, v in acc_metrics.items()},
                    }
                    with open(log_path, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    if swanlab_run is not None:
                        swanlab.log(
                            {f"train/{k}": rec[k] for k in acc_keys}
                            | {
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
                        f"pred={rec['loss_pred']:.4f} sub={rec['loss_sub']:.3f}(N={rec['sigreg_eff_n']:.0f}) "
                        f"reg={rec['loss_region']:.3f}(n={rec['region_valid_count']:.1f}) "
                        f"z_std={rec['z_std']:.3f} z_cos={rec['z_cos_sim']:.3f} H={rec['attn_entropy']:.2f} "
                        f"gnorm={rec['grad_norm']:.2f} ({rec['upd_per_s']:.3f} upd/s, {rec['peak_gb']:.2f}GB)",
                        flush=True,
                    )

                acc_metrics = {k: 0.0 for k in acc_keys}

                if update_step in save_steps:
                    snap_p = os.path.join(args.run_dir, f"ckpt_{update_step}.pt")
                    save_checkpoint(
                        snap_p, vlm, downstream, ema, optimizer, scheduler,
                        update_step, best_val_flow, vars(args), norm_stats,
                    )
                    print(f"  >>> [SNAPSHOT @ {update_step}] saved to {snap_p}", flush=True)

                if update_step % args.eval_every == 0 or update_step == args.max_updates:
                    if ema is not None:
                        with ema.apply_to(vlm, downstream):
                            val_res = evaluate(
                                vjepa, vlm, downstream, loss_fn, val_loader, norm_stats,
                                device, vjepa_chunk=args.vjepa_chunk,
                            )
                    else:
                        val_res = evaluate(
                            vjepa, vlm, downstream, loss_fn, val_loader, norm_stats,
                            device, vjepa_chunk=args.vjepa_chunk,
                        )
                    val_rec = {"update": update_step, **{k: round(v, 4) for k, v in val_res.items()}}
                    with open(log_path, "a") as f:
                        f.write(json.dumps(val_rec) + "\n")
                    if swanlab_run is not None:
                        swanlab.log({f"val/{k.replace('val_', '', 1)}": v for k, v in val_res.items()}, step=update_step)
                    print(
                        f"  >>> [VAL{' EMA' if ema else ''} @ {update_step}] flow={val_res['val_loss_flow']:.4f} "
                        f"pred={val_res['val_loss_pred']:.4f} z_std={val_res['val_z_std']:.3f} "
                        f"z_cos={val_res['val_z_cos_sim']:.3f} H={val_res['val_attn_entropy']:.2f} "
                        f"MAE={val_res['val_action_mae']:.4f} "
                        f"(pos={val_res['val_pos_mae']:.4f}, rot={val_res['val_rot_mae']:.4f}, grip={val_res['val_gripper_mae']:.4f})",
                        flush=True,
                    )
                    save_checkpoint(
                        os.path.join(args.run_dir, "latest.pt"),
                        vlm, downstream, ema, optimizer, scheduler,
                        update_step, best_val_flow, vars(args), norm_stats,
                    )
                    if val_res["val_loss_flow"] < best_val_flow:
                        best_val_flow = val_res["val_loss_flow"]
                        save_checkpoint(
                            os.path.join(args.run_dir, "best.pt"),
                            vlm, downstream, ema, optimizer, scheduler,
                            update_step, best_val_flow, vars(args), norm_stats,
                        )
                        print(f"  >>> [NEW BEST] val_loss_flow={best_val_flow:.4f} saved to best.pt", flush=True)

                    vlm.train()
                    downstream.train()
                    loss_fn.train()
    finally:
        if swanlab_run is not None:
            swanlab.finish()


if __name__ == "__main__":
    main()
