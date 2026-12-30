"""Fast cached-feature training script for JEPA Dots 2 on LIBERO-Spatial (RTX A4000 16GB).

Uses pre-cached 5Hz (stride=4) V-JEPA 2.1 b17/b23 BF16 features (~3x faster than online: ~0.18 upd/s):
- Visual history: t_prev = t - 4, t_cur = t (0.2s apart = 5Hz, matching closed-loop replan_steps=4)
- Visual future target: t_fut = t + 4 (0.2s ahead = 5Hz)
- Clean control C (2 tokens): [mean(a[t:t+2]), mean(a[t+2:t+4])] covering t -> t+4
- Action chunk U (8 tokens): a[t : t+8] (8 consecutive 20Hz actions = 0.4s)
- Logs live to SwanLab (project=dots2_libero).
"""

import argparse
import glob
import json
import math
import os
import random
import sys
import time
from functools import lru_cache

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.lerobot_v21_dataset import NormStats
from losses.joint_loss import Dots2JointLoss
from models.backbones import WAMQwenLoRABackbone
from models.dots2 import Dots2Downstream


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_libero_meta_and_stats(dataset_dir: str, val_demos_per_task: int = 2):
    files = sorted(glob.glob(os.path.join(dataset_dir, "*.hdf5")))
    assert len(files) > 0, f"No .hdf5 files found in {dataset_dir}"
    train_demos, val_demos = [], []
    train_states, train_actions = [], []

    for task_idx, fp in enumerate(files):
        with h5py.File(fp, "r") as h:
            pinfo = json.loads(h["data"].attrs["problem_info"])
            instruction = str(pinfo["language_instruction"])
            demo_keys = sorted(h["data"].keys(), key=lambda s: int(s.split("_")[-1]))
            n_val = min(val_demos_per_task, max(1, len(demo_keys) // 10))
            n_train = len(demo_keys) - n_val
            for di, dk in enumerate(demo_keys):
                d = h["data"][dk]
                ee = d["obs"]["ee_states"][:].astype(np.float32)
                gr = d["obs"]["gripper_states"][:].astype(np.float32)
                st = np.concatenate([ee, gr], axis=-1)
                ac = d["actions"][:].astype(np.float32)
                rec = {
                    "task_idx": task_idx,
                    "demo_idx": di,
                    "instruction": instruction,
                    "state": st,
                    "action": ac,
                }
                if di < n_train:
                    train_demos.append(rec)
                    train_states.append(st)
                    train_actions.append(ac)
                else:
                    val_demos.append(rec)

    st_all = np.concatenate(train_states, axis=0)
    ac_all = np.concatenate(train_actions, axis=0)
    norm_stats = NormStats(
        state_mean=st_all.mean(axis=0),
        state_std=np.maximum(st_all.std(axis=0), 1e-4),
        action_mean=ac_all.mean(axis=0),
        action_std=np.maximum(ac_all.std(axis=0), 1e-4),
    )
    return train_demos, val_demos, norm_stats


class CachedLiberoDataset(Dataset):
    """Reads pre-cached V-JEPA 2.1 features per LIBERO demo with decoupled cache stride & window_dt."""

    def __init__(
        self,
        demos: list[dict],
        cache_dir: str,
        norm_stats: NormStats,
        stride: int = 4,
        window_dt: int = 4,
        action_horizon: int = 8,
        cache_maxsize: int = 280,
        region_labels_path: str | None = None,
        region_tol_frames: int = 2,
    ):
        assert window_dt % stride == 0, f"window_dt ({window_dt}) must be divisible by stride ({stride})"
        self.demos = demos
        self.cache_dir = cache_dir
        self.norm_stats = norm_stats
        self.stride = stride
        self.window_dt = window_dt
        self.dt_k = window_dt // stride
        self.action_horizon = action_horizon
        self.region_tol_frames = region_tol_frames

        self.region_labels: dict[tuple[int, int, int], dict] = {}
        self.demo_region_frames: dict[tuple[int, int], list[int]] = {}
        if region_labels_path and os.path.exists(region_labels_path):
            raw = torch.load(region_labels_path, map_location="cpu", weights_only=False)
            self.region_labels = raw.get("labels", {})
            for (ti, di, fi) in self.region_labels.keys():
                self.demo_region_frames.setdefault((int(ti), int(di)), []).append(int(fi))
            for k_demo in self.demo_region_frames:
                self.demo_region_frames[k_demo].sort()

        # Valid window at grid pos k >= dt_k where t = k*stride satisfies t + action_horizon <= T
        # and k + dt_k < n_grid (so t_fut = t + window_dt is on the cached grid)
        self.windows: list[tuple[int, int]] = []  # (demo_list_idx, grid_pos_k)
        for idx, d in enumerate(self.demos):
            T = len(d["action"])
            n_grid = (T - 1) // stride + 1
            for k in range(self.dt_k, n_grid - self.dt_k):
                t = k * stride
                if t + action_horizon <= T:
                    self.windows.append((idx, k))

        self._load_cache = lru_cache(maxsize=cache_maxsize)(self._load_cache_uncached)

    def _load_cache_uncached(self, task_idx: int, demo_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        p = os.path.join(self.cache_dir, f"task{task_idx:02d}_demo{demo_idx:03d}.pt")
        d = torch.load(p, map_location="cpu", weights_only=True)
        return d["b17"], d["b23"]

    def _lookup_region(self, task_idx: int, demo_idx: int, t_cur: int) -> tuple[torch.Tensor, torch.Tensor]:
        key = (task_idx, demo_idx, t_cur)
        if key in self.region_labels:
            rec = self.region_labels[key]
            return rec["mask"], rec["valid"]
        if self.region_tol_frames > 0:
            frames = self.demo_region_frames.get((task_idx, demo_idx))
            if frames:
                best_f = min(frames, key=lambda f: abs(f - t_cur))
                if abs(best_f - t_cur) <= self.region_tol_frames:
                    rec = self.region_labels[(task_idx, demo_idx, best_f)]
                    return rec["mask"], rec["valid"]
        return torch.zeros((2, 1152), dtype=torch.float32), torch.zeros((2,), dtype=torch.bool)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> dict:
        di, k = self.windows[idx]
        d = self.demos[di]
        b17, b23 = self._load_cache(d["task_idx"], d["demo_idx"])

        t_prev = (k - self.dt_k) * self.stride
        t_cur = k * self.stride

        state_prev = self.norm_stats.normalize_state(d["state"][t_prev])
        state_cur = self.norm_stats.normalize_state(d["state"][t_cur])
        actions_8 = self.norm_stats.normalize_action(d["action"][t_cur : t_cur + self.action_horizon])
        # 2 clean control tokens summarizing the 4 steps from t_cur -> t_cur + 4
        clean_2 = np.stack([actions_8[0:2].mean(axis=0), actions_8[2:4].mean(axis=0)], axis=0)
        reg_mask, reg_valid = self._lookup_region(d["task_idx"], d["demo_idx"], t_cur)

        return {
            "b17_prev": b17[k - self.dt_k],
            "b23_prev": b23[k - self.dt_k],
            "b17_cur": b17[k],
            "b23_cur": b23[k],
            "b17_fut": b17[k + self.dt_k],
            "b23_fut": b23[k + self.dt_k],
            "state_prev": torch.from_numpy(state_prev),
            "state_cur": torch.from_numpy(state_cur),
            "actions_8": torch.from_numpy(actions_8),
            "clean_actions_2": torch.from_numpy(clean_2),
            "region_mask": reg_mask,
            "region_valid": reg_valid,
            "instruction": d["instruction"],
        }


class ChunkedDemoSampler(Sampler[int]):
    """Stratified 2-half demo-chunked sampler so every half (240 demos, all 10 tasks) fits 100% in RAM cache."""

    def __init__(self, dataset: CachedLiberoDataset, num_chunks: int = 2, seed: int = 7):
        self.dataset = dataset
        self.num_chunks = num_chunks
        self.seed = seed
        self.epoch = 0

        # Group window indices by demo_list_idx and demos by task_idx
        self.demo_to_windows: dict[int, list[int]] = {}
        for wi, (di, _) in enumerate(dataset.windows):
            self.demo_to_windows.setdefault(di, []).append(wi)

        self.task_to_demos: dict[int, list[int]] = {}
        for di, d in enumerate(dataset.demos):
            if di in self.demo_to_windows:
                self.task_to_demos.setdefault(d["task_idx"], []).append(di)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1

        chunk_demos: list[list[int]] = [[] for _ in range(self.num_chunks)]
        for t_idx in sorted(self.task_to_demos.keys()):
            demos = list(self.task_to_demos[t_idx])
            rng.shuffle(demos)
            for i, di in enumerate(demos):
                chunk_demos[i % self.num_chunks].append(di)

        rng.shuffle(chunk_demos)
        order: list[int] = []
        for demos_in_chunk in chunk_demos:
            wins = []
            for di in demos_in_chunk:
                wins.extend(self.demo_to_windows[di])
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
            "model_cfg": {
                "num_views": downstream.num_views,
                "state_dim": downstream.state_dim,
                "action_dim": downstream.action_dim,
                "action_horizon": downstream.action_horizon,
            },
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
        "ag_mass": 0.0,
    }
    n_batches = 0
    mae_list = []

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
            euler_noise = torch.randn(actions_8.shape, generator=gen, device=device, dtype=torch.bfloat16)
            pred_norm = downstream.sample_actions_euler(out["H"], out["G"], num_steps=8, noise=euler_noise)

        pred_act = norm_stats.denormalize_action(pred_norm.float().cpu().numpy())
        gt_act = norm_stats.denormalize_action(actions_8.float().cpu().numpy())
        mae_list.append(np.abs(pred_act - gt_act).mean(axis=(0, 1)))

        for k in sums:
            if k == "ag_mass":
                sums[k] += float(out["attn_weights"][:, :, :576].float().sum(dim=-1).mean().item())
            else:
                sums[k] += metrics[k]
        n_batches += 1

    res = {f"val_{k}": v / max(1, n_batches) for k, v in sums.items()}
    mae_per_dim = np.mean(mae_list, axis=0)
    res["val_action_mae"] = float(mae_per_dim.mean())
    res["val_pos_mae"] = float(mae_per_dim[:3].mean())
    res["val_rot_mae"] = float(mae_per_dim[3:6].mean())
    res["val_gripper_mae"] = float(mae_per_dim[6])
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", default="/home/zju/dots2_so101/libero_sim/datasets/libero_spatial")
    parser.add_argument("--cache_dir", default="/home/zju/dots2_so101/cache_vjepa_libero_spatial_5hz")
    parser.add_argument("--run_dir", default="/home/zju/dots2_so101/runs/dots2_libero_spatial_5hz_v1")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--stride", type=int, default=4, help="Cached frame stride (1=20Hz, 2=10Hz, 4=5Hz)")
    parser.add_argument("--window_dt", type=int, default=4, help="Temporal delta in 20Hz frames for prev/fut (4=0.2s matching replan_steps=4)")
    parser.add_argument("--num_chunks", type=int, default=3, help="Number of demo chunks per epoch for RAM cache locality")
    parser.add_argument("--cache_maxsize", type=int, default=170, help="LRU demo cache size in host RAM")
    parser.add_argument("--region_labels", type=str, default=None, help="Optional SAM3 region labels .pt")
    parser.add_argument("--w_region", type=float, default=0.0)
    parser.add_argument("--val_demos_per_task", type=int, default=2)
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--max_updates", type=int, default=6000)
    parser.add_argument("--warmup_updates", type=int, default=300)
    parser.add_argument("--lr_lora", type=float, default=2e-5)
    parser.add_argument("--lr_downstream", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--w_pred", type=float, default=1.0)
    parser.add_argument("--w_sub", type=float, default=0.10)
    parser.add_argument("--w_var", type=float, default=0.25)
    parser.add_argument("--w_attn_ent", type=float, default=0.01)
    parser.add_argument("--no_detach_target_z", action="store_true", default=False)
    parser.add_argument("--feat_noise_std", type=float, default=0.02)
    parser.add_argument("--state_noise_std", type=float, default=0.01)
    parser.add_argument("--eval_every", type=int, default=300)
    parser.add_argument("--log_every", type=int, default=25)
    parser.add_argument("--save_steps", type=str, default="", help="Comma-separated milestone steps to snapshot as ckpt_<step>.pt")
    parser.add_argument("--grad_ckpt", action="store_true", default=False)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--swanlab_project", type=str, default="dots2_libero")
    parser.add_argument("--swanlab_name", type=str, default=None)
    parser.add_argument("--swanlab_id", type=str, default=None)
    parser.add_argument("--no_swanlab", action="store_true", default=False)
    args = parser.parse_args()

    os.makedirs(args.run_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda:0")

    train_demos, val_demos, norm_stats = load_libero_meta_and_stats(
        args.dataset_dir, val_demos_per_task=args.val_demos_per_task
    )
    train_ds = CachedLiberoDataset(
        train_demos, args.cache_dir, norm_stats,
        stride=args.stride, window_dt=args.window_dt, action_horizon=8,
        cache_maxsize=args.cache_maxsize, region_labels_path=args.region_labels,
    )
    val_ds = CachedLiberoDataset(
        val_demos, args.cache_dir, norm_stats,
        stride=args.stride, window_dt=args.window_dt, action_horizon=8,
        cache_maxsize=1,
    )
    print(
        f"Cached LIBERO-Spatial ready: train={len(train_ds)} windows (stride={args.stride}, dt={args.window_dt}, "
        f"region_keys={len(train_ds.region_labels)}, {len(train_demos)} demos), val={len(val_ds)} windows ({len(val_demos)} demos)",
        flush=True,
    )

    with open(os.path.join(args.run_dir, "norm_stats.json"), "w") as f:
        json.dump(norm_stats.to_dict(), f, indent=2)

    train_sampler = ChunkedDemoSampler(train_ds, num_chunks=args.num_chunks, seed=args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.microbatch, sampler=train_sampler, drop_last=True, num_workers=0, pin_memory=True, collate_fn=collate_cached)
    val_loader = DataLoader(val_ds, batch_size=args.microbatch, shuffle=False, drop_last=False, num_workers=0, pin_memory=True, collate_fn=collate_cached)

    vlm = WAMQwenLoRABackbone(lora_r=32, gradient_checkpointing=args.grad_ckpt, dtype=torch.bfloat16).to(device)
    downstream = Dots2Downstream(num_views=2, state_dim=8, action_dim=7, action_horizon=8).to(device, dtype=torch.bfloat16)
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
    print(f"Trainable params: LoRA={sum(p.numel() for p in lora_params)/1e6:.2f}M, Downstream={sum(p.numel() for p in down_params)/1e6:.2f}M", flush=True)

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
            config={**vars(args), "train_windows": len(train_ds), "val_windows": len(val_ds)},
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

    save_steps = {int(s.strip()) for s in args.save_steps.split(",") if s.strip()}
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
        "ag_mass": 0.0,
    }

    vlm.train()
    downstream.train()
    optimizer.zero_grad(set_to_none=True)

    train_iter = iter(train_loader)
    try:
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

            # Light feature/proprio noise prevents memorizing static cached frames (sim & real agnostic)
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

            ag_m = float(out["attn_weights"][:, :, :576].detach().float().sum(dim=-1).mean().item())
            for k in acc_metrics:
                if k == "region_valid_count":
                    acc_metrics[k] += m[k]
                elif k == "ag_mass":
                    acc_metrics[k] += ag_m / args.grad_accum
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
                        "upd_per_s": round(ups, 3),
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
                                "train/ag_mass": rec["ag_mass"],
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
                        f"pred={rec['loss_pred']:.4f} reg={rec['loss_region']:.3f}(n={int(rec['region_valid_count'])}) "
                        f"z_std={rec['z_std']:.3f} z_cos={rec['z_cos_sim']:.3f} H={rec['attn_entropy']:.2f} ag={rec['ag_mass']:.2f} "
                        f"gnorm={rec['grad_norm']:.2f} ({rec['upd_per_s']:.3f} upd/s, {rec['peak_gb']:.2f}GB)",
                        flush=True,
                    )

                acc_metrics = {k: 0.0 for k in acc_metrics}

                if update_step in save_steps:
                    snap_p = os.path.join(args.run_dir, f"ckpt_{update_step}.pt")
                    save_checkpoint(
                        snap_p,
                        vlm, downstream, optimizer, scheduler, update_step, best_val_flow, vars(args), norm_stats,
                    )
                    print(f"  >>> [SNAPSHOT @ {update_step}] saved to {snap_p}", flush=True)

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
                                "val/ag_mass": val_res["val_ag_mass"],
                                "val/action_mae": val_res["val_action_mae"],
                                "val/pos_mae": val_res["val_pos_mae"],
                                "val/rot_mae": val_res["val_rot_mae"],
                                "val/gripper_mae": val_res["val_gripper_mae"],
                            },
                            step=update_step,
                        )
                    print(
                        f"  >>> [VAL @ {update_step}] flow={val_res['val_loss_flow']:.4f} "
                        f"pred={val_res['val_loss_pred']:.4f} z_std={val_res['val_z_std']:.3f} "
                        f"z_cos={val_res['val_z_cos_sim']:.3f} H={val_res['val_attn_entropy']:.2f} ag={val_res['val_ag_mass']:.2f} "
                        f"MAE={val_res['val_action_mae']:.4f} "
                        f"(pos={val_res['val_pos_mae']:.4f}, rot={val_res['val_rot_mae']:.4f}, grip={val_res['val_gripper_mae']:.4f})",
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
    finally:
        if swanlab_run is not None:
            swanlab.finish()


if __name__ == "__main__":
    main()
