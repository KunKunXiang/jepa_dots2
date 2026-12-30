"""Offline evaluation script for JEPA Dots 2 checkpoint on fixed val/test splits."""

import argparse
import json
import os
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.cached_dataset import CachedDots2Dataset
from data.lerobot_v21_dataset import NormStats
from losses.joint_loss import Dots2JointLoss
from models.backbones import WAMQwenLoRABackbone
from models.dots2 import Dots2Downstream
from train import collate_cached


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--split_json", default="/home/zju/lerobot_datasets/dots2_so101/data_meta/split_1225_v1.json")
    parser.add_argument("--cache_dir", default="/home/zju/lerobot_datasets/dots2_so101/cache_vjepa_1225_5hz")
    parser.add_argument("--split_name", choices=["val", "test"], default="test")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    norm_stats = NormStats.from_dict(ckpt["norm_stats"])
    split = json.load(open(args.split_json))

    ds = CachedDots2Dataset(split["dataset"], args.cache_dir, split[args.split_name], norm_stats)
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=2, collate_fn=collate_cached)

    num_views = int(ckpt.get("args", {}).get("num_views", 2))
    vlm = WAMQwenLoRABackbone(lora_r=32, gradient_checkpointing=False, dtype=torch.bfloat16).to(device)
    downstream = Dots2Downstream(num_views=num_views, state_dim=6, action_dim=6, action_horizon=8).to(device, dtype=torch.bfloat16)

    # Load trained LoRA + downstream weights
    vlm_params = dict(vlm.named_parameters())
    for k, v in ckpt["lora_state_dict"].items():
        vlm_params[k].data.copy_(v.to(device=device, dtype=vlm_params[k].dtype))
    downstream.load_state_dict(ckpt["downstream_state_dict"], strict=True)
    vlm.eval()
    downstream.eval()

    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)

    errs_all = []
    errs_step01 = []
    for batch in loader:
        b17_prev = batch["b17_prev"].to(device, dtype=torch.bfloat16)
        b23_prev = batch["b23_prev"].to(device, dtype=torch.bfloat16)
        b17_cur = batch["b17_cur"].to(device, dtype=torch.bfloat16)
        b23_cur = batch["b23_cur"].to(device, dtype=torch.bfloat16)
        state_prev = batch["state_prev"].to(device, dtype=torch.bfloat16)
        state_cur = batch["state_cur"].to(device, dtype=torch.bfloat16)
        actions_8 = batch["actions_8"]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            inst_hidden, inst_mask = vlm.encode_instruction_with_vision(b23_cur, batch["instructions"])
            ctx = downstream.build_context(
                b17_prev, b23_prev, b17_cur, b23_cur, state_prev, state_cur, inst_hidden, inst_mask=inst_mask
            )
            noise = torch.randn(actions_8.shape, generator=gen, device=device, dtype=torch.bfloat16)
            pred_norm = downstream.sample_actions_euler(ctx["H"], ctx["G"], num_steps=8, noise=noise)

        pred_rad = norm_stats.denormalize_action(pred_norm.float().cpu().numpy())
        gt_rad = norm_stats.denormalize_action(actions_8.numpy())
        abs_err = np.abs(pred_rad - gt_rad)  # [B, 8, 6]
        errs_all.append(abs_err.reshape(-1, 6))
        errs_step01.append(abs_err[:, :2, :].reshape(-1, 6))

    all_e = np.concatenate(errs_all, axis=0)
    s01_e = np.concatenate(errs_step01, axis=0)
    print(f"=== Offline Eval ({args.split_name}, {len(ds)} windows, ckpt update={ckpt['update_step']}) ===")
    print("Per-joint MAE all 8 steps (rad):", np.round(all_e.mean(0), 4), f"| mean={all_e.mean():.4f} rad ({np.degrees(all_e.mean()):.2f} deg)")
    print("Per-joint MAE exec 2 steps (rad):", np.round(s01_e.mean(0), 4), f"| mean={s01_e.mean():.4f} rad ({np.degrees(s01_e.mean()):.2f} deg)")


if __name__ == "__main__":
    main()
