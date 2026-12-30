"""Offline V-JEPA 2.1 5Hz (stride=4) feature caching for LIBERO-Spatial.

Caches frozen V-JEPA 2.1 ViT-L/16 384 blocks 17 & 23 (BF16) on every 4th frame (0, 4, 8, ...)
for all 10 tasks x 50 demos = 500 demos (~15,600 dual-view frames, ~73 GB, ~15 min on A4000).
Matches closed-loop replan_steps=4 (5Hz visual replanning, 20Hz 8-step action chunks).
"""

import argparse
import glob
import json
import os
import sys
import time

import h5py
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.libero_hdf5_dataset import _preprocess_libero_img
from models.backbones import FrozenVJEPA21Backbone


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", default="/home/zju/dots2_so101/libero_sim/datasets/libero_spatial")
    parser.add_argument("--out_dir", default="/home/zju/dots2_so101/cache_vjepa_libero_spatial_5hz")
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--batch_frames", type=int, default=16)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda:0")
    vjepa = FrozenVJEPA21Backbone(dtype=torch.bfloat16).to(device).eval()

    files = sorted(glob.glob(os.path.join(args.dataset_dir, "*.hdf5")))
    assert len(files) > 0, f"No hdf5 files in {args.dataset_dir}"

    t_start = time.time()
    done_demos = 0
    total_frames_cached = 0

    for task_idx, fp in enumerate(files):
        with h5py.File(fp, "r") as h:
            demo_keys = sorted(h["data"].keys(), key=lambda s: int(s.split("_")[-1]))
            for di, dk in enumerate(demo_keys):
                out_p = os.path.join(args.out_dir, f"task{task_idx:02d}_demo{di:03d}.pt")
                if os.path.exists(out_p):
                    done_demos += 1
                    continue

                d = h["data"][dk]
                ag = d["obs"]["agentview_rgb"][:]
                wr = d["obs"]["eye_in_hand_rgb"][:]
                T = len(ag)
                frame_indices = list(range(0, T, args.stride))

                imgs_np = np.stack(
                    [
                        np.stack([_preprocess_libero_img(ag[fi], 384), _preprocess_libero_img(wr[fi], 384)], axis=0)
                        for fi in frame_indices
                    ],
                    axis=0,
                )  # [T_u, 2, 3, 384, 384]
                imgs = torch.from_numpy(imgs_np)

                b17_list, b23_list = [], []
                with torch.inference_mode():
                    for i in range(0, len(frame_indices), args.batch_frames):
                        batch_img = imgs[i : i + args.batch_frames].to(device, dtype=torch.bfloat16)
                        b17, b23 = vjepa(batch_img)
                        b17_list.append(b17.cpu())
                        b23_list.append(b23.cpu())

                torch.save(
                    {
                        "frame_indices": frame_indices,
                        "b17": torch.cat(b17_list, dim=0),  # [T_u, 2, 576, 1024] bf16
                        "b23": torch.cat(b23_list, dim=0),  # [T_u, 2, 576, 1024] bf16
                    },
                    out_p,
                )
                done_demos += 1
                total_frames_cached += len(frame_indices)

        print(
            f"[Task {task_idx+1:2d}/{len(files)}] done_demos={done_demos}/500, "
            f"frames_cached={total_frames_cached}, elapsed={time.time()-t_start:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
