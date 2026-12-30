"""Offline V-JEPA 2.1 feature caching for SO-101 dataset (5Hz grid, 3 cameras by default).

Caches frozen V-JEPA 2.1 ViT-L/16 384 blocks 17 & 23 (BF16) per episode onto disk
so A4000 training skips V-JEPA forward passes (5-10x faster training, ~2.5 GB VRAM).
"""

import argparse
import json
import os
import sys
import time
import numpy as np
import pyarrow.parquet as pq
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.lerobot_v21_dataset import _decode_frames_pyav
from models.backbones import FrozenVJEPA21Backbone


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="/home/zju/lerobot_datasets/1225_1228_1229_3cam_v21")
    parser.add_argument("--out_dir", default="/home/zju/robotdata/dots2_cache_vjepa_1225_1228_1229_3cam_5hz")
    parser.add_argument(
        "--cameras",
        default="observation.images.camera1,observation.images.camera3,observation.images.camera4",
        help="Comma-separated list of camera video keys",
    )
    parser.add_argument(
        "--reuse_2cam_dir",
        type=str,
        default=None,
        help="Optional existing 2-cam cache dir (first 2 cameras) to reuse and only encode remaining cameras",
    )
    parser.add_argument("--grid_dt", type=float, default=0.2)
    parser.add_argument("--batch_frames", type=int, default=16)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda:0")
    vjepa = FrozenVJEPA21Backbone(dtype=torch.bfloat16).to(device).eval()

    cameras = tuple(c.strip() for c in args.cameras.split(",") if c.strip())
    print(f"Caching {len(cameras)} cameras: {cameras} -> {args.out_dir}", flush=True)
    info = json.load(open(os.path.join(args.dataset, "meta", "info.json")))
    n_eps = info["total_episodes"]

    t_start = time.time()
    for ep in range(n_eps):
        out_p = os.path.join(args.out_dir, f"episode_{ep:06d}.pt")
        if os.path.exists(out_p):
            continue

        fp = os.path.join(args.dataset, "data", "chunk-000", f"episode_{ep:06d}.parquet")
        t = pq.read_table(fp, columns=["observation.source_time"])
        src_t = np.array(t["observation.source_time"].to_pylist(), dtype=np.float64)
        src_t = (src_t - src_t[0]) * 1e-9 if src_t[0] > 1e12 else (src_t - src_t[0])

        grid_times = np.arange(0.0, float(src_t[-1]) + 1e-6, args.grid_dt)
        idx_hi = np.clip(np.searchsorted(src_t, grid_times), 0, len(src_t) - 1)
        idx_lo = np.clip(idx_hi - 1, 0, len(src_t) - 1)
        best_idx = np.where(np.abs(src_t[idx_lo] - grid_times) < np.abs(src_t[idx_hi] - grid_times), idx_lo, idx_hi)
        uniq_frames = sorted(set(int(i) for i in best_idx))

        reused = None
        if args.reuse_2cam_dir and len(cameras) > 2:
            old_p = os.path.join(args.reuse_2cam_dir, f"episode_{ep:06d}.pt")
            if os.path.exists(old_p):
                old_d = torch.load(old_p, map_location="cpu", weights_only=True)
                if list(old_d["frame_indices"]) == uniq_frames and old_d["b17"].shape[1] == 2:
                    reused = old_d

        cams_to_encode = cameras[2:] if reused is not None else cameras

        cam_imgs = []
        for cam in cams_to_encode:
            vp = os.path.join(args.dataset, "videos", "chunk-000", cam, f"episode_{ep:06d}.mp4")
            frames = _decode_frames_pyav(vp, uniq_frames, image_size=384)
            cam_imgs.append(np.stack(frames, axis=0))  # [T_u, 3, 384, 384]
        imgs = torch.from_numpy(np.stack(cam_imgs, axis=1))  # [T_u, V_enc, 3, 384, 384]

        b17_list, b23_list = [], []
        with torch.inference_mode():
            for i in range(0, len(uniq_frames), args.batch_frames):
                batch_img = imgs[i : i + args.batch_frames].to(device, dtype=torch.bfloat16)
                b17, b23 = vjepa(batch_img)
                b17_list.append(b17.cpu())
                b23_list.append(b23.cpu())

        b17_new = torch.cat(b17_list, dim=0)
        b23_new = torch.cat(b23_list, dim=0)
        if reused is not None:
            b17_all = torch.cat([reused["b17"], b17_new], dim=1)
            b23_all = torch.cat([reused["b23"], b23_new], dim=1)
        else:
            b17_all = b17_new
            b23_all = b23_new

        assert b17_all.shape[1] == len(cameras), f"Expected {len(cameras)} views, got {b17_all.shape}"

        tmp_p = out_p + ".tmp"
        torch.save(
            {
                "cameras": list(cameras),
                "frame_indices": uniq_frames,
                "b17": b17_all,  # [T_u, V, 576, 1024] bf16
                "b23": b23_all,  # [T_u, V, 576, 1024] bf16
            },
            tmp_p,
        )
        os.replace(tmp_p, out_p)
        if (ep + 1) % 10 == 0 or ep == n_eps - 1:
            print(
                f"[{ep+1}/{n_eps}] cached {len(uniq_frames)} 5Hz frames x {len(cameras)} cams "
                f"(reused_2cam={reused is not None}, elapsed {time.time()-t_start:.1f}s)",
                flush=True,
            )


if __name__ == "__main__":
    main()
