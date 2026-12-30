"""Generate exact MuJoCo GT sparse region masks for LIBERO-Spatial CrossViewTaskReadout (§3.4).

Replays a small subset of training demonstrations (e.g., 4 demos/task = 40 demos total)
in MuJoCo OffScreenRenderEnv with segmentation rendering enabled, extracting exact
24x24 patch masks for:
  - role 0 (obj): target black bowl (`akita_black_bowl_1`, distinct from distractor `akita_black_bowl_2`)
  - role 1 (dst): target plate (`plate_1`)
across both `agentview` and `robot0_eye_in_hand` views (flattened to [2, 1152]).

Matches JEPA Dots 2 paper (§3.4):
  - Roles lacking a visible target in both views are marked invalid (`valid=False`)
  - Saved keyed by (instruction, demo_key) for order-independent dataset lookup.
  - Also saves sanity-check RGB+mask overlay PNGs to verify alignment.
"""

import argparse
import glob
import json
import os
import time

import h5py
import imageio
import numpy as np
import torch
import torch.nn.functional as F
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv


def _geom_ids_for_prefix(sim, body_prefix: str) -> set[int]:
    model = sim.model
    gids = set()
    for gid in range(model.ngeom):
        bid = int(model.geom_bodyid[gid])
        bname = model.body_id2name(bid)
        if bname is not None and bname.startswith(body_prefix):
            gids.add(gid)
    return gids


def _mask_to_24x24(mask_hw: np.ndarray, grid_size: int = 24) -> np.ndarray:
    """Downsample [H, W] binary mask to [24*24] binary uint8 mask."""
    if not mask_hw.any():
        return np.zeros((grid_size * grid_size,), dtype=np.uint8)
    t = torch.from_numpy(mask_hw.astype(np.float32)).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
    # Area interpolation preserves small visible objects reliably
    pooled = F.interpolate(t, size=(grid_size, grid_size), mode="area")[0, 0]  # [24, 24]
    out = (pooled > 0.02).numpy().astype(np.uint8)
    if not out.any():
        # Fallback: mark peak patch if object is visible but tiny
        idx = int(pooled.argmax().item())
        out.reshape(-1)[idx] = 1
    return out.reshape(-1)


def _save_overlay(rgb_u8: np.ndarray, obj_mask_hw: np.ndarray, dst_mask_hw: np.ndarray, path: str):
    vis = rgb_u8.astype(np.float32).copy()
    if obj_mask_hw.any():
        vis[obj_mask_hw] = vis[obj_mask_hw] * 0.45 + np.array([255.0, 40.0, 40.0]) * 0.55
    if dst_mask_hw.any():
        vis[dst_mask_hw] = vis[dst_mask_hw] * 0.45 + np.array([40.0, 255.0, 80.0]) * 0.55
    imageio.imwrite(path, np.clip(vis, 0, 255).astype(np.uint8))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--bddl_root", required=True)
    parser.add_argument("--out_pt", required=True)
    parser.add_argument("--overlay_dir", default="")
    parser.add_argument("--demos_per_task", type=int, default=4, help="Number of training demos to label per task")
    parser.add_argument("--frame_stride", type=int, default=2, help="Label every k-th frame (2 -> 10Hz, fast & dense)")
    parser.add_argument("--resolution", type=int, default=128)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out_pt)), exist_ok=True)
    if args.overlay_dir:
        os.makedirs(args.overlay_dir, exist_ok=True)

    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    lang_to_task = {}
    for tid in range(suite.n_tasks):
        t = suite.get_task(tid)
        lang_to_task[str(t.language)] = (tid, os.path.join(args.bddl_root, t.problem_folder, t.bddl_file))

    files = sorted(glob.glob(os.path.join(args.dataset_dir, "*.hdf5")))
    assert len(files) > 0, f"No hdf5 files in {args.dataset_dir}"

    labels = {}
    total_frames = 0
    total_valid_obj = 0
    total_valid_dst = 0
    t0 = time.time()

    for fi, fp in enumerate(files):
        with h5py.File(fp, "r") as h:
            pinfo = json.loads(h["data"].attrs["problem_info"])
            instruction = str(pinfo["language_instruction"])
            assert instruction in lang_to_task, f"Unknown instruction: {instruction}"
            tid, bddl_path = lang_to_task[instruction]
            demo_keys = sorted(h["data"].keys(), key=lambda s: int(s.split("_")[-1]))
            chosen_keys = demo_keys[: args.demos_per_task]

            env = OffScreenRenderEnv(
                bddl_file_name=bddl_path,
                camera_heights=args.resolution,
                camera_widths=args.resolution,
            )
            env.reset()
            obj_gids = _geom_ids_for_prefix(env.sim, "akita_black_bowl_1")
            dst_gids = _geom_ids_for_prefix(env.sim, "plate_1")
            assert len(obj_gids) > 0 and len(dst_gids) > 0, (
                f"Failed to find geom IDs for task {tid}: obj={obj_gids}, dst={dst_gids}"
            )

            for di, dk in enumerate(chosen_keys):
                d = h["data"][dk]
                states = d["states"][:]  # [T, state_dim]
                T = len(states)
                frame_indices = list(range(0, T, args.frame_stride))
                masks_arr = np.zeros((len(frame_indices), 2, 1152), dtype=np.uint8)
                valid_arr = np.zeros((len(frame_indices), 2), dtype=np.bool_)

                for idx_f, t_step in enumerate(frame_indices):
                    env.sim.set_state_from_flattened(states[t_step])
                    env.sim.forward()

                    # MuJoCo segmentation returns [H, W, 2] (channel 0: objtype, channel 1: objid; geom objtype=5)
                    # Rotate 180 deg [::-1, ::-1] to match _preprocess_libero_img upright orientation
                    seg_ag = env.sim.render(
                        width=args.resolution, height=args.resolution,
                        camera_name="agentview", segmentation=True,
                    )[::-1, ::-1]
                    seg_wr = env.sim.render(
                        width=args.resolution, height=args.resolution,
                        camera_name="robot0_eye_in_hand", segmentation=True,
                    )[::-1, ::-1]

                    ag_obj = (seg_ag[..., 0] == 5) & np.isin(seg_ag[..., 1], list(obj_gids))
                    wr_obj = (seg_wr[..., 0] == 5) & np.isin(seg_wr[..., 1], list(obj_gids))
                    ag_dst = (seg_ag[..., 0] == 5) & np.isin(seg_ag[..., 1], list(dst_gids))
                    wr_dst = (seg_wr[..., 0] == 5) & np.isin(seg_wr[..., 1], list(dst_gids))

                    m_obj = np.concatenate([_mask_to_24x24(ag_obj), _mask_to_24x24(wr_obj)], axis=0)
                    m_dst = np.concatenate([_mask_to_24x24(ag_dst), _mask_to_24x24(wr_dst)], axis=0)

                    masks_arr[idx_f, 0] = m_obj
                    masks_arr[idx_f, 1] = m_dst
                    valid_arr[idx_f, 0] = bool(m_obj.any())
                    valid_arr[idx_f, 1] = bool(m_dst.any())

                    if args.overlay_dir and fi < 3 and di == 0 and idx_f in (0, len(frame_indices) // 2):
                        rgb_ag = env.sim.render(
                            width=args.resolution, height=args.resolution, camera_name="agentview"
                        )[::-1, ::-1]
                        rgb_wr = env.sim.render(
                            width=args.resolution, height=args.resolution, camera_name="robot0_eye_in_hand"
                        )[::-1, ::-1]
                        _save_overlay(rgb_ag, ag_obj, ag_dst, os.path.join(args.overlay_dir, f"t{tid:02d}_{dk}_f{t_step:03d}_ag.png"))
                        _save_overlay(rgb_wr, wr_obj, wr_dst, os.path.join(args.overlay_dir, f"t{tid:02d}_{dk}_f{t_step:03d}_wr.png"))

                labels[(instruction, dk)] = {
                    "frame_indices": torch.tensor(frame_indices, dtype=torch.int32),
                    "masks": torch.from_numpy(masks_arr),  # uint8 [N_f, 2, 1152]
                    "valid": torch.from_numpy(valid_arr),  # bool [N_f, 2]
                }
                total_frames += len(frame_indices)
                total_valid_obj += int(valid_arr[:, 0].sum())
                total_valid_dst += int(valid_arr[:, 1].sum())

            env.close()
        print(
            f"[Task {fi+1:2d}/{len(files)}] tid={tid} done ({len(chosen_keys)} demos), "
            f"total_frames={total_frames}, valid_obj={total_valid_obj}, valid_dst={total_valid_dst}, "
            f"elapsed={time.time()-t0:.1f}s",
            flush=True,
        )

    torch.save(
        {
            "meta": {
                "demos_per_task": args.demos_per_task,
                "frame_stride": args.frame_stride,
                "total_frames": total_frames,
                "total_valid_obj": total_valid_obj,
                "total_valid_dst": total_valid_dst,
            },
            "labels": labels,
        },
        args.out_pt,
    )
    print(f"Saved GT region labels to {args.out_pt} ({os.path.getsize(args.out_pt)/1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
