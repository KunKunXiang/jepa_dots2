"""Generate sparse SAM 3.1 2D region masks (object=small bowl, destination=white plate)
for LIBERO-Spatial training demos (dual-view: agentview + wrist).

Two-stage CLI so HDF5 reading (lerobot env) and SAM 3.1 inference (sam3 env) run cleanly
without mixing conda environments:
  1) lerobot env: python label_regions_libero_sam3.py export --dataset_dir ... --tmp_dir ...
  2) sam3 env:    python label_regions_libero_sam3.py label  --tmp_dir ... --out_path ...
"""

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

SAM3_BASE = Path("/home/zju/sam3.1")
CHECKPOINT_PATH = str(SAM3_BASE / "checkpoints" / "sam3.1" / "sam3.1_multiplex.pt")
BPE_PATH = str(SAM3_BASE / "sam3" / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz")


def mask_to_patch24(mask_384: np.ndarray, min_frac: float = 0.12) -> np.ndarray:
    """Convert [384, 384] bool mask to [576] float32 (24x24 patch grid)."""
    grid = mask_384.astype(np.float32).reshape(24, 16, 24, 16).mean(axis=(1, 3))
    patch_bin = (grid >= min_frac).astype(np.float32)
    if patch_bin.sum() == 0 and mask_384.sum() >= 16:
        idx = int(np.argmax(grid))
        patch_bin.reshape(-1)[idx] = 1.0
    return patch_bin.reshape(-1)


def pick_best_mask(output: dict, min_area: int = 40, max_area: int = 45000) -> tuple[np.ndarray | None, float]:
    if output is None or output.get("masks") is None:
        return None, 0.0
    masks = output["masks"]
    scores = output.get("scores", None)
    if isinstance(masks, torch.Tensor):
        masks = masks.detach().float().cpu().numpy()
    if isinstance(scores, torch.Tensor):
        scores = scores.detach().float().cpu().numpy()
    if masks.ndim == 4:
        masks = masks[:, 0]
    if masks.shape[0] == 0:
        return None, 0.0

    best_m, best_s = None, -1.0
    for i in range(masks.shape[0]):
        m = masks[i] > 0.5
        area = int(m.sum())
        if area < min_area or area > max_area:
            continue
        s = float(scores[i]) if scores is not None and i < len(scores) else 1.0
        if s > best_s:
            best_s = s
            best_m = m
    return best_m, max(0.0, best_s)


def pick_disambiguated_target_bowl(
    output: dict,
    diff_map_384: np.ndarray,
    exclude_mask: np.ndarray | None = None,
    min_area: int = 40,
    max_area: int = 25000,
    min_diff: float = 10.0,
) -> tuple[np.ndarray | None, float]:
    """Select the SINGLE candidate bowl mask that actually moved between pre-grasp and post-lift/end.

    Uses only RGB change (no simulator GT): the target bowl disappears from its initial location
    after being picked up, whereas distractor bowls and ramekins remain stationary.
    """
    if output is None or output.get("masks") is None:
        return None, 0.0
    masks = output["masks"]
    scores = output.get("scores", None)
    if isinstance(masks, torch.Tensor):
        masks = masks.detach().float().cpu().numpy()
    if isinstance(scores, torch.Tensor):
        scores = scores.detach().float().cpu().numpy()
    if masks.ndim == 4:
        masks = masks[:, 0]
    if masks.shape[0] == 0:
        return None, 0.0

    best_m, best_diff = None, -1.0
    for i in range(masks.shape[0]):
        m = masks[i] > 0.5
        area = int(m.sum())
        if area < min_area or area > max_area:
            continue
        if exclude_mask is not None:
            inter = int((m & exclude_mask).sum())
            if inter / max(1, area) > 0.5:
                continue
        mean_diff = float(diff_map_384[m].mean())
        if mean_diff > best_diff:
            best_diff = mean_diff
            best_m = m

    if best_m is None or best_diff < min_diff:
        return None, max(0.0, best_diff)
    return best_m, best_diff


def pick_center_bowl(
    output: dict,
    exclude_mask: np.ndarray | None = None,
    min_area: int = 60,
    max_area: int = 45000,
    max_center_dist: float = 110.0,
) -> np.ndarray | None:
    """For wrist view near grasp: pick the single candidate bowl closest to the gripper/image center."""
    if output is None or output.get("masks") is None:
        return None
    masks = output["masks"]
    if isinstance(masks, torch.Tensor):
        masks = masks.detach().float().cpu().numpy()
    if masks.ndim == 4:
        masks = masks[:, 0]
    if masks.shape[0] == 0:
        return None

    best_m, best_dist = None, float("inf")
    for i in range(masks.shape[0]):
        m = masks[i] > 0.5
        area = int(m.sum())
        if area < min_area or area > max_area:
            continue
        if exclude_mask is not None:
            inter = int((m & exclude_mask).sum())
            if inter / max(1, area) > 0.5:
                continue
        ys, xs = np.nonzero(m)
        cy, cx = float(ys.mean()), float(xs.mean())
        dist = float(np.hypot(cx - 192.0, cy - 192.0))
        if dist < best_dist:
            best_dist = dist
            best_m = m
    if best_m is None or best_dist > max_center_dist:
        return None
    return best_m


def save_overlay(img: Image.Image, m_obj: np.ndarray | None, m_dst: np.ndarray | None, out_path: str):
    arr = np.array(img, dtype=np.float32)
    if m_obj is not None:
        arr[m_obj] = arr[m_obj] * 0.45 + np.array([255, 50, 50], dtype=np.float32) * 0.55
    if m_dst is not None:
        arr[m_dst] = arr[m_dst] * 0.55 + np.array([40, 210, 255], dtype=np.float32) * 0.45
    vis = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(vis)
    for g in range(16, 384, 16):
        draw.line([(g, 0), (g, 384)], fill=(80, 80, 80), width=1)
        draw.line([(0, g), (384, g)], fill=(80, 80, 80), width=1)
    vis.save(out_path)


def run_export(args):
    import h5py

    os.makedirs(args.tmp_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.dataset_dir, "*.hdf5")))
    assert len(files) > 0, f"No .hdf5 files found in {args.dataset_dir}"

    records = []  # (task_idx, demo_idx, frame_idx, phase: 0=early_pre, 1=near_grasp, 2=post_lift)
    ag_list, wr_list, diff_list = [], [], []
    t0 = time.time()

    for task_idx, fp in enumerate(files):
        with h5py.File(fp, "r") as h:
            demo_keys = sorted(h["data"].keys(), key=lambda s: int(s.split("_")[-1]))
            n_val = min(args.val_demos_per_task, max(1, len(demo_keys) // 10))
            n_train = len(demo_keys) - n_val
            for di in range(n_train):
                d = h["data"][demo_keys[di]]
                ag = d["obs"]["agentview_rgb"][:]
                wr = d["obs"]["eye_in_hand_rgb"][:]
                ac = d["actions"][:]
                T = len(ag)
                if T <= 20:
                    continue

                close_idx = np.where(ac[:, 6] > 0.5)[0]
                t_grasp = int(close_idx[0]) if len(close_idx) else T // 3
                t_grasp = max(12, min(t_grasp, T - 16))
                t_lift = min(T - 1, t_grasp + 24)
                t_end = T - 1

                # Motion-diff reference in upright 128x128: min diff against post-lift & end
                # (immune to transient arm occlusion over distractor bowls)
                ag0 = ag[4][::-1, ::-1].astype(np.float32)
                ag_lift = ag[t_lift][::-1, ::-1].astype(np.float32)
                ag_end = ag[t_end][::-1, ::-1].astype(np.float32)
                diff_ref = np.minimum(
                    np.abs(ag_lift - ag0).mean(axis=-1),
                    np.abs(ag_end - ag0).mean(axis=-1),
                ).astype(np.float16)

                # Pre-grasp frames (4): target bowl undisturbed at initial location
                pre_end = max(8, t_grasp - 4)
                pre_frames = sorted(set(int(x) for x in np.linspace(4, pre_end, 4)))
                # Post-lift frames (2): supervise destination (plate) during carry/place
                post_start = min(T - 9, t_grasp + 16)
                post_end = max(post_start, T - 9)
                post_frames = sorted(set(int(x) for x in np.linspace(post_start, post_end, 2)))

                for j, fi in enumerate(pre_frames):
                    phase = 1 if (j == len(pre_frames) - 1 and (t_grasp - fi) <= 12) else 0
                    records.append((task_idx, di, fi, phase))
                    ag_list.append(np.ascontiguousarray(ag[fi][::-1, ::-1]))
                    wr_list.append(np.ascontiguousarray(wr[fi][::-1, ::-1]))
                    diff_list.append(diff_ref)
                for fi in post_frames:
                    if fi in pre_frames:
                        continue
                    records.append((task_idx, di, fi, 2))
                    ag_list.append(np.ascontiguousarray(ag[fi][::-1, ::-1]))
                    wr_list.append(np.ascontiguousarray(wr[fi][::-1, ::-1]))
                    diff_list.append(diff_ref)

    np.savez(
        os.path.join(args.tmp_dir, "keyframes.npz"),
        records=np.array(records, dtype=np.int32),
        ag=np.stack(ag_list, axis=0),
        wr=np.stack(wr_list, axis=0),
        diff=np.stack(diff_list, axis=0),
    )
    print(f"Exported {len(records)} disambiguated keyframes ({len(files)} tasks) in {time.time()-t0:.1f}s -> {args.tmp_dir}/keyframes.npz", flush=True)


def run_label(args):
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    npz_path = os.path.join(args.tmp_dir, "keyframes.npz")
    data = np.load(npz_path)
    records = data["records"]
    ag_all = data["ag"]
    wr_all = data["wr"]
    diff_all = data["diff"]
    N = len(records)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_path)), exist_ok=True)
    os.makedirs(args.overlay_dir, exist_ok=True)

    t0 = time.time()
    model = build_sam3_image_model(
        bpe_path=BPE_PATH,
        checkpoint_path=CHECKPOINT_PATH,
        device="cuda",
        eval_mode=True,
        load_from_HF=False,
        enable_segmentation=True,
        enable_inst_interactivity=False,
        compile=False,
    )
    processor = Sam3Processor(model, device="cuda", confidence_threshold=0.22)
    print(f"SAM 3.1 loaded in {time.time()-t0:.1f}s; labeling {N} disambiguated dual-view instants...", flush=True)

    labels = {}
    stats = {"total": 0, "ag_obj": 0, "wr_obj": 0, "ag_dst": 0, "wr_dst": 0, "obj_vis": 0, "dst_vis": 0}
    overlay_tasks_done = set()

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(N):
            task_idx, demo_idx, fi, phase = (
                int(records[i, 0]),
                int(records[i, 1]),
                int(records[i, 2]),
                int(records[i, 3]),
            )
            diff_384 = np.asarray(
                Image.fromarray(diff_all[i].astype(np.float32)).resize((384, 384), Image.BILINEAR),
                dtype=np.float32,
            )
            m_obj_views, m_dst_views = [], []
            raw_vis = {}

            for vname, raw_img in [("ag", ag_all[i]), ("wr", wr_all[i])]:
                pil = Image.fromarray(raw_img).resize((384, 384), Image.BICUBIC)
                st = processor.set_image(pil)

                processor.confidence_threshold = 0.25
                m_dst, _ = pick_best_mask(processor.set_text_prompt("white plate", st))
                if m_dst is None:
                    m_dst, _ = pick_best_mask(processor.set_text_prompt("plate", st))

                m_obj = None
                if vname == "ag" and phase in (0, 1):
                    # Pre-grasp agentview: pick the SINGLE bowl that moved (disambiguated by RGB diff)
                    processor.confidence_threshold = 0.20
                    m_obj, _ = pick_disambiguated_target_bowl(
                        processor.set_text_prompt("small bowl", st), diff_384, exclude_mask=m_dst
                    )
                    if m_obj is None:
                        processor.confidence_threshold = 0.16
                        m_obj, _ = pick_disambiguated_target_bowl(
                            processor.set_text_prompt("bowl", st), diff_384, exclude_mask=m_dst
                        )
                elif vname == "wr" and phase == 1:
                    # Near-grasp wrist: target bowl is centered right in front of the gripper
                    processor.confidence_threshold = 0.22
                    m_obj = pick_center_bowl(processor.set_text_prompt("small bowl", st), exclude_mask=m_dst)
                    if m_obj is None:
                        processor.confidence_threshold = 0.18
                        m_obj = pick_center_bowl(processor.set_text_prompt("bowl", st), exclude_mask=m_dst)

                p_obj = mask_to_patch24(m_obj) if m_obj is not None else np.zeros(576, dtype=np.float32)
                p_dst = mask_to_patch24(m_dst) if m_dst is not None else np.zeros(576, dtype=np.float32)
                m_obj_views.append(p_obj)
                m_dst_views.append(p_dst)
                raw_vis[vname] = (pil, m_obj, m_dst)

            if m_obj_views[0].sum() > 0: stats["ag_obj"] += 1
            if m_obj_views[1].sum() > 0: stats["wr_obj"] += 1
            if m_dst_views[0].sum() > 0: stats["ag_dst"] += 1
            if m_dst_views[1].sum() > 0: stats["wr_dst"] += 1

            mask_obj = np.concatenate(m_obj_views, axis=0)  # [1152]
            mask_dst = np.concatenate(m_dst_views, axis=0)  # [1152]
            vis_obj = bool(mask_obj.sum() > 0)
            vis_dst = bool(mask_dst.sum() > 0)
            stats["total"] += 1
            if vis_obj: stats["obj_vis"] += 1
            if vis_dst: stats["dst_vis"] += 1

            labels[(task_idx, demo_idx, fi)] = {
                "mask": torch.from_numpy(np.stack([mask_obj, mask_dst], axis=0)),  # [2, 1152]
                "valid": torch.tensor([vis_obj, vis_dst], dtype=torch.bool),
            }

            if demo_idx == 0 and phase == 0 and task_idx not in overlay_tasks_done:
                for vname in ("ag", "wr"):
                    pil, mo, md = raw_vis[vname]
                    save_overlay(pil, mo, md, os.path.join(args.overlay_dir, f"t{task_idx:02d}_d000_f{fi:03d}_{vname}.png"))
                overlay_tasks_done.add(task_idx)

            if (i + 1) % 250 == 0 or (i + 1) == N:
                elapsed = time.time() - t0
                rate = (i + 1) / max(elapsed, 1e-6)
                print(f"[{i+1:4d}/{N}] {rate:.1f} inst/s | stats={stats}", flush=True)

    torch.save({"stats": stats, "labels": labels}, args.out_path)
    print(f"Saved {len(labels)} LIBERO SAM3 region labels to {args.out_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export")
    p_exp.add_argument("--dataset_dir", default="/home/zju/dots2_so101/libero_sim/datasets/libero_spatial")
    p_exp.add_argument("--tmp_dir", default="/home/zju/dots2_so101/data_meta/tmp_libero_sam3")
    p_exp.add_argument("--val_demos_per_task", type=int, default=2)
    p_exp.add_argument("--frames_per_demo", type=int, default=6)

    p_lab = sub.add_parser("label")
    p_lab.add_argument("--tmp_dir", default="/home/zju/dots2_so101/data_meta/tmp_libero_sam3")
    p_lab.add_argument("--out_path", default="/home/zju/dots2_so101/data_meta/region_labels_libero_spatial_sam3.pt")
    p_lab.add_argument("--overlay_dir", default="/home/zju/dots2_so101/data_meta/region_overlays_libero")

    args = parser.parse_args()
    if args.cmd == "export":
        run_export(args)
    else:
        run_label(args)


if __name__ == "__main__":
    main()
