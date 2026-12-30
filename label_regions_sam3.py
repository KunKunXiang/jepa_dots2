"""Auto-generate sparse 2D region masks (object=bread, destination=white plate on right)
using local SAM 3.1 for 20 train episodes of 1225 (12 instants/ep = 240 instants, 480 images).

Outputs:
- /home/zju/lerobot_datasets/dots2_so101/data_meta/region_labels_1225_sam3.pt
- /home/zju/lerobot_datasets/dots2_so101/data_meta/region_overlays/*.png (visual QA check)
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

# Load SAM 3.1 from /home/zju/sam3.1
SAM3_BASE = Path("/home/zju/sam3.1")
CHECKPOINT_PATH = str(SAM3_BASE / "checkpoints" / "sam3.1" / "sam3.1_multiplex.pt")
BPE_PATH = str(SAM3_BASE / "sam3" / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz")


def decode_pil_frames(video_path: str, frame_indices: list[int], image_size: int = 384) -> dict[int, Image.Image]:
    wanted = set(frame_indices)
    max_idx = max(wanted)
    out = {}
    cap = cv2.VideoCapture(video_path)
    idx = 0
    while idx <= max_idx:
        ret, bgr = cap.read()
        if not ret:
            break
        if idx in wanted:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            out[idx] = Image.fromarray(rgb).resize((image_size, image_size), Image.BICUBIC)
            if len(out) == len(wanted):
                break
        idx += 1
    cap.release()
    return out


def mask_to_patch24(mask_384: np.ndarray, min_frac: float = 0.12) -> np.ndarray:
    """Convert [384, 384] bool mask to [576] float32 (24x24 patch grid)."""
    # Reshape to [24, 16, 24, 16] and average over 16x16 patch
    grid = mask_384.astype(np.float32).reshape(24, 16, 24, 16).mean(axis=(1, 3))
    patch_bin = (grid >= min_frac).astype(np.float32)
    # If small object missed min_frac but had pixels, keep peak patch
    if patch_bin.sum() == 0 and mask_384.sum() >= 16:
        idx = np.argmax(grid)
        patch_bin.reshape(-1)[idx] = 1.0
    return patch_bin.reshape(-1)  # [576]


def pick_best_mask(
    output: dict,
    require_right_half: bool = False,
    require_bottom_half: bool = False,
) -> tuple[np.ndarray | None, float]:
    if output is None or "masks" not in output or output["masks"] is None:
        return None, 0.0
    masks = output["masks"]
    scores = output.get("scores", None)
    if isinstance(masks, torch.Tensor):
        masks = masks.detach().float().cpu().numpy()
    if isinstance(scores, torch.Tensor):
        scores = scores.detach().float().cpu().numpy()
    if masks.ndim == 4:
        masks = masks[:, 0]  # [N, H, W]
    if masks.shape[0] == 0:
        return None, 0.0

    best_m = None
    best_s = -1.0
    for i in range(masks.shape[0]):
        m = masks[i] > 0.5
        area = int(m.sum())
        if area < 30:
            continue
        if require_right_half:
            xs = np.where(m)[1]
            cx = float(xs.mean()) / m.shape[1]
            if cx < 0.52:  # Exclude left green tray in camera1
                continue
        if require_bottom_half:
            ys = np.where(m)[0]
            cy = float(ys.mean()) / m.shape[0]
            if cy < 0.45:  # Exclude top green tray in camera4
                continue
        s = float(scores[i]) if scores is not None and i < len(scores) else 1.0
        if s > best_s:
            best_s = s
            best_m = m
    return best_m, max(0.0, best_s)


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split_json", default="/home/zju/dots2_so101/data_meta/split_1225_1228_1229_v1.json")
    parser.add_argument("--cache_dir", default="/home/zju/robotdata/dots2_cache_vjepa_1225_1228_1229_3cam_5hz")
    parser.add_argument("--out_path", default="/home/zju/dots2_so101/data_meta/region_labels_1225_1228_1229_3cam_sam3.pt")
    parser.add_argument("--overlay_dir", default="/home/zju/dots2_so101/data_meta/region_overlays_3cam")
    parser.add_argument("--existing_labels", type=str, default=None, help="Optional existing 3-cam .pt to reuse/merge")
    parser.add_argument("--extend_2cam_labels", type=str, default=None, help="Optional existing 2-cam .pt: keep cam1+cam3 and run SAM3 only on camera4")
    parser.add_argument("--n_eps_1228", type=int, default=20, help="Number of 1228 train episodes (ep>=73) to label")
    args = parser.parse_args()

    split = json.load(open(args.split_json))
    ds_root = split["dataset"]
    train_eps = split["train"]

    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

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
    processor = Sam3Processor(model, device="cuda", confidence_threshold=0.35)
    print(f"SAM 3.1 loaded in {time.time()-t0:.2f}s", flush=True)

    overlay_dir = args.overlay_dir
    os.makedirs(overlay_dir, exist_ok=True)

    if args.extend_2cam_labels and os.path.exists(args.extend_2cam_labels):
        prev = torch.load(args.extend_2cam_labels, map_location="cpu", weights_only=False)
        prev_labels = prev.get("labels", {})
        ep_to_frames: dict[int, list[int]] = {}
        for (ep, fi) in prev_labels.keys():
            ep_to_frames.setdefault(int(ep), []).append(int(fi))
        selected_eps = sorted(ep_to_frames.keys())
        labels = {}
        stats_counts = {"total_instants": 0, "obj_vis": 0, "dst_vis": 0, "cam4_obj": 0, "cam4_dst": 0}
        saved_overlays = 0

        for ei, ep in enumerate(selected_eps):
            chosen_frames = sorted(ep_to_frames[ep])
            cam4_imgs = decode_pil_frames(
                os.path.join(ds_root, "videos", "chunk-000", "observation.images.camera4", f"episode_{ep:06d}.mp4"),
                chosen_frames,
            )
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for fi in chosen_frames:
                    pil_img = cam4_imgs[fi]
                    state = processor.set_image(pil_img)

                    processor.confidence_threshold = 0.35
                    out_bread = processor.set_text_prompt(prompt="bread", state=state)
                    m_obj, _ = pick_best_mask(out_bread, require_right_half=False)
                    if m_obj is None:
                        processor.confidence_threshold = 0.30
                        out_croissant = processor.set_text_prompt(prompt="croissant", state=state)
                        m_obj, _ = pick_best_mask(out_croissant, require_right_half=False)
                    if m_obj is None:
                        out_pastry = processor.set_text_prompt(prompt="pastry", state=state)
                        m_obj, _ = pick_best_mask(out_pastry, require_right_half=False)

                    processor.confidence_threshold = 0.40
                    out_plate = processor.set_text_prompt(prompt="white tray", state=state)
                    m_dst, _ = pick_best_mask(out_plate, require_bottom_half=True)
                    if m_dst is None:
                        out_plate2 = processor.set_text_prompt(prompt="white plate", state=state)
                        m_dst, _ = pick_best_mask(out_plate2, require_bottom_half=True)

                    p_obj = mask_to_patch24(m_obj) if m_obj is not None else np.zeros(576, dtype=np.float32)
                    p_dst = mask_to_patch24(m_dst) if m_dst is not None else np.zeros(576, dtype=np.float32)
                    if p_obj.sum() > 0:
                        stats_counts["cam4_obj"] += 1
                    if p_dst.sum() > 0:
                        stats_counts["cam4_dst"] += 1

                    old_mask = prev_labels[(ep, fi)]["mask"].float()  # [2, 1152]
                    assert old_mask.shape == (2, 1152), f"Expected (2, 1152), got {old_mask.shape}"
                    cam4_mask = torch.from_numpy(np.stack([p_obj, p_dst], axis=0))  # [2, 576]
                    mask_3cam = torch.cat([old_mask, cam4_mask], dim=1)  # [2, 1728]
                    vis_obj = bool(mask_3cam[0].sum() > 0)
                    vis_dst = bool(mask_3cam[1].sum() > 0)

                    stats_counts["total_instants"] += 1
                    if vis_obj:
                        stats_counts["obj_vis"] += 1
                    if vis_dst:
                        stats_counts["dst_vis"] += 1

                    labels[(int(ep), int(fi))] = {
                        "mask": mask_3cam,
                        "valid": torch.tensor([vis_obj, vis_dst], dtype=torch.bool),
                    }
                    if saved_overlays < 8 and fi in (chosen_frames[0], chosen_frames[len(chosen_frames) // 2]):
                        save_overlay(pil_img, m_obj, m_dst, os.path.join(overlay_dir, f"ep{ep:03d}_f{fi:04d}_cam4.png"))
                        saved_overlays += 1

            if (ei + 1) % 10 == 0 or ei == len(selected_eps) - 1:
                print(f"[{ei+1}/{len(selected_eps)}] extended cam4 ep={ep} ({time.time()-t0:.1f}s) stats={stats_counts}", flush=True)

        torch.save({"selected_episodes": selected_eps, "stats": stats_counts, "labels": labels}, args.out_path)
        print(f"Saved {len(labels)} total 3-cam labeled instants ({len(selected_eps)} episodes) to {args.out_path}", flush=True)
        return

    labels = {}  # (ep, frame_idx) -> {"mask": float32[2, 1728], "valid": bool[2]}
    reused_eps = []
    if args.existing_labels and os.path.exists(args.existing_labels):
        prev = torch.load(args.existing_labels, map_location="cpu", weights_only=False)
        train_set = set(train_eps)
        for (ep, fi), val in prev.get("labels", {}).items():
            if int(ep) in train_set:
                labels[(int(ep), int(fi))] = val
        reused_eps = sorted({ep for (ep, _) in labels.keys()})
        print(f"Reused {len(labels)} labeled instants from {len(reused_eps)} episodes in {args.existing_labels}")

    if any(e >= 73 for e in train_eps) and reused_eps:
        eps_1228 = [e for e in train_eps if e >= 73 and e not in reused_eps]
        idxs = np.linspace(0, len(eps_1228) - 1, min(args.n_eps_1228, len(eps_1228)), dtype=int)
        selected_eps = sorted(set(eps_1228[i] for i in idxs))
    else:
        eps_1218 = [e for e in train_eps if e < 44][:12]
        eps_1225 = [e for e in train_eps if 44 <= e < 73][:8]
        eps_1228 = [e for e in train_eps if e >= 73][:args.n_eps_1228]
        selected_eps = sorted(set(eps_1218 + eps_1225 + eps_1228) - set(reused_eps))
    print(f"Selected {len(selected_eps)} new train episodes for SAM 3.1 region labeling: {selected_eps}")

    stats_counts = {
        "total_instants": 0, "obj_vis": 0, "dst_vis": 0,
        "cam1_obj": 0, "cam3_obj": 0, "cam4_obj": 0,
        "cam1_dst": 0, "cam3_dst": 0, "cam4_dst": 0,
    }
    saved_overlays = 0

    cache_dir = args.cache_dir
    for ei, ep in enumerate(selected_eps):
        c = torch.load(os.path.join(cache_dir, f"episode_{ep:06d}.pt"), map_location="cpu", weights_only=True)
        grid_frames = c["frame_indices"]
        valid_frames = grid_frames[1 : max(2, len(grid_frames) - 7)]
        chosen_pos = np.linspace(0, len(valid_frames) - 1, min(12, len(valid_frames)), dtype=int)
        chosen_frames = sorted(set(int(valid_frames[p]) for p in chosen_pos))

        cam1_imgs = decode_pil_frames(
            os.path.join(ds_root, "videos", "chunk-000", "observation.images.camera1", f"episode_{ep:06d}.mp4"),
            chosen_frames,
        )
        cam3_imgs = decode_pil_frames(
            os.path.join(ds_root, "videos", "chunk-000", "observation.images.camera3", f"episode_{ep:06d}.mp4"),
            chosen_frames,
        )
        cam4_imgs = decode_pil_frames(
            os.path.join(ds_root, "videos", "chunk-000", "observation.images.camera4", f"episode_{ep:06d}.mp4"),
            chosen_frames,
        )

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for fi in chosen_frames:
                m_obj_views = []
                m_dst_views = []
                raw_masks = {}
                for cam_name, pil_img, req_right, req_bottom in [
                    ("cam1", cam1_imgs[fi], True, False),
                    ("cam3", cam3_imgs[fi], False, False),
                    ("cam4", cam4_imgs[fi], False, True),
                ]:
                    state = processor.set_image(pil_img)

                    processor.confidence_threshold = 0.35
                    out_bread = processor.set_text_prompt(prompt="bread", state=state)
                    m_obj, _ = pick_best_mask(out_bread, require_right_half=False)
                    if m_obj is None:
                        processor.confidence_threshold = 0.30
                        out_croissant = processor.set_text_prompt(prompt="croissant", state=state)
                        m_obj, _ = pick_best_mask(out_croissant, require_right_half=False)
                    if m_obj is None:
                        out_pastry = processor.set_text_prompt(prompt="pastry", state=state)
                        m_obj, _ = pick_best_mask(out_pastry, require_right_half=False)

                    processor.confidence_threshold = 0.40
                    out_plate = processor.set_text_prompt(prompt="white tray", state=state)
                    m_dst, _ = pick_best_mask(out_plate, require_right_half=req_right, require_bottom_half=req_bottom)
                    if m_dst is None:
                        out_plate2 = processor.set_text_prompt(prompt="white plate", state=state)
                        m_dst, _ = pick_best_mask(out_plate2, require_right_half=req_right, require_bottom_half=req_bottom)

                    raw_masks[cam_name] = (pil_img, m_obj, m_dst)
                    p_obj = mask_to_patch24(m_obj) if m_obj is not None else np.zeros(576, dtype=np.float32)
                    p_dst = mask_to_patch24(m_dst) if m_dst is not None else np.zeros(576, dtype=np.float32)
                    m_obj_views.append(p_obj)
                    m_dst_views.append(p_dst)

                if m_obj_views[0].sum() > 0: stats_counts["cam1_obj"] += 1
                if m_obj_views[1].sum() > 0: stats_counts["cam3_obj"] += 1
                if m_obj_views[2].sum() > 0: stats_counts["cam4_obj"] += 1
                if m_dst_views[0].sum() > 0: stats_counts["cam1_dst"] += 1
                if m_dst_views[1].sum() > 0: stats_counts["cam3_dst"] += 1
                if m_dst_views[2].sum() > 0: stats_counts["cam4_dst"] += 1

                mask_obj_all = np.concatenate(m_obj_views, axis=0)  # [1728]
                mask_dst_all = np.concatenate(m_dst_views, axis=0)  # [1728]
                vis_obj = bool(mask_obj_all.sum() > 0)
                vis_dst = bool(mask_dst_all.sum() > 0)

                stats_counts["total_instants"] += 1
                if vis_obj: stats_counts["obj_vis"] += 1
                if vis_dst: stats_counts["dst_vis"] += 1

                labels[(int(ep), int(fi))] = {
                    "mask": torch.from_numpy(np.stack([mask_obj_all, mask_dst_all], axis=0)),  # [2, 1728]
                    "valid": torch.tensor([vis_obj, vis_dst], dtype=torch.bool),
                }

                if saved_overlays < 6 and fi in (chosen_frames[0], chosen_frames[len(chosen_frames)//2], chosen_frames[-1]):
                    for cam_name in ("cam1", "cam3", "cam4"):
                        pil_img, m_obj, m_dst = raw_masks[cam_name]
                        save_overlay(pil_img, m_obj, m_dst, os.path.join(overlay_dir, f"ep{ep:03d}_f{fi:04d}_{cam_name}.png"))
                    saved_overlays += 1

        if (ei + 1) % 5 == 0 or ei == len(selected_eps) - 1:
            print(f"[{ei+1}/{len(selected_eps)}] labeled ep={ep} ({time.time()-t0:.1f}s) stats={stats_counts}", flush=True)

    all_eps = sorted(set(reused_eps) | set(selected_eps))
    torch.save({"selected_episodes": all_eps, "stats": stats_counts, "labels": labels}, args.out_path)
    print(f"Saved {len(labels)} total labeled instants ({len(all_eps)} episodes) to {args.out_path}")


if __name__ == "__main__":
    main()
