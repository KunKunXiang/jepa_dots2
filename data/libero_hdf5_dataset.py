"""In-RAM LIBERO HDF5 dataset for online V-JEPA 2.1 + JEPA Dots 2 training.

Design:
- Loads all demos from LIBERO HDF5 files into host RAM (~6.1 GB for 500 demos of libero_spatial).
- Applies 180-degree rotation (img[::-1, ::-1]) to match OpenGL->upright convention used in eval.
- Uses 8D proprioception: [ee_pos(3), ee_ori(3), gripper_states(2)] matching OSC_POSE 7D actions.
- Exact 20Hz window alignment: t_prev = t-1, t_cur = t, t_fut = t+2, clean_actions_2 = a[t:t+2], actions_8 = a[t:t+8].
- Supports optional sparse GT region labels (keyed by (instruction, demo_key, frame_t)) and light photometric jitter.
"""

import glob
import json
import os
from typing import Sequence

import h5py
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .lerobot_v21_dataset import IMAGENET_MEAN, IMAGENET_STD, NormStats


def _preprocess_libero_img(
    img_uint8: np.ndarray,
    image_size: int = 384,
    brightness: float = 1.0,
    contrast: float = 1.0,
) -> np.ndarray:
    """Rotate 180 deg (OpenGL -> upright), resize to 384x384 BICUBIC, optional photometric jitter, ImageNet normalize."""
    upright = np.ascontiguousarray(img_uint8[::-1, ::-1])
    pil = Image.fromarray(upright).resize((image_size, image_size), Image.BICUBIC)
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    if brightness != 1.0 or contrast != 1.0:
        arr = np.clip((arr - 0.5) * contrast + 0.5 * brightness, 0.0, 1.0)
    arr = np.transpose(arr, (2, 0, 1))
    return (arr - IMAGENET_MEAN) / IMAGENET_STD


def load_libero_suite_in_ram(
    dataset_dir: str,
    val_demos_per_task: int = 5,
) -> tuple[list[dict], list[dict], NormStats]:
    """Loads all HDF5 task files in dataset_dir into RAM and splits train/val per task."""
    files = sorted(glob.glob(os.path.join(dataset_dir, "*.hdf5")))
    assert len(files) > 0, f"No .hdf5 files found in {dataset_dir}"

    train_demos: list[dict] = []
    val_demos: list[dict] = []
    train_states: list[np.ndarray] = []
    train_actions: list[np.ndarray] = []

    for task_idx, fp in enumerate(files):
        with h5py.File(fp, "r") as h:
            pinfo = json.loads(h["data"].attrs["problem_info"])
            instruction = str(pinfo["language_instruction"])
            demo_keys = sorted(h["data"].keys(), key=lambda s: int(s.split("_")[-1]))
            n_val = min(val_demos_per_task, max(1, len(demo_keys) // 10))
            n_train = len(demo_keys) - n_val

            for di, dk in enumerate(demo_keys):
                d = h["data"][dk]
                ag = d["obs"]["agentview_rgb"][:]         # [T, 128, 128, 3] uint8
                wr = d["obs"]["eye_in_hand_rgb"][:]       # [T, 128, 128, 3] uint8
                ee = d["obs"]["ee_states"][:].astype(np.float32)       # [T, 6]
                gr = d["obs"]["gripper_states"][:].astype(np.float32)  # [T, 2]
                st = np.concatenate([ee, gr], axis=-1)                 # [T, 8]
                ac = d["actions"][:].astype(np.float32)                # [T, 7]

                rec = {
                    "task_idx": task_idx,
                    "demo_key": dk,
                    "instruction": instruction,
                    "agentview": ag,
                    "wrist": wr,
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


class LiberoDots2Dataset(Dataset):
    """20Hz dual-view LIBERO window dataset for online V-JEPA 2.1 + Dots 2 training."""

    def __init__(
        self,
        demos: Sequence[dict],
        norm_stats: NormStats,
        action_horizon: int = 8,
        image_size: int = 384,
        region_labels_path: str | None = None,
        color_jitter: bool = False,
    ):
        self.demos = list(demos)
        self.norm_stats = norm_stats
        self.action_horizon = action_horizon
        self.image_size = image_size
        self.color_jitter = color_jitter

        # Optional sparse GT region labels: (instruction, demo_key) -> {frame_idx: (mask_u8[2,1152], valid[2])}
        self.region_map: dict[tuple[str, str], dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}
        if region_labels_path and os.path.exists(region_labels_path):
            raw = torch.load(region_labels_path, map_location="cpu", weights_only=False)
            for key, entry in raw["labels"].items():
                f_idx = entry["frame_indices"].tolist()
                masks = entry["masks"]  # uint8 [N_f, 2, 1152]
                valid = entry["valid"]  # bool [N_f, 2]
                self.region_map[key] = {int(t): (masks[i], valid[i]) for i, t in enumerate(f_idx)}

        # Build dense 20Hz windows: t in [1 .. T - action_horizon]
        # prev = t-1, cur = t, fut = t+2, actions = [t .. t+7], clean_actions_2 = [t, t+1]
        self.windows: list[tuple[int, int]] = []
        self.num_region_windows = 0
        for di, d in enumerate(self.demos):
            T = len(d["action"])
            rmap = self.region_map.get((d["instruction"], d["demo_key"]))
            for t in range(1, T - action_horizon + 1):
                self.windows.append((di, t))
                if rmap is not None and t in rmap:
                    self.num_region_windows += 1

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> dict:
        di, t = self.windows[idx]
        d = self.demos[di]
        t_prev = t - 1
        t_cur = t
        t_fut = t + 2

        if self.color_jitter:
            brightness = float(np.random.uniform(0.90, 1.10))
            contrast = float(np.random.uniform(0.90, 1.10))
        else:
            brightness, contrast = 1.0, 1.0

        img_prev = np.stack(
            [
                _preprocess_libero_img(d["agentview"][t_prev], self.image_size, brightness, contrast),
                _preprocess_libero_img(d["wrist"][t_prev], self.image_size, brightness, contrast),
            ],
            axis=0,
        )  # [2, 3, 384, 384]
        img_cur = np.stack(
            [
                _preprocess_libero_img(d["agentview"][t_cur], self.image_size, brightness, contrast),
                _preprocess_libero_img(d["wrist"][t_cur], self.image_size, brightness, contrast),
            ],
            axis=0,
        )
        img_fut = np.stack(
            [
                _preprocess_libero_img(d["agentview"][t_fut], self.image_size, brightness, contrast),
                _preprocess_libero_img(d["wrist"][t_fut], self.image_size, brightness, contrast),
            ],
            axis=0,
        )

        state_prev = self.norm_stats.normalize_state(d["state"][t_prev])
        state_cur = self.norm_stats.normalize_state(d["state"][t_cur])
        actions_8 = self.norm_stats.normalize_action(d["action"][t : t + self.action_horizon])

        rmap = self.region_map.get((d["instruction"], d["demo_key"]))
        if rmap is not None and t_cur in rmap:
            m_u8, v_b = rmap[t_cur]
            region_mask = m_u8.to(dtype=torch.float32)
            region_valid = v_b.to(dtype=torch.bool)
        else:
            region_mask = torch.zeros((2, 1152), dtype=torch.float32)
            region_valid = torch.zeros((2,), dtype=torch.bool)

        return {
            "images_prev": torch.from_numpy(img_prev),
            "images_cur": torch.from_numpy(img_cur),
            "images_fut": torch.from_numpy(img_fut),
            "state_prev": torch.from_numpy(state_prev),
            "state_cur": torch.from_numpy(state_cur),
            "actions_8": torch.from_numpy(actions_8),
            "clean_actions_2": torch.from_numpy(actions_8[:2].copy()),
            "region_mask": region_mask,
            "region_valid": region_valid,
            "instruction": d["instruction"],
        }
