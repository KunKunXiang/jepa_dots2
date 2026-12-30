"""LeRobot v2.1 Dataset Adapter for JEPA Dots 2 on SO-101 (1225 dataset).

Key design choices matching QA findings:
- Resamples 30Hz episodes onto a strict 5Hz grid (dt=0.2s) using true `observation.source_time`.
- Rejects any 9-step window (t-1 .. t+7) where any grid point lacks a frame within +/-50ms.
- Uses resize-naive (direct resize to 384x384, matching JEPA-WAM config) so the right white plate
  near the edge of 1280x720 camera1 is NEVER cropped out.
- Normalization stats (mean/std per dim) are fit ONLY on the train split episodes.
"""

import json
import os
from dataclasses import dataclass
from typing import Sequence

import av
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


@dataclass
class NormStats:
    state_mean: np.ndarray   # [6]
    state_std: np.ndarray    # [6]
    action_mean: np.ndarray  # [6]
    action_std: np.ndarray   # [6]

    def normalize_state(self, s: np.ndarray) -> np.ndarray:
        return (s - self.state_mean) / np.maximum(self.state_std, 1e-6)

    def normalize_action(self, a: np.ndarray) -> np.ndarray:
        return (a - self.action_mean) / np.maximum(self.action_std, 1e-6)

    def denormalize_action(self, a_norm: np.ndarray) -> np.ndarray:
        return a_norm * np.maximum(self.action_std, 1e-6) + self.action_mean

    def to_dict(self) -> dict:
        return {
            "state_mean": self.state_mean.tolist(),
            "state_std": self.state_std.tolist(),
            "action_mean": self.action_mean.tolist(),
            "action_std": self.action_std.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "NormStats":
        return cls(
            state_mean=np.array(d["state_mean"], dtype=np.float32),
            state_std=np.array(d["state_std"], dtype=np.float32),
            action_mean=np.array(d["action_mean"], dtype=np.float32),
            action_std=np.array(d["action_std"], dtype=np.float32),
        )


def compute_train_norm_stats(dataset_root: str, train_episodes: Sequence[int]) -> NormStats:
    """Computes per-dimension mean & std strictly from train_episodes."""
    states, actions = [], []
    for ep in train_episodes:
        fp = os.path.join(dataset_root, "data", "chunk-000", f"episode_{ep:06d}.parquet")
        t = pq.read_table(fp, columns=["observation.state", "action"])
        states.append(np.stack(t["observation.state"].to_pylist()).astype(np.float32))
        actions.append(np.stack(t["action"].to_pylist()).astype(np.float32))
    st_all = np.concatenate(states, axis=0)
    ac_all = np.concatenate(actions, axis=0)
    return NormStats(
        state_mean=st_all.mean(axis=0),
        state_std=np.maximum(st_all.std(axis=0), 1e-4),
        action_mean=ac_all.mean(axis=0),
        action_std=np.maximum(ac_all.std(axis=0), 1e-4),
    )


def _decode_frames_pyav(video_path: str, frame_indices: Sequence[int], image_size: int = 384) -> list[np.ndarray]:
    """Random-access decode specific frames via PyAV and resize-naive to (3, image_size, image_size)."""
    wanted = set(int(i) for i in frame_indices)
    max_idx = max(wanted)
    decoded: dict[int, np.ndarray] = {}

    container = av.open(video_path)
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    for idx, frame in enumerate(container.decode(stream)):
        if idx in wanted:
            pil_img = frame.to_image().resize((image_size, image_size), Image.BICUBIC)
            img = np.asarray(pil_img, dtype=np.float32) / 255.0
            img = np.transpose(img, (2, 0, 1))
            img = (img - IMAGENET_MEAN) / IMAGENET_STD
            decoded[idx] = img
            if len(decoded) == len(wanted):
                break
        if idx > max_idx:
            break
    container.close()
    return [decoded[int(i)] for i in frame_indices]


class Dots2LeRobotV21Dataset(Dataset):
    """5Hz dual-view window dataset for JEPA Dots 2 training & evaluation."""

    def __init__(
        self,
        dataset_root: str,
        episode_indices: Sequence[int],
        norm_stats: NormStats,
        camera_keys: tuple[str, ...] = (
            "observation.images.camera1",
            "observation.images.camera3",
            "observation.images.camera4",
        ),
        grid_dt: float = 0.2,
        max_grid_err_s: float = 0.05,
        action_horizon: int = 8,
        image_size: int = 384,
        load_images: bool = True,
    ):
        self.dataset_root = dataset_root
        self.episode_indices = list(episode_indices)
        self.norm_stats = norm_stats
        self.camera_keys = camera_keys
        self.grid_dt = grid_dt
        self.max_grid_err_s = max_grid_err_s
        self.action_horizon = action_horizon
        self.image_size = image_size
        self.load_images = load_images

        # Read task text
        tasks_p = os.path.join(dataset_root, "meta", "tasks.jsonl")
        self.tasks = {}
        with open(tasks_p) as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    self.tasks[int(obj["task_index"])] = obj["task"]

        self.ep_data: dict[int, dict] = {}
        self.windows: list[tuple[int, np.ndarray]] = []  # (ep_idx, frame_indices[9]: t-1, t, t+1..t+7)

        for ep in self.episode_indices:
            fp = os.path.join(dataset_root, "data", "chunk-000", f"episode_{ep:06d}.parquet")
            t = pq.read_table(fp, columns=["observation.state", "action", "observation.source_time", "task_index"])
            st = np.stack(t["observation.state"].to_pylist()).astype(np.float32)
            ac = np.stack(t["action"].to_pylist()).astype(np.float32)
            src_t = np.array(t["observation.source_time"].to_pylist(), dtype=np.float64)
            if src_t[0] > 1e12:
                src_t = (src_t - src_t[0]) * 1e-9
            else:
                src_t = src_t - src_t[0]
            task_idx = int(t["task_index"][0].as_py())

            self.ep_data[ep] = {
                "state": st,
                "action": ac,
                "task": self.tasks.get(task_idx, "Pick up the bread and place it into the white plate on the right"),
            }

            dur = float(src_t[-1])
            grid_times = np.arange(0.0, dur + 1e-6, grid_dt)
            idx_hi = np.clip(np.searchsorted(src_t, grid_times), 0, len(src_t) - 1)
            idx_lo = np.clip(idx_hi - 1, 0, len(src_t) - 1)
            d_hi = np.abs(src_t[idx_hi] - grid_times)
            d_lo = np.abs(src_t[idx_lo] - grid_times)
            best_idx = np.where(d_lo < d_hi, idx_lo, idx_hi)
            valid = np.minimum(d_lo, d_hi) <= max_grid_err_s

            # Need t-1 .. t+(action_horizon-1), total (action_horizon + 1) grid points
            win_len = action_horizon + 1
            for g in range(1, len(grid_times) - (action_horizon - 1)):
                if np.all(valid[g - 1 : g - 1 + win_len]):
                    self.windows.append((ep, best_idx[g - 1 : g - 1 + win_len].copy()))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> dict:
        ep, f_idxs = self.windows[idx]
        # f_idxs layout: [0]=t-1, [1]=t, [2]=t+1, [3]=t+2, ..., [8]=t+7
        ep_d = self.ep_data[ep]
        state_prev = self.norm_stats.normalize_state(ep_d["state"][f_idxs[0]])
        state_cur = self.norm_stats.normalize_state(ep_d["state"][f_idxs[1]])
        actions_8 = self.norm_stats.normalize_action(ep_d["action"][f_idxs[1:]])  # [8, 6]: t..t+7

        sample = {
            "episode_index": ep,
            "frame_indices": f_idxs,
            "state_prev": torch.from_numpy(state_prev),
            "state_cur": torch.from_numpy(state_cur),
            "actions_8": torch.from_numpy(actions_8),
            "clean_actions_2": torch.from_numpy(actions_8[:2].copy()),
            "instruction": ep_d["task"],
        }

        if self.load_images:
            # Decode 3 timestamps (t-1, t, t+2) for each camera
            img_t_idxs = [f_idxs[0], f_idxs[1], f_idxs[3]]
            imgs_per_cam = []
            for cam in self.camera_keys:
                vp = os.path.join(self.dataset_root, "videos", "chunk-000", cam, f"episode_{ep:06d}.mp4")
                frames = _decode_frames_pyav(vp, img_t_idxs, image_size=self.image_size)
                imgs_per_cam.append(np.stack(frames, axis=0))  # [3, 3, H, W]
            # [V, 3, 3, H, W] -> transpose to [3, V, 3, H, W] (t-1, t, t+2)
            imgs = np.stack(imgs_per_cam, axis=1)
            sample["images_prev"] = torch.from_numpy(imgs[0])  # [V, 3, H, W]
            sample["images_cur"] = torch.from_numpy(imgs[1])   # [V, 3, H, W]
            sample["images_fut"] = torch.from_numpy(imgs[2])   # [V, 3, H, W]

        return sample
