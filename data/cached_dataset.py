"""Fast cached-feature dataset reading pre-extracted V-JEPA 2.1 block 17/23 tensors."""

import json
import os
from functools import lru_cache
from typing import Sequence

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from .lerobot_v21_dataset import NormStats


class CachedDots2Dataset(Dataset):
    """Reads pre-cached V-JEPA 2.1 (b17, b23) BF16 features per episode for fast A4000 training."""

    def __init__(
        self,
        dataset_root: str,
        cache_dir: str,
        episode_indices: Sequence[int],
        norm_stats: NormStats,
        grid_dt: float = 0.2,
        max_grid_err_s: float = 0.05,
        action_horizon: int = 8,
        region_labels_path: str | None = None,
        cache_maxsize: int = 140,
    ):
        self.dataset_root = dataset_root
        self.cache_dir = cache_dir
        self.episode_indices = list(episode_indices)
        self.norm_stats = norm_stats
        self.action_horizon = action_horizon
        self.region_labels = {}
        if region_labels_path and os.path.exists(region_labels_path):
            rl = torch.load(region_labels_path, map_location="cpu", weights_only=False)
            self.region_labels = rl.get("labels", {})

        tasks_p = os.path.join(dataset_root, "meta", "tasks.jsonl")
        self.tasks = {}
        with open(tasks_p) as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    self.tasks[int(obj["task_index"])] = obj["task"]

        self.ep_data: dict[int, dict] = {}
        self.windows: list[tuple[int, np.ndarray]] = []

        for ep in self.episode_indices:
            fp = os.path.join(dataset_root, "data", "chunk-000", f"episode_{ep:06d}.parquet")
            t = pq.read_table(fp, columns=["observation.state", "action", "observation.source_time", "task_index"])
            st = np.stack(t["observation.state"].to_pylist()).astype(np.float32)
            ac = np.stack(t["action"].to_pylist()).astype(np.float32)
            src_t = np.array(t["observation.source_time"].to_pylist(), dtype=np.float64)
            src_t = (src_t - src_t[0]) * 1e-9 if src_t[0] > 1e12 else (src_t - src_t[0])
            task_idx = int(t["task_index"][0].as_py())

            self.ep_data[ep] = {
                "state": st,
                "action": ac,
                "task": self.tasks.get(task_idx, "Pick up the bread and place it into the white plate on the right"),
            }

            grid_times = np.arange(0.0, float(src_t[-1]) + 1e-6, grid_dt)
            idx_hi = np.clip(np.searchsorted(src_t, grid_times), 0, len(src_t) - 1)
            idx_lo = np.clip(idx_hi - 1, 0, len(src_t) - 1)
            d_hi = np.abs(src_t[idx_hi] - grid_times)
            d_lo = np.abs(src_t[idx_lo] - grid_times)
            best_idx = np.where(d_lo < d_hi, idx_lo, idx_hi)
            valid = np.minimum(d_lo, d_hi) <= max_grid_err_s

            win_len = action_horizon + 1
            for g in range(1, len(grid_times) - (action_horizon - 1)):
                if np.all(valid[g - 1 : g - 1 + win_len]):
                    self.windows.append((ep, best_idx[g - 1 : g - 1 + win_len].copy()))

        # Cache episodes in host RAM (use cache_maxsize=1 for sequential val_loader, ~140 for train_loader)
        self._load_ep_cache = lru_cache(maxsize=cache_maxsize)(self._load_ep_cache_uncached)

    def _load_ep_cache_uncached(self, ep: int) -> tuple[dict[int, int], torch.Tensor, torch.Tensor]:
        p = os.path.join(self.cache_dir, f"episode_{ep:06d}.pt")
        d = torch.load(p, map_location="cpu", weights_only=True)
        idx_map = {int(fi): pos for pos, fi in enumerate(d["frame_indices"])}
        return idx_map, d["b17"], d["b23"]

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> dict:
        ep, f_idxs = self.windows[idx]
        ep_d = self.ep_data[ep]
        idx_map, b17, b23 = self._load_ep_cache(ep)

        p_prev = idx_map[int(f_idxs[0])]
        p_cur = idx_map[int(f_idxs[1])]
        p_fut = idx_map[int(f_idxs[3])]

        state_prev = self.norm_stats.normalize_state(ep_d["state"][f_idxs[0]])
        state_cur = self.norm_stats.normalize_state(ep_d["state"][f_idxs[1]])
        actions_8 = self.norm_stats.normalize_action(ep_d["action"][f_idxs[1:]])

        num_patches_total = int(b17.shape[1] * b17.shape[2])
        reg = self.region_labels.get((int(ep), int(f_idxs[1])))
        if reg is not None:
            region_mask = reg["mask"].float()
            assert region_mask.shape[-1] == num_patches_total, (
                f"region_mask patches {region_mask.shape[-1]} != cached visual patches {num_patches_total}"
            )
            region_valid = reg["valid"].bool()
        else:
            region_mask = torch.zeros((2, num_patches_total), dtype=torch.float32)
            region_valid = torch.zeros((2,), dtype=torch.bool)

        return {
            "b17_prev": b17[p_prev],
            "b23_prev": b23[p_prev],
            "b17_cur": b17[p_cur],
            "b23_cur": b23[p_cur],
            "b17_fut": b17[p_fut],
            "b23_fut": b23[p_fut],
            "state_prev": torch.from_numpy(state_prev),
            "state_cur": torch.from_numpy(state_cur),
            "actions_8": torch.from_numpy(actions_8),
            "clean_actions_2": torch.from_numpy(actions_8[:2].copy()),
            "region_mask": region_mask,
            "region_valid": region_valid,
            "instruction": ep_d["task"],
        }
