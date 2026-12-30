# JEPA Dots 2

PyTorch implementation of **JEPA Dots 2** (`arXiv:2612.36972`) for both **LIBERO closed-loop simulation** and **real-robot manipulation (LeRobot v2.1)**, engineered to train and evaluate smoothly on a single 16GB GPU (e.g., RTX A4000) or scale to A100/H100.

## Highlights

- **Single-16GB-GPU Friendly**: ~9.5M trainable parameters (`4.33M` Qwen2.5-0.5B LoRA + `5.17M` Dots 2 downstream), ~13 GB peak VRAM with offline V-JEPA 2.1 feature caching.
- **Small-Batch Anti-Collapse Fixes**: Target stop-gradient (`detach_target_z`), strengthened `SubspaceSIGReg`, VICReg-style variance floor (`w_var`), feature/proprioception noise regularization, and live `z_cos_sim` / `attn_entropy` diagnostics.
- **Fast Causal SDPA & Parallel Eval**: Optimized Qwen2.5-0.5B causal attention path (2.65× training speedup on RTX A4000) and multi-port parallel LIBERO evaluation (`--task_ids`).
- **Real-Robot Ready**: Full LeRobot v2.1 multi-camera pipeline with optional **SAM3** sparse region supervision (`label_regions_sam3.py`) and Real-Time Chunking (`sample_actions_euler_rtc`).

## LIBERO-Spatial Results (Full 500-Episode Closed-Loop)

Evaluated across all 10 LIBERO-Spatial tasks × 50 official init states (**500 episodes**, 5Hz cached features, no simulator-privileged labels, single RTX A4000 16GB):

| Run | Updates | Anti-Collapse Fixes | Inference | LIBERO-Spatial (500 eps) | Δ vs v1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline v1 | 2,400 | No (`z_cos = 0.993`) | Default | 321 / 500 (**64.20%**) | — |
| Improved v2 | 3,000 | Yes (`z_cos = 0.12`) | Default | 354 / 500 (**70.80%**) | +6.60% |
| Improved v2 | 4,500 | Yes (`z_cos = 0.08`) | Default | 384 / 500 (**76.80%**) | +12.60% |
| **Improved v2** | **4,500** | **Yes (`z_cos = 0.08`)** | **`--binarize_gripper`** | **398 / 500 (79.60%)** | **+15.40%** |

### Per-Task Breakdown (`v2 @ 4500` + `--binarize_gripper`, 9/10 tasks ≥ 70%)

| Task | Description | v1 (`2400`) | v2 (`4500`) | **v2 (`4500` + binarize)** |
| :---: | :--- | :---: | :---: | :---: |
| 00 | pick up the black bowl between the plate and the ramekin | 56.0% | 74.0% | **70.0%** (35/50) |
| 01 | pick up the black bowl next to the ramekin | 82.0% | 90.0% | **84.0%** (42/50) |
| 02 | pick up the black bowl from table center | 80.0% | 98.0% | **96.0%** (48/50) |
| 03 | pick up the black bowl on the cookie box | 92.0% | 84.0% | **96.0%** (48/50) |
| 04 | pick up the black bowl in the top drawer of the wooden cabinet | 60.0% | 62.0% | **56.0%** (28/50) |
| 05 | pick up the black bowl on the ramekin | 46.0% | 78.0% | **78.0%** (39/50) |
| 06 | pick up the black bowl next to the cookie box | 84.0% | 82.0% | **86.0%** (43/50) |
| 07 | pick up the black bowl on the stove | 42.0% | 66.0% | **72.0%** (36/50) |
| 08 | pick up the black bowl next to the plate | 32.0% | 70.0% | **78.0%** (39/50) |
| 09 | pick up the black bowl on the wooden cabinet | 68.0% | 64.0% | **80.0%** (40/50) |
| **Total** | **LIBERO-Spatial (500 episodes)** | **64.20%** | **76.80%** | **79.60% (398/500)** |

See the full debugging analysis, validation curves, RTC ablation, and reproduction commands in **[`experiments/libero_spatial/README.md`](experiments/libero_spatial/README.md)**.

## Architecture Overview

- **Frozen Visual Backbone**: `V-JEPA 2.1 ViT-L/16 384` (`apiantonio/vjepa2.1-vit-large-384`), extracting blocks 17 & 23 (`24×24` spatial tokens per view).
- **Vision-Language Backbone**: `JEPA-WAM` visual projector (`1024 → 896 → 896`) + `Qwen2.5-0.5B` with trainable rank-32 LoRA on `q/k/v/o` projections.
- **Downstream Policy (`models/dots2.py`)**:
  - `VisualAdapter`: Fuses blocks 17 & 23 into `24×24×256` grids with a 2-layer intra-view Transformer.
  - `SpatialSoftmaxPooler`: Channel-wise spatial softmax pooling into 192-dim visual latents `z`.
  - `CrossViewTaskReadout`: Object & destination queries attending to instruction tokens and cross-view patches (supports SAM3 sparse region supervision).
  - `MaskedMoT`: 4-layer masked Mixture-of-Transformers (width 192, 4 heads) jointly trained with future latent prediction (`L_pred`), flow-matching action velocity (`L_flow`), Subspace SIGReg (`L_sub`), variance floor (`L_var`), and optional region supervision (`L_region`).
  - Closed-loop 8-step Euler flow sampling (`sample_actions_euler`) and Real-Time Chunking guidance (`sample_actions_euler_rtc`).

## Repository Structure

```text
.
├── models/
│   ├── backbones.py              # Frozen V-JEPA 2.1 + JEPA-WAM Qwen2.5-0.5B LoRA
│   ├── dots2.py                  # VisualAdapter, SpatialSoftmaxPooler, CrossViewTaskReadout, MaskedMoT
│   └── lora.py                   # Lightweight LoRA injection
├── losses/
│   ├── joint_loss.py             # L_pred + L_flow + L_sub + L_region + anti-collapse L_var / diagnostics
│   └── sigreg.py                 # Subspace SIGReg regularization
├── data/
│   ├── lerobot_v21_dataset.py    # Real-robot LeRobot v2.1 dataset & NormStats
│   ├── cached_dataset.py         # Cached V-JEPA feature dataset (real robot)
│   └── libero_hdf5_dataset.py    # In-RAM LIBERO HDF5 dataset
├── experiments/
│   └── libero_spatial/           # Full training/debugging log & 500-episode eval JSONs
├── cache_vjepa_libero.py         # Offline V-JEPA 2.1 feature caching for LIBERO
├── train_libero_cached.py        # Fast cached-feature LIBERO training (SwanLab logging)
├── train_libero.py               # Online LIBERO training
├── eval_libero_server.py         # Local HTTP policy server (supports --binarize_gripper, --use_rtc)
├── libero_sim/
│   └── eval_libero_client.py     # Headless EGL LIBERO client (supports --task_ids for parallel eval)
├── cache_vjepa.py                # Offline V-JEPA 2.1 feature caching for real robot
├── label_regions_sam3.py         # SAM3 sparse region labeling for CrossViewTaskReadout
├── train.py                      # Real-robot training (LeRobot v2.1 + SAM3 region labels)
├── eval_offline.py               # Offline action MAE evaluation
├── smoke_a4000.py                # Single-GPU smoke test
└── tests/
    └── test_dots2_core.py        # Unit tests for core modules, masks, and anti-collapse losses
```

## Quick Start

### 1. Installation & Unit Tests

```bash
pip install -r requirements.txt
python tests/test_dots2_core.py
```

### 2. LIBERO-Spatial Training (Cached Features)

```bash
# Step 1: Cache frozen V-JEPA 2.1 features (stride=4 for 20Hz LIBERO -> 5Hz)
python cache_vjepa_libero.py \
  --dataset_dir /path/to/libero_spatial \
  --out_dir ./cache_vjepa_libero_spatial_5hz \
  --stride 4

# Step 2: Train Dots 2 policy with anti-collapse & noise regularization
python train_libero_cached.py \
  --dataset_dir /path/to/libero_spatial \
  --cache_dir ./cache_vjepa_libero_spatial_5hz \
  --run_dir ./runs/dots2_libero_spatial_5hz_v2 \
  --microbatch 8 --grad_accum 4 --max_updates 6000 \
  --w_sub 0.10 --w_var 0.25 --w_attn_ent 0.001 \
  --feat_noise_std 0.02 --state_noise_std 0.01 \
  --save_steps 1500,3000,4500,6000
```

### 3. LIBERO-Spatial Closed-Loop Evaluation

Start one (or multiple) policy servers in your GPU environment:
```bash
python eval_libero_server.py \
  --ckpt ./runs/dots2_libero_spatial_5hz_v2/ckpt_4500.pt \
  --host 127.0.0.1 --port 8765 --euler_steps 8
```

Run the EGL evaluation client in your LIBERO environment (use `--task_ids` across multiple ports for parallel evaluation):
```bash
MUJOCO_GL=egl python libero_sim/eval_libero_client.py \
  --server_url http://127.0.0.1:8765 \
  --task_suite libero_spatial \
  --num_trials_per_task 50 \
  --replan_steps 4 --max_steps 220 \
  --video_dir ./runs/dots2_libero_spatial_5hz_v2/eval_videos
```

### 4. Real-Robot Training (LeRobot v2.1 + SAM3 Region Supervision)

```bash
python cache_vjepa.py --help
python label_regions_sam3.py --help
python train.py --help
```

## References

- **JEPA Dots 2** (`arXiv:2612.36972`)
- **JEPA-WAM** (`CokeAnd1ce/JEPA_WAM`)
- **V-JEPA 2.1** (`apiantonio/vjepa2.1-vit-large-384`)
- **LIBERO** (`Lifelong-Robot-Learning/LIBERO`)

## License

MIT License. See [LICENSE](LICENSE).
