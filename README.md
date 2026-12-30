# JEPA Dots 2 (SO-101 & LIBERO)

PyTorch implementation of **JEPA Dots 2** for real-robot **SO-101** manipulation (LeRobot v2.1) and **LIBERO-Spatial** closed-loop simulation evaluation, designed to train efficiently on a single 16GB GPU (e.g., RTX A4000) or scale to A100/H100.

## Architecture Overview

- **Frozen Visual Backbone**: `V-JEPA 2.1 ViT-L/16 384` (`apiantonio/vjepa2.1-vit-large-384`), extracting transformer blocks 17 and 23 (`24×24` spatial tokens per view).
- **Vision-Language Backbone**: `JEPA-WAM` visual projector (`1024 → 896 → 896`) + `Qwen2.5-0.5B` with trainable rank-32 LoRA on `q/k/v/o`.
- **Downstream Policy (`models/dots2.py`)**:
  - `VisualAdapter`: Fuses blocks 17 & 23 into `24×24×256` features with a 2-layer intra-view Transformer.
  - `SpatialSoftmaxPooler`: Channel-wise spatial softmax pooling into 192-dim visual latents `z`.
  - `CrossViewTaskReadout`: Object & destination queries attending to instruction tokens and cross-view patches (supports optional SAM3 sparse region supervision).
  - `MaskedMoT`: 4-layer masked Mixture-of-Transformers (width 192, 4 heads) jointly trained with future latent prediction (`L_pred`), flow-matching action velocity (`L_flow`), Subspace SIGReg (`L_sub`), and optional region supervision (`L_region`).
  - Closed-loop 8-step Euler flow sampling (with optional Real-Time Chunking guidance `sample_actions_euler_rtc`).

## Repository Structure

```text
.
├── models/
│   ├── backbones.py          # Frozen V-JEPA 2.1 + JEPA-WAM Qwen2.5-0.5B LoRA
│   ├── dots2.py              # VisualAdapter, SpatialSoftmaxPooler, CrossViewTaskReadout, MaskedMoT
│   └── lora.py               # Lightweight LoRA injection
├── losses/
│   ├── joint_loss.py         # L_pred + L_flow + 0.04*L_sub + 0.10*L_region
│   └── sigreg.py             # Subspace SIGReg regularization
├── data/
│   ├── lerobot_v21_dataset.py # SO-101 LeRobot v2.1 dataset & NormStats
│   ├── cached_dataset.py     # Cached V-JEPA feature dataset (SO-101)
│   └── libero_hdf5_dataset.py # In-RAM LIBERO HDF5 dataset
├── train.py                  # SO-101 training (supports cached features & SAM3 region labels)
├── cache_vjepa.py            # Offline V-JEPA 2.1 feature caching for SO-101
├── label_regions_sam3.py     # SAM3 sparse region labeling for CrossViewTaskReadout
├── eval_offline.py           # Offline action MAE evaluation
├── cache_vjepa_libero.py     # Offline 5Hz V-JEPA 2.1 feature caching for LIBERO
├── train_libero.py           # Online LIBERO training
├── train_libero_cached.py    # Fast cached-feature LIBERO training (SwanLab logging)
├── eval_libero_server.py     # Local HTTP policy server for LIBERO closed-loop eval
├── libero_sim/
│   └── eval_libero_client.py # Headless EGL LIBERO closed-loop evaluation client
├── smoke_a4000.py            # Single-GPU smoke test
└── tests/
    └── test_dots2_core.py    # Unit tests for core modules & attention masks
```

## Quick Start

### 1. LIBERO-Spatial Training (Cached 5Hz Features)

```bash
# Step 1: Cache frozen V-JEPA 2.1 features (stride=4 for 20Hz LIBERO -> 5Hz)
python cache_vjepa_libero.py \
  --dataset_dir /path/to/libero_spatial \
  --out_dir ./cache_vjepa_libero_spatial_5hz \
  --stride 4

# Step 2: Train Dots 2 policy
python train_libero_cached.py \
  --dataset_dir /path/to/libero_spatial \
  --cache_dir ./cache_vjepa_libero_spatial_5hz \
  --run_dir ./runs/dots2_libero_spatial_5hz_v1 \
  --microbatch 8 --grad_accum 8 --max_updates 6000
```

### 2. LIBERO-Spatial Closed-Loop Evaluation

Start the policy server in your PyTorch/GPU environment:
```bash
python eval_libero_server.py \
  --ckpt ./runs/dots2_libero_spatial_5hz_v1/best.pt \
  --host 127.0.0.1 --port 8765 --euler_steps 8
```

Run the EGL evaluation client in your LIBERO environment:
```bash
MUJOCO_GL=egl python libero_sim/eval_libero_client.py \
  --server_url http://127.0.0.1:8765 \
  --task_suite libero_spatial \
  --num_trials_per_task 50 \
  --replan_steps 4 \
  --max_steps 220 \
  --video_dir ./runs/dots2_libero_spatial_5hz_v1/eval_videos
```

### 3. SO-101 Training

```bash
# Cache V-JEPA 2.1 features & train with optional SAM3 region supervision
python cache_vjepa.py --help
python train.py --help
```

## License

MIT License. See [LICENSE](LICENSE).
