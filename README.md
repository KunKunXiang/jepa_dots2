# JEPA Dots 2

PyTorch implementation of **JEPA Dots 2** (`arXiv:2612.36972`) for both **LIBERO closed-loop simulation** and **real-robot manipulation (LeRobot v2.1)**, engineered to train and evaluate smoothly on a single 16GB GPU (e.g., RTX A4000) or scale to A100/H100.

## Highlights

- **Single-16GB-GPU Friendly**: ~9.5M trainable parameters (`4.33M` Qwen2.5-0.5B LoRA + `5.17M` Dots 2 downstream), ~13 GB peak VRAM with offline V-JEPA 2.1 feature caching and RAM-bounded chunked sampling.
- **Small-Batch Anti-Collapse Fixes**: Target stop-gradient (`detach_target_z`), strengthened `SubspaceSIGReg` (`w_sub=0.10`), VICReg-style variance floor (`w_var=0.25`), feature/proprioception noise regularization, and live `z_cos_sim` / `attn_entropy` / `ag_mass` diagnostics.
- **Simulator-Free Single-Target SAM 3.1 Region Supervision**: Uses pure RGB motion-diff (`min(|I_lift - I_0|, |I_end - I_0|)`) + robot gripper timing to disambiguate the exact manipulated object from identical distractors—100% domain-agnostic and transferable to real robots.
- **Fast Causal SDPA & High-Frequency Parallel Eval**: Optimized Qwen2.5-0.5B causal attention path (2.65× training speedup on RTX A4000), `--history_lag` ring buffer for high-frequency closed-loop replanning (`replan_steps=2`), and 4-way parallel LIBERO evaluation (`--task_ids`).
- **Real-Robot Ready**: Full LeRobot v2.1 multi-camera pipeline with SAM 3.1 sparse region supervision (`label_regions_sam3.py`) and Real-Time Chunking (`sample_actions_euler_rtc`).

## LIBERO-Spatial Results (Full 500-Episode Closed-Loop)

Evaluated across all 10 LIBERO-Spatial tasks × 50 official init states (**500 episodes**, zero simulator-privileged info, single RTX A4000 16GB):

| Run | Data / Updates | Key Changes | Inference | LIBERO-Spatial (500 eps) | Δ vs v1 |
| :--- | :---: | :--- | :---: | :---: | :---: |
| Baseline v1 | 5Hz / 2,400 | No anti-collapse (`z_cos = 0.993`, `H = 6.7`) | `replan=4` | 321 / 500 (**64.20%**) | — |
| Improved v2 | 5Hz / 3,000 | Anti-collapse (`z_cos = 0.12`) + feat/state noise | `replan=4` | 354 / 500 (**70.80%**) | +6.60% |
| Improved v2 | 5Hz / 4,500 | Anti-collapse (`z_cos = 0.08`, `ag_mass = 0.00`) | `replan=4` | 384 / 500 (**76.80%**) | +12.60% |
| Improved v2 | 5Hz / 4,500 | Same v2 checkpoint | `replan=4, bin` | 398 / 500 (**79.60%**) | +15.40% |
| Ablation v3 | 20Hz / 6,000 | Multi-bowl union `L_region` (3.4 ep, ambiguous) | `replan=4, bin` | 358 / 500 (**71.60%**) | +7.40% |
| Paper-Aligned v4 | 5Hz / 6,000 | Single-target SAM3 `L_region` (`ag_mass = 0.71`, un-annealed) | `replan=4, bin` | 386 / 500 (**77.20%**) | +13.00% |
| **Paper-Aligned v4** | **5Hz / 15,000** | **Single-target SAM3 `L_region` + 35 ep full cosine annealing** | **`replan=2, bin`** | **437 / 500 (87.40%)** | **+23.20%** |

> **9/10 tasks average `411 / 450 = 91.33%`** (with **3 tasks reaching 100.0%**). The only remaining outlier is T04 (black bowl inside dark wooden drawer at 128×128 contrast).

### Per-Task Breakdown (`v1 → v2 → v4 @ 15000`, Full 500 Episodes)

| Task | Description | v1 (`2400`) | v2 (`4500+bin`) | v4 (`6000+bin`) | **v4 (`15000+bin+r2`)** | Δ vs v1 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 00 | pick up the black bowl between the plate and the ramekin | 56.0% | 70.0% | 54.0% | **88.0%** (44/50) | **+32.0%** |
| 01 | pick up the black bowl next to the ramekin | 82.0% | 84.0% | 92.0% | **94.0%** (47/50) | +12.0% |
| 02 | pick up the black bowl from table center | 80.0% | 96.0% | 96.0% | **100.0%** (50/50) | **+20.0%** |
| 03 | pick up the black bowl on the cookie box | 92.0% | 96.0% | 96.0% | **100.0%** (50/50) | +8.0% |
| 04 | pick up the black bowl in the top drawer of the wooden cabinet | 60.0% | 56.0% | 32.0% | **52.0%** (26/50) | -8.0% |
| 05 | pick up the black bowl on the ramekin | 46.0% | 78.0% | 74.0% | **96.0%** (48/50) | **+50.0%** |
| 06 | pick up the black bowl next to the cookie box | 84.0% | 86.0% | 100.0% | **100.0%** (50/50) | +16.0% |
| 07 | pick up the black bowl on the stove | 42.0% | 72.0% | 66.0% | **80.0%** (40/50) | **+38.0%** |
| 08 | pick up the black bowl next to the plate | 32.0% | 78.0% | 84.0% | **78.0%** (39/50) | **+46.0%** |
| 09 | pick up the black bowl on the wooden cabinet | 68.0% | 80.0% | 78.0% | **86.0%** (43/50) | +18.0% |
| **Total** | **LIBERO-Spatial (500 episodes)** | **64.20%** | **79.60%** | **77.20%** | **87.40% (437/500)** | **+23.20%** |

See the complete debugging log, validation curves, ablations (`replan_steps=2`, `best.pt@12500`, RTC), and failure analysis in **[`experiments/libero_spatial/README.md`](experiments/libero_spatial/README.md)**.

## Training Methodology (v4 Best Practice — 87.40%)

Our final v4 recipe closely follows `arXiv:2612.36972` while adapting cleanly to a single 16GB GPU with zero simulator-only shortcuts:

1. **Offline Frozen V-JEPA 2.1 Feature Caching (`cache_vjepa_libero.py`)**:
   - Extract BF16 spatial tokens (`24×24×1024`) from **blocks 17 & 23** of frozen `V-JEPA 2.1 ViT-L/16 384` across both views (`agentview` + `wrist`).
   - Sample at `stride=4` (5Hz visual grid on 20Hz LIBERO, `~13,794` training windows, `~70 GB` on NVMe) with `window_dt=4` (`t_prev = t-4`, `t_cur = t`, `t_fut = t+4`), 2 clean control tokens summarizing `a[t:t+4]`, and an 8-step 20Hz action chunk `a[t:t+8]`.
   - Use stratified chunked demo sampling (`--num_chunks 10 --cache_maxsize 55`) so every chunk fits 100% in host RAM (~11–12 GB total, zero swap thrashing) at **`0.277 upd/s`** on RTX A4000.
2. **Simulator-Free Single-Target SAM 3.1 Region Supervision (`label_regions_libero_sam3.py`)**:
   - Multi-instance union prompts fail when identical distractor objects exist (v3 dropped to `71.6%`). Instead, we detect the grasp instant `t_grasp` from the robot's own gripper action and compute a pure-RGB post-lift motion-diff map `min(|I(t_lift) - I(t_0)|, |I(t_end) - I(t_0)|)` (immune to transient arm occlusion).
   - Among SAM 3.1 `"small bowl"` candidates on pre-grasp `agentview` frames, we select the **single mask that actually moved**; near grasp on `wrist`, we pick the candidate closest to image center; post-lift frames supervise the unique `"white plate"` destination.
   - Supervises `CrossViewTaskReadout` with `w_region=0.10, w_attn_ent=0.0` (restoring third-person attention `ag_mass: 0.00 → 0.69`, `H ≈ 1.46`, with **no masks needed at inference**).
3. **Small-Batch Anti-Collapse & Noise Regularization (`losses/joint_loss.py`)**:
   - Joint objective: `L = L_pred(detach_target_z=True) + L_flow + 0.10 * L_sub + 0.25 * L_var + 0.10 * L_region`.
   - `detach_target_z=True` + VICReg std floor (`std >= 0.5`) completely eliminates representation collapse under `microbatch=8` (`z_cos_sim: 0.993 → 0.05–0.12`, `z_std ≈ 0.91`).
   - Light Gaussian feature/proprio noise (`feat_noise_std=0.02, state_noise_std=0.01` for steps `0–6,000`, annealed to `0.01 / 0.005` for steps `6,000–15,000`) prevents static-cache overfitting while sharpening fine contact precision.
4. **Paper-Aligned Optimization & Full Cosine Annealing**:
   - `AdamW` with differential learning rates (`lr_lora=2e-5` on Qwen2.5-0.5B rank-32 LoRA, `lr_downstream=1e-4` on downstream controller, `weight_decay=0.01`, `grad_clip=1.0`).
   - Effective `batch_size=32` (`microbatch=8, grad_accum=4`), `warmup_updates=600`, cosine decay to 5% over **`15,000` updates (~35 epochs, ~15h on A4000)**.
5. **High-Frequency Closed-Loop Inference (`eval_libero_server.py`)**:
   - 8-step Euler flow sampling with `--binarize_gripper` (`±1.0`) and `--replan_steps 2` paired with `--history_lag 2` (ring buffer keeps `t_prev = t-4` aligned with training `window_dt=4` while doubling closed-loop reactivity near object contact).

## Architecture Overview

- **Frozen Visual Backbone**: `V-JEPA 2.1 ViT-L/16 384` (`apiantonio/vjepa2.1-vit-large-384`), extracting blocks 17 & 23 (`24×24` spatial tokens per view).
- **Vision-Language Backbone**: `JEPA-WAM` visual projector (`1024 → 896 → 896`) + `Qwen2.5-0.5B` with trainable rank-32 LoRA on `q/k/v/o` projections.
- **Downstream Policy (`models/dots2.py`)**:
  - `VisualAdapter`: Fuses blocks 17 & 23 into `24×24×256` grids with a 2-layer intra-view Transformer.
  - `SpatialSoftmaxPooler`: Channel-wise spatial softmax pooling into 192-dim visual latents `z`.
  - `CrossViewTaskReadout`: Object & destination queries attending to instruction tokens and cross-view patches (supervised by sparse SAM 3.1 `L_region`).
  - `MaskedMoT`: 4-layer masked Mixture-of-Transformers (width 192, 4 heads) jointly trained with future latent prediction (`L_pred`), flow-matching action velocity (`L_flow`), Subspace SIGReg (`L_sub`), variance floor (`L_var`), and region supervision (`L_region`).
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
│   └── libero_spatial/           # Full training/debugging log & 500-episode eval JSONs (v1–v4)
├── cache_vjepa_libero.py         # Offline V-JEPA 2.1 feature caching for LIBERO
├── label_regions_libero_sam3.py  # Simulator-free single-target SAM 3.1 region labeler for LIBERO
├── train_libero_cached.py        # Fast cached-feature LIBERO training (SwanLab + L_region)
├── train_libero.py               # Online LIBERO training
├── eval_libero_server.py         # Local HTTP policy server (--binarize_gripper, --history_lag, --use_rtc)
├── libero_sim/
│   └── eval_libero_client.py     # Headless EGL LIBERO client (--task_ids for parallel eval)
├── cache_vjepa.py                # Offline V-JEPA 2.1 feature caching for real robot
├── label_regions_sam3.py         # SAM 3.1 sparse region labeling for real robot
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

### 2. LIBERO-Spatial v4 Pipeline (87.40% on Single RTX A4000)

```bash
# Step 1: Cache frozen V-JEPA 2.1 features (stride=4 -> 5Hz, ~70GB, ~12 min on A4000)
python cache_vjepa_libero.py \
  --dataset_dir /path/to/libero_spatial \
  --out_dir ./cache_vjepa_libero_spatial_5hz \
  --stride 4

# Step 2: Generate simulator-free single-target SAM 3.1 region labels (two-stage env isolation)
python label_regions_libero_sam3.py export \
  --dataset_dir /path/to/libero_spatial \
  --tmp_dir ./data_meta/tmp_libero_sam3_single
# (in sam3 env):
python label_regions_libero_sam3.py label \
  --tmp_dir ./data_meta/tmp_libero_sam3_single \
  --out_path ./data_meta/region_labels_libero_spatial_sam3_single.pt

# Step 3: Train Dots 2 v4 (15,000 updates ≈ 35 epochs, ~15h on RTX A4000)
python train_libero_cached.py \
  --dataset_dir /path/to/libero_spatial \
  --cache_dir ./cache_vjepa_libero_spatial_5hz \
  --run_dir ./runs/dots2_libero_spatial_5hz_v4 \
  --stride 4 --window_dt 4 --num_chunks 10 --cache_maxsize 55 \
  --region_labels ./data_meta/region_labels_libero_spatial_sam3_single.pt \
  --w_region 0.10 --w_attn_ent 0.0 \
  --w_pred 1.0 --w_sub 0.10 --w_var 0.25 \
  --feat_noise_std 0.02 --state_noise_std 0.01 \
  --microbatch 8 --grad_accum 4 \
  --max_updates 15000 --warmup_updates 600 \
  --lr_lora 2e-5 --lr_downstream 1e-4 --weight_decay 0.01 \
  --eval_every 500 --save_steps 6000,9000,12000,15000 \
  --resume ./runs/dots2_libero_spatial_5hz_v4/latest.pt
```

### 3. LIBERO-Spatial High-Frequency Closed-Loop Evaluation

Start 4 policy servers in your GPU environment (`--history_lag 2` keeps `t_prev = t-4` aligned when `replan_steps=2`):
```bash
for p in 8765 8766 8767 8768; do
  python eval_libero_server.py \
    --ckpt ./runs/dots2_libero_spatial_5hz_v4/ckpt_15000.pt \
    --host 127.0.0.1 --port $p --euler_steps 8 \
    --binarize_gripper --history_lag 2 &
done
```

Run 4 parallel EGL evaluation clients in your LIBERO environment:
```bash
MUJOCO_GL=egl python libero_sim/eval_libero_client.py --server_url http://127.0.0.1:8765 --num_trials_per_task 50 --replan_steps 2 --max_steps 220 --task_ids 0,1,2 &
MUJOCO_GL=egl python libero_sim/eval_libero_client.py --server_url http://127.0.0.1:8766 --num_trials_per_task 50 --replan_steps 2 --max_steps 220 --task_ids 3,4,5 &
MUJOCO_GL=egl python libero_sim/eval_libero_client.py --server_url http://127.0.0.1:8767 --num_trials_per_task 50 --replan_steps 2 --max_steps 220 --task_ids 6,7 &
MUJOCO_GL=egl python libero_sim/eval_libero_client.py --server_url http://127.0.0.1:8768 --num_trials_per_task 50 --replan_steps 2 --max_steps 220 --task_ids 8,9 &
wait
```

### 4. Real-Robot Training (LeRobot v2.1 + SAM 3.1 Region Supervision)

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
