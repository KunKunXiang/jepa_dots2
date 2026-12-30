# LIBERO-Spatial Training & Debugging Log (Single RTX A4000 16GB)

This document records the complete training, diagnosis, anti-collapse fixes, throughput optimizations, and full **500-episode** closed-loop evaluation results for **JEPA Dots 2** on **LIBERO-Spatial**, all run on a **single NVIDIA RTX A4000 (16GB)** without using any simulator-privileged information (no ground-truth object poses or simulator segmentation masks).

---

## 1. Benchmark Summary (Full 500-Episode Closed-Loop Evaluation)

All evaluations use identical closed-loop settings:
- Suite: `libero_spatial` (10 tasks × 50 official init states = **500 episodes**)
- Policy server: `euler_steps=8`, `binarize_gripper=False`, `use_rtc=False`
- Rollout client: `replan_steps=4` (5Hz replanning on 20Hz LIBERO), `max_steps=220`, `resolution=128`, `seed=7`

| Task | Description | v1 (`2400`) | v2 (`3000`) | v2 (`4500`) | **v2 (`4500` + binarize)** | Δ vs v1 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 00 | pick up the black bowl between the plate and the ramekin | 28/50 (56.0%) | 41/50 (82.0%) | 37/50 (74.0%) | **35/50 (70.0%)** | +14.0% |
| 01 | pick up the black bowl next to the ramekin | 41/50 (82.0%) | 36/50 (72.0%) | 45/50 (90.0%) | **42/50 (84.0%)** | +2.0% |
| 02 | pick up the black bowl from table center | 40/50 (80.0%) | 47/50 (94.0%) | 49/50 (98.0%) | **48/50 (96.0%)** | +16.0% |
| 03 | pick up the black bowl on the cookie box | 46/50 (92.0%) | 43/50 (86.0%) | 42/50 (84.0%) | **48/50 (96.0%)** | +4.0% |
| 04 | pick up the black bowl in the top drawer of the wooden cabinet | 30/50 (60.0%) | 27/50 (54.0%) | 31/50 (62.0%) | **28/50 (56.0%)** | -4.0% |
| 05 | pick up the black bowl on the ramekin | 23/50 (46.0%) | 39/50 (78.0%) | 39/50 (78.0%) | **39/50 (78.0%)** | **+32.0%** |
| 06 | pick up the black bowl next to the cookie box | 42/50 (84.0%) | 38/50 (76.0%) | 41/50 (82.0%) | **43/50 (86.0%)** | +2.0% |
| 07 | pick up the black bowl on the stove | 21/50 (42.0%) | 21/50 (42.0%) | 33/50 (66.0%) | **36/50 (72.0%)** | **+30.0%** |
| 08 | pick up the black bowl next to the plate | 16/50 (32.0%) | 34/50 (68.0%) | 35/50 (70.0%) | **39/50 (78.0%)** | **+46.0%** |
| 09 | pick up the black bowl on the wooden cabinet | 34/50 (68.0%) | 28/50 (56.0%) | 32/50 (64.0%) | **40/50 (80.0%)** | +12.0% |
| **Total** | **LIBERO-Spatial (500 episodes)** | **321/500 (64.20%)** | **354/500 (70.80%)** | **384/500 (76.80%)** | **398/500 (79.60%)** | **+15.40%** |

Raw per-task JSON results are archived alongside this log:
- [`eval_v1_2400.json`](eval_v1_2400.json)
- [`eval_v2_3000.json`](eval_v2_3000.json)
- [`eval_v2_4500.json`](eval_v2_4500.json)
- [`eval_v2_4500_bin.json`](eval_v2_4500_bin.json)

---

## 2. Root-Cause Diagnosis of Baseline v1 (64.20%)

Inspecting rollout videos and running quantitative representation diagnostics on `v1` (`update=2400`, `microbatch=8, grad_accum=8`, `w_region=0.0`) revealed **three concrete issues**:

1. **Severe visual latent collapse (`z`) under small microbatch (`B=8`)**:
   - Pairwise cosine similarity of `SpatialSoftmaxPooler` visual latent `z` across different tasks & timesteps reached **`0.9927`** (agentview) and **`0.9787`** (wrist), with `val_z_std` shrinking monotonically (`0.1015 → 0.0671`).
   - Cause: un-detached `target_z_future` in `L_pred` actively pulled all frames toward a constant vector (`val_loss_pred` collapsed to `0.0132`), overwhelming `SubspaceSIGReg` (`w_sub=0.04`) estimated from only `microbatch=8` samples.
2. **Diffuse `CrossViewTaskReadout` attention without region supervision**:
   - Without `L_region` (`w_region=0.0`), `CrossViewTaskReadout` attention entropy stayed at **`6.60 – 6.82 / 7.05`** (where $\ln(1152) = 7.05$ is completely uniform noise across all patches).
   - Failure videos confirmed language grounding was correct (the robot always approached the right bowl), but fine-grained contact/grasp precision failed on tight-tolerance tasks (Task 08 `32%`, Task 07 `42%`, Task 05 `46%`).
3. **Early overfitting on static 5Hz cached features**:
   - Caching every 4th frame of 20Hz LIBERO demos (`stride=4`) yielded 13,794 static windows without image augmentation. By update `2400`, `train_flow` dropped sharply (`0.747 → 0.670`) while `val_action_mae` plateaued (`0.1495 → 0.1496`).

---

## 3. Sim-and-Real-Agnostic Fixes Applied in v2

Because simulation is used to validate methods intended for **real-robot deployment**, all fixes were designed to be 100% domain-agnostic (zero simulator-only tricks):

1. **Anti-Collapse Losses (`losses/joint_loss.py`)**:
   - `detach_target_z=True`: stop-gradient on `target_z_future` in `L_pred` (standard JEPA target detach).
   - `w_sub=0.10` (up from `0.04`) + `w_var=0.25`: VICReg-style hinge std floor (`std >= 0.5`) across each `(camera, time)` group, robust even at `microbatch=8`.
   - `w_attn_ent`: mild entropy regularization when region masks are unavailable (`0.01` for updates `0–3000`, relaxed to `0.001` for updates `3000–4500` to prevent over-sharpening onto a single patch; kept `0.0` in real-robot `train.py` where SAM3 region labels provide `L_region`).
2. **Feature & Proprioception Noise Regularization (`train_libero_cached.py`, `train.py`)**:
   - `feat_noise_std=0.02` on cached V-JEPA features + `state_noise_std=0.01` on normalized proprioception during training.
3. **Live Representation Diagnostics**:
   - Added `z_cos_sim` and `attn_entropy` logging to stdout, `train_log.jsonl`, and SwanLab.
4. **2.65× Training Throughput Optimization on RTX A4000 (`0.106 → 0.279 upd/s`)**:
   - Removed 64 trailing zero placeholders after instruction tokens in causal `WAMQwenLoRABackbone.encode_instruction_with_vision` (`models/backbones.py`), which are mathematically unreachable by causal `inst_hidden` and previously broke right-only padding for fast SDPA kernels.
   - Moved the 70GB 5Hz feature cache from HDD to NVMe SSD.
   - Switched `grad_accum` from `8` to `4` (effective batch 32) at update 600, reducing peak VRAM from `13.65 GB` to `12.99 GB` and cutting step time from `9.5s` to `3.6s`.

---

## 4. Validation Progression (v2)

| Update | `val_flow` | `val_pred` | `val_z_std` | `val_attn_H` | `val_MAE` | `pos_MAE` | `rot_MAE` | `grip_MAE` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 300 | 1.1207 | 0.5115 | 0.377 | 1.46 | 0.2268 | 0.2921 | 0.0514 | 0.5573 |
| 600 | 0.9405 | 0.3316 | 0.419 | 0.54 | 0.1946 | 0.2475 | 0.0481 | 0.4758 |
| 1200 | 0.8255 | 0.2403 | 0.431 | 0.36 | 0.1704 | 0.2150 | 0.0435 | 0.4176 |
| 1800 | 0.7869 | 0.1989 | 0.434 | 0.31 | 0.1593 | 0.2010 | 0.0438 | 0.3809 |
| 2400 | 0.7748 | 0.1905 | 0.440 | 0.28 | 0.1516 | 0.1934 | 0.0437 | 0.3499 |
| 3000 | 0.7468 | 0.1907 | 0.445 | 0.25 | 0.1464 | 0.1841 | 0.0415 | 0.3478 |
| 3600 | 0.7344 | 0.1894 | 0.448 | 0.27 | 0.1431 | 0.1843 | 0.0412 | 0.3257 |
| 4200 | 0.7282 | 0.1891 | 0.449 | 0.28 | 0.1433 | 0.1820 | 0.0411 | 0.3338 |
| **4500** | **0.7282** | **0.1897** | **0.449** | **0.28** | **0.1417** | **0.1810** | **0.0410** | **0.3256** |

Key contrast vs v1:
- `train z_cos_sim` dropped from **`0.9927`** (collapsed) to **`0.07 – 0.13`** (diverse, orthogonal visual latents).
- `val z_std` increased **6.7×** (`0.0671 → 0.4494`).
- Closed-loop LIBERO-Spatial success rose monotonically: **`64.20% → 70.80% → 76.80%`** with the worst-performing task jumping from **`32% → 62%`**.

---

## 5. Inference-Time Ablations on the 4 Hardest Tasks (`ckpt_4500.pt`)

To isolate inference-time effects on the 4 lowest-scoring tasks (`Task 04, 07, 08, 09`, 200 episodes total), we compared default Euler sampling against `--binarize_gripper` and `--use_rtc`:

| Task | Default (`ckpt_4500`) | `+ RTC + binarize_gripper` | **`+ binarize_gripper` only (no RTC)** | Δ vs Default |
| :---: | :---: | :---: | :---: | :---: |
| 04 (top drawer) | **31/50 (62.0%)** | **31/50 (62.0%)** | 28/50 (56.0%) | -6.0% |
| 07 (on stove) | 33/50 (66.0%) | 34/50 (68.0%) | **36/50 (72.0%)** | **+6.0%** |
| 08 (next to plate) | 35/50 (70.0%) | 28/50 (56.0%) | **39/50 (78.0%)** | **+8.0%** |
| 09 (wooden cabinet) | 32/50 (64.0%) | 35/50 (70.0%) | **40/50 (80.0%)** | **+16.0%** |
| **4-Task Total** | **131/200 (65.5%)** | **128/200 (64.0%)** | **143/200 (71.5%)** | **+6.0% (+12 eps)** |

Takeaways:
- **`--binarize_gripper` (without RTC)** adds a clean **+6.0%** across the 4 hardest tasks (equivalent to **~79.2%** overall if applied to the full 500-episode suite), eliminating borderline gripper hesitation (`|pred_grip| < 0.5`).
- **`--use_rtc` hurts synchronous LIBERO simulation** (`-7.5%` vs binarize-only): without real-world inference latency, pulling new chunks toward previous chunks slows down reactive visual correction (Task 08 dropped from `78% → 56%`).
- Quantitative readout diagnostics on `ckpt_4500.pt` also showed that without `L_region`, `CrossViewTaskReadout` placed `~100%` attention on the wrist view (`ag_mass = 0.00` on 9/10 tasks) — confirming that **SAM3 sparse region supervision (`w_region=0.10`, `w_attn_ent=0.0`)** is the key missing lever for multi-view grounding.

---

## 6. Reproducing This Experiment

```bash
# 1. Cache 5Hz V-JEPA 2.1 features (stride=4 on 20Hz LIBERO -> ~70GB, ~12 min on A4000)
python cache_vjepa_libero.py \
  --dataset_dir ./libero_sim/datasets/libero_spatial \
  --out_dir ./cache_vjepa_libero_spatial_5hz \
  --stride 4 --batch_frames 16

# 2. Train Dots 2 v2 with anti-collapse & noise regularization (~3.6s/upd on A4000)
python train_libero_cached.py \
  --dataset_dir ./libero_sim/datasets/libero_spatial \
  --cache_dir ./cache_vjepa_libero_spatial_5hz \
  --run_dir ./runs/dots2_libero_spatial_5hz_v2 \
  --stride 4 --microbatch 8 --grad_accum 4 \
  --max_updates 6000 --warmup_updates 300 \
  --w_pred 1.0 --w_sub 0.10 --w_var 0.25 --w_attn_ent 0.001 \
  --feat_noise_std 0.02 --state_noise_std 0.01 \
  --save_steps 1500,3000,4500,6000

# 3. 4-way parallel 500-episode closed-loop evaluation (~25 min total on 16GB A4000)
# Start 4 policy servers on ports 8765-8768 (~2.9GB VRAM each):
for p in 8765 8766 8767 8768; do
  python eval_libero_server.py --ckpt ./runs/dots2_libero_spatial_5hz_v2/ckpt_4500.pt --port $p &
done

# Run 4 EGL evaluation clients in parallel:
MUJOCO_GL=egl python libero_sim/eval_libero_client.py --server_url http://127.0.0.1:8765 --num_trials_per_task 50 --task_ids 0,1,2 &
MUJOCO_GL=egl python libero_sim/eval_libero_client.py --server_url http://127.0.0.1:8766 --num_trials_per_task 50 --task_ids 3,4,5 &
MUJOCO_GL=egl python libero_sim/eval_libero_client.py --server_url http://127.0.0.1:8767 --num_trials_per_task 50 --task_ids 6,7 &
MUJOCO_GL=egl python libero_sim/eval_libero_client.py --server_url http://127.0.0.1:8768 --num_trials_per_task 50 --task_ids 8,9 &
wait
```

## 7. Gap to Paper Reference (96.0%) & Next Steps

The JEPA Dots 2 paper (`arXiv:2612.36972`) reports **96.0%** on LIBERO-Spatial. Our 5Hz cached run reaches **76.80%** at 4,500 updates under three deliberate constraints:
1. **5Hz (`stride=4`) caching**: uses only 25% of 20Hz demonstration frames (skipping many 2–4 frame grasp/release contact transitions); switching to `stride=2` or `stride=1` directly increases contact-frame density.
2. **No region supervision on LIBERO (`w_region=0.0`)**: enabling SAM3 sparse region labeling (`label_regions_sam3.py` + `w_region=0.10`, already integrated for real-robot training) directly supervises `CrossViewTaskReadout` without simulator-only shortcuts.
3. **Training horizon**: stopped at 4,500/6,000 updates before full cosine annealing.
