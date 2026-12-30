"""Real RTX A4000 end-to-end smoke test & benchmark on 1225 dataset.

Measures:
1. Exact frozen vs trainable parameter counts (with strict WAM & V-JEPA weight loading)
2. Training peak VRAM & throughput at microbatch=4 and microbatch=8 (BF16 + Qwen grad checkpointing)
3. Real loss descent over 5 optimization steps on a real batch from 1225
4. Inference peak VRAM & P50/P95 closed-loop latency (batch=1, BF16, 8-step Euler, cached t-1)
"""

import json
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.lerobot_v21_dataset import Dots2LeRobotV21Dataset, NormStats
from losses.joint_loss import Dots2JointLoss
from models.backbones import Dots2FullModel


def main():
    device = torch.device("cuda:0")
    print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.2f} GB)")

    # 1. Load real 1225 train samples
    split = json.load(open("/home/zju/lerobot_datasets/dots2_so101/data_meta/split_1225_v1.json"))
    stats = NormStats.from_dict(json.load(open("/home/zju/lerobot_datasets/dots2_so101/data_meta/norm_stats_1225_v1.json")))
    ds = Dots2LeRobotV21Dataset(split["dataset"], split["train"][:4], stats, load_images=True)

    print("Loading 8 real samples from 1225...")
    samples = [ds[i * 15] for i in range(8)]

    def collate(items):
        return {
            "images_prev": torch.stack([x["images_prev"] for x in items]).to(device, dtype=torch.bfloat16),
            "images_cur": torch.stack([x["images_cur"] for x in items]).to(device, dtype=torch.bfloat16),
            "images_fut": torch.stack([x["images_fut"] for x in items]).to(device, dtype=torch.bfloat16),
            "state_prev": torch.stack([x["state_prev"] for x in items]).to(device, dtype=torch.bfloat16),
            "state_cur": torch.stack([x["state_cur"] for x in items]).to(device, dtype=torch.bfloat16),
            "clean_actions_2": torch.stack([x["clean_actions_2"] for x in items]).to(device, dtype=torch.bfloat16),
            "actions_8": torch.stack([x["actions_8"] for x in items]).to(device, dtype=torch.bfloat16),
            "instructions": [x["instruction"] for x in items],
        }

    # 2. Build full model
    t0 = time.time()
    model = Dots2FullModel(lora_r=32, gradient_checkpointing=True, dtype=torch.bfloat16).to(device)
    model.downstream.to(dtype=torch.bfloat16)
    loss_fn = Dots2JointLoss().to(device)

    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    lora_p = sum(p.numel() for p in model.vlm.parameters() if p.requires_grad)
    down_p = sum(p.numel() for p in model.downstream.parameters() if p.requires_grad)
    print(f"Model loaded in {time.time()-t0:.1f}s:")
    print(f"  Total params:     {total_p/1e6:.2f}M")
    print(f"  Trainable params: {train_p/1e6:.2f}M ({100*train_p/total_p:.2f}%) = LoRA {lora_p/1e6:.2f}M + Downstream {down_p/1e6:.2f}M")

    # 3. Benchmark training at microbatch=4 and microbatch=8
    opt = torch.optim.AdamW(model.parameter_groups(lr_lora=2e-5, lr_downstream=1e-4))
    for mb in [4, 8]:
        batch = collate(samples[:mb])
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model.train()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        ts = time.time()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out, target_vel = model.forward_train(**batch)
            loss, metrics = loss_fn(
                pred_z_future=out["pred_z_future"],
                target_z_future=out["target_z_future"],
                pred_velocity=out["pred_velocity"],
                target_velocity=target_vel,
                z_visual_all=out["z_visual_all"],
                attn_weights=out["attn_weights"],
            )
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        torch.cuda.synchronize()
        dt = (time.time() - ts) * 1000
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        res_gb = torch.cuda.max_memory_reserved() / 1e9
        print(f"[TRAIN online V-JEPA] microbatch={mb}: {dt:.1f} ms/step, peak_alloc={peak_gb:.2f} GB, peak_res={res_gb:.2f} GB, loss={metrics['loss_total']:.4f}, grad_norm={float(grad_norm):.2f}")

    # 4. Verify 5-step overfit descent on mb=4
    batch4 = collate(samples[:4])
    losses = []
    for step in range(5):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out, target_vel = model.forward_train(**batch4)
            loss, m = loss_fn(
                pred_z_future=out["pred_z_future"],
                target_z_future=out["target_z_future"],
                pred_velocity=out["pred_velocity"],
                target_velocity=target_vel,
                z_visual_all=out["z_visual_all"],
                attn_weights=out["attn_weights"],
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        losses.append(round(m["loss_total"], 4))
    print(f"[TRAIN 5-step sanity] losses={losses}, z_std={m['z_std']:.4f}")

    # 5. Benchmark closed-loop inference (batch=1, cached t-1, 8-step Euler)
    del opt
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model.eval()
    b1 = collate(samples[:1])

    # Warmup + cache prev
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _, cached = model.predict_action_chunk(
            b1["images_prev"], b1["images_cur"], b1["state_prev"], b1["state_cur"], b1["instructions"]
        )
        torch.cuda.synchronize()

        times_ms = []
        for _ in range(15):
            t_s = time.time()
            act, cached = model.predict_action_chunk(
                b1["images_prev"], b1["images_cur"], b1["state_prev"], b1["state_cur"], b1["instructions"],
                cached_prev_feats=cached, num_euler_steps=8,
            )
            torch.cuda.synchronize()
            times_ms.append((time.time() - t_s) * 1000)

    p50 = float(np.percentile(times_ms, 50))
    p95 = float(np.percentile(times_ms, 95))
    inf_peak = torch.cuda.max_memory_allocated() / 1e9
    print(f"[INFER batch=1, cached t-1, 8-step Euler]: P50={p50:.1f} ms, P95={p95:.1f} ms, peak_alloc={inf_peak:.2f} GB, out_shape={tuple(act.shape)}")


if __name__ == "__main__":
    main()
