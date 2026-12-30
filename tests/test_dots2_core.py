"""Mandatory §10 unit tests for JEPA Dots 2 SO-101 implementation.

Tests:
1. Shapes & MoT Table 1 attention mask structure
2. Language isolation: changing instruction leaves H and future prediction S strictly invariant
3. Anti-leakage: changing clean_actions_2 (C) or future visual target leaves action velocity strictly invariant
4. Gradient coupling: L_pred updates both predictor and target spatial-projection (no detach);
   L_flow updates action expert + task readout + adapter; frozen params stay grad-free
5. Subspace SIGReg: constant visual z incurs high penalty vs isotropic Gaussian; applied before proprioception
6. Normalization round-trip & 8-step Euler inference determinism
"""

import os
import sys
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.dots2 import Dots2Downstream, build_mot_train_mask
from models.lora import LoRALinear, inject_lora
from losses.joint_loss import Dots2JointLoss
from data.lerobot_v21_dataset import NormStats


def _make_dummy_batch(B: int = 4, V: int = 2, N: int = 576, L: int = 12, device="cpu"):
    torch.manual_seed(7)
    return {
        "b17_prev": torch.randn(B, V, N, 1024, device=device),
        "b23_prev": torch.randn(B, V, N, 1024, device=device),
        "b17_cur": torch.randn(B, V, N, 1024, device=device),
        "b23_cur": torch.randn(B, V, N, 1024, device=device),
        "b17_fut": torch.randn(B, V, N, 1024, device=device),
        "b23_fut": torch.randn(B, V, N, 1024, device=device),
        "state_prev": torch.randn(B, 6, device=device),
        "state_cur": torch.randn(B, 6, device=device),
        "inst_hidden": torch.randn(B, L, 896, device=device),
        "inst_mask": torch.ones(B, L, dtype=torch.bool, device=device),
        "clean_actions_2": torch.randn(B, 2, 6, device=device),
        "noisy_actions": torch.randn(B, 8, 6, device=device),
        "tau": torch.rand(B, device=device),
    }


def test_shapes_and_mask():
    mask = build_mot_train_mask(num_views=2, action_horizon=8)
    assert mask.shape == (19, 19)
    # H (0..3) cannot see S (4..5), G (6..8), C (9..10), U (11..18)
    assert not mask[0:4, 4:].any(), "H leaked into non-H!"
    # S (4..5) cannot see G (6..8) or U (11..18)
    assert not mask[4:6, 6:9].any(), "S saw G!"
    assert not mask[4:6, 11:19].any(), "S saw U!"
    # U (11..18) cannot see S (4..5) or C (9..10)
    assert not mask[11:19, 4:6].any(), "U saw S!"
    assert not mask[11:19, 9:11].any(), "U saw clean C!"
    print("[PASS] test_shapes_and_mask")


def test_language_isolation():
    model = Dots2Downstream().eval()
    batch = _make_dummy_batch(B=2)
    with torch.no_grad():
        out1 = model.forward_train(**batch)
        batch2 = dict(batch)
        batch2["inst_hidden"] = torch.randn_like(batch["inst_hidden"]) * 10.0
        out2 = model.forward_train(**batch2)

    h_diff = (out1["H"] - out2["H"]).abs().max().item()
    s_diff = (out1["pred_z_future"] - out2["pred_z_future"]).abs().max().item()
    u_diff = (out1["pred_velocity"] - out2["pred_velocity"]).abs().max().item()
    assert h_diff < 1e-6, f"H changed with instruction! diff={h_diff}"
    assert s_diff < 1e-6, f"Future prediction S changed with instruction! diff={s_diff}"
    assert u_diff > 1e-4, f"Action velocity did not respond to instruction! diff={u_diff}"
    print(f"[PASS] test_language_isolation (H_diff={h_diff:.2e}, S_diff={s_diff:.2e}, U_diff={u_diff:.3e})")


def test_policy_anti_leakage():
    model = Dots2Downstream().eval()
    batch = _make_dummy_batch(B=2)
    with torch.no_grad():
        out1 = model.forward_train(**batch)
        batch2 = dict(batch)
        batch2["clean_actions_2"] = torch.randn_like(batch["clean_actions_2"]) * 50.0
        batch2["b17_fut"] = torch.randn_like(batch["b17_fut"]) * 50.0
        batch2["b23_fut"] = torch.randn_like(batch["b23_fut"]) * 50.0
        out2 = model.forward_train(**batch2)

    u_diff = (out1["pred_velocity"] - out2["pred_velocity"]).abs().max().item()
    s_diff = (out1["pred_z_future"] - out2["pred_z_future"]).abs().max().item()
    assert u_diff < 1e-6, f"Action policy leaked clean C or future image! diff={u_diff}"
    assert s_diff > 1e-4, f"Future predictor did not respond to C! diff={s_diff}"
    print(f"[PASS] test_policy_anti_leakage (U_diff={u_diff:.2e}, S_diff={s_diff:.3e})")


def test_gradient_coupling_and_lora():
    model = Dots2Downstream().train()
    loss_fn = Dots2JointLoss()
    batch = _make_dummy_batch(B=4)

    # Test L_pred alone updates BOTH pred_head AND spatial_pool (target projection, no detach)
    out = model.forward_train(**batch)
    l_pred = ((out["pred_z_future"] - out["target_z_future"]) ** 2).mean()
    l_pred.backward()
    assert model.pred_head.weight.grad is not None and model.pred_head.weight.grad.abs().sum() > 0
    assert model.spatial_pool.proj[0].weight.grad is not None and model.spatial_pool.proj[0].weight.grad.abs().sum() > 0
    # And L_pred must NOT flow non-zero gradient into action_head or task_readout
    assert model.action_head.weight.grad is None or model.action_head.weight.grad.abs().sum() == 0
    assert model.task_readout.out_proj.weight.grad is None or model.task_readout.out_proj.weight.grad.abs().sum() == 0

    # Test full joint loss
    model.zero_grad()
    out = model.forward_train(**batch)
    target_vel = torch.randn_like(out["pred_velocity"])
    total, metrics = loss_fn(
        pred_z_future=out["pred_z_future"],
        target_z_future=out["target_z_future"],
        pred_velocity=out["pred_velocity"],
        target_velocity=target_vel,
        z_visual_all=out["z_visual_all"],
        attn_weights=out["attn_weights"],
    )
    total.backward()
    assert model.action_head.weight.grad is not None
    assert model.task_readout.out_proj.weight.grad is not None
    assert not torch.isnan(total)

    # Test LoRA freezing
    dummy_llm = torch.nn.Sequential(torch.nn.Linear(64, 64))
    dummy_llm.q_proj = torch.nn.Linear(64, 64)
    n_rep = inject_lora(dummy_llm, target_names=("q_proj",), r=32)
    assert n_rep == 1
    assert not dummy_llm.q_proj.base.weight.requires_grad
    assert dummy_llm.q_proj.lora_A.requires_grad and dummy_llm.q_proj.lora_B.requires_grad
    print(f"[PASS] test_gradient_coupling_and_lora (metrics={ {k: round(v,4) for k,v in metrics.items()} })")


def test_sigreg_anti_collapse():
    loss_fn = Dots2JointLoss()
    z_gauss = torch.randn(16, 4, 192)
    z_collapsed = torch.ones(16, 4, 192) * 0.5 + torch.randn(16, 4, 192) * 1e-4
    l_gauss, _ = loss_fn.sigreg(z_gauss)
    l_col, _ = loss_fn.sigreg(z_collapsed)
    assert l_col > l_gauss * 3.0, f"SIGReg failed to penalize collapse: gauss={l_gauss:.4f}, col={l_col:.4f}"
    print(f"[PASS] test_sigreg_anti_collapse (gauss={l_gauss:.4f}, collapsed={l_col:.4f})")


def test_norm_and_euler_inference():
    stats = NormStats(
        state_mean=np.zeros(6, dtype=np.float32),
        state_std=np.ones(6, dtype=np.float32) * 0.5,
        action_mean=np.array([0.1, -0.2, 0.3, -0.4, 0.5, -0.6], dtype=np.float32),
        action_std=np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7], dtype=np.float32),
    )
    raw = np.random.randn(8, 6).astype(np.float32)
    rec = stats.denormalize_action(stats.normalize_action(raw))
    assert np.allclose(raw, rec, atol=1e-6)

    model = Dots2Downstream().eval()
    batch = _make_dummy_batch(B=1)
    with torch.inference_mode():
        ctx = model.build_context(
            batch["b17_prev"], batch["b23_prev"],
            batch["b17_cur"], batch["b23_cur"],
            batch["state_prev"], batch["state_cur"],
            batch["inst_hidden"], batch["inst_mask"],
        )
        eps = torch.randn(1, 8, 6)
        a1 = model.sample_actions_euler(ctx["H"], ctx["G"], num_steps=8, noise=eps)
        a2 = model.sample_actions_euler(ctx["H"], ctx["G"], num_steps=8, noise=eps)
        assert a1.shape == (1, 8, 6)
        assert torch.allclose(a1, a2, atol=1e-6)
    print(f"[PASS] test_norm_and_euler_inference (trainable_params={sum(p.numel() for p in model.parameters())/1e6:.2f}M)")


def test_anti_collapse_and_diagnostics():
    model = Dots2Downstream().train()
    loss_fn = Dots2JointLoss(w_var=0.25, w_attn_ent=0.01, detach_target_z=True)
    batch = _make_dummy_batch(B=4)
    out = model.forward_train(**batch)
    target_vel = torch.randn_like(out["pred_velocity"])
    total, metrics = loss_fn(
        pred_z_future=out["pred_z_future"],
        target_z_future=out["target_z_future"],
        pred_velocity=out["pred_velocity"],
        target_velocity=target_vel,
        z_visual_all=out["z_visual_all"],
        attn_weights=out["attn_weights"],
    )
    total.backward()
    assert not torch.isnan(total)
    assert "z_cos_sim" in metrics and "attn_entropy" in metrics and "loss_var" in metrics
    assert -1.01 <= metrics["z_cos_sim"] <= 1.01
    assert 0.0 <= metrics["attn_entropy"] <= 7.1
    print(f"[PASS] test_anti_collapse_and_diagnostics (z_cos={metrics['z_cos_sim']:.3f}, H={metrics['attn_entropy']:.2f}, var={metrics['loss_var']:.3f})")


if __name__ == "__main__":
    test_shapes_and_mask()
    test_language_isolation()
    test_policy_anti_leakage()
    test_gradient_coupling_and_lora()
    test_sigreg_anti_collapse()
    test_norm_and_euler_inference()
    test_anti_collapse_and_diagnostics()
    print("ALL CORE UNIT TESTS PASSED!")
