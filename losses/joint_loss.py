"""Joint training loss for JEPA Dots 2 (§3.4):
L = L_pred + L_flow + 0.04 * L_sub + 0.10 * L_region
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sigreg import SubspaceSIGReg


class Dots2JointLoss(nn.Module):
    def __init__(
        self,
        latent_dim: int = 192,
        w_pred: float = 1.0,
        w_flow: float = 1.0,
        w_sub: float = 0.04,
        w_region: float = 0.10,
        w_var: float = 0.0,
        w_attn_ent: float = 0.0,
        detach_target_z: bool = False,
        var_target_std: float = 0.5,
        sigreg_seed: int = 7,
        sigreg_queue_size: int = 0,
    ):
        super().__init__()
        self.w_pred = w_pred
        self.w_flow = w_flow
        self.w_sub = w_sub
        self.w_region = w_region
        self.w_var = w_var
        self.w_attn_ent = w_attn_ent
        self.detach_target_z = detach_target_z
        self.var_target_std = var_target_std
        self.sigreg = SubspaceSIGReg(
            dim=latent_dim,
            num_subspaces=8,
            seed=sigreg_seed,
            queue_size=sigreg_queue_size,
        )

    def compute_var_floor_loss(
        self,
        z_visual_all: torch.Tensor,
        z_valid_mask: torch.Tensor | None = None,
        eps: float = 1e-4,
    ) -> torch.Tensor:
        """VICReg-style hinge std floor across batch per (camera, time) group to prevent small-batch collapse."""
        z_fp32 = z_visual_all.float()
        B, G, _ = z_fp32.shape
        if B < 2:
            return z_fp32.new_tensor(0.0)
        losses = []
        for g in range(G):
            zg = z_fp32[:, g, :]
            if z_valid_mask is not None:
                zg = zg[z_valid_mask[:, g].bool()]
            if zg.shape[0] < 2:
                continue
            std = torch.sqrt(zg.var(dim=0, unbiased=False) + eps)
            losses.append(F.relu(self.var_target_std - std).mean())
        if not losses:
            return z_fp32.new_tensor(0.0)
        return torch.stack(losses).mean()

    def compute_attn_entropy(self, attn_weights: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """Mean Shannon entropy of CrossViewTaskReadout attention [B, 2, V*576]."""
        p = attn_weights.float().clamp_min(eps)
        return -(p * p.log()).sum(dim=-1).mean()

    @torch.no_grad()
    def compute_z_cos_sim(self, z_visual_all: torch.Tensor) -> float:
        """Mean off-diagonal pairwise cosine similarity across batch (averaged over camera/time groups)."""
        z_fp32 = z_visual_all.float()
        B, G, _ = z_fp32.shape
        if B < 2:
            return 0.0
        z_n = F.normalize(z_fp32, dim=-1)  # [B, G, D]
        eye = torch.eye(B, device=z_fp32.device, dtype=torch.bool)
        sims = []
        for g in range(G):
            c = z_n[:, g, :] @ z_n[:, g, :].T
            sims.append(c[~eye].mean())
        return float(torch.stack(sims).mean().item())

    def compute_region_loss(
        self,
        attn_weights: torch.Tensor,
        region_masks: torch.Tensor | None = None,
        region_valid: torch.Tensor | None = None,
        eps: float = 1e-6,
    ) -> tuple[torch.Tensor, float]:
        """
        Args:
            attn_weights: [B, 2, V * 576] softmax attention weights for (object, destination).
            region_masks: optional [B, 2, V * 576] binary float mask of annotated patches.
            region_valid: optional [B, 2] boolean mask indicating whether role is annotated & visible.
        """
        if region_masks is None or region_valid is None or not region_valid.any():
            return attn_weights.new_tensor(0.0), 0.0

        # Mass inside annotated region per (b, role)
        mass = (attn_weights.float() * region_masks.float()).sum(dim=-1)  # [B, 2]
        nll = -torch.log(mass.clamp_min(eps))
        valid = region_valid.bool()
        loss = nll[valid].mean()
        return loss, float(valid.sum().item())

    def forward(
        self,
        pred_z_future: torch.Tensor,
        target_z_future: torch.Tensor,
        pred_velocity: torch.Tensor,
        target_velocity: torch.Tensor,
        z_visual_all: torch.Tensor,
        attn_weights: torch.Tensor,
        action_valid_mask: torch.Tensor | None = None,
        future_valid_mask: torch.Tensor | None = None,
        z_valid_mask: torch.Tensor | None = None,
        region_masks: torch.Tensor | None = None,
        region_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # 1. L_pred: MSE (optionally detaching target_z_future)
        target_z = target_z_future.detach().float() if self.detach_target_z else target_z_future.float()
        pred_err = (pred_z_future.float() - target_z) ** 2  # [B, V, 192]
        if future_valid_mask is not None:
            fm = future_valid_mask.float().unsqueeze(-1)  # [B, V, 1]
            l_pred = (pred_err * fm).sum() / (fm.sum() * pred_err.shape[-1]).clamp_min(1.0)
        else:
            l_pred = pred_err.mean()

        # 2. L_flow: MSE over 8xD action velocities
        flow_err = (pred_velocity.float() - target_velocity.float()) ** 2  # [B, 8, D]
        if action_valid_mask is not None:
            am = action_valid_mask.float().unsqueeze(-1)  # [B, 8, 1]
            l_flow = (flow_err * am).sum() / (am.sum() * flow_err.shape[-1]).clamp_min(1.0)
        else:
            l_flow = flow_err.mean()

        # 3. L_sub: Subspace SIGReg on visual z BEFORE proprioception
        l_sub, sig_diag = self.sigreg(z_visual_all, valid_mask=z_valid_mask)

        # 4. L_region: Optional sparse region supervision
        l_region, n_reg = self.compute_region_loss(attn_weights, region_masks, region_valid)

        # 5. Optional small-batch anti-collapse variance floor & readout sharpness
        l_var = self.compute_var_floor_loss(z_visual_all, z_valid_mask) if self.w_var > 0.0 else z_visual_all.new_tensor(0.0, dtype=torch.float32)
        attn_ent = self.compute_attn_entropy(attn_weights)
        l_attn_ent = attn_ent if self.w_attn_ent > 0.0 else z_visual_all.new_tensor(0.0, dtype=torch.float32)

        total = (
            self.w_pred * l_pred
            + self.w_flow * l_flow
            + self.w_sub * l_sub
            + self.w_region * l_region
            + self.w_var * l_var
            + self.w_attn_ent * l_attn_ent
        )

        metrics = {
            "loss_total": float(total.detach().item()),
            "loss_pred": float(l_pred.detach().item()),
            "loss_flow": float(l_flow.detach().item()),
            "loss_sub": float(l_sub.detach().item()),
            "loss_region": float(l_region.detach().item()),
            "loss_var": float(l_var.detach().item()),
            "attn_entropy": float(attn_ent.detach().item()),
            "z_cos_sim": self.compute_z_cos_sim(z_visual_all),
            "region_valid_count": n_reg,
            **sig_diag,
        }
        return total, metrics
