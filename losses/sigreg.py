"""Subspace SIGReg (Sketched Isotropic Gaussian Regularization) for JEPA Dots 2 (§3.3).

Projects visual latent z in R^192 into 8 fixed 24-dim subspaces and applies
Epps-Pulley characteristic-function Gaussianity test per (camera, time) group
across the minibatch (groups with >= 2 valid samples), BEFORE adding proprioception.

Supports an optional detached FIFO memory queue (`queue_size`, e.g., 64) so that
smaller microbatches (e.g., 8 or 16) compute exact paper-scale N=64 characteristic
function statistics while backpropagating cleanly through the current microbatch.
"""

import torch
import torch.nn as nn


class SubspaceSIGReg(nn.Module):
    def __init__(
        self,
        dim: int = 192,
        num_subspaces: int = 8,
        num_slices: int = 64,
        num_knots: int = 17,
        t_max: float = 3.0,
        seed: int = 7,
        queue_size: int = 0,
    ):
        super().__init__()
        assert dim % num_subspaces == 0, f"dim {dim} must be divisible by num_subspaces {num_subspaces}"
        self.dim = dim
        self.num_subspaces = num_subspaces
        self.sub_dim = dim // num_subspaces
        self.num_slices = num_slices
        self.queue_size = int(queue_size)

        gen = torch.Generator()
        gen.manual_seed(seed)

        # Fixed unit projection directions per subspace: [K, sub_dim, num_slices]
        dirs = torch.randn(num_subspaces, self.sub_dim, num_slices, generator=gen)
        dirs = dirs / dirs.norm(dim=1, keepdim=True).clamp_min(1e-8)
        self.register_buffer("directions", dirs, persistent=True)

        # Fixed quadrature knots t in [0, t_max] and Gaussian weight exp(-t^2 / 2)
        t = torch.linspace(0.0, t_max, num_knots)
        dt = t_max / max(1, num_knots - 1)
        weights = torch.full((num_knots,), dt)
        weights[0] *= 0.5
        weights[-1] *= 0.5
        phi = torch.exp(-0.5 * t * t)  # Standard normal characteristic function
        self.register_buffer("t_knots", t, persistent=True)
        self.register_buffer("quad_weights", weights * phi, persistent=True)
        self.register_buffer("target_cf", phi, persistent=True)

        # Lazily initialized detached FIFO queue for cross-microbatch SIGReg statistics
        self._queue: torch.Tensor | None = None
        self._queue_filled: int = 0
        self._queue_ptr: int = 0

    def reset_queue(self):
        self._queue = None
        self._queue_filled = 0
        self._queue_ptr = 0

    def _enqueue(self, z_det: torch.Tensor):
        """Enqueue detached z [B, G, D] into ring buffer."""
        B, G, D = z_det.shape
        if self._queue is None or self._queue.shape[1] != G or self._queue.device != z_det.device:
            self._queue = torch.zeros((self.queue_size, G, D), device=z_det.device, dtype=torch.float32)
            self._queue_filled = 0
            self._queue_ptr = 0

        if B >= self.queue_size:
            self._queue.copy_(z_det[-self.queue_size :])
            self._queue_filled = self.queue_size
            self._queue_ptr = 0
            return

        end = self._queue_ptr + B
        if end <= self.queue_size:
            self._queue[self._queue_ptr : end].copy_(z_det)
        else:
            first = self.queue_size - self._queue_ptr
            self._queue[self._queue_ptr :].copy_(z_det[:first])
            self._queue[: B - first].copy_(z_det[first:])
        self._queue_ptr = end % self.queue_size
        self._queue_filled = min(self.queue_size, self._queue_filled + B)

    def _epps_pulley_1d(self, proj: torch.Tensor) -> torch.Tensor:
        """proj: [N, S] (N samples, S 1D slices). Returns scalar SIGReg penalty."""
        # [N, S, T]
        angles = proj.unsqueeze(-1) * self.t_knots.view(1, 1, -1)
        emp_cos = torch.cos(angles).mean(dim=0)  # [S, T]
        emp_sin = torch.sin(angles).mean(dim=0)  # [S, T]
        diff_sq = (emp_cos - self.target_cf.view(1, -1)) ** 2 + emp_sin ** 2
        # Integrate over t with Gaussian weight, average over slices
        stat = (diff_sq * self.quad_weights.view(1, -1)).sum(dim=-1) * proj.shape[0]
        return stat.mean()

    def forward(
        self,
        z: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Args:
            z: [B, G, D] where G is the number of (camera, time) groups (e.g. V*2=4 or V*3=6).
            valid_mask: optional [B, G] boolean mask of valid frames.
        Returns:
            loss: scalar tensor
            diagnostics: dict with z_std, sigreg_valid_groups, sigreg_eff_n
        """
        B, G, D = z.shape
        assert D == self.dim
        z_fp32 = z.float()

        use_queue = (
            self.training
            and self.queue_size > B
            and valid_mask is None
        )
        hist_z = None
        if use_queue and self._queue is not None and self._queue_filled > 0 and self._queue.shape[1] == G:
            n_need = min(self._queue_filled, self.queue_size - B)
            if n_need > 0:
                if self._queue_filled < self.queue_size:
                    hist_z = self._queue[:n_need].detach()
                else:
                    # Take the most recent n_need entries from the ring buffer
                    idx = (torch.arange(self._queue_ptr - n_need, self._queue_ptr, device=z_fp32.device)) % self.queue_size
                    hist_z = self._queue[idx].detach()

        total_loss = z_fp32.new_tensor(0.0)
        valid_groups = 0
        eff_n_sum = 0.0

        for g in range(G):
            zg = z_fp32[:, g, :]  # [B, D]
            if valid_mask is not None:
                m = valid_mask[:, g].bool()
                zg = zg[m]
            elif hist_z is not None:
                zg = torch.cat([zg, hist_z[:, g, :]], dim=0)
            if zg.shape[0] < 2:
                continue
            valid_groups += 1
            eff_n_sum += float(zg.shape[0])
            # Reshape into [N, K, sub_dim]
            zg_sub = zg.view(-1, self.num_subspaces, self.sub_dim)
            group_loss = z_fp32.new_tensor(0.0)
            for k in range(self.num_subspaces):
                # [N, sub_dim] @ [sub_dim, S] -> [N, S]
                proj = zg_sub[:, k, :] @ self.directions[k]
                group_loss = group_loss + self._epps_pulley_1d(proj)
            total_loss = total_loss + group_loss / self.num_subspaces

        if valid_groups > 0:
            total_loss = total_loss / valid_groups

        if use_queue:
            self._enqueue(z_fp32.detach())

        with torch.no_grad():
            z_std = float(z_fp32.std(dim=0).mean().item()) if B >= 2 else 0.0

        return total_loss, {
            "z_std": z_std,
            "sigreg_valid_groups": float(valid_groups),
            "sigreg_eff_n": eff_n_sum / max(1, valid_groups),
        }
