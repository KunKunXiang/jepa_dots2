"""Lightweight Exponential Moving Average (EMA) for JEPA Dots 2 trainable weights."""

from contextlib import contextmanager
import torch
import torch.nn as nn


class Dots2EMA:
    """Tracks FP32 EMA shadow copies of Qwen LoRA + Dots2Downstream parameters."""

    def __init__(self, vlm: nn.Module, downstream: nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.num_updates = 0
        self.lora_shadow: dict[str, torch.Tensor] = {
            k: p.detach().float().clone()
            for k, p in vlm.named_parameters()
            if p.requires_grad
        }
        self.down_shadow: dict[str, torch.Tensor] = {
            k: p.detach().float().clone()
            for k, p in downstream.named_parameters()
            if p.requires_grad
        }

    @torch.no_grad()
    def update(self, vlm: nn.Module, downstream: nn.Module):
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        one_minus_d = 1.0 - d
        for k, p in vlm.named_parameters():
            if k in self.lora_shadow:
                self.lora_shadow[k].mul_(d).add_(p.detach().float(), alpha=one_minus_d)
        for k, p in downstream.named_parameters():
            if k in self.down_shadow:
                self.down_shadow[k].mul_(d).add_(p.detach().float(), alpha=one_minus_d)

    @contextmanager
    def apply_to(self, vlm: nn.Module, downstream: nn.Module):
        """Temporarily swaps EMA shadow weights into vlm & downstream for evaluation."""
        lora_backup = {}
        down_backup = {}
        with torch.no_grad():
            for k, p in vlm.named_parameters():
                if k in self.lora_shadow:
                    lora_backup[k] = p.detach().clone()
                    p.data.copy_(self.lora_shadow[k].to(device=p.device, dtype=p.dtype))
            for k, p in downstream.named_parameters():
                if k in self.down_shadow:
                    down_backup[k] = p.detach().clone()
                    p.data.copy_(self.down_shadow[k].to(device=p.device, dtype=p.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for k, p in vlm.named_parameters():
                    if k in lora_backup:
                        p.data.copy_(lora_backup[k])
                for k, p in downstream.named_parameters():
                    if k in down_backup:
                        p.data.copy_(down_backup[k])

    def export_state_dicts(self, downstream: nn.Module) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Returns (ema_lora_sd, ema_downstream_sd) ready for checkpoint saving."""
        ema_lora = {k: v.cpu().to(dtype=torch.bfloat16) for k, v in self.lora_shadow.items()}
        ema_down = {}
        for k, v in downstream.state_dict().items():
            if k in self.down_shadow:
                ema_down[k] = self.down_shadow[k].cpu().to(dtype=v.dtype)
            else:
                ema_down[k] = v.cpu()
        return ema_lora, ema_down

    def state_dict(self) -> dict:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "lora_shadow": {k: v.cpu() for k, v in self.lora_shadow.items()},
            "down_shadow": {k: v.cpu() for k, v in self.down_shadow.items()},
        }

    def load_state_dict(self, sd: dict, device: torch.device):
        self.decay = float(sd.get("decay", self.decay))
        self.num_updates = int(sd.get("num_updates", 0))
        for k, v in sd["lora_shadow"].items():
            if k in self.lora_shadow:
                self.lora_shadow[k].copy_(v.to(device=device, dtype=torch.float32))
        for k, v in sd["down_shadow"].items():
            if k in self.down_shadow:
                self.down_shadow[k].copy_(v.to(device=device, dtype=torch.float32))
