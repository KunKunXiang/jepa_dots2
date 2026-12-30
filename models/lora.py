"""Minimal, transparent LoRA implementation (no external peft dependency required)."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear with trainable low-rank adapters A and B."""

    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 32.0, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False

        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        in_features = base.in_features
        out_features = base.out_features
        device = base.weight.device
        dtype = base.weight.dtype

        self.lora_A = nn.Parameter(torch.empty((r, in_features), device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_features, r), device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # Cast to match base if needed at forward time
        self._init_dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        dx = self.dropout(x)
        # Compute LoRA in input dtype for clean BF16/FP32 compatibility
        a = self.lora_A.to(dtype=dx.dtype)
        b = self.lora_B.to(dtype=dx.dtype)
        lora_out = F.linear(F.linear(dx, a), b) * self.scaling
        return out + lora_out


def inject_lora(
    module: nn.Module,
    target_names: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    r: int = 32,
    alpha: float = 32.0,
    dropout: float = 0.0,
) -> int:
    """Replaces matching nn.Linear submodules in-place with LoRALinear. Returns count replaced."""
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in target_names:
            setattr(module, name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
            replaced += 1
        else:
            replaced += inject_lora(child, target_names=target_names, r=r, alpha=alpha, dropout=dropout)
    return replaced
