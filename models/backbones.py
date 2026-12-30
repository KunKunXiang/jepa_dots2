"""Pretrained frozen perception & VLM backbones for JEPA Dots 2.

Loads:
1. Frozen V-JEPA 2.1 ViT-L/16 384 (apiantonio/vjepa2.1-vit-large-384) -> blocks 17 & 23 (0-based)
2. Frozen JEPA-WAM Base VLM Visual Projector (1024->896->896 GELU MLP) & Qwen2.5-0.5B
   from CokeAnd1ce/JEPA_WAM latest-checkpoint.pt, plus trainable rank-32 LoRA on Qwen q/k/v/o.
"""

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoConfig, AutoModel, AutoTokenizer, Qwen2Model

from .dots2 import Dots2Downstream
from .lora import inject_lora


class FrozenVJEPA21Backbone(nn.Module):
    def __init__(self, repo_id: str = "apiantonio/vjepa2.1-vit-large-384", dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        local_dir = snapshot_download(repo_id, local_files_only=True)
        self.model = AutoModel.from_pretrained(local_dir, trust_remote_code=True, dtype=dtype)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def train(self, mode: bool = True):
        # Always keep frozen V-JEPA in eval mode
        super().train(False)
        self.model.eval()
        return self

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            images: [B, V, 3, 384, 384]
        Returns:
            b17, b23: each [B, V, 576, 1024] (0-based transformer blocks 17 and 23)
        """
        B, V, C, H, W = images.shape
        # V-JEPA 2.1 tubelet_size=2: repeat single frame along T=2 -> 1 temporal token x 24x24 = 576 patches
        x = images.reshape(B * V, 1, C, H, W).repeat(1, 2, 1, 1, 1)
        x = x.to(dtype=next(self.model.parameters()).dtype)
        out = self.model(pixel_values_videos=x, output_hidden_states=True)
        # hidden_states[0] is patch embed; hidden_states[k+1] is output after block k
        b17 = out.hidden_states[18].reshape(B, V, 576, 1024)
        b23 = out.hidden_states[24].reshape(B, V, 576, 1024)
        return b17, b23


class WAMQwenLoRABackbone(nn.Module):
    """Frozen JEPA-WAM Visual Projector + Qwen2.5-0.5B with trainable rank-32 LoRA."""

    def __init__(
        self,
        qwen_repo: str = "Qwen/Qwen2.5-0.5B",
        wam_repo: str = "CokeAnd1ce/JEPA_WAM",
        wam_file: str = "checkpoints/pretrained_vlm/prism-qwen25-vjepa21-vitl-384px+0_5b+stage-finetune+x7/checkpoints/latest-checkpoint.pt",
        lora_r: int = 32,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.0,
        gradient_checkpointing: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        qwen_dir = snapshot_download(qwen_repo, local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(qwen_dir)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        config = AutoConfig.from_pretrained(qwen_dir)
        config._attn_implementation = "sdpa"

        # Exact JEPA-WAM 2-layer GELU MLP projector: 1024 -> 896 -> 896
        self.projector = nn.Sequential(
            nn.Linear(1024, 896),
            nn.GELU(),
            nn.Linear(896, 896),
        )

        # Load exact weights from JEPA-WAM Base VLM checkpoint
        wam_path = hf_hub_download(wam_repo, wam_file, local_files_only=True)
        ckpt = torch.load(wam_path, map_location="cpu", weights_only=False)
        m = ckpt["model"]

        proj_sd = {k.replace("projector.", "", 1): v for k, v in m["projector"].items()}
        missing_p, unexpected_p = self.projector.load_state_dict(proj_sd, strict=True)
        assert not missing_p and not unexpected_p

        llm_sd = {}
        for k, v in m["llm_backbone"].items():
            if k.startswith("llm.model."):
                llm_sd[k.replace("llm.model.", "", 1)] = v

        # Match JEPA-WAM resized vocab_size (e.g., 151680)
        config.vocab_size = llm_sd["embed_tokens.weight"].shape[0]
        self.llm = Qwen2Model(config)
        missing_l, unexpected_l = self.llm.load_state_dict(llm_sd, strict=True)
        assert not missing_l and not unexpected_l

        # Cast frozen weights to BF16 and freeze everything first
        self.projector.to(dtype=dtype)
        self.llm.to(dtype=dtype)
        for p in self.projector.parameters():
            p.requires_grad = False
        for p in self.llm.parameters():
            p.requires_grad = False

        # Inject trainable rank-32 LoRA on Qwen q/k/v/o projections (§3.2)
        self.lora_count = inject_lora(
            self.llm,
            target_names=("q_proj", "k_proj", "v_proj", "o_proj"),
            r=lora_r,
            alpha=lora_alpha,
            dropout=lora_dropout,
        )

        if gradient_checkpointing:
            self.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        # 64 trailing action placeholders for WAM input compatibility (§3.2)
        self.num_action_placeholders = 64
        self.register_buffer("placeholder_embeds", torch.zeros(1, 64, 896, dtype=dtype), persistent=False)

    def encode_instruction_with_vision(
        self,
        b23_cur: torch.Tensor,
        instructions: list[str],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            b23_cur: [B, V, 576, 1024] block-23 features of current views
            instructions: list of B strings
        Returns:
            inst_hidden: [B, L, 896] final hidden states at instruction word tokens
            inst_mask: [B, L] bool mask (True = valid instruction token)
        """
        B, V, N, _ = b23_cur.shape
        device = b23_cur.device
        dtype = next(self.projector.parameters()).dtype

        with torch.no_grad():
            vis_tokens = self.projector(b23_cur.reshape(B, V * N, 1024).to(dtype=dtype))  # [B, 1152, 896]

        tok = self.tokenizer(
            instructions,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        input_ids = tok["input_ids"].to(device)
        text_mask = tok["attention_mask"].to(device=device, dtype=torch.bool)  # [B, L]
        L = input_ids.shape[1]

        text_embeds = self.llm.embed_tokens(input_ids).to(dtype=dtype)  # [B, L, 896]

        # Causal LLM: trailing action placeholders after instruction cannot affect inst_hidden;
        # omitting them avoids wasted compute and keeps right-only padding for fast SDPA kernels.
        inputs_embeds = torch.cat([vis_tokens, text_embeds], dim=1)  # [B, V*N + L, 896]
        if bool(text_mask.all().item()):
            full_mask = None
        else:
            vis_mask = torch.ones((B, V * N), device=device, dtype=torch.bool)
            full_mask = torch.cat([vis_mask, text_mask], dim=1)

        out = self.llm(inputs_embeds=inputs_embeds, attention_mask=full_mask, use_cache=False)
        hidden = out.last_hidden_state  # [B, V*N + L, 896]
        inst_hidden = hidden[:, V * N : V * N + L, :]
        return inst_hidden, text_mask


class Dots2FullModel(nn.Module):
    """End-to-end JEPA Dots 2 model combining frozen backbones, Qwen LoRA, and downstream controller."""

    def __init__(
        self,
        num_views: int = 2,
        state_dim: int = 6,
        action_dim: int = 6,
        action_horizon: int = 8,
        lora_r: int = 32,
        gradient_checkpointing: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.vjepa = FrozenVJEPA21Backbone(dtype=dtype)
        self.vlm = WAMQwenLoRABackbone(
            lora_r=lora_r,
            gradient_checkpointing=gradient_checkpointing,
            dtype=dtype,
        )
        self.downstream = Dots2Downstream(
            num_views=num_views,
            state_dim=state_dim,
            action_dim=action_dim,
            action_horizon=action_horizon,
        )

    def parameter_groups(self, lr_lora: float = 2e-5, lr_downstream: float = 1e-4, weight_decay: float = 0.01):
        lora_params = [p for n, p in self.vlm.named_parameters() if p.requires_grad]
        down_params = [p for n, p in self.downstream.named_parameters() if p.requires_grad]
        return [
            {"params": lora_params, "lr": lr_lora, "weight_decay": weight_decay},
            {"params": down_params, "lr": lr_downstream, "weight_decay": weight_decay},
        ]

    def forward_train(
        self,
        images_prev: torch.Tensor,
        images_cur: torch.Tensor,
        images_fut: torch.Tensor,
        state_prev: torch.Tensor,
        state_cur: torch.Tensor,
        instructions: list[str],
        clean_actions_2: torch.Tensor,
        actions_8: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        b17_prev, b23_prev = self.vjepa(images_prev)
        b17_cur, b23_cur = self.vjepa(images_cur)
        b17_fut, b23_fut = self.vjepa(images_fut)

        inst_hidden, inst_mask = self.vlm.encode_instruction_with_vision(b23_cur, instructions)

        B = actions_8.shape[0]
        device = actions_8.device
        eps = torch.randn_like(actions_8)
        tau = torch.rand((B,), device=device, dtype=torch.float32)
        tau_view = tau.view(B, 1, 1).to(dtype=actions_8.dtype)
        noisy_actions = (1.0 - tau_view) * eps + tau_view * actions_8
        target_velocity = actions_8 - eps

        out = self.downstream.forward_train(
            b17_prev=b17_prev,
            b23_prev=b23_prev,
            b17_cur=b17_cur,
            b23_cur=b23_cur,
            b17_fut=b17_fut,
            b23_fut=b23_fut,
            state_prev=state_prev,
            state_cur=state_cur,
            inst_hidden=inst_hidden,
            clean_actions_2=clean_actions_2,
            noisy_actions=noisy_actions,
            tau=tau,
            inst_mask=inst_mask,
        )
        return out, target_velocity

    @torch.inference_mode()
    def predict_action_chunk(
        self,
        images_prev: torch.Tensor,
        images_cur: torch.Tensor,
        state_prev: torch.Tensor,
        state_cur: torch.Tensor,
        instructions: list[str],
        cached_prev_feats: tuple[torch.Tensor, torch.Tensor] | None = None,
        num_euler_steps: int = 8,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Closed-loop inference returning (action_chunk [B,8,6], current_feats_for_next_step)."""
        if cached_prev_feats is not None:
            b17_prev, b23_prev = cached_prev_feats
        else:
            b17_prev, b23_prev = self.vjepa(images_prev)

        b17_cur, b23_cur = self.vjepa(images_cur)
        inst_hidden, inst_mask = self.vlm.encode_instruction_with_vision(b23_cur, instructions)

        ctx = self.downstream.build_context(
            b17_prev=b17_prev,
            b23_prev=b23_prev,
            b17_cur=b17_cur,
            b23_cur=b23_cur,
            state_prev=state_prev,
            state_cur=state_cur,
            inst_hidden=inst_hidden,
            inst_mask=inst_mask,
        )
        actions = self.downstream.sample_actions_euler(ctx["H"], ctx["G"], num_steps=num_euler_steps)
        return actions, (b17_cur, b23_cur)
