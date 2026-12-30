"""JEPA Dots 2 downstream architecture for SO-101 (6-DoF, 2-view).

Implements §3.2-3.4 of arXiv:2612.36972v1:
- VisualAdapter: concat(LN(b17), LN(b23)) [2048] -> 256 + cam/pos embed + 2-layer intra-view Transformer
- SpatialSoftmaxPooler: channel-wise spatial softmax (24x24 -> 256*2) -> 192-dim visual latent z
- PhysicalHistory H: 4 tokens (2 views x 2 timesteps), z + proprio_embed(6 -> 192)
- CrossViewTaskReadout G: 2 learned queries (obj, dst) attend to instruction hidden states,
  then score all 2*576=1152 patches with single softmax & 3x3 local-mean values + residual LN -> g_obj, g_dst, m -> 3x192
- Shared 4-layer Masked MoT (width 192, 4 heads) with Table 1 strict attention mask
- Flow matching training + 8-step Euler closed-loop inference (reusing H, G once per decision)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbed(nn.Module):
    def __init__(self, dim: int = 192):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        """tau: [B] in [0, 1] -> [B, dim]."""
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=tau.device, dtype=torch.float32) / max(1, half - 1)
        )
        args = tau.float().unsqueeze(-1) * freqs.unsqueeze(0) * 1000.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb.to(dtype=self.mlp[0].weight.dtype))


class VisualAdapter(nn.Module):
    """Combines V-JEPA 2.1 blocks 17 & 23 into a 24x24x256 spatial grid per view."""

    def __init__(self, in_dim: int = 1024, out_dim: int = 256, num_views: int = 2, grid_size: int = 24):
        super().__init__()
        self.num_views = num_views
        self.grid_size = grid_size
        self.num_patches = grid_size * grid_size

        self.ln17 = nn.LayerNorm(in_dim)
        self.ln23 = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim * 2, out_dim)
        self.cam_embed = nn.Parameter(torch.randn(num_views, 1, out_dim) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, out_dim) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=out_dim,
            nhead=4,
            dim_feedforward=out_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.intra_view_tf = nn.TransformerEncoder(enc_layer, num_layers=2)

    def forward(self, b17: torch.Tensor, b23: torch.Tensor) -> torch.Tensor:
        """
        Args:
            b17, b23: [B, V, N, 1024] where N = 576 (24x24)
        Returns:
            X: [B, V, N, 256]
        """
        B, V, N, _ = b17.shape
        assert V == self.num_views and N == self.num_patches
        x = torch.cat([self.ln17(b17), self.ln23(b23)], dim=-1)  # [B, V, N, 2048]
        x = self.proj(x) + self.cam_embed.unsqueeze(0) + self.pos_embed.unsqueeze(0).unsqueeze(0)
        x = x.reshape(B * V, N, -1)
        x = self.intra_view_tf(x)
        return x.reshape(B, V, N, -1)


class SpatialSoftmaxPooler(nn.Module):
    """Channel-wise spatial softmax over 24x24 grid -> expected (x, y) coords -> 192D visual z."""

    def __init__(self, in_dim: int = 256, latent_dim: int = 192, grid_size: int = 24):
        super().__init__()
        self.in_dim = in_dim
        self.grid_size = grid_size
        coords = torch.linspace(-1.0, 1.0, grid_size)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("grid_x", xx.reshape(1, 1, -1, 1), persistent=False)  # [1, 1, N, 1]
        self.register_buffer("grid_y", yy.reshape(1, 1, -1, 1), persistent=False)  # [1, 1, N, 1]

        self.proj = nn.Sequential(
            nn.Linear(in_dim * 2, latent_dim),
            nn.LayerNorm(latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, V, N, C]
        Returns:
            z: [B, V, 192]
        """
        attn = F.softmax(x.float(), dim=2)  # softmax over spatial patches N per channel
        exp_x = (attn * self.grid_x).sum(dim=2)  # [B, V, C]
        exp_y = (attn * self.grid_y).sum(dim=2)  # [B, V, C]
        coords = torch.cat([exp_x, exp_y], dim=-1).to(dtype=x.dtype)  # [B, V, 2*C]
        return self.proj(coords)


class CrossViewTaskReadout(nn.Module):
    """Cross-view object & destination queries + mean instruction embedding -> 3 x 192D G tokens (§3.2 Eq. 3)."""

    def __init__(self, llm_dim: int = 896, feat_dim: int = 256, latent_dim: int = 192, grid_size: int = 24):
        super().__init__()
        self.feat_dim = feat_dim
        self.grid_size = grid_size

        self.inst_proj = nn.Linear(llm_dim, feat_dim)
        # Two learned queries: 0=object, 1=destination
        self.role_queries = nn.Parameter(torch.randn(1, 2, feat_dim) * 0.02)
        self.inst_cross_attn = nn.MultiheadAttention(feat_dim, num_heads=4, batch_first=True)
        self.inst_ln = nn.LayerNorm(feat_dim)

        self.w_k = nn.Linear(feat_dim, feat_dim, bias=False)
        self.w_v_self = nn.Linear(feat_dim, feat_dim)
        self.w_v_local = nn.Linear(feat_dim, feat_dim)
        self.w_o = nn.Linear(feat_dim, feat_dim)
        self.role_ln = nn.LayerNorm(feat_dim)

        self.out_proj = nn.Linear(feat_dim, latent_dim)

    def forward(
        self,
        x_cur: torch.Tensor,
        inst_hidden: torch.Tensor,
        inst_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x_cur: [B, V, N, 256] current-time adapter features (V=2, N=576)
            inst_hidden: [B, L, 896] Qwen final hidden states at instruction word positions
            inst_mask: optional [B, L] bool mask (True = valid instruction token, False = pad/prompt)
        Returns:
            G: [B, 3, 192] (g_obj, g_dst, m)
            attn_weights: [B, 2, V*N] cross-view attention distribution for region loss/diagnostics
        """
        B, V, N, C = x_cur.shape
        H_g = W_g = self.grid_size

        inst_f = self.inst_proj(inst_hidden)  # [B, L, 256]
        key_padding_mask = (~inst_mask.bool()) if inst_mask is not None else None

        q_init = self.role_queries.expand(B, -1, -1)  # [B, 2, 256]
        q_att, _ = self.inst_cross_attn(q_init, inst_f, inst_f, key_padding_mask=key_padding_mask)
        q_r = self.inst_ln(q_init + q_att)  # [B, 2, 256]

        # Build value v_i combining site feature + 3x3 local mean within each view
        x_2d = x_cur.reshape(B * V, H_g, W_g, C).permute(0, 3, 1, 2)  # [B*V, C, 24, 24]
        x_local = F.avg_pool2d(x_2d, kernel_size=3, stride=1, padding=1)
        x_local = x_local.permute(0, 2, 3, 1).reshape(B, V * N, C)
        x_flat = x_cur.reshape(B, V * N, C)

        keys = self.w_k(x_flat)  # [B, V*N, 256]
        vals = self.w_v_self(x_flat) + self.w_v_local(x_local)  # [B, V*N, 256]

        # Single softmax across both views: [B, 2, V*N]
        scores = torch.matmul(q_r, keys.transpose(-1, -2)) / math.sqrt(self.feat_dim)
        attn_weights = F.softmax(scores.float(), dim=-1).to(dtype=vals.dtype)

        v_out = self.w_o(torch.matmul(attn_weights, vals))  # [B, 2, 256]
        g_roles = self.role_ln(q_r + v_out)  # [B, 2, 256]

        # Mean instruction summary m
        if inst_mask is not None:
            m_w = inst_mask.float().unsqueeze(-1)  # [B, L, 1]
            m = (inst_f.float() * m_w).sum(dim=1) / m_w.sum(dim=1).clamp_min(1.0)
            m = m.to(dtype=g_roles.dtype).unsqueeze(1)  # [B, 1, 256]
        else:
            m = inst_f.mean(dim=1, keepdim=True)

        g_all = torch.cat([g_roles, m], dim=1)  # [B, 3, 256]
        return self.out_proj(g_all), attn_weights


class MaskedMoTLayer(nn.Module):
    """Single Transformer layer with explicit attention mask enforcement."""

    def __init__(self, dim: int = 192, num_heads: int = 4, mlp_ratio: float = 4.0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.out_proj = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, D]
            attn_mask: [T, T] or [B, 1, T, T] boolean mask where True = ALLOWED to attend.
        """
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, heads, T, head_dim]

        # Use additive mask for unambiguous semantics across PyTorch versions
        add_mask = torch.zeros_like(attn_mask, dtype=q.dtype)
        add_mask = add_mask.masked_fill(~attn_mask, float("-inf"))
        if add_mask.ndim == 2:
            add_mask = add_mask.unsqueeze(0).unsqueeze(0)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=add_mask)
        out = out.transpose(1, 2).reshape(B, T, D)
        x = x + self.out_proj(out)
        x = x + self.mlp(self.norm2(x))
        return x


def build_mot_train_mask(num_views: int = 2, action_horizon: int = 8, device: torch.device | None = None) -> torch.Tensor:
    """Builds Table 1 strict attention mask (True = allowed to attend).

    Token layout:
      H: 2*V (default 4)  -> indices [0 .. 2V-1]
      S: V   (default 2)  -> indices [2V .. 3V-1]
      G: 3                -> indices [3V .. 3V+2]
      C: 2                -> indices [3V+3 .. 3V+4]
      U: H_a (default 8)  -> indices [3V+5 .. 3V+5+H_a-1]
    """
    n_h = 2 * num_views
    n_s = num_views
    n_g = 3
    n_c = 2
    n_u = action_horizon
    total = n_h + n_s + n_g + n_c + n_u

    i_h = slice(0, n_h)
    i_s = slice(n_h, n_h + n_s)
    i_g = slice(n_h + n_s, n_h + n_s + n_g)
    i_c = slice(n_h + n_s + n_g, n_h + n_s + n_g + n_c)
    i_u = slice(n_h + n_s + n_g + n_c, total)

    mask = torch.zeros((total, total), dtype=torch.bool, device=device)

    # H -> H only
    mask[i_h, i_h] = True
    # S -> H, S, C (NEVER G or U)
    mask[i_s, i_h] = True
    mask[i_s, i_s] = True
    mask[i_s, i_c] = True
    # G -> H, G (NEVER S, C, U)
    mask[i_g, i_h] = True
    mask[i_g, i_g] = True
    # C_i -> H, C_<=i
    mask[i_c, i_h] = True
    mask[i_c, i_c] = torch.tril(torch.ones((n_c, n_c), dtype=torch.bool, device=device))
    # U_i -> H, G, U_<=i (NEVER S or C)
    mask[i_u, i_h] = True
    mask[i_u, i_g] = True
    mask[i_u, i_u] = torch.tril(torch.ones((n_u, n_u), dtype=torch.bool, device=device))

    return mask


def build_mot_infer_mask(num_views: int = 2, action_horizon: int = 8, device: torch.device | None = None) -> torch.Tensor:
    """Inference layout: [H(2V), G(3), U(8)] (no S, no C)."""
    n_h = 2 * num_views
    n_g = 3
    n_u = action_horizon
    total = n_h + n_g + n_u

    i_h = slice(0, n_h)
    i_g = slice(n_h, n_h + n_g)
    i_u = slice(n_h + n_g, total)

    mask = torch.zeros((total, total), dtype=torch.bool, device=device)
    mask[i_h, i_h] = True
    mask[i_g, i_h] = True
    mask[i_g, i_g] = True
    mask[i_u, i_h] = True
    mask[i_u, i_g] = True
    mask[i_u, i_u] = torch.tril(torch.ones((n_u, n_u), dtype=torch.bool, device=device))
    return mask


class Dots2Downstream(nn.Module):
    """Complete trainable downstream network (~8-12M params with LoRA) for SO-101."""

    def __init__(
        self,
        num_views: int = 2,
        state_dim: int = 6,
        action_dim: int = 6,
        action_horizon: int = 8,
        vjepa_dim: int = 1024,
        llm_dim: int = 896,
        adapter_dim: int = 256,
        latent_dim: int = 192,
        mot_layers: int = 4,
        mot_heads: int = 4,
    ):
        super().__init__()
        self.num_views = num_views
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.latent_dim = latent_dim

        self.visual_adapter = VisualAdapter(in_dim=vjepa_dim, out_dim=adapter_dim, num_views=num_views)
        self.spatial_pool = SpatialSoftmaxPooler(in_dim=adapter_dim, latent_dim=latent_dim)
        self.proprio_embed = nn.Sequential(
            nn.Linear(state_dim, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.time_embed_h = nn.Parameter(torch.randn(2, 1, latent_dim) * 0.02)  # t-1, t

        self.task_readout = CrossViewTaskReadout(
            llm_dim=llm_dim, feat_dim=adapter_dim, latent_dim=latent_dim
        )

        # Future visual query tokens S (one per view)
        self.future_queries = nn.Parameter(torch.randn(1, num_views, latent_dim) * 0.02)

        # Clean control C (2 steps) and Noisy action U (8 steps) embeddings
        self.clean_action_embed = nn.Sequential(
            nn.Linear(action_dim, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.clean_pos_embed = nn.Parameter(torch.randn(1, 2, latent_dim) * 0.02)

        self.noisy_action_embed = nn.Sequential(
            nn.Linear(action_dim, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.noisy_pos_embed = nn.Parameter(torch.randn(1, action_horizon, latent_dim) * 0.02)
        self.flow_time_embed = SinusoidalTimeEmbed(latent_dim)

        self.mot_layers = nn.ModuleList(
            [MaskedMoTLayer(dim=latent_dim, num_heads=mot_heads) for _ in range(mot_layers)]
        )
        self.mot_norm = nn.LayerNorm(latent_dim)

        self.pred_head = nn.Linear(latent_dim, latent_dim)
        self.action_head = nn.Linear(latent_dim, action_dim)

        self.register_buffer("train_mask", build_mot_train_mask(num_views, action_horizon), persistent=False)
        self.register_buffer("infer_mask", build_mot_infer_mask(num_views, action_horizon), persistent=False)

    def encode_visual_latents(self, b17: torch.Tensor, b23: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode one timestep of V views -> (X [B,V,576,256], z [B,V,192])."""
        x = self.visual_adapter(b17, b23)
        z = self.spatial_pool(x)
        return x, z

    def build_context(
        self,
        b17_prev: torch.Tensor,
        b23_prev: torch.Tensor,
        b17_cur: torch.Tensor,
        b23_cur: torch.Tensor,
        state_prev: torch.Tensor,
        state_cur: torch.Tensor,
        inst_hidden: torch.Tensor,
        inst_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Computes H [B, 4, 192] and G [B, 3, 192] once per decision."""
        _, z_prev = self.encode_visual_latents(b17_prev, b23_prev)  # [B, V, 192]
        x_cur, z_cur = self.encode_visual_latents(b17_cur, b23_cur)  # [B, V, 576, 256], [B, V, 192]

        p_prev = self.proprio_embed(state_prev).unsqueeze(1)  # [B, 1, 192]
        p_cur = self.proprio_embed(state_cur).unsqueeze(1)    # [B, 1, 192]

        h_prev = z_prev + p_prev + self.time_embed_h[0].unsqueeze(0)
        h_cur = z_cur + p_cur + self.time_embed_h[1].unsqueeze(0)
        H = torch.cat([h_prev, h_cur], dim=1)  # [B, 2*V, 192]

        G, attn_weights = self.task_readout(x_cur, inst_hidden, inst_mask=inst_mask)
        return {
            "H": H,
            "G": G,
            "z_prev": z_prev,
            "z_cur": z_cur,
            "attn_weights": attn_weights,
        }

    def forward_train(
        self,
        b17_prev: torch.Tensor,
        b23_prev: torch.Tensor,
        b17_cur: torch.Tensor,
        b23_cur: torch.Tensor,
        b17_fut: torch.Tensor,
        b23_fut: torch.Tensor,
        state_prev: torch.Tensor,
        state_cur: torch.Tensor,
        inst_hidden: torch.Tensor,
        clean_actions_2: torch.Tensor,
        noisy_actions: torch.Tensor,
        tau: torch.Tensor,
        inst_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Full joint training forward pass."""
        ctx = self.build_context(
            b17_prev, b23_prev, b17_cur, b23_cur,
            state_prev, state_cur, inst_hidden, inst_mask=inst_mask,
        )
        # Target future visual latent z_{t+2} (NO detach per §3.3)
        _, z_fut = self.encode_visual_latents(b17_fut, b23_fut)  # [B, V, 192]

        B = ctx["H"].shape[0]
        S = self.future_queries.expand(B, -1, -1)  # [B, V, 192]
        C = self.clean_action_embed(clean_actions_2) + self.clean_pos_embed  # [B, 2, 192]
        t_emb = self.flow_time_embed(tau).unsqueeze(1)  # [B, 1, 192]
        U = self.noisy_action_embed(noisy_actions) + self.noisy_pos_embed + t_emb  # [B, 8, 192]

        tokens = torch.cat([ctx["H"], S, ctx["G"], C, U], dim=1)  # [B, 19, 192]
        mask = self.train_mask
        for layer in self.mot_layers:
            tokens = layer(tokens, mask)
        tokens = self.mot_norm(tokens)

        n_h = 2 * self.num_views
        n_s = self.num_views
        n_g = 3
        n_c = 2

        s_out = tokens[:, n_h : n_h + n_s, :]
        u_out = tokens[:, n_h + n_s + n_g + n_c :, :]

        pred_z_future = self.pred_head(s_out)   # [B, V, 192]
        pred_velocity = self.action_head(u_out) # [B, 8, 6]

        # Collect all visual z (before proprioception) for SIGReg: [B, 3*V, 192]
        z_visual_all = torch.cat([ctx["z_prev"], ctx["z_cur"], z_fut], dim=1)

        return {
            "pred_z_future": pred_z_future,
            "target_z_future": z_fut,
            "pred_velocity": pred_velocity,
            "z_visual_all": z_visual_all,
            "attn_weights": ctx["attn_weights"],
            "H": ctx["H"],
            "G": ctx["G"],
        }

    @torch.inference_mode()
    def sample_actions_euler(
        self,
        H: torch.Tensor,
        G: torch.Tensor,
        num_steps: int = 8,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Closed-loop 8-step Euler refinement reusing cached H & G (§3.4)."""
        B = H.shape[0]
        device = H.device
        dtype = H.dtype
        a = noise if noise is not None else torch.randn((B, self.action_horizon, self.action_dim), device=device, dtype=dtype)
        dt = 1.0 / num_steps
        n_h = H.shape[1]
        n_g = G.shape[1]
        mask = self.infer_mask

        for step in range(num_steps):
            tau = torch.full((B,), step * dt, device=device, dtype=torch.float32)
            t_emb = self.flow_time_embed(tau).to(dtype=dtype).unsqueeze(1)
            U = self.noisy_action_embed(a) + self.noisy_pos_embed + t_emb
            tokens = torch.cat([H, G, U], dim=1)
            for layer in self.mot_layers:
                tokens = layer(tokens, mask)
            tokens = self.mot_norm(tokens)
            u_out = tokens[:, n_h + n_g :, :]
            vel = self.action_head(u_out)
            a = a + dt * vel

        return a

    def sample_actions_euler_rtc(
        self,
        H: torch.Tensor,
        G: torch.Tensor,
        previous: torch.Tensor,
        weights: torch.Tensor,
        max_guidance: float = 5.0,
        num_steps: int = 8,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Real-Time Chunking (RTC) guided Euler sampler for Flow Matching (Black et al. 2025).

        Guides flow-matching denoising toward `previous` [B, H_a, D] weighted by `weights` [B, H_a, 1]
        via pseudoinverse guidance (VJP through the lightweight 4-layer MoT only, reusing cached H & G).
        """
        B = H.shape[0]
        device = H.device
        dtype = H.dtype
        H_det = H.detach()
        G_det = G.detach()
        prev_f = previous.detach().float()
        w_f = weights.detach().float()
        has_guidance = bool((w_f > 0).any().item())

        a = (
            noise.detach().clone()
            if noise is not None
            else torch.randn((B, self.action_horizon, self.action_dim), device=device, dtype=dtype)
        )
        dt = 1.0 / num_steps
        n_h = H_det.shape[1]
        n_g = G_det.shape[1]
        mask = self.infer_mask

        def _vel(z: torch.Tensor, tau_val: float) -> torch.Tensor:
            tau_t = torch.full((B,), tau_val, device=device, dtype=torch.float32)
            t_emb = self.flow_time_embed(tau_t).to(dtype=dtype).unsqueeze(1)
            U = self.noisy_action_embed(z) + self.noisy_pos_embed + t_emb
            tokens = torch.cat([H_det, G_det, U], dim=1)
            for layer in self.mot_layers:
                tokens = layer(tokens, mask)
            tokens = self.mot_norm(tokens)
            u_out = tokens[:, n_h + n_g :, :]
            return self.action_head(u_out)

        for step in range(num_steps):
            tau_val = step * dt
            if not has_guidance:
                with torch.no_grad():
                    vel = _vel(a, tau_val)
                    a = a + dt * vel
                continue

            noise_time = 1.0 - tau_val
            progress = tau_val
            with torch.enable_grad():
                z = a.detach().float().requires_grad_(True)
                vel = _vel(z.to(dtype=dtype), tau_val).float()
                # Estimated clean action at tau: a1_hat = z + (1 - tau) * v(z)
                a1_hat = z + noise_time * vel
                error = (prev_f - a1_hat.detach()) * w_f
                # VJP pullback: J_{a1_hat}(z)^T @ error
                (correction,) = torch.autograd.grad(
                    outputs=(a1_hat * error).sum(),
                    inputs=(z,),
                    retain_graph=False,
                    create_graph=False,
                )

            inv_r2 = (progress * progress + noise_time * noise_time) / max(noise_time * noise_time, 1e-8)
            c = noise_time / max(progress, 1e-8)
            strength = min(c * inv_r2, max_guidance)
            v_guided = vel.detach() + strength * correction.detach()
            a = (a.float() + dt * v_guided).to(dtype=dtype)

        return a
