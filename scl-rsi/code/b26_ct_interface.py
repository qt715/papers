#!/usr/bin/env python3
"""B2.6.1 Continuous-Time World Interface (In-GDN Continuous-Time Decay/Write Gate + Taylor Dynamics Head + Surprise EBM).

Designed for Qwen4-35B-A3B's 30-layer Gated DeltaNet (GDN) + 10-layer Full-Attention hybrid trunk:
  1. `LogTimeFourierEncoder`: multi-scale continuous-time basis across 7 orders of magnitude
     (`1 ms` to `10^4 s`), capturing both smooth dt / dt^2 kinematics and sharp log-dt transitions.
  2. `CTGDNGate`: continuous-time recurrence gate wired directly into all 30 GDN layers (`g` log-decay
     and `beta` delta-rule write rate), strictly active inside `forward_qwen4_ct_trunk` on world
     observation tokens — NEVER active on text (exact 0.000% drift on text).
  3. `CTObservationStem`: maps ONLY static spatial observations z(t_k) + elapsed dt_prev_k + static
     geometry meta -> trunk residual stream (zero velocity/acceleration inputs; zero text drift).
  4. `CTDynamicsHead`: Taylor-structured continuous-time residual integrator
     `z_hat(t + dt) = norm(z(t) + dt * W_v h_t + 0.5 * dt^2 * W_a h_t + dt * delta_nl(h_t, dt))`
     plus Rectified Flow velocity head and calibrated Contrastive Surprise EBM — 100% pure future
     observation supervision (ZERO ground-truth velocity/accel/gravity labels).
"""
from __future__ import annotations

import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
for sub in ("", "hua35b_v12", "hua35b_v14", "hua35b_omni", "jepa360", "hua35b_b2"):
    p = str(SCRIPTS_ROOT / sub) if sub else str(SCRIPTS_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

from ncm_latent_module import rms_norm  # noqa: E402
from train_b2_concept_trunk_sm120 import AdaLNZeroMLPBlock, sinusoidal_embed  # noqa: E402


@dataclass
class B26CTConfig:
    d_concept: int = 1024
    d_trunk: int = 2048
    d_flow: int = 1024
    flow_depth: int = 2
    ebm_dim: int = 512
    ebm_temp: float = 0.07
    time_dim: int = 256
    action_dim: int = 6       # Static observable geometry only (is_3d, radii[0..2], 0, 0)
    target_input_rms: float = 0.025
    num_layers: int = 40
    num_gdn_heads: int = 32
    use_gdn_ct_gate: bool = True
    use_taylor_head: bool = True
    taylor_nl_reg: float = 0.0


class LogTimeFourierEncoder(nn.Module):
    """Multi-scale continuous-time encoder spanning 1 ms to 10^4 s (log-dt + linear dt + dt^2 basis)."""

    def __init__(self, out_dim: int = 256, n_freqs: int = 48) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.n_freqs = n_freqs
        freqs = torch.exp(torch.linspace(math.log(0.25), math.log(32.0), n_freqs))
        self.register_buffer("freqs", freqs, persistent=False)
        raw_dim = 2 * n_freqs + 4
        self.proj = nn.Sequential(
            nn.Linear(raw_dim, out_dim, bias=False),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim, bias=False),
        )

    def forward(self, dt: torch.Tensor) -> torch.Tensor:
        """Encode elapsed seconds dt [...] -> [..., out_dim]."""
        dt_f = dt.float().clamp(min=0.0, max=1e4)
        log_dt = torch.log(dt_f + 1e-3)
        is_zero = (dt_f <= 1e-6).float()
        dt_clip = dt_f.clamp(max=10.0)
        ang = log_dt.unsqueeze(-1) * self.freqs.to(dt.device, dtype=torch.float32)
        feats = torch.cat(
            [
                torch.sin(ang),
                torch.cos(ang),
                log_dt.unsqueeze(-1) / 5.0,
                dt_clip.unsqueeze(-1),
                (dt_clip * dt_clip).unsqueeze(-1) * 0.5,
                is_zero.unsqueeze(-1),
            ],
            dim=-1,
        )
        return self.proj(feats.to(self.proj[0].weight.dtype))


class CTGDNGate(nn.Module):
    """Continuous-time dt decay & write-rate gate wired into Qwen4's 30 GDN layers on world tokens only.

    For each GDN layer `l` and value head `h`:
      - Log-decay `g_ct = clamp(g - softplus(rate_base[l,h] + W_g[l] phi(dt)) * softplus(scale[l,h]) * dt, -20, -1e-5)`
        Strictly <= g <= 0 (provably stable in FLA `chunk_gated_delta_rule`) and exact identity at `dt = 0`.
      - Write gate `beta_ct = sigmoid(logit(beta) + (W_b[l] phi(dt) + b_b[l]) * (dt > 0))`
        Zero-initialized so step-0 `beta_ct == beta` identically; lets GDN learn dt-aware ZOH write gains.
    """

    FEAT_DIM = 16

    def __init__(self, num_layers: int = 40, num_heads: int = 32) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        taus = torch.exp(torch.linspace(math.log(0.025), math.log(4.0), 8))
        self.register_buffer("taus", taus, persistent=False)

        # Log-spaced multi-scale continuous-time decay rates across the 32 heads (fast diff -> slow regime memory)
        init_rates = torch.exp(torch.linspace(math.log(0.08), math.log(12.0), self.num_heads))
        # Inverse softplus: log(exp(r) - 1)
        inv_sp = torch.log(torch.expm1(init_rates).clamp(min=1e-4))
        self.rate_base = nn.Parameter(inv_sp.unsqueeze(0).expand(self.num_layers, -1).clone())
        # Smooth positive scale per layer & head (~0.18 at init -> gentle continuous-time prior immediately)
        self.decay_scale = nn.Parameter(torch.full((self.num_layers, self.num_heads), -1.6))
        self.g_proj_w = nn.Parameter(torch.zeros(self.num_layers, self.FEAT_DIM, self.num_heads))
        self.beta_proj_w = nn.Parameter(torch.zeros(self.num_layers, self.FEAT_DIM, self.num_heads))
        self.beta_proj_b = nn.Parameter(torch.zeros(self.num_layers, self.num_heads))
        # Post-RMSNorm head-wise continuous-time output scaling (enables 1/dt derivative gain after delta-rule!)
        self.out_proj_w = nn.Parameter(torch.zeros(self.num_layers, self.FEAT_DIM, self.num_heads))
        self.out_proj_b = nn.Parameter(torch.zeros(self.num_layers, self.num_heads))

    def build_dt_feats(self, dt_prev: torch.Tensor) -> torch.Tensor:
        """Build 16-d continuous-time basis [B, T, 16] in fp32 once per forward pass."""
        dt_f = dt_prev.float().clamp(min=0.0, max=10.0)
        is_zero = (dt_f <= 1e-6).float()
        log_dt = torch.log(dt_f + 1e-3) / 5.0
        inv_dt = (1.0 / (dt_f + 0.05)) / 20.0
        taus = self.taus.to(device=dt_prev.device, dtype=torch.float32)
        exps = torch.exp(-dt_f.unsqueeze(-1) / taus)  # [B, T, 8]
        zoh = torch.stack(
            [
                1.0 - torch.exp(-dt_f / 0.08),
                1.0 - torch.exp(-dt_f / 0.35),
                1.0 - torch.exp(-dt_f / 1.50),
            ],
            dim=-1,
        )  # [B, T, 3]
        return torch.cat(
            [
                dt_f.unsqueeze(-1),
                (dt_f * dt_f).unsqueeze(-1),
                log_dt.unsqueeze(-1),
                inv_dt.unsqueeze(-1),
                is_zero.unsqueeze(-1),
                exps,
                zoh,
            ],
            dim=-1,
        )

    def modulate(
        self,
        layer_idx: int,
        dt_prev: torch.Tensor,
        dt_feats: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Modulate GDN log-decay `g` (fp32, <=0) and write rate `beta` (bf16, (0,1)) using physical dt."""
        dt_f = dt_prev.float().clamp(min=0.0, max=10.0).unsqueeze(-1)  # [B, T, 1]
        active = (dt_f > 1e-6).float()

        # 1. Continuous-time exponential decay: g_ct = g - rate(dt) * dt (guaranteed <= g <= 0)
        w_g = self.g_proj_w[layer_idx].float()
        raw_rate = self.rate_base[layer_idx].float() + torch.einsum("btd,dh->bth", dt_feats, w_g)
        scale = F.softplus(self.decay_scale[layer_idx].float())
        delta_g = F.softplus(raw_rate) * scale * dt_f
        g_ct = (g.float() - delta_g).clamp(min=-20.0, max=-1e-5).to(dtype=g.dtype).contiguous()

        # 2. Continuous-time ZOH write-rate modulation in logit space
        w_b = self.beta_proj_w[layer_idx].float()
        b_b = self.beta_proj_b[layer_idx].float()
        delta_beta = (torch.einsum("btd,dh->bth", dt_feats, w_b) + b_b) * active
        beta_logit = torch.logit(beta.float().clamp(1e-4, 1.0 - 1e-4)) + delta_beta.clamp(-6.0, 6.0)
        beta_ct = torch.sigmoid(beta_logit).to(dtype=beta.dtype).contiguous()
        return g_ct, beta_ct

    def modulate_out(
        self,
        layer_idx: int,
        dt_prev: torch.Tensor,
        dt_feats: torch.Tensor,
        core_attn_out: torch.Tensor,
    ) -> torch.Tensor:
        """Post-RMSNorm head-wise continuous-time scaling so GDN delta-rule differences can divide by dt."""
        b, t, dim = core_attn_out.shape
        active = (dt_prev.float().clamp(min=0.0) > 1e-6).float().unsqueeze(-1)
        w_o = self.out_proj_w[layer_idx].float()
        b_o = self.out_proj_b[layer_idx].float()
        delta_s = (torch.einsum("btd,dh->bth", dt_feats, w_o) + b_o) * active
        scale = 1.0 + 4.5 * torch.tanh(delta_s / 4.5)
        h_dim = dim // self.num_heads
        out_4d = core_attn_out.view(b, t, self.num_heads, h_dim)
        return (out_4d * scale.to(dtype=core_attn_out.dtype).unsqueeze(-1)).reshape(b, t, dim)


class CTObservationStem(nn.Module):
    """Projects static observation z(t_k) in S^{1023} + continuous elapsed dt_prev + meta -> trunk residual."""

    def __init__(self, cfg: B26CTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.z_in = nn.Sequential(
            nn.Linear(cfg.d_concept, cfg.d_trunk, bias=False),
            nn.SiLU(),
            nn.Linear(cfg.d_trunk, cfg.d_trunk, bias=False),
        )
        self.dt_enc = LogTimeFourierEncoder(cfg.time_dim)
        self.dt_proj = nn.Sequential(
            nn.Linear(cfg.time_dim, cfg.d_trunk, bias=False),
            nn.SiLU(),
            nn.Linear(cfg.d_trunk, cfg.d_trunk, bias=False),
        )
        self.dt_film = nn.Linear(cfg.time_dim, 2 * cfg.d_trunk, bias=True)
        nn.init.zeros_(self.dt_film.weight)
        nn.init.zeros_(self.dt_film.bias)

        self.meta_proj = nn.Sequential(
            nn.Linear(cfg.action_dim, 256, bias=False),
            nn.SiLU(),
            nn.Linear(256, cfg.d_trunk, bias=False),
        )
        self.out_norm_w = nn.Parameter(torch.full((cfg.d_trunk,), cfg.target_input_rms))

    def forward(self, z_obs: torch.Tensor, dt_prev: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
        t_emb = self.dt_enc(dt_prev)
        scale, shift = self.dt_film(t_emb).chunk(2, dim=-1)
        h = self.z_in(z_obs) * (1.0 + 0.25 * torch.tanh(scale)) + shift
        h = h + self.dt_proj(t_emb) + self.meta_proj(meta.to(z_obs.dtype))
        return rms_norm(h) * self.out_norm_w.to(h.dtype)


class CTDynamicsHead(nn.Module):
    """Taylor-structured variable-dt latent state predictor + Flow-JEPA velocity + Calibrated Contrastive Surprise EBM."""

    def __init__(self, cfg: B26CTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        df = cfg.d_flow
        self.dt_query_enc = LogTimeFourierEncoder(cfg.time_dim)
        self.h_to_cond = nn.Linear(cfg.d_trunk, df, bias=False)
        self.dt_to_cond = nn.Linear(cfg.time_dim, df, bias=False)

        # 1a. Linear Taylor kinematic projections from h_t (forces velocity & accel/gravity into linear subspace of h_t!)
        if cfg.use_taylor_head:
            self.lin_vel = nn.Linear(cfg.d_trunk, cfg.d_concept, bias=False)
            self.lin_acc = nn.Linear(cfg.d_trunk, cfg.d_concept, bias=False)
            nn.init.normal_(self.lin_vel.weight, std=1e-3)
            nn.init.normal_(self.lin_acc.weight, std=5e-4)
        else:
            self.lin_vel = None
            self.lin_acc = None

        # 1b. Nonlinear collision/curvature secant residual: v_hat(h_t, dt) = v_lin + 0.5*dt*a_lin + v_nl(h_t, dt)
        self.det_blocks = nn.ModuleList([AdaLNZeroMLPBlock(df, df) for _ in range(cfg.flow_depth)])
        self.det_out = nn.Linear(df, cfg.d_concept, bias=False)
        nn.init.normal_(self.det_out.weight, std=1e-3)

        # 2. Rectified Flow velocity predictor for multi-modal / stochastic rollouts
        self.flow_z_in = nn.Linear(cfg.d_concept, df, bias=False)
        self.flow_tau_proj = nn.Sequential(
            nn.Linear(128, df, bias=False),
            nn.SiLU(),
            nn.Linear(df, df, bias=False),
        )
        self.flow_blocks = nn.ModuleList([AdaLNZeroMLPBlock(df, df) for _ in range(cfg.flow_depth)])
        self.flow_out = nn.Linear(df, cfg.d_concept, bias=False)
        nn.init.normal_(self.flow_out.weight, std=1e-3)

        # 3. Contrastive Surprise EBM: E(h, dt_q, z) = -<phi(h, dt_q), psi(v_obs)>
        self.ebm_q = nn.Sequential(
            nn.Linear(df, cfg.ebm_dim, bias=False),
            nn.SiLU(),
            nn.Linear(cfg.ebm_dim, cfg.ebm_dim, bias=False),
        )
        self.ebm_z = nn.Sequential(
            nn.Linear(cfg.d_concept, cfg.ebm_dim, bias=False),
            nn.SiLU(),
            nn.Linear(cfg.ebm_dim, cfg.ebm_dim, bias=False),
        )

    def _cond(self, h: torch.Tensor, dt_query: torch.Tensor) -> torch.Tensor:
        return F.silu(self.h_to_cond(h) + self.dt_to_cond(self.dt_query_enc(dt_query).to(h.dtype)))

    def _predict_velocity_components(
        self, h: torch.Tensor, dt_query: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cond = self._cond(h, dt_query)
        x = cond
        for blk in self.det_blocks:
            x = blk(x, cond)
        v_nl = self.det_out(x).float()
        if self.lin_vel is not None and self.lin_acc is not None:
            dt_e = dt_query.float().clamp(min=0.0).unsqueeze(-1)
            v_lin = self.lin_vel(h).float()
            a_lin = self.lin_acc(h).float()
            v_hat = v_lin + 0.5 * dt_e * a_lin + v_nl
        else:
            v_hat = v_nl
        return v_hat, v_nl

    def predict_velocity_det(self, h: torch.Tensor, dt_query: torch.Tensor) -> torch.Tensor:
        """Predict continuous-time secant latent velocity v_hat(h_t, dt) = (z(t+dt) - z(t)) / dt."""
        v_hat, _ = self._predict_velocity_components(h, dt_query)
        return v_hat

    def predict_det(self, h: torch.Tensor, z_cur: torch.Tensor, dt_query: torch.Tensor) -> torch.Tensor:
        """Residual continuous-time integration: z_hat(t + dt) = normalize(z(t) + dt * v_hat(h_t, dt))."""
        v_hat = self.predict_velocity_det(h, dt_query)
        dt_e = dt_query.float().clamp(min=0.0).unsqueeze(-1)
        z_hat = F.normalize(z_cur.float() + dt_e * v_hat, dim=-1, eps=1e-6)
        return z_hat.to(h.dtype)

    def predict_velocity(
        self,
        z_tau: torch.Tensor,
        tau: torch.Tensor,
        h: torch.Tensor,
        dt_query: torch.Tensor,
    ) -> torch.Tensor:
        cond = self._cond(h, dt_query) + self.flow_tau_proj(sinusoidal_embed(tau, 128).to(h.dtype))
        x = self.flow_z_in(z_tau)
        for blk in self.flow_blocks:
            x = blk(x, cond)
        return self.flow_out(x)

    def surprise_energy(
        self,
        h: torch.Tensor,
        z_cur: torch.Tensor,
        dt_query: torch.Tensor,
        z_obs: torch.Tensor,
    ) -> torch.Tensor:
        """Scalar dynamics surprise energy in [-1, 1] scoring observed secant velocity (z_obs - z_cur) / dt."""
        cond = self._cond(h, dt_query)
        dt_e = dt_query.float().clamp(min=0.02).unsqueeze(-1)
        v_obs = ((F.normalize(z_obs.float(), dim=-1, eps=1e-6) - F.normalize(z_cur.float(), dim=-1, eps=1e-6)) / dt_e).to(cond.dtype)
        uq = F.normalize(self.ebm_q(cond).float(), dim=-1, eps=1e-6)
        uz = F.normalize(self.ebm_z(v_obs).float(), dim=-1, eps=1e-6)
        return -(uq * uz).sum(dim=-1)

    def compute_loss(
        self,
        h: torch.Tensor,
        z_cur: torch.Tensor,
        dt_query: torch.Tensor,
        z_target: torch.Tensor,
        *,
        flow_weight: float = 0.08,
        ebm_weight: float = 0.15,
        dt_nce_weight: float = 0.0,
        max_ebm_samples: int = 256,
    ) -> dict[str, torch.Tensor]:
        """Taylor-structured continuous-time secant-velocity loss + integrated state MSE + Surprise EBM."""
        z0 = F.normalize(z_cur.float(), dim=-1, eps=1e-6)
        z1 = F.normalize(z_target.float(), dim=-1, eps=1e-6)
        dt_e = dt_query.float().clamp(min=0.02).unsqueeze(-1)
        v_true = (z1 - z0) / dt_e
        cond = self._cond(h, dt_query)

        # 1. Taylor-structured continuous-time secant-velocity integrator
        x = cond
        for blk in self.det_blocks:
            x = blk(x, cond)
        v_nl = self.det_out(x).float()
        if self.lin_vel is not None and self.lin_acc is not None:
            v_lin = self.lin_vel(h).float()
            a_lin = self.lin_acc(h).float()
            v_hat = v_lin + 0.5 * dt_e * a_lin + v_nl
            # Gently regularize nonlinear residual so smooth kinematics flow linearly through h_t!
            loss_nl_reg = v_nl.pow(2).sum(dim=-1).mean() * float(self.cfg.taylor_nl_reg)
        else:
            v_hat = v_nl
            loss_nl_reg = torch.zeros((), device=h.device, dtype=torch.float32)

        z_det = F.normalize(z0 + dt_e * v_hat, dim=-1, eps=1e-6)
        cos_det = (z_det * z1).sum(dim=-1)
        # Balanced multi-horizon observation loss (1/(dt+0.05) gives short-dt velocity equal voice to long-dt bounces!)
        dt_s = dt_e.squeeze(-1)
        loss_secant = F.smooth_l1_loss(v_hat, v_true, beta=0.5, reduction="none").sum(dim=-1).mean() * 2.5
        loss_pos = (
            ((z_det - z1).pow(2).sum(dim=-1) / (dt_s + 0.05)).mean() * 14.0
            + (z_det - z1).pow(2).sum(dim=-1).mean() * 20.0
            + (1.0 - cos_det).mean() * 10.0
        )
        loss_det = loss_secant + loss_pos + loss_nl_reg

        # 2. Rectified Flow on normalized displacement direction
        dc = z1.shape[-1]
        dz_norm = F.normalize(v_true, dim=-1, eps=1e-6)
        eps = torch.randn_like(dz_norm) / math.sqrt(float(dc))
        tau = torch.sigmoid(torch.randn(z1.shape[:-1], device=z1.device, dtype=torch.float32)).clamp(1e-3, 1.0 - 1e-3)
        tau_e = tau.unsqueeze(-1)
        z_tau = (1.0 - tau_e) * eps + tau_e * dz_norm
        v_flow_true = dz_norm - eps
        c_flow = cond + self.flow_tau_proj(sinusoidal_embed(tau, 128).to(h.dtype))
        xf = self.flow_z_in(z_tau.to(h.dtype))
        for blk in self.flow_blocks:
            xf = blk(xf, c_flow)
        v_flow_pred = self.flow_out(xf).float()
        loss_flow = (v_flow_pred - v_flow_true).pow(2).sum(dim=-1).mean()

        # 3. Displacement Contrastive Surprise EBM
        cond_flat = cond.reshape(-1, cond.shape[-1])
        v_flat = v_true.reshape(-1, dc)
        n = cond_flat.shape[0]
        if n > max_ebm_samples:
            idx = torch.randperm(n, device=h.device)[:max_ebm_samples]
            cond_flat = cond_flat[idx]
            v_flat = v_flat[idx]
            n = max_ebm_samples
        if n >= 4:
            uq = F.normalize(self.ebm_q(cond_flat).float(), dim=-1, eps=1e-6)
            uz = F.normalize(self.ebm_z(v_flat.to(cond.dtype)).float(), dim=-1, eps=1e-6)
            logits = (uq @ uz.T) / self.cfg.ebm_temp
            labels = torch.arange(n, device=h.device)
            loss_ebm = F.cross_entropy(logits, labels)
            ebm_acc = (logits.argmax(dim=-1) == labels).float().mean()
        else:
            loss_ebm = torch.zeros((), device=h.device, dtype=torch.float32)
            ebm_acc = torch.zeros((), device=h.device, dtype=torch.float32)

        # 4. Optional Temporal-dt Contrastive Loss directly on predictor z_det (zero extra trunk forward!)
        if dt_nce_weight > 0.0:
            # 4a. In-batch displacement-direction InfoNCE on predicted (z_det - z0) vs true (z1 - z0)
            u_pred = F.normalize((z_det - z0).reshape(-1, dc), dim=-1, eps=1e-6)
            u_true = F.normalize((z1 - z0).reshape(-1, dc), dim=-1, eps=1e-6)
            n_d = u_pred.shape[0]
            if n_d > max_ebm_samples:
                idx_d = torch.randperm(n_d, device=h.device)[:max_ebm_samples]
                u_pred_s = u_pred[idx_d]
                u_true_s = u_true[idx_d]
                n_d = max_ebm_samples
            else:
                u_pred_s = u_pred
                u_true_s = u_true
            if n_d >= 4:
                logits_d = (u_pred_s @ u_true_s.T) / 0.10
                labels_d = torch.arange(n_d, device=h.device)
                loss_disp_nce = 0.5 * (
                    F.cross_entropy(logits_d, labels_d)
                    + F.cross_entropy(logits_d.T, labels_d)
                )
                disp_acc = (logits_d.argmax(dim=-1) == labels_d).float().mean()
            else:
                loss_disp_nce = torch.zeros((), device=h.device, dtype=torch.float32)
                disp_acc = torch.zeros((), device=h.device, dtype=torch.float32)

            # 4b. Hard wrong-dt + stasis negative on the SAME episode & h_t (breaks copy-z0 shortcut)
            if h.ndim == 3 and h.shape[1] >= 2:
                q_len = h.shape[1]
                dt_neg = torch.roll(dt_query, shifts=max(1, q_len // 2), dims=1)
                valid_neg = (dt_neg.float() - dt_query.float()).abs() >= 0.12
                if valid_neg.any():
                    v_neg, _ = self._predict_velocity_components(h, dt_neg)
                    dt_neg_e = dt_neg.float().clamp(min=0.02).unsqueeze(-1)
                    z_det_neg = F.normalize(z0 + dt_neg_e * v_neg, dim=-1, eps=1e-6)
                    s_pos = (z_det * z1).sum(dim=-1) / 0.07
                    s_wdt = (z_det_neg * z1).sum(dim=-1) / 0.07
                    s_sta = (z0.detach() * z1).sum(dim=-1) / 0.07
                    logits_t = torch.stack([s_pos, s_wdt, s_sta], dim=-1)[valid_neg]
                    loss_hard_t = F.cross_entropy(
                        logits_t,
                        torch.zeros(logits_t.shape[0], device=h.device, dtype=torch.long),
                    )
                    hard_acc = (logits_t.argmax(dim=-1) == 0).float().mean()
                else:
                    loss_hard_t = torch.zeros((), device=h.device, dtype=torch.float32)
                    hard_acc = disp_acc
                loss_dt_nce = 0.5 * loss_disp_nce + 0.5 * loss_hard_t
                dt_nce_acc = 0.5 * (disp_acc + hard_acc)
            else:
                loss_dt_nce = loss_disp_nce
                dt_nce_acc = disp_acc
        else:
            loss_dt_nce = torch.zeros((), device=h.device, dtype=torch.float32)
            dt_nce_acc = torch.zeros((), device=h.device, dtype=torch.float32)

        total = loss_det + flow_weight * loss_flow + ebm_weight * loss_ebm + dt_nce_weight * loss_dt_nce
        return {
            "loss": total,
            "loss_det": loss_det.detach(),
            "loss_secant": loss_secant.detach(),
            "loss_nl_reg": loss_nl_reg.detach(),
            "loss_flow": loss_flow.detach(),
            "loss_ebm": loss_ebm.detach(),
            "loss_dt_nce": loss_dt_nce.detach(),
            "dt_nce_acc": dt_nce_acc.detach(),
            "cos_det": cos_det.mean().detach(),
            "ebm_acc": ebm_acc.detach(),
            "z_det": z_det.detach(),
        }


class ContinuousTimeWorldModule(nn.Module):
    """Complete B2.6.1 continuous-time world perimeter (Stem + In-GDN CT Gate + Taylor Dynamics & Surprise EBM)."""

    def __init__(self, cfg: B26CTConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or B26CTConfig()
        self.stem = CTObservationStem(self.cfg)
        self.head = CTDynamicsHead(self.cfg)
        self.gdn_gate: CTGDNGate | None = (
            CTGDNGate(self.cfg.num_layers, self.cfg.num_gdn_heads) if self.cfg.use_gdn_ct_gate else None
        )

    def config_dict(self) -> dict:
        return asdict(self.cfg)


def forward_qwen4_ct_trunk(
    text_bb: nn.Module,
    inputs_embeds: torch.Tensor,
    pos_3d: torch.Tensor,
    dt_prev: torch.Tensor,
    gdn_gate: CTGDNGate | None = None,
    *,
    use_ckpt: bool = True,
) -> torch.Tensor:
    """Checkpoint-safe 40-layer Qwen4 trunk pass with continuous-time dt gates inside all 30 GDN layers.

    Text passes never call this function and never set `_b26_ct_gdn_modulate`, guaranteeing exact 0.0% text drift.
    """
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        create_compression_mask,
        create_recurrent_attention_mask,
    )

    b, s = inputs_embeds.shape[:2]
    eos = text_bb.config.eos_token_id
    eos_id = int(eos[0] if isinstance(eos, list) else eos)
    ple_ids = torch.full((b, s), eos_id, device=inputs_embeds.device, dtype=torch.long)

    mask_kwargs = {"config": text_bb.config, "inputs_embeds": inputs_embeds, "attention_mask": None, "cache": None}
    attn_mask = create_compression_mask(**mask_kwargs)
    conv_mask = create_recurrent_attention_mask(**mask_kwargs)
    pos_emb = text_bb.rotary_emb(inputs_embeds, pos_3d)

    dt_feats = gdn_gate.build_dt_feats(dt_prev) if gdn_gate is not None else None
    h = inputs_embeds.repeat(1, 1, int(text_bb.config.hc_count))

    for li, layer in enumerate(text_bb.layers):
        is_gdn = getattr(layer, "layer_type", None) == "linear_attention" and hasattr(layer, "linear_attn")

        def _run_layer(
            x: torch.Tensor,
            _dt: torch.Tensor,
            _df: torch.Tensor,
            _l: nn.Module = layer,
            _li: int = li,
            _use_gdn: bool = bool(is_gdn and gdn_gate is not None),
        ) -> torch.Tensor:
            if _use_gdn:
                assert gdn_gate is not None
                _l.linear_attn._b26_ct_gdn_modulate = lambda g, bt: gdn_gate.modulate(_li, _dt, _df, g, bt)
                _l.linear_attn._b26_ct_gdn_out_modulate = lambda co: gdn_gate.modulate_out(_li, _dt, _df, co)
            try:
                return _l(
                    x,
                    position_embeddings=pos_emb,
                    attention_mask=attn_mask,
                    conv_mask=conv_mask,
                    cache=None,
                    ple_input_ids=ple_ids,
                )
            finally:
                if _use_gdn:
                    _l.linear_attn._b26_ct_gdn_modulate = None
                    _l.linear_attn._b26_ct_gdn_out_modulate = None

        if use_ckpt and h.requires_grad:
            if is_gdn and gdn_gate is not None:
                assert dt_feats is not None
                h = checkpoint(_run_layer, h, dt_prev, dt_feats, use_reentrant=False)
            else:
                h = checkpoint(
                    lambda x, _l=layer: _l(
                        x,
                        position_embeddings=pos_emb,
                        attention_mask=attn_mask,
                        conv_mask=conv_mask,
                        cache=None,
                        ple_input_ids=ple_ids,
                    ),
                    h,
                    use_reentrant=False,
                )
        else:
            if is_gdn and gdn_gate is not None:
                assert dt_feats is not None
                h = _run_layer(h, dt_prev, dt_feats)
            else:
                h = layer(
                    h,
                    position_embeddings=pos_emb,
                    attention_mask=attn_mask,
                    conv_mask=conv_mask,
                    cache=None,
                    ple_input_ids=ple_ids,
                )
    return text_bb.hyper_connection_mixer(h)


def run_self_test() -> None:
    torch.manual_seed(7)
    cfg = B26CTConfig(d_concept=1024, d_trunk=256, d_flow=128, flow_depth=2, ebm_dim=64, num_layers=8, num_gdn_heads=16)
    mod = ContinuousTimeWorldModule(cfg)
    z = F.normalize(torch.randn(2, 8, 1024), dim=-1)
    dt_prev = torch.tensor(
        [
            [0.0, 0.03, 0.25, 0.08, 0.40, 0.05, 0.15, 0.30],
            [0.0, 0.12, 0.04, 0.31, 0.09, 0.22, 0.06, 0.18],
        ]
    )
    meta = torch.zeros(2, 8, cfg.action_dim)
    emb = mod.stem(z, dt_prev, meta)
    assert emb.shape == (2, 8, 256)
    rms = emb.float().pow(2).mean().sqrt().item()
    assert abs(rms - cfg.target_input_rms) < 1e-3, f"Unexpected stem RMS: {rms}"

    # Verify CTGDNGate invariants: exact identity at dt=0, strictly <= g <= 0 for dt>0, exact beta at init, grad flows!
    assert mod.gdn_gate is not None
    dt_feats = mod.gdn_gate.build_dt_feats(dt_prev)
    g0 = -torch.rand(2, 8, 16) * 0.5 - 0.05
    b0 = torch.sigmoid(torch.randn(2, 8, 16)).to(torch.bfloat16)
    g_ct, b_ct = mod.gdn_gate.modulate(0, dt_prev, dt_feats, g0, b0)
    assert (g_ct[:, 0, :] - g0[:, 0, :]).abs().max().item() < 1e-6, "dt=0 must preserve g identically!"
    assert (g_ct <= -1e-5).all() and (g_ct <= g0 + 1e-6).all(), "g_ct must remain strictly <= g <= 0!"
    assert (b_ct.float() - b0.float()).abs().max().item() < 1e-2, "Zero-init beta gate must preserve beta!"

    # Taylor-structured variable-dt residual integrator loss + gradient flow + dt=0 exact persistence invariant
    dt_q = torch.rand(2, 8) * 0.8 + 0.02
    z_tgt = F.normalize(torch.randn(2, 8, 1024), dim=-1)
    out = mod.head.compute_loss(emb, z, dt_q, z_tgt)
    (out["loss"] + (g_ct.pow(2).mean() + b_ct.float().pow(2).mean()) * 1e-2).backward()
    grad_norm = sum(p.grad.float().norm().item() for p in mod.parameters() if p.grad is not None)
    gate_grad = sum(p.grad.float().norm().item() for p in mod.gdn_gate.parameters() if p.grad is not None)
    assert grad_norm > 0.0 and gate_grad > 0.0 and math.isfinite(out["loss"].item())
    with torch.no_grad():
        p0 = mod.head.predict_det(emb, z, torch.zeros_like(dt_q))
        assert (p0 - z).abs().max().item() < 1e-5, "dt=0 must preserve z(t) identically!"
        p_short = mod.head.predict_det(emb, z, torch.full_like(dt_q, 0.03))
        p_long = mod.head.predict_det(emb, z, torch.full_like(dt_q, 0.90))
        diff = (p_short - p_long).norm(dim=-1).mean().item()
        assert diff > 1e-4, f"Prediction insensitive to dt_query: diff={diff}"
    print(
        f"[b26_ct_interface self-test] PASS | params={sum(p.numel() for p in mod.parameters())/1e6:.2f}M "
        f"| gdn_gate_params={sum(p.numel() for p in mod.gdn_gate.parameters())/1e3:.1f}K | gate_grad={gate_grad:.4f} "
        f"| stem_rms={rms:.4f} | dt0_exact=True | dt_diff={diff:.4f} | loss={out['loss'].item():.3f}",
        flush=True,
    )


if __name__ == "__main__":
    run_self_test()
