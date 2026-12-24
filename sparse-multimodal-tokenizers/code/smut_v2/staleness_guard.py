#!/usr/bin/env python3
"""SMuT v2 Track A2 — Bounded Bidirectional Staleness Guard & 100-Frame Drift Harness.

Directly solves unbounded bidirectional attention staleness in cached ViT KV streams:
  1. Attention-Mass Halo Expansion (`expand_dirty_with_attention_halo`):
     Promotes any unchanged token `j` whose attention mass onto changed slots `Delta`
     exceeds `tau_stale` (`sum_{i in Delta} alpha_{j -> i} > tau_stale`), plus a
     configurable 1-hop 2D spatial halo around dirty tokens.
  2. Staggered H.264-Style `1/K` Intra-Refresh (`StaggeredIntraRefreshScheduler`):
     Refreshes `1/K` of columns (or rows) per frame so maximum static token age is
     mathematically hard-capped at `<= K - 1 < K` frames with ZERO I-frame latency spikes.
  3. 100-Frame Incremental Drift Benchmark (`run_100_frame_drift_benchmark`):
     Evaluates naive unguarded delta caching vs SMuT v2 guarded caching against a fresh
     dense bidirectional ViT forward at `t = 1, 5, 10, 25, 50, 100` frames.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class StalenessGuardConfig:
    tau_stale: float = 0.05
    halo_radius: int = 1
    intra_refresh_period: int = 16  # K: hard-caps static token age to <= K frames
    refresh_axis: str = "col"  # "col" or "row"
    attn_reduce: str = "mean"  # "mean" or "max" across attention heads

    def __post_init__(self) -> None:
        if not (0.0 <= self.tau_stale <= 1.0):
            raise ValueError(f"tau_stale must be in [0, 1], got {self.tau_stale}")
        if self.halo_radius < 0:
            raise ValueError(f"halo_radius must be >= 0, got {self.halo_radius}")
        if self.intra_refresh_period < 1:
            raise ValueError(f"intra_refresh_period must be >= 1, got {self.intra_refresh_period}")
        if self.refresh_axis not in ("col", "row"):
            raise ValueError(f"refresh_axis must be 'col' or 'row', got {self.refresh_axis!r}")
        if self.attn_reduce not in ("mean", "max"):
            raise ValueError(f"attn_reduce must be 'mean' or 'max', got {self.attn_reduce!r}")


def dilate_mask_2d(mask_2d: torch.Tensor, radius: int = 1) -> torch.Tensor:
    """2D Chebyshev (`radius`-hop 8-neighborhood) dilation on a boolean `(H, W)` mask."""
    if radius <= 0 or not mask_2d.any():
        return mask_2d.to(torch.bool).clone()
    kernel = 2 * int(radius) + 1
    x = mask_2d.to(torch.float32).unsqueeze(0).unsqueeze(0)
    dilated = F.max_pool2d(x, kernel_size=kernel, stride=1, padding=int(radius))
    return (dilated.squeeze(0).squeeze(0) > 0.5)


def expand_dirty_with_attention_halo(
    dirty_mask_2d: torch.Tensor,
    attn_weights: torch.Tensor | None = None,
    *,
    tau_stale: float = 0.05,
    halo_radius: int = 1,
    attn_reduce: str = "mean",
) -> tuple[torch.Tensor, dict[str, int]]:
    """Expand dirty recompute mask by attention-mass coupling (`alpha_{j->Delta} > tau_stale`) + spatial halo.

    Args:
        dirty_mask_2d: Boolean mask `(gh, gw)` of directly changed tokens (`Delta`).
        attn_weights: Optional attention matrix `(N, N)` or `(H, N, N)` where `N = gh * gw`
            and `attn_weights[..., j, i]` is the attention mass from token `j` onto token `i`.
        tau_stale: Attention-mass threshold promoting unchanged token `j` into dirty set.
        halo_radius: Spatial 2D dilation radius (default `1` = 1-hop spatial halo).

    Returns:
        `(expanded_mask_2d, stats)`.
    """
    if dirty_mask_2d.ndim != 2:
        raise ValueError(f"Expected 2D dirty mask (gh, gw), got {tuple(dirty_mask_2d.shape)}")
    gh, gw = dirty_mask_2d.shape
    raw_dirty = dirty_mask_2d.to(torch.bool)
    raw_count = int(raw_dirty.sum().item())

    attn_promoted = torch.zeros_like(raw_dirty)
    if attn_weights is not None and raw_count > 0:
        flat_dirty = raw_dirty.reshape(-1)
        n_tok = gh * gw
        if attn_weights.ndim == 3:
            if attn_weights.shape[-2:] != (n_tok, n_tok):
                raise ValueError(f"attn_weights shape {tuple(attn_weights.shape)} != (H, {n_tok}, {n_tok})")
            mass_per_head = attn_weights[:, :, flat_dirty].sum(dim=-1)  # (H, N)
            if attn_reduce == "max":
                mass_j = mass_per_head.amax(dim=0)
            else:
                mass_j = mass_per_head.mean(dim=0)
        elif attn_weights.ndim == 2:
            if attn_weights.shape != (n_tok, n_tok):
                raise ValueError(f"attn_weights shape {tuple(attn_weights.shape)} != ({n_tok}, {n_tok})")
            mass_j = attn_weights[:, flat_dirty].sum(dim=-1)  # (N,)
        else:
            raise ValueError(f"attn_weights must be 2D or 3D, got ndim={attn_weights.ndim}")

        attn_promoted = (mass_j.reshape(gh, gw) > float(tau_stale)) & (~raw_dirty)

    pre_halo = raw_dirty | attn_promoted
    expanded = dilate_mask_2d(pre_halo, radius=halo_radius)
    halo_only = expanded & (~pre_halo)

    stats = {
        "raw_dirty": raw_count,
        "attn_promoted": int(attn_promoted.sum().item()),
        "halo_promoted": int(halo_only.sum().item()),
        "total_dirty": int(expanded.sum().item()),
    }
    return expanded, stats


class StaggeredIntraRefreshScheduler:
    """H.264-style staggered `1/K` intra-refresh scheduler capping max static age at `<= K`.

    On frame 0 (I-frame), all token ages start at `0`.
    On each P-frame `t >= 1`, stripe `(t - 1) mod K` along `refresh_axis` is forcibly
    refreshed alongside any dirty tokens. Every token is therefore refreshed at least once
    every `K` frames, strictly bounding `max_age <= K - 1 < K` with zero I-frame spikes.
    """

    def __init__(
        self,
        grid_h: int,
        grid_w: int,
        config: StalenessGuardConfig = StalenessGuardConfig(),
        device: torch.device | str = "cpu",
    ) -> None:
        if grid_h < 1 or grid_w < 1:
            raise ValueError(f"grid_h and grid_w must be >= 1, got {(grid_h, grid_w)}")
        self.grid_h = int(grid_h)
        self.grid_w = int(grid_w)
        self.config = config
        self.device = torch.device(device)
        self.frame_idx: int = 0
        self.token_age = torch.zeros((self.grid_h, self.grid_w), dtype=torch.int32, device=self.device)

    def reset(self) -> None:
        self.frame_idx = 0
        self.token_age.zero_()

    def current_stripe_mask(self, frame_idx: int | None = None) -> torch.Tensor:
        """Return boolean `(grid_h, grid_w)` mask of the `1/K` stripe scheduled for `frame_idx`."""
        f = self.frame_idx if frame_idx is None else int(frame_idx)
        k = self.config.intra_refresh_period
        if f <= 0:
            return torch.ones((self.grid_h, self.grid_w), dtype=torch.bool, device=self.device)
        phase = (f - 1) % k
        mask = torch.zeros((self.grid_h, self.grid_w), dtype=torch.bool, device=self.device)
        if self.config.refresh_axis == "col":
            cols = torch.arange(self.grid_w, device=self.device)
            mask[:, (cols % k) == phase] = True
        else:
            rows = torch.arange(self.grid_h, device=self.device)
            mask[(rows % k) == phase, :] = True
        return mask

    def step(
        self,
        dirty_mask_2d: torch.Tensor,
        attn_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Advance one frame and return `(recompute_mask_2d, step_stats)`."""
        if dirty_mask_2d.shape != (self.grid_h, self.grid_w):
            raise ValueError(
                f"Expected dirty_mask_2d shape {(self.grid_h, self.grid_w)}, got {tuple(dirty_mask_2d.shape)}"
            )
        dirty = dirty_mask_2d.to(dtype=torch.bool, device=self.device)

        if self.frame_idx == 0:
            self.token_age.zero_()
            full_mask = torch.ones((self.grid_h, self.grid_w), dtype=torch.bool, device=self.device)
            self.frame_idx = 1
            return full_mask, {
                "frame_idx": 0,
                "frame_type": "I",
                "raw_dirty": int(dirty.sum().item()),
                "attn_promoted": 0,
                "halo_promoted": 0,
                "stripe_promoted": 0,
                "total_recompute": self.grid_h * self.grid_w,
                "recompute_frac": 1.0,
                "max_age": 0,
                "mean_age": 0.0,
            }

        expanded_dirty, exp_stats = expand_dirty_with_attention_halo(
            dirty,
            attn_weights=attn_weights,
            tau_stale=self.config.tau_stale,
            halo_radius=self.config.halo_radius,
            attn_reduce=self.config.attn_reduce,
        )
        stripe = self.current_stripe_mask(self.frame_idx)
        recompute = expanded_dirty | stripe
        stripe_only = stripe & (~expanded_dirty)

        # Age update: unrefreshed tokens age by +1, refreshed tokens reset to 0
        self.token_age = torch.where(recompute, torch.zeros_like(self.token_age), self.token_age + 1)
        cur_frame = self.frame_idx
        self.frame_idx += 1

        total_tokens = self.grid_h * self.grid_w
        total_recomp = int(recompute.sum().item())
        return recompute, {
            "frame_idx": cur_frame,
            "frame_type": "P",
            "raw_dirty": exp_stats["raw_dirty"],
            "attn_promoted": exp_stats["attn_promoted"],
            "halo_promoted": exp_stats["halo_promoted"],
            "stripe_promoted": int(stripe_only.sum().item()),
            "total_recompute": total_recomp,
            "recompute_frac": total_recomp / float(total_tokens),
            "max_age": int(self.token_age.max().item()),
            "mean_age": float(self.token_age.float().mean().item()),
        }


# =============================================================================
# 100-Frame Bidirectional ViT Incremental Drift Benchmark Harness
# =============================================================================
class _MiniBidirectionalViTLayer(nn.Module):
    """Lightweight bidirectional ViT block with dense & partial-recompute KV caching."""

    def __init__(self, dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2, bias=False)
        self.fc2 = nn.Linear(dim * 2, dim, bias=False)

    def _mlp(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(self.norm2(x))))

    def forward_dense(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full bidirectional forward on `(N, D)` returning `(out, K, V, attn_weights)`."""
        n, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q.transpose(0, 1), k.transpose(0, 1).transpose(-2, -1)) * scale
        attn = torch.softmax(scores, dim=-1)  # (H, N, N)
        h = torch.matmul(attn, v.transpose(0, 1)).transpose(0, 1).contiguous().view(n, d)
        y = x + self.proj(h)
        y = y + self._mlp(y)
        return y, k, v, attn

    def forward_incremental(
        self,
        x: torch.Tensor,
        recompute_flat: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        out_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Recompute only `recompute_flat` tokens against full `(k_cache, v_cache)` and update caches."""
        idx = torch.nonzero(recompute_flat, as_tuple=True)[0]
        if idx.numel() == 0:
            return out_cache.clone(), k_cache, v_cache, torch.zeros((self.num_heads, x.shape[0], x.shape[0]), device=x.device)

        x_sub = x[idx]
        qkv_sub = self.qkv(self.norm1(x_sub)).view(idx.numel(), 3, self.num_heads, self.head_dim)
        q_sub, k_sub, v_sub = qkv_sub[:, 0], qkv_sub[:, 1], qkv_sub[:, 2]

        k_new = k_cache.clone()
        v_new = v_cache.clone()
        k_new[idx] = k_sub
        v_new[idx] = v_sub

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q_sub.transpose(0, 1), k_new.transpose(0, 1).transpose(-2, -1)) * scale
        attn_sub = torch.softmax(scores, dim=-1)  # (H, M, N)
        h_sub = torch.matmul(attn_sub, v_new.transpose(0, 1)).transpose(0, 1).contiguous().view(idx.numel(), self.dim)
        y_sub = x_sub + self.proj(h_sub)
        y_sub = y_sub + self._mlp(y_sub)

        out_new = out_cache.clone()
        out_new[idx] = y_sub
        return out_new, k_new, v_new, attn_sub


@torch.no_grad()
def run_100_frame_drift_benchmark(
    *,
    num_frames: int = 100,
    grid_h: int = 12,
    grid_w: int = 16,
    num_layers: int = 3,
    dim: int = 32,
    num_heads: int = 4,
    guard_config: StalenessGuardConfig = StalenessGuardConfig(tau_stale=0.08, halo_radius=1, intra_refresh_period=12),
    checkpoints: Sequence[int] = (1, 5, 10, 25, 50, 100),
    seed: int = 42,
) -> dict[str, Any]:
    """Run a 100-frame incremental drift benchmark comparing naive delta vs SMuT v2 guarded KV.

    Simulates a realistic multi-frame GUI/video stream with a moving active region plus
    subtle sub-threshold global background drift across 100 frames. Measures cosine similarity,
    L2 error vs fresh dense bidirectional ViT forward, max token age, and recompute fraction.
    """
    torch.manual_seed(int(seed))
    n_tok = grid_h * grid_w
    layers = nn.ModuleList([_MiniBidirectionalViTLayer(dim=dim, num_heads=num_heads) for _ in range(num_layers)])
    layers.eval()

    # Initial frame embeddings (gh, gw, D)
    frame_base = torch.randn((grid_h, grid_w, dim), dtype=torch.float32)

    def _make_frame(t: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Subtle global sub-threshold drift + localized moving cursor/toast patch (2x2)
        drift = 0.008 * float(t) * torch.sin(torch.linspace(0.0, 3.14, dim)).view(1, 1, dim)
        x = frame_base + drift
        dirty = torch.zeros((grid_h, grid_w), dtype=torch.bool)
        if t > 0:
            cy = (t // 3) % max(1, grid_h - 1)
            cx = t % max(1, grid_w - 1)
            x[cy : cy + 2, cx : cx + 2] += 1.5 * torch.cos(torch.tensor(float(t) * 0.35))
            dirty[cy : cy + 2, cx : cx + 2] = True
        return x.reshape(n_tok, dim), dirty

    # Initialize I-frame (t = 0) dense caches for both naive and guarded arms
    x0, _ = _make_frame(0)
    naive_k: list[torch.Tensor] = []
    naive_v: list[torch.Tensor] = []
    naive_out: list[torch.Tensor] = []
    guard_k: list[torch.Tensor] = []
    guard_v: list[torch.Tensor] = []
    guard_out: list[torch.Tensor] = []

    h_cur = x0
    last_attn: torch.Tensor | None = None
    for layer in layers:
        h_cur, k0, v0, attn0 = layer.forward_dense(h_cur)
        naive_k.append(k0.clone())
        naive_v.append(v0.clone())
        naive_out.append(h_cur.clone())
        guard_k.append(k0.clone())
        guard_v.append(v0.clone())
        guard_out.append(h_cur.clone())
        last_attn = attn0

    scheduler = StaggeredIntraRefreshScheduler(grid_h, grid_w, config=guard_config)
    scheduler.step(torch.ones((grid_h, grid_w), dtype=torch.bool))  # Frame 0 I-frame init

    ckpt_set = set(int(c) for c in checkpoints)
    results_by_ckpt: dict[int, dict[str, Any]] = {}
    max_age_seen = 0
    guarded_recomp_fracs: list[float] = []
    guarded_lat_ms: list[float] = []

    for t in range(1, int(num_frames) + 1):
        xt, raw_dirty = _make_frame(t)
        raw_flat = raw_dirty.reshape(-1)

        # 1. Naive unguarded delta arm (only raw dirty tokens recomputed)
        t_n0 = time.perf_counter()
        hn = xt
        for li, layer in enumerate(layers):
            hn, naive_k[li], naive_v[li], _ = layer.forward_incremental(
                hn, raw_flat, naive_k[li], naive_v[li], naive_out[li]
            )
            naive_out[li] = hn
        naive_ms = (time.perf_counter() - t_n0) * 1000.0

        # 2. SMuT v2 guarded arm (attention-mass halo + staggered 1/K intra-refresh)
        t_g0 = time.perf_counter()
        recomp_2d, s_stats = scheduler.step(raw_dirty, attn_weights=last_attn)
        recomp_flat = recomp_2d.reshape(-1)
        hg = xt
        for li, layer in enumerate(layers):
            hg, guard_k[li], guard_v[li], _ = layer.forward_incremental(
                hg, recomp_flat, guard_k[li], guard_v[li], guard_out[li]
            )
            guard_out[li] = hg
        guard_ms = (time.perf_counter() - t_g0) * 1000.0

        max_age_seen = max(max_age_seen, int(s_stats["max_age"]))
        guarded_recomp_fracs.append(float(s_stats["recompute_frac"]))
        guarded_lat_ms.append(guard_ms)

        # Periodically update dense reference attention on checkpoints (and frame 1)
        if t in ckpt_set:
            t_d0 = time.perf_counter()
            hd = xt
            for layer in layers:
                hd, _, _, attn_d = layer.forward_dense(hd)
                last_attn = attn_d
            dense_ms = (time.perf_counter() - t_d0) * 1000.0

            cos_naive = float(F.cosine_similarity(hn, hd, dim=-1).mean().item())
            l2_naive = float(torch.linalg.vector_norm(hn - hd, dim=-1).mean().item())
            cos_guard = float(F.cosine_similarity(hg, hd, dim=-1).mean().item())
            l2_guard = float(torch.linalg.vector_norm(hg - hd, dim=-1).mean().item())

            results_by_ckpt[t] = {
                "frame": t,
                "dense_ms": round(dense_ms, 3),
                "naive_ms": round(naive_ms, 3),
                "guarded_ms": round(guard_ms, 3),
                "naive_cos": round(cos_naive, 6),
                "naive_l2": round(l2_naive, 6),
                "guarded_cos": round(cos_guard, 6),
                "guarded_l2": round(l2_guard, 6),
                "guarded_recompute_frac": round(float(s_stats["recompute_frac"]), 4),
                "max_age": int(s_stats["max_age"]),
                "mean_age": round(float(s_stats["mean_age"]), 3),
            }

    return {
        "num_frames": int(num_frames),
        "grid_hw": (grid_h, grid_w),
        "intra_refresh_period_k": guard_config.intra_refresh_period,
        "max_age_seen": max_age_seen,
        "age_cap_respected": max_age_seen <= guard_config.intra_refresh_period,
        "mean_guarded_recompute_frac": round(sum(guarded_recomp_fracs) / max(1, len(guarded_recomp_fracs)), 4),
        "max_guarded_recompute_frac": round(max(guarded_recomp_fracs) if guarded_recomp_fracs else 0.0, 4),
        "checkpoints": [results_by_ckpt[c] for c in sorted(results_by_ckpt)],
    }
