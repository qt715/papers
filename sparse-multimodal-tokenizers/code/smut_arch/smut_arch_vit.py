#!/usr/bin/env python3
"""SMuT-Arch v2.1 (Track B): Hybrid Local-Window / 2D-GDN Bottom + Global-Top Edge ViT.

Solves BOTH visual KV VRAM and bidirectional staleness at the architecture level for
8-16 GB edge/desktop GPUs:
  - Bottom Stage (`L_local = 21` layers): pluggable `window` (2D local/shifted window
    attention, e.g. `8x8` patches, ZERO persistent cross-frame KV cache) or `gdn2d`
    (2D axial Gated DeltaNet scan with fixed O(1) recurrent state).
  - Top Stage (`L_global = 6` layers): global cross-attention over C02-sparse +
    symmetric group-INT4 + 2x2 static-pooled KV cache (`<= 10 MiB` @ 1080p,
    `<= 30 MiB` @ 4K for `d=1152, L_global=6`, ~135x smaller than dense 27L BF16).
  - Incremental P-frame forward: recomputes ONLY dirty local windows (+ finite halo if
    shifted) across all `L_local` layers (yielding mathematically exact `0.0` drift
    outside the dirty window's finite receptive field), then refreshes top `L_global` layers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Configuration & Exact KV VRAM Accounting
# ---------------------------------------------------------------------------


@dataclass
class SMuTArchConfig:
    d_model: int = 1152
    num_heads: int = 16
    mlp_ratio: float = 4.0
    patch_size: int = 16
    l_local: int = 21
    l_global: int = 6
    local_mixer: str = "window"  # "window" | "gdn2d"
    window_size: int = 8
    shift_size: int = 0  # 0 = strictly non-overlapping windows (exact 0.0 cross-window drift)
    use_2d_rope: bool = False  # v2.2: 2D axial RoPE inside local windows preserves 2x2 sub-block glyph phase
    # v2.3: ConvNeXt local-timescale relative-delta stems (built on top of v2.2)
    audio_stem_type: str = "linear"  # "linear" (v2.1/v2.2) | "convnext" (v2.3 causal 2D time-freq stem)
    audio_stem_dim: int = 256
    audio_stem_blocks: int = 2
    audio_stem_kernel: tuple[int, int] = (5, 7)
    use_video_delta: bool = False  # v2.3: (2+1)D causal relative-delta temporal ConvNeXt block
    video_delta_kernel: int = 3
    video_delta_dim: int = 256
    use_convnext_image_stem: bool = False  # v2.3: 2-stage overlapping ConvNeXt image/UI patch stem
    image_stem_dim: int = 128
    image_stem_blocks: int = 2
    c02_keep_ratio: float = 0.5
    kv_quant_bits: int = 4
    kv_group_size: int = 64
    static_pool_stride: int = 2
    rms_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.d_model % self.num_heads != 0:
            raise ValueError(f"d_model={self.d_model} not divisible by num_heads={self.num_heads}")
        if self.local_mixer not in ("window", "gdn2d"):
            raise ValueError(f"local_mixer must be 'window' or 'gdn2d', got {self.local_mixer!r}")
        if self.audio_stem_type not in ("linear", "convnext"):
            raise ValueError(f"audio_stem_type must be 'linear' or 'convnext', got {self.audio_stem_type!r}")
        if self.kv_quant_bits != 4:
            raise ValueError(f"Only INT4 (kv_quant_bits=4) is supported, got {self.kv_quant_bits}")
        if self.d_model % self.kv_group_size != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by kv_group_size={self.kv_group_size}")

    @classmethod
    def v23_omni(cls, **overrides: Any) -> "SMuTArchConfig":
        """Canonical SMuT-Omni v2.3 config: global+local 2D RoPE + ConvNeXt local-delta stems.

        Uses `shift_size=0` so the overlapping ConvNeXt stems + 2D RoPE bridge patch boundaries
        while preserving the 1-tensor exact-0.0-drift P-frame fast path and 0.0 audio wrap-around.
        """
        defaults: dict[str, Any] = dict(
            use_2d_rope=True,
            shift_size=0,
            audio_stem_type="convnext",
            audio_stem_dim=256,
            audio_stem_blocks=2,
            audio_stem_kernel=(5, 7),
            use_video_delta=True,
            video_delta_kernel=3,
            video_delta_dim=256,
            use_convnext_image_stem=True,
            image_stem_dim=128,
            image_stem_blocks=2,
        )
        defaults.update(overrides)
        return cls(**defaults)


def estimate_dense_v1_kv_bytes(
    height: int,
    width: int,
    *,
    patch_size: int = 16,
    d_model: int = 1152,
    num_layers: int = 27,
    dtype_bytes: int = 2,
) -> int:
    """Exact dense BF16/FP16 visual KV cache size for baseline 27L ViT (SMuT v1)."""
    hp = math.ceil(height / patch_size)
    wp = math.ceil(width / patch_size)
    n_patches = hp * wp
    return int(num_layers * 2 * n_patches * d_model * dtype_bytes)


def estimate_smut_arch_kv_bytes(
    height: int,
    width: int,
    *,
    cfg: SMuTArchConfig | None = None,
    active_frac: float = 0.0,
) -> dict[str, Any]:
    """Exact byte accounting for SMuT-Arch v2.1 Top-Stage INT4 + C02 + 2x2 Static-Pooled KV Cache.

    Bottom `L_local` layers hold ZERO cross-frame KV cache.
    Top `L_global` layers store packed uint8 INT4 (2 values/byte) + FP16 group scales.
    """
    c = cfg or SMuTArchConfig()
    hp = math.ceil(height / c.patch_size)
    wp = math.ceil(width / c.patch_size)
    n_dense = hp * wp

    # C02 sparse retention (~50% of dense patches)
    n_c02 = max(1, int(round(n_dense * c.c02_keep_ratio)))
    # Active/foveal slots stay 1x1; static slots are spatially pooled by stride^2 (2x2 -> 4x)
    pool_area = max(1, c.static_pool_stride * c.static_pool_stride)
    n_active = int(round(n_c02 * max(0.0, min(1.0, active_frac))))
    n_static = max(0, n_c02 - n_active)
    n_static_pooled = math.ceil(n_static / pool_area) if n_static > 0 else 0
    n_slots = max(1, n_active + n_static_pooled)

    # Packed INT4 payload: ceil(d_model / 2) uint8 bytes per slot per K/V
    packed_dim = (c.d_model + 1) // 2
    n_groups = math.ceil(c.d_model / c.kv_group_size)
    bytes_per_slot_kv = 2 * (packed_dim * 1 + n_groups * 2)  # K+V: uint8 packed + fp16 scales
    kv_bytes = int(c.l_global * n_slots * bytes_per_slot_kv)

    dense_v1_bytes = estimate_dense_v1_kv_bytes(
        height,
        width,
        patch_size=c.patch_size,
        d_model=c.d_model,
        num_layers=c.l_local + c.l_global,
        dtype_bytes=2,
    )
    return {
        "height": height,
        "width": width,
        "grid_hw": (hp, wp),
        "n_dense_patches": n_dense,
        "n_c02_patches": n_c02,
        "n_kv_slots": n_slots,
        "l_local": c.l_local,
        "l_global": c.l_global,
        "kv_bytes": kv_bytes,
        "kv_mib": round(kv_bytes / (1024.0 * 1024.0), 4),
        "dense_v1_bytes": dense_v1_bytes,
        "dense_v1_mib": round(dense_v1_bytes / (1024.0 * 1024.0), 4),
        "compression_ratio": round(dense_v1_bytes / max(1, kv_bytes), 2),
    }


# ---------------------------------------------------------------------------
# 2. Symmetric Group-INT4 Packed Visual KV Cache (C02 + 2x2 Static Pool)
# ---------------------------------------------------------------------------


def quantize_int4_group(x: torch.Tensor, group_size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-group INT4 quantization packed into uint8 (2 nibbles/byte) + FP16 scales."""
    orig_shape = x.shape
    d = orig_shape[-1]
    assert d % group_size == 0, f"d={d} not divisible by group_size={group_size}"
    xf = x.float().reshape(-1, d // group_size, group_size)
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = (amax / 7.0).to(torch.float16)
    q = torch.round(xf / scale.float()).clamp(-7, 7).to(torch.int8)
    # Shift signed [-7, 7] -> unsigned [0, 14] in 4 bits and pack pairs into uint8.
    u = (q + 8).to(torch.uint8).reshape(-1, d)
    lo = u[:, 0::2]
    hi = u[:, 1::2]
    packed = (lo | (hi << 4)).reshape(*orig_shape[:-1], d // 2).contiguous()
    scales = scale.squeeze(-1).reshape(*orig_shape[:-1], d // group_size).contiguous()
    return packed, scales


def dequantize_int4_group(packed: torch.Tensor, scales: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    """Unpack uint8 INT4 + FP16 group scales back to FP32."""
    orig_prefix = packed.shape[:-1]
    half_d = packed.shape[-1]
    d = half_d * 2
    p = packed.reshape(-1, half_d)
    lo = (p & 0x0F).to(torch.int8) - 8
    hi = ((p >> 4) & 0x0F).to(torch.int8) - 8
    unpacked = torch.empty((p.shape[0], d), dtype=torch.float32, device=packed.device)
    unpacked[:, 0::2] = lo.float()
    unpacked[:, 1::2] = hi.float()
    s = scales.float().reshape(-1, d // group_size, 1)
    out = (unpacked.reshape(-1, d // group_size, group_size) * s).reshape(*orig_prefix, d)
    return out


class CompressedTopKVCache:
    """Actual packed INT4 + C02-sparse + 2x2 static-pooled KV cache for the top `L_global` layers."""

    def __init__(self, cfg: SMuTArchConfig) -> None:
        self.cfg = cfg
        # Per-layer tuple: (k_packed, k_scales, v_packed, v_scales)
        self.layers: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None] = [
            None for _ in range(cfg.l_global)
        ]

    @staticmethod
    def compress_tokens_c02_and_pool(
        x_grid: torch.Tensor,
        *,
        c02_keep_ratio: float = 0.5,
        static_pool_stride: int = 2,
        active_mask: torch.Tensor | None = None,
        return_coords: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Apply C02 saliency retention + 2x2 static spatial pooling to `[B, H_p, W_p, D]` -> `[B, N_slots, D]`.

        When `return_coords=True`, also returns `[B, N_slots, 2]` (row, col) centroids for exact
        global-grid 2D axial RoPE in `SMuTGlobalBlock`.
        """
        B, Hp, Wp, D = x_grid.shape
        n_dense = Hp * Wp
        flat = x_grid.reshape(B, n_dense, D)
        if return_coords:
            rr = torch.arange(Hp, device=x_grid.device, dtype=torch.float32)
            cc = torch.arange(Wp, device=x_grid.device, dtype=torch.float32)
            gr, gc = torch.meshgrid(rr, cc, indexing="ij")
            flat_coords = torch.stack([gr.reshape(-1), gc.reshape(-1)], dim=-1)  # [N_dense, 2]
        else:
            flat_coords = None

        # Compute deterministic saliency score (L2 norm deviation from spatial mean) for C02 selection.
        mean_tok = flat.mean(dim=1, keepdim=True)
        sal = (flat - mean_tok).norm(dim=-1)  # [B, N_dense]
        if active_mask is not None:
            am = active_mask.reshape(B, n_dense).bool()
            sal = sal + am.float() * 1e4  # Always prioritize active/dirty patches in C02.
        else:
            am = torch.zeros((B, n_dense), dtype=torch.bool, device=x_grid.device)

        n_c02 = max(1, int(round(n_dense * c02_keep_ratio)))
        if n_c02 >= n_dense:
            kept_mask = torch.ones((B, n_dense), dtype=torch.bool, device=x_grid.device)
        else:
            _, top_idx = torch.topk(sal, k=n_c02, dim=-1, sorted=False)
            kept_mask = torch.zeros((B, n_dense), dtype=torch.bool, device=x_grid.device)
            kept_mask.scatter_(1, top_idx, True)

        # Separate active (1x1 native) vs static (2x2 pooled) slots per batch item.
        stride = max(1, int(static_pool_stride))
        pool_area = stride * stride
        slot_batches: list[torch.Tensor] = []
        coord_batches: list[torch.Tensor] = []
        max_slots = 0
        for b in range(B):
            act_sel = kept_mask[b] & am[b]
            sta_sel = kept_mask[b] & (~am[b])
            parts: list[torch.Tensor] = []
            c_parts: list[torch.Tensor] = []
            if act_sel.any():
                parts.append(flat[b, act_sel])
                if flat_coords is not None:
                    c_parts.append(flat_coords[act_sel])
            if sta_sel.any():
                sta_toks = flat[b, sta_sel]
                sta_c = flat_coords[sta_sel] if flat_coords is not None else None
                if stride > 1 and sta_toks.shape[0] >= pool_area:
                    n_full = (sta_toks.shape[0] // pool_area) * pool_area
                    pooled = sta_toks[:n_full].reshape(-1, pool_area, D).mean(dim=1)
                    if n_full < sta_toks.shape[0]:
                        rem = sta_toks[n_full:].mean(dim=0, keepdim=True)
                        pooled = torch.cat([pooled, rem], dim=0)
                    parts.append(pooled)
                    if sta_c is not None:
                        cp = sta_c[:n_full].reshape(-1, pool_area, 2).mean(dim=1)
                        if n_full < sta_c.shape[0]:
                            cp = torch.cat([cp, sta_c[n_full:].mean(dim=0, keepdim=True)], dim=0)
                        c_parts.append(cp)
                else:
                    parts.append(sta_toks)
                    if sta_c is not None:
                        c_parts.append(sta_c)
            merged = torch.cat(parts, dim=0) if parts else flat[b, :1]
            slot_batches.append(merged)
            if flat_coords is not None:
                c_merged = torch.cat(c_parts, dim=0) if c_parts else flat_coords[:1]
                coord_batches.append(c_merged)
            max_slots = max(max_slots, int(merged.shape[0]))

        out = torch.zeros((B, max_slots, D), dtype=x_grid.dtype, device=x_grid.device)
        for b, sb in enumerate(slot_batches):
            out[b, : sb.shape[0]] = sb
        if not return_coords:
            return out
        coords_out = torch.zeros((B, max_slots, 2), dtype=torch.float32, device=x_grid.device)
        for b, cb in enumerate(coord_batches):
            coords_out[b, : cb.shape[0]] = cb
        return out, coords_out

    def store_layer(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """Quantize & store `[B, N_slots, D]` K and V into packed INT4 buffers."""
        kp, ks = quantize_int4_group(k.detach(), group_size=self.cfg.kv_group_size)
        vp, vs = quantize_int4_group(v.detach(), group_size=self.cfg.kv_group_size)
        self.layers[layer_idx] = (kp, ks, vp, vs)

    def load_layer(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        entry = self.layers[layer_idx]
        if entry is None:
            raise RuntimeError(f"CompressedTopKVCache layer {layer_idx} is empty")
        kp, ks, vp, vs = entry
        k = dequantize_int4_group(kp, ks, group_size=self.cfg.kv_group_size)
        v = dequantize_int4_group(vp, vs, group_size=self.cfg.kv_group_size)
        return k, v

    def vram_bytes(self) -> int:
        """Exact byte footprint of all packed INT4 K/V tensors and FP16 scales in this cache."""
        total = 0
        for entry in self.layers:
            if entry is None:
                continue
            for t in entry:
                total += int(t.numel() * t.element_size())
        return total


# ---------------------------------------------------------------------------
# 3. Building Blocks: RMSNorm, MLP, Local Window Attention, 2D-GDN, Global Top
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv).to(x.dtype) * self.weight


class FeedForward(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        hidden = int(round(dim * mlp_ratio))
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class WindowAttention2D(nn.Module):
    """2D non-overlapping (or optionally shifted) local window self-attention.

    Zero persistent cross-frame KV cache. Supports incremental recompute of ONLY dirty
    windows on P-frames, guaranteeing mathematically exact `0.0` drift outside dirty windows
    when `shift_size == 0` (and outside the finite receptive field when `shift_size > 0`).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 8,
        shift_size: int = 0,
        use_2d_rope: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = int(window_size)
        self.shift_size = int(shift_size)
        self.use_2d_rope = bool(use_2d_rope)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self._rope_cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_2d_window_rope(self, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        key = (device, dtype)
        cached = self._rope_cache.get(key)
        if cached is not None:
            return cached
        ws = self.window_size
        half = self.head_dim // 2  # 36 for head_dim=72 (exact Qwen4 ViT 2D axial RoPE)
        quarter = half // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, 2, device=device, dtype=torch.float32) / float(half)))
        coords = torch.arange(ws, device=device, dtype=torch.float32)
        rr, cc = torch.meshgrid(coords, coords, indexing="ij")
        freqs = torch.cat([torch.outer(rr.reshape(-1), inv_freq), torch.outer(cc.reshape(-1), inv_freq)], dim=-1)
        emb = torch.cat([freqs, freqs], dim=-1)  # [ws*ws, head_dim]
        cos = emb.cos().to(dtype).unsqueeze(0).unsqueeze(0)  # [1, 1, ws*ws, head_dim]
        sin = emb.sin().to(dtype).unsqueeze(0).unsqueeze(0)
        assert emb.shape[-1] == self.head_dim and quarter > 0
        self._rope_cache[key] = (cos, sin)
        return cos, sin

    def _window_attn(self, x_win: torch.Tensor) -> torch.Tensor:
        """Run multi-head self-attention on `[N_win, W*W, D]` (with optional 2D axial RoPE)."""
        nw, ntok, d = x_win.shape
        qkv = self.qkv(x_win).reshape(nw, ntok, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each [nw, ntok, H, hd]
        q = q.transpose(1, 2)  # [nw, H, ntok, hd]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if self.use_2d_rope and ntok == self.window_size * self.window_size:
            cos, sin = self._get_2d_window_rope(q.device, q.dtype)
            half = self.head_dim // 2
            q = q * cos + torch.cat([-q[..., half:], q[..., :half]], dim=-1) * sin
            k = k * cos + torch.cat([-k[..., half:], k[..., :half]], dim=-1) * sin
        attn_out = F.scaled_dot_product_attention(q, k, v)
        out = attn_out.transpose(1, 2).reshape(nw, ntok, d)
        return self.proj(out)

    def forward(
        self,
        x_grid: torch.Tensor,
        *,
        dirty_window_mask: torch.Tensor | None = None,
        prev_out_grid: torch.Tensor | None = None,
        disable_shift: bool = False,
    ) -> torch.Tensor:
        """Forward on `[B, H_p, W_p, D]`; optionally recompute only `dirty_window_mask` `[B, nWh, nWw]`."""
        B, Hp, Wp, D = x_grid.shape
        ws = self.window_size
        eff_shift = 0 if disable_shift else self.shift_size
        pad_h = (ws - Hp % ws) % ws
        pad_w = (ws - Wp % ws) % ws
        if pad_h > 0 or pad_w > 0:
            x_pad = F.pad(x_grid, (0, 0, 0, pad_w, 0, pad_h))
        else:
            x_pad = x_grid
        H_pad, W_pad = x_pad.shape[1], x_pad.shape[2]
        nWh, nWw = H_pad // ws, W_pad // ws

        if eff_shift > 0:
            x_pad = torch.roll(x_pad, shifts=(-eff_shift, -eff_shift), dims=(1, 2))

        # Partition into windows: [B, nWh, nWw, ws*ws, D]
        windows = x_pad.view(B, nWh, ws, nWw, ws, D).permute(0, 1, 3, 2, 4, 5).reshape(B, nWh * nWw, ws * ws, D)

        if dirty_window_mask is not None and prev_out_grid is not None and eff_shift == 0:
            # Incremental path: only evaluate dirty windows; clean windows are copied bit-exact from prev_out_grid.
            if pad_h > 0 or pad_w > 0:
                prev_pad = F.pad(prev_out_grid, (0, 0, 0, pad_w, 0, pad_h))
            else:
                prev_pad = prev_out_grid
            out_win = prev_pad.view(B, nWh, ws, nWw, ws, D).permute(0, 1, 3, 2, 4, 5).reshape(B, nWh * nWw, ws * ws, D).clone()
            dmask = dirty_window_mask.reshape(B, nWh * nWw)
            if dmask.any():
                dirty_x = windows[dmask]  # [N_dirty, ws*ws, D]
                out_win[dmask] = self._window_attn(dirty_x)
        else:
            out_win = self._window_attn(windows.reshape(B * nWh * nWw, ws * ws, D)).reshape(B, nWh * nWw, ws * ws, D)

        out_pad = out_win.view(B, nWh, nWw, ws, ws, D).permute(0, 1, 3, 2, 4, 5).reshape(B, H_pad, W_pad, D)
        if eff_shift > 0:
            out_pad = torch.roll(out_pad, shifts=(eff_shift, eff_shift), dims=(1, 2))
        if pad_h > 0 or pad_w > 0:
            out_pad = out_pad[:, :Hp, :Wp, :]
        return out_pad


class GatedDeltaNet2D(nn.Module):
    """2D axial KDA+ (Stable GDN-2, arXiv:2611.34051) with fixed O(1) recurrent state per row/column.

    Implements:
      - Decoupled channel-wise erase gate `b_t in [0, 1]^{sd}`, write gate `w_t in [0, 1]`,
        and channel-wise decay `d_t in (0, 1)^{sd}`.
      - Symmetric non-expansive erase operator `A_t = D_t^{1/2} (I - u_t u_t^T) D_t^{1/2}`
        where `u_t = b_t^{1/2} * k_t` (`||u_t||_2 <= ||k_t||_2 = 1`), guaranteeing
        `A_t = A_t^T >= 0` and `||A_t||_2 <= max_i d_{t,i} < 1` at every step.
      - Decay-regulated residual write `w_t * v_t * (sqrt(1 - d_t) * k_t)^T`, giving a
        provable O(sqrt(T)) state-norm bound and strict non-expansive contraction on
        zero-write tails, with ZERO quadratic attention KV cache.
    """

    def __init__(self, dim: int, num_heads: int = 8, state_dim: int = 16) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.state_dim = min(state_dim, self.head_dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        # Decoupled KDA+ gates: channel-wise decay d_t (H*sd), channel-wise erase b_t (H*sd), write w_t (H).
        self.decay_proj = nn.Linear(dim, num_heads * self.state_dim)
        self.erase_proj = nn.Linear(dim, num_heads * self.state_dim)
        self.write_proj = nn.Linear(dim, num_heads)
        self.proj = nn.Linear(dim, dim)

    def _axial_delta_scan(
        self,
        seq: torch.Tensor,
        *,
        write_mask: torch.Tensor | None = None,
        return_state_norms: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[float]]:
        """KDA+ stable recurrence along dim=1 of `[N_lines, L, D]` with O(1) state `[N_lines, H, hd, sd]`."""
        N, L, D = seq.shape
        H, hd = self.num_heads, self.head_dim
        sd = self.state_dim

        qkv = self.qkv(seq).reshape(N, L, 3, H, hd)
        q, k, v = qkv.unbind(dim=2)
        q = F.normalize(q[..., :sd], p=2, dim=-1, eps=1e-6)  # [N, L, H, sd]
        k = F.normalize(k[..., :sd], p=2, dim=-1, eps=1e-6)  # [N, L, H, sd], ||k_t||_2 == 1

        # Channel-wise decay d_t in (eps, 1 - eps), decoupled channel-wise erase b_t in [0, 1], write w_t in [0, 1].
        d_t = torch.sigmoid(self.decay_proj(seq).reshape(N, L, H, sd)).clamp(1e-4, 1.0 - 1e-4)
        b_t = torch.sigmoid(self.erase_proj(seq).reshape(N, L, H, sd))
        w_t = torch.sigmoid(self.write_proj(seq).reshape(N, L, H))
        if write_mask is not None:
            wm = write_mask.to(device=seq.device, dtype=seq.dtype)
            if wm.ndim == 1:
                wm = wm.view(1, L, 1)
            elif wm.ndim == 2:
                wm = wm.unsqueeze(-1)
            w_t = w_t * wm

        sqrt_d = torch.sqrt(d_t)  # D_t^{1/2}
        sqrt_1md = torch.sqrt((1.0 - d_t).clamp(min=0.0))  # decay-regulated write envelope sqrt(1 - d_t)
        u_all = torch.sqrt(b_t.clamp(min=0.0)) * k  # ||u_t||_2 <= ||k_t||_2 = 1

        # Fixed O(1) recurrent state S: [N, H, hd, sd]
        state = torch.zeros((N, H, hd, sd), dtype=seq.dtype, device=seq.device)
        outs: list[torch.Tensor] = []
        state_norms: list[float] = []
        for t in range(L):
            sd_t = sqrt_d[:, t].unsqueeze(2)  # [N, H, 1, sd]
            u_t = u_all[:, t]  # [N, H, sd]
            qt = q[:, t]  # [N, H, sd]
            vt = v[:, t]  # [N, H, hd]
            wt = w_t[:, t].unsqueeze(-1)  # [N, H, 1]
            reg_k = sqrt_1md[:, t] * k[:, t]  # [N, H, sd]

            # Symmetric non-expansive erase operator: S_erased = S_{t-1} D_t^{1/2} (I - u_t u_t^T) D_t^{1/2}
            p_state = state * sd_t
            proj_u = torch.einsum("nhds,nhs->nhd", p_state, u_t)
            erased = (p_state - torch.einsum("nhd,nhs->nhds", proj_u, u_t)) * sd_t

            # Decay-regulated residual write: + w_t * v_t * (sqrt(1 - d_t) * k_t)^T
            write_term = torch.einsum("nhd,nhs->nhds", vt * wt, reg_k)
            state = erased + write_term

            yt = torch.einsum("nhds,nhs->nhd", state, qt)
            outs.append(yt)
            if return_state_norms:
                state_norms.append(float(state.float().norm().item()))

        out = torch.stack(outs, dim=1).reshape(N, L, D)
        if return_state_norms:
            return out, state_norms
        return out

    def forward(
        self,
        x_grid: torch.Tensor,
        *,
        dirty_window_mask: torch.Tensor | None = None,  # noqa: ARG002
        prev_out_grid: torch.Tensor | None = None,  # noqa: ARG002
    ) -> torch.Tensor:
        B, Hp, Wp, D = x_grid.shape
        # Row scan: [B*Hp, Wp, D]
        row_out = self._axial_delta_scan(x_grid.reshape(B * Hp, Wp, D)).reshape(B, Hp, Wp, D)
        # Column scan: [B*Wp, Hp, D]
        col_in = row_out.permute(0, 2, 1, 3).reshape(B * Wp, Hp, D)
        col_out = self._axial_delta_scan(col_in).reshape(B, Wp, Hp, D).permute(0, 2, 1, 3)
        return self.proj(col_out)


class SMuTLocalBlock(nn.Module):
    """Bottom-stage local block (`L0..L_{l_local-1}`): zero cross-frame KV cache."""

    def __init__(self, cfg: SMuTArchConfig, layer_idx: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        if cfg.local_mixer == "window":
            eff_shift = cfg.shift_size if (layer_idx % 2 == 1 and cfg.shift_size > 0) else 0
            self.mixer: nn.Module = WindowAttention2D(
                cfg.d_model,
                cfg.num_heads,
                window_size=cfg.window_size,
                shift_size=eff_shift,
                use_2d_rope=cfg.use_2d_rope,
            )
        else:
            self.mixer = GatedDeltaNet2D(cfg.d_model, num_heads=min(8, cfg.num_heads))
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.mlp = FeedForward(cfg.d_model, mlp_ratio=cfg.mlp_ratio)

    def forward(
        self,
        x_grid: torch.Tensor,
        *,
        dirty_window_mask: torch.Tensor | None = None,
        prev_block_out: torch.Tensor | None = None,
        disable_shift: bool = False,
    ) -> torch.Tensor:
        if (
            dirty_window_mask is not None
            and prev_block_out is not None
            and self.cfg.local_mixer == "window"
            and (self.cfg.shift_size == 0 or disable_shift)
        ):
            # Recompute ONLY dirty windows through norm1 -> window_attn -> residual -> norm2 -> mlp.
            B, Hp, Wp, D = x_grid.shape
            ws = self.cfg.window_size
            pad_h = (ws - Hp % ws) % ws
            pad_w = (ws - Wp % ws) % ws
            x_pad = F.pad(x_grid, (0, 0, 0, pad_w, 0, pad_h)) if (pad_h or pad_w) else x_grid
            p_pad = F.pad(prev_block_out, (0, 0, 0, pad_w, 0, pad_h)) if (pad_h or pad_w) else prev_block_out
            H_pad, W_pad = x_pad.shape[1], x_pad.shape[2]
            nWh, nWw = H_pad // ws, W_pad // ws
            x_win = x_pad.view(B, nWh, ws, nWw, ws, D).permute(0, 1, 3, 2, 4, 5).reshape(B, nWh * nWw, ws * ws, D)
            out_win = p_pad.view(B, nWh, ws, nWw, ws, D).permute(0, 1, 3, 2, 4, 5).reshape(B, nWh * nWw, ws * ws, D).clone()
            dmask = dirty_window_mask.reshape(B, nWh * nWw)
            if dmask.any():
                dx = x_win[dmask]  # [N_dirty, ws*ws, D]
                h = dx + self.mixer._window_attn(self.norm1(dx))
                h = h + self.mlp(self.norm2(h))
                out_win[dmask] = h
            out_pad = out_win.view(B, nWh, nWw, ws, ws, D).permute(0, 1, 3, 2, 4, 5).reshape(B, H_pad, W_pad, D)
            return out_pad[:, :Hp, :Wp, :] if (pad_h or pad_w) else out_pad

        if isinstance(self.mixer, WindowAttention2D):
            h = x_grid + self.mixer(self.norm1(x_grid), disable_shift=disable_shift)
        else:
            h = x_grid + self.mixer(self.norm1(x_grid))
        return h + self.mlp(self.norm2(h))


class SMuTGlobalBlock(nn.Module):
    """Top-stage global cross-attention block over CompressedTopKVCache (C02 + INT4 + 2x2 pool)."""

    def __init__(self, cfg: SMuTArchConfig, global_idx: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.global_idx = global_idx
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.d_model // cfg.num_heads
        self.norm_q = RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.norm_kv = RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.mlp = FeedForward(cfg.d_model, mlp_ratio=cfg.mlp_ratio)

    def _apply_2d_coords_rope(self, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """Apply exact 2D axial RoPE to `x: [B, H, N, hd]` using `coords: [B, N, 2]` (row, col)."""
        half = self.head_dim // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, 2, device=x.device, dtype=torch.float32) / float(half)))
        # coords: [B, N, 2] -> freqs: [B, N, half]
        fr = coords[..., 0:1].float() * inv_freq.view(1, 1, -1)
        fc = coords[..., 1:2].float() * inv_freq.view(1, 1, -1)
        freqs = torch.cat([fr, fc], dim=-1)
        emb = torch.cat([freqs, freqs], dim=-1)  # [B, N, hd]
        cos = emb.cos().to(x.dtype).unsqueeze(1)  # [B, 1, N, hd]
        sin = emb.sin().to(x.dtype).unsqueeze(1)
        return x * cos + torch.cat([-x[..., half:], x[..., :half]], dim=-1) * sin

    def forward(
        self,
        x_tokens: torch.Tensor,
        kv_source_tokens: torch.Tensor,
        *,
        kv_cache: CompressedTopKVCache | None = None,
        return_attn: bool = False,
        q_coords: torch.Tensor | None = None,
        k_coords: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, Nq, D = x_tokens.shape
        H, hd = self.num_heads, self.head_dim

        q = self.q_proj(self.norm_q(x_tokens)).reshape(B, Nq, H, hd).transpose(1, 2)
        kv_in = self.norm_kv(kv_source_tokens)
        k_fp = self.k_proj(kv_in)
        v_fp = self.v_proj(kv_in)

        if kv_cache is not None:
            kv_cache.store_layer(self.global_idx, k_fp, v_fp)
            k_use, v_use = kv_cache.load_layer(self.global_idx)
            # Straight-through estimator so gradients flow cleanly through INT4 cache during distillation.
            k_eff = k_fp + (k_use.to(k_fp.dtype) - k_fp).detach()
            v_eff = v_fp + (v_use.to(v_fp.dtype) - v_fp).detach()
        else:
            k_eff, v_eff = k_fp, v_fp

        Nk = k_eff.shape[1]
        k_h = k_eff.reshape(B, Nk, H, hd).transpose(1, 2)
        v_h = v_eff.reshape(B, Nk, H, hd).transpose(1, 2)

        if self.cfg.use_2d_rope and q_coords is not None and k_coords is not None:
            q = self._apply_2d_coords_rope(q, q_coords)
            k_h = self._apply_2d_coords_rope(k_h, k_coords)

        attn_weights: torch.Tensor | None = None
        if return_attn:
            scale = 1.0 / math.sqrt(hd)
            scores = torch.matmul(q, k_h.transpose(-2, -1)) * scale
            attn_weights = torch.softmax(scores, dim=-1)
            attn_out = torch.matmul(attn_weights, v_h)
        else:
            attn_out = F.scaled_dot_product_attention(q, k_h, v_h)

        out = self.out_proj(attn_out.transpose(1, 2).reshape(B, Nq, D))
        h = x_tokens + out
        h = h + self.mlp(self.norm2(h))
        return h, attn_weights


# ---------------------------------------------------------------------------
# 4. Full Hybrid SMuT-Arch v2.1 ViT + Incremental P-Frame State
# ---------------------------------------------------------------------------


@dataclass
class SMuTArchState:
    patches: torch.Tensor  # [B, H_p, W_p, D] last frame patch embeddings
    local_layer_outs: list[torch.Tensor]  # cached per-local-layer outputs for exact dirty-window recompute
    local_out: torch.Tensor  # [B, H_p, W_p, D] output of bottom stage
    kv_cache: CompressedTopKVCache
    frame_idx: int = 0


@dataclass
class SMuTArchOutput:
    tokens: torch.Tensor  # [B, H_p * W_p, D] final visual embeddings
    local_out: torch.Tensor  # [B, H_p, W_p, D] bottom-stage output
    state: SMuTArchState
    dirty_window_frac: float
    kv_vram_bytes: int
    global_attns: list[torch.Tensor] = field(default_factory=list)
    intermediates: list[torch.Tensor] = field(default_factory=list)


class SMuTArchViT(nn.Module):
    """SMuT-Arch v2.1: `L_local` local-window/2D-GDN bottom layers + `L_global` compressed-KV top layers."""

    def __init__(self, cfg: SMuTArchConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or SMuTArchConfig()
        self.local_blocks = nn.ModuleList([SMuTLocalBlock(self.cfg, i) for i in range(self.cfg.l_local)])
        self.global_blocks = nn.ModuleList([SMuTGlobalBlock(self.cfg, i) for i in range(self.cfg.l_global)])
        self.final_norm = RMSNorm(self.cfg.d_model, eps=self.cfg.rms_eps)

    def compute_dirty_window_mask(
        self,
        patches: torch.Tensor,
        prev_patches: torch.Tensor,
        *,
        dirty_patch_mask: torch.Tensor | None = None,
        delta_eps: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-patch dirty mask `[B, Hp, Wp]` and per-window dirty mask `[B, nWh, nWw]`."""
        B, Hp, Wp, _ = patches.shape
        if dirty_patch_mask is not None:
            pmask = dirty_patch_mask.bool().to(patches.device)
        else:
            pmask = (patches - prev_patches).abs().amax(dim=-1) > delta_eps

        ws = self.cfg.window_size
        pad_h = (ws - Hp % ws) % ws
        pad_w = (ws - Wp % ws) % ws
        p_pad = F.pad(pmask.float(), (0, pad_w, 0, pad_h)) if (pad_h or pad_w) else pmask.float()
        nWh, nWw = p_pad.shape[1] // ws, p_pad.shape[2] // ws
        wmask = p_pad.view(B, nWh, ws, nWw, ws).amax(dim=(2, 4)) > 0.0
        return pmask, wmask

    @staticmethod
    def _make_grid_coords(B: int, Hp: int, Wp: int, device: torch.device) -> torch.Tensor:
        rr = torch.arange(Hp, device=device, dtype=torch.float32)
        cc = torch.arange(Wp, device=device, dtype=torch.float32)
        gr, gc = torch.meshgrid(rr, cc, indexing="ij")
        return torch.stack([gr.reshape(-1), gc.reshape(-1)], dim=-1).unsqueeze(0).expand(B, -1, -1)

    def forward_full(
        self,
        patches: torch.Tensor,
        *,
        active_mask: torch.Tensor | None = None,
        return_attn: bool = False,
        return_intermediates: bool = False,
        disable_shift: bool = False,
    ) -> SMuTArchOutput:
        """Full I-frame forward across all `L_local + L_global` layers, populating CompressedTopKVCache."""
        B, Hp, Wp, D = patches.shape
        h_grid = patches
        local_layer_outs: list[torch.Tensor] = []
        intermediates: list[torch.Tensor] = []

        # With non-overlapping windows (shift_size=0 or disable_shift), windows are strictly isolated across
        # all L_local layers -> 1-tensor state (`local_out` only) cuts state VRAM by L_local (21x).
        use_one_tensor_state = self.cfg.local_mixer == "window" and (self.cfg.shift_size == 0 or disable_shift)

        for blk in self.local_blocks:
            h_grid = blk(h_grid, disable_shift=disable_shift)
            if not use_one_tensor_state:
                local_layer_outs.append(h_grid.detach())
            if return_intermediates:
                intermediates.append(h_grid.reshape(B, Hp * Wp, D))

        local_out = h_grid
        kv_cache = CompressedTopKVCache(self.cfg)
        h_tok = local_out.reshape(B, Hp * Wp, D)
        global_attns: list[torch.Tensor] = []
        q_coords = self._make_grid_coords(B, Hp, Wp, patches.device) if self.cfg.use_2d_rope else None

        for g_blk in self.global_blocks:
            if self.cfg.use_2d_rope:
                kv_src, k_coords = CompressedTopKVCache.compress_tokens_c02_and_pool(
                    h_tok.reshape(B, Hp, Wp, D),
                    c02_keep_ratio=self.cfg.c02_keep_ratio,
                    static_pool_stride=self.cfg.static_pool_stride,
                    active_mask=active_mask,
                    return_coords=True,
                )
            else:
                kv_src = CompressedTopKVCache.compress_tokens_c02_and_pool(
                    h_tok.reshape(B, Hp, Wp, D),
                    c02_keep_ratio=self.cfg.c02_keep_ratio,
                    static_pool_stride=self.cfg.static_pool_stride,
                    active_mask=active_mask,
                )
                k_coords = None
            h_tok, attn = g_blk(
                h_tok,
                kv_src,
                kv_cache=kv_cache,
                return_attn=return_attn,
                q_coords=q_coords,
                k_coords=k_coords,
            )
            if return_attn and attn is not None:
                global_attns.append(attn)
            if return_intermediates:
                intermediates.append(h_tok)

        tokens = self.final_norm(h_tok)
        state = SMuTArchState(
            patches=patches.detach(),
            local_layer_outs=local_layer_outs,
            local_out=local_out.detach(),
            kv_cache=kv_cache,
            frame_idx=0,
        )
        return SMuTArchOutput(
            tokens=tokens,
            local_out=local_out,
            state=state,
            dirty_window_frac=1.0,
            kv_vram_bytes=kv_cache.vram_bytes(),
            global_attns=global_attns,
            intermediates=intermediates,
        )

    def forward_pframe(
        self,
        patches: torch.Tensor,
        prev_state: SMuTArchState,
        *,
        dirty_patch_mask: torch.Tensor | None = None,
        delta_eps: float = 1e-6,
        return_attn: bool = False,
        return_intermediates: bool = False,
        disable_shift: bool = False,
    ) -> SMuTArchOutput:
        """Incremental P-frame forward: recompute ONLY dirty local windows + top `L_global` layers."""
        B, Hp, Wp, D = patches.shape
        pmask, wmask = self.compute_dirty_window_mask(
            patches, prev_state.patches, dirty_patch_mask=dirty_patch_mask, delta_eps=delta_eps
        )
        dirty_frac = float(wmask.float().mean().item())

        new_local_outs: list[torch.Tensor] = []
        intermediates: list[torch.Tensor] = []

        if self.cfg.local_mixer == "window" and (self.cfg.shift_size == 0 or disable_shift) and not return_intermediates:
            # 1-tensor fast path: extract dirty windows ONCE, run all L_local layers ONLY on
            # dirty windows, and scatter ONCE into prev_state.local_out (exact 0.0 clean drift).
            ws = self.cfg.window_size
            pad_h = (ws - Hp % ws) % ws
            pad_w = (ws - Wp % ws) % ws
            x_pad = F.pad(patches, (0, 0, 0, pad_w, 0, pad_h)) if (pad_h or pad_w) else patches
            p_pad = F.pad(prev_state.local_out, (0, 0, 0, pad_w, 0, pad_h)) if (pad_h or pad_w) else prev_state.local_out
            H_pad, W_pad = x_pad.shape[1], x_pad.shape[2]
            nWh, nWw = H_pad // ws, W_pad // ws
            x_win = x_pad.view(B, nWh, ws, nWw, ws, D).permute(0, 1, 3, 2, 4, 5).reshape(B, nWh * nWw, ws * ws, D)
            out_win = p_pad.view(B, nWh, ws, nWw, ws, D).permute(0, 1, 3, 2, 4, 5).reshape(B, nWh * nWw, ws * ws, D).clone()
            dmask = wmask.reshape(B, nWh * nWw)
            if dmask.any():
                dx = x_win[dmask]  # [N_dirty, ws*ws, D]
                for blk in self.local_blocks:
                    dx = dx + blk.mixer._window_attn(blk.norm1(dx))
                    dx = dx + blk.mlp(blk.norm2(dx))
                out_win[dmask] = dx
            out_pad = out_win.view(B, nWh, nWw, ws, ws, D).permute(0, 1, 3, 2, 4, 5).reshape(B, H_pad, W_pad, D)
            local_out = out_pad[:, :Hp, :Wp, :] if (pad_h or pad_w) else out_pad
        else:
            h_grid = patches
            for idx, blk in enumerate(self.local_blocks):
                prev_blk = prev_state.local_layer_outs[idx] if idx < len(prev_state.local_layer_outs) else None
                h_grid = blk(
                    h_grid,
                    dirty_window_mask=wmask if prev_blk is not None else None,
                    prev_block_out=prev_blk,
                )
                if prev_blk is not None:
                    new_local_outs.append(h_grid.detach())
                if return_intermediates:
                    intermediates.append(h_grid.reshape(B, Hp * Wp, D))
            local_out = h_grid
        kv_cache = CompressedTopKVCache(self.cfg)
        h_tok = local_out.reshape(B, Hp * Wp, D)
        global_attns: list[torch.Tensor] = []

        q_coords = self._make_grid_coords(B, Hp, Wp, patches.device) if self.cfg.use_2d_rope else None
        for g_blk in self.global_blocks:
            if self.cfg.use_2d_rope:
                kv_src, k_coords = CompressedTopKVCache.compress_tokens_c02_and_pool(
                    h_tok.reshape(B, Hp, Wp, D),
                    c02_keep_ratio=self.cfg.c02_keep_ratio,
                    static_pool_stride=self.cfg.static_pool_stride,
                    active_mask=pmask,
                    return_coords=True,
                )
            else:
                kv_src = CompressedTopKVCache.compress_tokens_c02_and_pool(
                    h_tok.reshape(B, Hp, Wp, D),
                    c02_keep_ratio=self.cfg.c02_keep_ratio,
                    static_pool_stride=self.cfg.static_pool_stride,
                    active_mask=pmask,
                )
                k_coords = None
            h_tok, attn = g_blk(
                h_tok,
                kv_src,
                kv_cache=kv_cache,
                return_attn=return_attn,
                q_coords=q_coords,
                k_coords=k_coords,
            )
            if return_attn and attn is not None:
                global_attns.append(attn)
            if return_intermediates:
                intermediates.append(h_tok)

        tokens = self.final_norm(h_tok)
        new_state = SMuTArchState(
            patches=patches.detach(),
            local_layer_outs=new_local_outs,
            local_out=local_out.detach(),
            kv_cache=kv_cache,
            frame_idx=prev_state.frame_idx + 1,
        )
        return SMuTArchOutput(
            tokens=tokens,
            local_out=local_out,
            state=new_state,
            dirty_window_frac=dirty_frac,
            kv_vram_bytes=kv_cache.vram_bytes(),
            global_attns=global_attns,
            intermediates=intermediates,
        )

    def forward(self, patches: torch.Tensor, **kwargs: Any) -> SMuTArchOutput:
        return self.forward_full(patches, **kwargs)


# ---------------------------------------------------------------------------
# 5. SMuT-Omni v2.1: Unified Audio + Vision Encoder Sharing One SMuTArchViT
# ---------------------------------------------------------------------------


class AudioMelPatchEmbed2D(nn.Module):
    """Lightweight 2D time-frequency stem mapping `[B, 1, 128, T_mel]` log-mel -> `[B, 128//patch_f, T_p, D]`.

    Default `16x8` non-overlapping patches yield `Hf = 8` (exact height of 1 `8x8` local window)
    and exact `12.5 Hz` AuT frame rate (`patch_t = 8`), so every 640 ms streaming audio chunk
    updates strictly ONE `8x8` local window with exact 0.0 drift on all past windows.
    """

    def __init__(self, d_model: int = 1152, n_mels: int = 128, patch_f: int = 16, patch_t: int = 8, max_t_patches: int = 512) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_mels = n_mels
        self.patch_f = patch_f
        self.patch_t = patch_t
        self.proj = nn.Conv2d(1, d_model, kernel_size=(patch_f, patch_t), stride=(patch_f, patch_t))
        self.freq_pos = nn.Parameter(torch.zeros(1, n_mels // patch_f, 1, d_model))
        self.time_pos = nn.Parameter(torch.zeros(1, 1, max_t_patches, d_model))
        nn.init.normal_(self.freq_pos, std=0.02)
        nn.init.normal_(self.time_pos, std=0.02)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """`mel`: `[B, 1, F_mel, T_mel]` or `[B, F_mel, T_mel]` -> `[B, Hf, Wt, D]`."""
        if mel.ndim == 3:
            mel = mel.unsqueeze(1)
        _, _, f_len, t_len = mel.shape
        pad_f = (self.patch_f - f_len % self.patch_f) % self.patch_f
        pad_t = (self.patch_t - t_len % self.patch_t) % self.patch_t
        if pad_f or pad_t:
            mel = F.pad(mel, (0, pad_t, 0, pad_f))
        x = self.proj(mel).permute(0, 2, 3, 1).contiguous()  # [B, Hf, Wt, D]
        hf, wt = x.shape[1], x.shape[2]
        fpos = self.freq_pos[:, :hf, :, :].to(x.dtype)
        if wt <= self.time_pos.shape[2]:
            tpos = self.time_pos[:, :, :wt, :].to(x.dtype)
        else:
            tp = self.time_pos.permute(0, 3, 1, 2).to(x.dtype)
            tpos = F.interpolate(tp, size=(1, wt), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
        return x + fpos + tpos


# ---------------------------------------------------------------------------
# 5b. SMuT-Omni v2.3: ConvNeXt Local-Timescale Relative-Delta Stems
# ---------------------------------------------------------------------------


class GRN2D(nn.Module):
    """Global Response Normalization (ConvNeXt V2) on channels-last `[B, H, W, C]`.

    When `causal_time=True` (streaming audio), normalizes along frequency `dim=1` only so
    future time frames never leak into past frames and chunked streaming stays bit-exact.
    """

    def __init__(self, dim: int, *, causal_time: bool = False, eps: float = 1e-6) -> None:
        super().__init__()
        self.causal_time = causal_time
        self.eps = eps
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        reduce_dims = (1,) if self.causal_time else (1, 2)
        gx = torch.norm(x.float(), p=2, dim=reduce_dims, keepdim=True)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + self.eps)
        return (self.gamma.float() * (x.float() * nx) + self.beta.float() + x.float()).to(x.dtype)


class ConvNeXtLocalBlock2D(nn.Module):
    """Lightweight ConvNeXt V2 block (`DWConv -> LN -> 1x1 MLP + GRN -> LayerScale`).

    Supports strictly causal time padding (`causal_time=True`) with an explicit `(k_t - 1)`
    ring buffer for zero-drift streaming audio encoding.
    """

    def __init__(
        self,
        dim: int,
        *,
        kernel_size: tuple[int, int] = (5, 7),
        mlp_ratio: float = 2.0,
        causal_time: bool = False,
        layer_scale_init: float = 1e-3,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.kf, self.kt = int(kernel_size[0]), int(kernel_size[1])
        self.causal_time = causal_time
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=(self.kf, self.kt), groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        hidden = int(round(dim * mlp_ratio))
        self.pw1 = nn.Linear(dim, hidden)
        self.grn = GRN2D(hidden, causal_time=causal_time)
        self.pw2 = nn.Linear(hidden, dim)
        self.gamma = nn.Parameter(torch.full((dim,), layer_scale_init))

    def forward(
        self,
        x: torch.Tensor,
        ring_in: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`x`: `[B, C, H, W]`, optional `ring_in`: `[B, C, H, kt-1]` -> `(out, new_ring)`."""
        residual = x
        pad_f_top = (self.kf - 1) // 2
        pad_f_bot = self.kf - 1 - pad_f_top
        if self.causal_time:
            need = self.kt - 1
            if need > 0:
                if ring_in is not None:
                    x_t = torch.cat([ring_in.to(x.dtype), x], dim=-1)
                else:
                    x_t = F.pad(x, (need, 0, 0, 0))
                new_ring = x_t[..., -need:].detach()
            else:
                x_t = x
                new_ring = x[..., :0].detach()
            x_pad = F.pad(x_t, (0, 0, pad_f_top, pad_f_bot))
        else:
            pad_t_left = (self.kt - 1) // 2
            pad_t_right = self.kt - 1 - pad_t_left
            x_pad = F.pad(x, (pad_t_left, pad_t_right, pad_f_top, pad_f_bot))
            new_ring = x[..., :0].detach()

        h = self.dwconv(x_pad).permute(0, 2, 3, 1)  # [B, H, W, C]
        h = self.norm(h)
        h = F.gelu(self.pw1(h))
        h = self.grn(h)
        h = self.pw2(h) * self.gamma.to(h.dtype)
        out = residual + h.permute(0, 3, 1, 2)
        return out, new_ring


class ConvNeXtAudioStem2D(nn.Module):
    """SMuT v2.3 2-Stage Causal ConvNeXt-2D Audio Stem (`100 Hz mel -> 50 Hz ConvNeXt -> 12.5 Hz`).

    Replaces 1-shot linear `16x8` patchify with early downsampling (`s=(4,2)` to `50 Hz`,
    `C=256`) followed by causal time-frequency `DWConv(5,7) + GRN + 1x1 MLP` blocks that
    extract 10-60 ms formant glides, harmonic/timbre shifts, and plosive onsets before
    projecting to `12.5 Hz` (`[B, 8, T_p, D]`). Maintains a tiny `(kt - 1)` ring buffer
    per block (`<0.1 MiB`) for bit-exact chunked streaming with 0.0 future leakage.
    """

    def __init__(
        self,
        d_model: int = 1152,
        *,
        n_mels: int = 128,
        patch_f: int = 16,
        patch_t: int = 8,
        mid_dim: int = 256,
        num_blocks: int = 2,
        kernel_size: tuple[int, int] = (5, 7),
        max_t_patches: int = 512,
    ) -> None:
        super().__init__()
        if patch_f % 4 != 0 or patch_t % 2 != 0:
            raise ValueError(f"patch_f={patch_f} must be div by 4 and patch_t={patch_t} div by 2")
        self.d_model = d_model
        self.n_mels = n_mels
        self.patch_f = patch_f
        self.patch_t = patch_t
        self.mid_dim = mid_dim

        # Early downsample: 128x100Hz -> 32x50Hz (keeps ConvNeXt compute <5% of trunk)
        self.stage1_down = nn.Conv2d(1, mid_dim, kernel_size=(4, 2), stride=(4, 2))
        self.blocks = nn.ModuleList(
            [
                ConvNeXtLocalBlock2D(
                    mid_dim,
                    kernel_size=kernel_size,
                    mlp_ratio=2.0,
                    causal_time=True,
                )
                for _ in range(num_blocks)
            ]
        )
        # Stage 2 downsample: 32x50Hz -> 8x12.5Hz @ d_model
        s2_f = patch_f // 4
        s2_t = patch_t // 2
        self.stage2_down = nn.Conv2d(mid_dim, d_model, kernel_size=(s2_f, s2_t), stride=(s2_f, s2_t))
        self.freq_pos = nn.Parameter(torch.zeros(1, n_mels // patch_f, 1, d_model))
        self.time_pos = nn.Parameter(torch.zeros(1, 1, max_t_patches, d_model))
        nn.init.normal_(self.freq_pos, std=0.02)
        nn.init.normal_(self.time_pos, std=0.02)

    def forward_stream(
        self,
        mel: torch.Tensor,
        ring_state: list[torch.Tensor] | None = None,
        *,
        t_offset: int = 0,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Encode `[B, 1, F_mel, T_mel]` (or `[B, F_mel, T_mel]`) with causal ring buffer."""
        if mel.ndim == 3:
            mel = mel.unsqueeze(1)
        _, _, f_len, t_len = mel.shape
        pad_f = (self.patch_f - f_len % self.patch_f) % self.patch_f
        pad_t = (self.patch_t - t_len % self.patch_t) % self.patch_t
        if pad_f or pad_t:
            mel = F.pad(mel, (0, pad_t, 0, pad_f))

        h = self.stage1_down(mel)  # [B, C_mid, F/4, T/2]
        next_rings: list[torch.Tensor] = []
        for idx, blk in enumerate(self.blocks):
            r_in = ring_state[idx] if (ring_state is not None and idx < len(ring_state)) else None
            h, r_out = blk(h, r_in)
            next_rings.append(r_out)

        x = self.stage2_down(h).permute(0, 2, 3, 1).contiguous()  # [B, Hf, Wt, D]
        hf, wt = x.shape[1], x.shape[2]
        fpos = self.freq_pos[:, :hf, :, :].to(x.dtype)
        end_t = t_offset + wt
        if end_t <= self.time_pos.shape[2]:
            tpos = self.time_pos[:, :, t_offset:end_t, :].to(x.dtype)
        else:
            tp = self.time_pos.permute(0, 3, 1, 2).to(x.dtype)
            tpos = F.interpolate(tp, size=(1, end_t), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)[:, :, t_offset:end_t, :]
        return x + fpos + tpos, next_rings

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward_stream(mel, ring_state=None, t_offset=0)
        return out


class ConvNeXtVideoDeltaBlock(nn.Module):
    """SMuT v2.3 `(2+1)D` Causal Relative-Delta Temporal ConvNeXt Block for Video / CUA.

    Computes strictly relative temporal deltas `(x_{t-tau} - x_t)` over a causal ring buffer
    of `k_t - 1` previous patch grids through a bias-free bottleneck depthwise temporal conv
    and inverted `1x1` MLP. Because every branch is bias-free on `(x_{t-tau} - x_t)`, static
    pixels/UI regions produce EXACT `0.0` delta, preserving SMuT's P-frame dirty-window cache.
    """

    def __init__(
        self,
        d_model: int = 1152,
        *,
        bottleneck_dim: int = 256,
        kernel_t: int = 3,
        layer_scale_init: float = 1e-3,
    ) -> None:
        super().__init__()
        if kernel_t < 2:
            raise ValueError(f"kernel_t must be >= 2, got {kernel_t}")
        self.d_model = d_model
        self.bottleneck_dim = bottleneck_dim
        self.kernel_t = kernel_t
        self.down = nn.Linear(d_model, bottleneck_dim, bias=False)
        # Depthwise temporal weights over the (kernel_t - 1) strictly past relative deltas
        # Fan-in unit-variance init so LayerScale `gamma` cleanly sets the residual scale.
        self.dw_time_weight = nn.Parameter(torch.empty(kernel_t - 1, bottleneck_dim))
        nn.init.normal_(self.dw_time_weight, std=1.0 / math.sqrt(float(kernel_t - 1)))
        self.pw1 = nn.Linear(bottleneck_dim, bottleneck_dim * 2, bias=False)
        self.pw2 = nn.Linear(bottleneck_dim * 2, d_model, bias=False)
        self.gamma = nn.Parameter(torch.full((d_model,), layer_scale_init))

    def forward_step(
        self,
        x_t: torch.Tensor,
        ring_buf: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single video/CUA frame step: `x_t: [B, H, W, D]`, `ring_buf: [B, k_t-1, H, W, D]`."""
        need = self.kernel_t - 1
        if ring_buf is None:
            # First frame: repeat x_t so relative delta is identically 0.0
            hist = x_t.unsqueeze(1).expand(-1, need, -1, -1, -1)
        else:
            hist = ring_buf.to(x_t.dtype)
            if hist.shape[1] < need:
                pad_n = need - hist.shape[1]
                hist = torch.cat([hist[:, :1].expand(-1, pad_n, -1, -1, -1), hist], dim=1)
            elif hist.shape[1] > need:
                hist = hist[:, -need:]

        # Exact relative temporal deltas: identically 0.0 on static patches
        rel = hist - x_t.unsqueeze(1)  # [B, need, H, W, D]
        z = self.down(rel)  # [B, need, H, W, C]
        w = self.dw_time_weight.to(z.dtype).view(1, need, 1, 1, self.bottleneck_dim)
        agg = (z * w).sum(dim=1)  # [B, H, W, C]
        delta = self.pw2(F.gelu(self.pw1(agg))) * self.gamma.to(x_t.dtype)
        out = x_t + delta

        # Update ring buffer with raw input frame x_t (keeps delta invariant across hops)
        new_ring = torch.cat([hist[:, 1:], x_t.unsqueeze(1)], dim=1).detach() if need > 1 else x_t.unsqueeze(1).detach()
        return out, new_ring

    def forward_clip(self, clip: torch.Tensor) -> torch.Tensor:
        """Causal video clip forward: `clip: [B, T, H, W, D]` -> `[B, T, H, W, D]`."""
        outs: list[torch.Tensor] = []
        ring: torch.Tensor | None = None
        for t in range(clip.shape[1]):
            y_t, ring = self.forward_step(clip[:, t], ring)
            outs.append(y_t)
        return torch.stack(outs, dim=1)


class ConvNeXtImagePatchStem2D(nn.Module):
    """SMuT v2.3 2-Stage Overlapping ConvNeXt Image/UI Stem (`RGB -> s=4 ConvNeXt -> s=4 D`).

    Captures sub-patch glyph edges, kerning, and 1px UI borders across `16x16` patch boundaries
    before entering `SMuTArchViT` (complements v2.2's 2D RoPE + `shift=4` for PatchMerger OCR).
    """

    def __init__(
        self,
        d_model: int = 1152,
        *,
        in_chans: int = 3,
        patch_size: int = 16,
        mid_dim: int = 128,
        num_blocks: int = 2,
        kernel_size: tuple[int, int] = (7, 7),
    ) -> None:
        super().__init__()
        if patch_size % 4 != 0:
            raise ValueError(f"patch_size={patch_size} must be divisible by 4")
        self.patch_size = patch_size
        self.stage1_down = nn.Conv2d(in_chans, mid_dim, kernel_size=4, stride=4)
        self.blocks = nn.ModuleList(
            [
                ConvNeXtLocalBlock2D(
                    mid_dim,
                    kernel_size=kernel_size,
                    mlp_ratio=2.0,
                    causal_time=False,
                )
                for _ in range(num_blocks)
            ]
        )
        s2 = patch_size // 4
        self.stage2_down = nn.Conv2d(mid_dim, d_model, kernel_size=s2, stride=s2)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """`pixels`: `[B, 3, H, W]` -> `[B, H//patch_size, W//patch_size, D]`."""
        _, _, h, w = pixels.shape
        pad_h = (self.patch_size - h % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - w % self.patch_size) % self.patch_size
        if pad_h or pad_w:
            pixels = F.pad(pixels, (0, pad_w, 0, pad_h))
        feat = self.stage1_down(pixels)
        for blk in self.blocks:
            feat, _ = blk(feat)
        return self.stage2_down(feat).permute(0, 2, 3, 1).contiguous()


class SMuTOmniEncoder(nn.Module):
    """Unified Audio + Vision Encoder sharing ONE `SMuTArchViT` backbone (`~413M` total).

    Replaces BOTH the 415.9M Qwen4 ViT AND the ~640M Qwen3-Omni AuT audio encoder with a
    single 21L-local + 6L-global compressed-KV backbone:
      - Vision: `encode_vision_full` / `encode_vision_pframe` (1-tensor state, 0.0 clean drift)
      - Audio:  `encode_audio_full` / `encode_audio_pframe` (streaming mel-chunk updates, 0.0 past drift)
      - Joint:  `encode_audiovisual` (shared top-6 global cross-attention over `[vis_kv, aud_kv]`)
      - Aux:    `pe_spatial_proj` (`1152 -> 1024`) for Meta PE-Spatial-L14-448 dual-teacher alignment
                and `audio_out_proj` (`1152 -> 1280`) matching Qwen3-Omni AuT / `AuT65HzBridge`.
    """

    def __init__(
        self,
        cfg: SMuTArchConfig | None = None,
        *,
        pe_spatial_dim: int = 1024,
        audio_out_dim: int = 1280,
        audio_patch_f: int = 16,
        audio_patch_t: int = 8,
    ) -> None:
        super().__init__()
        self.cfg = cfg or SMuTArchConfig()
        self.audio_patch_f = audio_patch_f
        self.audio_patch_t = audio_patch_t
        self.backbone = SMuTArchViT(self.cfg)
        self.vision_mod_embed = nn.Parameter(torch.zeros(1, 1, 1, self.cfg.d_model))
        self.audio_mod_embed = nn.Parameter(torch.zeros(1, 1, 1, self.cfg.d_model))
        if self.cfg.audio_stem_type == "convnext":
            self.audio_stem: nn.Module = ConvNeXtAudioStem2D(
                d_model=self.cfg.d_model,
                patch_f=audio_patch_f,
                patch_t=audio_patch_t,
                mid_dim=self.cfg.audio_stem_dim,
                num_blocks=self.cfg.audio_stem_blocks,
                kernel_size=self.cfg.audio_stem_kernel,
            )
        else:
            self.audio_stem = AudioMelPatchEmbed2D(d_model=self.cfg.d_model, patch_f=audio_patch_f, patch_t=audio_patch_t)
        self.video_delta: ConvNeXtVideoDeltaBlock | None = (
            ConvNeXtVideoDeltaBlock(
                d_model=self.cfg.d_model,
                bottleneck_dim=self.cfg.video_delta_dim,
                kernel_t=self.cfg.video_delta_kernel,
            )
            if self.cfg.use_video_delta
            else None
        )
        self.image_stem: ConvNeXtImagePatchStem2D | None = (
            ConvNeXtImagePatchStem2D(
                d_model=self.cfg.d_model,
                patch_size=self.cfg.patch_size,
                mid_dim=self.cfg.image_stem_dim,
                num_blocks=self.cfg.image_stem_blocks,
            )
            if self.cfg.use_convnext_image_stem
            else None
        )
        self.pe_spatial_proj = nn.Linear(self.cfg.d_model, pe_spatial_dim)
        self.audio_out_proj = nn.Linear(self.cfg.d_model, audio_out_dim)

    def embed_image_pixels(self, pixels: torch.Tensor) -> torch.Tensor:
        """v2.3 overlapping ConvNeXt image/UI patch stem: `[B, 3, H, W]` -> `[B, Hp, Wp, D]`."""
        if self.image_stem is None:
            raise RuntimeError("image_stem is disabled; set cfg.use_convnext_image_stem=True")
        return self.image_stem(pixels)

    def encode_vision_full(self, vis_patches: torch.Tensor, **kwargs: Any) -> SMuTArchOutput:
        return self.backbone.forward_full(vis_patches + self.vision_mod_embed.to(vis_patches.dtype), **kwargs)

    def encode_vision_pframe(self, vis_patches: torch.Tensor, prev_state: SMuTArchState, **kwargs: Any) -> SMuTArchOutput:
        return self.backbone.forward_pframe(vis_patches + self.vision_mod_embed.to(vis_patches.dtype), prev_state, **kwargs)

    def encode_video_step(
        self,
        vis_patches: torch.Tensor,
        *,
        prev_state: SMuTArchState | None = None,
        video_ring: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[SMuTArchOutput, torch.Tensor | None]:
        """v2.3 streaming video/CUA step with `(2+1)D` causal relative-delta temporal ConvNeXt."""
        x = vis_patches
        next_ring = video_ring
        if self.video_delta is not None:
            x, next_ring = self.video_delta.forward_step(x, video_ring)
        if prev_state is None:
            out = self.encode_vision_full(x, **kwargs)
        else:
            out = self.encode_vision_pframe(x, prev_state, **kwargs)
        return out, next_ring

    def encode_audio_full(self, mel: torch.Tensor, **kwargs: Any) -> tuple[torch.Tensor, SMuTArchOutput]:
        """Encode `[B, 128, T_mel]` log-mel -> `(audio_tokens_1280 [B, T_p, 1280], SMuTArchOutput)`."""
        grid = self.audio_stem(mel) + self.audio_mod_embed.to(mel.dtype)
        # Always disable cyclic window shifting on audio to prevent end-to-start wrap-around.
        kwargs.setdefault("disable_shift", True)
        out = self.backbone.forward_full(grid, **kwargs)
        B, Hf, Wt, D = grid.shape
        # Pool along frequency axis -> `[B, Wt, D]` -> project to AuT 1280-dim space
        time_toks = out.tokens.view(B, Hf, Wt, D).mean(dim=1)
        return self.audio_out_proj(time_toks), out

    def encode_audio_pframe(self, mel: torch.Tensor, prev_state: SMuTArchState, **kwargs: Any) -> tuple[torch.Tensor, SMuTArchOutput]:
        """Incremental streaming audio update: recomputes ONLY dirty time-frequency windows."""
        grid = self.audio_stem(mel) + self.audio_mod_embed.to(mel.dtype)
        kwargs.setdefault("disable_shift", True)
        out = self.backbone.forward_pframe(grid, prev_state, **kwargs)
        B, Hf, Wt, D = grid.shape
        time_toks = out.tokens.view(B, Hf, Wt, D).mean(dim=1)
        return self.audio_out_proj(time_toks), out

    def encode_audiovisual(
        self,
        vis_patches: torch.Tensor,
        mel: torch.Tensor,
    ) -> dict[str, Any]:
        """True unified Audio-Visual forward: shared 21L local + joint 6L global cross-attention."""
        v_in = vis_patches + self.vision_mod_embed.to(vis_patches.dtype)
        a_in = self.audio_stem(mel) + self.audio_mod_embed.to(mel.dtype)
        Bv, Hv, Wv, Dv = v_in.shape
        Ba, Ha, Wa, Da = a_in.shape

        vh = v_in
        ah = a_in
        for blk in self.backbone.local_blocks:
            vh = blk(vh)
            ah = blk(ah, disable_shift=True)

        kv_cache = CompressedTopKVCache(self.cfg)
        v_tok = vh.reshape(Bv, Hv * Wv, Dv)
        a_tok = ah.reshape(Ba, Ha * Wa, Da)
        joint_tok = torch.cat([v_tok, a_tok], dim=1)  # [B, N_v + N_a, D]

        for g_blk in self.backbone.global_blocks:
            v_kv = CompressedTopKVCache.compress_tokens_c02_and_pool(
                joint_tok[:, : Hv * Wv, :].reshape(Bv, Hv, Wv, Dv),
                c02_keep_ratio=self.cfg.c02_keep_ratio,
                static_pool_stride=self.cfg.static_pool_stride,
            )
            a_kv = CompressedTopKVCache.compress_tokens_c02_and_pool(
                joint_tok[:, Hv * Wv :, :].reshape(Ba, Ha, Wa, Da),
                c02_keep_ratio=self.cfg.c02_keep_ratio,
                static_pool_stride=self.cfg.static_pool_stride,
            )
            joint_kv = torch.cat([v_kv, a_kv], dim=1)
            joint_tok, _ = g_blk(joint_tok, joint_kv, kv_cache=kv_cache, return_attn=False)

        joint_norm = self.backbone.final_norm(joint_tok)
        v_out = joint_norm[:, : Hv * Wv, :]
        a_out = joint_norm[:, Hv * Wv :, :].view(Ba, Ha, Wa, Da).mean(dim=1)
        return {
            "vision_tokens": v_out,
            "audio_tokens": self.audio_out_proj(a_out),
            "kv_vram_bytes": kv_cache.vram_bytes(),
        }
