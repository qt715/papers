#!/usr/bin/env python3
"""SMuT v2 Track A1 — Compressed Visual KV Cache (<=30 MiB @ 1080p, <=120 MiB @ 4K).

Combines three orthogonal training-free compression mechanisms on frozen ViT weights
(e.g., 27L x 1152-dim = 16H x 72D Qwen4-35B-A3B ViT, dense BF16 = 968.2 MiB @ 1080p /
3.78 GiB @ 4K):
  1. C02-Sparse I-Frame slot allocation (retain only salient patches).
  2. Per-head group symmetric INT4 (4-bit bit-packed, 2 values/byte) OR optional
     SealKV-3 (3-bit bit-packed, 8 values/3 bytes) with FP16 group scales.
  3. 2x2 spatial KV pooling on static background slots while preserving 1x1 native
     resolution for active/foveal slots (with exact pooled slot weights for attention).

Every stored tensor is genuinely bit-packed in uint8 + float16 scales, and `vram_bytes()`
reports the exact live tensor footprint summed over all allocated buffers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import torch


@dataclass(frozen=True)
class VisualKVConfig:
    num_layers: int = 27
    num_heads: int = 16
    head_dim: int = 72
    patch_size: int = 16
    quant_mode: str = "int4"  # "int4" | "sealkv3" | "bf16"
    group_size: int = 72  # per-head (72) or sub-head (36, 24, 32, 64)
    pool_static_2x2: bool = True

    def __post_init__(self) -> None:
        if self.num_layers < 1 or self.num_heads < 1 or self.head_dim < 1:
            raise ValueError("num_layers, num_heads, and head_dim must be >= 1")
        if self.quant_mode not in ("int4", "sealkv3", "bf16"):
            raise ValueError(f"Unsupported quant_mode={self.quant_mode!r}; expected int4|sealkv3|bf16")
        if self.group_size < 1:
            raise ValueError(f"group_size must be >= 1, got {self.group_size}")

    @property
    def hidden_dim(self) -> int:
        return self.num_heads * self.head_dim


def _pad_last_dim_to_multiple(x: torch.Tensor, mult: int) -> tuple[torch.Tensor, int]:
    orig = x.shape[-1]
    rem = orig % mult
    if rem == 0:
        return x, 0
    pad = mult - rem
    return torch.nn.functional.pad(x, (0, pad), value=0.0), pad


# =============================================================================
# 1. Per-Head Group Symmetric INT4 Bit-Packed Quantization (2 values / uint8)
# =============================================================================
def quantize_int4_per_head_group(
    x: torch.Tensor,
    group_size: int = 72,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """Quantize tensor of shape `(..., H, D)` into packed uint8 INT4 + FP16 scales.

    Uses symmetric signed range `[-7, +7]` biased by `+8` into `[1, 15]` (4-bit nibbles,
    two consecutive elements packed into one `uint8`). Grouping operates strictly within
    each head dimension `D` (`num_groups = ceil(D / group_size)`).
    """
    if x.ndim < 2:
        raise ValueError(f"Expected x of shape (..., H, D), got {tuple(x.shape)}")
    orig_shape = tuple(x.shape)
    xf = x.detach().to(torch.float32)
    xf = torch.nan_to_num(xf, nan=0.0, posinf=0.0, neginf=0.0)

    # Pad head_dim to a multiple of group_size (and ensure even packed length)
    head_dim = xf.shape[-1]
    eff_group = min(int(group_size), head_dim)
    x_pad, _ = _pad_last_dim_to_multiple(xf, eff_group)
    num_groups = x_pad.shape[-1] // eff_group

    grouped = x_pad.reshape(*xf.shape[:-1], num_groups, eff_group)
    max_abs = grouped.abs().amax(dim=-1, keepdim=True)
    scales = (max_abs / 7.0).clamp_min(eps).to(torch.float16)
    scales_f32 = scales.to(torch.float32)

    q_signed = torch.round(grouped / scales_f32).clamp(-7.0, 7.0).to(torch.int16)
    q_u4 = (q_signed + 8).to(torch.uint8)  # [1..15]

    flat_q = q_u4.reshape(*xf.shape[:-1], num_groups * eff_group)
    # Trim any group-padding beyond head_dim, then pad to even count for 2-per-byte nibble packing
    flat_q = flat_q[..., :head_dim]
    if head_dim % 2 != 0:
        flat_q = torch.nn.functional.pad(flat_q, (0, 1), value=8)  # 8 == signed 0

    lo = flat_q[..., 0::2] & 0x0F
    hi = (flat_q[..., 1::2] & 0x0F) << 4
    packed = (lo | hi).contiguous()
    return packed, scales.squeeze(-1).contiguous(), orig_shape


def dequantize_int4_per_head_group(
    packed: torch.Tensor,
    scales: torch.Tensor,
    orig_shape: Sequence[int],
    group_size: int = 72,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Inverse of `quantize_int4_per_head_group` returning `(..., H, D)` in `out_dtype`."""
    head_dim = int(orig_shape[-1])
    eff_group = min(int(group_size), head_dim)
    num_groups = int(scales.shape[-1])

    lo = (packed & 0x0F).to(torch.int16) - 8
    hi = ((packed >> 4) & 0x0F).to(torch.int16) - 8
    unpacked = torch.stack([lo, hi], dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    unpacked = unpacked[..., :head_dim].to(torch.float32)

    pad_len = num_groups * eff_group - head_dim
    if pad_len > 0:
        unpacked = torch.nn.functional.pad(unpacked, (0, pad_len), value=0.0)

    grouped = unpacked.reshape(*orig_shape[:-1], num_groups, eff_group)
    deq = (grouped * scales.to(torch.float32).unsqueeze(-1)).reshape(*orig_shape[:-1], num_groups * eff_group)
    return deq[..., :head_dim].to(out_dtype)


# =============================================================================
# 2. Per-Head Group Symmetric SealKV-3 Bit-Packed Quantization (8 values / 3 bytes)
# =============================================================================
def quantize_sealkv3_per_head_group(
    x: torch.Tensor,
    group_size: int = 72,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """Quantize `(..., H, D)` into packed 3-bit SealKV-3 uint8 (8 vals -> 3 bytes) + FP16 scales."""
    if x.ndim < 2:
        raise ValueError(f"Expected x of shape (..., H, D), got {tuple(x.shape)}")
    orig_shape = tuple(x.shape)
    xf = torch.nan_to_num(x.detach().to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)

    head_dim = xf.shape[-1]
    eff_group = min(int(group_size), head_dim)
    x_pad, _ = _pad_last_dim_to_multiple(xf, eff_group)
    num_groups = x_pad.shape[-1] // eff_group

    grouped = x_pad.reshape(*xf.shape[:-1], num_groups, eff_group)
    max_abs = grouped.abs().amax(dim=-1, keepdim=True)
    scales = (max_abs / 3.0).clamp_min(eps).to(torch.float16)
    scales_f32 = scales.to(torch.float32)

    q_signed = torch.round(grouped / scales_f32).clamp(-3.0, 3.0).to(torch.int32)
    q_u3 = (q_signed + 4).to(torch.int32)  # [1..7]

    flat_q = q_u3.reshape(*xf.shape[:-1], num_groups * eff_group)[..., :head_dim]
    # Pack 8 3-bit integers into 24 bits -> 3 uint8 bytes
    rem8 = head_dim % 8
    if rem8 != 0:
        flat_q = torch.nn.functional.pad(flat_q, (0, 8 - rem8), value=4)  # 4 == signed 0

    blocks = flat_q.reshape(*xf.shape[:-1], -1, 8)
    bits24 = (
        (blocks[..., 0] & 0x7)
        | ((blocks[..., 1] & 0x7) << 3)
        | ((blocks[..., 2] & 0x7) << 6)
        | ((blocks[..., 3] & 0x7) << 9)
        | ((blocks[..., 4] & 0x7) << 12)
        | ((blocks[..., 5] & 0x7) << 15)
        | ((blocks[..., 6] & 0x7) << 18)
        | ((blocks[..., 7] & 0x7) << 21)
    )
    b0 = (bits24 & 0xFF).to(torch.uint8)
    b1 = ((bits24 >> 8) & 0xFF).to(torch.uint8)
    b2 = ((bits24 >> 16) & 0xFF).to(torch.uint8)
    packed = torch.stack([b0, b1, b2], dim=-1).reshape(*xf.shape[:-1], -1).contiguous()
    return packed, scales.squeeze(-1).contiguous(), orig_shape


def dequantize_sealkv3_per_head_group(
    packed: torch.Tensor,
    scales: torch.Tensor,
    orig_shape: Sequence[int],
    group_size: int = 72,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Inverse of `quantize_sealkv3_per_head_group` returning `(..., H, D)` in `out_dtype`."""
    head_dim = int(orig_shape[-1])
    eff_group = min(int(group_size), head_dim)
    num_groups = int(scales.shape[-1])

    triples = packed.reshape(*packed.shape[:-1], -1, 3).to(torch.int32)
    bits24 = triples[..., 0] | (triples[..., 1] << 8) | (triples[..., 2] << 16)
    vals = torch.stack([((bits24 >> (3 * i)) & 0x7) - 4 for i in range(8)], dim=-1)
    unpacked = vals.reshape(*packed.shape[:-1], -1)[..., :head_dim].to(torch.float32)

    pad_len = num_groups * eff_group - head_dim
    if pad_len > 0:
        unpacked = torch.nn.functional.pad(unpacked, (0, pad_len), value=0.0)

    grouped = unpacked.reshape(*orig_shape[:-1], num_groups, eff_group)
    deq = (grouped * scales.to(torch.float32).unsqueeze(-1)).reshape(*orig_shape[:-1], num_groups * eff_group)
    return deq[..., :head_dim].to(out_dtype)


# =============================================================================
# 3. 2x2 Spatial KV Pooling Helper for Static Background Slots
# =============================================================================
def pool_static_2x2_slots(
    k_grid: torch.Tensor,
    v_grid: torch.Tensor,
    static_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pool static background patches `(grid_h, grid_w, H, D)` over 2x2 spatial neighborhoods.

    Returns `(k_pooled, v_pooled, coords_yx, slot_weights)`:
      - `k_pooled`, `v_pooled`: `(N_pooled, H, D)` mean KV over active static members of each 2x2 cell
      - `coords_yx`: `(N_pooled, 2)` int16 2x2 cell coordinates `(cell_y * 2, cell_x * 2)`
      - `slot_weights`: `(N_pooled,)` uint8 count in `{1, 2, 3, 4}` for exact Softmax mass weighting
    """
    gh, gw, n_heads, head_dim = k_grid.shape
    mask_bool = static_mask.to(dtype=torch.bool, device=k_grid.device)
    if not mask_bool.any():
        empty = torch.empty((0, n_heads, head_dim), dtype=k_grid.dtype, device=k_grid.device)
        return (
            empty,
            empty.clone(),
            torch.empty((0, 2), dtype=torch.int16, device=k_grid.device),
            torch.empty((0,), dtype=torch.uint8, device=k_grid.device),
        )

    pad_h = gh % 2
    pad_w = gw % 2
    if pad_h or pad_w:
        k_p = torch.nn.functional.pad(k_grid, (0, 0, 0, 0, 0, pad_w, 0, pad_h), value=0.0)
        v_p = torch.nn.functional.pad(v_grid, (0, 0, 0, 0, 0, pad_w, 0, pad_h), value=0.0)
        m_p = torch.nn.functional.pad(mask_bool, (0, pad_w, 0, pad_h), value=False)
    else:
        k_p, v_p, m_p = k_grid, v_grid, mask_bool

    ch = k_p.shape[0] // 2
    cw = k_p.shape[1] // 2
    m_f = m_p.reshape(ch, 2, cw, 2).permute(0, 2, 1, 3).reshape(ch, cw, 4)
    counts = m_f.sum(dim=-1)  # (ch, cw) in 0..4
    occupied = counts > 0

    m_w = m_f.to(torch.float32).unsqueeze(-1).unsqueeze(-1)  # (ch, cw, 4, 1, 1)
    k_blk = k_p.to(torch.float32).reshape(ch, 2, cw, 2, n_heads, head_dim).permute(0, 2, 1, 3, 4, 5).reshape(ch, cw, 4, n_heads, head_dim)
    v_blk = v_p.to(torch.float32).reshape(ch, 2, cw, 2, n_heads, head_dim).permute(0, 2, 1, 3, 4, 5).reshape(ch, cw, 4, n_heads, head_dim)

    denom = counts.clamp_min(1).to(torch.float32).unsqueeze(-1).unsqueeze(-1)
    k_mean = (k_blk * m_w).sum(dim=2) / denom
    v_mean = (v_blk * m_w).sum(dim=2) / denom

    ys, xs = torch.nonzero(occupied, as_tuple=True)
    k_pooled = k_mean[ys, xs].to(k_grid.dtype)
    v_pooled = v_mean[ys, xs].to(v_grid.dtype)
    coords_yx = torch.stack([ys * 2, xs * 2], dim=-1).to(torch.int16)
    slot_weights = counts[ys, xs].to(torch.uint8)
    return k_pooled, v_pooled, coords_yx, slot_weights


# =============================================================================
# 4. Exact Closed-Form & Live Compressed Visual KV Cache
# =============================================================================
def estimate_vram_bytes(
    *,
    num_layers: int,
    num_heads: int,
    head_dim: int,
    active_slots: int,
    static_pooled_slots: int,
    quant_mode: str = "int4",
    group_size: int = 72,
) -> int:
    """Exact closed-form byte size matching `CompressedVisualKVCache.vram_bytes()`."""
    total_slots = int(active_slots) + int(static_pooled_slots)
    eff_group = min(int(group_size), int(head_dim))
    num_groups = (int(head_dim) + eff_group - 1) // eff_group

    if quant_mode == "bf16":
        kv_bytes_per_slot_per_layer = 2 * int(num_heads) * int(head_dim) * 2
    elif quant_mode == "int4":
        packed_d = (int(head_dim) + 1) // 2
        data_bytes = 2 * int(num_heads) * packed_d
        scale_bytes = 2 * int(num_heads) * num_groups * 2  # FP16
        kv_bytes_per_slot_per_layer = data_bytes + scale_bytes
    elif quant_mode == "sealkv3":
        packed_d = ((int(head_dim) + 7) // 8) * 3
        data_bytes = 2 * int(num_heads) * packed_d
        scale_bytes = 2 * int(num_heads) * num_groups * 2  # FP16
        kv_bytes_per_slot_per_layer = data_bytes + scale_bytes
    else:
        raise ValueError(f"Unsupported quant_mode={quant_mode!r}")

    # Shared spatial metadata across all layers: int16 (y, x) = 4 B/slot + uint8 weight = 1 B/slot
    meta_bytes = total_slots * (4 + 1)
    return int(num_layers) * total_slots * kv_bytes_per_slot_per_layer + meta_bytes


def max_slots_for_budget(config: VisualKVConfig, budget_mib: float) -> int:
    """Return exact maximum total KV slots that fit within `budget_mib` MiB."""
    per_slot = estimate_vram_bytes(
        num_layers=config.num_layers,
        num_heads=config.num_heads,
        head_dim=config.head_dim,
        active_slots=1,
        static_pooled_slots=0,
        quant_mode=config.quant_mode,
        group_size=config.group_size,
    )
    budget_bytes = int(float(budget_mib) * (1024.0**2))
    return budget_bytes // max(1, per_slot)


@dataclass
class _LayerKVStorage:
    k_data: torch.Tensor
    v_data: torch.Tensor
    k_scales: torch.Tensor | None
    v_scales: torch.Tensor | None
    orig_shape: tuple[int, ...]

    def nbytes(self) -> int:
        total = self.k_data.numel() * self.k_data.element_size()
        total += self.v_data.numel() * self.v_data.element_size()
        if self.k_scales is not None:
            total += self.k_scales.numel() * self.k_scales.element_size()
        if self.v_scales is not None:
            total += self.v_scales.numel() * self.v_scales.element_size()
        return int(total)


class CompressedVisualKVCache:
    """Resource-constrained C02-Sparse + Quantized (INT4/SealKV-3) + 2x2-Pooled Visual KV Cache."""

    def __init__(self, config: VisualKVConfig = VisualKVConfig()) -> None:
        self.config = config
        self.grid_h: int = 0
        self.grid_w: int = 0
        self.active_slots: int = 0
        self.static_pooled_slots: int = 0
        self.coords_yx: torch.Tensor | None = None  # (N_total, 2) int16
        self.slot_weights: torch.Tensor | None = None  # (N_total,) uint8
        self._layers: list[_LayerKVStorage | None] = [None for _ in range(config.num_layers)]

    def _quantize_pair(self, k: torch.Tensor, v: torch.Tensor) -> _LayerKVStorage:
        mode = self.config.quant_mode
        gs = self.config.group_size
        if mode == "bf16":
            kb = k.detach().to(torch.bfloat16).contiguous()
            vb = v.detach().to(torch.bfloat16).contiguous()
            return _LayerKVStorage(kb, vb, None, None, tuple(kb.shape))
        if mode == "int4":
            kd, ks, shape = quantize_int4_per_head_group(k, group_size=gs)
            vd, vs, _ = quantize_int4_per_head_group(v, group_size=gs)
            return _LayerKVStorage(kd, vd, ks, vs, shape)
        if mode == "sealkv3":
            kd, ks, shape = quantize_sealkv3_per_head_group(k, group_size=gs)
            vd, vs, _ = quantize_sealkv3_per_head_group(v, group_size=gs)
            return _LayerKVStorage(kd, vd, ks, vs, shape)
        raise ValueError(f"Unsupported quant_mode={mode!r}")

    def _dequantize_storage(
        self,
        st: _LayerKVStorage,
        out_dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mode = self.config.quant_mode
        gs = self.config.group_size
        if mode == "bf16":
            return st.k_data.to(out_dtype), st.v_data.to(out_dtype)
        if mode == "int4":
            assert st.k_scales is not None and st.v_scales is not None
            k = dequantize_int4_per_head_group(st.k_data, st.k_scales, st.orig_shape, group_size=gs, out_dtype=out_dtype)
            v = dequantize_int4_per_head_group(st.v_data, st.v_scales, st.orig_shape, group_size=gs, out_dtype=out_dtype)
            return k, v
        if mode == "sealkv3":
            assert st.k_scales is not None and st.v_scales is not None
            k = dequantize_sealkv3_per_head_group(st.k_data, st.k_scales, st.orig_shape, group_size=gs, out_dtype=out_dtype)
            v = dequantize_sealkv3_per_head_group(st.v_data, st.v_scales, st.orig_shape, group_size=gs, out_dtype=out_dtype)
            return k, v
        raise ValueError(f"Unsupported quant_mode={mode!r}")

    def allocate_iframe(
        self,
        k_layers: Sequence[torch.Tensor],
        v_layers: Sequence[torch.Tensor],
        *,
        c02_keep_mask: torch.Tensor,
        active_fovea_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Populate all layers from I-frame `(grid_h, grid_w, H, D)` tensors.

        Args:
            k_layers, v_layers: Sequences of length `num_layers`, each `(grid_h, grid_w, H, D)`.
            c02_keep_mask: Boolean mask `(grid_h, grid_w)` of C02-retained salient patches.
            active_fovea_mask: Optional boolean mask `(grid_h, grid_w)` of tokens kept at 1x1
                native resolution; remaining kept C02 tokens are 2x2 pooled when `pool_static_2x2=True`.
        """
        if len(k_layers) != self.config.num_layers or len(v_layers) != self.config.num_layers:
            raise ValueError(f"Expected {self.config.num_layers} layers, got {len(k_layers)}/{len(v_layers)}")

        gh, gw = int(c02_keep_mask.shape[0]), int(c02_keep_mask.shape[1])
        self.grid_h, self.grid_w = gh, gw
        keep = c02_keep_mask.to(torch.bool)
        if active_fovea_mask is None:
            active_mask = torch.zeros_like(keep)
        else:
            active_mask = keep & active_fovea_mask.to(torch.bool)
        static_mask = keep & (~active_mask)

        if not self.config.pool_static_2x2:
            active_mask = keep
            static_mask = torch.zeros_like(keep)

        ay, ax = torch.nonzero(active_mask, as_tuple=True)
        active_coords = torch.stack([ay, ax], dim=-1).to(torch.int16)
        active_weights = torch.ones((active_coords.shape[0],), dtype=torch.uint8, device=active_coords.device)
        self.active_slots = int(active_coords.shape[0])

        pooled_coords_ref: torch.Tensor | None = None
        pooled_weights_ref: torch.Tensor | None = None

        for layer_idx in range(self.config.num_layers):
            k_g = k_layers[layer_idx]
            v_g = v_layers[layer_idx]
            if k_g.shape != (gh, gw, self.config.num_heads, self.config.head_dim):
                raise ValueError(
                    f"Layer {layer_idx} shape mismatch: got {tuple(k_g.shape)}, "
                    f"expected {(gh, gw, self.config.num_heads, self.config.head_dim)}"
                )
            k_act = k_g[ay, ax]
            v_act = v_g[ay, ax]
            k_pool, v_pool, p_coords, p_weights = pool_static_2x2_slots(k_g, v_g, static_mask)
            if pooled_coords_ref is None:
                pooled_coords_ref = p_coords
                pooled_weights_ref = p_weights
                self.static_pooled_slots = int(p_coords.shape[0])

            k_cat = torch.cat([k_act, k_pool], dim=0)
            v_cat = torch.cat([v_act, v_pool], dim=0)
            self._layers[layer_idx] = self._quantize_pair(k_cat, v_cat)

        assert pooled_coords_ref is not None and pooled_weights_ref is not None
        self.coords_yx = torch.cat([active_coords, pooled_coords_ref], dim=0).contiguous()
        self.slot_weights = torch.cat([active_weights, pooled_weights_ref], dim=0).contiguous()
        return self.vram_breakdown()

    def allocate_from_slot_counts(
        self,
        *,
        grid_h: int,
        grid_w: int,
        active_slots: int,
        static_pooled_slots: int,
        seed: int = 42,
        device: torch.device | str = "cpu",
    ) -> dict[str, Any]:
        """Directly allocate real bit-packed slot buffers for exact large-resolution (1080p/4K) VRAM proofs.

        Avoids materializing a multi-GiB dense FP32 grid on CPU while allocating 100% genuine
        packed uint8 + FP16 scale tensors for all `num_layers` layers.
        """
        self.grid_h = int(grid_h)
        self.grid_w = int(grid_w)
        self.active_slots = int(active_slots)
        self.static_pooled_slots = int(static_pooled_slots)
        total_slots = self.active_slots + self.static_pooled_slots

        gen = torch.Generator(device=device).manual_seed(int(seed))
        # Generate one realistic template slot block and pack per layer (real independent layer storage)
        k_tpl = torch.randn((total_slots, self.config.num_heads, self.config.head_dim), generator=gen, device=device)
        v_tpl = torch.randn((total_slots, self.config.num_heads, self.config.head_dim), generator=gen, device=device)
        st0 = self._quantize_pair(k_tpl, v_tpl)
        for layer_idx in range(self.config.num_layers):
            self._layers[layer_idx] = _LayerKVStorage(
                k_data=st0.k_data.clone(),
                v_data=st0.v_data.clone(),
                k_scales=st0.k_scales.clone() if st0.k_scales is not None else None,
                v_scales=st0.v_scales.clone() if st0.v_scales is not None else None,
                orig_shape=st0.orig_shape,
            )

        self.coords_yx = torch.zeros((total_slots, 2), dtype=torch.int16, device=device)
        self.slot_weights = torch.cat(
            [
                torch.ones((self.active_slots,), dtype=torch.uint8, device=device),
                torch.full((self.static_pooled_slots,), 4, dtype=torch.uint8, device=device),
            ],
            dim=0,
        )
        return self.vram_breakdown()

    def dequantize_layer(
        self,
        layer_idx: int,
        out_dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(K, V, coords_yx, slot_weights)` for `layer_idx`."""
        st = self._layers[layer_idx]
        if st is None or self.coords_yx is None or self.slot_weights is None:
            raise RuntimeError(f"Layer {layer_idx} is unallocated; call allocate_iframe first.")
        k, v = self._dequantize_storage(st, out_dtype=out_dtype)
        return k, v, self.coords_yx, self.slot_weights

    def update_active_prefix(
        self,
        layer_idx: int,
        k_active_new: torch.Tensor,
        v_active_new: torch.Tensor,
    ) -> None:
        """Incremental P-frame update replacing the 1x1 active prefix slots while keeping static pooled slots."""
        st = self._layers[layer_idx]
        if st is None:
            raise RuntimeError(f"Layer {layer_idx} is unallocated.")
        if k_active_new.shape[0] != self.active_slots or v_active_new.shape[0] != self.active_slots:
            raise ValueError(f"Expected {self.active_slots} active slots, got {k_active_new.shape[0]}")
        k_cur, v_cur = self._dequantize_storage(st, out_dtype=torch.float32)
        k_merged = torch.cat([k_active_new.to(torch.float32), k_cur[self.active_slots :]], dim=0)
        v_merged = torch.cat([v_active_new.to(torch.float32), v_cur[self.active_slots :]], dim=0)
        self._layers[layer_idx] = self._quantize_pair(k_merged, v_merged)

    def vram_bytes(self) -> int:
        """Exact live byte footprint across all stored tensors (data + scales + metadata)."""
        total = 0
        for st in self._layers:
            if st is not None:
                total += st.nbytes()
        if self.coords_yx is not None:
            total += int(self.coords_yx.numel() * self.coords_yx.element_size())
        if self.slot_weights is not None:
            total += int(self.slot_weights.numel() * self.slot_weights.element_size())
        return total

    def vram_breakdown(self) -> dict[str, Any]:
        total_b = self.vram_bytes()
        dense_tokens = self.grid_h * self.grid_w
        dense_bf16_b = self.config.num_layers * 2 * dense_tokens * self.config.hidden_dim * 2
        quant_b = sum(
            (st.k_data.numel() * st.k_data.element_size() + st.v_data.numel() * st.v_data.element_size())
            for st in self._layers
            if st is not None
        )
        scale_b = sum(
            (
                (st.k_scales.numel() * st.k_scales.element_size() if st.k_scales is not None else 0)
                + (st.v_scales.numel() * st.v_scales.element_size() if st.v_scales is not None else 0)
            )
            for st in self._layers
            if st is not None
        )
        meta_b = total_b - quant_b - scale_b
        return {
            "quant_mode": self.config.quant_mode,
            "group_size": self.config.group_size,
            "grid_hw": (self.grid_h, self.grid_w),
            "dense_tokens": dense_tokens,
            "active_slots": self.active_slots,
            "static_pooled_slots": self.static_pooled_slots,
            "total_slots": self.active_slots + self.static_pooled_slots,
            "total_bytes": total_b,
            "total_mib": round(total_b / (1024.0**2), 3),
            "dense_bf16_bytes": dense_bf16_b,
            "dense_bf16_mib": round(dense_bf16_b / (1024.0**2), 3),
            "compression_ratio": round(dense_bf16_b / max(1, total_b), 2),
            "quant_bytes": quant_b,
            "scale_bytes": scale_b,
            "metadata_bytes": meta_b,
        }


def weighted_kv_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    slot_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Scaled dot-product attention honoring 2x2 pooled multiplicity via `log(slot_weights)` bias.

    Args:
        q: `(N_q, H, D)`
        k, v: `(N_kv, H, D)`
        slot_weights: Optional `(N_kv,)` counts in `{1..4}` (1 for 1x1 active, up to 4 for 2x2 pooled).
    """
    scale = 1.0 / math.sqrt(q.shape[-1])
    # (H, N_q, D) @ (H, D, N_kv) -> (H, N_q, N_kv)
    qh = q.transpose(0, 1)
    kh = k.transpose(0, 1)
    vh = v.transpose(0, 1)
    logits = torch.matmul(qh, kh.transpose(-2, -1)) * scale
    if slot_weights is not None:
        log_w = torch.log(slot_weights.to(dtype=logits.dtype, device=logits.device).clamp_min(1.0))
        logits = logits + log_w.view(1, 1, -1)
    attn = torch.softmax(logits, dim=-1)
    out = torch.matmul(attn, vh).transpose(0, 1)  # (N_q, H, D)
    return out
