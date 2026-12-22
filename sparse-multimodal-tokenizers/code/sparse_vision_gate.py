#!/usr/bin/env python3
"""Saliency-Gated Sparse Vision Patch Selector for Qwen4-35B-A3B ViT.

Aligned to Qwen4's native `16x16` patch + `2x2` PatchMerger (`32x32` px merged
visual tokens) and explicit 2D axial RoPE `(h, w)` coordinates.

Hypothesis c02-t006:
- Contiguous split-channel uint8 pooling:
  * Green (luma-dominant) channel at stride-2 (16x16 samples/tile, contiguous 2 MB)
    catches 2px UI text & borders in ~5 ms on 4K CPU.
  * Red & Blue channels at stride-4 (8x8 samples/tile, contiguous 0.5 MB each)
    catch pure-red/pure-blue icons on gray backgrounds in ~2 ms.
- 1D Horizontal Menu/Button Gap Bridging (`max_h_gap=5`) + `max_v_gap=1` +
  1-tile horizontal-only margin pad (`±1` col, zero vertical bloat) so every
  UI text/button bbox retains 100% of its overlapping tokens.
- Global layout anchors at `anchor_stride=6`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class SparseVisionConfig:
    super_patch: int = 32  # 16px patch * 2x2 Qwen4 PatchMerger
    range_threshold: int = 12
    max_h_gap: int = 5
    max_v_gap: int = 1
    h_pad: int = 1  # ±1 tile horizontal padding (zero vertical bloat)
    anchor_stride: int = 6


def _channel_tile_range(ch: np.ndarray, gh: int, gw: int, sub_sp: int) -> np.ndarray:
    """Fast contiguous uint8 per-tile (max - min) for a single 2D channel."""
    need_h = gh * sub_sp - ch.shape[0]
    need_w = gw * sub_sp - ch.shape[1]
    if need_h > 0 or need_w > 0:
        ch = np.pad(ch, ((0, max(0, need_h)), (0, max(0, need_w))), mode="edge")
    else:
        ch = np.ascontiguousarray(ch)
    ch = ch[: gh * sub_sp, : gw * sub_sp]
    tiles = ch.reshape(gh, sub_sp, gw, sub_sp)
    return tiles.max(axis=3).max(axis=1) - tiles.min(axis=3).min(axis=1)


def _bridge_1d_gaps(mask: np.ndarray, max_gap: int, axis: int) -> np.ndarray:
    """Fill False runs of length <= `max_gap` that are bounded by True on both sides."""
    if max_gap <= 0:
        return mask
    m = mask if axis == 1 else mask.T
    rows, cols = m.shape
    left_ok = np.zeros((rows, cols), dtype=bool)
    right_ok = np.zeros((rows, cols), dtype=bool)
    for d in range(1, max_gap + 1):
        left_ok[:, d:] |= m[:, :-d]
        right_ok[:, :-d] |= m[:, d:]
    out = m | (left_ok & right_ok)
    return out if axis == 1 else out.T


def compute_superpatch_mask(
    rgb: np.ndarray,
    cfg: SparseVisionConfig = SparseVisionConfig(),
) -> Tuple[np.ndarray, dict]:
    """Compute boolean keep-mask of shape `(grid_h, grid_w)` over `32x32` super-patches."""
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError(f"Expected (H, W, 3) RGB array, got {rgb.shape}")

    h, w = rgb.shape[:2]
    sp = cfg.super_patch
    gh = (h + sp - 1) // sp
    gw = (w + sp - 1) // sp

    # Contiguous luma-dominant green at stride-2 + R/B chroma at stride-4
    r_g = _channel_tile_range(rgb[::2, ::2, 1], gh, gw, sp // 2)
    r_r = _channel_tile_range(rgb[::4, ::4, 0], gh, gw, sp // 4)
    r_b = _channel_tile_range(rgb[::4, ::4, 2], gh, gw, sp // 4)
    tile_range = np.maximum(r_g, np.maximum(r_r, r_b))

    keep = tile_range >= cfg.range_threshold

    # Horizontal menu/button gap bridging + 1-tile vertical interior closing
    keep = _bridge_1d_gaps(keep, cfg.max_h_gap, axis=1)
    keep = _bridge_1d_gaps(keep, cfg.max_v_gap, axis=0)

    # Horizontal-only ±1 tile margin pad (protects bbox edges without vertical bloat)
    if cfg.h_pad > 0:
        padded = np.pad(keep, ((0, 0), (1, 1)), mode="constant", constant_values=False)
        keep = padded[:, :-2] | padded[:, 1:-1] | padded[:, 2:]

    # Sparse global layout anchors
    if cfg.anchor_stride > 0:
        keep[:: cfg.anchor_stride, :: cfg.anchor_stride] = True
        keep[0, -1] = True
        keep[-1, 0] = True
        keep[-1, -1] = True

    total = int(gh * gw)
    kept = int(keep.sum())
    keep_ratio = kept / max(1, total)
    attn_speedup = 1.0 / max(1e-6, keep_ratio * keep_ratio)

    return keep, {
        "grid_h": gh,
        "grid_w": gw,
        "total_tokens": total,
        "kept_tokens": kept,
        "keep_ratio": round(keep_ratio, 4),
        "vit_attn_flop_speedup": round(attn_speedup, 2),
    }


def extract_kept_2d_coords(keep_mask: np.ndarray) -> np.ndarray:
    """Return `(N_kept, 2)` int32 array of exact `(row, col)` coordinates for 2D axial RoPE."""
    ys, xs = np.nonzero(keep_mask)
    return np.stack([ys, xs], axis=-1).astype(np.int32)
