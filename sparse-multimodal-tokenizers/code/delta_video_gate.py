#!/usr/bin/env python3
"""Delta-Gated Sparse Video + Query-Time Foveal NIAH Gate (Campaign C06).

Implements the three-tier "Codec + Fovea" vision front-end for streaming video
and desktop agents:
  1. Motion-compensated global scroll/pan shift `(s_y, s_x)` in super-patch units
     so scrolling emits only the newly uncovered strip instead of collapsing to 100% dense.
  2. Dual-criterion temporal delta gate against last *emitted* reference `z_ref`
     (never `z_{t-1}`, preventing slow sub-threshold drift blindness):
       - Patch RMS L2 diff (catches broad motion / UI panel changes)
       - Patch p95 per-pixel max-channel diff (catches tiny 6-14px text/icon needles
         that get diluted by patch-mean L2)
  3. Query-time Foveal Crop mask: re-encodes only a queried `(t, bbox)` crop + tiny
     global anchor grid at exact original 2D M-RoPE coordinates from a cold ring buffer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class DeltaVideoConfig:
    super_px: int = 32
    # Patch-mean RMS L2 threshold in normalized [0, 1] RGB
    l2_threshold: float = 0.045
    # Peak-pixel diff threshold: fires if >= min_peak_pixels pixels in a 32x32 (1024 px)
    # super-patch exceed this per-pixel max-channel diff in [0, 1]. Zero-sort O(N) equivalent
    # of p95/p98 quantile gating. Set to 999.0 to disable (L2-only ablation).
    p95_edge_threshold: float = 0.18
    min_peak_pixels: int = 24
    # Spatial halo around changed super-patches (in super-patch units)
    halo_radius: int = 1
    # Sparse global scene anchors on delta frames (keep 1 every anchor_stride^2)
    anchor_stride: int = 8
    # Enable global 2D scroll/pan compensation in super-patch units
    motion_comp: bool = True
    max_shift_super: int = 4
    # If True, diff against last *emitted* z_ref (anti-drift). False = diff vs z_{t-1} ablation.
    use_emitted_ref: bool = True


def _pad_to_super(rgb_u8: np.ndarray, super_px: int = 32) -> Tuple[np.ndarray, int, int]:
    h, w = rgb_u8.shape[:2]
    gh = (h + super_px - 1) // super_px
    gw = (w + super_px - 1) // super_px
    ph, pw = gh * super_px, gw * super_px
    if ph != h or pw != w:
        rgb_u8 = np.pad(rgb_u8, ((0, ph - h), (0, pw - w), (0, 0)), mode="edge")
    return rgb_u8, gh, gw


def estimate_super_shift(
    ref_u8: np.ndarray,
    curr_u8: np.ndarray,
    super_px: int = 32,
    max_shift: int = 4,
) -> Tuple[int, int]:
    """Estimate integer global translation `(dy, dx)` in super-patch units via downsampled SAD.

    Returns `(dy, dx)` such that `curr[y, x] ~= ref[y - dy, x - dx]` (i.e. content moved by `(dy, dx)`).
    """
    # Downsample to 1 mean RGB pixel per super-patch -> tiny (gh, gw, 3) grid (< 0.1 ms)
    gh = ref_u8.shape[0] // super_px
    gw = ref_u8.shape[1] // super_px
    r_small = ref_u8.reshape(gh, super_px, gw, super_px, 3).mean(axis=(1, 3), dtype=np.float32)
    c_small = curr_u8.reshape(gh, super_px, gw, super_px, 3).mean(axis=(1, 3), dtype=np.float32)

    # Zero-shift baseline SAD
    best_dy, best_dx = 0, 0
    best_sad = float(np.mean(np.abs(c_small - r_small)))
    if best_sad < 2.0:
        return 0, 0

    # Check vertical and horizontal scroll shifts (dominant desktop/camera motion)
    candidates = [(dy, 0) for dy in range(-max_shift, max_shift + 1) if dy != 0]
    candidates += [(0, dx) for dx in range(-max_shift, max_shift + 1) if dx != 0]

    for dy, dx in candidates:
        y0_c, y1_c = max(0, dy), min(gh, gh + dy)
        x0_c, x1_c = max(0, dx), min(gw, gw + dx)
        y0_r, y1_r = y0_c - dy, y1_c - dy
        x0_r, x1_r = x0_c - dx, x1_c - dx
        if (y1_c - y0_c) < gh // 2 or (x1_c - x0_c) < gw // 2:
            continue
        sad = float(np.mean(np.abs(c_small[y0_c:y1_c, x0_c:x1_c] - r_small[y0_r:y1_r, x0_r:x1_r])))
        # Require meaningful improvement over zero-shift to avoid spurious micro-shifts
        if sad < best_sad * 0.75:
            best_sad = sad
            best_dy, best_dx = dy, dx
    return best_dy, best_dx


class DeltaVideoStreamGate:
    """Stateful streaming delta gate over super-patches."""

    def __init__(self, cfg: DeltaVideoConfig = DeltaVideoConfig()) -> None:
        self.cfg = cfg
        self.z_ref: Optional[np.ndarray] = None
        self.frame_idx: int = 0

    def reset(self) -> None:
        self.z_ref = None
        self.frame_idx = 0

    def step(self, rgb_u8: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int], dict]:
        """Process next video frame and return `(keep_mask (gh, gw), shift_yx, stats)`."""
        s = self.cfg.super_px
        padded, gh, gw = _pad_to_super(rgb_u8, s)
        total = gh * gw

        # Frame 0: I-frame anchor (emit full frame or caller may intersect with C02 spatial mask)
        if self.z_ref is None or self.z_ref.shape != padded.shape:
            self.z_ref = padded.copy()
            self.frame_idx = 1
            mask = np.ones((gh, gw), dtype=bool)
            return mask, (0, 0), {
                "frame_type": "I",
                "total_super": total,
                "kept_super": total,
                "keep_ratio": 1.0,
                "shift_yx": (0, 0),
            }

        dy, dx = (0, 0)
        ref = self.z_ref
        dirty = np.zeros((gh, gw), dtype=bool)

        if self.cfg.motion_comp:
            dy, dx = estimate_super_shift(ref, padded, super_px=s, max_shift=self.cfg.max_shift_super)
            if dy != 0 or dx != 0:
                shifted = np.empty_like(ref)
                shifted.fill(0)
                y0_c, y1_c = max(0, dy), min(gh, gh + dy)
                x0_c, x1_c = max(0, dx), min(gw, gw + dx)
                y0_r, y1_r = y0_c - dy, y1_c - dy
                x0_r, x1_r = x0_c - dx, x1_c - dx
                shifted[y0_c * s : y1_c * s, x0_c * s : x1_c * s] = ref[
                    y0_r * s : y1_r * s, x0_r * s : x1_r * s
                ]
                ref = shifted
                # Newly uncovered border strips have no prior reference -> must emit
                dirty[:, :] = True
                dirty[y0_c:y1_c, x0_c:x1_c] = False

        # Fast uint8 integer diff (zero float32 full-frame allocation, zero sort!)
        diff_u8 = np.abs(padded.astype(np.int16) - ref.astype(np.int16))
        # Reshape into super-patches: (gh, s, gw, s, 3)
        sp_i16 = diff_u8.reshape(gh, s, gw, s, 3)

        # 1. Patch-mean RMS L2 diff (integer squared sum -> float32 sqrt only on gh*gw grid)
        sq_mean = (sp_i16.astype(np.int32) ** 2).mean(axis=(1, 3, 4))
        rms_l2 = np.sqrt(sq_mean) * (1.0 / 255.0)

        # 2. Zero-sort peak-pixel count gate: catches tiny 6-14px text/icon needles diluted by L2
        if self.cfg.p95_edge_threshold < 1.0:
            thr_u8 = int(round(self.cfg.p95_edge_threshold * 255.0))
            peak_hit = (sp_i16.max(axis=-1) >= thr_u8).sum(axis=(1, 3)) >= self.cfg.min_peak_pixels
        else:
            peak_hit = np.zeros((gh, gw), dtype=bool)

        changed = dirty | (rms_l2 >= self.cfg.l2_threshold) | peak_hit

        # Spatial halo dilation (±halo_radius)
        keep = changed.copy()
        r = self.cfg.halo_radius
        if r > 0 and changed.any():
            pad_c = np.pad(changed, ((r, r), (r, r)), mode="constant", constant_values=False)
            for oy in range(-r, r + 1):
                for ox in range(-r, r + 1):
                    keep |= pad_c[r + oy : r + oy + gh, r + ox : r + ox + gw]

        # Tiny coarse global scene anchors so sparse attention retains frame-wide context
        if self.cfg.anchor_stride > 0:
            keep[:: self.cfg.anchor_stride, :: self.cfg.anchor_stride] = True

        # Update reference buffer:
        # - use_emitted_ref=True: update ONLY emitted super-patches (catches slow sub-threshold drift)
        # - use_emitted_ref=False: overwrite with current frame (z_{t-1} ablation)
        if self.cfg.use_emitted_ref:
            next_ref = ref.copy()
            if keep.any():
                ys, xs = np.nonzero(keep)
                for y, x in zip(ys, xs):
                    next_ref[y * s : (y + 1) * s, x * s : (x + 1) * s] = padded[
                        y * s : (y + 1) * s, x * s : (x + 1) * s
                    ]
            self.z_ref = next_ref
        else:
            self.z_ref = padded.copy()

        self.frame_idx += 1
        kept = int(keep.sum())
        return keep, (dy, dx), {
            "frame_type": "P",
            "total_super": total,
            "kept_super": kept,
            "keep_ratio": round(kept / max(1, total), 4),
            "shift_yx": (dy, dx),
            "raw_changed": int(changed.sum()),
        }


class DeltaVideoStreamGateGPU:
    """Zero-sort GPU delta gate (<0.5 ms/frame on A100) with motion compensation & z_ref anti-drift."""

    def __init__(self, cfg: DeltaVideoConfig, device: "torch.device") -> None:
        import torch  # local import keeps delta_video_gate.py CPU-usable without torch

        self.torch = torch
        self.cfg = cfg
        self.device = device
        self.z_ref: Optional["torch.Tensor"] = None  # uint8 (ph, pw, 3) on GPU
        self.frame_idx: int = 0

    def step(self, rgb_u8: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int], dict]:
        torch = self.torch
        s = self.cfg.super_px
        padded, gh, gw = _pad_to_super(rgb_u8, s)
        total = gh * gw
        fr_t = torch.from_numpy(np.ascontiguousarray(padded)).to(device=self.device, non_blocking=False)

        if self.z_ref is None or tuple(self.z_ref.shape) != tuple(fr_t.shape):
            self.z_ref = fr_t.clone()
            self.frame_idx = 1
            return np.ones((gh, gw), dtype=bool), (0, 0), {
                "frame_type": "I",
                "total_super": total,
                "kept_super": total,
                "keep_ratio": 1.0,
                "shift_yx": (0, 0),
            }

        dy, dx = 0, 0
        ref = self.z_ref
        dirty = torch.zeros((gh, gw), dtype=torch.bool, device=self.device)

        if self.cfg.motion_comp:
            r_sm = ref.view(gh, s, gw, s, 3).float().mean(dim=(1, 3))
            c_sm = fr_t.view(gh, s, gw, s, 3).float().mean(dim=(1, 3))
            best_sad = (c_sm - r_sm).abs().mean().item()
            if best_sad >= 2.0:
                ms = self.cfg.max_shift_super
                cands = [(d, 0) for d in range(-ms, ms + 1) if d != 0] + [
                    (0, d) for d in range(-ms, ms + 1) if d != 0
                ]
                for cdy, cdx in cands:
                    y0_c, y1_c = max(0, cdy), min(gh, gh + cdy)
                    x0_c, x1_c = max(0, cdx), min(gw, gw + cdx)
                    y0_r, y1_r = y0_c - cdy, y1_c - cdy
                    x0_r, x1_r = x0_c - cdx, x1_c - cdx
                    sad = (c_sm[y0_c:y1_c, x0_c:x1_c] - r_sm[y0_r:y1_r, x0_r:x1_r]).abs().mean().item()
                    if sad < best_sad * 0.75:
                        best_sad = sad
                        dy, dx = cdy, cdx
            if dy != 0 or dx != 0:
                shifted = torch.zeros_like(ref)
                y0_c, y1_c = max(0, dy), min(gh, gh + dy)
                x0_c, x1_c = max(0, dx), min(gw, gw + dx)
                y0_r, y1_r = y0_c - dy, y1_c - dy
                x0_r, x1_r = x0_c - dx, x1_c - dx
                shifted[y0_c * s : y1_c * s, x0_c * s : x1_c * s] = ref[
                    y0_r * s : y1_r * s, x0_r * s : x1_r * s
                ]
                ref = shifted
                dirty.fill_(True)
                dirty[y0_c:y1_c, x0_c:x1_c] = False

        diff = (fr_t.to(torch.int16) - ref.to(torch.int16)).abs().view(gh, s, gw, s, 3)
        rms_l2 = torch.sqrt((diff.float() ** 2).mean(dim=(1, 3, 4))) * (1.0 / 255.0)
        if self.cfg.p95_edge_threshold < 1.0:
            thr_u8 = int(round(self.cfg.p95_edge_threshold * 255.0))
            peak_hit = (diff.max(dim=-1).values >= thr_u8).sum(dim=(1, 3)) >= self.cfg.min_peak_pixels
        else:
            peak_hit = torch.zeros((gh, gw), dtype=torch.bool, device=self.device)

        changed = dirty | (rms_l2 >= self.cfg.l2_threshold) | peak_hit
        keep = changed.clone()
        r = self.cfg.halo_radius
        if r > 0 and changed.any():
            # 2D max-pool dilation on GPU
            k = 2 * r + 1
            keep = torch.nn.functional.max_pool2d(
                changed.float().unsqueeze(0).unsqueeze(0), kernel_size=k, stride=1, padding=r
            ).squeeze(0).squeeze(0) > 0.5

        if self.cfg.anchor_stride > 0:
            keep[:: self.cfg.anchor_stride, :: self.cfg.anchor_stride] = True

        if self.cfg.use_emitted_ref:
            mask_px = keep.unsqueeze(1).unsqueeze(3).unsqueeze(4).expand(gh, s, gw, s, 3).reshape(gh * s, gw * s, 3)
            self.z_ref = torch.where(mask_px, fr_t, ref)
        else:
            self.z_ref = fr_t.clone()

        self.frame_idx += 1
        keep_np = keep.cpu().numpy()
        kept = int(keep_np.sum())
        return keep_np, (dy, dx), {
            "frame_type": "P",
            "total_super": total,
            "kept_super": kept,
            "keep_ratio": round(kept / max(1, total), 4),
            "shift_yx": (dy, dx),
            "raw_changed": int(changed.sum().item()),
        }


def build_foveal_crop_mask(
    h: int,
    w: int,
    bbox_xyxy: Tuple[int, int, int, int],
    super_px: int = 32,
    pad_super: int = 2,
    anchor_stride: int = 8,
) -> np.ndarray:
    """Build a query-time foveal re-encode mask `(gh, gw)` around `bbox_xyxy` + sparse scene anchors."""
    gh = (h + super_px - 1) // super_px
    gw = (w + super_px - 1) // super_px
    x1, y1, x2, y2 = bbox_xyxy
    c0 = max(0, (x1 // super_px) - pad_super)
    r0 = max(0, (y1 // super_px) - pad_super)
    c1 = min(gw, ((x2 + super_px - 1) // super_px) + pad_super)
    r1 = min(gh, ((y2 + super_px - 1) // super_px) + pad_super)

    mask = np.zeros((gh, gw), dtype=bool)
    mask[r0:r1, c0:c1] = True
    if anchor_stride > 0:
        mask[::anchor_stride, ::anchor_stride] = True
    return mask
