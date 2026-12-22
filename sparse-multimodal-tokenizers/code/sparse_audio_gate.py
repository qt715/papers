#!/usr/bin/env python3
"""Event-Driven / Spectral-Flux Gated Sparse Audio Frame Selector (Campaign C03).

Operates on log-mel spectrograms aligned to AuT's 3x stride-2 Conv2D frontend
(8x temporal downsampling -> 12.5 Hz audio tokens). Keeps 100% native frame rate
on speech, percussive transients, and acoustic onsets (with a configurable
attack/release halo), while striding/pooling silent & stationary background spans
and preserving exact original frame timestamps `t` for sinusoidal pos-embed / RoPE.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class SparseAudioConfig:
    # Frame energy threshold above the clip's 10th-percentile noise floor (in log-mel units)
    energy_margin: float = 0.85
    # Spectral flux threshold (L2 norm of positive mel change between adjacent tokens)
    flux_threshold: float = 0.45
    # Attack/release halo (in post-conv 12.5 Hz tokens; ±2 tokens = ±160 ms)
    halo_frames: int = 2
    # Keep 1 anchor token every `bg_stride` frames during silent/stationary spans
    # so the encoder retains exact duration & background ambient context.
    bg_stride: int = 6


def compute_audio_keep_mask(
    mel_downsampled: np.ndarray,
    cfg: SparseAudioConfig = SparseAudioConfig(),
) -> Tuple[np.ndarray, dict]:
    """Compute boolean keep-mask `(T,)` over post-conv audio tokens.

    Args:
        mel_downsampled: float32 array of shape `(T, F)` (e.g. `F=128` log-mel bins
            averaged/strided to the post-conv token rate).

    Returns:
        keep_mask: bool array `(T,)` where True = keep at full native frame rate.
        stats: dict with keep_ratio and theoretical attention FLOPs speedup.
    """
    if mel_downsampled.ndim != 2:
        raise ValueError(f"Expected (T, F) mel array, got {mel_downsampled.shape}")

    t_len = mel_downsampled.shape[0]
    if t_len == 0:
        return np.zeros((0,), dtype=bool), {"total_tokens": 0, "kept_tokens": 0, "keep_ratio": 0.0, "attn_flop_speedup": 1.0}

    # 1. Per-frame sub-band peak energy (85th percentile across mel bins) relative to
    # clip noise floor (10th percentile across time). Unlike full-spectrum mean, top-15%
    # band energy catches narrowband speech formants, whistles, and UI clicks without
    # dilution across 128 mel bins.
    frame_energy = np.percentile(mel_downsampled, 85, axis=-1)
    noise_floor = float(np.percentile(frame_energy, 10))
    active_energy = (frame_energy - noise_floor) >= cfg.energy_margin

    # 2. Half-wave rectified spectral flux (catches sharp transients / onsets even at low volume)
    diff = np.diff(mel_downsampled, axis=0, prepend=mel_downsampled[:1])
    flux = np.sqrt(np.mean(np.maximum(0.0, diff) ** 2, axis=-1))
    active_flux = flux >= cfg.flux_threshold

    active = active_energy | active_flux

    # 3. Attack/release halo dilation (±halo_frames)
    keep = active.copy()
    if cfg.halo_frames > 0 and t_len > 1:
        r = cfg.halo_frames
        padded = np.pad(active, (r, r), mode="constant", constant_values=False)
        for offset in range(-r, r + 1):
            start = r + offset
            keep |= padded[start : start + t_len]

    # 4. Periodic background/silence anchors (preserves exact clip duration & ambient bed)
    if cfg.bg_stride > 0:
        keep[:: cfg.bg_stride] = True
    keep[0] = True
    keep[-1] = True

    kept = int(keep.sum())
    keep_ratio = kept / max(1, t_len)
    return keep, {
        "total_tokens": t_len,
        "kept_tokens": kept,
        "keep_ratio": round(keep_ratio, 4),
        "attn_flop_speedup": round(1.0 / max(1e-6, keep_ratio * keep_ratio), 2),
    }
