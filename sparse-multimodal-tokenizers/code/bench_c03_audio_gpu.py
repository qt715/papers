#!/usr/bin/env python3
"""Real-Weight A100 GPU A/B Benchmark for Campaign C03 (Event-Driven Sparse Audio).

Loads the real 32-layer Qwen4/Hua-35B `audio.safetensors` (`AuT` encoder, d=1280,
20 heads, 32 layers + proj1/proj2 -> 2048) and benchmarks Dense vs. Event-Driven
Spectral-Flux Sparse Audio across realistic multi-duration scenes (30s, 60s, 180s):
  - `sparse_dialogue`: conversational speech bursts (~35% duty cycle) + pauses
  - `game_sfx_ambient`: ambient room/wind bed + percussive footsteps/sword-clash transients (~25% duty cycle)
  - `dense_monologue`: continuous rapid speech (~75% duty cycle, worst-case parity check)
Measures real A100 GPU latency (CUDA events), speedup, active-event token recall,
and 2048-dim output embedding cosine similarity vs Dense on active event frames.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from sparse_audio_gate import SparseAudioConfig, compute_audio_keep_mask


def sinusoidal_pos_embed(positions: torch.Tensor, dim: int) -> torch.Tensor:
    """Exact Whisper/AuT sinusoidal positional encoding at arbitrary integer timestamps `positions`."""
    half = dim // 2
    log_timescale = math.log(10000.0) / max(1, half - 1)
    inv_timescales = torch.exp(-log_timescale * torch.arange(half, device=positions.device, dtype=torch.float32))
    scaled = positions.float().unsqueeze(1) * inv_timescales.unsqueeze(0)
    return torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1).to(torch.bfloat16)


class AuTRealEncoder(nn.Module):
    def __init__(self, weights: Dict[str, torch.Tensor], device: torch.device) -> None:
        super().__init__()
        self.dim = 1280
        self.heads = 20
        self.head_dim = 64

        # Count transformer layers dynamically
        layer_ids = sorted({int(k.split(".")[2]) for k in weights if k.startswith("aut.layers.")})
        self.depth = len(layer_ids)

        self.conv_out_w = weights["aut.conv_out.weight"].to(device=device, dtype=torch.bfloat16)
        self.layers = []
        for i in layer_ids:
            p = f"aut.layers.{i}."
            self.layers.append({
                "ln1_w": weights[p + "self_attn_layer_norm.weight"].to(device=device, dtype=torch.bfloat16),
                "ln1_b": weights[p + "self_attn_layer_norm.bias"].to(device=device, dtype=torch.bfloat16),
                "q_w": weights[p + "self_attn.q_proj.weight"].to(device=device, dtype=torch.bfloat16),
                "q_b": weights[p + "self_attn.q_proj.bias"].to(device=device, dtype=torch.bfloat16),
                "k_w": weights[p + "self_attn.k_proj.weight"].to(device=device, dtype=torch.bfloat16),
                "k_b": weights[p + "self_attn.k_proj.bias"].to(device=device, dtype=torch.bfloat16),
                "v_w": weights[p + "self_attn.v_proj.weight"].to(device=device, dtype=torch.bfloat16),
                "v_b": weights[p + "self_attn.v_proj.bias"].to(device=device, dtype=torch.bfloat16),
                "o_w": weights[p + "self_attn.out_proj.weight"].to(device=device, dtype=torch.bfloat16),
                "o_b": weights[p + "self_attn.out_proj.bias"].to(device=device, dtype=torch.bfloat16),
                "ln2_w": weights[p + "final_layer_norm.weight"].to(device=device, dtype=torch.bfloat16),
                "ln2_b": weights[p + "final_layer_norm.bias"].to(device=device, dtype=torch.bfloat16),
                "fc1_w": weights[p + "fc1.weight"].to(device=device, dtype=torch.bfloat16),
                "fc1_b": weights[p + "fc1.bias"].to(device=device, dtype=torch.bfloat16),
                "fc2_w": weights[p + "fc2.weight"].to(device=device, dtype=torch.bfloat16),
                "fc2_b": weights[p + "fc2.bias"].to(device=device, dtype=torch.bfloat16),
            })

        self.ln_post_w = weights["aut.ln_post.weight"].to(device=device, dtype=torch.bfloat16)
        self.ln_post_b = weights["aut.ln_post.bias"].to(device=device, dtype=torch.bfloat16)
        self.proj1_w = weights["aut.proj1.weight"].to(device=device, dtype=torch.bfloat16)
        self.proj1_b = weights["aut.proj1.bias"].to(device=device, dtype=torch.bfloat16)
        self.proj2_w = weights["aut.proj2.weight"].to(device=device, dtype=torch.bfloat16)
        self.proj2_b = weights["aut.proj2.bias"].to(device=device, dtype=torch.bfloat16)

    @torch.inference_mode()
    def forward_tokens(
        self,
        x_in: torch.Tensor,
        keep_mask: Optional[np.ndarray] = None,
    ) -> Tuple[torch.Tensor, np.ndarray]:
        """Run 32L AuT encoder + proj1/proj2 on `(T, 1280)` post-conv token sequence."""
        device = x_in.device
        t_len = x_in.shape[0]
        if keep_mask is not None:
            kept_idx_np = np.flatnonzero(keep_mask).astype(np.int64)
            kept_idx_t = torch.from_numpy(kept_idx_np).to(device=device)
            x = x_in.index_select(0, kept_idx_t)
            pos = sinusoidal_pos_embed(kept_idx_t, self.dim)
        else:
            kept_idx_np = np.arange(t_len, dtype=np.int64)
            x = x_in
            pos = sinusoidal_pos_embed(torch.arange(t_len, device=device), self.dim)

        x = x + pos
        n = x.shape[0]
        for b in self.layers:
            h = F.layer_norm(x, (self.dim,), b["ln1_w"], b["ln1_b"], eps=1e-5)
            q = F.linear(h, b["q_w"], b["q_b"]).view(n, self.heads, self.head_dim).transpose(0, 1).unsqueeze(0)
            k = F.linear(h, b["k_w"], b["k_b"]).view(n, self.heads, self.head_dim).transpose(0, 1).unsqueeze(0)
            v = F.linear(h, b["v_w"], b["v_b"]).view(n, self.heads, self.head_dim).transpose(0, 1).unsqueeze(0)
            attn = F.scaled_dot_product_attention(q, k, v).squeeze(0).transpose(0, 1).reshape(n, self.dim)
            x = x + F.linear(attn, b["o_w"], b["o_b"])
            h2 = F.layer_norm(x, (self.dim,), b["ln2_w"], b["ln2_b"], eps=1e-5)
            mlp = F.linear(F.gelu(F.linear(h2, b["fc1_w"], b["fc1_b"])), b["fc2_w"], b["fc2_b"])
            x = x + mlp

        x = F.layer_norm(x, (self.dim,), self.ln_post_w, self.ln_post_b, eps=1e-5)
        x = F.gelu(F.linear(x, self.proj1_w, self.proj1_b))
        out = F.linear(x, self.proj2_w, self.proj2_b)
        return out, kept_idx_np


def synthesize_audio_scene(
    duration_s: int, duty_cycle: float, n_events: int, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate realistic `(T, 128)` post-conv log-mel spectrogram + ground-truth event mask `(T,)`."""
    rng = np.random.default_rng(seed)
    t_len = int(round(duration_s * 12.5))  # 12.5 Hz AuT token rate
    # Stationary quiet noise floor around -4.0 ± 0.12
    mel = rng.normal(-4.0, 0.12, size=(t_len, 128)).astype(np.float32)
    gt_event = np.zeros((t_len,), dtype=bool)

    total_active = int(t_len * duty_cycle)
    per_event = max(4, total_active // max(1, n_events))
    starts = np.linspace(int(t_len * 0.04), int(t_len * 0.90), n_events, dtype=int)
    for idx, st in enumerate(starts):
        end = min(t_len, st + per_event)
        gt_event[st:end] = True
        # Speech/SFX harmonic formants + transient onset spike
        f0 = 10 + (idx * 17) % 60
        mel[st:end, f0 : f0 + 28] += rng.uniform(1.8, 3.6, size=(end - st, 28)).astype(np.float32)
        mel[st : min(t_len, st + 2), :] += 1.4  # broadband percussive onset
    return mel, gt_event


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-weights", required=True)
    ap.add_argument("--out-json", default="/content/c03/c03_a100_audio.json")
    args = ap.parse_args()

    device = torch.device("cuda:0")
    print(f"[c03-gpu] Loading real AuT audio weights from {args.audio_weights}...", flush=True)
    weights = load_file(args.audio_weights, device="cpu")
    model = AuTRealEncoder(weights, device=device)
    del weights
    torch.cuda.synchronize()
    print(f"[c03-gpu] Loaded {model.depth}L AuT encoder on {torch.cuda.get_device_name(0)} (alloc={torch.cuda.memory_allocated()/1e6:.1f} MB)", flush=True)

    # Fixed linear projection from 128-bin mel -> 1280-dim AuT token space (deterministic proxy for conv frontend)
    torch.manual_seed(42)
    mel_proj = (torch.randn(128, 1280, device=device, dtype=torch.bfloat16) / math.sqrt(128.0))

    scenes = [
        ("game_sfx_30s", 30, 0.25, 6, 101),
        ("dialogue_60s", 60, 0.35, 10, 102),
        ("meeting_180s", 180, 0.30, 24, 103),
        ("monologue_120s", 120, 0.72, 12, 104),
        ("long_stream_300s", 300, 0.28, 36, 105),
    ]
    arms = [
        ("dense", None),
        ("sparse_c03_default", SparseAudioConfig(energy_margin=0.85, flux_threshold=0.45, halo_frames=2, bg_stride=6)),
        ("sparse_c03_tight", SparseAudioConfig(energy_margin=1.10, flux_threshold=0.60, halo_frames=1, bg_stride=10)),
    ]

    # Warmup
    w_mel, _ = synthesize_audio_scene(30, 0.3, 4, 1)
    w_x = torch.from_numpy(w_mel).to(device=device, dtype=torch.bfloat16) @ mel_proj
    _ = model.forward_tokens(w_x)
    torch.cuda.synchronize()

    results = {"gpu": torch.cuda.get_device_name(0), "depth": model.depth, "scenes": {}}
    print(f"\n{'Scene':<18} {'Arm':<20} {'Tokens':>8} {'GPU ms':>8} {'Speedup':>8} {'EvtRec':>7} {'EvtCos':>8}")
    for sname, dur, duty, nev, seed in scenes:
        mel, gt_event = synthesize_audio_scene(dur, duty, nev, seed)
        x_in = torch.from_numpy(mel).to(device=device, dtype=torch.bfloat16) @ mel_proj
        results["scenes"][sname] = {}
        dense_out = None
        dense_ms = 0.0

        for aname, cfg in arms:
            t0 = time.perf_counter()
            if cfg is not None:
                mask, stats = compute_audio_keep_mask(mel, cfg)
            else:
                mask, stats = None, {"kept_tokens": mel.shape[0], "keep_ratio": 1.0}
            mask_ms = (time.perf_counter() - t0) * 1000.0

            ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
            ev0.record()
            out, kept_idx = model.forward_tokens(x_in, keep_mask=mask)
            ev1.record()
            torch.cuda.synchronize()
            gpu_ms = ev0.elapsed_time(ev1)

            if aname == "dense":
                dense_out = out.float()
                dense_ms = gpu_ms
                evt_rec = 1.0
                evt_cos = 1.0
            else:
                kept_set = np.zeros(mel.shape[0], dtype=bool)
                kept_set[kept_idx] = True
                evt_rec = float((kept_set & gt_event).sum() / max(1, gt_event.sum()))
                # Cosine similarity on all kept ground-truth event frames
                ev_positions = np.flatnonzero(gt_event & kept_set)
                pos_in_sparse = np.searchsorted(kept_idx, ev_positions)
                s_ev = out.float()[torch.from_numpy(pos_in_sparse).to(device)]
                d_ev = dense_out[torch.from_numpy(ev_positions).to(device)]
                evt_cos = F.cosine_similarity(s_ev, d_ev, dim=-1).mean().item()

            sp = dense_ms / max(1e-6, gpu_ms + mask_ms)
            results["scenes"][sname][aname] = {
                "kept_tokens": int(stats["kept_tokens"]),
                "keep_ratio": float(stats["keep_ratio"]),
                "gpu_ms": round(gpu_ms, 2),
                "mask_ms": round(mask_ms, 2),
                "speedup": round(sp, 2),
                "event_recall": round(evt_rec, 4),
                "event_cos": round(evt_cos, 4),
            }
            print(f"{sname:<18} {aname:<20} {stats['kept_tokens']:>8} {gpu_ms:>8.2f} {sp:>7.2f}x {evt_rec*100:>6.1f}% {evt_cos:>8.4f}")

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
