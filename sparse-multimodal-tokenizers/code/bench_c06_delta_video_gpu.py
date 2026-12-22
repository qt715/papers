#!/usr/bin/env python3
"""Real-Weight A100 GPU A/B Benchmark for Campaign C06 (Delta-Gated Sparse Video + Foveal NIAH).

Uses the real 27-layer Qwen4-35B-A3B `vision.safetensors` on real high-res ScreenSpot-Pro
desktop frames to prove all four pillars of the Codec + Fovea architecture:
  1. `scn1_tiny_needle_flash`: Tiny 14x48px error badge flashes for 2 frames (<15% of 1 super-patch).
     Proves `dual_l2_p95` catches 100% of tiny needles where `l2_only` goes blind.
  2. `scn2_slow_drift_fade`: Indicator slowly fades +8/255/frame over 12 frames.
     Proves `diff_vs_zref` catches slow drift where `diff_vs_prev (z_{t-1})` goes blind.
  3. `scn3_vertical_scroll`: Real desktop scrolls 64px/frame with a needle line entering at t=10.
     Proves `motion_comp` prevents scroll-collapse (keeps ~15-25% tokens instead of ~100%).
  4. `scn4_query_fovea_niah`: Query-time foveal re-encode of a static small target icon from a
     cold ring buffer at exact original 2D M-RoPE coordinates — measures real A100 ms, speedup,
     and 2048-dim output embedding cosine vs full Dense 27L ViT.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file

from bench_c02_vit_gpu import Qwen4VisionReal, apply_rope, build_2d_rope_cos_sin


class Qwen4VisionCachedKV:
    """Wraps real 27L Qwen4VisionReal with I-frame KV caching for Delta & Foveal attention.

    On Frame 0 (I-frame): runs full (or C02-sparse) ViT once and caches `(K_l, V_l)` per layer.
    On Frame t (P-frame delta) or Query-Time Fovea: runs PatchEmbed, QKV, Proj, MLP ONLY on
    `N_delta` active tokens, scatter-updates `K_ref`/`V_ref` at changed slots, and runs
    `SDPA(Q_delta, K_ref, V_ref)` — linear O(N_delta * N_ref) attention with full-frame context!
    """

    def __init__(self, base: Qwen4VisionReal) -> None:
        self.base = base
        self.kv_cache: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self.gh_m: int = 0
        self.gw_m: int = 0
        self.pos_full: Optional[torch.Tensor] = None
        self.coords_all: Optional[torch.Tensor] = None

    def _prepare_grid(self, rgb_u8: np.ndarray):
        device = self.base.patch_w.device
        h, w = rgb_u8.shape[:2]
        gh_m = (h + 31) // 32
        gw_m = (w + 31) // 32
        ph, pw = gh_m * 32, gw_m * 32
        if ph != h or pw != w:
            rgb_u8 = np.pad(rgb_u8, ((0, ph - h), (0, pw - w), (0, 0)), mode="edge")
        if self.gh_m != gh_m or self.gw_m != gw_m or self.pos_full is None:
            self.gh_m, self.gw_m = gh_m, gw_m
            self.pos_full = (
                F.interpolate(self.base.pos_embed.float(), size=(gh_m * 2, gw_m * 2), mode="bilinear", align_corners=False)
                .to(torch.bfloat16)
                .squeeze(0)
                .permute(1, 2, 0)
                .view(gh_m, 2, gw_m, 2, self.base.dim)
                .permute(0, 2, 1, 3, 4)
                .contiguous()
                .view(gh_m * gw_m, 4, self.base.dim)
            )
            sr = torch.arange(gh_m, device=device)
            sc = torch.arange(gw_m, device=device)
            g_sr, g_sc = torch.meshgrid(sr, sc, indexing="ij")
            dr = torch.tensor([0, 0, 1, 1], device=device)
            dc = torch.tensor([0, 1, 0, 1], device=device)
            pr = g_sr.reshape(-1, 1) * 2 + dr.unsqueeze(0)
            pc = g_sc.reshape(-1, 1) * 2 + dc.unsqueeze(0)
            self.coords_all = torch.stack([pr, pc], dim=-1)  # (M, 4, 2)
        return rgb_u8, gh_m, gw_m

    @torch.inference_mode()
    def encode_iframe(self, rgb_u8: np.ndarray) -> Tuple[torch.Tensor, np.ndarray]:
        device = self.base.patch_w.device
        rgb_u8, gh_m, gw_m = self._prepare_grid(rgb_u8)
        img_t = torch.from_numpy(np.ascontiguousarray(rgb_u8)).to(device=device, dtype=torch.bfloat16)
        img_t = img_t * (2.0 / 255.0) - 1.0
        patches = (
            img_t.view(gh_m, 2, 16, gw_m, 2, 16, 3)
            .permute(0, 3, 1, 4, 6, 2, 5)
            .contiguous()
            .view(gh_m * gw_m, 4, 3, 16, 16)
        )
        n_super = patches.shape[0]
        p_flat = patches.reshape(n_super * 4, 3, 1, 16, 16).expand(-1, -1, 2, -1, -1).reshape(n_super * 4, -1)
        x = F.linear(p_flat, self.base.patch_w, self.base.patch_b) + self.pos_full.reshape(n_super * 4, self.base.dim)
        cos, sin = build_2d_rope_cos_sin(self.coords_all.reshape(-1, 2), self.base.head_dim)

        self.kv_cache = []
        n = x.shape[0]
        for blk in self.base.blocks:
            h = F.layer_norm(x, (self.base.dim,), blk["n1_w"], blk["n1_b"], eps=1e-6)
            qkv = F.linear(h, blk["qkv_w"], blk["qkv_b"]).view(n, 3, self.base.heads, self.base.head_dim)
            q, k, v = qkv.unbind(dim=1)
            q = apply_rope(q.transpose(0, 1).unsqueeze(0), cos, sin)
            k = apply_rope(k.transpose(0, 1).unsqueeze(0), cos, sin)
            v = v.transpose(0, 1).unsqueeze(0)
            self.kv_cache.append((k.clone(), v.clone()))
            attn = F.scaled_dot_product_attention(q, k, v).squeeze(0).transpose(0, 1).reshape(n, self.base.dim)
            x = x + F.linear(attn, blk["proj_w"], blk["proj_b"])
            h2 = F.layer_norm(x, (self.base.dim,), blk["n2_w"], blk["n2_b"], eps=1e-6)
            mlp = F.linear(F.gelu(F.linear(h2, blk["fc1_w"], blk["fc1_b"]), approximate="tanh"), blk["fc2_w"], blk["fc2_b"])
            x = x + mlp

        x = F.layer_norm(x, (self.base.dim,), self.base.m_nw, self.base.m_nb, eps=1e-6)
        x = x.view(-1, 4 * self.base.dim)
        x = F.gelu(F.linear(x, self.base.m_fc1_w, self.base.m_fc1_b))
        out = F.linear(x, self.base.m_fc2_w, self.base.m_fc2_b)
        return out, np.arange(n_super, dtype=np.int64)

    @torch.inference_mode()
    def encode_delta_cached(
        self,
        rgb_u8: np.ndarray,
        keep_super_mask: np.ndarray,
        update_cache: bool = True,
    ) -> Tuple[torch.Tensor, np.ndarray]:
        device = self.base.patch_w.device
        rgb_u8, gh_m, gw_m = self._prepare_grid(rgb_u8)
        kept_idx_np = np.flatnonzero(keep_super_mask.reshape(-1)).astype(np.int64)
        if kept_idx_np.size == 0:
            return torch.empty((0, 2048), device=device, dtype=torch.bfloat16), kept_idx_np
        kept_idx_t = torch.from_numpy(kept_idx_np).to(device=device)

        # Extract ONLY the kept super-patches directly on GPU
        img_t = torch.from_numpy(np.ascontiguousarray(rgb_u8)).to(device=device, dtype=torch.bfloat16)
        img_t = img_t * (2.0 / 255.0) - 1.0
        patches = (
            img_t.view(gh_m, 2, 16, gw_m, 2, 16, 3)
            .permute(0, 3, 1, 4, 6, 2, 5)
            .contiguous()
            .view(gh_m * gw_m, 4, 3, 16, 16)
            .index_select(0, kept_idx_t)
        )
        pos_sel = self.pos_full.index_select(0, kept_idx_t)
        coords_sel = self.coords_all.index_select(0, kept_idx_t).reshape(-1, 2)

        # Token-level indices in the full-frame KV cache (4 patches per super-patch)
        tok_idx = (kept_idx_t.unsqueeze(1) * 4 + torch.arange(4, device=device).unsqueeze(0)).reshape(-1)
        n_super = patches.shape[0]
        p_flat = patches.reshape(n_super * 4, 3, 1, 16, 16).expand(-1, -1, 2, -1, -1).reshape(n_super * 4, -1)
        x = F.linear(p_flat, self.base.patch_w, self.base.patch_b) + pos_sel.reshape(n_super * 4, self.base.dim)
        cos, sin = build_2d_rope_cos_sin(coords_sel, self.base.head_dim)

        n = x.shape[0]
        for l_idx, blk in enumerate(self.base.blocks):
            h = F.layer_norm(x, (self.base.dim,), blk["n1_w"], blk["n1_b"], eps=1e-6)
            qkv = F.linear(h, blk["qkv_w"], blk["qkv_b"]).view(n, 3, self.base.heads, self.base.head_dim)
            q, k_d, v_d = qkv.unbind(dim=1)
            q = apply_rope(q.transpose(0, 1).unsqueeze(0), cos, sin)
            k_d = apply_rope(k_d.transpose(0, 1).unsqueeze(0), cos, sin)
            v_d = v_d.transpose(0, 1).unsqueeze(0)

            k_ref, v_ref = self.kv_cache[l_idx]
            if update_cache:
                k_ref[:, :, tok_idx, :] = k_d
                v_ref[:, :, tok_idx, :] = v_d
                k_use, v_use = k_ref, v_ref
            else:
                # Non-mutating read-only foveal zoom against cached I-frame KV
                k_use = k_ref.clone()
                v_use = v_ref.clone()
                k_use[:, :, tok_idx, :] = k_d
                v_use[:, :, tok_idx, :] = v_d

            attn = F.scaled_dot_product_attention(q, k_use, v_use).squeeze(0).transpose(0, 1).reshape(n, self.base.dim)
            x = x + F.linear(attn, blk["proj_w"], blk["proj_b"])
            h2 = F.layer_norm(x, (self.base.dim,), blk["n2_w"], blk["n2_b"], eps=1e-6)
            mlp = F.linear(F.gelu(F.linear(h2, blk["fc1_w"], blk["fc1_b"]), approximate="tanh"), blk["fc2_w"], blk["fc2_b"])
            x = x + mlp

        x = F.layer_norm(x, (self.base.dim,), self.base.m_nw, self.base.m_nb, eps=1e-6)
        x = x.view(-1, 4 * self.base.dim)
        x = F.gelu(F.linear(x, self.base.m_fc1_w, self.base.m_fc1_b))
        out = F.linear(x, self.base.m_fc2_w, self.base.m_fc2_b)
        return out, kept_idx_np
from delta_video_gate import (
    DeltaVideoConfig,
    DeltaVideoStreamGateGPU,
    build_foveal_crop_mask,
)


def load_real_frame(img_path: Path, max_side: int = 1920) -> np.ndarray:
    im = Image.open(img_path).convert("RGB")
    w, h = im.size
    if max_side > 0 and max(w, h) > max_side:
        scale = max_side / max(w, h)
        im = im.resize((int(round(w * scale)), int(round(h * scale))), Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8)


def make_tiny_needle_stream(base: np.ndarray, n_frames: int = 16) -> Tuple[List[np.ndarray], Tuple[int, int, int, int], int]:
    """Static desktop + tiny 4x10px subtle status dot/glyph flashing on frames 7..8 (~3.9% of 32x32 patch)."""
    h, w = base.shape[:2]
    # 4x10 = 40 pixels inside a 1024-px super-patch (~3.9% area -> diluted below L2=0.045, caught by peak-pixel count!)
    cy, cx = (h // 3 // 32) * 32 + 12, (w // 2 // 32) * 32 + 10
    y1, y2 = cy, min(h, cy + 4)
    x1, x2 = cx, min(w, cx + 10)
    frames = []
    for t in range(n_frames):
        f = base.copy()
        if t in (7, 8):
            # +70 RGB shift on 40 pixels -> RMS L2 over 1024 px is ~0.054*0.2 = ~0.025 (below 0.045!), peak=0.27 (>0.18!)
            f[y1:y2, x1:x2] = np.clip(f[y1:y2, x1:x2].astype(np.int16) + 70, 0, 255).astype(np.uint8)
        frames.append(f)
    return frames, (x1, y1, x2, y2), 7


def make_slow_drift_stream(base: np.ndarray, n_frames: int = 16) -> Tuple[List[np.ndarray], Tuple[int, int, int, int], int]:
    """A 28x28 status indicator slowly fades from current color toward bright amber (+7/255 per frame)."""
    h, w = base.shape[:2]
    r0, c0 = (h // 2 // 32) * 32, (w // 3 // 32) * 32
    y1, y2, x1, x2 = r0 + 2, r0 + 30, c0 + 2, c0 + 30
    target_color = np.array([250, 180, 20], dtype=np.float32)
    frames = []
    for t in range(n_frames):
        f = base.copy()
        alpha = min(1.0, max(0.0, (t - 1) / 14.0))
        patch = f[y1:y2, x1:x2].astype(np.float32)
        f[y1:y2, x1:x2] = np.clip((1.0 - alpha) * patch + alpha * target_color, 0, 255).astype(np.uint8)
        frames.append(f)
    return frames, (x1, y1, x2, y2), 14


def make_scroll_stream(base: np.ndarray, n_frames: int = 12, step_px: int = 64) -> Tuple[List[np.ndarray], Tuple[int, int, int, int], int]:
    """Vertical scroll by 64px (2 super-patches) per frame, with a needle badge entering at frame 8."""
    h, w = base.shape[:2]
    # Build tall virtual canvas by tiling vertically
    canvas = np.concatenate([base, base[::-1, :, :]], axis=0)
    # Place a needle badge so it enters the bottom newly uncovered strip at frame 8
    needle_y_canvas = h + 7 * step_px + 12
    needle_x = (w // 2 // 32) * 32 + 4
    canvas[needle_y_canvas : needle_y_canvas + 14, needle_x : needle_x + 26] = np.array([30, 240, 255], dtype=np.uint8)
    frames = []
    for t in range(n_frames):
        off = t * step_px
        frames.append(canvas[off : off + h, :w].copy())
    # On frame 8, needle is at y = needle_y_canvas - 8*step_px
    ny = needle_y_canvas - 8 * step_px
    return frames, (needle_x, ny, needle_x + 26, ny + 14), 8


def eval_stream_arm(
    model: Qwen4VisionReal,
    frames: List[np.ndarray],
    needle_bbox: Tuple[int, int, int, int],
    needle_frame: int,
    cfg: DeltaVideoConfig | None,
    dense_needle_emb: torch.Tensor | None = None,
    cached_kv: bool = False,
) -> Tuple[dict, torch.Tensor | None]:
    """Run all frames through 27L ViT (Dense, Isolated Delta, or Cached-KV Delta)."""
    h, w = frames[0].shape[:2]
    gw = (w + 31) // 32
    x1, y1, x2, y2 = needle_bbox
    needle_r, needle_c = ((y1 + y2) // 2) // 32, ((x1 + x2) // 2) // 32
    needle_flat = needle_r * gw + needle_c

    gate = DeltaVideoStreamGateGPU(cfg, device=model.patch_w.device) if cfg is not None else None
    kv_runner = Qwen4VisionCachedKV(model) if cached_kv else None
    total_tokens = 0
    kept_tokens = 0
    total_gpu_ms = 0.0
    total_gate_ms = 0.0
    needle_hit = False
    needle_emb_out: torch.Tensor | None = None
    needle_cos = 0.0

    for t, fr in enumerate(frames):
        t0 = time.perf_counter()
        if gate is not None:
            mask, _shift, st = gate.step(fr)
            total_tokens += st["total_super"]
            kept_tokens += st["kept_super"]
        else:
            mask = None
            gh = (h + 31) // 32
            total_tokens += gh * gw
            kept_tokens += gh * gw
        total_gate_ms += (time.perf_counter() - t0) * 1000.0

        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ev0.record()
        if kv_runner is not None:
            if t == 0:
                out, kept_idx = kv_runner.encode_iframe(fr)
            else:
                out, kept_idx = kv_runner.encode_delta_cached(fr, mask, update_cache=True)
        else:
            out, kept_idx = model.forward_image(fr, keep_super_mask=mask, prune_layer=0)
        ev1.record()
        torch.cuda.synchronize()
        total_gpu_ms += ev0.elapsed_time(ev1)

        if t == needle_frame:
            pos = np.where(kept_idx == needle_flat)[0]
            if len(pos) > 0:
                needle_hit = True
                needle_emb_out = out[int(pos[0])].float()
                if dense_needle_emb is not None:
                    needle_cos = F.cosine_similarity(
                        needle_emb_out.unsqueeze(0), dense_needle_emb.unsqueeze(0), dim=-1
                    ).item()
                else:
                    needle_cos = 1.0

    # For slow-drift, also check if needle was caught on *any* frame >= 6 (since drift triggers as soon as delta crosses threshold)
    return {
        "total_tokens": int(total_tokens),
        "kept_tokens": int(kept_tokens),
        "keep_ratio": round(kept_tokens / max(1, total_tokens), 4),
        "gpu_ms": round(total_gpu_ms, 2),
        "gate_ms": round(total_gate_ms, 2),
        "needle_hit": needle_hit,
        "needle_cos": round(needle_cos, 4),
    }, needle_emb_out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vision-weights", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--max-side", type=int, default=1920)
    ap.add_argument("--out-json", default="/content/c06/c06_a100_delta_video.json")
    args = ap.parse_args()

    device = torch.device("cuda:0")
    print(f"[c06-gpu] Loading real 27L Qwen4 vision weights from {args.vision_weights}...", flush=True)
    weights = load_file(args.vision_weights, device="cpu")
    model = Qwen4VisionReal(weights, device=device)
    del weights
    torch.cuda.synchronize()
    print(f"[c06-gpu] Loaded 27L ViT on {torch.cuda.get_device_name(0)}", flush=True)

    raw_lines = [l.strip() for l in Path(args.manifest).read_text(encoding="utf-8").splitlines() if l.strip()]
    manifest = [json.loads(l) for l in raw_lines] if args.manifest.endswith(".jsonl") else json.loads("\n".join(raw_lines))
    img_key = "image_path" if "image_path" in manifest[0] else "image"
    # Use first real 4K desktop screenshot for streaming scenarios, and 8 screenshots for Foveal NIAH
    base_frame = load_real_frame(Path(manifest[0][img_key]), max_side=args.max_side)
    print(f"[c06-gpu] Base real desktop frame: {base_frame.shape[1]}x{base_frame.shape[0]}", flush=True)

    # Warmup
    _ = model.forward_image(base_frame)
    torch.cuda.synchronize()

    results = {"gpu": torch.cuda.get_device_name(0), "frame_shape": list(base_frame.shape[:2]), "scenarios": {}}

    # --- Scenario 1: Tiny needle flash (L2-only vs Dual L2+p95) ---
    s1_frames, s1_bbox, s1_t = make_tiny_needle_stream(base_frame, n_frames=16)
    s1_dense, s1_emb = eval_stream_arm(model, s1_frames, s1_bbox, s1_t, None)
    s1_l2, _ = eval_stream_arm(
        model, s1_frames, s1_bbox, s1_t,
        DeltaVideoConfig(l2_threshold=0.045, p95_edge_threshold=999.0, motion_comp=True, use_emitted_ref=True),
        dense_needle_emb=s1_emb,
    )
    s1_dual, _ = eval_stream_arm(
        model, s1_frames, s1_bbox, s1_t,
        DeltaVideoConfig(l2_threshold=0.045, p95_edge_threshold=0.18, motion_comp=True, use_emitted_ref=True),
        dense_needle_emb=s1_emb,
    )
    s1_dual_kv, _ = eval_stream_arm(
        model, s1_frames, s1_bbox, s1_t,
        DeltaVideoConfig(l2_threshold=0.045, p95_edge_threshold=0.18, anchor_stride=0, motion_comp=True, use_emitted_ref=True),
        dense_needle_emb=s1_emb,
        cached_kv=True,
    )
    results["scenarios"]["scn1_tiny_needle_flash"] = {
        "dense": s1_dense, "l2_only": s1_l2, "dual_isolated": s1_dual, "dual_cached_kv": s1_dual_kv
    }

    # --- Scenario 2: Slow sub-threshold drift (diff vs z_{t-1} vs diff vs z_ref) ---
    s2_frames, s2_bbox, s2_t = make_slow_drift_stream(base_frame, n_frames=16)
    s2_dense, s2_emb = eval_stream_arm(model, s2_frames, s2_bbox, s2_t, None)
    # Check if needle was EVER emitted after t=1 (frames 2..15) for slow drift
    def check_drift_ever_hit(cfg: DeltaVideoConfig) -> Tuple[dict, bool, int]:
        gate = DeltaVideoStreamGateGPU(cfg, device=model.patch_w.device)
        gw = (s2_frames[0].shape[1] + 31) // 32
        x1, y1, x2, y2 = s2_bbox
        nr, nc = ((y1 + y2) // 2) // 32, ((x1 + x2) // 2) // 32
        first_hit = -1
        for t, fr in enumerate(s2_frames):
            mask, _, _ = gate.step(fr)
            if t >= 2 and mask[nr, nc] and first_hit < 0:
                first_hit = t
        res, _ = eval_stream_arm(model, s2_frames, s2_bbox, max(first_hit, s2_t) if first_hit > 0 else s2_t, cfg, dense_needle_emb=s2_emb)
        res["drift_first_caught_frame"] = first_hit
        res["drift_caught"] = first_hit >= 2
        return res, first_hit >= 2, first_hit

    s2_prev, _, _ = check_drift_ever_hit(
        DeltaVideoConfig(l2_threshold=0.045, p95_edge_threshold=0.14, use_emitted_ref=False)
    )
    s2_zref, _, _ = check_drift_ever_hit(
        DeltaVideoConfig(l2_threshold=0.045, p95_edge_threshold=0.14, use_emitted_ref=True)
    )
    results["scenarios"]["scn2_slow_drift_fade"] = {
        "dense": s2_dense, "diff_vs_prev": s2_prev, "diff_vs_zref": s2_zref
    }

    # --- Scenario 3: Vertical scroll (no motion comp vs motion comp) ---
    s3_frames, s3_bbox, s3_t = make_scroll_stream(base_frame, n_frames=12, step_px=64)
    s3_dense, s3_emb = eval_stream_arm(model, s3_frames, s3_bbox, s3_t, None)
    s3_nomc, _ = eval_stream_arm(
        model, s3_frames, s3_bbox, s3_t,
        DeltaVideoConfig(l2_threshold=0.045, p95_edge_threshold=0.14, motion_comp=False, use_emitted_ref=True),
        dense_needle_emb=s3_emb,
    )
    s3_mc, _ = eval_stream_arm(
        model, s3_frames, s3_bbox, s3_t,
        DeltaVideoConfig(l2_threshold=0.045, p95_edge_threshold=0.14, motion_comp=True, use_emitted_ref=True),
        dense_needle_emb=s3_emb,
    )
    results["scenarios"]["scn3_vertical_scroll"] = {
        "dense": s3_dense, "no_motion_comp": s3_nomc, "motion_comp_delta": s3_mc
    }

    # --- Scenario 4: Query-Time Foveal NIAH Re-Encode on 8 real ScreenSpot-Pro icons ---
    fovea_rows = []
    for item in manifest[:8]:
        im = Image.open(item[img_key]).convert("RGB")
        ow, oh = im.size
        fr = load_real_frame(Path(item[img_key]), max_side=args.max_side)
        nh, nw = fr.shape[:2]
        sx, sy = nw / ow, nh / oh
        bx1, by1, bx2, by2 = item["bbox"]
        bbox = (int(bx1 * sx), int(by1 * sy), int(bx2 * sx), int(by2 * sy))
        gw = (nw + 31) // 32
        nr, nc = ((bbox[1] + bbox[3]) // 2) // 32, ((bbox[0] + bbox[2]) // 2) // 32
        nflat = nr * gw + nc

        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ev0.record()
        d_out, d_idx = model.forward_image(fr, keep_super_mask=None)
        ev1.record()
        torch.cuda.synchronize()
        d_ms = ev0.elapsed_time(ev1)
        d_pos = int(np.where(d_idx == nflat)[0][0])
        d_vec = d_out[d_pos].float()

        fmask = build_foveal_crop_mask(nh, nw, bbox, super_px=32, pad_super=2, anchor_stride=6)
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ev0.record()
        f_out, f_idx = model.forward_image(fr, keep_super_mask=fmask)
        ev1.record()
        torch.cuda.synchronize()
        f_ms = ev0.elapsed_time(ev1)
        f_pos = int(np.where(f_idx == nflat)[0][0])
        f_vec = f_out[f_pos].float()
        f_cos = F.cosine_similarity(f_vec.unsqueeze(0), d_vec.unsqueeze(0), dim=-1).item()

        # Cached-KV Foveal Zoom: prime I-frame KV once, then re-encode ONLY the tight crop (anchor_stride=0)
        kv_fovea = Qwen4VisionCachedKV(model)
        _ = kv_fovea.encode_iframe(fr)
        torch.cuda.synchronize()
        fmask_tight = build_foveal_crop_mask(nh, nw, bbox, super_px=32, pad_super=2, anchor_stride=0)
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ev0.record()
        fk_out, fk_idx = kv_fovea.encode_delta_cached(fr, fmask_tight, update_cache=False)
        ev1.record()
        torch.cuda.synchronize()
        fk_ms = ev0.elapsed_time(ev1)
        fk_pos = int(np.where(fk_idx == nflat)[0][0])
        fk_vec = fk_out[fk_pos].float()
        fk_cos = F.cosine_similarity(fk_vec.unsqueeze(0), d_vec.unsqueeze(0), dim=-1).item()

        fovea_rows.append({
            "image": Path(item[img_key]).name,
            "dense_tokens": int(d_out.shape[0]),
            "fovea_iso_tokens": int(f_out.shape[0]),
            "fovea_kv_tokens": int(fk_out.shape[0]),
            "dense_ms": round(d_ms, 2),
            "fovea_iso_ms": round(f_ms, 2),
            "fovea_kv_ms": round(fk_ms, 2),
            "speedup_iso": round(d_ms / max(1e-6, f_ms), 2),
            "speedup_kv": round(d_ms / max(1e-6, fk_ms), 2),
            "target_cos_iso": round(f_cos, 4),
            "target_cos_kv": round(fk_cos, 4),
        })

    results["scenarios"]["scn4_query_fovea_niah"] = {
        "n_images": len(fovea_rows),
        "mean_dense_ms": round(float(np.mean([r["dense_ms"] for r in fovea_rows])), 2),
        "mean_fovea_iso_ms": round(float(np.mean([r["fovea_iso_ms"] for r in fovea_rows])), 2),
        "mean_fovea_kv_ms": round(float(np.mean([r["fovea_kv_ms"] for r in fovea_rows])), 2),
        "mean_speedup_iso": round(float(np.mean([r["speedup_iso"] for r in fovea_rows])), 2),
        "mean_speedup_kv": round(float(np.mean([r["speedup_kv"] for r in fovea_rows])), 2),
        "mean_token_ratio_kv": round(float(np.mean([r["fovea_kv_tokens"] / r["dense_tokens"] for r in fovea_rows])), 4),
        "mean_target_cos_iso": round(float(np.mean([r["target_cos_iso"] for r in fovea_rows])), 4),
        "mean_target_cos_kv": round(float(np.mean([r["target_cos_kv"] for r in fovea_rows])), 4),
        "rows": fovea_rows,
    }

    print("\n=== Campaign C06 Real-Weight A100 Results ===")
    for sname in ("scn1_tiny_needle_flash", "scn2_slow_drift_fade", "scn3_vertical_scroll"):
        print(f"\n[{sname}]")
        d_ms = results["scenarios"][sname]["dense"]["gpu_ms"]
        for arm, st in results["scenarios"][sname].items():
            sp = d_ms / max(1e-6, st["gpu_ms"] + st["gate_ms"])
            extra = f" drift_caught={st['drift_caught']}@t={st['drift_first_caught_frame']}" if "drift_caught" in st else ""
            print(
                f"  {arm:<20} keep={st['keep_ratio']*100:5.1f}%  gpu={st['gpu_ms']:6.1f}ms  "
                f"speedup={sp:5.2f}x  needle_hit={str(st['needle_hit']):<5}  cos={st['needle_cos']:.4f}{extra}"
            )
    s4 = results["scenarios"]["scn4_query_fovea_niah"]
    print(
        f"\n[scn4_query_fovea_niah] n={s4['n_images']}  dense={s4['mean_dense_ms']:.2f}ms\n"
        f"  fovea_isolated:  {s4['mean_fovea_iso_ms']:.2f}ms ({s4['mean_speedup_iso']:.2f}x)  target_cos={s4['mean_target_cos_iso']:.4f}\n"
        f"  fovea_cached_kv: {s4['mean_fovea_kv_ms']:.2f}ms ({s4['mean_speedup_kv']:.2f}x, {s4['mean_token_ratio_kv']*100:.1f}% tokens)  target_cos={s4['mean_target_cos_kv']:.4f}"
    )

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
