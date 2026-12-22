#!/usr/bin/env python3
"""Real-Weight A100 GPU A/B Benchmark for Campaign C02 (Saliency-Gated Sparse Vision).

Loads the real 27-layer Qwen4-35B-A3B `vision.safetensors` (~853 MiB BF16) and
benchmarks Dense vs. Saliency-Gated Sparse ViT (layer-0 and layer-K pruning) on
real 4K/1440p ScreenSpot-Pro desktop GUI screenshots:
  - Real GPU latency (ms via CUDA events) & wall speedup vs Dense
  - Ground-truth target-icon 2048-dim output embedding cosine similarity vs Dense
  - Mean cosine similarity across all kept tokens vs Dense
  - Token reduction ratio & peak VRAM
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
from PIL import Image
from safetensors.torch import load_file

from sparse_vision_gate import SparseVisionConfig, compute_superpatch_mask


def build_2d_rope_cos_sin(
    coords_hw: torch.Tensor, head_dim: int = 72, theta: float = 10000.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build 2D axial RoPE cos/sin for arbitrary `(N, 2)` integer `(row, col)` patch coords."""
    device = coords_hw.device
    half = head_dim // 2  # 36 (18 for row, 18 for col -> pairs of 2)
    quarter = head_dim // 4  # 18
    inv_freq = 1.0 / (theta ** (torch.arange(0, quarter, device=device, dtype=torch.float32) * 2.0 / half))
    pos_h = coords_hw[:, 0].float().unsqueeze(1) * inv_freq.unsqueeze(0)  # (N, 18)
    pos_w = coords_hw[:, 1].float().unsqueeze(1) * inv_freq.unsqueeze(0)  # (N, 18)
    freqs = torch.cat([pos_h, pos_w], dim=-1)  # (N, 36)
    emb = torch.cat([freqs, freqs], dim=-1)  # (N, 72)
    return emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (1, H, N, D), cos/sin: (N, D)
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = torch.cat([-x2, x1], dim=-1)
    return x * c + rot * s


class Qwen4VisionReal(nn.Module):
    def __init__(self, weights: Dict[str, torch.Tensor], device: torch.device) -> None:
        super().__init__()
        self.depth = 27
        self.dim = 1152
        self.heads = 16
        self.head_dim = 72
        self.grid_side = 48

        self.patch_w = weights["patch_embed.proj.weight"].to(device=device, dtype=torch.bfloat16).reshape(self.dim, -1)
        self.patch_b = weights["patch_embed.proj.bias"].to(device=device, dtype=torch.bfloat16)
        self.pos_embed = (
            weights["pos_embed.weight"]
            .to(device=device, dtype=torch.bfloat16)
            .reshape(1, self.grid_side, self.grid_side, self.dim)
            .permute(0, 3, 1, 2)
            .contiguous()
        )

        self.blocks = []
        for i in range(self.depth):
            p = f"blocks.{i}."
            self.blocks.append({
                "n1_w": weights[p + "norm1.weight"].to(device=device, dtype=torch.bfloat16),
                "n1_b": weights[p + "norm1.bias"].to(device=device, dtype=torch.bfloat16),
                "qkv_w": weights[p + "attn.qkv.weight"].to(device=device, dtype=torch.bfloat16),
                "qkv_b": weights[p + "attn.qkv.bias"].to(device=device, dtype=torch.bfloat16),
                "proj_w": weights[p + "attn.proj.weight"].to(device=device, dtype=torch.bfloat16),
                "proj_b": weights[p + "attn.proj.bias"].to(device=device, dtype=torch.bfloat16),
                "n2_w": weights[p + "norm2.weight"].to(device=device, dtype=torch.bfloat16),
                "n2_b": weights[p + "norm2.bias"].to(device=device, dtype=torch.bfloat16),
                "fc1_w": weights[p + "mlp.linear_fc1.weight"].to(device=device, dtype=torch.bfloat16),
                "fc1_b": weights[p + "mlp.linear_fc1.bias"].to(device=device, dtype=torch.bfloat16),
                "fc2_w": weights[p + "mlp.linear_fc2.weight"].to(device=device, dtype=torch.bfloat16),
                "fc2_b": weights[p + "mlp.linear_fc2.bias"].to(device=device, dtype=torch.bfloat16),
            })

        self.m_nw = weights["merger.norm.weight"].to(device=device, dtype=torch.bfloat16)
        self.m_nb = weights["merger.norm.bias"].to(device=device, dtype=torch.bfloat16)
        self.m_fc1_w = weights["merger.linear_fc1.weight"].to(device=device, dtype=torch.bfloat16)
        self.m_fc1_b = weights["merger.linear_fc1.bias"].to(device=device, dtype=torch.bfloat16)
        self.m_fc2_w = weights["merger.linear_fc2.weight"].to(device=device, dtype=torch.bfloat16)
        self.m_fc2_b = weights["merger.linear_fc2.bias"].to(device=device, dtype=torch.bfloat16)

    def _run_block(self, x: torch.Tensor, b: dict, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: (N, D)
        n = x.shape[0]
        h = F.layer_norm(x, (self.dim,), b["n1_w"], b["n1_b"], eps=1e-6)
        qkv = F.linear(h, b["qkv_w"], b["qkv_b"]).view(n, 3, self.heads, self.head_dim)
        q = qkv[:, 0].transpose(0, 1).unsqueeze(0)  # (1, H, N, Dh)
        k = qkv[:, 1].transpose(0, 1).unsqueeze(0)
        v = qkv[:, 2].transpose(0, 1).unsqueeze(0)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v)  # FlashAttention / cuDNN SDPA on A100
        attn = attn.squeeze(0).transpose(0, 1).reshape(n, self.dim)
        x = x + F.linear(attn, b["proj_w"], b["proj_b"])
        h2 = F.layer_norm(x, (self.dim,), b["n2_w"], b["n2_b"], eps=1e-6)
        mlp = F.linear(F.gelu(F.linear(h2, b["fc1_w"], b["fc1_b"]), approximate="tanh"), b["fc2_w"], b["fc2_b"])
        return x + mlp

    @torch.inference_mode()
    def forward_image(
        self,
        rgb_u8: np.ndarray,
        keep_super_mask: Optional[np.ndarray] = None,
        prune_layer: int = 0,
    ) -> Tuple[torch.Tensor, np.ndarray]:
        """Run 27L Qwen4 ViT + 2x2 PatchMerger.

        Returns:
            merged_out: (N_merged, 2048) BF16 tensor
            kept_super_indices: 1D int64 array of flat super-patch indices in `[0, gh_m * gw_m)`.
        """
        device = self.patch_w.device
        h, w = rgb_u8.shape[:2]
        # Pad to multiple of 32 (16px patch * 2x2 merge)
        gh_m = (h + 31) // 32
        gw_m = (w + 31) // 32
        ph, pw = gh_m * 32, gw_m * 32
        if ph != h or pw != w:
            rgb_u8 = np.pad(rgb_u8, ((0, ph - h), (0, pw - w), (0, 0)), mode="edge")

        # Normalize to [-1, 1] BF16 on GPU, arrange in 2x2 merge-grouped 16x16 patches:
        # shape: (gh_m, 2, 16, gw_m, 2, 16, 3) -> (gh_m * gw_m, 4, 3, 16, 16)
        img_t = torch.from_numpy(rgb_u8).to(device=device, dtype=torch.bfloat16)
        img_t = img_t * (2.0 / 255.0) - 1.0
        patches = (
            img_t.view(gh_m, 2, 16, gw_m, 2, 16, 3)
            .permute(0, 3, 1, 4, 6, 2, 5)
            .contiguous()
            .view(gh_m * gw_m, 4, 3, 16, 16)
        )

        # Interpolate 48x48 pos_embed to (gh_m*2, gw_m*2) and group in 2x2 super-patches
        pos_full = (
            F.interpolate(self.pos_embed.float(), size=(gh_m * 2, gw_m * 2), mode="bilinear", align_corners=False)
            .to(torch.bfloat16)
            .squeeze(0)
            .permute(1, 2, 0)
            .view(gh_m, 2, gw_m, 2, self.dim)
            .permute(0, 2, 1, 3, 4)
            .contiguous()
            .view(gh_m * gw_m, 4, self.dim)
        )

        # Build exact (row, col) patch coordinates for all (gh_m*gw_m, 4) patches
        sr = torch.arange(gh_m, device=device)
        sc = torch.arange(gw_m, device=device)
        g_sr, g_sc = torch.meshgrid(sr, sc, indexing="ij")
        # Offsets (0,0), (0,1), (1,0), (1,1)
        dr = torch.tensor([0, 0, 1, 1], device=device)
        dc = torch.tensor([0, 1, 0, 1], device=device)
        pr = (g_sr.reshape(-1, 1) * 2 + dr.unsqueeze(0))  # (M, 4)
        pc = (g_sc.reshape(-1, 1) * 2 + dc.unsqueeze(0))  # (M, 4)
        coords_all = torch.stack([pr, pc], dim=-1)  # (M, 4, 2)

        if keep_super_mask is not None:
            kept_idx_np = np.flatnonzero(keep_super_mask.reshape(-1)).astype(np.int64)
            kept_idx_t = torch.from_numpy(kept_idx_np).to(device=device)
        else:
            kept_idx_np = np.arange(gh_m * gw_m, dtype=np.int64)
            kept_idx_t = None

        if kept_idx_t is not None and prune_layer == 0:
            patches = patches.index_select(0, kept_idx_t)
            pos_full = pos_full.index_select(0, kept_idx_t)
            coords = coords_all.index_select(0, kept_idx_t).reshape(-1, 2)
        else:
            coords = coords_all.reshape(-1, 2)

        # Temporal duplicate (t=2) -> (N, 3, 2, 16, 16) -> (N, 1536)
        n_super = patches.shape[0]
        p_flat = patches.reshape(n_super * 4, 3, 1, 16, 16).expand(-1, -1, 2, -1, -1).reshape(n_super * 4, -1)
        x = F.linear(p_flat, self.patch_w, self.patch_b) + pos_full.reshape(n_super * 4, self.dim)
        cos, sin = build_2d_rope_cos_sin(coords, self.head_dim)

        for idx, blk in enumerate(self.blocks):
            if kept_idx_t is not None and prune_layer > 0 and idx == prune_layer:
                x = x.view(gh_m * gw_m, 4, self.dim).index_select(0, kept_idx_t).reshape(-1, self.dim)
                coords = coords_all.index_select(0, kept_idx_t).reshape(-1, 2)
                cos, sin = build_2d_rope_cos_sin(coords, self.head_dim)
            x = self._run_block(x, blk, cos, sin)

        # 2x2 PatchMerger
        x = F.layer_norm(x, (self.dim,), self.m_nw, self.m_nb, eps=1e-6)
        x = x.view(-1, 4 * self.dim)
        x = F.gelu(F.linear(x, self.m_fc1_w, self.m_fc1_b))
        out = F.linear(x, self.m_fc2_w, self.m_fc2_b)
        return out, kept_idx_np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vision-weights", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--max-images", type=int, default=16)
    ap.add_argument("--max-side", type=int, default=2560, help="Resize longest edge if > max-side (0=native 4K)")
    ap.add_argument("--out-json", default="/content/c02_a100_bench.json")
    args = ap.parse_args()

    device = torch.device("cuda:0")
    print(f"[c02-gpu] Loading real Qwen4 vision weights from {args.vision_weights}...", flush=True)
    weights = load_file(args.vision_weights, device="cpu")
    model = Qwen4VisionReal(weights, device=device)
    del weights
    torch.cuda.synchronize()
    print(f"[c02-gpu] Loaded 27L Qwen4 ViT on {torch.cuda.get_device_name(0)} (alloc={torch.cuda.memory_allocated()/1e6:.1f} MB)", flush=True)

    rows = [json.loads(l) for l in open(args.manifest) if l.strip()][: args.max_images]
    arms = [
        ("dense", None, 0),
        ("sparse_L0_c02_t006", SparseVisionConfig(range_threshold=12, max_h_gap=5, max_v_gap=1, h_pad=1, anchor_stride=6), 0),
        ("sparse_L4_c02_t006", SparseVisionConfig(range_threshold=12, max_h_gap=5, max_v_gap=1, h_pad=1, anchor_stride=6), 4),
        ("sparse_L0_tight", SparseVisionConfig(range_threshold=20, max_h_gap=3, max_v_gap=1, h_pad=0, anchor_stride=8), 0),
        ("sparse_L4_tight", SparseVisionConfig(range_threshold=20, max_h_gap=3, max_v_gap=1, h_pad=0, anchor_stride=8), 4),
    ]

    # Warmup on first image
    with Image.open(rows[0]["image_path"]) as im0:
        if args.max_side > 0 and max(im0.size) > args.max_side:
            im0.thumbnail((args.max_side, args.max_side), Image.Resampling.BICUBIC)
        rgb0 = np.asarray(im0.convert("RGB"), dtype=np.uint8)
    _ = model.forward_image(rgb0)
    torch.cuda.synchronize()

    per_arm: Dict[str, dict] = {
        name: {"gpu_ms": [], "mask_ms": [], "keep_ratio": [], "target_cos": [], "all_cos": [], "target_hit": 0}
        for name, _, _ in arms
    }

    for idx, row in enumerate(rows):
        with Image.open(row["image_path"]) as im:
            orig_w, orig_h = im.size
            if args.max_side > 0 and max(orig_w, orig_h) > args.max_side:
                im.thumbnail((args.max_side, args.max_side), Image.Resampling.BICUBIC)
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        h, w = rgb.shape[:2]
        sx, sy = w / orig_w, h / orig_h
        x1, y1, x2, y2 = row["bbox"]
        cx = int(min((w + 31) // 32 - 1, max(0, ((x1 + x2) * 0.5 * sx) // 32)))
        cy = int(min((h + 31) // 32 - 1, max(0, ((y1 + y2) * 0.5 * sy) // 32)))
        gw_m = (w + 31) // 32
        target_flat = cy * gw_m + cx

        dense_out = None
        for name, cfg, prune_layer in arms:
            t_m0 = time.perf_counter()
            if cfg is not None:
                mask, stats = compute_superpatch_mask(rgb, cfg)
                kr = stats["keep_ratio"]
            else:
                mask, kr = None, 1.0
            mask_ms = (time.perf_counter() - t_m0) * 1000.0

            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            out, kept_idx = model.forward_image(rgb, keep_super_mask=mask, prune_layer=prune_layer)
            ev1.record()
            torch.cuda.synchronize()
            gpu_ms = ev0.elapsed_time(ev1)

            per_arm[name]["gpu_ms"].append(gpu_ms)
            per_arm[name]["mask_ms"].append(mask_ms)
            per_arm[name]["keep_ratio"].append(kr)

            if name == "dense":
                dense_out = out.float()
                per_arm[name]["target_hit"] += 1
                per_arm[name]["target_cos"].append(1.0)
                per_arm[name]["all_cos"].append(1.0)
            else:
                out_f = out.float()
                dense_sub = dense_out[torch.from_numpy(kept_idx).to(device)]
                cos_all = F.cosine_similarity(out_f, dense_sub, dim=-1).mean().item()
                per_arm[name]["all_cos"].append(cos_all)
                pos = np.searchsorted(kept_idx, target_flat)
                if pos < len(kept_idx) and kept_idx[pos] == target_flat:
                    per_arm[name]["target_hit"] += 1
                    t_cos = F.cosine_similarity(out_f[pos : pos + 1], dense_out[target_flat : target_flat + 1], dim=-1).item()
                    per_arm[name]["target_cos"].append(t_cos)
                else:
                    per_arm[name]["target_cos"].append(0.0)

        print(f"  [{idx+1}/{len(rows)}] {row['id']} ({w}x{h}) dense={per_arm['dense']['gpu_ms'][-1]:.1f}ms L0_t006={per_arm['sparse_L0_c02_t006']['gpu_ms'][-1]:.1f}ms(cos={per_arm['sparse_L0_c02_t006']['target_cos'][-1]:.4f}) L0_tight={per_arm['sparse_L0_tight']['gpu_ms'][-1]:.1f}ms(cos={per_arm['sparse_L0_tight']['target_cos'][-1]:.4f})", flush=True)

    dense_ms = float(np.mean(per_arm["dense"]["gpu_ms"]))
    summary = {"n_images": len(rows), "max_side": args.max_side, "gpu": torch.cuda.get_device_name(0), "arms": {}}
    print("\n=== Campaign C02 Real A100-40GB 27L Qwen4 ViT Summary ===")
    print(f"{'Arm':<22} {'GPU ms':>8} {'Total ms':>9} {'Speedup':>8} {'Keep%':>7} {'TgtHit':>8} {'TgtCos':>8} {'AllCos':>8}")
    for name, _, _ in arms:
        d = per_arm[name]
        g_ms = float(np.mean(d["gpu_ms"]))
        m_ms = float(np.mean(d["mask_ms"]))
        tot = g_ms + m_ms
        sp = dense_ms / max(1e-6, tot)
        kr = float(np.mean(d["keep_ratio"]))
        tcos = float(np.mean(d["target_cos"]))
        acos = float(np.mean(d["all_cos"]))
        summary["arms"][name] = {
            "avg_gpu_ms": round(g_ms, 2),
            "avg_mask_ms": round(m_ms, 2),
            "avg_total_ms": round(tot, 2),
            "speedup_vs_dense": round(sp, 2),
            "mean_keep_ratio": round(kr, 4),
            "target_hit_rate": round(d["target_hit"] / len(rows), 4),
            "mean_target_cos": round(tcos, 4),
            "mean_all_cos": round(acos, 4),
        }
        print(f"{name:<22} {g_ms:>8.2f} {tot:>9.2f} {sp:>7.2f}x {kr*100:>6.1f}% {d['target_hit']:>3}/{len(rows):<4} {tcos:>8.4f} {acos:>8.4f}")

    Path(args.out_json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
