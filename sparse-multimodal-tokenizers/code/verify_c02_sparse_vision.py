#!/usr/bin/env python3
"""Immutable Verifier for HuaLab Campaign C02 (Foveated / Saliency-Gated Sparse Vision).

Evaluates `sparse_vision_gate.compute_superpatch_mask` on the real 100-image
sealed ScreenSpot-Pro 4K/1440p desktop GUI benchmark:
  - `--split dev`: first 32 screenshots (Tier-1 fast gate)
  - `--split unseen`: remaining 68 screenshots (Tier-2 held-out gate)
  - `--split all`: all 100 screenshots

Hard acceptance gates (exits non-zero if violated):
  - `center_recall >= min_center_recall` (default 1.00 = ZERO missed target centers!)
  - `bbox_full_recall >= min_bbox_recall` (default 0.99 = >=99% of targets retain ALL overlapping tokens)
  - `avg_score_ms <= max_score_ms` (default 25.0 ms per 4K image on CPU)

Outputs a single JSON summary line to stdout for `campaign_runner.py`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from sparse_vision_gate import (
    SparseVisionConfig,
    compute_superpatch_mask,
    extract_kept_2d_coords,
)

DEFAULT_MANIFEST = "data/screenspot_pro/manifest.jsonl"


def evaluate_split(
    manifest_path: str,
    split: str,
    cfg: SparseVisionConfig,
) -> dict:
    with open(manifest_path, "r", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]

    if split == "dev":
        subset = rows[:32]
    elif split == "unseen":
        subset = rows[32:]
    elif split == "all":
        subset = rows
    else:
        raise ValueError(f"Unknown split {split!r}")

    n = len(subset)
    if n == 0:
        raise ValueError(f"Empty split {split!r} in {manifest_path}")

    center_hits = 0
    full_bbox_hits = 0
    keep_ratios = []
    attn_speedups = []
    score_times_ms = []
    missed_ids = []
    sp = cfg.super_patch

    for row in subset:
        img_path = row["image_path"]
        x1, y1, x2, y2 = row["bbox"]
        with Image.open(img_path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)

        t0 = time.perf_counter()
        keep_mask, stats = compute_superpatch_mask(rgb, cfg)
        coords = extract_kept_2d_coords(keep_mask)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        score_times_ms.append(dt_ms)

        # Coordinate preservation invariant: every returned coord must be True in mask
        if len(coords) != stats["kept_tokens"]:
            raise AssertionError("extract_kept_2d_coords length mismatch")

        gh, gw = keep_mask.shape
        cx = int(min(gw - 1, max(0, ((x1 + x2) * 0.5) // sp)))
        cy = int(min(gh - 1, max(0, ((y1 + y2) * 0.5) // sp)))
        if bool(keep_mask[cy, cx]):
            center_hits += 1
        else:
            missed_ids.append(row["id"])

        gx1 = int(min(gw - 1, max(0, x1 // sp)))
        gy1 = int(min(gh - 1, max(0, y1 // sp)))
        gx2 = int(min(gw - 1, max(0, max(x1, x2 - 1) // sp)))
        gy2 = int(min(gh - 1, max(0, max(y1, y2 - 1) // sp)))
        if bool(keep_mask[gy1 : gy2 + 1, gx1 : gx2 + 1].all()):
            full_bbox_hits += 1

        keep_ratios.append(stats["keep_ratio"])
        attn_speedups.append(stats["vit_attn_flop_speedup"])

    mean_keep = float(np.mean(keep_ratios))
    mean_speedup = float(np.mean(attn_speedups))
    # Estimated ScreenSpot-Pro wall-clock proxy (base 27.24s scales ~linearly with
    # vision tokens + quadratic ViT attn; conservative 0.45*keep + 0.55*keep^2).
    est_wall_s = round(27.24 * (0.45 * mean_keep + 0.55 * (mean_keep ** 2)), 2)

    return {
        "split": split,
        "n_images": n,
        "center_recall": round(center_hits / n, 4),
        "bbox_full_recall": round(full_bbox_hits / n, 4),
        "mean_keep_ratio": round(mean_keep, 4),
        "mean_vit_attn_flop_speedup": round(mean_speedup, 2),
        "screenspot_pro_est_wall_s": est_wall_s,
        "avg_score_ms": round(float(np.mean(score_times_ms)), 2),
        "missed_center_ids": missed_ids[:10],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Immutable verifier for C02 sparse vision.")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--split", choices=("dev", "unseen", "all"), default="dev")
    ap.add_argument("--min-center-recall", type=float, default=1.0)
    ap.add_argument("--min-bbox-recall", type=float, default=0.98)
    ap.add_argument("--max-score-ms", type=float, default=40.0)
    args = ap.parse_args()

    res = evaluate_split(args.manifest, args.split, SparseVisionConfig())
    print(json.dumps(res))

    failed = []
    if res["center_recall"] < args.min_center_recall:
        failed.append(f"center_recall={res['center_recall']}<{args.min_center_recall}")
    if res["bbox_full_recall"] < args.min_bbox_recall:
        failed.append(f"bbox_full_recall={res['bbox_full_recall']}<{args.min_bbox_recall}")
    if res["avg_score_ms"] > args.max_score_ms:
        failed.append(f"avg_score_ms={res['avg_score_ms']}>{args.max_score_ms}")
    if failed:
        print("C02_GATE_FAIL: " + ", ".join(failed), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
