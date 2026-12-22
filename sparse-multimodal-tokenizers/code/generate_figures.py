#!/usr/bin/env python3
"""Generate publication-grade figures for 'Training-Free Sparse Multimodal Tokenizers'
directly from the verified A100-SXM4-40GB JSON result ledgers.

Produces both crisp vector SVG (for Typst/LaTeX PDF embedding) and 300-DPI PNG
(for GitHub README rendering) using a colorblind-safe Okabe-Ito palette.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_VERMILION = "#D55E00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#6C757D"
C_DARK = "#1F2937"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#374151",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#D1D5DB",
    "grid.color": "#E5E7EB",
    "grid.linewidth": 0.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG / f"{stem}.svg")
    fig.savefig(FIG / f"{stem}.png", dpi=300)
    plt.close(fig)


def load_json(name: str) -> dict:
    with open(RES / name) as f:
        return json.load(f)


def fig1_unified_overview(c02: dict, c03: dict, c06: dict) -> None:
    """Unified 3-modality comparison: Token Compression, Wall Speedup, & Target Cosine."""
    items = [
        (
            "Vision\nL0",
            c02["arms"]["sparse_L0_c02_t006"]["mean_keep_ratio"] * 100.0,
            c02["arms"]["sparse_L0_c02_t006"]["speedup_vs_dense"],
            c02["arms"]["sparse_L0_c02_t006"]["mean_target_cos"],
            C_BLUE,
        ),
        (
            "Vision\nTight",
            c02["arms"]["sparse_L0_tight"]["mean_keep_ratio"] * 100.0,
            c02["arms"]["sparse_L0_tight"]["speedup_vs_dense"],
            c02["arms"]["sparse_L0_tight"]["mean_target_cos"],
            C_SKY,
        ),
        (
            "Audio\n300s",
            c03["scenes"]["long_stream_300s"]["sparse_c03_tight"]["keep_ratio"] * 100.0,
            c03["scenes"]["long_stream_300s"]["sparse_c03_tight"]["speedup"],
            c03["scenes"]["long_stream_300s"]["sparse_c03_tight"]["event_cos"],
            C_ORANGE,
        ),
        (
            "Scroll\nMComp",
            c06["scenarios"]["scn3_vertical_scroll"]["motion_comp_delta"]["keep_ratio"] * 100.0,
            (c06["scenarios"]["scn3_vertical_scroll"]["dense"]["gpu_ms"] + c06["scenarios"]["scn3_vertical_scroll"]["dense"]["gate_ms"])
            / (c06["scenarios"]["scn3_vertical_scroll"]["motion_comp_delta"]["gpu_ms"] + c06["scenarios"]["scn3_vertical_scroll"]["motion_comp_delta"]["gate_ms"]),
            c06["scenarios"]["scn3_vertical_scroll"]["motion_comp_delta"]["needle_cos"],
            C_PURPLE,
        ),
        (
            "Delta\n+KV",
            c06["scenarios"]["scn1_tiny_needle_flash"]["dual_cached_kv"]["keep_ratio"] * 100.0,
            (c06["scenarios"]["scn1_tiny_needle_flash"]["dense"]["gpu_ms"] + c06["scenarios"]["scn1_tiny_needle_flash"]["dense"]["gate_ms"])
            / (c06["scenarios"]["scn1_tiny_needle_flash"]["dual_cached_kv"]["gpu_ms"] + c06["scenarios"]["scn1_tiny_needle_flash"]["dual_cached_kv"]["gate_ms"]),
            c06["scenarios"]["scn1_tiny_needle_flash"]["dual_cached_kv"]["needle_cos"],
            C_GREEN,
        ),
        (
            "Fovea\n+KV",
            c06["scenarios"]["scn4_query_fovea_niah"]["mean_token_ratio_kv"] * 100.0,
            c06["scenarios"]["scn4_query_fovea_niah"]["mean_speedup_kv"],
            c06["scenarios"]["scn4_query_fovea_niah"]["mean_target_cos_kv"],
            C_VERMILION,
        ),
    ]

    labels = [x[0] for x in items]
    kept_pct = [x[1] for x in items]
    speedups = [x[2] for x in items]
    cosines = [x[3] for x in items]
    colors = [x[4] for x in items]

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.3), dpi=150)
    x = np.arange(len(labels))

    # Panel A: Kept Token %
    ax = axes[0]
    bars = ax.bar(x, kept_pct, color=colors, width=0.62, edgecolor=C_DARK, linewidth=0.5)
    ax.axhline(100.0, color=C_GRAY, linestyle="--", linewidth=0.9, label="Dense (100%)")
    ax.set_ylabel("Tokens Retained (%)")
    ax.set_title("A. Token Budget Retained (Lower = Better)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(0, 114)
    ax.grid(axis="y", linestyle=":")
    ax.set_axisbelow(True)
    for b, v in zip(bars, kept_pct):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    # Panel B: Real End-to-End Speedup
    ax = axes[1]
    bars = ax.bar(x, speedups, color=colors, width=0.62, edgecolor=C_DARK, linewidth=0.5)
    ax.axhline(1.0, color=C_GRAY, linestyle="--", linewidth=0.9)
    ax.set_ylabel("End-to-End Speedup (× vs. Dense)")
    ax.set_title("B. Real A100 Wall Speedup (Incl. Gate)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(0, max(speedups) * 1.22)
    ax.grid(axis="y", linestyle=":")
    ax.set_axisbelow(True)
    for b, v in zip(bars, speedups):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.16, f"{v:.2f}×", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    # Panel C: Target Representation Cosine Similarity
    ax = axes[2]
    bars = ax.bar(x, cosines, color=colors, width=0.62, edgecolor=C_DARK, linewidth=0.5)
    ax.axhline(0.95, color=C_GRAY, linestyle="--", linewidth=0.8, label="0.95 parity line")
    ax.set_ylabel("Target Output Cosine Similarity")
    ax.set_title("C. Target Embedding Fidelity (2048-d)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(0.90, 1.012)
    ax.grid(axis="y", linestyle=":")
    ax.set_axisbelow(True)
    for b, v in zip(bars, cosines):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.0022, f"{v:.4f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig1_unified_overview")


def fig2_vision_4k_pareto(c02: dict) -> None:
    """4K ScreenSpot-Pro ViT Latency Breakdown & Speedup-Fidelity Tradeoff (C02)."""
    arms_order = [
        ("dense", "Dense\n27L ViT", C_GRAY),
        ("sparse_L4_c02_t006", "Sparse L4\n(c02-t006)", C_SKY),
        ("sparse_L0_c02_t006", "Sparse L0\n(c02-t006)", C_BLUE),
        ("sparse_L4_tight", "Sparse L4\n(Tight)", C_ORANGE),
        ("sparse_L0_tight", "Sparse L0\n(Tight)", C_VERMILION),
    ]
    arms = c02["arms"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.3), dpi=150)

    # Left: Stacked GPU + CPU Mask latency
    x = np.arange(len(arms_order))
    gpu_ms = [arms[k]["avg_gpu_ms"] for k, _, _ in arms_order]
    mask_ms = [arms[k]["avg_mask_ms"] for k, _, _ in arms_order]
    labels = [lbl for _, lbl, _ in arms_order]
    colors = [c for _, _, c in arms_order]

    ax1.bar(x, gpu_ms, color=colors, width=0.58, edgecolor=C_DARK, linewidth=0.5, label="A100 ViT GPU (ms)")
    ax1.bar(x, mask_ms, bottom=gpu_ms, color="#F3F4F6", hatch="///", width=0.58, edgecolor=C_DARK, linewidth=0.5, label="CPU Gate Mask (ms)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylabel("Latency per 4K Image (ms)")
    ax1.set_title("A. 4K ScreenSpot-Pro End-to-End Latency")
    ax1.set_ylim(0, 760)
    ax1.grid(axis="y", linestyle=":")
    ax1.set_axisbelow(True)
    for i, (g, m, (k, _, _)) in enumerate(zip(gpu_ms, mask_ms, arms_order)):
        tot = g + m
        sp = arms[k]["speedup_vs_dense"]
        tag = f"{tot:.0f} ms\n({sp:.2f}×)" if k != "dense" else f"{tot:.0f} ms\n(1.00×)"
        ax1.text(i, tot + 14, tag, ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.legend(loc="upper right")
    ax1.spines[["top", "right"]].set_visible(False)

    # Right: Pareto scatter (Speedup vs Target Cosine & All-Token Cosine)
    for k, lbl, c in arms_order:
        a = arms[k]
        ax2.scatter(a["speedup_vs_dense"], a["mean_target_cos"], s=90, color=c, edgecolor=C_DARK, linewidth=0.7, zorder=4)
        ax2.scatter(a["speedup_vs_dense"], a["mean_all_cos"], s=55, marker="s", color=c, alpha=0.55, edgecolor=C_DARK, linewidth=0.6, zorder=3)
        offsets = {
            "dense": (0.05, 0.004),
            "sparse_L4_c02_t006": (-0.28, -0.016),
            "sparse_L0_c02_t006": (0.06, 0.007),
            "sparse_L4_tight": (-0.42, 0.009),
            "sparse_L0_tight": (-0.42, -0.016),
        }
        ox, oy = offsets[k]
        ax2.annotate(lbl.replace("\n", " "), (a["speedup_vs_dense"], a["mean_target_cos"]),
                     xytext=(a["speedup_vs_dense"] + ox, a["mean_target_cos"] + oy),
                     fontsize=7.5, fontweight="bold", color=C_DARK)

    # Legend proxies
    ax2.scatter([], [], s=70, color=C_DARK, label="Target UI Icon Cosine (100% hit)")
    ax2.scatter([], [], s=50, marker="s", color=C_DARK, alpha=0.55, label="All Kept Tokens Cosine")
    ax2.set_xlabel("End-to-End Speedup (× vs. Dense)")
    ax2.set_ylabel("2048-d Output Cosine vs. Dense")
    ax2.set_title("B. Speedup vs. Representation Fidelity")
    ax2.set_xlim(0.85, 3.25)
    ax2.set_ylim(0.84, 1.02)
    ax2.grid(True, linestyle=":")
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower left")
    ax2.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig2_vision_4k_pareto")


def fig3_audio_scaling(c03: dict) -> None:
    """Sparse Audio Gate scaling across clip durations & duty cycles (C03)."""
    scene_order = [
        ("game_sfx_30s", "Game SFX\n(30s, 375 tok)"),
        ("dialogue_60s", "Dialogue\n(60s, 750 tok)"),
        ("monologue_120s", "Monologue\n(120s, 1.5K)"),
        ("meeting_180s", "Meeting\n(180s, 2.25K)"),
        ("long_stream_300s", "Stream\n(300s, 3.75K)"),
    ]
    scenes = c03["scenes"]
    x = np.arange(len(scene_order))
    w = 0.26

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.3), dpi=150)

    # Left: GPU + Mask latency (ms)
    dense_tot = [scenes[k]["dense"]["gpu_ms"] + scenes[k]["dense"]["mask_ms"] for k, _ in scene_order]
    def_tot = [scenes[k]["sparse_c03_default"]["gpu_ms"] + scenes[k]["sparse_c03_default"]["mask_ms"] for k, _ in scene_order]
    tight_tot = [scenes[k]["sparse_c03_tight"]["gpu_ms"] + scenes[k]["sparse_c03_tight"]["mask_ms"] for k, _ in scene_order]

    ax1.bar(x - w, dense_tot, width=w, color=C_GRAY, edgecolor=C_DARK, linewidth=0.5, label="Dense 32L AuT")
    ax1.bar(x, def_tot, width=w, color=C_ORANGE, edgecolor=C_DARK, linewidth=0.5, label="C03 Default")
    ax1.bar(x + w, tight_tot, width=w, color=C_GREEN, edgecolor=C_DARK, linewidth=0.5, label="C03 Tight")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in scene_order], fontsize=7.8)
    ax1.set_ylabel("Total Wall Time: GPU + Gate (ms)")
    ax1.set_title("A. 32-Layer Audio Encoder Latency Scaling")
    ax1.set_ylim(0, 56)
    ax1.grid(axis="y", linestyle=":")
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper left")
    ax1.spines[["top", "right"]].set_visible(False)

    # Right: Speedup & Event Cosine (100% event recall across all points)
    sp_def = [scenes[k]["sparse_c03_default"]["speedup"] for k, _ in scene_order]
    sp_tight = [scenes[k]["sparse_c03_tight"]["speedup"] for k, _ in scene_order]
    cos_def = [scenes[k]["sparse_c03_default"]["event_cos"] for k, _ in scene_order]
    cos_tight = [scenes[k]["sparse_c03_tight"]["event_cos"] for k, _ in scene_order]

    ax2.plot(x, sp_def, "-o", color=C_ORANGE, linewidth=2.0, markersize=6, label="Speedup (Default)")
    ax2.plot(x, sp_tight, "-s", color=C_GREEN, linewidth=2.0, markersize=6, label="Speedup (Tight)")
    ax2.axhline(1.0, color=C_GRAY, linestyle="--", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in scene_order], fontsize=7.8)
    ax2.set_ylabel("End-to-End Speedup (× vs. Dense)")
    ax2.set_title("B. Crossover & Fidelity (100% Event Recall)")
    ax2.set_ylim(0.35, 1.92)
    ax2.grid(True, linestyle=":")
    ax2.set_axisbelow(True)
    for i, (s, c) in enumerate(zip(sp_tight, cos_tight)):
        ax2.text(i, s + 0.06, f"{s:.2f}×\n(cos {c:.3f})", ha="center", va="bottom", fontsize=7.2, color=C_DARK, fontweight="bold")
    ax2.legend(loc="upper left")
    ax2.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig3_audio_scaling")


def fig4_video_codec_fovea(c06: dict) -> None:
    """Delta-Video Codec + Cached-KV & Query-Time Foveal NIAH (C06)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.4, 3.4), dpi=150)

    # Panel A: Tiny Needle Flash — Cached KV vs Isolated vs Dense
    s1 = c06["scenarios"]["scn1_tiny_needle_flash"]
    arms1 = [
        ("dense", "Dense", C_GRAY),
        ("l2_only", "L2 Only\n(Iso)", C_ORANGE),
        ("dual_isolated", "Dual Gate\n(Iso)", C_SKY),
        ("dual_cached_kv", "Dual Gate\n+ Cached KV", C_GREEN),
    ]
    x1 = np.arange(len(arms1))
    tot1 = [s1[k]["gpu_ms"] + s1[k]["gate_ms"] for k, _, _ in arms1]
    cos1 = [s1[k]["needle_cos"] for k, _, _ in arms1]
    bars = ax1.bar(x1, tot1, color=[c for _, _, c in arms1], width=0.58, edgecolor=C_DARK, linewidth=0.5)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for _, lbl, _ in arms1], fontsize=7.6)
    ax1.set_ylabel("16-Frame 1080p Total Time (ms)")
    ax1.set_title("A. Tiny Needle Flash (14×48 px)")
    ax1.set_ylim(0, 2320)
    ax1.grid(axis="y", linestyle=":")
    ax1.set_axisbelow(True)
    for b, t, co in zip(bars, tot1, cos1):
        ax1.text(b.get_x() + b.get_width() / 2, t + 45, f"{t:.0f} ms\ncos {co:.4f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax1.spines[["top", "right"]].set_visible(False)

    # Panel B: Vertical Scroll Motion Compensation
    s3 = c06["scenarios"]["scn3_vertical_scroll"]
    arms3 = [
        ("dense", "Dense", C_GRAY),
        ("no_motion_comp", "No Motion\nComp", C_VERMILION),
        ("motion_comp_delta", "Scroll Comp\nDelta", C_BLUE),
    ]
    x3 = np.arange(len(arms3))
    kept3 = [s3[k]["keep_ratio"] * 100.0 for k, _, _ in arms3]
    tot3 = [s3[k]["gpu_ms"] + s3[k]["gate_ms"] for k, _, _ in arms3]
    bars3 = ax2.bar(x3, kept3, color=[c for _, _, c in arms3], width=0.55, edgecolor=C_DARK, linewidth=0.5)
    ax2.set_xticks(x3)
    ax2.set_xticklabels([lbl for _, lbl, _ in arms3], fontsize=8.0)
    ax2.set_ylabel("Tokens Retained (%)")
    ax2.set_title("B. 1080p Scroll (64 px/frame)")
    ax2.set_ylim(0, 120)
    ax2.grid(axis="y", linestyle=":")
    ax2.set_axisbelow(True)
    for b, kp, t in zip(bars3, kept3, tot3):
        ax2.text(b.get_x() + b.get_width() / 2, kp + 2.5, f"{kp:.1f}%\n({t:.0f} ms)", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax2.spines[["top", "right"]].set_visible(False)

    # Panel C: Query-Time Foveal NIAH (8 real screenshots: Isolated vs Cached KV)
    rows = c06["scenarios"]["scn4_query_fovea_niah"]["rows"]
    idx = np.arange(len(rows))
    cos_iso = [r["target_cos_iso"] for r in rows]
    cos_kv = [r["target_cos_kv"] for r in rows]
    ax3.plot(idx, cos_iso, "--o", color=C_VERMILION, linewidth=1.6, markersize=5.5, label="Isolated Fovea (mean 0.7523)")
    ax3.plot(idx, cos_kv, "-s", color=C_GREEN, linewidth=2.0, markersize=5.5, label="Cached-KV Fovea (mean 0.9999)")
    ax3.set_xticks(idx)
    ax3.set_xticklabels([f"Img {i}" for i in idx], fontsize=7.5)
    ax3.set_ylabel("Target Icon Cosine vs. Dense ViT")
    ax3.set_title("C. Query-Time Fovea (1.97% Tokens, 5.71×)")
    ax3.set_ylim(0.45, 1.05)
    ax3.grid(True, linestyle=":")
    ax3.set_axisbelow(True)
    ax3.legend(loc="lower right", fontsize=7.4)
    ax3.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "fig4_video_codec_fovea")


def main() -> None:
    c02 = load_json("c02_a100_4k.json")
    c03 = load_json("c03_a100_audio.json")
    c06 = load_json("c06_a100_delta_video.json")

    fig1_unified_overview(c02, c03, c06)
    fig2_vision_4k_pareto(c02)
    fig3_audio_scaling(c03)
    fig4_video_codec_fovea(c06)
    print("Generated 4 figures (SVG + 300-DPI PNG) in", FIG)


if __name__ == "__main__":
    main()
