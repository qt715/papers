#!/usr/bin/env python3
"""Generate publication-grade figures for 'SCL-RSI: Sleep-Wake Contrastive Latent
Recursive Self-Improvement for Continuous-Time World Modeling and Frontier Coding Agents'
directly from `results/scl_rsi_verified_results.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "scl_rsi_verified_results.json"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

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
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "axes.edgecolor": "#374151",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 8.0,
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


def fig1_world_model_sleep(d: dict) -> None:
    wm = d["b26_ct_world_model"]
    arms = wm["arms"]
    obs = wm["raw_obs_probe_r2"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.4, 3.35), dpi=150)

    # Panel A: ID Physics RMSE
    order_a = [
        ("shuffled_dt", "Shuffled\nΔt", C_VERMILION),
        ("static_persistence", "Static\nPersist", C_GRAY),
        ("b26_1_stage1", "B2.6.1\nStage 1", C_SKY),
        ("b26_1_after_sleep", "B2.6.1\nSleep", C_BLUE),
        ("b26_2_contrastive_sleep", "B2.6.2\nCSleep", C_GREEN),
    ]
    x = np.arange(len(order_a))
    vals_a = [arms[k]["id_rmse"] for k, _, _ in order_a]
    bars = ax1.bar(x, vals_a, color=[c for _, _, c in order_a], width=0.58, edgecolor=C_DARK, linewidth=0.5)
    ax1.axhline(arms["static_persistence"]["id_rmse"], color=C_GRAY, linestyle="--", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels([l for _, l, _ in order_a], fontsize=7.6)
    ax1.set_ylabel("Position RMSE (m) ↓")
    ax1.set_title("A. ID Continuous-Time Physics")
    ax1.set_ylim(0.20, 0.275)
    ax1.grid(axis="y", linestyle=":")
    ax1.set_axisbelow(True)
    for b, v in zip(bars, vals_a):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.0018, f"{v:.4f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax1.spines[["top", "right"]].set_visible(False)

    # Panel B: Novel Unseen 3D Swirl + Wind RMSE
    vals_b = [arms[k]["novel_swirl_rmse"] for k, _, _ in order_a]
    bars = ax2.bar(x, vals_b, color=[c for _, _, c in order_a], width=0.58, edgecolor=C_DARK, linewidth=0.5)
    ax2.axhline(arms["static_persistence"]["novel_swirl_rmse"], color=C_GRAY, linestyle="--", linewidth=0.9, label="Persistence (0.3304)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([l for _, l, _ in order_a], fontsize=7.6)
    ax2.set_ylabel("Position RMSE (m) ↓")
    ax2.set_title("B. Novel Unseen 3D Swirl + Wind")
    ax2.set_ylim(0.30, 0.39)
    ax2.grid(axis="y", linestyle=":")
    ax2.set_axisbelow(True)
    for b, v in zip(bars, vals_b):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.0022, f"{v:.4f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=7.4)
    ax2.spines[["top", "right"]].set_visible(False)

    # Panel C: Implicit Kinematics Linear-Probe R^2 (Hidden from Input!)
    metrics = [
        ("ID Vel\n(v)", obs["v"], arms["b26_1_stage1"]["probe_r2_v"], arms["b26_1_after_sleep"]["probe_r2_v"], arms["b26_2_contrastive_sleep"]["probe_r2_v"]),
        ("Hidden\nGrav (g)", obs["g"], arms["b26_1_stage1"]["probe_r2_g"], arms["b26_1_after_sleep"]["probe_r2_g"], arms["b26_2_contrastive_sleep"]["probe_r2_g"]),
        ("Novel\nSwirl v", obs["swirl_v"], arms["b26_1_stage1"]["probe_r2_swirl_v"], arms["b26_1_after_sleep"]["probe_r2_swirl_v"], arms["b26_2_contrastive_sleep"]["probe_r2_swirl_v"]),
    ]
    xm = np.arange(len(metrics))
    w = 0.20
    ax3.bar(xm - 1.5 * w, [m[1] for m in metrics], width=w, color=C_GRAY, edgecolor=C_DARK, linewidth=0.4, label="Raw Obs")
    ax3.bar(xm - 0.5 * w, [m[2] for m in metrics], width=w, color=C_SKY, edgecolor=C_DARK, linewidth=0.4, label="Stage 1")
    ax3.bar(xm + 0.5 * w, [m[3] for m in metrics], width=w, color=C_BLUE, edgecolor=C_DARK, linewidth=0.4, label="After Sleep")
    ax3.bar(xm + 1.5 * w, [m[4] for m in metrics], width=w, color=C_GREEN, edgecolor=C_DARK, linewidth=0.4, label="Contrastive Sleep")
    ax3.axhline(0.0, color=C_DARK, linewidth=0.7)
    ax3.set_xticks(xm)
    ax3.set_xticklabels([m[0] for m in metrics], fontsize=7.8)
    ax3.set_ylabel("Frozen GDN Linear-Probe R² ↑")
    ax3.set_title("C. Emergent Unobserved Kinematics")
    ax3.set_ylim(-0.10, 0.24)
    ax3.grid(axis="y", linestyle=":")
    ax3.set_axisbelow(True)
    ax3.legend(loc="upper right", fontsize=7.0, ncol=2)
    ax3.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "fig1_world_model_sleep")


def fig2_native_and_loop_sidecar(d: dict) -> None:
    b25 = d["b25_omni_reasoning"]["arms"]
    lp = d["b26_3_loop_sidecar_and_cycle2"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.4, 3.3), dpi=150)

    # Panel A: B2.5 Native-Tokenizer vs 4x Chunk Bottleneck
    arms_a = [
        ("b2_chunk4", "B2\n4× Chunk", C_VERMILION),
        ("v14_1_baseline", "v14.1\nBase", C_GRAY),
        ("b25_stage35_k1", "B2.5\nNative", C_BLUE),
        ("b25_rsi_ebm4", "B2.5-RSI\n+EBM-4", C_GREEN),
    ]
    x = np.arange(len(arms_a))
    vals = [b25[k]["reasoning_icl_120"] for k, _, _ in arms_a]
    bars = ax1.bar(x, vals, color=[c for _, _, c in arms_a], width=0.56, edgecolor=C_DARK, linewidth=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([l for _, l, _ in arms_a], fontsize=7.8)
    ax1.set_ylabel("Held-Out Reasoning/ICL/RSI (%)")
    ax1.set_title("A. Native-Tokenizer Unlock (n=120)")
    ax1.set_ylim(0, 105)
    ax1.grid(axis="y", linestyle=":")
    ax1.set_axisbelow(True)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.spines[["top", "right"]].set_visible(False)

    # Panel B: Strictly Monotonic Unweighted Val CE across Loop Passes
    passes = ["T=1\n(40L)", "T=2\n(Refined)", "T=3\n(Deep)"]
    ces = [lp["sidecar_val_ce"]["T1"], lp["sidecar_val_ce"]["T2"], lp["sidecar_val_ce"]["T3"]]
    xp = np.arange(len(passes))
    ax2.plot(xp, ces, "-o", color=C_BLUE, linewidth=2.2, markersize=7)
    ax2.set_xticks(xp)
    ax2.set_xticklabels(passes, fontsize=8.0)
    ax2.set_ylabel("Unweighted Validation CE ↓")
    ax2.set_title("B. Strictly Monotonic Loop Depth")
    ax2.set_ylim(0.730, 0.740)
    ax2.grid(True, linestyle=":")
    ax2.set_axisbelow(True)
    for i, v in enumerate(ces):
        ax2.text(i, v + 0.00055, f"{v:.5f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_DARK)
    ax2.spines[["top", "right"]].set_visible(False)

    # Panel C: Depth-Contrastive RPO Accuracy & Margin
    bars_c = ax3.bar([0, 1], [lp["rpo_acc_t3_before"], lp["rpo_acc_t3_after"]], color=[C_ORANGE, C_GREEN], width=0.52, edgecolor=C_DARK, linewidth=0.5)
    ax3.set_xticks([0, 1])
    ax3.set_xticklabels(["Before\nDepth-RPO", "After\nDepth-RPO"], fontsize=8.2)
    ax3.set_ylabel("T=3 Pairwise RPO Accuracy (%)")
    ax3.set_title("C. Depth-Contrastive Sidecar (24.9 MB)")
    ax3.set_ylim(60, 108)
    ax3.grid(axis="y", linestyle=":")
    ax3.set_axisbelow(True)
    tags = [f"80.0%\n(m={lp['rpo_margin_t3_before']:.3f})", f"96.0%\n(m={lp['rpo_margin_t3_after']:.3f})"]
    for b, t in zip(bars_c, tags):
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, t, ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax3.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "fig2_native_and_loop_sidecar")


def fig3_cycle2_five_suite(d: dict) -> None:
    fs = d["b26_3_loop_sidecar_and_cycle2"]["five_suite_verify"]
    mc = d["b26_3_loop_sidecar_and_cycle2"]["mbpp_think_compression"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.3), dpi=150)

    suites = [
        ("code_exec", "Code-Exec\n(n=80)"),
        ("reasoning_icl", "Reason/ICL\n(n=120)"),
        ("mbpp", "MBPP+\n(n=40)"),
        ("gpqa", "GPQA\n(n=40)"),
        ("math500", "MATH-500\n(n=40)"),
    ]
    x = np.arange(len(suites))
    w = 0.26
    ax1.bar(x - w, [fs["b26_3_direct"][k] for k, _ in suites], width=w, color=C_GRAY, edgecolor=C_DARK, linewidth=0.45, label="Cycle 2 Direct (1.56×)")
    ax1.bar(x, [fs["b26_2_think"][k] for k, _ in suites], width=w, color=C_BLUE, edgecolor=C_DARK, linewidth=0.45, label="B2.6.2 <think> (1.67×)")
    ax1.bar(x + w, [fs["b26_3_think"][k] for k, _ in suites], width=w, color=C_GREEN, edgecolor=C_DARK, linewidth=0.45, label="Cycle 2 <think> (1.62×)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([l for _, l in suites], fontsize=7.8)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("A. 5-Suite Binary T=1/T=3 L28 Probe (K=1)")
    ax1.set_ylim(50, 108)
    ax1.grid(axis="y", linestyle=":")
    ax1.set_axisbelow(True)
    ax1.legend(loc="lower left", fontsize=7.4)
    ax1.spines[["top", "right"]].set_visible(False)

    # Panel B: MBPP+ Think Token Compression vs Accuracy Gain
    ax2.bar([0, 1], [mc["before_tok"], mc["after_tok"]], color=[C_BLUE, C_GREEN], width=0.52, edgecolor=C_DARK, linewidth=0.5)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["B2.6.2 Baseline\n(80.0% pass, 12.5% trunc)", "B2.6.3 Cycle 2\n(85.0% pass, 2.5% trunc)"], fontsize=7.8)
    ax2.set_ylabel("Mean <think> Tokens on MBPP+")
    ax2.set_title("B. Span-Masked <think> Compression (-72.2%)")
    ax2.set_ylim(0, 185)
    ax2.grid(axis="y", linestyle=":")
    ax2.set_axisbelow(True)
    ax2.text(0, mc["before_tok"] + 4, f"{mc['before_tok']:.1f} tok", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax2.text(1, mc["after_tok"] + 4, f"{mc['after_tok']:.1f} tok\n(-72.2%)", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_GREEN)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig3_cycle2_five_suite")


def fig4_p35_frontier_coding(d: dict) -> None:
    p35 = d["p35_frontier_coding"]
    ds = p35["deepswe_24"]
    tb41 = p35["tb41_10"]
    omni = p35["omniscience_500"]
    ab = p35["conspo_ablation_matched_9"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.4, 3.35), dpi=150)

    # Panel A: DeepSWE v1.1 (n=24 matched)
    arms_ds = [
        ("v24_old", "Old\nv2.4", C_VERMILION),
        ("p0_base", "Clean P0\nBase", C_GRAY),
        ("p35_s1", "P3.5 S1\n(r=32)", C_BLUE),
        ("p35_s2", "P3.5 S2\n(r=64)", C_GREEN),
    ]
    x = np.arange(len(arms_ds))
    vals = [ds[k]["pct"] for k, _, _ in arms_ds]
    bars = ax1.bar(x, vals, color=[c for _, _, c in arms_ds], width=0.56, edgecolor=C_DARK, linewidth=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([l for _, l, _ in arms_ds], fontsize=7.8)
    ax1.set_ylabel("Pass Rate (%)")
    ax1.set_title("A. DeepSWE v1.1 (n=24, T=1.0)")
    ax1.set_ylim(0, 62)
    ax1.grid(axis="y", linestyle=":")
    ax1.set_axisbelow(True)
    for b, (k, _, _) in zip(bars, arms_ds):
        v = ds[k]["pct"]
        s = ds[k]["solved"]
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%\n({s}/24)", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax1.spines[["top", "right"]].set_visible(False)

    # Panel B: ConSPO Ablation (Matched 9 DeepSWE tasks)
    bars_b = ax2.bar([0, 1], [ab["s2_with_conspo"]["pct"], ab["s2b_no_conspo"]["pct"]], color=[C_GREEN, C_VERMILION], width=0.52, edgecolor=C_DARK, linewidth=0.5)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Stage 2\n(With ConSPO)", "Stage 2B\n(No ConSPO)"], fontsize=8.0)
    ax2.set_ylabel("Matched DeepSWE Pass Rate (%)")
    ax2.set_title("B. ConSPO Necessity (n=9 Matched)")
    ax2.set_ylim(0, 95)
    ax2.grid(axis="y", linestyle=":")
    ax2.set_axisbelow(True)
    ax2.text(0, 77.78 + 2.0, "77.8% (7/9)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_GREEN)
    ax2.text(1, 33.33 + 2.0, "33.3% (3/9)\n(-44.4 pp)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_VERMILION)
    ax2.spines[["top", "right"]].set_visible(False)

    # Panel C: TB 4.1 Think/Turn Compression & Omniscience Record
    arms_tb = [
        ("p0_base", "P0 Base\n(5 TO)", C_GRAY),
        ("p35_s1", "P3.5 S1\n(1 TO, 1/10)", C_BLUE),
        ("p35_s2", "P3.5 S2\n(1 TO)", C_GREEN),
    ]
    xt = np.arange(len(arms_tb))
    tpt = [tb41[k]["think_per_turn"] for k, _, _ in arms_tb]
    bars_c = ax3.bar(xt, tpt, color=[c for _, _, c in arms_tb], width=0.54, edgecolor=C_DARK, linewidth=0.5)
    ax3.set_xticks(xt)
    ax3.set_xticklabels([l for _, l, _ in arms_tb], fontsize=7.6)
    ax3.set_ylabel("Mean <think> Tokens / Turn ↓")
    ax3.set_title("C. TB 4.1 Think Efficiency (6.0× Cut)")
    ax3.set_ylim(0, 3300)
    ax3.grid(axis="y", linestyle=":")
    ax3.set_axisbelow(True)
    for b, v in zip(bars_c, tpt):
        ax3.text(b.get_x() + b.get_width() / 2, v + 70, f"{v:,.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax3.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "fig4_p35_frontier_coding")


def main() -> None:
    d = json.loads(RES.read_text())
    fig1_world_model_sleep(d)
    fig2_native_and_loop_sidecar(d)
    fig3_cycle2_five_suite(d)
    fig4_p35_frontier_coding(d)
    print("Generated 4 SCL-RSI figures (SVG + 300-DPI PNG) in", FIG)


if __name__ == "__main__":
    main()
