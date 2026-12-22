# SCL-RSI: Sleep-Wake Contrastive Latent Recursive Self-Improvement

**Continuous-Time World Modeling, Monotonic Adaptive Loop Depth, and Frontier Coding Agents**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25544415.svg)](https://doi.org/10.5281/zenodo.25544415)

*Author:* **sxlvia** ([@qt715](https://github.com/qt715)) · *Version:* Technical Report v1 (December 2026) · *DOI:* [`10.5281/zenodo.25544415`](https://doi.org/10.5281/zenodo.25544415)  
*Artifacts:* [**Read PDF (`paper.pdf`)**](./paper.pdf) · [Typst Source (`paper.typ`)](./paper.typ) · [Reference Code (`code/`)](./code/) · [Verified Results (`results/`)](./results/)

---

## Summary

**SCL-RSI** alternates between **Wake** on-policy trajectory harvesting (official $T = 1.0$, surprise-gated episodic buffering, verifiable physics/execution oracles) and **Sleep** consolidation (contrastive `RPO`/`ConSPO`, domain-selective KL + hidden-state cosine anchoring, continuous-time transition modeling, and a `24.9 MB` depth-contrastive loop sidecar routed by an `8 KiB` Layer-28 entropy probe).

### Headline Verified Results

- **Continuous-Time GDN World Modeling (`B2.6.1 → B2.6.2`):** Static-position-only inputs across irregular $\Delta t \in [0.04, 1.20]\text{ s}$ (no velocity, acceleration, or gravity input). Sleep consolidation pushes unseen **Novel 3D Swirl + Wind RMSE** below static persistence (**`0.3458 → 0.3216 m`**, `-0.0242 m`) and lifts frozen GDN linear-probe $R^2$ on **unobserved hidden gravity $g$** by **`4.9×`** (`0.0240 → 0.1172`).
- **Native-Tokenizer Omni-Reasoning & Adaptive Loop Sidecar (`B2.5 → B2.6.3`):** Lifts held-out Reasoning/ICL/RSI from `2.5%` (4× chunk bottleneck) to **`89.17%`** (`107/120`, preserving 360° novel-view `cos 0.813 / 18.6 dB` PSNR), achieves **strictly monotonic validation CE across loop depth** (`0.73746 → 0.73495 → 0.73225`), **`96.0%`** `T=3` RPO accuracy (`+16.0 pp`), **`98.75%`** Code-Exec (`79/80`), and **`85.0%`** `MBPP+` (`+5.0 pp`) with **`-72.2%`** `<think>` tokens.
- **Frontier Coding Agents (`P3.5`, Official `T=1.0`, Folded DoRA):** Lifts matched **DeepSWE v1.1 (`n=24`)** from **`33.33%` to `50.00%`** (**`+16.67 pp`**, `5W/1L`), cuts **Terminal-Bench 4.1** think/turn by **`6.0×`** (`2,788 → 461`), sets an all-time **Omniscience** answerable record (**`34/400 = 8.50%`**), and proves via ablation that removing `ConSPO` causes a **`-44.4 pp`** DeepSWE collapse (`77.8% → 33.3%`).

---

## Visualizations

### 1. Continuous-Time GDN World Model & Wake-to-Sleep Consolidation
![World Model Sleep](./figures/fig1_world_model_sleep.png)

### 2. Native-Tokenizer Unlock & Monotonic Depth-Contrastive Loop Sidecar
![Native and Loop Sidecar](./figures/fig2_native_and_loop_sidecar.png)

### 3. Cycle-2 Span-Masked `<think>` RSI Across 5 Suites
![Cycle 2 Five Suite](./figures/fig3_cycle2_five_suite.png)

### 4. Scaling SCL-RSI + ConSPO to Frontier Coding Agents (`P3.5`)
![P3.5 Frontier Coding](./figures/fig4_p35_frontier_coding.png)

---

## Quick Reproduction

Regenerate all figures from `results/scl_rsi_verified_results.json`:
```bash
uv run --with matplotlib --with numpy python code/generate_figures.py
```

Recompile `paper.pdf` from `paper.typ`:
```bash
uv run --with typst python -c 'import typst; typst.compile("paper.typ", output="paper.pdf")'
```
