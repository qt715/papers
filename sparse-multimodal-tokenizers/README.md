# Training-Free Sparse Multimodal Tokenizers

**Pre-Backbone Saliency, Spectral-Flux, and Cached-KV Delta-Fovea Gating for Vision, Audio, and Video**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25544103.svg)](https://doi.org/10.5281/zenodo.25544103)

*Author:* **sxlvia** ([@qt715](https://github.com/qt715)) · *Version:* Technical Report v1 (December 2026) · *DOI:* [`10.5281/zenodo.25544103`](https://doi.org/10.5281/zenodo.25544103)  
*Artifacts:* [**Read PDF (`paper.pdf`)**](./paper.pdf) · [Typst Source (`paper.typ`)](./paper.typ) · [Reference Code (`code/`)](./code/) · [Raw A100 Results (`results/`)](./results/)

---

## Summary

Dense multimodal encoders waste 40%–98% of their compute encoding uniform GUI backgrounds, acoustic silence, and temporally static video regions before a single token reaches the language backbone. We present three **training-free, pre-backbone sparse tokenizers** that preserve exact native coordinates (2D axial RoPE / exact timestamps) and near-exact frozen encoder representations (`0.978–0.9999` output cosine) on an **NVIDIA A100-SXM4-40GB**:

![Unified 3-Modality Overview](./figures/fig1_unified_overview.png)

### Headline Results (Frozen Production BF16 Encoders on A100-SXM4-40GB)

| Modality / Campaign | Operating Point | Tokens Retained | Compression | End-to-End Speedup (incl. Gate) | Target / Event Recall | Output Cosine vs. Dense |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **4K Vision (C02, 27L ViT)** | `Sparse L0 (c02-t006)` | `61.6%` | `1.62×` | **`2.06×`** (`653.8 → 317.0 ms`) | **`100.0%`** | **`0.9773`** |
| **4K Vision (C02, 27L ViT)** | `Sparse L0 (Tight)` | `48.5%` | `2.06×` | **`2.92×`** (`653.8 → 223.8 ms`) | **`100.0%`** | **`0.9430`** |
| **300s Audio (C03, 32L AuT)** | `Sparse C03 (Tight)` | `36.9%` | `2.71×` | **`1.68×`** (`48.4 → 28.9 ms`) | **`100.0%`** | **`0.9939`** |
| **1080p Scroll Video (C06)** | `Motion-Comp Delta` | `19.2%` | `5.20×` | **`3.88×`** (`1459 → 376 ms`) | **`100.0%`** | **`0.9650`** |
| **1080p Needle Video (C06)** | `Dual Gate + Cached KV` | **`6.31%`** | **`15.8×`** | **`6.67×`** (`1951 → 293 ms`) | **`100.0%`** | **`0.9998`** |
| **Query-Time Fovea (C06)** | `Cached-KV Fovea (n=8)` | **`1.97%`** | **`50.8×`** | **`5.71×`** (up to **`8.29×`**) | **`100.0%`** | **`0.9999`** |

---

## Visualizations

### C02 — 4K Foveated Sparse Vision (ScreenSpot-Pro)
![4K Vision Pareto](./figures/fig2_vision_4k_pareto.png)

### C03 — Event-Driven Spectral-Flux Sparse Audio (30s–300s)
![Audio Scaling](./figures/fig3_audio_scaling.png)

### C06 — Codec + Fovea Delta-Video & Cached-KV Cross-Attention
![Video Codec and Fovea](./figures/fig4_video_codec_fovea.png)

---

## Repository Structure

```text
sparse-multimodal-tokenizers/
├── paper.pdf                          # Compiled two-column technical report
├── paper.typ                          # Typst source
├── code/
│   ├── sparse_vision_gate.py          # C02 split-channel uint8 + 1D menu-gap vision gate
│   ├── sparse_audio_gate.py           # C03 sub-band p85 energy + spectral-flux audio gate
│   ├── delta_video_gate.py            # C06 motion-compensated anti-drift delta video gate (CPU + GPU)
│   ├── bench_c02_vit_gpu.py           # Real-weight 27L ViT A100 benchmark harness
│   ├── bench_c03_audio_gpu.py         # Real-weight 32L AuT A100 benchmark harness
│   ├── bench_c06_delta_video_gpu.py   # Real-weight 1080p delta-video + cached-KV fovea harness
│   ├── verify_c02_sparse_vision.py    # 4K ScreenSpot-Pro recall & CPU latency verifier
│   └── generate_figures.py            # Regenerates all SVG & 300-DPI PNG figures from results/*.json
├── figures/                           # Vector SVG + 300-DPI PNG plots
└── results/
    ├── c02_a100_4k.json
    ├── c02_foveated_sparse_vision.ledger.jsonl
    ├── c03_a100_audio.json
    └── c06_a100_delta_video.json
```

## Quick Reproduction

Regenerate all figures directly from the verified A100 JSON ledgers:
```bash
uv run --with matplotlib --with numpy python code/generate_figures.py
```

Recompile `paper.pdf` from `paper.typ`:
```bash
uv run --with typst python -c 'import typst; typst.compile("paper.typ", output="paper.pdf")'
```
