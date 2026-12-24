# Sparse Multimodal Tokenizers & SMuT-Omni v2.3

**From Training-Free Pre-Backbone Gating to a Unified Streaming Multimodal Temporal-Spatial Encoder**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25544102.svg)](https://doi.org/10.5281/zenodo.25544102)

*Author:* **sxlvia** ([@qt715](https://github.com/qt715)) · *Version:* Technical Report v2.3 (December 2026) · *Concept DOI (latest):* [`10.5281/zenodo.25544102`](https://doi.org/10.5281/zenodo.25544102) · *v1.0.1 Archive DOI:* [`10.5281/zenodo.25544103`](https://doi.org/10.5281/zenodo.25544103)  
*Artifacts:* [**Read PDF (`paper.pdf`)**](./paper.pdf) · [Typst Source (`paper.typ`)](./paper.typ) · [Reference Code (`code/`)](./code/) · [Verified A100 + RTX 5090 Results (`results/`)](./results/)

---

## Summary

Dense multimodal encoders waste 40%–98% of their compute encoding uniform GUI backgrounds, acoustic silence, and temporally static video regions before a single token reaches the language backbone. We present three **training-free, pre-backbone sparse tokenizers** that preserve exact native coordinates (2D axial RoPE / exact timestamps) and near-exact frozen encoder representations (`0.977–0.9999` output cosine at primary operating points; `0.943–0.9999` across all tight/scroll points) on an **NVIDIA A100-SXM4-40GB**:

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

### Part II: SMuT-Omni v2.3 — Unified Streaming Encoder (RTX 5090 Head-to-Head)

| Benchmark / Metric | Qwen4 Base ViT + 32L AuT | **SMuT-Omni v2.3** | Gain / Delta |
| --- | ---: | ---: | ---: |
| **Total Encoder Params** (excl. ~30.6M PatchMerger) | `1059.56M` (`415.9M + 643.7M`) | **`419.94M`** (unified) | **`2.52×` smaller** |
| **1080p P-Frame (5% dirty)** | `132.51 ms` (`7.55 FPS`) | **`31.36 ms`** (`31.88 FPS`) | **`4.23×` faster** |
| **1440p P-Frame (5% dirty)** | `318.53 ms` (`3.14 FPS`) | **`53.81 ms`** (`18.58 FPS`) | **`5.92×` faster** |
| **4K P-Frame (5% dirty)** | `1302.67 ms` (`0.77 FPS`) | **`147.08 ms`** (`6.80 FPS`) | **`8.86×` faster** |
| **Visual KV Cache (1080p / 4K, `active_frac=0`)** | `968.2 MiB` / `3844.3 MiB` | **`7.14 MiB`** / **`28.37 MiB`** | **`135.53×` smaller** |
| **Pre-Merger Prototype Self-Retrieval (All / 4K-src, `768×1344`)** | `12.50%` / `4.17%` | **`22.50%`** / **`20.83%`** | **`1.8×`** / **`5.0×`** |
| **PE-Spatial 3D Ridge Probe\* (Cos / R², `384×384`)** | `78.32%` / `27.41%` | **`88.33%`** / **`59.43%`** | **`2.17×` R²** |
| **GUI Streaming (42 trans., 36.23% dirty, 1080p)** | `127.01 ms` (`7.87 FPS`) | **`48.64 ms`** (`20.56 FPS`, `0.0` local drift) | **`2.61×` faster** |
| **LibriSpeech Audio (52 clips)** | `8.47 ms` (`1180.5×` RTF) | **`74.80%`** AuT cos · `451.1×` / `30.5×` RTF · `0.0` local drift | `412.59M` frozen / `7.35M` audio trained |

*Post-Merger UI/OCR 1600-Step Ablation (`max_side=1024`, `val=32`):* `v2.1` (no RoPE, `shift=0`) `val_cos=0.7427` (`val_mse 0.00103`) → `v2.2` (local 2D RoPE, `shift=4`) `0.7878` (`0.00085`) → **`v2.3` (global+local 2D RoPE, `shift=0`) `0.8269` (`0.00072`)** with exact `0.0` local-trunk drift on 1-tensor P-frames.  
*\*`PE-Spatial-L14-448` was an auxiliary distillation teacher for SMuT-Omni (measuring multi-teacher 3D feature retention rather than unsupervised superiority).*

![SMuT-Omni v2.3 Benchmarks and Ablations](./figures/fig5_smut_v23_omni.png)

### Multi-Session Concurrent Throughput (`N = 1..128` CUA Agents, RTX 5090)

| Encoder / Concurrency | 1080p FPS | 4K FPS | 1080p State (KV + `local_out`) | 4K State (KV + `local_out`) |
| --- | ---: | ---: | ---: | ---: |
| **Qwen4 Base ViT** (dense, `B=1–4`) | `9.07–9.58` | `0.89–0.90` | `121.0 GiB` (128× dense KV) | `480.5 GiB` (128× dense KV) |
| **SMuT-Omni v2.3 21L** (`N=8`, 5% dirty) | **`454.3`** | **`111.2`** | `0.20 GiB` | `0.78 GiB` |
| **SMuT-Omni v2.3 21L** (`N=128`, 5% dirty) | **`307.4`** | **`86.1`** | **`3.13 GiB`** | **`12.45 GiB`** |
| **SMuT-Omni v2.3 21L** (`N=128`, 36% dirty) | **`46.6`** | **`12.8`** | **`3.13 GiB`** | **`12.45 GiB`** |

### End-to-End 3-Way VLM Benchmark (Zero-Shot Frozen-LLM Swap, `n=75`, RTX 5090, `temp=1.0`)

| VLM Arm | WebClick GUI (25) | ChartQA (25) | MathVista (25) | **Overall (75)** | Total Wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B + Native Qwen4 ViT** (`zinfer` NVFP4) | **`100.0%`** | **`84.0%`** | **`84.0%`** | **`89.33%`** | **`88.3s`** |
| **Qwen3-Omni-30B-A3B-Thinking** (`llama.cpp` Q4_K_M + Q8 mmproj) | `24.0%` | `76.0%` | `76.0%` | **`58.67%`** | `146.1s` |
| **Qwen4-35B-A3B + SMuT-Omni v2.3** (zero-shot swap, `val_cos=0.8269`) | `4.0%` | `8.0%` | `48.0%` | **`20.00%`** | `384.1s` |

*Diagnostic takeaway:* With `zinfer` vs. PyTorch parity verified at `cos=0.9827`, zero-shot swapping a `0.8269`-cosine checkpoint into a frozen 35B LLM preserves coarse visual math/layout (`48.0%` MathVista) but garbles fine OCR glyphs and click coordinates — proving that either `>= 0.96` post-merger distillation or end-to-end VLM SFT co-adaptation is required for frozen-LLM drop-in.

---

## Repository Structure

```text
sparse-multimodal-tokenizers/
├── paper.pdf                          # Compiled two-column technical report (v2.3)
├── paper.typ                          # Typst source
├── code/
│   ├── sparse_vision_gate.py          # C02 split-channel uint8 + 1D menu-gap vision gate
│   ├── sparse_audio_gate.py           # C03 sub-band p85 energy + spectral-flux audio gate
│   ├── delta_video_gate.py            # C06 motion-compensated anti-drift delta video gate (CPU + GPU)
│   ├── bench_c02_vit_gpu.py           # Real-weight 27L ViT A100 benchmark harness
│   ├── bench_c03_audio_gpu.py         # Real-weight 32L AuT A100 benchmark harness
│   ├── bench_c06_delta_video_gpu.py   # Real-weight 1080p delta-video + cached-KV fovea harness
│   ├── verify_c02_sparse_vision.py    # 4K ScreenSpot-Pro recall & CPU latency verifier
│   ├── generate_figures.py            # Regenerates all 5 SVG & 300-DPI PNG figures from results/*.json
│   ├── smut_arch/                     # SMuT-Omni v2.3 unified encoder, ConvNeXt stems, distillation & 10/10 tests
│   │   ├── __init__.py
│   │   ├── smut_arch_vit.py
│   │   ├── foveal_head.py
│   │   ├── distill_smut_arch.py
│   │   ├── distill_smut_omni.py
│   │   ├── distill_smut_v21_post_merger_ui_ocr.py
│   │   ├── align_smut_patch_merger.py
│   │   ├── bench_smut_omni_vs_qwen4.py
│   │   ├── eval_3way_vlm_and_throughput.py
│   │   └── test_smut_arch.py
│   └── smut_v2/                       # Bundled streaming KV cache, staleness guard & evaluation helpers
│       ├── __init__.py
│       ├── compressed_kv_cache.py
│       ├── staleness_guard.py
│       └── bench_smut_v2_harnesses.py
├── figures/                           # Vector SVG + 300-DPI PNG plots (fig1..fig5)
└── results/
    ├── c02_a100_4k.json
    ├── c02_foveated_sparse_vision.ledger.jsonl
    ├── c03_a100_audio.json
    ├── c06_a100_delta_video.json
    ├── smut_v23_rtx5090_bench.json
    ├── smut_v23_ablations.json
    ├── smut_v23_throughput_n1_to_128_rtx5090.json
    └── smut_v23_3way_vlm_eval.json
```

## Quick Reproduction

Regenerate all 5 figures directly from the verified A100 + RTX 5090 JSON ledgers:
```bash
uv run --with matplotlib --with numpy python code/generate_figures.py
```

Recompile `paper.pdf` from `paper.typ`:
```bash
uv run --with typst python -c 'import typst; typst.compile("paper.typ", output="paper.pdf")'
```
