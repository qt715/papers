#set page(
  paper: "us-letter",
  margin: (x: 0.70in, y: 0.72in),
  numbering: "1",
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8pt, fill: luma(110))
      Training-Free Sparse Multimodal Tokenizers #h(1fr) sxlvia (`qt715`)
      #v(-4pt)
      #line(length: 100%, stroke: 0.4pt + luma(200))
    ]
  },
)

#set text(font: "DejaVu Serif", size: 9.0pt, fill: luma(20))
#set par(justify: true, leading: 0.54em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => {
  v(0.65em)
  set text(font: "DejaVu Sans", size: 10.8pt, weight: "bold", fill: rgb("#111827"))
  it
  v(0.22em)
}
#show heading.where(level: 2): it => {
  v(0.42em)
  set text(font: "DejaVu Sans", size: 9.4pt, weight: "bold", fill: rgb("#1F2937"))
  it
  v(0.14em)
}
#show raw.where(block: false): box.with(
  fill: luma(244),
  inset: (x: 2.5pt, y: 0pt),
  outset: (y: 2pt),
  radius: 2pt,
)
#show table: set text(size: 7.4pt)

// Title Banner
#align(center)[
  #text(font: "DejaVu Sans", size: 15pt, weight: "bold", fill: rgb("#0F172A"))[
    Training-Free Sparse Multimodal Tokenizers: \
    Pre-Backbone Saliency, Spectral-Flux, and Cached-KV Delta-Fovea Gating \
    for Vision, Audio, and Video
  ]
  #v(0.55em)
  #text(font: "DejaVu Sans", size: 10pt, weight: "medium")[sxlvia (`github.com/qt715/papers`)] \
  #text(size: 8.4pt, fill: luma(90))[Technical Report v1 · December 2026 · Code, Visualizations & Raw A100 Ledgers Released]
]

#v(0.55em)

// Abstract box
#block(
  fill: rgb("#F8FAFC"),
  stroke: 0.6pt + rgb("#CBD5E1"),
  radius: 4pt,
  inset: 9.5pt,
  width: 100%,
)[
  #text(font: "DejaVu Sans", size: 9pt, weight: "bold")[Abstract.]
  #h(0.3em)
  Dense multimodal encoders waste the majority of their compute encoding uniform UI backgrounds, acoustic silence, and static video regions before a single token reaches the language backbone. Existing token-pruning methods typically discard tokens inside late Transformer layers—after quadratic attention has already been paid—or require retraining. We present a unified family of _training-free, pre-backbone sparse multimodal tokenizers_ that gate redundant tokens _before_ encoder self-attention while preserving exact positional geometry (2D axial RoPE and exact timestamps) and representation fidelity. Across three modalities evaluated on real frozen production encoder weights—a 27-layer BF16 Vision Transformer (`Qwen4-35B-A3B` ViT) and a 32-layer `AuT` audio encoder—on an NVIDIA A100-SXM4-40GB GPU, our tokenizers achieve:
  (1) *Foveated Sparse Vision (C02)*: *2.06×–2.92×* end-to-end 4K GUI encoding speedup (`653.8 ms → 317.0 / 223.8 ms`) with *100%* target-icon hit rate and *0.978* output cosine similarity (`98.5%` full bounding-box recall on 68 unseen 4K ScreenSpot-Pro screenshots);
  (2) *Event-Driven Sparse Audio (C03)*: *50%–65%* token reduction across 30s–300s scenes with *100%* active-event recall, *0.994–0.999* cosine similarity, and up to *1.68×* wall-clock speedup; and
  (3) *Codec + Fovea Delta-Video with Cached-KV Cross-Attention (C06)*: *15.8×* token compression (`6.3%` retained) and *6.67×* end-to-end 1080p video speedup at *0.9998* needle cosine, *3.88×* scroll speedup via super-patch motion compensation, anti-drift detection against emitted references, and *50.8×* token compression (`1.97%` tokens, *5.71×* mean / *8.29×* peak speedup) at *0.9999* target cosine for query-time foveal retrieval.
]

#v(0.45em)

// Full-width Figure 1
#figure(
  image("figures/fig1_unified_overview.svg", width: 100%),
  caption: [
    *Unified A100-SXM4-40GB summary across Vision (C02), Audio (C03), and Video/Fovea (C06).* All measurements use frozen production BF16 encoder weights (`27L` ViT and `32L` `AuT`) and include full CPU/GPU gating overhead. Every operating point preserves *100%* target/event hit rate while cutting 38%–98% of tokens.
  ],
) <fig-overview>

#v(0.35em)

#columns(2, gutter: 14pt)[

= Introduction

Multimodal agents operating on 4K desktop screenshots, multi-minute audio streams, and continuous video feeds face an acute pre-backbone compute bottleneck. A single 4K screenshot (`3840×2160`) produces $120 times 68 = 8,160$ super-patches (or $32,640$ raw $16 times 16$ patches prior to $2 times 2$ PatchMerger); a 16-frame 1080p video clip produces $32,640$ merged tokens; a 5-minute 12.5 Hz audio stream produces $3,750$ frames. Yet empirical entropy in real-world agent perception is starkly non-uniform: 40%–60% of a 4K GUI is flat window chrome or empty editor background, 50%–65% of conversational or game audio is silence or stationary ambient bed, and >90% of consecutive desktop video frames are temporally static.

Most prior token-reduction techniques prune tokens _inside_ the language model or in deep ViT layers, meaning the front-end encoder still pays quadratic $O(N^2)$ self-attention across all redundant patches, or require end-to-end fine-tuning to adapt positional embeddings. Moreover, naively isolating a small subset of sparse tokens before self-attention strips away global scene context, degrading output representation cosine similarity from $1.00$ to $0.75$–$0.81$—a silent accuracy cliff on dense grounding tasks.

We ask a direct systems question: _Can deterministic, training-free signal-processing gates drop redundant tokens before encoder self-attention across vision, audio, and video—while preserving near-exact (`0.978–0.9999` cosine) dense encoder representations?_

Our answer is *yes*, via three core design principles:
1. *Exact Native Coordinate Preservation:* Every kept token retains its original 2D axial RoPE coordinate $(r, c)$ or exact integer timestamp $t$, requiring zero weight updates or positional interpolation.
2. *Domain-Specific Zero-Aliasing Gates:* Contiguous split-channel `uint8` range + 1D menu-gap bridging for 4K UIs (C02); sub-band p85 energy + half-wave spectral flux + attack/release halo for audio (C03); and motion-compensated dual-criterion ($L_2$ + zero-sort peak-pixel) gating against the _last emitted reference_ $z_"ref"$ for streaming video (C06).
3. *Cached-KV Cross-Attention for Delta & Foveal Reads:* On video P-frames and query-time foveal crops, running PatchEmbed, QKV, Proj, and MLP strictly on $N_Delta$ active tokens while attending against a cached I-frame $(K_"ref", V_"ref")$ bank reduces attention from $O(N^2)$ to $O(N_Delta dot N_"ref")$ and lifts target embedding cosine from *0.7523–0.8055* (isolated sparse) to *0.9998–0.9999*.

= Method

All three gates operate directly on raw inputs aligned to the encoder's native tokenization stride, emitting a boolean keep-mask $M$ and exact integer coordinates for the frozen encoder.

== C02: Foveated Sparse Vision Gate

Aligned to a $16 times 16$ ViT patch + $2 times 2$ PatchMerger ($S = 32$ px super-patches), C02 scores every super-patch on CPU in pure contiguous `uint8` arithmetic without `float32` full-frame copies:

1. *Split-Channel Range Pooling:* Compute per-tile $(max - min)$ on the luma-dominant Green channel at stride 2 ($16 times 16$ samples/tile, catching 2 px UI text and hairline borders) and Red/Blue channels at stride 4 ($8 times 8$ samples/tile, catching pure-red/blue status icons on gray chrome):
   $ R_(i,j) = max(R^G_(i,j), R^R_(i,j), R^B_(i,j)), quad M^((0))_(i,j) = bb(I)[R_(i,j) >= tau_r] $
   with default $tau_r = 12$.
2. *Asymmetric 1D Menu-Gap Bridging & Horizontal Margin:* UI buttons and menu bars frequently contain flat interior padding between text glyphs. We fill `False` runs of length $<= 5$ horizontally and $<= 1$ vertically bounded by `True` on both sides, then apply a $plus.minus 1$ tile _horizontal-only_ pad to protect bounding-box edges without vertical token bloat.
3. *Global Layout Anchors:* We pin a sparse anchor grid (`anchor_stride = 6`) plus all four corners so 2D axial RoPE retains global frame geometry.

We evaluate both *Layer-0 pruning* (gating before the first ViT block) and *Layer-4 pruning* (running 4 dense ViT layers for early global mixing before scattering to kept tokens).

== C03: Event-Driven Spectral-Flux Audio Gate

Operating on log-mel spectrograms $X in bb(R)^(T times F)$ ($F = 128$) downsampled to the `AuT` post-Conv2D token rate ($12.5 "Hz"$, $80 "ms/token"$):

1. *Sub-Band Peak Energy vs. Adaptive Noise Floor:* Rather than full-spectrum mean energy (which dilutes narrowband speech formants and UI clicks across 128 bins), we compute the 85th-percentile mel bin per frame $e_t = P_85(X_t)$ and compare against the clip's 10th-percentile floor $e_"floor" = P_10(e)$:
   $ A^"eng"_t = bb(I)[e_t - e_"floor" >= delta_e] $
2. *Half-Wave Rectified Spectral Flux:* Catches sharp percussive onsets and quiet consonant attacks:
   $ f_t = sqrt(1 / F sum_(k=1)^F max(0, X_(t,k) - X_(t-1,k))^2), quad A^"flux"_t = bb(I)[f_t >= tau_f] $
3. *Attack/Release Halo & Ambient Anchors:* We dilate $A_t = A^"eng"_t or A^"flux"_t$ by $plus.minus h$ tokens ($h = 2$, $plus.minus 160 "ms"$) and pin periodic background anchors every `bg_stride = 6` frames plus endpoints $(0, T - 1)$. Kept tokens receive their exact original integer timestamps $t$ into the frozen sinusoidal positional encoding.

== C06: Codec + Fovea Delta-Video & Cached-KV

Streaming desktop and video perception breaks naive frame differencing in three classic ways: (a) tiny UI badges ($14 times 48$ px) are diluted below patch-mean $L_2$ thresholds; (b) slow opacity fades stay below per-frame thresholds when diffed against $z_(t-1)$; and (c) scrolling invalidates 90%+ of patches. C06 resolves all three in a unified "Codec + Fovea" front-end:

1. *Super-Patch Motion Compensation:* Downsample frames to 1 mean RGB pixel per $32 times 32$ super-patch ($< 0.1 "ms"$) and search axial scroll/pan shifts $(d y, d x) in [-4, 4]$ via SAD (accepting shifts that cut SAD by $>= 25%$). Only the newly uncovered border strip and residual changes are marked dirty.
2. *Dual-Criterion Anti-Drift Gate vs. $z_"ref"$:* Every P-frame is diffed against the _last emitted reference buffer_ $z_"ref"$ (updating $z_"ref"$ _only_ at emitted super-patches, never overwriting un-emitted tiles with $z_(t-1)$). A super-patch fires if _either_ patch RMS $L_2 >= 0.045$ _or_ at least $24$ pixels inside the $32 times 32$ tile exceed per-pixel max-channel diff $>= 0.18$ (a zero-sort $O(N)$ equivalent of p95 gating).
3. *I-Frame Cached-KV Cross-Attention:* On Frame 0 (I-frame), the 27-layer ViT runs once and caches $(K_ell, V_ell)$ per layer. On any subsequent P-frame delta or _query-time foveal crop_ from a cold ring buffer, PatchEmbed, QKV, projection, and MLP execute strictly on the $N_Delta$ active tokens, scatter-update $(K_"ref", V_"ref")$ at changed slots, and compute:
   $ "Attn"_ell (Q_Delta, K_"ref", V_"ref") = "SDPA"(Q_Delta, K_"ref", V_"ref") $
   This replaces $O(N^2)$ dense attention with $O(N_Delta dot N_"ref")$ cross-attention while giving every sparse token _exact full-frame context_.

= Experimental Setup

All GPU benchmarks were executed on a single *NVIDIA A100-SXM4-40GB* using *real frozen BF16 production encoder weights* with CUDA-event timing (reporting GPU compute and gating overhead separately):
- *Vision & Video (C02, C06):* 27-layer `Qwen4-35B-A3B` Vision Transformer (`vision.safetensors`, ~853 MiB BF16, $16 times 16$ patch + $2 times 2$ PatchMerger $arrow.r 2048$-d output, 2D axial RoPE) on real 4K/1440p and 1080p _ScreenSpot-Pro_ desktop GUI screenshots.
- *Audio (C03):* 32-layer `AuT` audio encoder (`audio.safetensors`, $d = 1280$, 20 heads, `proj1/proj2` $arrow.r 2048$-d output, $12.5 "Hz"$) across five realistic acoustic regimes spanning 30s to 300s (375 to 3,750 tokens).

Fidelity is measured directly against the _exact dense encoder output_ via 2048-d cosine similarity on ground-truth target UI icons (C02/C06), active acoustic event frames (C03), and injected/scrolled video needles (C06).

= Results

== 4K Foveated Sparse Vision (C02)

Iterative hypothesis search (`c02-t001` through `c02-t006`) on 32 dev and 68 unseen 4K ScreenSpot-Pro screenshots established that split-channel `uint8` range (`G@s2`, `R,B@s4`) + 1D horizontal gap bridging (`max_h_gap=5`, `h_pad=1`) achieves *100.0% center recall* (`68/68` unseen), *98.53% full bbox recall*, and *10.47 ms* mean CPU gating time (eliminating the aliasing failures of stride-4 luma and the 163 ms cost of stride-1 full-RGB).

On real 4K A100 evaluation ($n = 16$ full-resolution screenshots, Table 1 & Figure 2), *Sparse L0 (`c02-t006`)* cuts end-to-end latency from *653.8 ms to 317.0 ms (2.06× speedup)* at *61.6%* tokens with *100%* target hit rate and *0.9773* target cosine. Tightening thresholds (*Sparse L0 Tight*) reaches *2.92× speedup* (`223.8 ms`, `48.5%` tokens) while maintaining *100%* target hit rate and *0.9430* target cosine. Running 4 dense layers before pruning (*L4*) improves all-token cosine (`0.8959 → 0.9132`) at modest latency cost (`1.77×` vs `2.06×`).

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    stroke: 0.4pt + luma(190),
    inset: 4.0pt,
    fill: (x, y) => if y == 0 { rgb("#F1F5F9") } else { none },
    [*Arm (4K, $n=16$)*], [*Kept*], [*GPU*], [*Total*], [*Speed*], [*Tgt Cos*],
    [Dense 27L ViT], [100.0%], [653.8 ms], [653.8 ms], [1.00×], [1.0000],
    [Sparse L4 (`t006`)], [61.6%], [349.6 ms], [368.8 ms], [1.77×], [0.9783],
    [*Sparse L0 (`t006`)*], [*61.6%*], [*297.7 ms*], [*317.0 ms*], [*2.06×*], [*0.9773*],
    [Sparse L4 (Tight)], [48.5%], [271.0 ms], [290.0 ms], [2.25×], [0.9427],
    [*Sparse L0 (Tight)*], [*48.5%*], [*204.8 ms*], [*223.8 ms*], [*2.92×*], [*0.9430*],
  ),
  caption: [*C02 real-weight A100 4K ViT benchmark.* All sparse arms achieve *100%* target icon hit rate; Total includes ~19 ms CPU gate.],
) <tbl-c02>

#figure(
  placement: top,
  scope: "parent",
  image("figures/fig2_vision_4k_pareto.svg", width: 96%),
  caption: [*C02 4K ScreenSpot-Pro latency breakdown and speedup–fidelity Pareto frontier.* Layer-0 gating unlocks 2.06×–2.92× wall speedup while preserving 0.943–0.978 target icon cosine.],
) <fig-c02>

== Event-Driven Sparse Audio (C03)

Table 2 and Figure 3 characterize C03 across five clip durations (30s–300s) and duty cycles on the frozen 32-layer `AuT` encoder. Across _every_ scene and threshold, C03 achieves *100.0% active-event recall* and *0.9939–0.9990* event cosine similarity—virtually indistinguishable from dense encoding.

Importantly, C03 exposes a clean systems crossover: on very short 30s clips (375 tokens, 10 ms GPU), Python CPU gating overhead (`1.8–10.1 ms`) masks GPU savings (`0.50×–0.88×`). Past 60s ($>= 750$ tokens), quadratic attention dominates and C03 crosses over into real wall-clock speedups: *1.23×* on continuous dense monologue (`120s`, `76.2%` kept), *1.43×* on meetings (`180s`, `38.8%` kept), and *1.68×* on 5-minute streams (`300s`, `36.9%` kept, cutting total wall time from `48.4 ms` to `28.9 ms`). Moving the 1D gate to a fused CUDA/Triton kernel would eliminate the ~2–9 ms CPU floor and unlock net speedups even on 30s clips.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    stroke: 0.4pt + luma(190),
    inset: 3.8pt,
    fill: (x, y) => if y == 0 { rgb("#F1F5F9") } else { none },
    [*Scene (C03 Tight)*], [*Tokens*], [*Kept*], [*Dense*], [*Sparse*], [*Speed / Cos*],
    [Game SFX (30s)], [375 → 131], [34.9%], [10.0 ms], [11.4 ms], [0.88× / 0.9943],
    [Dialogue (60s)], [750 → 328], [43.7%], [12.0 ms], [11.4 ms], [1.06× / 0.9950],
    [Monologue (120s)], [1500 → 1143], [76.2%], [20.2 ms], [16.4 ms], [1.23× / 0.9986],
    [Meeting (180s)], [2250 → 874], [38.8%], [25.2 ms], [17.6 ms], [1.43× / 0.9946],
    [*Stream (300s)*], [*3750 → 1382*], [*36.9%*], [*48.4 ms*], [*28.9 ms*], [*1.68× / 0.9939*],
  ),
  caption: [*C03 real-weight 32-layer `AuT` A100 benchmark.* Active-event recall is *100.0%* across all scenes. Sparse includes CPU gate.],
) <tbl-c03>

#figure(
  placement: top,
  scope: "parent",
  image("figures/fig3_audio_scaling.svg", width: 96%),
  caption: [*C03 audio latency scaling and crossover behavior.* Quadratic encoder savings overtake CPU gate overhead past 60s, reaching 1.68× wall speedup at 300s with 0.994–0.999 event cosine.],
) <fig-c03>

== Codec + Fovea Delta-Video & Cached-KV (C06)

C06 stress-tests four failure modes of sparse video tokenization on 1080p desktop streams and real screenshots (Table 3 & Figure 4):

1. *Tiny Needle Flash (`scn1`, 14×48 px badge):* Isolated sparse gating (`dual_isolated`) achieves 8.1% tokens but drops needle cosine to *0.8055* due to missing background context. Adding *I-frame Cached-KV cross-attention* (`dual_cached_kv`) simultaneously cuts kept tokens further to *6.31%* (`32,640 → 2,058`, *15.8×* compression), reaches *6.67× total wall speedup* (`1951.5 ms → 292.6 ms`), and restores needle cosine from *0.8055 to 0.9998*.
2. *Slow-Drift Opacity Fade (`scn2`, +8/255/frame):* Diffing against $z_(t-1)$ (`diff_vs_prev`) is *100% blind* (`drift_caught = false`). Diffing against the last emitted reference $z_"ref"$ (`diff_vs_zref`) catches the drift cleanly on *frame 3* at `8.28%` kept tokens.
3. *Vertical Desktop Scroll (`scn3`, 64 px/frame):* Without motion compensation, scrolling collapses sparsity to `89.97%` tokens (`1320 ms`, `1.11×`). Super-patch SAD scroll compensation restores *19.23%* kept tokens (`375.7 ms`, *3.88×* total speedup) with *100%* needle hit and *0.9650* cosine.
4. *Query-Time Foveal NIAH (`scn4`, $n=8$ real screenshots):* Re-encoding only a queried target crop from a cold ring buffer at exact 2D RoPE coordinates uses just *1.97%* of dense tokens (*50.8×* compression) and runs *5.71× faster* on average (up to *8.29×*, `156.8 ms → 18.9 ms`). Crucially, isolated foveal encoding suffers severe context loss (*0.7523* mean cosine, dipping to *0.5206* on dense IDEs), whereas *Cached-KV Fovea* achieves *0.9999 mean target cosine* across all 8 screenshots (`0.9999–1.0000`).

#figure(
  table(
    columns: (auto, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    stroke: 0.4pt + luma(190),
    inset: 3.8pt,
    fill: (x, y) => if y == 0 { rgb("#F1F5F9") } else { none },
    [*C06 Scenario / Arm*], [*Kept*], [*Total*], [*Speed*], [*Fidelity*],
    [Needle: Dense (16f)], [100.0%], [1951.5 ms], [1.00×], [cos 1.0000],
    [Needle: Dual Iso], [8.14%], [471.8 ms], [4.14×], [cos 0.8055],
    [*Needle: Dual + KV*], [*6.31%*], [*292.6 ms*], [*6.67×*], [*cos 0.9998*],
    [Drift: vs $z_(t-1)$], [8.09%], [436.3 ms], [4.48×], [MISSED (-1)],
    [*Drift: vs $z_"ref"$*], [*8.28%*], [*439.6 ms*], [*4.44×*], [*Caught f=3*],
    [Scroll: No MComp], [89.97%], [1320.0 ms], [1.11×], [cos 0.9992],
    [*Scroll: MComp*], [*19.23%*], [*375.7 ms*], [*3.88×*], [*cos 0.9650*],
    [Fovea: Isolated ($n=8$)], [~4.8%], [18.6 ms], [6.08×], [cos 0.7523],
    [*Fovea: Cached KV*], [*1.97%*], [*19.9 ms*], [*5.71×*], [*cos 0.9999*],
  ),
  caption: [*C06 1080p Delta-Video & Query-Time Fovea A100 benchmarks.* Cached-KV cross-attention turns lossy isolated crops (0.75–0.81) into near-exact representations (0.9998–0.9999).],
) <tbl-c06>

#figure(
  placement: top,
  scope: "parent",
  image("figures/fig4_video_codec_fovea.svg", width: 98%),
  caption: [*C06 Codec + Fovea ablations.* (A) Cached-KV recovers 0.9998 needle cosine at 6.67× speedup. (B) Motion compensation prevents scroll collapse (90% → 19% tokens). (C) Cached-KV lifts query-time foveal cosine from 0.7523 to 0.9999 across all 8 real screenshots at 1.97% tokens.],
) <fig-c06>

= Discussion, Limitations, and Scope

*Why Cached-KV Matters So Much.* A striking empirical finding of this work is that _isolated_ pre-backbone pruning fails silently at extreme sparsity (`<10%` tokens): even when the exact target patch is retained with exact 2D RoPE coordinates, stripping away surrounding tokens shifts LayerNorm statistics and self-attention value aggregation, dropping target cosine to `0.52–0.81`. Attending $Q_Delta$ against a cached I-frame $(K_"ref", V_"ref")$ completely eliminates this shift (`0.9998–0.9999` cosine) at virtually identical latency (`19.9 ms` vs `18.6 ms`), because QKV/MLP compute still scales strictly with $N_Delta$.

*Limitations (v1 Scope).* This v1 report establishes pre-backbone speedup, target/event recall, and 2048-d encoder representation preservation on frozen production weights. Two natural next steps for v2 are: (1) end-to-end downstream VLM/Omni accuracy evaluation (e.g., ScreenSpot-Pro click accuracy, ChartQA, MMAU, and multi-frame video QA) with sparse gates enabled in-loop; and (2) fusing the CPU `uint8`/mel gates into native GPU/Triton kernels to remove the 2–19 ms gating floor on short audio clips and 1080p frames.

= Reproducibility

All standalone gate modules (`sparse_vision_gate.py`, `sparse_audio_gate.py`, `delta_video_gate.py`), real-weight A100 benchmark harnesses, figure generation scripts (`generate_figures.py`), and raw JSON ledgers are released under MIT license at `https://github.com/qt715/papers/tree/main/sparse-multimodal-tokenizers`.

#v(0.4em)
= References
#set text(size: 8.1pt)
- Bolya et al. (2023). _Token Merging: Your ViT But Faster_. ICLR 2023.
- Chen et al. (2024). _An Image is Worth 1/2 Tokens After Layer 2: Plug-and-Play Inference Acceleration for Large Vision-Language Models (FastV)_. ECCV 2024.
- Su et al. (2024). _RoFormer: Enhanced Transformer with Rotary Position Embedding_. Neurocomputing.
- Li et al. (2025). _ScreenSpot-Pro: GUI Grounding for Professional High-Resolution Computer Use_.

]
