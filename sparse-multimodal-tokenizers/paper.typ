#set page(
  paper: "us-letter",
  margin: (x: 0.70in, y: 0.72in),
  numbering: "1",
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8pt, fill: luma(110))
      Sparse Multimodal Tokenizers & SMuT-Omni v2.3 #h(1fr) sxlvia (`qt715`)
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
  #text(font: "DejaVu Sans", size: 14.5pt, weight: "bold", fill: rgb("#0F172A"))[
    Sparse Multimodal Tokenizers & SMuT-Omni v2.3: \
    From Training-Free Pre-Backbone Gating to a Unified Streaming \
    Multimodal Temporal-Spatial Encoder
  ]
  #v(0.55em)
  #text(font: "DejaVu Sans", size: 10pt, weight: "medium")[sxlvia (`github.com/qt715/papers`)] \
  #text(size: 8.4pt, fill: luma(90))[Technical Report v2.3 · December 2026 · DOI: `10.5281/zenodo.25544102` (v1: `25544103`) · A100 + RTX 5090 Ledgers]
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
  Dense multimodal encoders waste the majority of their compute encoding uniform UI backgrounds, acoustic silence, and static video regions before a single token reaches the language backbone. Existing token-pruning methods typically discard tokens inside late Transformer layers—after quadratic attention has already been paid—or require retraining. In *Part I*, we present a unified family of _training-free, pre-backbone sparse multimodal tokenizers_ that gate redundant tokens _before_ encoder self-attention while preserving exact positional geometry (2D axial RoPE and exact timestamps) and representation fidelity on frozen BF16 production encoders (`27L` `Qwen4-35B-A3B` ViT and `32L` `AuT`) on an NVIDIA A100-SXM4-40GB:
  (1) *Foveated Sparse Vision (C02)*: *2.06×–2.92×* end-to-end 4K GUI encoding speedup (`653.8 ms → 317.0 / 223.8 ms`) with *100%* target-icon hit rate and *0.9773* output cosine similarity (`98.5%` full bounding-box recall on 68 unseen 4K ScreenSpot-Pro screenshots);
  (2) *Event-Driven Sparse Audio (C03)*: *50%–65%* token reduction across 30s–300s scenes with *100%* active-event recall, *0.994–0.999* cosine similarity, and up to *1.68×* wall-clock speedup; and
  (3) *Codec + Fovea Delta-Video with Cached-KV Cross-Attention (C06)*: *15.8×* token compression (`6.3%` retained) and *6.67×* end-to-end 1080p video speedup at *0.9998* needle cosine, *3.88×* scroll speedup via super-patch motion compensation, anti-drift detection against emitted references, and *50.8×* token compression (`1.97%` tokens, *5.71×* mean / *8.29×* peak speedup) at *0.9999* target cosine for query-time foveal retrieval.
  In *Part II*, we elevate these primitives into *SMuT-Omni v2.3*, a single *419.94M*-parameter unified streaming multimodal encoder (excluding the ~30.6M PatchMerger) that replaces both separate encoders (`1059.56M → 419.94M`, *2.52×* smaller) via a 21L-local / 6L-global hybrid trunk with *135.53×* visual KV compression (`7.14 MiB` at 1080p; `28.37 MiB` at 4K, at `active_frac=0`), global+local 2D axial RoPE with `shift_size=0` preserving exact *0.0* local-trunk drift on 1-tensor P-frames, and strictly causal ConvNeXt local-delta stems (`ConvNeXtAudioStem2D` with causal-time `GRN2D`, plus modular bias-free `(2+1)D` relative-delta video and overlapping image stems reserved for v3 training). Evaluated head-to-head on an NVIDIA RTX 5090, SMuT-Omni v2.3 delivers *4.23×* (1080p, `31.88 FPS`), *5.92×* (1440p, `18.58 FPS`), and *8.86×* (4K, `6.80 FPS`) P-frame speedup (5% dirty windows) over dense Qwen4 ViT, lifts post-merger UI/OCR cosine (`max_side=1024`, `val=32`) from *0.7427* (v2.1) and *0.7878* (v2.2) to *0.8269*, improves `768×1344` pre-merger visual-prototype self-retrieval on ScreenSpot-Pro from `12.50%` to *22.50%* (`4.17% → 20.83%` on 4K-source frames) and PE-Spatial 3D ridge-probe $R^2$ from `27.41%` to *59.43%* (*2.17×* retention of its auxiliary 3D teacher), runs real 1080p GUI streaming (36.23% dirty) at *20.56 FPS* (*2.61×*, `0.0` local-trunk clean-region drift), and achieves *0.74069* validation / *74.80%* LibriSpeech AuT cosine (*451.1×* full / *30.5×* 640 ms streaming RTF, `0.0` local-trunk past-window drift) while training only `7.35M` audio parameters on the `412.59M` frozen non-audio weights.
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

= SMuT-Omni v2.3: Unified Streaming Multimodal Encoder

Part I demonstrated that pre-backbone sparse gating and cached-KV cross-attention eliminate redundant compute on frozen dense encoders. However, production multimodal agents still pay two architectural penalties: (a) maintaining two separate full-attention encoders—`415.89M` ViT + `643.66M` 32L AuT (`1059.56M` combined); and (b) dense all-layer KV storage (`968.2 MiB` per 1080p frame; `3844.3 MiB` at 4K). *SMuT-Omni v2.3* (`smut_arch_vit.py`) resolves both by fusing vision, audio, and streaming video into a single *419.94M*-parameter encoder (*2.52×* parameter reduction).

== Hybrid Local-Global Trunk & 135.53× KV Compression

SMuT-Omni retains the 27-layer depth and `d_model = 1152` (16 heads, MLP ratio `4304 / 1152`) of the teacher ViT so that all 27 layers warm-start cleanly, but splits attention into *21 local window layers* (`window_size = 8`) followed by *6 global full-attention layers* with `2×2` static spatial pooling (`static_pool_stride = 2`) and 4-bit group-64 KV quantization (`kv_quant_bits = 4`, `kv_group_size = 64`). Because cached KV state is needed only at the 6 global layers over pooled C02-kept slots ($N_"kv" = N_"dense" / 8$ at `active_frac = 0.0`, where all 50% C02-kept patches are static and `2×2` pooled), per-frame visual KV drops by *135.53×*: from `968.20 MiB` to *7.14 MiB* at 1080p (`1020` slots) and from `3844.34 MiB` to *28.37 MiB* at 4K (`4050` slots).

== Global+Local 2D Axial RoPE vs. Shifted Windows

Applying `shift_size = 4` (Swin-style alternating shifted windows) improves spatial continuity over unshifted windows, but breaks exact local-window isolation: modifying a single dirty window in a P-frame leaks across shifted window boundaries on alternating layers, invalidating the 1-tensor zero-drift streaming fast path. Instead, SMuT-Omni v2.3 equips *both* the 21 local window layers and the 6 global layers with *2D axial Rotary Position Embeddings (2D RoPE)* while keeping `shift_size = 0` (and `disable_shift = True` on audio spectrograms). Global layers provide full-frame receptive fields with exact 2D relative coordinates, while `shift_size = 0` guarantees exact `0.0` local-trunk drift (`local_out`, prior to the 6 bidirectional global layers) on untouched windows during P-frame updates.

== ConvNeXt Local-Delta Stems (v2.3)

Pure linear patch projection lacks local spectral-temporal and sub-patch inductive bias. SMuT-Omni v2.3 introduces three lightweight ConvNeXt-V2-style front-end stems (`smut_arch_vit.py`), verified by 10 deterministic CPU unit tests (`test_smut_arch.py`):
1. *`ConvNeXtAudioStem2D` (`5.87M` params, active in v2.3 checkpoint):* Maps `(F=128, T)` mel-spectrograms to `16×8` patches (`d=256`, 2 depthwise-separable blocks with `(5, 7)` kernels) using _strictly left-only causal padding_ along time and *causal-time Global Response Normalization (`GRN2D`)*—normalizing channel $L_2$ energy across frequency at each time step independently rather than across future frames. Unit tests verify exact `0.0` future leakage and `<= 1e-5` parity between full-clip encoding and chunked ring-buffer streaming.
2. *`ConvNeXtVideoDeltaBlock` (`1.02M` params, modular v3 stem):* A bias-free `(2+1)D` causal relative-delta temporal mixer (`kernel = 3`, `d = 256`, LayerScale init `1e-3`) operating on relative differences $(x_(t - tau) - x_t)$ through bias-free projections and `GELU(0) = 0`, guaranteeing exact `0.0` drift on temporally static patches both at initialization and after training while capturing motion deltas on changing tiles.
3. *`ConvNeXtImagePatchStem2D` (`2.51M` params, modular v3 stem):* Optional overlapping depthwise stem (`d = 128`, 2 blocks) for sub-patch edge and glyph preservation.

*Parameter Accounting.* The benchmarked v2.3 checkpoint (`419.94M` params, excluding the ~30.6M PatchMerger) enables `ConvNeXtAudioStem2D` while keeping the frozen Qwen4 vision patch embedder: `412.59M` frozen non-audio params (`411.41M` 27L trunk + `1.18M` PE-Spatial projection + `0.001M` vision modality embed) plus `7.35M` trainable audio params (`5.87M` `ConvNeXtAudioStem2D` + `1.48M` `audio_out_proj` + `0.001M` audio modality embed). Enabling both optional v3 stems (`+1.02M` video delta, `+2.51M` image stem) brings the full architecture to `423.47M`.

== Query-Conditioned Auto-Fovea & Guarded Streaming KV

An architectural query-conditioned auto-fovea module (`foveal_head.py`, verified by its standalone CPU self-test and reserved for v3 end-to-end VLM training) scores coarse global tokens against a text query to select high-resolution crops without a second pass. For long-horizon streaming, we evaluate staleness-guarded KV refresh (`code/smut_v2/staleness_guard.py`) in a controlled synthetic `2L, d=32, 12×20` 100-frame simulation: periodic guarded refresh cuts 100-frame $L_2$ KV drift from `5.2079` (naive KV) down to *0.2435* (*21.4×* lower).

= SMuT-Omni v2.3 Ablations & RTX 5090 Benchmarks

All Part II training and head-to-head benchmarks were executed on an *NVIDIA GeForce RTX 5090* against the same frozen production `Qwen4-35B-A3B` ViT (`415.89M`) and 32-layer `AuT` (`643.66M`) teachers. Both teacher and student ran in the same benchmark process on the same GPU for apples-to-apples latency ratios.

== Post-Merger UI/OCR & Causal Audio Stem Ablations

Table 4 summarizes two controlled ablations (`results/smut_v23_ablations.json`):
- *Post-Merger UI/OCR Distillation (1600 steps, `max_side=1024`, `max_pixels=786432`):* Distilling directly through the `2×2` PatchMerger (`2048-d` output) on a clean corpus (`train=3200`, `val=32`; 75% OSWorld UI, 25% 2D/3D) shows a monotonic progression: adding local 2D RoPE + `shift=4` (v2.2) lifts `val_cos` from *0.7427* to *0.7878* (`val_mse` `0.00103 → 0.00085`), while extending 2D axial RoPE to *both global and local layers* with `shift_size=0` (v2.3) reaches *0.8269* `val_cos` (`+0.0842` over v2.1, `val_mse = 0.00072`, `pre_cos = 0.9872` on OSWorld val) _and_ restores the exact `0.0` local-trunk drift 1-tensor P-frame fast path.
- *Frozen-Trunk Causal Audio Distillation (1200 steps, 138.1 s):* Starting from the `0.8269` v2.3 vision checkpoint, we freeze all `412.59M` non-audio parameters and preserve all `merger.*` tensors bit-for-bit, training only the `7.35M` audio parameters (`ConvNeXtAudioStem2D` + `audio_mod_embed` + `audio_out_proj`). Validation AuT cosine reaches *0.74069* (`74.80%` on 52 LibriSpeech clips), matching or edging out 1000-step full-trunk joint v2.1 linear audio (`0.73772` val / `74.82%` LibriSpeech) without perturbing a single vision weight.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    stroke: 0.4pt + luma(190),
    inset: 3.6pt,
    fill: (x, y) => if y == 0 { rgb("#F1F5F9") } else { none },
    [*Ablation Variant*], [*Steps*], [*Val Cos*], [*Val MSE / Drift*], [*1-Tensor Local P-Frame*],
    [v2.1 UI/OCR (No RoPE, `shift=0`)], [1600], [0.7427], [0.00103], [0.0 local drift],
    [v2.2 UI/OCR (Local RoPE, `shift=4`)], [1600], [0.7878], [0.00085], [Broken (leak)],
    [*v2.3 UI/OCR (Glob+Loc RoPE, `s=0`)*], [*1600*], [*0.8269*], [*0.00072*], [*0.0 local drift*],
    [v2.1 Audio (Linear, joint trunk)], [1000], [0.7377], [local drift 0.0], [Vision modified],
    [*v2.3 Audio (ConvNeXt, frozen trunk)*], [*1200*], [*0.7407*], [*local drift 0.0*], [*Vision bit-exact*],
  ),
  caption: [*SMuT-Omni v2.3 architecture ablations (RTX 5090).* UI/OCR runs use `max_side=1024`, `val=32`; global+local 2D RoPE with `shift=0` beats `shift=4` by `+0.0391` cosine while preserving exact 1-tensor local-trunk streaming. `ConvNeXtAudioStem2D` matches full-trunk linear audio with only `7.35M` trainable params.],
) <tbl-v23-abl>

== Head-to-Head RTX 5090 Evaluation

Table 5 and Figure 5 report the complete head-to-head RTX 5090 benchmark (`results/smut_v23_rtx5090_bench.json`):
- *Resolution Scaling & KV Cache (5% synthetic dirty windows):* SMuT-Omni v2.3 achieves *4.23×* P-frame speedup at 1080p (`132.51 → 31.36 ms`, `31.88 FPS`), *5.92×* at 1440p (`318.53 → 53.81 ms`, `18.58 FPS`), and *8.86×* at 4K (`1302.67 → 147.08 ms`, `6.80 FPS`), with *135.53×* smaller visual KV (`7.14 / 12.61 / 28.37 MiB` at `active_frac=0`).
- *Pre-Merger Visual-Prototype Self-Retrieval (ScreenSpot-Pro, $n=40$, 24 4K-source):* All frames are resized to `768×1344` (`48×84` patches) and evaluated without the PatchMerger (`1152-d` pre-merger tokens) by matching a ground-truth bbox's pooled visual prototype against the same image perturbed with `+3%` Gaussian noise (a visual-feature robustness proxy, not text-to-GUI VLM grounding). SMuT-Omni v2.3 lifts hit rate from `12.50%` to *22.50%* overall (*1.8×*) and from `4.17%` to *20.83%* on the 4K-source subset (*5.0×*).
- *PE-Spatial 3D Ridge Probe ($n=32$ fit / $n=32$ test at `384×384`):* Fitting a linear ridge regressor (`lam=1.0`) to predict frozen `PE-Spatial-L14-448` features yields *88.33%* cosine / *59.43%* $R^2$ vs. `78.32%` / `27.41%` for Qwen4 base ViT (*2.17×* $R^2$). Because `PE-Spatial-L14-448` was an auxiliary teacher (`pe_weight=0.75`) during SMuT distillation (and not for Qwen4), this measures multi-teacher 3D feature retention rather than unsupervised superiority.
- *Real Multi-Frame GUI Streaming (42 transitions, 36.23% mean dirty windows):* *20.56 FPS* (`48.64 ms`) vs. `7.87 FPS` (`127.01 ms`, *2.61×* speedup) with exact *0.0* local-trunk clean-region drift (`local_out`).
- *LibriSpeech Audio (52 clips):* *74.80%* AuT cosine at *451.1×* real-time full-clip (`22.17 ms` / 10 s) and *30.5×* real-time 640 ms chunked streaming (`20.95 ms`) with exact *0.0* local-trunk past-window drift (`local_out`). Note that `encode_audio_pframe` currently re-runs `audio_stem` over the rolling 10 s buffer rather than incremental `forward_stream`, explaining the small gap between 10 s and 640 ms latency.

#figure(
  table(
    columns: (auto, auto, auto, auto),
    align: (left, right, right, right),
    stroke: 0.4pt + luma(190),
    inset: 3.5pt,
    fill: (x, y) => if y == 0 { rgb("#F1F5F9") } else { none },
    [*RTX 5090 Metric*], [*Qwen4 ViT + AuT*], [*SMuT-Omni v2.3*], [*Gain / Delta*],
    [Encoder Params], [1059.56M], [*419.94M*], [*2.52× smaller*],
    [1080p P-Frame (5% dirty)], [132.51 ms (7.55 FPS)], [*31.36 ms (31.88 FPS)*], [*4.23× faster*],
    [1440p P-Frame (5% dirty)], [318.53 ms (3.14 FPS)], [*53.81 ms (18.58 FPS)*], [*5.92× faster*],
    [4K P-Frame (5% dirty)], [1302.67 ms (0.77 FPS)], [*147.08 ms (6.80 FPS)*], [*8.86× faster*],
    [KV Cache (1080p / 4K)], [968.2 / 3844.3 MiB], [*7.14 / 28.37 MiB*], [*135.53× smaller*],
    [Proto Retr. All / 4K-src], [12.50% / 4.17%], [*22.50% / 20.83%*], [*1.8× / 5.0×*],
    [PE-Spatial 3D Cos / $R^2$\*], [78.32% / 27.41%], [*88.33% / 59.43%*], [*2.17× $R^2$*],
    [GUI Stream (42 trans.)], [127.01 ms (7.87 FPS)], [*48.64 ms (20.56 FPS)*], [*2.61×, 0.0 local drift*],
    [LibriSpeech (52 clips)], [8.47 ms (1180.5× RTF)], [*74.80% cos, 451.1× RTF*], [30.5× stream, 0.0 local],
  ),
  caption: [*SMuT-Omni v2.3 vs. separate Qwen4 ViT + 32L AuT on NVIDIA RTX 5090.* All latencies measured head-to-head on the same GPU (`results/smut_v23_rtx5090_bench.json`). Proto Retr. = `768×1344` pre-merger visual-prototype self-retrieval; \*PE-Spatial-L14 was an auxiliary distillation teacher for SMuT.],
) <tbl-v23-bench>

#figure(
  placement: top,
  scope: "parent",
  image("figures/fig5_smut_v23_omni.svg", width: 99%),
  caption: [*SMuT-Omni v2.3 RTX 5090 benchmarks & ablations.* (A) 4.23×–8.86× P-frame speedup (5% dirty windows) across 1080p–4K with 135.53× KV compression. (B) Global+local 2D RoPE (`shift=0`) reaches 0.8269 post-merger UI/OCR cosine (`max_side=1024`, `val=32`) while preserving exact 0.0 local-trunk drift. (C) `768×1344` pre-merger visual-prototype self-retrieval, PE-Spatial 3D ridge-probe retention (\*auxiliary teacher), and frozen-trunk ConvNeXt LibriSpeech AuT cosine (74.80%, teacher ref = 100%) in a single 419.94M encoder.],
) <fig-v23>

== Multi-Session Concurrent Throughput (`N = 1..128` CUA Agents)

Because `shift_size = 0` isolates every `8×8` window across all 21 local layers, a serving scheduler can pack dirty windows from $N$ concurrent CUA sessions into a single flat GEMM batch $[sum_i N^"dirty"_i, 64, 1152]$. Table 6 reports live RTX 5090 throughput (`results/smut_v23_throughput_n1_to_128_rtx5090.json`, `eval_3way_vlm_and_throughput.py`). Dense Qwen4 ViT saturates at batch 1 (`9.07 → 9.58 FPS` at 1080p; `0.89 → 0.90 FPS` at 4K) and would require `121.03 GiB` (1080p) or `480.54 GiB` (4K) to cache KV across 128 sessions. SMuT-Omni v2.3 sustains *307.4–454.3 FPS* (1080p, 5% dirty) and *46.6 FPS* (36% dirty) across 128 sessions in *3.13 GiB* total state (`0.89 GiB` 6L INT4 KV + `2.24 GiB` BF16 `local_out`), and *86.1–111.2 FPS* at 4K (5% dirty; `12.8 FPS` at 36% dirty) in *12.45 GiB* total state (`3.55 GiB` KV + `8.90 GiB` `local_out`). Note that this measures the 21L packed local trunk; scaling the 6 global cross-attention layers to 128+ 4K sessions additionally requires dirty-query-only global updates.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    stroke: 0.4pt + luma(190),
    inset: 3.4pt,
    fill: (x, y) => if y == 0 { rgb("#F1F5F9") } else { none },
    [*Encoder / Concurrency*], [*1080p FPS*], [*4K FPS*], [*1080p State*], [*4K State*],
    [Qwen4 ViT (dense, B=1–4)], [9.07–9.58], [0.89–0.90], [121.0 GiB (128×)], [480.5 GiB (128×)],
    [SMuT v2.3 21L (`N=8`, 5% dirty)], [*454.3*], [*111.2*], [0.20 GiB], [0.78 GiB],
    [SMuT v2.3 21L (`N=128`, 5% dirty)], [*307.4*], [*86.1*], [*3.13 GiB*], [*12.45 GiB*],
    [SMuT v2.3 21L (`N=128`, 36% dirty)], [*46.6*], [*12.8*], [*3.13 GiB*], [*12.45 GiB*],
  ),
  caption: [*Measured RTX 5090 multi-session concurrent throughput (`N=1..128`).* Packed dirty-window batching sustains 32×–96× higher 21L local-trunk FPS at 5% dirty (4.9×–14.2× at 36% dirty) while fitting 128 sessions' KV + `local_out` state inside 3.13–12.45 GiB.],
) <tbl-v23-throughput>

== End-to-End 3-Way VLM Evaluation (Zero-Shot Drop-In Diagnosis)

To test whether the 1600-step distilled SMuT-Omni v2.3 checkpoint (`val_cos = 0.8269`) can drop into a *frozen* 35B LLM without end-to-end VLM co-training, we added native 2D axial RoPE to `zinfer`'s `encode_patches_smut_omni` (verified at `cos = 0.9827`, `mse = 0.000037` vs. PyTorch) and ran a 3-way apples-to-apples benchmark on GPU 1 across 75 held-out multimodal tasks (`25` WebClick GUI, `25` ChartQA, `25` MathVista; official Qwen Thinking-ON `temp = 1.0`, `top_p = 0.95`, `top_k = 20`; `results/smut_v23_3way_vlm_eval.json`).

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    stroke: 0.4pt + luma(190),
    inset: 3.3pt,
    fill: (x, y) => if y == 0 { rgb("#F1F5F9") } else { none },
    [*VLM Arm (RTX 5090, $n=75$)*], [*WebClick*], [*ChartQA*], [*MathVista*], [*Overall*], [*Wall*],
    [*Qwen4-35B + Native ViT* (`zinfer`)], [*100.0%*], [*84.0%*], [*84.0%*], [*89.33%*], [*88.3 s*],
    [Qwen3-Omni-30B-Think (`llama.cpp`)], [24.0%], [76.0%], [76.0%], [58.67%], [146.1 s],
    [Qwen4-35B + SMuT v2.3 (0-shot swap)], [4.0%], [8.0%], [48.0%], [20.00%], [384.1 s],
  ),
  caption: [*End-to-end 3-way VLM benchmark (`n=25` per suite, `temp=1.0`).* Zero-shot swapping a `0.8269`-cosine distilled encoder into a frozen 35B LLM preserves coarse visual math (`48.0%` MathVista) but blurs fine OCR/GUI glyphs, revealing the fidelity threshold for frozen-LLM drop-in.],
) <tbl-v23-3way>

*Key Diagnostic Finding:* Inspection of Arm 2 traces shows the frozen 35B LLM accurately perceives global layout, chart structure, colors, and UI dialogs (`48.0%` MathVista), but fine character glyphs are garbled (`"Lithuania"` read as `"Tird uamnig"`, `"Clear"` as `"Seer"`), causing ChartQA (`8.0%`) and pixel-exact WebClick (`4.0%`) to collapse and inflating median reasoning length (`2943` vs. `193` tokens on ChartQA). This establishes a concrete empirical threshold: `0.8269` post-merger cosine is insufficient for zero-shot frozen-LLM OCR/GUI drop-in—reaching native ViT accuracy (`89.33%`) requires either (a) `>= 0.96` post-merger cosine via longer high-resolution OCR/chart distillation with `ConvNeXtImagePatchStem2D`, or (b) lightweight end-to-end VLM SFT / projector co-adaptation with SMuT-Omni v2.3 in-loop.

= Discussion, Limitations, and Scope

*Why Cached-KV Matters So Much.* A striking empirical finding of Part I is that _isolated_ pre-backbone pruning fails silently at extreme sparsity (`<10%` tokens): even when the exact target patch is retained with exact 2D RoPE coordinates, stripping away surrounding tokens shifts LayerNorm statistics and self-attention value aggregation, dropping target cosine to `0.52–0.81`. Attending $Q_Delta$ against a cached I-frame $(K_"ref", V_"ref")$ completely eliminates this shift (`0.9998–0.9999` cosine) at virtually identical latency (`19.9 ms` vs `18.6 ms`), because QKV/MLP compute still scales strictly with $N_Delta$.

*Post-Merger UI/OCR Tradeoff.* Optimizing v2.3 directly on post-merger `2048-d` UI/OCR features (`pre_cos = 0.9872` on OSWorld val) rather than raw pre-merger tokens trades ScreenSpot-Pro 1080p pre-merger teacher cosine (`0.8937` in v2.1 vs. `0.8059` in v2.3, recorded in `results/smut_v23_ablations.json`) for a *2.25×* jump in pre-merger visual-prototype self-retrieval (`10.0% → 22.5%` overall, `8.33% → 20.83%` on 4K-source frames). Full text-conditioned VLM grounding with the trained PatchMerger in-loop remains to be evaluated in v3.

*Audio Speed vs. Unification Tradeoff.* Because SMuT-Omni routes `16×8` mel patches through the shared 27-layer `d=1152` trunk and `encode_audio_pframe` currently re-runs `audio_stem` over the rolling 10 s buffer rather than incremental `forward_stream`, its 10 s audio latency (`22.17 ms`, `451.1×` RTF) is slower than the standalone 32L AuT (`8.47 ms`, `1180.5×` RTF), and 640 ms chunked streaming runs at `30.5×` real-time (`20.95 ms`). Even so, `>30×` real-time leaves ample headroom for live voice agents while eliminating the entire `643.66M`-parameter dedicated audio encoder, and wiring incremental `forward_stream` into `encode_audio_pframe` will cut chunked latency further.

*Hardware Scope & Remaining v3 Work.* Part I (C02/C03/C06) was measured on an A100-SXM4-40GB; Part II (SMuT-Omni v2.3) was measured head-to-head against the same frozen teachers on an RTX 5090 (each comparison is strictly same-GPU). Remaining next steps for v3 are: (1) full end-to-end VLM/Omni LLM-in-the-loop benchmarks (ScreenSpot-Pro text-to-GUI grounding, ChartQA, DocVQA, MMAU, ASR WER, and long-horizon video QA) with SMuT-Omni v2.3 + PatchMerger wired into the language backbone; (2) wiring incremental `ConvNeXtAudioStem2D.forward_stream` into `encode_audio_pframe` and fusing the CPU `uint8`/mel gates and 4-bit KV scatter-update into native CUDA/Triton kernels; and (3) training the modular `ConvNeXtVideoDeltaBlock` (`+1.02M`), `ConvNeXtImagePatchStem2D` (`+2.51M`), and `QueryConditionedFoveaHead` on multi-frame temporal and high-res UI datasets.

= Reproducibility

All Part I gate modules (`sparse_vision_gate.py`, `sparse_audio_gate.py`, `delta_video_gate.py`), Part II unified encoder & distillation code (`code/smut_arch/`: `__init__.py`, `smut_arch_vit.py`, `foveal_head.py`, `distill_smut_arch.py`, `distill_smut_omni.py`, `distill_smut_v21_post_merger_ui_ocr.py`, `align_smut_patch_merger.py`, `bench_smut_omni_vs_qwen4.py`, `test_smut_arch.py` — 10/10 CPU tests passing with zero hardcoded local paths; plus `code/smut_v2/`: `__init__.py`, `compressed_kv_cache.py`, `staleness_guard.py`, `bench_smut_v2_harnesses.py`), figure generation (`generate_figures.py`), and verified A100 + RTX 5090 JSON ledgers are released under MIT license at `https://github.com/qt715/papers/tree/main/sparse-multimodal-tokenizers`.

#v(0.4em)
= References
#set text(size: 8.1pt)
- Bolya et al. (2023). _Token Merging: Your ViT But Faster_. ICLR 2023.
- Chen et al. (2024). _An Image is Worth 1/2 Tokens After Layer 2: Plug-and-Play Inference Acceleration for Large Vision-Language Models (FastV)_. ECCV 2024.
- Liu et al. (2021). _Swin Transformer: Hierarchical Vision Transformer using Shifted Windows_. ICCV 2021.
- Woo et al. (2023). _ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders (Global Response Normalization)_. CVPR 2023.
- Su et al. (2024). _RoFormer: Enhanced Transformer with Rotary Position Embedding_. Neurocomputing.
- Li et al. (2025). _ScreenSpot-Pro: GUI Grounding for Professional High-Resolution Computer Use_.

]
