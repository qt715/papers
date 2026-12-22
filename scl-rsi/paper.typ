#set page(
  paper: "us-letter",
  margin: (x: 0.68in, y: 0.66in),
  numbering: "1",
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8pt, fill: luma(110))
      SCL-RSI: Sleep-Wake Contrastive Latent Recursive Self-Improvement #h(1fr) sxlvia (`qt715`)
      #v(-4pt)
      #line(length: 100%, stroke: 0.4pt + luma(200))
    ]
  },
)

#set text(font: "DejaVu Serif", size: 8.85pt, fill: luma(20))
#set par(justify: true, leading: 0.52em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => {
  v(0.62em)
  set text(font: "DejaVu Sans", size: 10.6pt, weight: "bold", fill: rgb("#111827"))
  it
  v(0.20em)
}
#show heading.where(level: 2): it => {
  v(0.40em)
  set text(font: "DejaVu Sans", size: 9.3pt, weight: "bold", fill: rgb("#1F2937"))
  it
  v(0.12em)
}
#show raw.where(block: false): box.with(
  fill: luma(244),
  inset: (x: 2.5pt, y: 0pt),
  outset: (y: 2pt),
  radius: 2pt,
)
#show table: set text(size: 7.3pt)

// Title Banner
#align(center)[
  #text(font: "DejaVu Sans", size: 14.5pt, weight: "bold", fill: rgb("#0F172A"))[
    SCL-RSI: Sleep-Wake Contrastive Latent \
    Recursive Self-Improvement for Continuous-Time \
    World Modeling and Frontier Coding Agents
  ]
  #v(0.55em)
  #text(font: "DejaVu Sans", size: 10pt, weight: "medium")[sxlvia (`github.com/qt715/papers`)] \
  #text(size: 8.4pt, fill: luma(90))[Technical Report v1 · December 2026 · Code, Visualizations & Verified Ledgers Released]
]

#v(0.5em)

// Abstract
#block(
  fill: rgb("#F8FAFC"),
  stroke: 0.6pt + rgb("#CBD5E1"),
  radius: 4pt,
  inset: 9.5pt,
  width: 100%,
)[
  #text(font: "DejaVu Sans", size: 9pt, weight: "bold")[Abstract.]
  #h(0.3em)
  Continual post-training of large reasoning models faces two coupled failure modes: (i) naïve supervised fine-tuning on new trajectories erodes calibrated knowledge and induces catastrophic reasoning-length drift, and (ii) static single-pass decoders cannot dynamically allocate compute or consolidate novel physical dynamics without forgetting. We introduce *SCL-RSI (Sleep-Wake Contrastive Latent Recursive Self-Improvement)*, a closed-loop consolidation framework built on a frozen hybrid Gated DeltaNet + MoE backbone (`Qwen4-35B-A3B`) evaluated strictly at official stochastic decoding ($T = 1.0$). SCL-RSI alternates between *Wake* on-policy trajectory harvesting (with surprise-gated episodic buffering and verifiable execution/physics oracles) and *Sleep* consolidation combining contrastive preference optimization (`RPO`/`ConSPO`), domain-selective KL + hidden-state cosine anchoring, and an adaptive *depth-contrastive gated-workspace loop sidecar* routed by an `8 KiB` Layer-28 entropy probe. Across continuous-time physical world modeling, multi-suite reasoning, and frontier agentic software engineering, SCL-RSI delivers:
  (1) *Continuous-Time World Modeling (`B2.6.1 → B2.6.2`)*: beats static persistence on unseen *Novel 3D Swirl + Wind* dynamics *only after* Sleep consolidation (`0.3458 m → 0.3216 m`, $-0.0242 "m"$ vs. persistence `0.3304 m`), while lifting linear-probe $R^2$ on *unobserved hidden gravity* $g$ by *4.9×* (`0.0240 → 0.1172`);
  (2) *Adaptive Loop Depth & Cycle-2 RSI (`B2.6.3`)*: achieves strictly monotonic unweighted validation CE across loop passes (`0.73746 → 0.73495 → 0.73225`), *96.0%* depth-contrastive RPO accuracy (`+16.0 pp`), *98.75%* Code-Exec (`79/80`), and *85.0%* `MBPP+` (`+5.0 pp`) with *-72.2%* `<think>` token reduction; and
  (3) *Frontier Coding Agents (`P3.5`)*: lifts matched *DeepSWE v1.1* (`n=24`) from *33.33% to 50.00%* (*+16.67 pp*, `5W/1L` vs. clean base), cuts *Terminal-Bench 4.1* think/turn by *6.0×* (`2,788 → 461`), sets an all-time *Omniscience* record (`34/400 = 8.50%`), and proves via ablation that removing `ConSPO` causes a *-44.4 pp* DeepSWE collapse (`77.8% → 33.3%`) via bimodal think-length collapse.
]

#v(0.45em)

#figure(
  image("figures/fig1_world_model_sleep.svg", width: 100%),
  caption: [
    *Continuous-Time GDN World-Model & Wake-to-Sleep Consolidation (`B2.6.1 → B2.6.2`).* Static-position-only inputs across irregular $Delta t in [0.04, 1.20] "s"$ (never providing velocity $v$, acceleration $a$, or hidden gravity $g$). (A–B) Offline Sleep consolidation reduces ID RMSE and pushes unseen *Novel 3D Swirl + Wind* below static persistence (`0.3458 → 0.3216 m`). (C) Linear probes on the frozen GDN hidden state show a *4.9×* jump in emergent hidden-gravity $R^2$ after Sleep.
  ],
) <fig-wm>

#v(0.35em)

#columns(2, gutter: 14pt)[

= Introduction

Post-trained reasoning models exhibit a persistent tension between *plasticity* (acquiring new world dynamics, tool-use habits, and coding strategies) and *stability* (preserving calibrated factual abstention and preventing runaway thinking loops). In standard RLVR or SFT pipelines, aggressive updates on one domain frequently lobotomize another—either collapsing epistemic calibration or inducing degenerate 100K–280K token thinking spirals.

We propose *SCL-RSI (Sleep-Wake Contrastive Latent Recursive Self-Improvement)*, inspired by biological systems consolidation. Rather than updating weights online on noisy single-pass rollouts, SCL-RSI separates experience collection (*Wake*) from structured weight consolidation (*Sleep*) in low-rank adapter + lightweight sidecar space over a frozen `Qwen4-35B-A3B` hybrid Gated DeltaNet (GDN) + MoE trunk:

1. *Wake Phase:* Execute on-policy rollouts at official stochastic temperature ($T = 1.0, "top"_p = 0.95, "top"_k = 20$) under verifiable environment oracles (continuous-time physics simulators, sandboxed `bwrap`/Docker code execution, and real SWE containers). An episode-level Energy-Based Model (EBM) surprise monitor buffers high-value transitions and constructs format-matched contrastive pairs.
2. *Sleep Phase:* Consolidate into rank-32/64 DoRA/rsLoRA adapters + an optional `24.9 MB` *Gated-Workspace Loop Sidecar* using four coupled objectives: (a) contrastive preference optimization (`RPO` / `ConSPO`) over verified pass-vs-fail and concise-vs-bloated pairs; (b) *Domain-Selective Anchor Distillation* (strong KL + hidden-state cosine anchor on protected epistemic/factual replay, mild/zero KL on target domains); (c) continuous-time state transition prediction for world modeling; and (d) CPU-offloaded *Eigen-SWA* weight averaging.

= Architecture & Methodology

== Continuous-Time GDN World-Model (`B2.6`)

To test whether a recurrent GDN language backbone can acquire genuine physical world dynamics without explicit kinematic supervision, we feed *static-position-only* 2D/3D observations $o_t$ separated by irregular flowing intervals $Delta t in [0.04, 1.20] "s"$ (training capped at $0.80 "s"$ to test true temporal extrapolation at $1.20 "s"$). Velocity $v$, acceleration $a$, and per-episode hidden gravity $g$ are _never_ provided as input. Dual World/Text `rsLoRA` adapters predict future latent states $hat(z)_(t + Delta t)$ alongside a step/episode surprise EBM head $E_phi(h_t, o_(t+1))$ that routes surprising novel-regime episodes into the Sleep buffer.

== Depth-Contrastive Loop Sidecar & `8 KiB` L28 Entropy Probe

Instead of running uniform $T = 3$ recurrent passes on every token, we attach a lightweight `24.9 MB` `GatedWorkspaceSidecar` over the frozen trunk and train it with *depth-contrastive RPO*: pushing Pass-3 log-probabilities above Pass-1 on verified correct trajectories while bounding Pass-3 KL drift. At inference, an `8 KiB` linear probe trained on Layer-28 hidden states predicts token-level output entropy (`r_lin = 0.8534`, `r_log = 0.8458`), implementing binary *$T = 1$ / $T = 3$* routing: confident tokens exit immediately at Pass 1 while high-uncertainty tokens execute the full 3-pass latent refinement (`1.54×–1.67×` average compute vs. `3.0×` fixed).

== Domain-Selective Anchor Distillation & `ConSPO` (`P3.5`)

Scaling SCL-RSI to multi-turn frontier coding agents (`DeepSWE v1.1`, `Terminal-Bench 4.1`) exposed two critical requirements:
- *Domain-Selective Anchor Distillation:* Uniform KL across all tokens chokes coding-agent adaptation, whereas zero KL causes factual hallucination drift. Applying strong KL ($beta_"anchor" = 0.50$) + hidden-state cosine alignment ($lambda_"cos" = 0.15$) _exclusively_ on protected factual/epistemic replay (`antireg_every = 5`) locks `Omniscience` calibration while leaving coding gradients unconstrained.
- *Contrastive Concise Preference Optimization (`ConSPO`):* Pairing verified concise passes against verbose/looping rollouts prevents both ends of length pathology—eliminating 270K+ runaway thinking loops _and_ 0-token bimodal think collapse.

= Results

== Continuous-Time World Modeling & Implicit Kinematics (`B2.6.1 → B2.6.2`)

Table 1 and Figure 1 summarize our continuous-time physics benchmarks. Shuffling $Delta t$ degrades Novel 3D Swirl + Wind RMSE from `0.33040 m` (static persistence) to `0.37139 m`, confirming genuine causal reliance on flowing time intervals. Crucially, before Sleep consolidation (`B2.6.1` Stage 1), the model underperforms static persistence on unseen *Novel 3D Swirl + Wind* (`0.34581 m > 0.33040 m`). After Wake-to-Sleep consolidation, RMSE drops below persistence to `0.32683 m`, and Contrastive Sleep (`B2.6.2`) pushes it further to *0.32161 m* (*-0.0242 m* gain), while linear probes on the frozen GDN hidden state reveal a *4.9×* jump in emergent unobserved gravity $g$ ($R^2: 0.0240 arrow.r 0.1172$) and strong episode surprise calibration (`AUROC = 0.8628`).

#figure(
  table(
    columns: (auto, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    stroke: 0.4pt + luma(190),
    inset: 3.8pt,
    fill: (x, y) => if y == 0 { rgb("#F1F5F9") } else { none },
    [*World-Model Arm*], [*ID RMSE*], [*Swirl RMSE*], [*Grav $R^2$*], [*Code-Exec*],
    [Static Persistence], [0.2558 m], [0.3304 m], [(-0.0774)], [—],
    [Shuffled-$Delta t$ Ablation], [0.2593 m], [0.3714 m], [—], [—],
    [B2.6.1 Stage 1 (Pre-Sleep)], [0.2293 m], [0.3458 m], [0.0240], [97.50%],
    [B2.6.1 After Sleep], [0.2283 m], [0.3268 m], [*0.1172*], [*98.75%*],
    [*B2.6.2 Contrastive Sleep*], [*0.2274 m*], [*0.3216 m*], [0.1069], [97.50%†],
  ),
  caption: [*Continuous-time GDN world-modeling (`B2.6.1 → B2.6.2`).* Sleep consolidation is required to beat static persistence on unseen 3D Swirl + Wind and unlocks 4.9× higher hidden-gravity $R^2$. †EBM-4.],
) <tbl-wm>

#figure(
  placement: top,
  scope: "parent",
  image("figures/fig2_native_and_loop_sidecar.svg", width: 98%),
  caption: [*Native-tokenizer unlock (`B2.5`) and monotonic depth-contrastive loop sidecar (`B2.6.3`).* (A) Replacing 4× concept chunking with native-tokenizer omni-reasoning lifts held-out Reasoning/ICL/RSI from 2.5% to 89.2% while preserving 360° novel-view vision (`cos 0.813`, `18.6 dB` PSNR). (B–C) Cycle-2 loop sidecar achieves strictly monotonic validation CE (`T=1 > T=2 > T=3`) and 96.0% `T=3` RPO accuracy.],
) <fig-loop>

== Native-Tokenizer Omni-Reasoning & Cycle-2 Loop RSI (`B2.5 → B2.6.3`)

In `B2.5`, compressing text into 4-token concept chunks preserved 360° novel-view vision (`cos 0.8205`, `19.00 dB` RAE PSNR) but collapsed exact symbolic binding to `2.50%` (`3/120`). Switching to native-tokenizer joint omni-reasoning + RSI self-play + `Outcome EBM-4` lifted held-out Reasoning/ICL/RSI to *89.17%* (`107/120`, `96.88%` EBM pair accuracy) while preserving 360° novel-view reconstruction (`cos 0.8128`, `18.59 dB` PSNR; Figure 2A).

In `B2.6.3`, Cycle-2 looped Wake harvest (`640` rollouts under Binary `T=1/T=3` L28 routing) + span-masked `<think>`-only contrastive Sleep produced our first *strictly monotonic unweighted validation CE across loop depth* (`T=1: 0.73746 → T=2: 0.73495 → T=3: 0.73225`), lifted `T=3` RPO accuracy from *80.0% to 96.0%* (`+16.0 pp`), and pushed `Code-Exec` to *98.75%* (`79/80`) and `MBPP+` to *85.0%* (`+5.0 pp`) while cutting `MBPP+` `<think>` length by *-72.2%* (`152.4 → 42.4` tokens) and truncation by `-10.0 pp` (Figure 3).

#figure(
  placement: top,
  scope: "parent",
  image("figures/fig3_cycle2_five_suite.svg", width: 95%),
  caption: [*Cycle-2 span-masked `<think>` RSI across 5 suites (`B2.6.3`, Binary `T=1/T=3` L28 Probe, $K=1$).* Code domains surge (`Code-Exec 98.75%`, `MBPP+ 85.0%` with `-72.2%` `<think>` tokens), while unseen-in-wake GPQA/MATH dip under aggressive text compression—directly motivating domain-selective anchoring in `P3.5`.],
) <fig-c2>

*Honest Diagnostic:* Unseen-in-wake `GPQA` (`72.5% → 62.5%`) and `MATH-500` (`77.5% → 72.5%`) dipped when span-masked `<think>` compression was applied globally without a domain-selective anchor—directly motivating the `P3.5` selective-KL architecture below.

== Frontier Coding Agents & `ConSPO` Ablation (`P3.5`)

Table 2 and Figure 4 evaluate `P3.5` SCL-RSI (clean-P0 DoRA folded in-place into `zinfer` at $+0 "MiB"$ live VRAM, official $T = 1.0$) on matched *DeepSWE v1.1* (`n=24`), *Terminal-Bench 4.1* (`n=10` matched runnable), and *Omniscience* (`n=500`, S39 grader):

- *DeepSWE v1.1 (`n=24` matched):* Clean P0 Base solves `8/24 (33.33%)`. `P3.5` Stage 1 (`r=32`) rises to `11/24 (45.83%, +12.50 pp)`. `P3.5` Stage 2 (`r=64` Eigen-SWA, Domain-Selective Anchor + `ConSPO`) reaches *12/24 (50.00%, +16.67 pp vs. P0, `5W/1L`)* at `22.4K` median think (`0.79×` P0) and `51.0K` total tokens (`-23%` vs. Muse-Glimmer's `66.2K`).
- *Terminal-Bench 4.1 (`n=10` matched):* Stage 1 beats P0 Base (`1/10 = 10.0%` vs `0/10`, cutting wall timeouts `5 → 1`); Stage 2 cuts mean think/turn by *6.0×* (`2,788 → 461`) and total tokens to `86.6K`.
- *Omniscience Anti-Regression (`n=500`):* Domain-Selective Anchor Distillation holds `OI = -2.40` (vs. P0 `-2.20`, `+4.20` vs. old `v2.4 -6.60`) and sets an *all-time answerable accuracy record of 34/400 (8.50%)* (`aa_omniscience_v1_1` `OI = +0.67`).
- *`ConSPO` Necessity Ablation (`Stage 2B`, `lambda_conspo = 0.0`):* Disabling `ConSPO` preserves Omniscience (`OI = -2.20`, exact P0 tie, lowest `9.19%` hallucination), but causes a catastrophic *-44.4 pp* drop on matched DeepSWE tasks (`7/9 = 77.8%` with `ConSPO` vs. `3/9 = 33.3%` without `ConSPO`), driven by severe bimodal think collapse (`3/9` tasks burned `0`, `6`, and `28` total think tokens across `86–192` turns while other tasks hit `279K` loops).

#figure(
  placement: top,
  scope: "parent",
  image("figures/fig4_p35_frontier_coding.svg", width: 98%),
  caption: [*Scaling SCL-RSI to Frontier Coding Agents (`P3.5`, official $T=1.0$, folded DoRA).* (A) DeepSWE v1.1 climbs +16.7 pp (`33.3% → 50.0%`, `5W/1L`). (B) Removing `ConSPO` collapses matched DeepSWE by `-44.4 pp`. (C) Terminal-Bench 4.1 think/turn drops `6.0×` (`2,788 → 461`) with timeouts cut `5 → 1`.],
) <fig-p35>

#figure(
  table(
    columns: (auto, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    stroke: 0.4pt + luma(190),
    inset: 3.6pt,
    fill: (x, y) => if y == 0 { rgb("#F1F5F9") } else { none },
    [*Model ($T=1.0$)*], [*DeepSWE (24)*], [*TB 4.1 (10)*], [*TB4.1 thk/t*], [*Omni (500)*],
    [Old `v2.4`], [12.5% (3/24)], [—], [—], [-6.60 (24)],
    [Clean P0 Base], [33.3% (8/24)], [0.0% (0/10)], [2,788], [-2.20 (29)],
    [P3.5 S1 (`r=32`)], [45.8% (11/24)], [*10.0% (1/10)*], [1,069], [-2.40 (33)],
    [*P3.5 S2 (`r=64`)*], [*50.0% (12/24)*], [0.0% (0/10)], [*461*], [-2.40 (*34*)],
    [P3.5 S2B (No ConSPO)], [33.3% (3/9†)], [—], [—], [*-2.20* (32)],
  ),
  caption: [*`P3.5` frontier coding-agent & Omniscience scoreboard.* †Matched 9-task early-stop ablation vs. S2 `7/9 (77.8%)`.],
) <tbl-p35>

= Limitations & Next Steps

1. *Unconditional vs. Difficulty-Gated `ConSPO`:* While `ConSPO` is proven mandatory to prevent bimodal collapse and 279K loops, unconditional conciseness slightly over-compresses hard multi-hop TB 4.1 trajectories (`1/10 → 0/10` despite `6×` lower think/turn). Difficulty-gated `ConSPO` and `50/50` WiSE-FT (`S1 + S2`) are active next experiments.
2. *Plasticity on Heavily RL-Trained Trunks:* Combining SCL-RSI with *Catalyzed DoRA* (brief generic pretraining catalyst subtracted after task adaptation) is a natural next step for unlocking larger TB 4.1 gains without heavy KL penalties.
3. *Latent Offloading:* Offloading pruned `<think>` steps into a persistent hyperbolic latent clipboard paired with an exact-symbol sidecar addresses the `GPQA`/`MATH` text-compression tradeoff observed in `B2.6.3`.

= Reproducibility

Reference continuous-time GDN interface (`b26_ct_interface.py`), Binary `T=1/T=3` entropy-probe loop runtime (`b26_loop_runtime.py`), figure generator (`generate_figures.py`), and verified JSON ledgers are released under MIT license at `https://github.com/qt715/papers/tree/main/scl-rsi`.

]
