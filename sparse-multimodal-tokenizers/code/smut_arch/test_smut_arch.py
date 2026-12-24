#!/usr/bin/env python3
"""Pure-CPU pytest suite for SMuT-Arch v2.1 (Track B, 0% GPU)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

os.environ["CUDA_VISIBLE_DEVICES"] = ""

SMUT_ARCH_DIR = Path(__file__).resolve().parent
if str(SMUT_ARCH_DIR) not in sys.path:
    sys.path.insert(0, str(SMUT_ARCH_DIR))

import distill_smut_arch as distill  # noqa: E402
import smut_arch_vit as smut  # noqa: E402


def test_exact_kv_vram_budget_1080p_and_4k_and_packed_cache_parity() -> None:
    """Prove exact KV VRAM <= 10 MiB @ 1080p and <= 30 MiB @ 4K (~135x cut vs dense 27L BF16)."""
    cfg = smut.SMuTArchConfig(
        d_model=1152,
        num_heads=16,
        patch_size=16,
        l_local=21,
        l_global=6,
        local_mixer="window",
        window_size=8,
        shift_size=0,
        c02_keep_ratio=0.5,
        kv_quant_bits=4,
        kv_group_size=64,
        static_pool_stride=2,
    )

    rep_1080p = smut.estimate_smut_arch_kv_bytes(1080, 1920, cfg=cfg, active_frac=0.0)
    rep_4k = smut.estimate_smut_arch_kv_bytes(2160, 3840, cfg=cfg, active_frac=0.0)

    assert rep_1080p["kv_mib"] <= 10.0, f"1080p KV exceeded 10 MiB: {rep_1080p}"
    assert rep_4k["kv_mib"] <= 30.0, f"4K KV exceeded 30 MiB: {rep_4k}"
    assert rep_1080p["compression_ratio"] >= 100.0
    assert rep_4k["compression_ratio"] >= 100.0

    # Verify actual packed uint8 INT4 + FP16 scale tensor byte size matches analytical formula identically!
    cache = smut.CompressedTopKVCache(cfg)
    n_slots_1080p = rep_1080p["n_kv_slots"]
    dummy_k = torch.randn(1, n_slots_1080p, cfg.d_model)
    dummy_v = torch.randn(1, n_slots_1080p, cfg.d_model)
    for layer_i in range(cfg.l_global):
        cache.store_layer(layer_i, dummy_k, dummy_v)

    assert cache.vram_bytes() == rep_1080p["kv_bytes"]
    assert cache.vram_bytes() / (1024.0 * 1024.0) <= 10.0

    # Verify INT4 group-64 roundtrip cosine >= 0.99.
    k_rec, v_rec = cache.load_layer(0)
    cos_k = float(F.cosine_similarity(dummy_k.reshape(-1), k_rec.reshape(-1), dim=0).item())
    cos_v = float(F.cosine_similarity(dummy_v.reshape(-1), v_rec.reshape(-1), dim=0).item())
    assert cos_k >= 0.99 and cos_v >= 0.99, f"INT4 roundtrip cosine too low: k={cos_k:.4f}, v={cos_v:.4f}"


def test_exact_zero_staleness_drift_outside_dirty_window_across_all_l_local_layers() -> None:
    """Prove mathematically exact `0.0` drift outside dirty local window across ALL `L_local = 21` layers."""
    torch.manual_seed(123)
    # Full L_local=21, L_global=6 depth with compact width for fast pure-CPU exact proof.
    cfg = smut.SMuTArchConfig(
        d_model=64,
        num_heads=4,
        mlp_ratio=2.0,
        l_local=21,
        l_global=6,
        local_mixer="window",
        window_size=4,
        shift_size=0,
        c02_keep_ratio=0.5,
        kv_group_size=16,
    )
    model = smut.SMuTArchViT(cfg).eval()

    # 16x16 patch grid = 4x4 = 16 windows of size 4x4.
    frame0 = torch.randn(1, 16, 16, cfg.d_model)
    with torch.no_grad():
        out_i = model.forward_full(frame0)

        # Apply localized P-frame edit strictly inside window (1, 2) -> rows 4..7, cols 8..11.
        frame1 = frame0.clone()
        frame1[:, 4:8, 8:12, :] += 1.75 * torch.randn(1, 4, 4, cfg.d_model)

        out_p = model.forward_pframe(frame1, out_i.state)
        out_fresh = model.forward_full(frame1)

    # Only 1 of 16 windows was dirty.
    assert out_p.dirty_window_frac == pytest.approx(1.0 / 16.0)

    # Mask of all patches OUTSIDE dirty window (rows 4..7, cols 8..11).
    clean_mask = torch.ones((1, 16, 16), dtype=torch.bool)
    clean_mask[:, 4:8, 8:12] = False

    # 1. Incremental P-frame local_out matches previous I-frame local_out with EXACT 0.0 drift on all clean patches.
    drift_vs_prev = float((out_p.local_out[clean_mask] - out_i.local_out[clean_mask]).abs().max().item())
    assert drift_vs_prev == 0.0, f"Expected exact 0.0 staleness drift vs prev frame, got {drift_vs_prev}"

    # 2. Fresh full forward on frame1 ALSO has EXACT 0.0 drift on all clean patches across all 21 local layers!
    drift_fresh_vs_prev = float((out_fresh.local_out[clean_mask] - out_i.local_out[clean_mask]).abs().max().item())
    assert drift_fresh_vs_prev == 0.0, f"Expected exact 0.0 receptive-field leakage, got {drift_fresh_vs_prev}"

    # 3. Incremental P-frame local_out matches fresh full forward on the ENTIRE grid (dirty + clean) bit-for-bit!
    max_inc_err = float((out_p.local_out - out_fresh.local_out).abs().max().item())
    assert max_inc_err <= 1e-6, f"Incremental P-frame diverged from fresh forward: {max_inc_err}"

    # 4. Dirty window DID genuinely update and outputs are finite.
    dirty_delta = float((out_p.local_out[:, 4:8, 8:12, :] - out_i.local_out[:, 4:8, 8:12, :]).abs().max().item())
    assert dirty_delta > 0.1
    assert torch.isfinite(out_p.tokens).all()


@pytest.mark.parametrize("local_mixer", ["window", "gdn2d"])
def test_full_and_pframe_forward_both_mixers_no_nan_inf(local_mixer: str) -> None:
    torch.manual_seed(99)
    cfg = smut.SMuTArchConfig(
        d_model=64,
        num_heads=4,
        mlp_ratio=2.0,
        l_local=4,
        l_global=2,
        local_mixer=local_mixer,
        window_size=4,
        shift_size=0,
        c02_keep_ratio=0.5,
        kv_group_size=16,
    )
    model = smut.SMuTArchViT(cfg).eval()
    f0 = torch.randn(2, 8, 8, cfg.d_model)
    f1 = f0.clone()
    f1[:, 0:4, 0:4, :] += 0.5

    with torch.no_grad():
        o0 = model.forward_full(f0, return_attn=True)
        o1 = model.forward_pframe(f1, o0.state, return_attn=True)

    assert o0.tokens.shape == (2, 64, cfg.d_model)
    assert o1.tokens.shape == (2, 64, cfg.d_model)
    assert len(o0.global_attns) == cfg.l_global
    assert len(o1.global_attns) == cfg.l_global
    assert o0.kv_vram_bytes > 0 and o1.kv_vram_bytes > 0
    assert torch.isfinite(o0.tokens).all() and torch.isfinite(o1.tokens).all()
    assert o1.state.frame_idx == 1


def test_distillation_step_finite_gradients_loss_decreases_and_cli_smoke() -> None:
    torch.manual_seed(20261222)
    cfg = smut.SMuTArchConfig(
        d_model=64,
        num_heads=4,
        mlp_ratio=2.0,
        l_local=3,
        l_global=2,
        local_mixer="window",
        window_size=4,
        shift_size=0,
        c02_keep_ratio=0.5,
        kv_group_size=16,
    )
    student = smut.SMuTArchViT(cfg)
    teacher = distill.FrozenDenseViTTeacher(d_model=64, num_heads=4, num_layers=5, top_global_layers=2, mlp_ratio=2.0)
    opt = torch.optim.AdamW(student.parameters(), lr=3e-3, weight_decay=1e-2)
    dcfg = distill.DistillConfig()
    patches = torch.randn(2, 8, 8, 64)

    m0 = distill.distill_step(student, teacher, patches, opt, dcfg)
    assert m0["loss_total"] > 0.0 and m0["grad_norm"] > 0.0
    assert all(torch.isfinite(p).all() for p in student.parameters())
    assert all(not p.requires_grad for p in teacher.parameters())

    m_last = m0
    for _ in range(3):
        m_last = distill.distill_step(student, teacher, patches, opt, dcfg)
    assert m_last["loss_total"] < m0["loss_total"]

    # Verify CLI --plan-only and --cpu-smoke at 0% GPU.
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    r_plan = subprocess.run(
        [sys.executable, str(SMUT_ARCH_DIR / "distill_smut_arch.py"), "--plan-only"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r_plan.returncode == 0, r_plan.stderr + r_plan.stdout
    plan_doc = json.loads(r_plan.stdout)
    assert plan_doc["status"] == "SMUT_ARCH_DISTILL_PLAN_OK"
    assert plan_doc["vram_1080p"]["kv_mib"] <= 10.0
    assert plan_doc["vram_4k"]["kv_mib"] <= 30.0

    r_smoke = subprocess.run(
        [sys.executable, str(SMUT_ARCH_DIR / "distill_smut_arch.py"), "--cpu-smoke"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r_smoke.returncode == 0, r_smoke.stderr + r_smoke.stdout
    assert "SMUT_ARCH_DISTILL_CPU_SMOKE_OK" in r_smoke.stdout


def test_kda_plus_gdn2d_long_sequence_non_expansive_stability() -> None:
    """Verify KDA+ (Stable GDN-2, arXiv:2611.34051) stays strictly non-expansive over T >= 512 with zero-write tail."""
    torch.manual_seed(20261222)
    gdn = smut.GatedDeltaNet2D(dim=64, num_heads=4, state_dim=16).eval()

    # Verify decoupled channel-wise erase, write, and decay projections exist.
    assert gdn.decay_proj.out_features == 4 * 16
    assert gdn.erase_proj.out_features == 4 * 16
    assert gdn.write_proj.out_features == 4

    T_total = 640
    T_active = 256  # Active writes on [0, 256), zero-write tail on [256, 640) (384 zero-write steps).
    seq = torch.randn(2, T_total, 64)
    write_mask = torch.zeros(T_total, dtype=torch.float32)
    write_mask[:T_active] = 1.0

    with torch.no_grad():
        out, norms = gdn._axial_delta_scan(seq, write_mask=write_mask, return_state_norms=True)

    assert out.shape == (2, T_total, 64)
    assert torch.isfinite(out).all()
    assert len(norms) == T_total
    assert all(torch.isfinite(torch.tensor(n)) for n in norms)

    # Active phase must remain well-bounded (O(sqrt(T)) envelope, zero exponential blow-up).
    max_active_norm = max(norms[:T_active])
    assert max_active_norm > 0.0 and max_active_norm < 200.0, f"State norm blew up: {max_active_norm}"

    # Zero-write tail MUST be strictly non-expansive at every single step (||A_t||_2 <= max d_t < 1).
    for t in range(T_active, T_total):
        assert norms[t] <= norms[t - 1] + 1e-6, (
            f"Non-expansive violation on zero-write tail at t={t}: {norms[t]:.6f} > {norms[t - 1]:.6f}"
        )
    # Tail must strictly contract over 384 zero-write steps.
    assert norms[-1] < norms[T_active - 1] * 0.25, (
        f"Expected strong contraction on zero-write tail: start={norms[T_active - 1]:.4f}, end={norms[-1]:.4f}"
    )


def test_smut_v23_convnext_audio_stem_strict_causality_and_streaming_parity() -> None:
    """Prove SMuT v2.3 ConvNeXtAudioStem2D has 0.0 future leakage and exact chunked streaming parity."""
    torch.manual_seed(20261223)
    stem = smut.ConvNeXtAudioStem2D(
        d_model=64,
        n_mels=128,
        patch_f=16,
        patch_t=8,
        mid_dim=32,
        num_blocks=2,
        kernel_size=(5, 7),
    ).eval()

    mel_a = torch.randn(1, 1, 128, 128)  # 1.28s @ 100 Hz -> 16 tokens @ 12.5 Hz
    mel_b = mel_a.clone()
    # Perturb strictly future frames (t >= 64 -> token index >= 8)
    mel_b[..., 64:] += 5.0 * torch.randn_like(mel_b[..., 64:])

    with torch.no_grad():
        out_a = stem(mel_a)
        out_b = stem(mel_b)

        # 1. Exact 0.0 future leakage on all past tokens (t_p < 8)
        past_diff = float((out_a[:, :, :8, :] - out_b[:, :, :8, :]).abs().max().item())
        assert past_diff == 0.0, f"Future audio frames leaked into past tokens: max_diff={past_diff}"
        # Future tokens MUST reflect the perturbation
        future_diff = float((out_a[:, :, 8:, :] - out_b[:, :, 8:, :]).abs().max().item())
        assert future_diff > 0.1

        # 2. Chunked streaming with ring buffer matches full forward to <= 1e-5
        c0, ring = stem.forward_stream(mel_a[..., :64], ring_state=None, t_offset=0)
        c1, _ = stem.forward_stream(mel_a[..., 64:], ring_state=ring, t_offset=c0.shape[2])
        streamed = torch.cat([c0, c1], dim=2)
        stream_err = float((streamed - out_a).abs().max().item())
        assert stream_err <= 1e-5, f"Chunked streaming diverged from full forward: max_err={stream_err}"


def test_smut_v23_video_relative_delta_exact_zero_static_drift_and_motion_sensitivity() -> None:
    """Prove ConvNeXtVideoDeltaBlock has exact 0.0 drift on static patches and fires on motion."""
    torch.manual_seed(20261224)
    blk = smut.ConvNeXtVideoDeltaBlock(d_model=64, bottleneck_dim=32, kernel_t=3).eval()

    f0 = torch.randn(1, 8, 8, 64)
    f1 = f0.clone()
    # Localized motion in [2:4, 3:5] only
    f1[:, 2:4, 3:5, :] += 2.0 * torch.randn(1, 2, 2, 64)

    with torch.no_grad():
        y0, ring0 = blk.forward_step(f0, ring_buf=None)
        # First frame has no prior delta -> exact identity
        assert float((y0 - f0).abs().max().item()) == 0.0

        y1, _ = blk.forward_step(f1, ring_buf=ring0)
        static_mask = torch.ones((1, 8, 8), dtype=torch.bool)
        static_mask[:, 2:4, 3:5] = False

        # Static patches MUST have exact 0.0 temporal delta so P-frame dirty masks stay clean
        static_delta = float((y1[static_mask] - f1[static_mask]).abs().max().item())
        assert static_delta == 0.0, f"Static patches drifted under video_delta: {static_delta}"

        # Moving patches MUST receive non-zero temporal delta
        motion_delta = float((y1[:, 2:4, 3:5, :] - f1[:, 2:4, 3:5, :]).abs().max().item())
        assert motion_delta > 1e-4, f"Moving patches received no temporal delta: {motion_delta}"


def test_smut_v23_end_to_end_on_top_of_v22_weights_and_gradients() -> None:
    """Prove SMuT-Omni v2.3 loads 100% of v2.2 backbone weights cleanly and trains end-to-end."""
    torch.manual_seed(20261225)
    cfg_v22 = smut.SMuTArchConfig(
        d_model=64,
        num_heads=4,
        mlp_ratio=2.0,
        l_local=2,
        l_global=1,
        window_size=4,
        shift_size=2,
        use_2d_rope=True,
        kv_group_size=16,
    )
    cfg_v23 = smut.SMuTArchConfig.v23_omni(
        d_model=64,
        num_heads=4,
        mlp_ratio=2.0,
        l_local=2,
        l_global=1,
        window_size=4,
        shift_size=2,
        kv_group_size=16,
        audio_stem_dim=32,
        video_delta_dim=32,
        image_stem_dim=32,
    )
    m_v22 = smut.SMuTOmniEncoder(cfg_v22, pe_spatial_dim=32, audio_out_dim=48)
    m_v23 = smut.SMuTOmniEncoder(cfg_v23, pe_spatial_dim=32, audio_out_dim=48)

    # Transfer v2.2 backbone + projection weights (excluding linear audio_stem.proj)
    v22_sd = {k: v for k, v in m_v22.state_dict().items() if not k.startswith("audio_stem.")}
    missing, unexpected = m_v23.load_state_dict(v22_sd, strict=False)
    assert unexpected == [], f"Unexpected v2.2 keys when loading into v2.3: {unexpected}"
    assert all(k.startswith(("audio_stem.", "video_delta.", "image_stem.")) for k in missing), (
        f"Non-stem v2.2 keys missing in v2.3: {missing}"
    )

    pixels = torch.randn(1, 3, 64, 64)  # -> 4x4 patches
    mel = torch.randn(1, 128, 32)  # -> 8x4 time-freq grid
    vis_patches = m_v23.embed_image_pixels(pixels)
    assert vis_patches.shape == (1, 4, 4, 64)

    out_v0, vring = m_v23.encode_video_step(vis_patches)
    out_v1, _ = m_v23.encode_video_step(vis_patches + 0.5, prev_state=out_v0.state, video_ring=vring)
    av = m_v23.encode_audiovisual(vis_patches, mel)

    loss = out_v1.tokens.pow(2).mean() + av["vision_tokens"].pow(2).mean() + av["audio_tokens"].pow(2).mean()
    loss.backward()

    for name in ("audio_stem", "video_delta", "image_stem"):
        mod = getattr(m_v23, name)
        grads = [p.grad for p in mod.parameters() if p.requires_grad]
        assert grads and all(g is not None and torch.isfinite(g).all() for g in grads), (
            f"Missing or non-finite gradients in v2.3 {name}"
        )


def test_smut_v23_one_tensor_pframe_zero_drift_audio_no_wrap_and_global_2d_rope() -> None:
    """Prove v2.3 fixes #1 (1-tensor 0.0-drift P-frame), #2 (0.0 audio wrap), #3 (global 2D RoPE)."""
    torch.manual_seed(20261226)
    # #1: Canonical v23_omni keeps shift_size=0 -> 1-tensor state & exact 0.0 drift on static windows
    cfg = smut.SMuTArchConfig.v23_omni(
        d_model=64, num_heads=4, mlp_ratio=2.0, l_local=4, l_global=2,
        window_size=4, kv_group_size=16, audio_stem_dim=32, video_delta_dim=32, image_stem_dim=32,
    )
    assert cfg.shift_size == 0
    enc = smut.SMuTOmniEncoder(cfg, pe_spatial_dim=32, audio_out_dim=48).eval()

    f0 = torch.randn(1, 8, 8, 64)
    f1 = f0.clone()
    f1[:, 0:4, 0:4, :] += 1.5 * torch.randn(1, 4, 4, 64)
    with torch.no_grad():
        o0, r0 = enc.encode_video_step(f0)
        assert o0.state.local_layer_outs == [], "v23_omni should use 1-tensor P-frame state"
        o1, _ = enc.encode_video_step(f1, prev_state=o0.state, video_ring=r0)
        clean_mask = torch.ones((1, 8, 8), dtype=torch.bool)
        clean_mask[:, 0:4, 0:4] = False
        assert float((o1.local_out[clean_mask] - o0.local_out[clean_mask]).abs().max().item()) == 0.0

    # #2: Even when vision uses shift_size=2, audio local_out has exact 0.0 future leakage across 640ms chunks
    cfg_shift = smut.SMuTArchConfig.v23_omni(
        d_model=64, num_heads=4, mlp_ratio=2.0, l_local=4, l_global=2,
        window_size=4, shift_size=2, kv_group_size=16, audio_stem_dim=32, video_delta_dim=32, image_stem_dim=32,
    )
    enc_shift = smut.SMuTOmniEncoder(cfg_shift, pe_spatial_dim=32, audio_out_dim=48).eval()
    mel_a = torch.randn(1, 128, 64)  # 8 time patches -> 2 non-overlapping 4-wide windows
    mel_b = mel_a.clone()
    mel_b[..., 32:] += 5.0 * torch.randn_like(mel_b[..., 32:])
    with torch.no_grad():
        _, oa = enc_shift.encode_audio_full(mel_a)
        _, ob = enc_shift.encode_audio_full(mel_b)
        assert float((oa.local_out[:, :, :4, :] - ob.local_out[:, :, :4, :]).abs().max().item()) == 0.0

    # #3: Global 2D RoPE distinguishes spatially transposed tokens in SMuTGlobalBlock
    g_blk = enc.backbone.global_blocks[0]
    x_grid = torch.randn(1, 4, 4, 64)
    x_tok = x_grid.reshape(1, 16, 64)
    q_c = enc.backbone._make_grid_coords(1, 4, 4, x_grid.device)
    kv_src, k_c = smut.CompressedTopKVCache.compress_tokens_c02_and_pool(
        x_grid, c02_keep_ratio=1.0, static_pool_stride=1, return_coords=True
    )
    with torch.no_grad():
        y_with_rope, _ = g_blk(x_tok, kv_src, q_coords=q_c, k_coords=k_c)
        y_shifted_coords, _ = g_blk(x_tok, kv_src, q_coords=q_c + 7.0, k_coords=k_c)
        assert float((y_with_rope - y_shifted_coords).abs().max().item()) > 1e-3
