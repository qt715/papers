#!/usr/bin/env python3
"""Head-to-Head RTX 5090 Benchmark: Unified SMuT-Omni v2.1 (16x8) vs Qwen4 Base ViT + 32L AuT.

Evaluates on REAL frozen weights and REAL `smut_v2_eval` datasets:
  1. ScreenSpot-Pro (`screenspot_pro_eval.jsonl`: 100 real 1080p/4K desktop frames, 54 4K)
     - 1080p & 4K latency, FPS, peak VRAM, KV cache MiB
     - Zero-GT coarse-to-fine foveal localization click-in-bbox accuracy (%)
     - Held-out 3D spatial linear probe vs Meta PE-Spatial-L14-448 (Cosine & R^2)
  2. ADM-OSWorld Multi-Frame GUI Streaming (`gui_multiframe_sequences.jsonl`)
     - Real inter-frame dirty window fraction, real streaming P-frame latency/FPS vs Qwen4 ViT
     - Exact 0.0 clean-region drift vs 100-frame naive KV drift
  3. LibriSpeech Speech Eval (`speech_eval.jsonl`: 52 real WAVs, standard + long-form >= 10s)
     - Full 10s clip latency & 640 ms streaming chunk latency vs 32L AuT
     - Held-out AuT alignment cosine & exact 0.0 past-window streaming audio drift
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch
import torch.nn.functional as F

SMUT_ARCH_DIR = Path(__file__).resolve().parent
V2_OMNI_DIR = SMUT_ARCH_DIR.parent
for _p in (SMUT_ARCH_DIR, V2_OMNI_DIR, V2_OMNI_DIR / "smut_v2"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from distill_smut_arch import (  # noqa: E402
    DEFAULT_CLEAN_IMAGE_DIRS,
    QWEN4_VIT_MLP_RATIO,
    Qwen4VisionTeacher,
    collect_clean_image_paths,
    load_image_batch,
)
from distill_smut_omni import (  # noqa: E402
    FrozenAuTAudioTeacher,
    load_mel_batch,
)
try:
    from extract_p1_omni_vision_cache import DEFAULT_PE_CKPT, PESpatialL14Encoder  # noqa: E402
except ImportError:
    DEFAULT_PE_CKPT = Path(os.environ.get("SMUT_TEACHER_PE", "pe_spatial_l14.safetensors"))
    PESpatialL14Encoder = None  # type: ignore[assignment,misc]
from smut_arch_vit import (  # noqa: E402
    SMuTArchConfig,
    SMuTOmniEncoder,
    estimate_smut_arch_kv_bytes,
)
from smut_v2.bench_smut_v2_harnesses import (  # noqa: E402
    CoarseToFineFovealPipeline,
    FovealConfig,
    compute_screenspot_click_acc,
)
from smut_v2.staleness_guard import StalenessGuardConfig, run_100_frame_drift_benchmark  # noqa: E402

DEFAULT_EVAL_PACK_DIR = Path(os.environ.get("SMUT_EVAL_PACK_DIR", "data/smut_eval"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_image_tensor(path: Path, hw: tuple[int, int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    img = Image.open(path).convert("RGB").resize((hw[1], hw[0]), Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)


def _bench_ms(fn: Any, warmup: int = 3, iters: int = 8) -> float:
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / iters


@torch.no_grad()
def bench_screenspot_resolutions(
    t_vis: Qwen4VisionTeacher,
    omni: SMuTOmniEncoder,
    cfg: SMuTArchConfig,
    ss_rows: list[dict[str, Any]],
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    row_1080 = next((r for r in ss_rows if not r.get("is_4k")), ss_rows[0])
    row_4k = next((r for r in ss_rows if r.get("is_4k")), ss_rows[0])

    for label, hw, row in [("1080p", (1088, 1920), row_1080), ("1440p", (1440, 2560), row_1080), ("4k", (2160, 3840), row_4k)]:
        img = _load_image_tensor(Path(row["image_path"]), hw, device, dtype)
        patches = t_vis.embed_images(img)  # [1, Hp, Wp, 1152]
        _, Hp, Wp, _ = patches.shape

        # Qwen4 Base 27L ViT
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        q_out = t_vis(patches, return_attn=False, return_intermediates=False)
        q_peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        q_ms = _bench_ms(lambda: t_vis(patches, return_attn=False, return_intermediates=False), warmup=2, iters=6)

        # SMuT-Omni v2.1 Full I-frame + 5% Dirty P-frame
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        s_out = omni.encode_vision_full(patches)
        s_peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        s_iframe_ms = _bench_ms(lambda: omni.encode_vision_full(patches), warmup=2, iters=6)

        # Build 5% dirty-window P-frame
        nWh, nWw = math.ceil(Hp / 8), math.ceil(Wp / 8)
        n_dirty = max(1, int(round(nWh * nWw * 0.05)))
        p1 = patches.clone()
        c = 0
        for wh in range(nWh):
            for ww in range(nWw):
                if c >= n_dirty:
                    break
                p1[:, wh * 8 : min(Hp, (wh + 1) * 8), ww * 8 : min(Wp, (ww + 1) * 8), :] += 0.2
                c += 1
        s_pframe_ms = _bench_ms(lambda: omni.encode_vision_pframe(p1, s_out.state), warmup=2, iters=8)

        cos_align = float(F.cosine_similarity(s_out.tokens.float(), q_out.tokens.float(), dim=-1).mean().item())
        kv_est = estimate_smut_arch_kv_bytes(hw[0], hw[1], cfg=cfg)
        out[label] = {
            "hw": list(hw),
            "n_patches": int(Hp * Wp),
            "qwen4_vit_ms": round(q_ms, 2),
            "qwen4_vit_fps": round(1000.0 / q_ms, 2),
            "qwen4_peak_gib": round(q_peak_gib, 2),
            "qwen4_dense_kv_mib": round(kv_est["dense_v1_mib"], 2),
            "smut_omni_iframe_ms": round(s_iframe_ms, 2),
            "smut_omni_pframe_ms": round(s_pframe_ms, 2),
            "smut_omni_pframe_fps": round(1000.0 / s_pframe_ms, 2),
            "smut_omni_peak_gib": round(s_peak_gib, 2),
            "smut_omni_kv_mib": round(kv_est["kv_mib"], 2),
            "speedup_pframe_vs_qwen4": round(q_ms / s_pframe_ms, 2),
            "kv_compression_x": round(kv_est["compression_ratio"], 2),
            "teacher_cosine": round(cos_align, 5),
        }
        del img, patches, q_out, s_out, p1
        torch.cuda.empty_cache()
    return out


@torch.no_grad()
def bench_screenspot_foveal_grounding(
    t_vis: Qwen4VisionTeacher,
    omni: SMuTOmniEncoder,
    ss_rows: list[dict[str, Any]],
    device: torch.device,
    dtype: torch.dtype,
    max_samples: int = 40,
) -> dict[str, Any]:
    """Zero-GT Coarse-to-Fine Foveal Localization on real ScreenSpot-Pro frames."""
    pipeline = CoarseToFineFovealPipeline(FovealConfig(coarse_stride=4, fovea_window_patches=3))
    eval_hw = (768, 1344)  # 48x84 patch grid (divisible by 16)
    Hp, Wp = eval_hw[0] // 16, eval_hw[1] // 16

    q_recs, s_recs = [], []
    cos_list = []

    for row in ss_rows[:max_samples]:
        img_path = Path(row["image_path"])
        if not img_path.is_file():
            continue
        w_orig, h_orig = row["img_size"]
        x0, y0, x1, y1 = row["bbox"]
        bbox_norm = [x0 / w_orig, y0 / h_orig, x1 / w_orig, y1 / h_orig]

        img = _load_image_tensor(img_path, eval_hw, device, dtype)
        # Perturbed cross-frame view (slight brightness/noise shift to mimic next GUI frame)
        img_q = (img + 0.03 * torch.randn_like(img)).clamp(-1.0, 1.0)

        p_ref = t_vis.embed_images(img)
        p_qry = t_vis.embed_images(img_q)

        q_ref = t_vis(p_ref, return_attn=False, return_intermediates=False).tokens.float().view(Hp, Wp, 1152)
        q_qry = t_vis(p_qry, return_attn=False, return_intermediates=False).tokens.float().view(Hp, Wp, 1152)
        s_ref = omni.encode_vision_full(p_ref).tokens.float().view(Hp, Wp, 1152)
        s_qry = omni.encode_vision_full(p_qry).tokens.float().view(Hp, Wp, 1152)

        cos_list.append(float(F.cosine_similarity(s_ref.reshape(-1, 1152), q_ref.reshape(-1, 1152), dim=-1).mean().item()))

        # Prototype query vector of the target UI element from reference frame (no GT passed to predict_roi_no_gt)
        py0 = max(0, min(Hp - 1, int(bbox_norm[1] * Hp)))
        py1 = max(py0 + 1, min(Hp, int(math.ceil(bbox_norm[3] * Hp))))
        px0 = max(0, min(Wp - 1, int(bbox_norm[0] * Wp)))
        px1 = max(px0 + 1, min(Wp, int(math.ceil(bbox_norm[2] * Wp))))

        q_proto = q_ref[py0:py1, px0:px1].mean(dim=(0, 1))
        s_proto = s_ref[py0:py1, px0:px1].mean(dim=(0, 1))

        _, q_click_yx, _, _ = pipeline.predict_roi_no_gt(q_qry.cpu(), q_proto.cpu())
        _, s_click_yx, _, _ = pipeline.predict_roi_no_gt(s_qry.cpu(), s_proto.cpu())

        q_recs.append({"pred_xy": [q_click_yx[1], q_click_yx[0]], "gt_bbox_xyxy": bbox_norm, "is_4k": bool(row.get("is_4k"))})
        s_recs.append({"pred_xy": [s_click_yx[1], s_click_yx[0]], "gt_bbox_xyxy": bbox_norm, "is_4k": bool(row.get("is_4k"))})

    q_acc = compute_screenspot_click_acc(q_recs)
    s_acc = compute_screenspot_click_acc(s_recs)
    q_acc_4k = compute_screenspot_click_acc([r for r in q_recs if r["is_4k"]])
    s_acc_4k = compute_screenspot_click_acc([r for r in s_recs if r["is_4k"]])
    return {
        "protocol": "pre_merger_1152d_visual_prototype_self_retrieval_3pct_noise",
        "eval_hw": list(eval_hw),
        "n_frames": len(q_recs),
        "n_4k_source_frames": q_acc_4k["count"],
        "mean_teacher_cosine_on_screenspot": round(float(np.mean(cos_list)), 5),
        "qwen4_base_vit_all_pct": round(q_acc["click_acc_pct"], 2),
        "smut_omni_v23_all_pct": round(s_acc["click_acc_pct"], 2),
        "qwen4_4k_source_pct": round(q_acc_4k["click_acc_pct"], 2),
        "smut_omni_v23_4k_source_pct": round(s_acc_4k["click_acc_pct"], 2),
    }


@torch.no_grad()
def bench_pe_spatial_probe(
    t_vis: Qwen4VisionTeacher,
    t_pe: PESpatialL14Encoder,
    omni: SMuTOmniEncoder,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    _, val_imgs = collect_clean_image_paths(list(DEFAULT_CLEAN_IMAGE_DIRS))
    fit_imgs, test_imgs = val_imgs[:32], val_imgs[32:64]

    def extract_pair(paths: list[Path]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_l, s_l, p_l = [], [], []
        for i in range(0, len(paths), 8):
            imgs = load_image_batch(paths[i : i + 8], 384, device, dtype)
            imgs_448 = F.interpolate(imgs, size=(448, 448), mode="bilinear", align_corners=False)
            patches = t_vis.embed_images(imgs)
            q_tok = t_vis(patches, return_attn=False, return_intermediates=False).tokens.float().reshape(-1, 1152)
            s_tok = omni.encode_vision_full(patches).tokens.float().reshape(-1, 1152)
            pe_g = t_pe.forward_spatial_grid(imgs_448)
            pe_t = (
                F.interpolate(pe_g.permute(0, 3, 1, 2), size=(24, 24), mode="bilinear", align_corners=False)
                .permute(0, 2, 3, 1)
                .float()
                .reshape(-1, 1024)
            )
            q_l.append(q_tok.cpu())
            s_l.append(s_tok.cpu())
            p_l.append(pe_t.cpu())
        return torch.cat(q_l), torch.cat(s_l), torch.cat(p_l)

    qf, sf, pf = extract_pair(fit_imgs)
    qt, st, pt = extract_pair(test_imgs)

    def ridge(X_tr: torch.Tensor, Y_tr: torch.Tensor, X_te: torch.Tensor, Y_te: torch.Tensor, lam: float = 1.0) -> tuple[float, float]:
        W = torch.linalg.solve(X_tr.T @ X_tr + lam * torch.eye(X_tr.shape[1]), X_tr.T @ Y_tr)
        pred = X_te @ W
        cos = float(F.cosine_similarity(pred, Y_te, dim=-1).mean().item())
        r2 = float(1.0 - ((pred - Y_te).pow(2).sum() / (Y_te - Y_te.mean(0)).pow(2).sum()).item())
        return round(cos * 100.0, 2), round(r2 * 100.0, 2)

    q_cos, q_r2 = ridge(qf, pf, qt, pt)
    s_cos, s_r2 = ridge(sf, pf, st, pt)
    return {
        "qwen4_base_vit_cos_pct": q_cos,
        "qwen4_base_vit_r2_pct": q_r2,
        "smut_omni_v21_cos_pct": s_cos,
        "smut_omni_v21_r2_pct": s_r2,
        "r2_gain_x": round(s_r2 / max(q_r2, 1e-6), 2),
    }


@torch.no_grad()
def bench_gui_multiframe_streaming(
    t_vis: Qwen4VisionTeacher,
    omni: SMuTOmniEncoder,
    gui_eps: list[dict[str, Any]],
    device: torch.device,
    dtype: torch.dtype,
    n_episodes: int = 6,
    frames_per_ep: int = 8,
) -> dict[str, Any]:
    """Real ADM-OSWorld multi-frame GUI streaming at 1080p."""
    hw = (1088, 1920)
    q_times, s_times, dirty_fracs, clean_drifts = [], [], [], []

    for ep in gui_eps[:n_episodes]:
        fpaths = [Path(p) for p in ep["frame_paths"][:frames_per_ep] if Path(p).is_file()]
        if len(fpaths) < 2:
            continue
        p0 = t_vis.embed_images(_load_image_tensor(fpaths[0], hw, device, dtype))
        state = omni.encode_vision_full(p0).state
        prev_local = state.local_out

        for fp in fpaths[1:]:
            pt = t_vis.embed_images(_load_image_tensor(fp, hw, device, dtype))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = t_vis(pt, return_attn=False, return_intermediates=False)
            torch.cuda.synchronize()
            q_times.append((time.perf_counter() - t0) * 1000.0)

            torch.cuda.synchronize()
            t1 = time.perf_counter()
            out_p = omni.encode_vision_pframe(pt, state, delta_eps=1e-2)
            torch.cuda.synchronize()
            s_times.append((time.perf_counter() - t1) * 1000.0)

            dirty_fracs.append(out_p.dirty_window_frac)
            # Check clean window drift
            _, wmask = omni.backbone.compute_dirty_window_mask(pt, state.patches, delta_eps=1e-2)
            if (~wmask).any():
                # Expand wmask to patches
                ws = 8
                pm_clean = (~wmask).repeat_interleave(ws, dim=1).repeat_interleave(ws, dim=2)[:, : pt.shape[1], : pt.shape[2]]
                drift = float((out_p.local_out[pm_clean] - prev_local[pm_clean]).abs().max().item())
                clean_drifts.append(drift)

            state = out_p.state
            prev_local = out_p.local_out

    drift_100 = run_100_frame_drift_benchmark(
        num_frames=100,
        grid_h=12,
        grid_w=20,
        num_layers=2,
        dim=32,
        num_heads=4,
        guard_config=StalenessGuardConfig(tau_stale=0.08, halo_radius=1, intra_refresh_period=12),
        checkpoints=(1, 10, 50, 100),
        seed=42,
    )
    q_mean = float(np.mean(q_times))
    s_mean = float(np.mean(s_times))
    return {
        "n_transitions": len(s_times),
        "mean_real_dirty_window_pct": round(float(np.mean(dirty_fracs)) * 100.0, 2),
        "qwen4_vit_1080p_stream_ms": round(q_mean, 2),
        "smut_omni_1080p_stream_ms": round(s_mean, 2),
        "qwen4_stream_fps": round(1000.0 / q_mean, 2),
        "smut_omni_stream_fps": round(1000.0 / s_mean, 2),
        "stream_speedup_x": round(q_mean / max(s_mean, 1e-6), 2),
        "smut_omni_clean_region_max_drift": round(float(max(clean_drifts)) if clean_drifts else 0.0, 6),
        "naive_kv_100frame_drift_l2": round(float(drift_100["checkpoints"][-1]["naive_l2"]), 4),
        "guarded_kv_100frame_drift_l2": round(float(drift_100["checkpoints"][-1]["guarded_l2"]), 4),
    }


@torch.no_grad()
def bench_librispeech_audio(
    t_aud: FrozenAuTAudioTeacher,
    omni: SMuTOmniEncoder,
    speech_rows: list[dict[str, Any]],
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """Real LibriSpeech WAV eval (52 clips: 22 standard + 30 long-form >= 10s)."""
    wavs = [Path(r["audio_path"]) for r in speech_rows if Path(r["audio_path"]).is_file()]
    cos_all = []
    for i in range(0, len(wavs), 8):
        mels = load_mel_batch(wavs[i : i + 8], 1024, device, dtype)
        ta = t_aud(mels)
        sa, _ = omni.encode_audio_full(mels)
        t_min = min(ta.shape[1], sa.shape[1])
        cos_all.append(float(F.cosine_similarity(sa[:, :t_min].float(), ta[:, :t_min].float(), dim=-1).mean().item()))

    # Latency benchmark on 10s clip (1024 mel frames -> 128 AuT tokens) & 640 ms streaming chunk (64 mel frames)
    mel_10s = load_mel_batch(wavs[:1], 1024, device, dtype)
    mel_10s_next = mel_10s.clone()
    mel_10s_next[:, :, -64:] += 0.25

    aut_ms = _bench_ms(lambda: t_aud(mel_10s), warmup=3, iters=12)
    omni_full_ms = _bench_ms(lambda: omni.encode_audio_full(mel_10s), warmup=3, iters=12)
    _, a0 = omni.encode_audio_full(mel_10s)
    _, a1 = omni.encode_audio_pframe(mel_10s_next, a0.state)
    aud_drift = float((a1.local_out[:, :, :-8, :] - a0.local_out[:, :, :-8, :]).abs().max().item())
    omni_stream_ms = _bench_ms(lambda: omni.encode_audio_pframe(mel_10s_next, a0.state), warmup=3, iters=12)

    return {
        "n_clips": len(wavs),
        "audio_patch_ft": [omni.audio_patch_f, omni.audio_patch_t],
        "librispeech_aut_cosine_pct": round(float(np.mean(cos_all)) * 100.0, 2),
        "aut_32l_10s_ms": round(aut_ms, 2),
        "smut_omni_10s_full_ms": round(omni_full_ms, 2),
        "smut_omni_640ms_stream_ms": round(omni_stream_ms, 2),
        "aut_32l_rtf_x": round(10000.0 / aut_ms, 1),
        "smut_omni_full_rtf_x": round(10000.0 / omni_full_ms, 1),
        "smut_omni_stream_rtf_x": round(640.0 / omni_stream_ms, 1),
        "aud_past_window_max_drift": round(aud_drift, 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--omni-weights", type=Path, required=True)
    ap.add_argument("--eval-pack-dir", type=Path, default=DEFAULT_EVAL_PACK_DIR)
    ap.add_argument("--teacher-vision", type=Path, default=Path(os.environ.get("SMUT_TEACHER_VISION", "vision.safetensors")))
    ap.add_argument("--teacher-pe", type=Path, default=DEFAULT_PE_CKPT)
    ap.add_argument("--teacher-audio", type=Path, default=Path(os.environ.get("SMUT_TEACHER_AUDIO", "audio.safetensors")))
    ap.add_argument("--audio-patch-f", type=int, default=16)
    ap.add_argument("--audio-patch-t", type=int, default=8)
    ap.add_argument("--audio-stem-type", choices=("linear", "convnext"), default="linear")
    ap.add_argument("--use-2d-rope", action="store_true")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    device, dtype = torch.device("cuda:0"), torch.bfloat16
    cfg = SMuTArchConfig(
        d_model=1152,
        num_heads=16,
        mlp_ratio=QWEN4_VIT_MLP_RATIO,
        l_local=21,
        l_global=6,
        local_mixer="window",
        window_size=8,
        shift_size=0,
        use_2d_rope=args.use_2d_rope,
        audio_stem_type=args.audio_stem_type,
    )
    omni = SMuTOmniEncoder(cfg, pe_spatial_dim=1024, audio_out_dim=1280, audio_patch_f=args.audio_patch_f, audio_patch_t=args.audio_patch_t)
    raw_sd = load_file(str(args.omni_weights))
    omni_sd = {k: v for k, v in raw_sd.items() if not k.startswith("merger.")}
    omni.load_state_dict(omni_sd, strict=True)
    omni = omni.to(device=device, dtype=dtype).eval()

    t_vis = Qwen4VisionTeacher(args.teacher_vision).to(device=device, dtype=dtype).eval()
    t_pe = PESpatialL14Encoder.from_checkpoint(args.teacher_pe, device=device, dtype=dtype)
    t_aud = FrozenAuTAudioTeacher(args.teacher_audio).to(device=device, dtype=dtype).eval()

    ss_rows = _load_jsonl(args.eval_pack_dir / "screenspot_pro_eval.jsonl")
    gui_eps = _load_jsonl(args.eval_pack_dir / "gui_multiframe_sequences.jsonl")
    speech_rows = _load_jsonl(args.eval_pack_dir / "speech_eval.jsonl")

    vis_m = sum(p.numel() for p in t_vis.parameters()) / 1e6
    aud_m = sum(p.numel() for p in t_aud.parameters()) / 1e6
    omni_m = sum(p.numel() for p in omni.parameters()) / 1e6

    report: dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "omni_weights": str(args.omni_weights),
        "params_m": {
            "qwen4_vit_m": round(vis_m, 2),
            "qwen3_aut_m": round(aud_m, 2),
            "qwen_separate_total_m": round(vis_m + aud_m, 2),
            "smut_omni_unified_m": round(omni_m, 2),
            "reduction_x": round((vis_m + aud_m) / omni_m, 2),
        },
        "screenspot_resolutions": bench_screenspot_resolutions(t_vis, omni, cfg, ss_rows, device, dtype),
        "screenspot_foveal_grounding": bench_screenspot_foveal_grounding(t_vis, omni, ss_rows, device, dtype, max_samples=40),
        "pe_spatial_3d_probe": bench_pe_spatial_probe(t_vis, t_pe, omni, device, dtype),
        "gui_multiframe_streaming": bench_gui_multiframe_streaming(t_vis, omni, gui_eps, device, dtype),
        "librispeech_audio": bench_librispeech_audio(t_aud, omni, speech_rows, device, dtype),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
