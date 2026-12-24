#!/usr/bin/env python3
"""Unified SMuT-Omni v2.1 Triple-Teacher Distillation (Qwen4 ViT + Meta PE-Spatial-L14-448 + Qwen3-Omni AuT).

Distills ONE single ~413M `SMuTOmniEncoder` (`21L` local window + `6L` global C02/INT4 KV)
to replace BOTH the 415.9M Qwen4 ViT AND the ~640M AuT Audio Encoder while adding native
3D spatial geometry from Meta `PE-Spatial-L14-448` (strictly outperforming Qwen4's base 2D
ViT on spatial geometry + 4K speed/KV VRAM!).

Usage:
    python3 distill_smut_omni.py \
        --teacher-vision /path/to/vision.safetensors \
        --teacher-audio /path/to/audio.safetensors \
        --wav-dirs /path/to/wavs \
        --out-dir runs/smut_omni_v23
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import wave

SMUT_ARCH_DIR = Path(__file__).resolve().parent
V2_OMNI_DIR = SMUT_ARCH_DIR.parent
for _p in (SMUT_ARCH_DIR, V2_OMNI_DIR, V2_OMNI_DIR / "smut_v2"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from smut_v2.bench_smut_v2_harnesses import compute_log_mel_spectrogram  # noqa: E402
from distill_smut_arch import (  # noqa: E402
    DEFAULT_CLEAN_IMAGE_DIRS,
    DEFAULT_QWEN4_VISION_SAFETENSORS,
    QWEN4_VIT_MLP_RATIO,
    DistillConfig,
    Qwen4VisionTeacher,
    collect_clean_image_paths,
    compute_distillation_loss,
    load_image_batch,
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

DEFAULT_AUT_SAFETENSORS = Path(os.environ.get("SMUT_TEACHER_AUDIO", "audio.safetensors"))
DEFAULT_INIT_SMUT_V21 = Path(os.environ.get("SMUT_INIT_BACKBONE", "smut_arch_v21_best.safetensors"))
DEFAULT_CLEAN_WAV_DIRS: tuple[Path, ...] = tuple(
    Path(p) for p in os.environ.get("SMUT_WAV_DIRS", "data/audio_wavs").split(os.pathsep) if p
)


class _AuTTeacherBlock(nn.Module):
    def __init__(self, d_model: int = 1280, num_heads: int = 20, ffn_dim: int = 5120) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.self_attn_layer_norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.final_layer_norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, hd = self.num_heads, self.head_dim
        h = self.self_attn_layer_norm(x)
        q = self.q_proj(h).view(B, T, H, hd).transpose(1, 2)
        k = self.k_proj(h).view(B, T, H, hd).transpose(1, 2)
        v = self.v_proj(h).view(B, T, H, hd).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, D)
        x = x + self.out_proj(attn)
        x = x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))
        return x


class FrozenAuTAudioTeacher(nn.Module):
    """Real frozen 32-layer Qwen3-Omni AuT Audio Encoder loaded from `audio.safetensors`."""

    def __init__(self, audio_safetensors: Path = DEFAULT_AUT_SAFETENSORS, *, num_layers: int = 32) -> None:
        super().__init__()
        self.conv2d1 = nn.Conv2d(1, 480, kernel_size=3, stride=2, padding=1)
        self.conv2d2 = nn.Conv2d(480, 480, kernel_size=3, stride=2, padding=1)
        self.conv2d3 = nn.Conv2d(480, 480, kernel_size=3, stride=2, padding=1)
        self.conv_out = nn.Linear(7680, 1280, bias=False)
        self.layers = nn.ModuleList([_AuTTeacherBlock(1280, 20, 5120) for _ in range(num_layers)])
        self.ln_post = nn.LayerNorm(1280)
        self._load(audio_safetensors)
        for p in self.parameters():
            p.requires_grad_(False)
        super().train(False)

    def _load(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"AuT audio.safetensors not found: {path}")
        with safe_open(str(path), framework="pt", device="cpu") as f:
            self.conv2d1.weight.data.copy_(f.get_tensor("aut.conv2d1.weight"))
            self.conv2d1.bias.data.copy_(f.get_tensor("aut.conv2d1.bias"))
            self.conv2d2.weight.data.copy_(f.get_tensor("aut.conv2d2.weight"))
            self.conv2d2.bias.data.copy_(f.get_tensor("aut.conv2d2.bias"))
            self.conv2d3.weight.data.copy_(f.get_tensor("aut.conv2d3.weight"))
            self.conv2d3.bias.data.copy_(f.get_tensor("aut.conv2d3.bias"))
            self.conv_out.weight.data.copy_(f.get_tensor("aut.conv_out.weight"))
            self.ln_post.weight.data.copy_(f.get_tensor("aut.ln_post.weight"))
            self.ln_post.bias.data.copy_(f.get_tensor("aut.ln_post.bias"))
            for i, blk in enumerate(self.layers):
                p = f"aut.layers.{i}"
                blk.self_attn_layer_norm.weight.data.copy_(f.get_tensor(f"{p}.self_attn_layer_norm.weight"))
                blk.self_attn_layer_norm.bias.data.copy_(f.get_tensor(f"{p}.self_attn_layer_norm.bias"))
                blk.q_proj.weight.data.copy_(f.get_tensor(f"{p}.self_attn.q_proj.weight"))
                blk.q_proj.bias.data.copy_(f.get_tensor(f"{p}.self_attn.q_proj.bias"))
                blk.k_proj.weight.data.copy_(f.get_tensor(f"{p}.self_attn.k_proj.weight"))
                blk.k_proj.bias.data.copy_(f.get_tensor(f"{p}.self_attn.k_proj.bias"))
                blk.v_proj.weight.data.copy_(f.get_tensor(f"{p}.self_attn.v_proj.weight"))
                blk.v_proj.bias.data.copy_(f.get_tensor(f"{p}.self_attn.v_proj.bias"))
                blk.out_proj.weight.data.copy_(f.get_tensor(f"{p}.self_attn.out_proj.weight"))
                blk.out_proj.bias.data.copy_(f.get_tensor(f"{p}.self_attn.out_proj.bias"))
                blk.final_layer_norm.weight.data.copy_(f.get_tensor(f"{p}.final_layer_norm.weight"))
                blk.final_layer_norm.bias.data.copy_(f.get_tensor(f"{p}.final_layer_norm.bias"))
                blk.fc1.weight.data.copy_(f.get_tensor(f"{p}.fc1.weight"))
                blk.fc1.bias.data.copy_(f.get_tensor(f"{p}.fc1.bias"))
                blk.fc2.weight.data.copy_(f.get_tensor(f"{p}.fc2.weight"))
                blk.fc2.bias.data.copy_(f.get_tensor(f"{p}.fc2.bias"))

    @torch.no_grad()
    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """`mel`: `[B, 128, T_mel]` -> `[B, T_out, 1280]` (12.5 Hz AuT representation)."""
        x = mel.unsqueeze(1)  # [B, 1, 128, T]
        x = F.gelu(self.conv2d1(x))
        x = F.gelu(self.conv2d2(x))
        x = F.gelu(self.conv2d3(x))  # [B, 480, 16, T//8]
        B, C, Fp, Tp = x.shape
        x = x.permute(0, 3, 1, 2).reshape(B, Tp, C * Fp)
        x = self.conv_out(x)
        for blk in self.layers:
            x = blk(x)
        return self.ln_post(x)


def collect_clean_wav_paths(wav_dirs: list[Path], seed: int = 20261222) -> tuple[list[Path], list[Path]]:
    paths: list[Path] = []
    for d in wav_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*.wav")):
            if p.is_file():
                paths.append(p)
    if not paths:
        raise RuntimeError(f"No WAV files found in {wav_dirs}")
    rng = random.Random(seed)
    rng.shuffle(paths)
    n_val = max(16, min(64, len(paths) // 8))
    return paths[n_val:], paths[:n_val]


def load_mel_batch(paths: list[Path], target_frames: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    mels: list[torch.Tensor] = []
    for p in paths:
        with wave.open(str(p), "rb") as wf:
            sr = wf.getframerate()
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        else:
            arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        if n_ch > 1:
            arr = arr.reshape(-1, n_ch).mean(axis=1)
        wav_t = torch.from_numpy(arr.copy())
        mel = compute_log_mel_spectrogram(wav_t, sample_rate=sr, n_mels=128)  # [128, T]
        T = mel.shape[1]
        if T >= target_frames:
            mel = mel[:, :target_frames]
        else:
            mel = F.pad(mel, (0, target_frames - T), value=float(mel.min().item()))
        mels.append(mel)
    return torch.stack(mels, dim=0).to(device=device, dtype=dtype, non_blocking=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="SMuT-Omni v2.1 Unified Audio+Vision Triple-Teacher Distillation.")
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--pe-weight", type=float, default=0.75, help="Weight on Meta PE-Spatial-L14-448 3D spatial loss")
    ap.add_argument("--audio-weight", type=float, default=1.0, help="Weight on Qwen3-Omni AuT audio distillation loss")
    ap.add_argument("--audio-patch-f", type=int, default=16, help="Audio mel frequency patch size (16 -> Hf=8, 1 window high)")
    ap.add_argument("--audio-patch-t", type=int, default=8, help="Audio mel time patch size (8 -> 12.5 Hz AuT parity)")
    ap.add_argument("--audio-stem-type", choices=("linear", "convnext"), default="linear", help="Audio stem: linear (v2.1/v2.2) or convnext (v2.3)")
    ap.add_argument("--use-2d-rope", action="store_true", help="Enable global+local 2D axial RoPE (SMuT-Omni v2.2/v2.3)")
    ap.add_argument("--audio-only", action="store_true", help="Freeze vision/trunk and distill ONLY audio_stem + audio_mod_embed + audio_out_proj")
    ap.add_argument("--init-omni", type=Path, default=None, help="Optional existing SMuT-Omni safetensors to warm-start matching shapes")
    ap.add_argument("--init-smut", type=Path, default=DEFAULT_INIT_SMUT_V21)
    ap.add_argument("--teacher-vision", type=Path, default=DEFAULT_QWEN4_VISION_SAFETENSORS)
    ap.add_argument("--teacher-pe", type=Path, default=DEFAULT_PE_CKPT)
    ap.add_argument("--teacher-audio", type=Path, default=DEFAULT_AUT_SAFETENSORS)
    ap.add_argument("--image-dirs", type=Path, nargs="+", default=list(DEFAULT_CLEAN_IMAGE_DIRS))
    ap.add_argument("--wav-dirs", type=Path, nargs="+", default=list(DEFAULT_CLEAN_WAV_DIRS))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/smut_omni_distill"))
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_imgs, val_imgs = ([], []) if args.audio_only else collect_clean_image_paths(args.image_dirs, seed=args.seed)
    train_wavs, val_wavs = collect_clean_wav_paths(args.wav_dirs, seed=args.seed)
    print(
        f"[smut-omni] Clean data: imgs(train={len(train_imgs)}, val={len(val_imgs)}) | "
        f"wavs(train={len(train_wavs)}, val={len(val_wavs)}) | audio_stem={args.audio_stem_type} "
        f"use_2d_rope={args.use_2d_rope} audio_only={args.audio_only}",
        flush=True,
    )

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
        c02_keep_ratio=0.5,
        kv_quant_bits=4,
        kv_group_size=64,
        static_pool_stride=2,
    )

    t_vis = None if args.audio_only else Qwen4VisionTeacher(args.teacher_vision, top_global_layers=cfg.l_global).to(device=device, dtype=torch.bfloat16)
    t_pe = None if args.audio_only else PESpatialL14Encoder.from_checkpoint(args.teacher_pe, device=device, dtype=torch.bfloat16)
    t_aud = FrozenAuTAudioTeacher(args.teacher_audio).to(device=device, dtype=torch.bfloat16)

    student = SMuTOmniEncoder(
        cfg,
        pe_spatial_dim=1024,
        audio_out_dim=1280,
        audio_patch_f=args.audio_patch_f,
        audio_patch_t=args.audio_patch_t,
    )
    preserved_extra_sd: dict[str, torch.Tensor] = {}
    if args.init_omni is not None and args.init_omni.is_file():
        src_sd = load_file(str(args.init_omni))
        dst_sd = student.state_dict()
        matched = {k: v for k, v in src_sd.items() if k in dst_sd and tuple(v.shape) == tuple(dst_sd[k].shape)}
        preserved_extra_sd = {k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous() for k, v in src_sd.items() if k.startswith("merger.")}
        skipped = [k for k in dst_sd if k not in matched]
        student.load_state_dict(matched, strict=False)
        print(
            f"[smut-omni] Warm-started {len(matched)}/{len(dst_sd)} tensors from {args.init_omni} "
            f"(preserved {len(preserved_extra_sd)} merger tensors; freshly initialized {len(skipped)} tensors)",
            flush=True,
        )
    elif args.init_smut.is_file():
        student.backbone.load_state_dict(load_file(str(args.init_smut)))
        print(f"[smut-omni] Warm-started unified backbone from {args.init_smut}", flush=True)
    student = student.to(device=device, dtype=torch.bfloat16)

    # Gradient checkpointing on shared local_blocks
    orig_forwards = [blk.forward for blk in student.backbone.local_blocks]

    def _enable_ckpt(enabled: bool) -> None:
        for blk, orig_fn in zip(student.backbone.local_blocks, orig_forwards):
            if enabled:
                def _ckpt_fn(x: torch.Tensor, *a: Any, _orig: Any = orig_fn, **kw: Any) -> torch.Tensor:
                    if x.requires_grad and not a and not kw:
                        return checkpoint(_orig, x, use_reentrant=False)
                    return _orig(x, *a, **kw)
                blk.forward = _ckpt_fn  # type: ignore[method-assign]
            else:
                blk.forward = orig_fn  # type: ignore[method-assign]

    if args.audio_only:
        for p in student.parameters():
            p.requires_grad_(False)
        audio_params = list(student.audio_stem.parameters()) + list(student.audio_out_proj.parameters()) + [student.audio_mod_embed]
        for p in audio_params:
            p.requires_grad_(True)
        opt = torch.optim.AdamW([{"params": audio_params, "lr": args.lr, "weight_decay": 1e-2}])
    else:
        # Higher LR for newly initialized audio stem/head & PE-Spatial head; conservative LR for warm-started backbone
        head_params = (
            list(student.audio_stem.parameters())
            + list(student.audio_out_proj.parameters())
            + list(student.pe_spatial_proj.parameters())
            + [student.vision_mod_embed, student.audio_mod_embed]
        )
        head_ids = {id(p) for p in head_params}
        backbone_params = [p for p in student.parameters() if id(p) not in head_ids]
        opt = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": args.lr, "weight_decay": 1e-2},
                {"params": head_params, "lr": args.lr * 5.0, "weight_decay": 1e-2},
            ]
        )
    dcfg = DistillConfig(feat_weight=1.0, cos_weight=2.0, attn_weight=0.5, interm_weight=0.5, lr=args.lr, steps=args.steps)

    def _lr_mult(step: int) -> float:
        warmup = max(20, args.steps // 15)
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, args.steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    @torch.no_grad()
    def _evaluate(n_batches: int = 6) -> dict[str, float]:
        _enable_ckpt(False)
        student.eval()
        vis_cos, pe_cos, aud_cos = 0.0, 0.0, 0.0
        for bi in range(n_batches):
            if not args.audio_only and t_vis is not None and t_pe is not None:
                b_imgs = val_imgs[(bi * args.batch_size) % len(val_imgs) : ((bi + 1) * args.batch_size) % len(val_imgs)]
                if len(b_imgs) < args.batch_size:
                    b_imgs = val_imgs[: args.batch_size]
                imgs_384 = load_image_batch(b_imgs, 384, device, torch.bfloat16)
                imgs_448 = F.interpolate(imgs_384, size=(448, 448), mode="bilinear", align_corners=False)
                patches = t_vis.embed_images(imgs_384)
                tv_out = t_vis(patches, return_attn=False, return_intermediates=False)
                tp_grid = t_pe.forward_spatial_grid(imgs_448)  # [B, 32, 32, 1024]
                tp_resized = F.interpolate(
                    tp_grid.permute(0, 3, 1, 2), size=(24, 24), mode="bilinear", align_corners=False
                ).permute(0, 2, 3, 1).reshape(imgs_384.shape[0], -1, 1024)

                sv_out = student.encode_vision_full(patches)
                vis_cos += float(F.cosine_similarity(sv_out.tokens.float(), tv_out.tokens.float(), dim=-1).mean().item()) / n_batches
                sv_pe = student.pe_spatial_proj(sv_out.tokens)
                pe_cos += float(F.cosine_similarity(sv_pe.float(), tp_resized.float(), dim=-1).mean().item()) / n_batches

            # Audio val
            b_wavs = val_wavs[(bi * args.batch_size) % len(val_wavs) : ((bi + 1) * args.batch_size) % len(val_wavs)]
            if len(b_wavs) < args.batch_size:
                b_wavs = val_wavs[: args.batch_size]
            mels = load_mel_batch(b_wavs, 512, device, torch.bfloat16)  # 512 mel frames -> 64 AuT tokens
            ta_out = t_aud(mels)
            sa_out, _ = student.encode_audio_full(mels)
            t_min = min(ta_out.shape[1], sa_out.shape[1])
            aud_cos += float(F.cosine_similarity(sa_out[:, :t_min].float(), ta_out[:, :t_min].float(), dim=-1).mean().item()) / n_batches

        m0 = load_mel_batch(val_wavs[:1], 512, device, torch.bfloat16)
        m1 = m0.clone()
        m1[:, :, -64:] += 0.25  # new streaming audio chunk on last 8 time patches (last 8x8 window cols)
        _, ao0 = student.encode_audio_full(m0)
        _, ao1 = student.encode_audio_pframe(m1, ao0.state)
        aud_drift = float((ao1.local_out[:, :, :-8, :] - ao0.local_out[:, :, :-8, :]).abs().max().item())

        vis_drift = 0.0
        joint_av_kv_mib = 0.0
        one_tensor_len = len(ao0.state.local_layer_outs)
        if not args.audio_only and t_vis is not None:
            p0 = t_vis.embed_images(load_image_batch(val_imgs[:1], 384, device, torch.bfloat16))
            p1 = p0.clone()
            p1[:, :8, :8, :] += 0.25
            vo0 = student.encode_vision_full(p0)
            vo1 = student.encode_vision_pframe(p1, vo0.state)
            vis_drift = float((vo1.local_out[:, 8:, :, :] - vo0.local_out[:, 8:, :, :]).abs().max().item())
            av_out = student.encode_audiovisual(p0, m0)
            joint_av_kv_mib = round(av_out["kv_vram_bytes"] / (1024.0 * 1024.0), 4)
            one_tensor_len = len(vo0.state.local_layer_outs)

        student.train(True)
        _enable_ckpt(True)
        return {
            "vis_qwen4_cos": round(vis_cos, 5),
            "vis_pe_spatial_cos": round(pe_cos, 5),
            "aud_aut_cos": round(aud_cos, 5),
            "vis_pframe_drift": vis_drift,
            "aud_pframe_drift": aud_drift,
            "joint_av_kv_mib": joint_av_kv_mib,
            "one_tensor_state_len": one_tensor_len,
        }

    val0 = _evaluate(n_batches=4)
    print(f"[val step 0000] {json.dumps(val0)}", flush=True)

    log_path = args.out_dir / "distill_omni_metrics.jsonl"
    best_score = -1.0
    t0 = time.time()
    rng = random.Random(args.seed + 19)
    img_cur, wav_cur = 0, 0
    res_choices = [256, 384, 512]
    base_lrs = [g["lr"] for g in opt.param_groups]

    _enable_ckpt(True)
    student.train(True)
    for step in range(1, args.steps + 1):
        mult = _lr_mult(step - 1)
        for g, blr in zip(opt.param_groups, base_lrs):
            g["lr"] = blr * mult

        opt.zero_grad(set_to_none=True)

        mv = {"cos_sim": 0.0}
        pe_cos_t = torch.tensor(0.0, device=device)
        loss_vis = torch.tensor(0.0, device=device)
        loss_pe = torch.tensor(0.0, device=device)
        if not args.audio_only and t_vis is not None and t_pe is not None:
            # 1. Dual-Teacher Vision Step (Qwen4 ViT + Meta PE-Spatial-L14-448)
            size = res_choices[step % len(res_choices)]
            bsz = args.batch_size if size <= 384 else max(2, args.batch_size // 2)
            if img_cur + bsz > len(train_imgs):
                rng.shuffle(train_imgs)
                img_cur = 0
            b_imgs = train_imgs[img_cur : img_cur + bsz]
            img_cur += bsz

            imgs = load_image_batch(b_imgs, size, device, torch.bfloat16)
            imgs_448 = F.interpolate(imgs, size=(448, 448), mode="bilinear", align_corners=False)
            patches = t_vis.embed_images(imgs).detach().requires_grad_(True)
            tv_out = t_vis(patches.detach(), return_attn=True, return_intermediates=True)
            tp_grid = t_pe.forward_spatial_grid(imgs_448)  # [B, 32, 32, 1024]
            Hp, Wp = size // 16, size // 16
            tp_aligned = F.interpolate(
                tp_grid.permute(0, 3, 1, 2), size=(Hp, Wp), mode="bilinear", align_corners=False
            ).permute(0, 2, 3, 1).reshape(bsz, Hp * Wp, 1024)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                sv_out = student.encode_vision_full(patches, return_attn=True, return_intermediates=True)
                loss_vis, mv = compute_distillation_loss(sv_out, tv_out, cfg=dcfg)
                sv_pe = student.pe_spatial_proj(sv_out.tokens)
                pe_cos_t = F.cosine_similarity(sv_pe.float(), tp_aligned.detach().float(), dim=-1).mean()
                loss_pe = (1.0 - pe_cos_t) + 0.5 * F.smooth_l1_loss(sv_pe.float(), tp_aligned.detach().float())
                loss_v_total = loss_vis + args.pe_weight * loss_pe

            loss_v_total.backward()

        # 2. Audio Teacher Step (Real 32L Qwen3-Omni AuT) — alternating every step!
        if wav_cur + args.batch_size > len(train_wavs):
            rng.shuffle(train_wavs)
            wav_cur = 0
        b_wavs = train_wavs[wav_cur : wav_cur + args.batch_size]
        wav_cur += args.batch_size
        mels = load_mel_batch(b_wavs, 512, device, torch.bfloat16)
        ta_out = t_aud(mels).detach()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            sa_out, _ = student.encode_audio_full(mels)
            t_min = min(ta_out.shape[1], sa_out.shape[1])
            aud_cos_t = F.cosine_similarity(sa_out[:, :t_min].float(), ta_out[:, :t_min].float(), dim=-1).mean()
            loss_aud = args.audio_weight * (
                (1.0 - aud_cos_t) + 0.5 * F.smooth_l1_loss(sa_out[:, :t_min].float(), ta_out[:, :t_min].float())
            )

        loss_aud.backward()

        gnorm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0).item())
        if not math.isfinite(gnorm):
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()

        rec = {
            "step": step,
            "vis_cos": round(mv["cos_sim"], 4),
            "pe_cos": round(float(pe_cos_t.detach().item()), 4),
            "aud_cos": round(float(aud_cos_t.detach().item()), 4),
            "loss_vis": round(float(loss_vis.detach().item()), 4),
            "loss_pe": round(float(loss_pe.detach().item()), 4),
            "loss_aud": round(float(loss_aud.detach().item()), 4),
            "gnorm": round(gnorm, 2),
            "vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2) if device.type == "cuda" else 0.0,
            "elapsed_s": round(time.time() - t0, 1),
        }
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(rec) + "\n")

        if step == 1 or step % 40 == 0 or step == args.steps:
            print(
                f"[step {step:04d}/{args.steps}] vis_cos={rec['vis_cos']:.4f} pe_cos={rec['pe_cos']:.4f} "
                f"aud_cos={rec['aud_cos']:.4f} gnorm={rec['gnorm']:.2f} vram={rec['vram_gib']:.2f}GiB t={rec['elapsed_s']:.0f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            vm = _evaluate(n_batches=6)
            print(f"[val step {step:04d}] {json.dumps(vm)}", flush=True)
            score = vm["aud_aut_cos"] if args.audio_only else (vm["vis_qwen4_cos"] + vm["vis_pe_spatial_cos"] + vm["aud_aut_cos"])
            if score > best_score:
                best_score = score
                out_sd = {k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous() for k, v in student.state_dict().items()}
                out_sd.update(preserved_extra_sd)
                save_file(out_sd, str(args.out_dir / "smut_omni_best.safetensors"))

    final_st = args.out_dir / "smut_omni_final.safetensors"
    final_sd = {k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous() for k, v in student.state_dict().items()}
    final_sd.update(preserved_extra_sd)
    save_file(final_sd, str(final_st))
    cfg_doc = {**asdict(cfg), "audio_patch_f": args.audio_patch_f, "audio_patch_t": args.audio_patch_t}
    (args.out_dir / "smut_omni_v21_config.json").write_text(json.dumps(cfg_doc, indent=2) + "\n", encoding="utf-8")

    val_final = _evaluate(n_batches=8)
    summary = {
        "status": "SMUT_OMNI_V21_UNIFIED_DISTILL_COMPLETE",
        "steps": args.steps,
        "audio_patch_ft": [args.audio_patch_f, args.audio_patch_t],
        "params_m": round(sum(p.numel() for p in student.parameters()) / 1e6, 2),
        "val_step0": val0,
        "val_final": val_final,
        "vram_1080p": estimate_smut_arch_kv_bytes(1080, 1920, cfg=cfg),
        "vram_4k": estimate_smut_arch_kv_bytes(2160, 3840, cfg=cfg),
        "best_safetensors": str(args.out_dir / "smut_omni_best.safetensors"),
        "final_safetensors": str(final_st),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (args.out_dir / "distill_omni_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
