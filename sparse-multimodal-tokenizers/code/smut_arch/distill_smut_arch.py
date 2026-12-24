#!/usr/bin/env python3
"""Feature + Cosine + Attention-Map Distillation Harness for SMuT-Arch v2.1 (Track B).

Distills a frozen 27L dense Qwen4 ViT teacher into a hybrid `SMuTArchViT` student
(`L_local = 21` local-window/2D-GDN bottom + `L_global = 6` compressed-KV top).
Ready for GPU 1 training once unlocked; supports `--plan-only` and `--cpu-smoke` at 0% GPU.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

SMUT_ARCH_DIR = Path(__file__).resolve().parent
if str(SMUT_ARCH_DIR) not in sys.path:
    sys.path.insert(0, str(SMUT_ARCH_DIR))

from smut_arch_vit import (  # noqa: E402
    FeedForward,
    RMSNorm,
    SMuTArchConfig,
    SMuTArchOutput,
    SMuTArchViT,
    estimate_smut_arch_kv_bytes,
)

DEFAULT_QWEN4_VISION_SAFETENSORS = Path(os.environ.get("SMUT_TEACHER_VISION", "vision.safetensors"))
DEFAULT_CLEAN_IMAGE_DIRS: tuple[Path, ...] = tuple(
    Path(p) for p in os.environ.get("SMUT_IMAGE_DIRS", "data/images").split(os.pathsep) if p
)
QWEN4_VIT_MLP_RATIO = 4304.0 / 1152.0  # Exact match to Qwen4 ViT intermediate_size=4304


@dataclass
class DistillConfig:
    feat_weight: float = 1.0
    cos_weight: float = 1.0
    attn_weight: float = 0.5
    interm_weight: float = 0.25
    lr: float = 3e-4
    weight_decay: float = 1e-2
    max_grad_norm: float = 1.0
    steps: int = 200
    seed: int = 20261222


@dataclass
class TeacherOutput:
    tokens: torch.Tensor  # [B, N, D]
    global_attns: list[torch.Tensor] = field(default_factory=list)  # top L_global [B, H, N, N]
    intermediates: list[torch.Tensor] = field(default_factory=list)  # aligned [B, N, D]


class _DenseTeacherBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = RMSNorm(dim, eps=eps)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = RMSNorm(dim, eps=eps)
        self.mlp = FeedForward(dim, mlp_ratio=mlp_ratio)

    def forward(self, x: torch.Tensor, *, return_attn: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, N, D = x.shape
        H, hd = self.num_heads, self.head_dim
        qkv = self.qkv(self.norm1(x)).reshape(B, N, 3, H, hd)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        attn: torch.Tensor | None = None
        if return_attn:
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(hd)
            attn = torch.softmax(scores, dim=-1)
            out = torch.matmul(attn, v)
        else:
            out = F.scaled_dot_product_attention(q, k, v)
        h = x + self.proj(out.transpose(1, 2).reshape(B, N, D))
        h = h + self.mlp(self.norm2(h))
        return h, attn


class FrozenDenseViTTeacher(nn.Module):
    """Frozen dense global-attention ViT teacher (27L Qwen4 ViT topology or compact CPU smoke teacher)."""

    def __init__(
        self,
        *,
        d_model: int = 1152,
        num_heads: int = 16,
        num_layers: int = 27,
        top_global_layers: int = 6,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.top_global_layers = min(top_global_layers, num_layers)
        self.blocks = nn.ModuleList([_DenseTeacherBlock(d_model, num_heads, mlp_ratio=mlp_ratio) for _ in range(num_layers)])
        self.final_norm = RMSNorm(d_model)
        self.freeze()

    def freeze(self) -> "FrozenDenseViTTeacher":
        for p in self.parameters():
            p.requires_grad_(False)
        super().train(False)
        return self

    def train(self, mode: bool = True) -> "FrozenDenseViTTeacher":  # noqa: ARG002
        return super().train(False)

    @torch.no_grad()
    def forward(
        self,
        patches: torch.Tensor,
        *,
        return_attn: bool = True,
        return_intermediates: bool = False,
    ) -> TeacherOutput:
        B, Hp, Wp, D = patches.shape
        x = patches.reshape(B, Hp * Wp, D)
        attns: list[torch.Tensor] = []
        interms: list[torch.Tensor] = []
        top_start = self.num_layers - self.top_global_layers
        for idx, blk in enumerate(self.blocks):
            want_attn = return_attn and (idx >= top_start)
            x, attn = blk(x, return_attn=want_attn)
            if want_attn and attn is not None:
                attns.append(attn)
            if return_intermediates:
                interms.append(x)
        return TeacherOutput(tokens=self.final_norm(x), global_attns=attns, intermediates=interms)


def _align_teacher_attn_to_student_slots(t_attn: torch.Tensor, target_k: int) -> torch.Tensor:
    """Pool teacher dense attention `[B, H, Nq, Nk_t]` along key axis to match student `[B, H, Nq, target_k]`."""
    if t_attn.shape[-1] == target_k:
        return t_attn
    B, H, Nq, Nk = t_attn.shape
    pooled = F.adaptive_avg_pool1d(t_attn.reshape(B * H * Nq, 1, Nk), target_k).reshape(B, H, Nq, target_k)
    pooled = pooled.clamp(min=1e-8)
    return pooled / pooled.sum(dim=-1, keepdim=True)


def compute_distillation_loss(
    student_out: SMuTArchOutput,
    teacher_out: TeacherOutput,
    cfg: DistillConfig | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute Feature (SmoothL1) + Cosine + Attention-Map KL distillation loss."""
    c = cfg or DistillConfig()
    s_tok = student_out.tokens.float()
    t_tok = teacher_out.tokens.detach().float()

    loss_feat = F.smooth_l1_loss(s_tok, t_tok)
    cos_sim = F.cosine_similarity(s_tok, t_tok, dim=-1).mean()
    loss_cos = 1.0 - cos_sim

    loss_attn = torch.zeros((), dtype=torch.float32, device=s_tok.device)
    n_attn_pairs = min(len(student_out.global_attns), len(teacher_out.global_attns))
    if n_attn_pairs > 0 and c.attn_weight > 0.0:
        for s_a, t_a in zip(student_out.global_attns[-n_attn_pairs:], teacher_out.global_attns[-n_attn_pairs:]):
            t_aligned = _align_teacher_attn_to_student_slots(t_a.detach().float(), s_a.shape[-1])
            s_log = torch.log(s_a.float().clamp(min=1e-8))
            t_p = t_aligned.clamp(min=1e-8)
            # Per-query KL(teacher || student) averaged over batch, heads, and query tokens.
            kl = (t_p * (torch.log(t_p) - s_log)).sum(dim=-1).mean()
            loss_attn = loss_attn + kl
        loss_attn = loss_attn / n_attn_pairs

    loss_interm = torch.zeros((), dtype=torch.float32, device=s_tok.device)
    if c.interm_weight > 0.0 and student_out.intermediates and teacher_out.intermediates:
        # Align the boundary output between bottom local stage and top global stage.
        s_mid = student_out.local_out.reshape_as(s_tok).float()
        mid_idx = min(len(teacher_out.intermediates) - 1, max(0, len(student_out.intermediates) - len(student_out.global_attns) - 1))
        t_mid = teacher_out.intermediates[mid_idx].detach().float()
        loss_interm = F.smooth_l1_loss(s_mid, t_mid)

    total = (
        c.feat_weight * loss_feat
        + c.cos_weight * loss_cos
        + c.attn_weight * loss_attn
        + c.interm_weight * loss_interm
    )
    metrics = {
        "loss_total": float(total.detach().item()),
        "loss_feat": float(loss_feat.detach().item()),
        "loss_cos": float(loss_cos.detach().item()),
        "cos_sim": float(cos_sim.detach().item()),
        "loss_attn": float(loss_attn.detach().item()),
        "loss_interm": float(loss_interm.detach().item()),
    }
    return total, metrics


def distill_step(
    student: SMuTArchViT,
    teacher: FrozenDenseViTTeacher,
    patches: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    cfg: DistillConfig | None = None,
) -> dict[str, float]:
    """Run one distillation optimization step (feature + cosine + attention-map) with finite-grad guard."""
    c = cfg or DistillConfig()
    student.train(True)
    teacher.freeze()

    t_out = teacher(patches, return_attn=True, return_intermediates=True)
    s_out = student.forward_full(patches, return_attn=True, return_intermediates=True)
    loss, metrics = compute_distillation_loss(s_out, t_out, cfg=c)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), c.max_grad_norm).item())
    if not math.isfinite(grad_norm):
        raise RuntimeError(f"Non-finite gradient norm in SMuT-Arch distillation: {grad_norm}")
    optimizer.step()
    metrics["grad_norm"] = grad_norm
    metrics["kv_vram_bytes"] = float(s_out.kv_vram_bytes)
    return metrics


def run_cpu_smoke() -> dict[str, Any]:
    """0%-GPU smoke test of SMuT-Arch v2.1 distillation + 1080p/4K VRAM budget audit."""
    torch.manual_seed(20261222)
    prod_cfg = SMuTArchConfig(d_model=1152, num_heads=16, l_local=21, l_global=6, local_mixer="window")
    vram_1080p = estimate_smut_arch_kv_bytes(1080, 1920, cfg=prod_cfg)
    vram_4k = estimate_smut_arch_kv_bytes(2160, 3840, cfg=prod_cfg)

    mini_cfg = SMuTArchConfig(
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
    student = SMuTArchViT(mini_cfg)
    teacher = FrozenDenseViTTeacher(d_model=64, num_heads=4, num_layers=5, top_global_layers=2, mlp_ratio=2.0)
    opt = torch.optim.AdamW(student.parameters(), lr=3e-3, weight_decay=1e-2)
    dcfg = DistillConfig(steps=4)
    patches = torch.randn(2, 8, 8, 64)

    first_m = distill_step(student, teacher, patches, opt, dcfg)
    last_m = first_m
    for _ in range(dcfg.steps - 1):
        last_m = distill_step(student, teacher, patches, opt, dcfg)

    return {
        "status": "SMUT_ARCH_DISTILL_CPU_SMOKE_OK",
        "gpu_touched": False,
        "teacher_vision_safetensors_present": DEFAULT_QWEN4_VISION_SAFETENSORS.is_file(),
        "vram_1080p": vram_1080p,
        "vram_4k": vram_4k,
        "step0": first_m,
        "step_last": last_m,
        "loss_decreased": last_m["loss_total"] < first_m["loss_total"],
    }


class _Qwen4VisionTeacherBlock(nn.Module):
    """Exact 1-to-1 Qwen4 ViT dense block (LayerNorm + QKV + Proj + GELU(tanh) MLP)."""

    def __init__(self, dim: int = 1152, num_heads: int = 16, intermediate_size: int = 4304) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.fc1 = nn.Linear(dim, intermediate_size)
        self.fc2 = nn.Linear(intermediate_size, dim)

    def forward(self, x: torch.Tensor, *, return_attn: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, N, D = x.shape
        H, hd = self.num_heads, self.head_dim
        qkv = self.qkv(self.norm1(x)).reshape(B, N, 3, H, hd)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        attn: torch.Tensor | None = None
        if return_attn:
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(hd)
            attn = torch.softmax(scores, dim=-1)
            out = torch.matmul(attn.to(v.dtype), v)
        else:
            out = F.scaled_dot_product_attention(q, k, v)
        h = x + self.proj(out.transpose(1, 2).reshape(B, N, D))
        h = h + self.fc2(F.gelu(self.fc1(self.norm2(h)), approximate="tanh"))
        return h, attn


class Qwen4VisionTeacher(nn.Module):
    """Real frozen 27-layer Qwen4 ViT teacher loaded directly from `vision.safetensors`."""

    def __init__(
        self,
        vision_safetensors: Path = DEFAULT_QWEN4_VISION_SAFETENSORS,
        *,
        top_global_layers: int = 6,
    ) -> None:
        super().__init__()
        self.d_model = 1152
        self.num_heads = 16
        self.num_layers = 27
        self.top_global_layers = top_global_layers
        self.patch_embed = nn.Conv3d(3, 1152, kernel_size=(2, 16, 16), stride=(2, 16, 16))
        self.pos_embed = nn.Parameter(torch.zeros(2304, 1152))
        self.blocks = nn.ModuleList([_Qwen4VisionTeacherBlock(1152, 16, 4304) for _ in range(27)])
        self.final_norm = nn.LayerNorm(1152, eps=1e-6)
        self._load_weights(vision_safetensors)
        for p in self.parameters():
            p.requires_grad_(False)
        super().train(False)

    def _load_weights(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"Qwen4 vision.safetensors not found: {path}")
        with safe_open(str(path), framework="pt", device="cpu") as f:
            self.patch_embed.weight.data.copy_(f.get_tensor("patch_embed.proj.weight"))
            self.patch_embed.bias.data.copy_(f.get_tensor("patch_embed.proj.bias"))
            self.pos_embed.data.copy_(f.get_tensor("pos_embed.weight"))
            self.final_norm.weight.data.copy_(f.get_tensor("merger.norm.weight"))
            self.final_norm.bias.data.copy_(f.get_tensor("merger.norm.bias"))
            for i, blk in enumerate(self.blocks):
                p = f"blocks.{i}"
                blk.norm1.weight.data.copy_(f.get_tensor(f"{p}.norm1.weight"))
                blk.norm1.bias.data.copy_(f.get_tensor(f"{p}.norm1.bias"))
                blk.qkv.weight.data.copy_(f.get_tensor(f"{p}.attn.qkv.weight"))
                blk.qkv.bias.data.copy_(f.get_tensor(f"{p}.attn.qkv.bias"))
                blk.proj.weight.data.copy_(f.get_tensor(f"{p}.attn.proj.weight"))
                blk.proj.bias.data.copy_(f.get_tensor(f"{p}.attn.proj.bias"))
                blk.norm2.weight.data.copy_(f.get_tensor(f"{p}.norm2.weight"))
                blk.norm2.bias.data.copy_(f.get_tensor(f"{p}.norm2.bias"))
                blk.fc1.weight.data.copy_(f.get_tensor(f"{p}.mlp.linear_fc1.weight"))
                blk.fc1.bias.data.copy_(f.get_tensor(f"{p}.mlp.linear_fc1.bias"))
                blk.fc2.weight.data.copy_(f.get_tensor(f"{p}.mlp.linear_fc2.weight"))
                blk.fc2.bias.data.copy_(f.get_tensor(f"{p}.mlp.linear_fc2.bias"))

    def train(self, mode: bool = True) -> "Qwen4VisionTeacher":  # noqa: ARG002
        return super().train(False)

    @torch.no_grad()
    def embed_images(self, images: torch.Tensor) -> torch.Tensor:
        """Convert normalized RGB images `[B, 3, H, W]` into patch grids `[B, H/16, W/16, 1152]`."""
        # Qwen4 temporal_patch_size=2 duplicates still frames along T=2
        vid = images.unsqueeze(2).repeat(1, 1, 2, 1, 1)  # [B, 3, 2, H, W]
        feats = self.patch_embed(vid).squeeze(2)  # [B, 1152, Hp, Wp]
        _, D, Hp, Wp = feats.shape
        pos_grid = self.pos_embed.view(48, 48, D).permute(2, 0, 1).unsqueeze(0).to(feats.dtype)
        pos_interp = F.interpolate(pos_grid, size=(Hp, Wp), mode="bilinear", align_corners=False)
        return (feats + pos_interp).permute(0, 2, 3, 1).contiguous()

    @torch.no_grad()
    def forward(
        self,
        patches: torch.Tensor,
        *,
        return_attn: bool = True,
        return_intermediates: bool = True,
    ) -> TeacherOutput:
        B, Hp, Wp, D = patches.shape
        x = patches.reshape(B, Hp * Wp, D)
        attns: list[torch.Tensor] = []
        interms: list[torch.Tensor] = []
        top_start = self.num_layers - self.top_global_layers
        for idx, blk in enumerate(self.blocks):
            want_attn = return_attn and (idx >= top_start)
            x, attn = blk(x, return_attn=want_attn)
            if want_attn and attn is not None:
                attns.append(attn)
            if return_intermediates:
                interms.append(x)
        return TeacherOutput(tokens=self.final_norm(x), global_attns=attns, intermediates=interms)


def warm_start_smut_from_qwen4_vision(student: SMuTArchViT, vision_safetensors: Path) -> int:
    """Copy matching Qwen4 27L ViT projection/MLP/norm weights into `SMuTArchViT` for fast convergence."""
    copied = 0
    with safe_open(str(vision_safetensors), framework="pt", device="cpu") as f:
        for i, blk in enumerate(student.local_blocks):
            p = f"blocks.{i}"
            blk.norm1.weight.data.copy_(f.get_tensor(f"{p}.norm1.weight"))
            blk.norm2.weight.data.copy_(f.get_tensor(f"{p}.norm2.weight"))
            if hasattr(blk.mixer, "qkv"):
                blk.mixer.qkv.weight.data.copy_(f.get_tensor(f"{p}.attn.qkv.weight"))
                blk.mixer.qkv.bias.data.copy_(f.get_tensor(f"{p}.attn.qkv.bias"))
                blk.mixer.proj.weight.data.copy_(f.get_tensor(f"{p}.attn.proj.weight"))
                blk.mixer.proj.bias.data.copy_(f.get_tensor(f"{p}.attn.proj.bias"))
                copied += 4
            if blk.mlp.fc1.weight.shape == f.get_tensor(f"{p}.mlp.linear_fc1.weight").shape:
                blk.mlp.fc1.weight.data.copy_(f.get_tensor(f"{p}.mlp.linear_fc1.weight"))
                blk.mlp.fc1.bias.data.copy_(f.get_tensor(f"{p}.mlp.linear_fc1.bias"))
                blk.mlp.fc2.weight.data.copy_(f.get_tensor(f"{p}.mlp.linear_fc2.weight"))
                blk.mlp.fc2.bias.data.copy_(f.get_tensor(f"{p}.mlp.linear_fc2.bias"))
                copied += 4

        l_local = len(student.local_blocks)
        for j, gblk in enumerate(student.global_blocks):
            p = f"blocks.{l_local + j}"
            gblk.norm_q.weight.data.copy_(f.get_tensor(f"{p}.norm1.weight"))
            gblk.norm_kv.weight.data.copy_(f.get_tensor(f"{p}.norm1.weight"))
            gblk.norm2.weight.data.copy_(f.get_tensor(f"{p}.norm2.weight"))
            qkv_w = f.get_tensor(f"{p}.attn.qkv.weight")
            qkv_b = f.get_tensor(f"{p}.attn.qkv.bias")
            qw, kw, vw = qkv_w.chunk(3, dim=0)
            qb, kb, vb = qkv_b.chunk(3, dim=0)
            gblk.q_proj.weight.data.copy_(qw)
            gblk.q_proj.bias.data.copy_(qb)
            gblk.k_proj.weight.data.copy_(kw)
            gblk.k_proj.bias.data.copy_(kb)
            gblk.v_proj.weight.data.copy_(vw)
            gblk.v_proj.bias.data.copy_(vb)
            gblk.out_proj.weight.data.copy_(f.get_tensor(f"{p}.attn.proj.weight"))
            gblk.out_proj.bias.data.copy_(f.get_tensor(f"{p}.attn.proj.bias"))
            copied += 8
            if gblk.mlp.fc1.weight.shape == f.get_tensor(f"{p}.mlp.linear_fc1.weight").shape:
                gblk.mlp.fc1.weight.data.copy_(f.get_tensor(f"{p}.mlp.linear_fc1.weight"))
                gblk.mlp.fc1.bias.data.copy_(f.get_tensor(f"{p}.mlp.linear_fc1.bias"))
                gblk.mlp.fc2.weight.data.copy_(f.get_tensor(f"{p}.mlp.linear_fc2.weight"))
                gblk.mlp.fc2.bias.data.copy_(f.get_tensor(f"{p}.mlp.linear_fc2.bias"))
                copied += 4

        student.final_norm.weight.data.copy_(f.get_tensor("merger.norm.weight"))
        copied += 1
    return copied


def collect_clean_image_paths(image_dirs: list[Path], seed: int = 20261222) -> tuple[list[Path], list[Path]]:
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    paths: list[Path] = []
    for d in image_dirs:
        s = str(d)
        if "sealed_evals" in s or "smut_v2_eval" in s:
            raise ValueError(f"QUARANTINE VIOLATION: eval image dir forbidden in training: {d}")
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.suffix.lower() in exts:
                paths.append(p)
    if not paths:
        raise RuntimeError(f"No clean images found in {image_dirs}")
    rng = random.Random(seed)
    rng.shuffle(paths)
    n_val = max(32, min(256, len(paths) // 10))
    return paths[n_val:], paths[:n_val]


def load_image_batch(paths: list[Path], size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    tensors: list[torch.Tensor] = []
    for p in paths:
        with Image.open(p) as img:
            rgb = img.convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
            arr = (arr - 0.5) / 0.5  # Qwen4 image_mean=0.5, image_std=0.5
            tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
    return torch.stack(tensors, dim=0).to(device=device, dtype=dtype, non_blocking=True)


def run_gpu_distillation(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_paths, val_paths = collect_clean_image_paths(args.image_dirs, seed=args.seed)
    print(f"[smut-v2.1] Clean images: train={len(train_paths)}, val={len(val_paths)}", flush=True)

    cfg = SMuTArchConfig(
        d_model=1152,
        num_heads=16,
        mlp_ratio=QWEN4_VIT_MLP_RATIO,
        l_local=21,
        l_global=6,
        local_mixer=args.local_mixer,
        window_size=8,
        shift_size=0,
        c02_keep_ratio=0.5,
        kv_quant_bits=4,
        kv_group_size=64,
        static_pool_stride=2,
    )
    teacher = Qwen4VisionTeacher(args.teacher_vision, top_global_layers=cfg.l_global).to(device=device, dtype=torch.bfloat16)
    student = SMuTArchViT(cfg)
    copied = warm_start_smut_from_qwen4_vision(student, args.teacher_vision)
    student = student.to(device=device, dtype=torch.bfloat16)
    print(f"[smut-v2.1] Warm-started {copied} tensors from real 27L Qwen4 ViT -> SMuTArchViT ({args.local_mixer})", flush=True)

    # Wrap local blocks with gradient checkpointing during training
    orig_forwards = [blk.forward for blk in student.local_blocks]

    def _enable_ckpt(enabled: bool) -> None:
        for blk, orig_fn in zip(student.local_blocks, orig_forwards):
            if enabled:
                def _ckpt_fn(x: torch.Tensor, *a: Any, _orig: Any = orig_fn, **kw: Any) -> torch.Tensor:
                    if x.requires_grad and not a and not kw:
                        return checkpoint(_orig, x, use_reentrant=False)
                    return _orig(x, *a, **kw)
                blk.forward = _ckpt_fn  # type: ignore[method-assign]
            else:
                blk.forward = orig_fn  # type: ignore[method-assign]

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-2)
    dcfg = DistillConfig(
        feat_weight=1.0,
        cos_weight=2.0,
        attn_weight=0.5,
        interm_weight=0.5,
        lr=args.lr,
        steps=args.steps,
        seed=args.seed,
    )

    def _lr_mult(step: int) -> float:
        warmup = max(20, args.steps // 15)
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, args.steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    @torch.no_grad()
    def _evaluate(n_batches: int = 8) -> dict[str, float]:
        _enable_ckpt(False)
        student.eval()
        agg: dict[str, float] = {"loss_total": 0.0, "cos_sim": 0.0, "loss_feat": 0.0, "loss_attn": 0.0}
        for bi in range(n_batches):
            b_paths = val_paths[(bi * args.batch_size) % len(val_paths) : ((bi + 1) * args.batch_size) % len(val_paths)]
            if len(b_paths) < args.batch_size:
                b_paths = val_paths[: args.batch_size]
            imgs = load_image_batch(b_paths, 384, device, torch.bfloat16)
            patches = teacher.embed_images(imgs)
            t_out = teacher(patches, return_attn=True, return_intermediates=True)
            s_out = student.forward_full(patches, return_attn=True, return_intermediates=True)
            _, m = compute_distillation_loss(s_out, t_out, cfg=dcfg)
            for k in agg:
                agg[k] += m[k] / float(n_batches)
        # Verify exact 0.0 P-frame clean-region drift on a real validation image
        p0 = teacher.embed_images(load_image_batch(val_paths[:1], 384, device, torch.bfloat16))
        p1 = p0.clone()
        p1[:, :8, :8, :] += 0.25  # dirty only top-left 8x8 window
        out0 = student.forward_full(p0)
        out1 = student.forward_pframe(p1, out0.state)
        clean_diff = float((out1.local_out[:, 8:, :, :] - out0.local_out[:, 8:, :, :]).abs().max().item())
        agg["pframe_clean_local_drift"] = clean_diff
        student.train(True)
        _enable_ckpt(True)
        return {k: round(v, 6) for k, v in agg.items()}

    val0 = _evaluate(n_batches=6)
    print(f"[val step 0000] {json.dumps(val0)}", flush=True)

    res_choices = [256, 384, 512]
    log_path = args.out_dir / "distill_metrics.jsonl"
    best_cos = -1.0
    t0 = time.time()
    rng = random.Random(args.seed + 13)
    cursor = 0

    _enable_ckpt(True)
    student.train(True)
    for step in range(1, args.steps + 1):
        mult = _lr_mult(step - 1)
        for g in opt.param_groups:
            g["lr"] = args.lr * mult

        size = res_choices[step % len(res_choices)]
        bsz = args.batch_size if size <= 384 else max(2, args.batch_size // 2)
        if cursor + bsz > len(train_paths):
            rng.shuffle(train_paths)
            cursor = 0
        b_paths = train_paths[cursor : cursor + bsz]
        cursor += bsz

        imgs = load_image_batch(b_paths, size, device, torch.bfloat16)
        patches = teacher.embed_images(imgs).detach().requires_grad_(True)
        t_out = teacher(patches.detach(), return_attn=True, return_intermediates=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            s_out = student.forward_full(patches, return_attn=True, return_intermediates=True)
            loss, m = compute_distillation_loss(s_out, t_out, cfg=dcfg)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), dcfg.max_grad_norm).item())
        if not math.isfinite(gnorm):
            print(f"[warn] step {step}: non-finite grad norm {gnorm}, skipping", flush=True)
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()

        rec = {
            "step": step,
            "res": size,
            "loss_total": round(m["loss_total"], 5),
            "cos_sim": round(m["cos_sim"], 5),
            "loss_feat": round(m["loss_feat"], 5),
            "loss_attn": round(m["loss_attn"], 5),
            "grad_norm": round(gnorm, 4),
            "vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2) if device.type == "cuda" else 0.0,
            "elapsed_s": round(time.time() - t0, 1),
        }
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(rec) + "\n")

        if step == 1 or step % 20 == 0 or step == args.steps:
            print(
                f"[step {step:04d}/{args.steps}] res={size} loss={rec['loss_total']:.4f} "
                f"cos={rec['cos_sim']:.4f} feat={rec['loss_feat']:.4f} attn={rec['loss_attn']:.4f} "
                f"gnorm={rec['grad_norm']:.2f} vram={rec['vram_gib']:.2f}GiB t={rec['elapsed_s']:.0f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            val_m = _evaluate(n_batches=8)
            print(f"[val step {step:04d}] {json.dumps(val_m)}", flush=True)
            if val_m["cos_sim"] > best_cos:
                best_cos = val_m["cos_sim"]
                save_file(
                    {k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous() for k, v in student.state_dict().items()},
                    str(args.out_dir / "smut_arch_v21_best.safetensors"),
                )

    final_st = args.out_dir / "smut_arch_v21_final.safetensors"
    save_file(
        {k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous() for k, v in student.state_dict().items()},
        str(final_st),
    )
    (args.out_dir / "smut_arch_v21_config.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n", encoding="utf-8")

    val_final = _evaluate(n_batches=10)
    summary = {
        "status": "SMUT_ARCH_V21_DISTILL_COMPLETE",
        "steps": args.steps,
        "local_mixer": args.local_mixer,
        "train_images": len(train_paths),
        "val_images": len(val_paths),
        "val_step0": val0,
        "val_final": val_final,
        "best_val_cos_sim": round(best_cos, 6),
        "vram_1080p": estimate_smut_arch_kv_bytes(1080, 1920, cfg=cfg),
        "vram_4k": estimate_smut_arch_kv_bytes(2160, 3840, cfg=cfg),
        "best_safetensors": str(args.out_dir / "smut_arch_v21_best.safetensors"),
        "final_safetensors": str(final_st),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (args.out_dir / "distill_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="SMuT-Arch v2.1 Distillation Harness (real Qwen4 ViT teacher).")
    ap.add_argument("--plan-only", action="store_true", help="Print production VRAM budget and distillation plan.")
    ap.add_argument("--cpu-smoke", action="store_true", help="Run zero-GPU CPU smoke test of distillation.")
    ap.add_argument("--train", action="store_true", help="Run real-GPU distillation from frozen 27L Qwen4 ViT.")
    ap.add_argument("--local-mixer", choices=("window", "gdn2d"), default="window")
    ap.add_argument("--teacher-vision", type=Path, default=DEFAULT_QWEN4_VISION_SAFETENSORS)
    ap.add_argument("--image-dirs", type=Path, nargs="+", default=list(DEFAULT_CLEAN_IMAGE_DIRS))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/smut_v21_distill"))
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()

    if args.plan_only:
        cfg = SMuTArchConfig(local_mixer=args.local_mixer, mlp_ratio=QWEN4_VIT_MLP_RATIO)
        print(json.dumps({
            "status": "SMUT_ARCH_DISTILL_PLAN_OK",
            "gpu_touched": False,
            "config": asdict(cfg),
            "teacher_vision": str(args.teacher_vision),
            "teacher_vision_exists": args.teacher_vision.is_file(),
            "vram_1080p": estimate_smut_arch_kv_bytes(1080, 1920, cfg=cfg),
            "vram_4k": estimate_smut_arch_kv_bytes(2160, 3840, cfg=cfg),
        }, indent=2))
        return 0

    if args.cpu_smoke:
        rep = run_cpu_smoke()
        print(json.dumps(rep, indent=2))
        assert rep["loss_decreased"], f"Expected distillation loss decrease: {rep}"
        return 0

    if args.train:
        run_gpu_distillation(args)
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
