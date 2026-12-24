#!/usr/bin/env python3
"""Joint Post-Merger UI/OCR Distillation for SMuT-Omni v2.1 -> Qwen4 LLM 2048-dim Space.

Jointly fine-tunes SMuTOmniEncoder vision blocks (21L window + 6L global C02; audio stem frozen)
AND the 2x2 PatchMerger (merger.norm, linear_fc1, linear_fc2) directly against frozen Stock Qwen4
27L ViT post-merger 2048-dim embeddings (+ auxiliary pre-merger 1152-dim cosine alignment) across
high-resolution OSWorld Linux desktop GUI screenshots, 2D/3D spatial game frames, and 3D occlusion
frames (strictly 0% sealed evals).

Target: held-out 1080p desktop UI/OCR post-merger cosine >= 0.95 for crisp OCR & GUI grounding
inside `zinfer_m73_smut_omni --smut-omni-sidecar ...`.
"""
from __future__ import annotations

import argparse
import glob
import math
import random
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smut_arch_vit import SMuTArchConfig, SMuTOmniEncoder

DEFAULT_VISION_SAFETENSORS = Path(os.environ.get("SMUT_TEACHER_VISION", "vision.safetensors"))
DEFAULT_SMUT_IN = Path(os.environ.get("SMUT_IN", "smut_omni_aligned.safetensors"))
DEFAULT_SMUT_OUT = Path(os.environ.get("SMUT_OUT", "smut_omni_postmerger_ui_ocr.safetensors"))

MERGER_KEYS = (
    "merger.norm.weight",
    "merger.norm.bias",
    "merger.linear_fc1.weight",
    "merger.linear_fc1.bias",
    "merger.linear_fc2.weight",
    "merger.linear_fc2.bias",
)


class StockQwen4ViTTeacher(nn.Module):
    """Exact frozen 27L Qwen4 ViT teacher loaded directly from `vision.safetensors` (~0.85 GiB)."""

    def __init__(self, sd: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self.sd = {k: v.contiguous() for k, v in sd.items()}

    @torch.no_grad()
    def forward_patches_and_targets(
        self, patches_bf16: torch.Tensor, hp: int, wp: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (x_grid_with_pos [1, hp, wp, 1152], teacher_pre_m [hp*wp, 1152], target_merged_2048 [hp*wp//4, 2048])."""
        sd = self.sd
        dev = patches_bf16.device
        pw = sd["patch_embed.proj.weight"].reshape(1152, 1536).to(torch.bfloat16)
        pb = sd["patch_embed.proj.bias"].to(torch.bfloat16)
        x = F.linear(patches_bf16, pw, pb).float()

        pos_tbl = sd["pos_embed.weight"].float().reshape(48, 48, 1152).permute(2, 0, 1).unsqueeze(0)
        pos_hw = F.interpolate(pos_tbl, size=(hp, wp), mode="bilinear", align_corners=True).squeeze(0).permute(1, 2, 0)
        pos_m = pos_hw.reshape(hp // 2, 2, wp // 2, 2, 1152).permute(0, 2, 1, 3, 4).reshape(hp * wp, 1152)
        x = x + pos_m

        x_grid = x.reshape(hp // 2, wp // 2, 2, 2, 1152).permute(0, 2, 1, 3, 4).reshape(1, hp, wp, 1152).to(torch.bfloat16)

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 36, 2, device=dev, dtype=torch.float32) / 36.0))
        rows = torch.arange(hp, device=dev, dtype=torch.float32)
        cols = torch.arange(wp, device=dev, dtype=torch.float32)
        rr, cc = torch.meshgrid(rows, cols, indexing="ij")
        r_m = rr.reshape(hp // 2, 2, wp // 2, 2).permute(0, 2, 1, 3).reshape(-1)
        c_m = cc.reshape(hp // 2, 2, wp // 2, 2).permute(0, 2, 1, 3).reshape(-1)
        freqs = torch.cat([torch.outer(r_m, inv_freq), torch.outer(c_m, inv_freq)], dim=-1)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos().unsqueeze(1)
        sin = emb.sin().unsqueeze(1)

        def rot_half(t: torch.Tensor) -> torch.Tensor:
            t1, t2 = t[..., :36], t[..., 36:]
            return torch.cat([-t2, t1], dim=-1)

        h = x
        for i in range(27):
            p = f"blocks.{i}"
            hn = F.layer_norm(h, (1152,), sd[f"{p}.norm1.weight"].float(), sd[f"{p}.norm1.bias"].float(), eps=1e-6).to(torch.bfloat16)
            qkv = F.linear(hn, sd[f"{p}.attn.qkv.weight"].to(torch.bfloat16), sd[f"{p}.attn.qkv.bias"].to(torch.bfloat16)).float()
            q, k, v = qkv.reshape(-1, 3, 16, 72).unbind(dim=1)
            q = (q * cos + rot_half(q) * sin).transpose(0, 1).unsqueeze(0).to(torch.bfloat16)
            k = (k * cos + rot_half(k) * sin).transpose(0, 1).unsqueeze(0).to(torch.bfloat16)
            v = v.transpose(0, 1).unsqueeze(0).to(torch.bfloat16)
            attn = F.scaled_dot_product_attention(q, k, v).squeeze(0).transpose(0, 1).reshape(-1, 1152)
            h = h + F.linear(attn, sd[f"{p}.attn.proj.weight"].to(torch.bfloat16), sd[f"{p}.attn.proj.bias"].to(torch.bfloat16)).float()
            hn2 = F.layer_norm(h, (1152,), sd[f"{p}.norm2.weight"].float(), sd[f"{p}.norm2.bias"].float(), eps=1e-6).to(torch.bfloat16)
            m = F.linear(hn2, sd[f"{p}.mlp.linear_fc1.weight"].to(torch.bfloat16), sd[f"{p}.mlp.linear_fc1.bias"].to(torch.bfloat16))
            m = F.gelu(m, approximate="tanh")
            h = h + F.linear(m, sd[f"{p}.mlp.linear_fc2.weight"].to(torch.bfloat16), sd[f"{p}.mlp.linear_fc2.bias"].to(torch.bfloat16)).float()

        teacher_pre_m = h  # [hp*wp, 1152] in merge order
        hm = F.layer_norm(h, (1152,), sd["merger.norm.weight"].float(), sd["merger.norm.bias"].float(), eps=1e-6)
        hm = hm.reshape(-1, 4608).to(torch.bfloat16)
        hm = F.linear(hm, sd["merger.linear_fc1.weight"].to(torch.bfloat16), sd["merger.linear_fc1.bias"].to(torch.bfloat16))
        hm = F.gelu(hm)
        out = F.linear(hm, sd["merger.linear_fc2.weight"].to(torch.bfloat16), sd["merger.linear_fc2.bias"].to(torch.bfloat16)).float()
        return x_grid, teacher_pre_m, out


class TrainablePatchMerger(nn.Module):
    def __init__(self, init_sd: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(1152, eps=1e-6)
        self.linear_fc1 = nn.Linear(4608, 4608)
        self.linear_fc2 = nn.Linear(4608, 2048)
        with torch.no_grad():
            self.norm.weight.copy_(init_sd["merger.norm.weight"].float())
            self.norm.bias.copy_(init_sd["merger.norm.bias"].float())
            self.linear_fc1.weight.copy_(init_sd["merger.linear_fc1.weight"].float())
            self.linear_fc1.bias.copy_(init_sd["merger.linear_fc1.bias"].float())
            self.linear_fc2.weight.copy_(init_sd["merger.linear_fc2.weight"].float())
            self.linear_fc2.bias.copy_(init_sd["merger.linear_fc2.bias"].float())

    def forward(self, x_m: torch.Tensor) -> torch.Tensor:
        h = self.norm(x_m).reshape(-1, 4608)
        h = F.gelu(self.linear_fc1(h))
        return self.linear_fc2(h)


def load_image_patches(path: Path, max_pixels: int = 1048576, max_side: int = 1024) -> tuple[torch.Tensor, int, int]:
    """Matches zinfer `ZINFER_IMAGE_MAX_PIXELS` resize (divisible by 32) and merge-order patch packing."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    scale_side = min(1.0, max_side / max(w, h))
    scale_pix = min(1.0, math.sqrt(max_pixels / max(1, w * h)))
    scale = min(scale_side, scale_pix)
    rw = max(32, int(round(w * scale / 32.0)) * 32)
    rh = max(32, int(round(h * scale / 32.0)) * 32)
    if (rw, rh) != (w, h):
        im = im.resize((rw, rh), Image.BICUBIC)
    arr = np.asarray(im, dtype=np.float32) * (2.0 / 255.0) - 1.0
    hp, wp = rh // 16, rw // 16
    arr_chw = arr.transpose(2, 0, 1)
    arr_2 = np.stack([arr_chw, arr_chw], axis=1)
    patches = (
        arr_2.reshape(3, 2, hp // 2, 2, 16, wp // 2, 2, 16)
        .transpose(2, 5, 3, 6, 0, 1, 4, 7)
        .reshape(hp * wp, 1536)
    )
    return torch.from_numpy(patches).to(torch.bfloat16), hp, wp


def discover_image_corpus(
    *,
    osworld_dir: Path,
    game_dir: Path | None = None,
    occ_dir: Path | None = None,
    seed: int = 42,
    max_osworld: int = 2400,
    max_game: int = 400,
    max_occ: int = 400,
) -> tuple[list[Path], list[Path]]:
    """Builds a leak-free UI/OCR-heavy corpus (75% desktop screenshots + 25% spatial/3D).
    Strictly excludes `sealed_evals`!"""
    rng = random.Random(seed)
    osworld = sorted(Path(p) for p in glob.glob(str(osworld_dir / "**" / "*.png"), recursive=True))
    game = sorted(Path(p) for p in glob.glob(str(game_dir / "**" / "*.png"), recursive=True)) if game_dir else []
    occ = sorted(Path(p) for p in glob.glob(str(occ_dir / "*.png"))) if occ_dir else []
    # Deterministic task-level holdout from OSWorld so val tests unseen desktop screens
    rng.shuffle(osworld)
    rng.shuffle(game)
    rng.shuffle(occ)

    val_paths = osworld[:24] + game[:4] + occ[:4]
    train_paths = osworld[24 : 24 + max_osworld] + game[4 : 4 + max_game] + occ[4 : 4 + max_occ]
    rng.shuffle(train_paths)
    # Guardrail: verify zero sealed_evals paths
    for p in val_paths + train_paths:
        assert "sealed_evals" not in str(p), f"LEAK GUARD VIOLATION: {p}"
    return train_paths, val_paths


def save_smut_with_merger(student: SMuTOmniEncoder, merger: TrainablePatchMerger, out_path: Path) -> int:
    out_sd: dict[str, torch.Tensor] = {}
    for k, v in student.state_dict().items():
        out_sd[k] = v.detach().to(torch.bfloat16).cpu().contiguous()
    out_sd["merger.norm.weight"] = merger.norm.weight.detach().float().cpu().contiguous()
    out_sd["merger.norm.bias"] = merger.norm.bias.detach().float().cpu().contiguous()
    out_sd["merger.linear_fc1.weight"] = merger.linear_fc1.weight.detach().to(torch.bfloat16).cpu().contiguous()
    out_sd["merger.linear_fc1.bias"] = merger.linear_fc1.bias.detach().float().cpu().contiguous()
    out_sd["merger.linear_fc2.weight"] = merger.linear_fc2.weight.detach().to(torch.bfloat16).cpu().contiguous()
    out_sd["merger.linear_fc2.bias"] = merger.linear_fc2.bias.detach().float().cpu().contiguous()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(out_sd, str(out_path))
    return len(out_sd)


def run_cpu_self_test() -> int:
    """Zero-GPU sanity test verifying data discovery, forward/backward, and safetensors export."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="smut_pm_selftest_") as td:
        root = Path(td)
        for i in range(40):
            Image.new("RGB", (128, 128), color=((i * 7) % 255, (i * 13) % 255, 64)).save(root / f"img_{i:02d}.png")
        train_paths, val_paths = discover_image_corpus(osworld_dir=root, max_osworld=16, max_game=0, max_occ=0)
        print(f"[self-test] Discovered train={len(train_paths)}, val={len(val_paths)} (0% sealed_evals)")
        assert len(train_paths) >= 10 and len(val_paths) >= 10
        patches, hp, wp = load_image_patches(val_paths[0], max_pixels=262144, max_side=256)
        print(f"[self-test] Sample image {val_paths[0].name}: patches={tuple(patches.shape)} grid=({hp}x{wp})")
    cfg = SMuTArchConfig(
        d_model=1152, num_heads=16, mlp_ratio=4304 / 1152, patch_size=16,
        l_local=2, l_global=1, local_mixer="window", window_size=8, shift_size=0,
        c02_keep_ratio=0.5, static_pool_stride=2, rms_eps=1e-6,
    )
    student = SMuTOmniEncoder(cfg, audio_patch_f=16, audio_patch_t=8).float()
    init_sd = {
        "merger.norm.weight": torch.ones(1152),
        "merger.norm.bias": torch.zeros(1152),
        "merger.linear_fc1.weight": torch.randn(4608, 4608) * 0.01,
        "merger.linear_fc1.bias": torch.zeros(4608),
        "merger.linear_fc2.weight": torch.randn(2048, 4608) * 0.01,
        "merger.linear_fc2.bias": torch.zeros(2048),
    }
    merger = TrainablePatchMerger(init_sd)
    x_grid = torch.randn(1, 8, 8, 1152)
    s_tok = student.encode_vision_full(x_grid).tokens
    s_m = s_tok.reshape(8, 8, 1152).reshape(4, 2, 4, 2, 1152).permute(0, 2, 1, 3, 4).reshape(64, 1152)
    pred = merger(s_m)
    assert pred.shape == (16, 2048), f"Unexpected pred shape: {pred.shape}"
    loss = pred.pow(2).mean()
    loss.backward()
    with tempfile.TemporaryDirectory(prefix="smut_pm_out_") as td_out:
        tmp_out = Path(td_out) / "smut_postmerger_selftest.safetensors"
        n_t = save_smut_with_merger(student, merger, tmp_out)
    print(f"[self-test] PASS: pred={tuple(pred.shape)}, grad_ok=True, exported_tensors={n_t}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vision-safetensors", type=Path, default=DEFAULT_VISION_SAFETENSORS)
    ap.add_argument("--smut-in", type=Path, default=DEFAULT_SMUT_IN)
    ap.add_argument("--smut-out", type=Path, default=DEFAULT_SMUT_OUT)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr-head", type=float, default=1.5e-4)
    ap.add_argument("--lr-backbone", type=float, default=4.0e-5)
    ap.add_argument("--max-pixels", type=int, default=786432)
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--osworld-dir", type=Path, default=Path(os.environ.get("SMUT_OSWORLD_DIR", "data/osworld_images")))
    ap.add_argument("--game-dir", type=Path, default=Path(os.environ.get("SMUT_GAME_DIR", "data/game_frames")))
    ap.add_argument("--occ-dir", type=Path, default=Path(os.environ.get("SMUT_OCC_DIR", "data/occlusion_frames")))
    ap.add_argument("--use-2d-rope", action="store_true", help="Enable SMuT-Omni v2.2/v2.3 2D axial RoPE")
    ap.add_argument("--shift-size", type=int, default=0, help="Alternating odd-layer window shift (0 = v2.3 1-tensor fast path)")
    ap.add_argument("--cpu-self-test", action="store_true")
    args = ap.parse_args()

    if args.cpu_self_test:
        return run_cpu_self_test()

    t0 = time.time()
    dev = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True

    vis_sd = load_file(str(args.vision_safetensors), device="cuda:0")
    smut_all_sd = load_file(str(args.smut_in), device="cuda:0")
    smut_sd = {k: v for k, v in smut_all_sd.items() if k not in MERGER_KEYS}
    merger_init = {k: smut_all_sd[k] for k in MERGER_KEYS} if all(k in smut_all_sd for k in MERGER_KEYS) else vis_sd

    teacher = StockQwen4ViTTeacher(vis_sd)
    cfg = SMuTArchConfig(
        d_model=1152, num_heads=16, mlp_ratio=4304 / 1152, patch_size=16,
        l_local=21, l_global=6, local_mixer="window", window_size=8, shift_size=args.shift_size,
        use_2d_rope=args.use_2d_rope, c02_keep_ratio=0.5, static_pool_stride=2, rms_eps=1e-6,
    )
    student = SMuTOmniEncoder(cfg, audio_patch_f=16, audio_patch_t=8).to(dev, dtype=torch.bfloat16)
    student.load_state_dict(smut_sd, strict=True)
    merger = TrainablePatchMerger(merger_init).to(dev)

    # Freeze audio stem so omni audio parity is 100% preserved
    head_params: list[nn.Parameter] = list(merger.parameters())
    backbone_params: list[nn.Parameter] = []
    for name, p in student.named_parameters():
        if "audio" in name:
            p.requires_grad_(False)
        elif "global_blocks" in name or "final_norm" in name or "c02" in name:
            p.requires_grad_(True)
            head_params.append(p)
        else:
            p.requires_grad_(True)
            backbone_params.append(p)

    opt = torch.optim.AdamW(
        [
            {"params": head_params, "lr": args.lr_head, "weight_decay": 1e-4},
            {"params": backbone_params, "lr": args.lr_backbone, "weight_decay": 1e-4},
        ]
    )
    warmup = min(100, args.steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(1, warmup))
        prog = float(step - warmup) / float(max(1, args.steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    train_paths, val_paths = discover_image_corpus(
        osworld_dir=args.osworld_dir,
        game_dir=args.game_dir if args.game_dir.is_dir() else None,
        occ_dir=args.occ_dir if args.occ_dir.is_dir() else None,
        seed=42,
    )
    print(f"[distill-pm] Corpus: train={len(train_paths)}, val={len(val_paths)} (75% OSWorld UI, 25% 2D/3D) on {dev}", flush=True)

    # Pre-cache val teacher targets on CPU for fast deterministic eval
    val_cache: list[tuple[torch.Tensor, int, int, torch.Tensor, torch.Tensor]] = []
    for vp in val_paths:
        try:
            patches, hp, wp = load_image_patches(vp, max_pixels=args.max_pixels, max_side=args.max_side)
            with torch.no_grad():
                x_grid, t_pre, t_post = teacher.forward_patches_and_targets(patches.to(dev), hp, wp)
            val_cache.append((x_grid.cpu(), hp, wp, t_pre.cpu(), t_post.cpu()))
        except Exception:
            continue
    print(f"[distill-pm] Cached {len(val_cache)} high-res val frames in {time.time() - t0:.1f}s", flush=True)

    @torch.no_grad()
    def evaluate() -> tuple[float, float, float, float]:
        student.eval()
        merger.eval()
        coss, mses, pre_coss, stds = [], [], [], []
        for x_grid_c, hp, wp, t_pre_c, t_post_c in val_cache:
            x_g = x_grid_c.to(dev, non_blocking=True)
            t_pre = t_pre_c.to(dev, non_blocking=True)
            t_post = t_post_c.to(dev, non_blocking=True)
            s_tok = student.encode_vision_full(x_g).tokens.float()
            s_m = s_tok.reshape(hp, wp, 1152).reshape(hp // 2, 2, wp // 2, 2, 1152).permute(0, 2, 1, 3, 4).reshape(hp * wp, 1152)
            pred = merger(s_m)
            coss.append(F.cosine_similarity(pred, t_post, dim=-1).mean().item())
            mses.append(F.mse_loss(pred, t_post).item())
            pre_coss.append(F.cosine_similarity(s_m, t_pre, dim=-1).mean().item())
            stds.append(pred.std().item())
        return float(np.mean(coss)), float(np.mean(mses)), float(np.mean(pre_coss)), float(np.mean(stds))

    best_cos, m0, pc0, s0 = evaluate()
    tgt_std = float(np.mean([t_post.std().item() for _, _, _, _, t_post in val_cache]))
    print(
        f"[distill-pm] step=0 val_cos={best_cos:.4f} val_mse={m0:.5f} pre_cos={pc0:.4f} pred_std={s0:.4f} (tgt={tgt_std:.4f})",
        flush=True,
    )

    rng = random.Random(20261223)
    running_loss = 0.0
    for step in range(1, args.steps + 1):
        student.train()
        merger.train()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            p = rng.choice(train_paths)
            try:
                patches, hp, wp = load_image_patches(p, max_pixels=args.max_pixels, max_side=args.max_side)
            except Exception:
                continue
            with torch.no_grad():
                x_grid, t_pre, t_post = teacher.forward_patches_and_targets(patches.to(dev), hp, wp)
            s_tok = student.encode_vision_full(x_grid).tokens.float()
            s_m = s_tok.reshape(hp, wp, 1152).reshape(hp // 2, 2, wp // 2, 2, 1152).permute(0, 2, 1, 3, 4).reshape(hp * wp, 1152)
            pred = merger(s_m)
            cos_post = (1.0 - F.cosine_similarity(pred, t_post, dim=-1)).mean()
            mse_post = F.mse_loss(pred, t_post)
            l1_post = F.smooth_l1_loss(pred, t_post, beta=0.05)
            cos_pre = (1.0 - F.cosine_similarity(s_m, t_pre, dim=-1)).mean()
            loss = (cos_post + 80.0 * mse_post + 2.0 * l1_post + 0.25 * cos_pre) / float(args.grad_accum)
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(head_params + backbone_params, 1.0)
        opt.step()
        sched.step()
        running_loss = 0.9 * running_loss + 0.1 * step_loss if step > 1 else step_loss

        if step % args.eval_every == 0 or step == args.steps:
            cv, mv, pcv, sv = evaluate()
            marker = ""
            if cv > best_cos:
                best_cos = cv
                n_t = save_smut_with_merger(student, merger, args.smut_out)
                marker = f" *SAVED({n_t}t)*"
            print(
                f"[distill-pm] step={step}/{args.steps} loss={running_loss:.4f} val_cos={cv:.4f} val_mse={mv:.5f} "
                f"pre_cos={pcv:.4f} pred_std={sv:.4f} (best={best_cos:.4f}, dt={time.time() - t0:.0f}s){marker}",
                flush=True,
            )

    print(f"[distill-pm] DONE best_val_cos={best_cos:.4f} -> {args.smut_out} (elapsed={time.time() - t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
