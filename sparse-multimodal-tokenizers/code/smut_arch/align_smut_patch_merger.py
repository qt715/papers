#!/usr/bin/env python3
"""Fast 3-minute PatchMerger Alignment for SMuT-Omni v2.1 -> Qwen4 LLM 2048-dim Space.

Trains ONLY the 2x2 PatchMerger (~30M params: merger.norm, merger.linear_fc1, merger.linear_fc2)
on top of frozen SMuT-Omni v2.1 to match frozen Qwen4 ViT's post-merger 2048-dim embeddings
(MSE + Cosine loss), eliminating the 6x post-merger variance shift (`std 0.30 -> 0.052`)
for crisp OCR and GUI grounding inside `zinfer_m73_smut_omni`.
"""
from __future__ import annotations

import argparse
import glob
import os
import random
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
DEFAULT_SMUT_IN = Path(os.environ.get("SMUT_IN", "smut_omni_best.safetensors"))
DEFAULT_SMUT_OUT = Path(os.environ.get("SMUT_OUT", "smut_omni_aligned.safetensors"))


class StockQwen4ViTTeacher(nn.Module):
    """Exact frozen 27L Qwen4 ViT teacher loaded directly from `vision.safetensors` (~0.85 GiB)."""

    def __init__(self, sd: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self.sd = {k: v.contiguous() for k, v in sd.items()}

    @torch.no_grad()
    def forward_patches_and_target(self, patches_bf16: torch.Tensor, hp: int, wp: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (x_grid_with_pos [1, hp, wp, 1152], target_merged_2048 [hp*wp//4, 2048])."""
        sd = self.sd
        dev = patches_bf16.device
        pw = sd["patch_embed.proj.weight"].reshape(1152, 1536).to(torch.bfloat16)
        pb = sd["patch_embed.proj.bias"].to(torch.bfloat16)
        x = F.linear(patches_bf16, pw, pb).float()  # [N, 1152] in merge order (bh, bw, mh, mw)

        pos_tbl = sd["pos_embed.weight"].float().reshape(48, 48, 1152).permute(2, 0, 1).unsqueeze(0)
        pos_hw = F.interpolate(pos_tbl, size=(hp, wp), mode="bilinear", align_corners=True).squeeze(0).permute(1, 2, 0)
        pos_m = pos_hw.reshape(hp // 2, 2, wp // 2, 2, 1152).permute(0, 2, 1, 3, 4).reshape(hp * wp, 1152)
        x = x + pos_m

        x_grid = x.reshape(hp // 2, wp // 2, 2, 2, 1152).permute(0, 2, 1, 3, 4).reshape(1, hp, wp, 1152).to(torch.bfloat16)

        # Build 2D axial RoPE matching vision.rs (theta=10000, dim=36 -> cos/sin [N, 72])
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 36, 2, device=dev, dtype=torch.float32) / 36.0))
        rows = torch.arange(hp, device=dev, dtype=torch.float32)
        cols = torch.arange(wp, device=dev, dtype=torch.float32)
        rr, cc = torch.meshgrid(rows, cols, indexing="ij")
        r_m = rr.reshape(hp // 2, 2, wp // 2, 2).permute(0, 2, 1, 3).reshape(-1)
        c_m = cc.reshape(hp // 2, 2, wp // 2, 2).permute(0, 2, 1, 3).reshape(-1)
        freqs = torch.cat([torch.outer(r_m, inv_freq), torch.outer(c_m, inv_freq)], dim=-1)  # [N, 36]
        emb = torch.cat([freqs, freqs], dim=-1)  # [N, 72]
        cos = emb.cos().unsqueeze(1)  # [N, 1, 72]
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

        hm = F.layer_norm(h, (1152,), sd["merger.norm.weight"].float(), sd["merger.norm.bias"].float(), eps=1e-6)
        hm = hm.reshape(-1, 4608).to(torch.bfloat16)
        hm = F.gelu(F.linear(hm, sd["merger.linear_fc1.weight"].to(torch.bfloat16), sd["merger.linear_fc1.bias"].to(torch.bfloat16)))
        target = F.linear(hm, sd["merger.linear_fc2.weight"].to(torch.bfloat16), sd["merger.linear_fc2.bias"].to(torch.bfloat16)).float()
        return x_grid, target


class TrainablePatchMerger(nn.Module):
    def __init__(self, vis_sd: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(1152, eps=1e-6)
        self.linear_fc1 = nn.Linear(4608, 4608)
        self.linear_fc2 = nn.Linear(4608, 2048)
        with torch.no_grad():
            self.norm.weight.copy_(vis_sd["merger.norm.weight"].float())
            self.norm.bias.copy_(vis_sd["merger.norm.bias"].float())
            self.linear_fc1.weight.copy_(vis_sd["merger.linear_fc1.weight"].float())
            self.linear_fc1.bias.copy_(vis_sd["merger.linear_fc1.bias"].float())
            self.linear_fc2.weight.copy_(vis_sd["merger.linear_fc2.weight"].float())
            self.linear_fc2.bias.copy_(vis_sd["merger.linear_fc2.bias"].float())

    def forward(self, x_m: torch.Tensor) -> torch.Tensor:
        h = self.norm(x_m).reshape(-1, 4608)
        h = F.gelu(self.linear_fc1(h))
        return self.linear_fc2(h)


def load_image_patches(path: Path, max_side: int = 512) -> tuple[torch.Tensor, int, int]:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    scale = min(1.0, max_side / max(w, h))
    rw = max(32, int(round(w * scale / 32.0)) * 32)
    rh = max(32, int(round(h * scale / 32.0)) * 32)
    im = im.resize((rw, rh), Image.BICUBIC)
    arr = np.asarray(im, dtype=np.float32) * (2.0 / 255.0) - 1.0  # [rh, rw, 3]
    hp, wp = rh // 16, rw // 16
    # Pack [bh, bw, mh, mw, 3, 2, 16, 16]
    arr_chw = arr.transpose(2, 0, 1)  # [3, rh, rw]
    arr_2 = np.stack([arr_chw, arr_chw], axis=1)  # [3, 2, rh, rw]
    patches = arr_2.reshape(3, 2, hp // 2, 2, 16, wp // 2, 2, 16).transpose(2, 5, 3, 6, 0, 1, 4, 7).reshape(hp * wp, 1536)
    return torch.from_numpy(patches).to(torch.bfloat16), hp, wp


def main() -> int:
    ap = argparse.ArgumentParser(description="Fast PatchMerger Alignment for SMuT-Omni -> Qwen4 LLM 2048-dim space.")
    ap.add_argument("--vision-safetensors", type=Path, default=DEFAULT_VISION_SAFETENSORS)
    ap.add_argument("--smut-in", type=Path, default=DEFAULT_SMUT_IN)
    ap.add_argument("--smut-out", type=Path, default=DEFAULT_SMUT_OUT)
    ap.add_argument("--image-dirs", type=Path, nargs="+", required=True, help="Directories of PNG/JPG images for alignment")
    ap.add_argument("--use-2d-rope", action="store_true")
    ap.add_argument("--audio-stem-type", choices=("linear", "convnext"), default="linear")
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda:0")
    vis_sd = load_file(str(args.vision_safetensors), device="cuda:0")
    smut_sd = load_file(str(args.smut_in), device="cuda:0")

    teacher = StockQwen4ViTTeacher(vis_sd)
    cfg = SMuTArchConfig(
        d_model=1152, num_heads=16, mlp_ratio=4304 / 1152, patch_size=16,
        l_local=21, l_global=6, local_mixer="window", window_size=8, shift_size=0,
        use_2d_rope=args.use_2d_rope, audio_stem_type=args.audio_stem_type,
        c02_keep_ratio=0.5, static_pool_stride=2, rms_eps=1e-6,
    )
    student = SMuTOmniEncoder(cfg, audio_patch_f=16, audio_patch_t=8).to(dev, dtype=torch.bfloat16)
    student.load_state_dict({k: v for k, v in smut_sd.items() if not k.startswith("merger.")}, strict=True)
    student.eval()
    for p in student.parameters():
        p.requires_grad_(False)

    merger = TrainablePatchMerger(vis_sd).to(dev)
    opt = torch.optim.AdamW(merger.parameters(), lr=3e-4, weight_decay=1e-4)

    img_paths: list[Path] = []
    for d in args.image_dirs:
        img_paths.extend(Path(p) for p in sorted(glob.glob(str(d / "**" / "*.png"), recursive=True))[:120])
        img_paths.extend(Path(p) for p in sorted(glob.glob(str(d / "**" / "*.jpg"), recursive=True))[:120])
    random.Random(42).shuffle(img_paths)
    print(f"[align-merger] Loaded {len(img_paths)} images on {dev}", flush=True)

    # Pre-cache (smut_pre_merger, stock_post_merger) pairs for 48 diverse images (~20s) for ultra-fast training!
    cache: list[tuple[torch.Tensor, torch.Tensor]] = []
    for p in img_paths[:64]:
        try:
            patches, hp, wp = load_image_patches(p, max_side=512)
            patches = patches.to(dev)
            with torch.no_grad():
                x_grid, target = teacher.forward_patches_and_target(patches, hp, wp)
                s_tok = student.encode_vision_full(x_grid).tokens.float()  # [1, hp*wp, 1152]
                s_m = s_tok.reshape(hp, wp, 1152).reshape(hp // 2, 2, wp // 2, 2, 1152).permute(0, 2, 1, 3, 4).reshape(hp * wp, 1152)
            cache.append((s_m.cpu(), target.cpu()))
        except Exception:
            continue
    print(f"[align-merger] Cached {len(cache)} real image feature pairs in {time.time() - t0:.1f}s", flush=True)
    assert len(cache) >= 8

    val_pairs = cache[:6]
    train_pairs = cache[6:]

    def eval_val() -> tuple[float, float, float]:
        merger.eval()
        coss, mses, stds = [], [], []
        with torch.no_grad():
            for sm, tgt in val_pairs:
                pred = merger(sm.to(dev))
                tgt_g = tgt.to(dev)
                coss.append(F.cosine_similarity(pred, tgt_g, dim=-1).mean().item())
                mses.append(F.mse_loss(pred, tgt_g).item())
                stds.append(pred.std().item())
        return float(np.mean(coss)), float(np.mean(mses)), float(np.mean(stds))

    c0, m0, s0 = eval_val()
    tgt_std = float(np.mean([t.std().item() for _, t in val_pairs]))
    print(f"[align-merger] step=0 val_cos={c0:.4f} val_mse={m0:.5f} pred_std={s0:.4f} (target_std={tgt_std:.4f})", flush=True)

    steps = 300
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
    rng = random.Random(2026)
    for step in range(1, steps + 1):
        merger.train()
        sm, tgt = rng.choice(train_pairs)
        sm_g, tgt_g = sm.to(dev), tgt.to(dev)
        pred = merger(sm_g)
        mse = F.mse_loss(pred, tgt_g)
        cos_l = (1.0 - F.cosine_similarity(pred, tgt_g, dim=-1)).mean()
        loss = mse * 100.0 + cos_l
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(merger.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 50 == 0 or step == steps:
            cv, mv, sv = eval_val()
            print(f"[align-merger] step={step}/{steps} val_cos={cv:.4f} val_mse={mv:.5f} pred_std={sv:.4f} (tgt={tgt_std:.4f})", flush=True)

    # Save aligned SMuT-Omni v2.1 sidecar (all 311 SMuT tensors + 6 aligned merger.* tensors!)
    out_sd = {k: v.cpu() for k, v in smut_sd.items()}
    out_sd["merger.norm.weight"] = merger.norm.weight.detach().float().cpu()
    out_sd["merger.norm.bias"] = merger.norm.bias.detach().float().cpu()
    out_sd["merger.linear_fc1.weight"] = merger.linear_fc1.weight.detach().to(torch.bfloat16).cpu()
    out_sd["merger.linear_fc1.bias"] = merger.linear_fc1.bias.detach().float().cpu()
    out_sd["merger.linear_fc2.weight"] = merger.linear_fc2.weight.detach().to(torch.bfloat16).cpu()
    out_sd["merger.linear_fc2.bias"] = merger.linear_fc2.bias.detach().float().cpu()
    args.smut_out.parent.mkdir(parents=True, exist_ok=True)
    save_file(out_sd, str(args.smut_out))
    print(f"[align-merger] Saved -> {args.smut_out} ({len(out_sd)} tensors, elapsed={time.time() - t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
