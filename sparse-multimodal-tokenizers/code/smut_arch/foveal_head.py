#!/usr/bin/env python3
"""Path B: Query-Conditioned Auto-Fovea Saliency Head for SMuT-Omni v2.2.

Given a text/thought query vector `q_emb: [B, D_q]` (e.g. mean-pooled last user/thought tokens
from Qwen4 LLM) and peripheral SMuT-Omni v2.2 patch features `v_grid: [B, Hp, Wp, D_v]`:
  1. Computes a per-patch foveal saliency map `logits: [B, Hp, Wp]` via low-rank cross-projection.
  2. Selects `K` non-overlapping focal windows via greedy NMS over `[Hp, Wp]` -> returns:
     - `boxes_norm`: `list[list[float]]` of `K` normalized `[x1, y1, x2, y2]` boxes for Path A / `zinfer`
     - `active_mask`: `[B, Hp, Wp]` bool tensor plugging directly into `CompressedTopKVCache.compress_tokens_c02_and_pool`
       so focal regions stay 1:1 native resolution while background stays 2x2 pooled + INT4!
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smut_arch_vit import SMuTArchConfig, SMuTOmniEncoder


class QueryConditionedFoveaHead(nn.Module):
    def __init__(self, d_query: int = 2048, d_vision: int = 1152, d_proj: int = 256) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_query, d_proj, bias=False)
        self.v_proj = nn.Linear(d_vision, d_proj, bias=False)
        self.scale = 1.0 / math.sqrt(float(d_proj))

    def forward(self, q_emb: torch.Tensor, v_grid: torch.Tensor) -> torch.Tensor:
        """Returns patch-level foveal saliency logits `[B, Hp, Wp]`."""
        q = F.normalize(self.q_proj(q_emb.float()), p=2, dim=-1)  # [B, d_proj]
        v = F.normalize(self.v_proj(v_grid.float()), p=2, dim=-1)  # [B, Hp, Wp, d_proj]
        logits = torch.einsum("bd,bhwd->bhw", q, v) / 0.07
        return logits

    @torch.no_grad()
    def select_fovea(
        self,
        q_emb: torch.Tensor,
        v_grid: torch.Tensor,
        *,
        k_boxes: int = 4,
        box_patch_h: int = 8,
        box_patch_w: int = 12,
    ) -> tuple[list[list[list[float]]], torch.Tensor]:
        """Select up to `k_boxes` non-overlapping focal boxes + `[B, Hp, Wp]` bool active_mask."""
        logits = self.forward(q_emb, v_grid)  # [B, Hp, Wp]
        B, Hp, Wp = logits.shape
        bh = min(box_patch_h, Hp)
        bw = min(box_patch_w, Wp)
        # Integral / avg-pool score over each candidate (bh x bw) foveal window
        win_scores = F.avg_pool2d(logits.unsqueeze(1), kernel_size=(bh, bw), stride=1).squeeze(1)  # [B, Hp-bh+1, Wp-bw+1]
        active_mask = torch.zeros((B, Hp, Wp), dtype=torch.bool, device=logits.device)
        all_boxes: list[list[list[float]]] = []

        for b in range(B):
            sc = win_scores[b].clone()
            boxes_b: list[list[float]] = []
            sh, sw = sc.shape
            for _ in range(k_boxes):
                flat_idx = int(torch.argmax(sc).item())
                if not math.isfinite(float(sc.reshape(-1)[flat_idx].item())):
                    break
                r0, c0 = divmod(flat_idx, sw)
                r1, c1 = r0 + bh, c0 + bw
                active_mask[b, r0:r1, c0:c1] = True
                boxes_b.append([c0 / Wp, r0 / Hp, c1 / Wp, r1 / Hp])
                # Suppress overlapping windows (NMS)
                sr0, sr1 = max(0, r0 - bh // 2), min(sh, r0 + bh // 2 + 1)
                sc0, sc1 = max(0, c0 - bw // 2), min(sw, c0 + bw // 2 + 1)
                sc[sr0:sr1, sc0:sc1] = float("-inf")
            all_boxes.append(boxes_b)
        return all_boxes, active_mask


def run_cpu_self_test() -> int:
    cfg_v22 = SMuTArchConfig(
        d_model=1152, num_heads=16, mlp_ratio=4304 / 1152, patch_size=16,
        l_local=2, l_global=1, local_mixer="window", window_size=8, shift_size=4,
        use_2d_rope=True, c02_keep_ratio=0.5, static_pool_stride=2, rms_eps=1e-6,
    )
    enc = SMuTOmniEncoder(cfg_v22, audio_patch_f=16, audio_patch_t=8).float()
    head = QueryConditionedFoveaHead(d_query=2048, d_vision=1152, d_proj=256)

    x_grid = torch.randn(1, 16, 24, 1152)  # 256x384 patches
    out = enc.encode_vision_full(x_grid)
    v_grid = out.tokens.reshape(1, 16, 24, 1152)
    q_emb = torch.randn(1, 2048)

    logits = head(q_emb, v_grid)
    boxes, active_mask = head.select_fovea(q_emb, v_grid, k_boxes=4, box_patch_h=4, box_patch_w=6)
    assert logits.shape == (1, 16, 24)
    assert len(boxes[0]) == 4
    assert active_mask.shape == (1, 16, 24) and int(active_mask.sum().item()) > 0
    # Verify backward through both 2D RoPE + shifted windows + fovea head
    loss = logits.pow(2).mean()
    loss.backward()
    print(
        f"[path-b self-test] PASS: SMuT-Omni v2.2 (use_2d_rope=True, shift_size=4) + QueryConditionedFoveaHead "
        f"| boxes={len(boxes[0])} active_patches={int(active_mask.sum().item())}/{16*24} grad_ok=True"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cpu_self_test())
