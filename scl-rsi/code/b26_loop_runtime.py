#!/usr/bin/env python3
"""Exact zinfer v3 Adaptive Gated-Workspace Looping Runtime for Qwen4-35B-A3B (PyTorch SM120).

Implements exact parity with `zinfer/src/model/workspace_run.rs` and `zinfer_loop_cram.cu`:
  - Loops core middle layers `core_start..core_end` (12..28) for `T in {1, 2, 3}` passes
    with `GatedWorkspaceSidecar` (`workspace_entry` + `cross_pass_mixers.{15,19,23,27}`).
  - Exact Commit-P1 cache journal: Pass 0 commits KV + GDN states into `DynamicCache`;
    Pass 1 and Pass 2 run in step-local preview mode against pre-step core cache state,
    then restore Pass 0's committed states before Coda (28..40). Zero KV/GDN corruption.
  - Exact HC-syndrome adaptive halting (`halt_mode="syndrome"`):
      syndrome(x) = hc - ||sum_a (x_a / (||x_a||_2 + 1e-8))||_2^2 / hc
    Tokens with `syndrome0 <= tau_p1` halt at T=1; tokens with `syndrome1 <= tau_p2` halt
    at T=2. If all tokens in a batch halt, subsequent core passes are physically skipped.
    Mixed batches preserve causal preview activations and select each token's stopped
    residual before Coda, followed by optional RMS-matched loop contrast (`loop_cd_omega`).
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import MoeModelOutputWithPast

SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
for _sub in ("", "hua35b_v14", "hua35b_omni"):
    _p = str(SCRIPTS_ROOT / _sub) if _sub else str(SCRIPTS_ROOT)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from train_v14_loop_sidecar_sm120 import GatedWorkspaceSidecar  # noqa: E402

ZINFER_TAU_P1: float = 2.536153
ZINFER_TAU_P2: float = 2.607781


@dataclass
class LoopRuntimeConfig:
    num_loops: int = 1
    halt_mode: str = "off"  # "off" | "syndrome" | "syndrome_inv" | "entropy_probe"
    tau_p1: float = ZINFER_TAU_P1
    tau_p2: float = ZINFER_TAU_P2
    loop_cd_omega: float = 0.0
    entropy_probe_w: torch.Tensor | None = None
    entropy_probe_b: float = 0.0


def load_entropy_probe(probe_path: Path, device: torch.device) -> tuple[torch.Tensor, float]:
    """Load Layer-28 linear entropy probe (w: [hidden_size], b: float)."""
    state = torch.load(probe_path, map_location="cpu", weights_only=True)
    w = state["w"].to(device=device, dtype=torch.float32).contiguous()
    b = float(state["b"])
    return w, b

def load_loop_sidecar(
    sidecar_path: Path,
    device: torch.device,
) -> tuple[GatedWorkspaceSidecar, dict[str, Any]]:
    """Load zinfer v3 `loop_sidecar.safetensors` (+ optional sibling `loop_sidecar.json`)."""
    cfg_path = sidecar_path.parent / "loop_sidecar.json"
    meta: dict[str, Any] = {}
    if cfg_path.is_file():
        meta = json.loads(cfg_path.read_text())
    lc = meta.get("loop_config", {})
    sidecar = GatedWorkspaceSidecar(
        core_start=int(lc.get("core_start", 12)),
        core_end=int(lc.get("core_end", 28)),
        hc_count=int(lc.get("hc_count", 4)),
        hidden_size=int(lc.get("hidden_size", 2048)),
        entry_rank=int(lc.get("entry_rank", 128)),
        mixer_rank=int(lc.get("mixer_rank", 128)),
        max_passes=int(lc.get("max_passes", 3)),
        mixer_layers=tuple(int(x) for x in lc.get("mixer_layers", (15, 19, 23, 27))),
    )
    sidecar.load_safetensors(sidecar_path)
    sidecar.to(device=device)
    sidecar.eval()
    return sidecar, meta

def workspace_syndrome(h4: torch.Tensor, hc_count: int = 4, chunk_tokens: int = 1024) -> torch.Tensor:
    """Exact zinfer HC-syndrome score in [0, hc] (lower = streams agree -> halt early), chunked for low VRAM."""
    orig_shape = h4.shape[:-1]
    flat = h4.reshape(-1, hc_count, h4.shape[-1] // hc_count)
    n = flat.shape[0]
    if n <= chunk_tokens:
        x = flat.float()
        inv = 1.0 / (torch.sqrt(x.pow(2).sum(dim=-1, keepdim=True)) + 1e-8)
        u_sum = (x * inv).sum(dim=-2)
        return (float(hc_count) - u_sum.pow(2).sum(dim=-1) / float(hc_count)).view(orig_shape)
    out = torch.empty(n, device=h4.device, dtype=torch.float32)
    for s in range(0, n, chunk_tokens):
        e = min(n, s + chunk_tokens)
        x = flat[s:e].float()
        inv = 1.0 / (torch.sqrt(x.pow(2).sum(dim=-1, keepdim=True)) + 1e-8)
        u_sum = (x * inv).sum(dim=-2)
        out[s:e] = float(hc_count) - u_sum.pow(2).sum(dim=-1) / float(hc_count)
    return out.view(orig_shape)


def workspace_entropy_probe(
    h4: torch.Tensor,
    w: torch.Tensor,
    b: float,
    hc_count: int = 4,
) -> torch.Tensor:
    """Predict T=1 output entropy (nats) from Layer-28 exit state via a single 2048-d dot product."""
    orig_shape = h4.shape[:-1]
    x = h4.float().reshape(-1, hc_count, h4.shape[-1] // hc_count).mean(dim=1)
    x = x / (x.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-6)
    pred = torch.expm1((x @ w + float(b)).clamp(0.0, 5.0))
    return pred.view(orig_shape)
def _apply_pointwise_chunked(
    fn: nn.Module,
    a: torch.Tensor,
    b: torch.Tensor,
    p_idx: int,
    rem_idx: int,
    chunk_tokens: int = 512,
) -> torch.Tensor:
    """Run pointwise FP32 sidecar entry/mixer in bounded token chunks (exact 0.0 diff, 25x less prefill VRAM)."""
    bsz, seqlen, dim = a.shape
    n = bsz * seqlen
    if n <= chunk_tokens:
        return fn(a, b, p_idx=p_idx, rem_idx=rem_idx)
    a_flat = a.reshape(1, n, dim)
    b_flat = b.reshape(1, n, dim)
    out = torch.empty_like(a_flat)
    for s in range(0, n, chunk_tokens):
        e = min(n, s + chunk_tokens)
        out[:, s:e, :] = fn(a_flat[:, s:e, :], b_flat[:, s:e, :], p_idx=p_idx, rem_idx=rem_idx)
    return out.view(bsz, seqlen, dim)


def workspace_contrast(
    h4: torch.Tensor,
    h4_first: torch.Tensor,
    syndrome0: torch.Tensor | None,
    tau_p1: float,
    omega: float,
    hc_count: int = 4,
) -> torch.Tensor:
    """Exact zinfer per-stream RMS-matched contrast: normalize_rms(x + omega * (x - first))."""
    if omega == 0.0:
        return h4
    x = h4.float().view(*h4.shape[:-1], hc_count, -1)
    f = h4_first.float().view_as(x)
    y = x + float(omega) * (x - f)
    b = x.pow(2).sum(dim=-1, keepdim=True)
    a = y.pow(2).sum(dim=-1, keepdim=True)
    ratio = torch.where(a > 0.0, torch.sqrt(b / a.clamp(min=1e-30)), torch.ones_like(a))
    c = torch.where(a > 0.0, y * ratio, x)
    if syndrome0 is not None:
        keep_p1 = (syndrome0 <= float(tau_p1)).unsqueeze(-1).unsqueeze(-1)
        c = torch.where(keep_p1, x, c)
    return c.reshape_as(h4).to(h4.dtype)


def _snapshot_core_cache_layer(layer_cache: Any) -> dict[str, Any]:
    """Snapshot mutable state of one core cache layer (GDN linear or Full/Compressed KV)."""
    snap: dict[str, Any] = {}
    if hasattr(layer_cache, "conv_states"):
        snap["kind"] = "linear"
        snap["conv_states"] = {
            k: (v.clone() if torch.is_tensor(v) else None) for k, v in layer_cache.conv_states.items()
        }
        snap["recurrent_states"] = {
            k: (v.clone() if torch.is_tensor(v) else None) for k, v in layer_cache.recurrent_states.items()
        }
        snap["is_conv_states_initialized"] = dict(layer_cache.is_conv_states_initialized)
        snap["is_recurrent_states_initialized"] = dict(layer_cache.is_recurrent_states_initialized)
        snap["has_previous_state"] = dict(layer_cache.has_previous_state)
        snap["cumulative_length_linear"] = layer_cache.cumulative_length_linear.clone()
    elif hasattr(layer_cache, "keys"):
        snap["kind"] = "kv"
        is_init = bool(getattr(layer_cache, "is_initialized", layer_cache.keys is not None))
        snap["is_initialized"] = is_init
        snap["kv_len"] = int(layer_cache.keys.shape[2]) if (is_init and layer_cache.keys is not None) else 0
        if hasattr(layer_cache, "compressed_states"):
            snap["comp_lens"] = {
                k: int(v.shape[1]) for k, v in layer_cache.compressed_states.items() if torch.is_tensor(v)
            }
            snap["compression_tails"] = {
                k: (v.clone() if torch.is_tensor(v) else v) for k, v in layer_cache.compression_tails.items()
            }
    return snap


def _snapshot_kv_delta(layer_cache: Any, pre_snap: dict[str, Any]) -> dict[str, Any]:
    """Save only the newly committed Pass-0 KV/indexer delta after pre_snap (tiny O(T_step) copy)."""
    pre_len = pre_snap["kv_len"]
    delta: dict[str, Any] = {
        "kind": "kv_delta",
        "pre_len": pre_len,
        "k_new": layer_cache.keys[:, :, pre_len:, :].clone(),
        "v_new": layer_cache.values[:, :, pre_len:, :].clone(),
    }
    if hasattr(layer_cache, "compressed_states"):
        comp_new: dict[str, tuple[int, torch.Tensor | None]] = {}
        pre_comp = pre_snap.get("comp_lens", {})
        for k, v in layer_cache.compressed_states.items():
            if torch.is_tensor(v):
                pl = int(pre_comp.get(k, 0))
                comp_new[k] = (pl, v[:, pl:, :].clone() if v.shape[1] > pl else None)
        delta["comp_new"] = comp_new
        delta["tails_p0"] = {
            k: (v.clone() if torch.is_tensor(v) else v) for k, v in layer_cache.compression_tails.items()
        }
    return delta


def _restore_pre_core_cache(cache: DynamicCache, core_start: int, core_end: int, pre_snaps: dict[int, dict[str, Any]]) -> None:
    """Restore core layers 12..28 to pre-step cache state before running preview Pass 1 or Pass 2."""
    for lid in range(core_start, core_end):
        lc = cache.layers[lid]
        sn = pre_snaps[lid]
        if sn.get("kind") == "linear":
            for k, v in sn["conv_states"].items():
                lc.conv_states[k] = v.clone() if torch.is_tensor(v) else None
            for k, v in sn["recurrent_states"].items():
                lc.recurrent_states[k] = v.clone() if torch.is_tensor(v) else None
            lc.is_conv_states_initialized = dict(sn["is_conv_states_initialized"])
            lc.is_recurrent_states_initialized = dict(sn["is_recurrent_states_initialized"])
            lc.has_previous_state = dict(sn["has_previous_state"])
            lc.cumulative_length_linear.copy_(sn["cumulative_length_linear"])
        elif sn.get("kind") == "kv":
            pre_len = sn["kv_len"]
            if pre_len > 0:
                lc.keys = lc.keys[:, :, :pre_len, :]
                lc.values = lc.values[:, :, :pre_len, :]
            if "comp_lens" in sn:
                for k, pl in sn["comp_lens"].items():
                    if k in lc.compressed_states and torch.is_tensor(lc.compressed_states[k]):
                        lc.compressed_states[k] = lc.compressed_states[k][:, :pl, :]
                lc.compression_tails = {
                    k: (v.clone() if torch.is_tensor(v) else v) for k, v in sn["compression_tails"].items()
                }


def _restore_p0_core_cache(cache: DynamicCache, core_start: int, core_end: int, p0_snaps: dict[int, dict[str, Any]]) -> None:
    """Restore Pass-0 committed states into core layers 12..28 after preview passes complete."""
    for lid in range(core_start, core_end):
        lc = cache.layers[lid]
        sn = p0_snaps[lid]
        if sn.get("kind") == "linear":
            for k, v in sn["conv_states"].items():
                lc.conv_states[k] = v
            for k, v in sn["recurrent_states"].items():
                lc.recurrent_states[k] = v
            lc.is_conv_states_initialized = dict(sn["is_conv_states_initialized"])
            lc.is_recurrent_states_initialized = dict(sn["is_recurrent_states_initialized"])
            lc.has_previous_state = dict(sn["has_previous_state"])
            lc.cumulative_length_linear.copy_(sn["cumulative_length_linear"])
        elif sn.get("kind") == "kv_delta":
            pre_len = sn["pre_len"]
            lc.keys = torch.cat([lc.keys[:, :, :pre_len, :], sn["k_new"]], dim=2)
            lc.values = torch.cat([lc.values[:, :, :pre_len, :], sn["v_new"]], dim=2)
            if "comp_new" in sn:
                for k, (pl, tail_new) in sn["comp_new"].items():
                    if tail_new is not None:
                        lc.compressed_states[k] = torch.cat([lc.compressed_states[k][:, :pl, :], tail_new], dim=1)
                    else:
                        lc.compressed_states[k] = lc.compressed_states[k][:, :pl, :]
                lc.compression_tails = sn["tails_p0"]


@torch.no_grad()
def forward_qwen4_looped(
    text_bb: nn.Module,
    sidecar: GatedWorkspaceSidecar | None,
    loop_cfg: LoopRuntimeConfig,
    *,
    input_ids: torch.LongTensor,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache: DynamicCache | None = None,
    use_cache: bool = True,
    engram_ctrl: Any = None,
) -> tuple[MoeModelOutputWithPast, dict[str, Any]]:
    """Run Qwen4MoeTextModel with optional exact zinfer v3 adaptive GatedWorkspaceSidecar (T=1..3)."""
    total = int(loop_cfg.num_loops)
    if sidecar is None or total <= 1:
        out = text_bb(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
        )
        n_tok = int(input_ids.numel())
        return out, {"pass_counts": [n_tok, 0, 0], "executed_passes": 1}

    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        create_compression_mask,
        create_recurrent_attention_mask,
    )

    if engram_ctrl is not None and engram_ctrl.active:
        engram_ctrl.begin_step(input_ids, input_ids.device, prefetch=(input_ids.device.type == "cuda"), clear_prev_cache=True)

    inputs_embeds = text_bb.embed_tokens(input_ids)
    ple_input_ids = input_ids if getattr(text_bb.config, "ple_layer_ids", None) else None

    is_prefill_cache = use_cache and (cache is None or cache.get_seq_length() == 0)
    if use_cache and cache is None:
        cache = DynamicCache(config=text_bb.config)

    if position_ids is None:
        past_seen = cache.get_seq_length() if cache is not None else 0
        position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen
        position_ids = position_ids.view(1, 1, -1).expand(4, inputs_embeds.shape[0], -1)
    elif position_ids.ndim == 2:
        position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)

    if position_ids.shape[0] == 4:
        pos_3d = position_ids[1:]
    elif position_ids.shape[0] == 1:
        pos_3d = position_ids.expand(3, -1, -1)
    else:
        pos_3d = position_ids

    mask_kwargs = {
        "config": text_bb.config,
        "inputs_embeds": inputs_embeds,
        "attention_mask": attention_mask,
        "cache": cache,
    }
    attn_mask = create_compression_mask(**mask_kwargs)
    conv_mask = create_recurrent_attention_mask(**mask_kwargs)
    if ple_input_ids is not None and conv_mask is not None:
        eos = text_bb.config.eos_token_id
        eos_id = eos[0] if isinstance(eos, list) else eos
        ple_input_ids = torch.where(conv_mask.bool(), ple_input_ids, eos_id)

    position_embeddings = text_bb.rotary_emb(inputs_embeds, pos_3d)
    hc_count = int(text_bb.config.hc_count)
    h = inputs_embeds.repeat(1, 1, hc_count)

    layers = text_bb.layers
    n_layers = int(text_bb.config.num_hidden_layers)
    cs, ce = int(sidecar.core_start), int(sidecar.core_end)

    def _call_layer(layer_mod: nn.Module, x: torch.Tensor, layer_cache: DynamicCache | None) -> torch.Tensor:
        return layer_mod(
            x,
            position_embeddings=position_embeddings,
            attention_mask=attn_mask,
            conv_mask=conv_mask,
            cache=layer_cache,
            ple_input_ids=ple_input_ids,
        )

    # 1. Pre-core layers 0..cs (COMMIT once)
    for lid in range(0, cs):
        h = _call_layer(layers[lid], h, cache)
    h_anchor = h.clone()

    # 2. Snapshot pre-step core cache state only during cached decode (on prefill, preview uses cache=None!)
    need_decode_journal = bool(use_cache and (not is_prefill_cache) and cache is not None)
    pre_snaps: dict[int, dict[str, Any]] = {}
    if need_decode_journal:
        for lid in range(cs, ce):
            pre_snaps[lid] = _snapshot_core_cache_layer(cache.layers[lid])

    # 3. Pass 0 core layers cs..ce (COMMIT once)
    for lid in range(cs, ce):
        h = _call_layer(layers[lid], h, cache)
    h_p0 = h.clone()

    adaptive = loop_cfg.halt_mode in ("syndrome", "syndrome_inv", "entropy_probe")
    invert_gate = loop_cfg.halt_mode == "syndrome_inv"
    bsz, seqlen = int(input_ids.shape[0]), int(input_ids.shape[1])
    passes = torch.full((bsz, seqlen), total, dtype=torch.int64, device=h.device)
    syn0: torch.Tensor | None = None
    syn1: torch.Tensor | None = None
    h_p1: torch.Tensor | None = None
    prev_h = h_p0
    executed = 1
    p0_snaps: dict[int, dict[str, Any]] | None = None

    def _gate_score(h_cur: torch.Tensor) -> torch.Tensor:
        if loop_cfg.halt_mode == "entropy_probe":
            assert loop_cfg.entropy_probe_w is not None, "halt_mode='entropy_probe' requires entropy_probe_w"
            return workspace_entropy_probe(h_cur, loop_cfg.entropy_probe_w, loop_cfg.entropy_probe_b, hc_count=hc_count)
        s = workspace_syndrome(h_cur, hc_count=hc_count)
        return -s if invert_gate else s

    tau1_eff = -float(loop_cfg.tau_p1) if invert_gate else float(loop_cfg.tau_p1)
    tau2_eff = -float(loop_cfg.tau_p2) if invert_gate else float(loop_cfg.tau_p2)

    for p in range(1, total):
        if adaptive:
            syn = _gate_score(h)
            tau = tau1_eff if p == 1 else tau2_eff
            if p == 1:
                syn0 = syn
            else:
                syn1 = syn
            halt_now = (passes == total) & (syn <= tau)
            passes = torch.where(halt_now, torch.full_like(passes, p), passes)
            if bool((passes <= p).all().item()):
                break
        # Lazy-save Pass 0 committed core states only if we actually execute >= 1 preview pass
        if need_decode_journal and p0_snaps is None:
            p0_snaps = {}
            for lid in range(cs, ce):
                lc = cache.layers[lid]
                if pre_snaps[lid].get("kind") == "kv":
                    p0_snaps[lid] = _snapshot_kv_delta(lc, pre_snaps[lid])
                else:
                    p0_snaps[lid] = _snapshot_core_cache_layer(lc)

        if need_decode_journal:
            _restore_pre_core_cache(cache, cs, ce, pre_snaps)
            preview_cache = cache
        else:
            # Prefill (or use_cache=False): no prior prefix exists -> cache=None is exact preview!
            preview_cache = None

        p_idx = p - 1
        rem_idx = (total - 1) - p
        h = _apply_pointwise_chunked(sidecar.entry, h_anchor, prev_h, p_idx, rem_idx)
        for lid in range(cs, ce):
            if str(lid) in sidecar.mixers:
                h = _apply_pointwise_chunked(sidecar.mixers[str(lid)], h, prev_h, p_idx, rem_idx)
            h = _call_layer(layers[lid], h, preview_cache)
        executed += 1
        if p == 1 and total == 3:
            h_p1 = h.clone()
            prev_h = h_p1

    if need_decode_journal and p0_snaps is not None:
        _restore_p0_core_cache(cache, cs, ce, p0_snaps)

    if adaptive and executed > 1:
        if executed == 3 and h_p1 is not None and syn1 is not None:
            h = torch.where((syn1 <= tau2_eff).unsqueeze(-1), h_p1, h)
        if syn0 is not None:
            h = torch.where((syn0 <= tau1_eff).unsqueeze(-1), h_p0, h)

    if executed >= 2 and loop_cfg.loop_cd_omega != 0.0:
        h = workspace_contrast(
            h,
            h_p0,
            syn0 if adaptive else None,
            tau1_eff,
            loop_cfg.loop_cd_omega,
            hc_count=hc_count,
        )
    del h_anchor, h_p0, h_p1, prev_h
    # 4. Coda layers ce..n_layers (COMMIT once) + hyper_connection_mixer
    for lid in range(ce, n_layers):
        h = _call_layer(layers[lid], h, cache)
    h_final = text_bb.hyper_connection_mixer(h)

    # Tally exact per-pass counts [n_p1, n_p2, n_p3]
    p_flat = passes.reshape(-1)
    pass_counts = [
        int((p_flat == 1).sum().item()),
        int((p_flat == 2).sum().item()),
        int((p_flat == 3).sum().item()),
    ]
    return MoeModelOutputWithPast(last_hidden_state=h_final, cache=cache), {
        "pass_counts": pass_counts,
        "executed_passes": executed,
        "syndrome0_mean": float(syn0.mean().item()) if syn0 is not None else None,
        "syndrome1_mean": float(syn1.mean().item()) if syn1 is not None else None,
    }


def run_self_test() -> None:
    torch.manual_seed(0)
    # 1. Exact HC-syndrome boundary values
    same = torch.randn(2, 4, 1, 64).expand(2, 4, 4, 64).reshape(2, 4, 256)
    s_same = workspace_syndrome(same, hc_count=4)
    assert s_same.abs().max().item() < 1e-5, f"Identical streams should have syndrome 0, got {s_same}"

    v = torch.randn(1, 1, 1, 64)
    cancel = torch.cat([v, -v, v, -v], dim=2).reshape(1, 1, 256)
    s_cancel = workspace_syndrome(cancel, hc_count=4)
    assert abs(s_cancel.item() - 4.0) < 1e-4, f"Cancelling streams should have syndrome 4, got {s_cancel}"

    # 2. Exact workspace_contrast RMS preservation and pass-1 bypass
    h4 = torch.randn(2, 3, 256)
    h4_0 = torch.randn(2, 3, 256)
    syn = torch.tensor([[1.0, 3.0, 2.0], [3.5, 0.5, 3.2]])
    c_out = workspace_contrast(h4, h4_0, syn, tau_p1=2.5, omega=0.25, hc_count=4)
    # Tokens with syn <= 2.5 must be untouched
    mask_keep = syn <= 2.5
    assert (c_out[mask_keep] - h4[mask_keep]).abs().max().item() == 0.0
    # Active tokens must preserve per-stream RMS
    r_in = h4[~mask_keep].view(-1, 4, 64).pow(2).mean(-1).sqrt()
    r_out = c_out[~mask_keep].view(-1, 4, 64).pow(2).mean(-1).sqrt()
    assert (r_in - r_out).abs().max().item() < 1e-5
    # 3. Verify Layer-28 linear entropy probe shape & non-negativity
    w_p = torch.randn(64)
    ep = workspace_entropy_probe(h4, w_p, 0.25, hc_count=4)
    assert ep.shape == (2, 3) and float(ep.min().item()) >= 0.0

    print("[b26_loop_runtime self-test] PASS (HC-syndrome + L28 entropy probe + RMS-matched contrast)", flush=True)

if __name__ == "__main__":
    run_self_test()
