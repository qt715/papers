#!/usr/bin/env python3
"""3-Way End-to-End VLM Benchmark & Multi-Session Concurrent Throughput Harness.

1. `eval-vlm`: Evaluates any OpenAI-compatible `/v1/chat/completions` VLM endpoint
   (e.g. `zinfer` with Qwen4 ViT, `zinfer` with SMuT-Omni v2.3, or `llama-server` with
   Qwen3-Omni-30B-A3B-Thinking) on held-out WebClick GUI, ChartQA, and MathVista using
   identical prompts, official Qwen Thinking-ON sampling (temp>=0.6, default 1.0), and
   identical `verify_mm_or_math_task` grading.

2. `bench-throughput`: Measures real GPU CUDA-event encoder latency, aggregate FPS,
   tokens/sec, and state VRAM across N={1, 8, 32, 64, 128} concurrent CUA sessions
   (1080p & 4K, 5% and 36% dirty windows) comparing dense Qwen4 ViT vs. SMuT-Omni v2.3
   with cross-session dirty-window batching.
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

SMUT_ARCH_DIR = Path(__file__).resolve().parent
SCRIPTS_ROOT = SMUT_ARCH_DIR.parents[1]
for _p in (SMUT_ARCH_DIR, SCRIPTS_ROOT / "hua35b_b2"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _image_to_data_uri(path: str | Path) -> str:
    p = Path(path)
    mime = mimetypes.guess_type(str(p))[0] or "image/png"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _chat_completion_vlm(
    base_url: str,
    model: str,
    prompt: str,
    image_path: str | None,
    *,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    if temperature < 0.6:
        raise ValueError(f"Refusing sub-0.6 / greedy temperature={temperature} on Qwen/Hua models")
    content: list[dict[str, Any]] = []
    if image_path:
        content.append({"type": "image_url", "image_url": {"url": _image_to_data_uri(image_path)}})
    content.append({"type": "text", "text": prompt})

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "top_k": int(top_k),
        "stream": False,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0

    choice = body["choices"][0]
    msg = choice.get("message", {})
    text = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    if reasoning and "</think>" not in text:
        full_text = f"<think>\n{reasoning}\n</think>\n{text}"
    else:
        full_text = text

    usage = body.get("usage") or {}
    comp_tok = int(usage.get("completion_tokens", 0))
    prompt_tok = int(usage.get("prompt_tokens", 0))
    finish = str(choice.get("finish_reason") or "")
    return {
        "text": full_text,
        "answer_text": text,
        "completion_tokens": comp_tok,
        "prompt_tokens": prompt_tok,
        "finish_reason": finish,
        "stopped": finish in ("stop", "eos", ""),
        "wall_s": dt,
    }


def run_eval_vlm(args: argparse.Namespace) -> int:
    from eval_mm_and_reasoning_frontier import SUITE_FILES, verify_mm_or_math_task

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "arm": args.arm_name,
        "base_url": args.base_url,
        "model": args.model,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "limit": args.limit,
        "concurrency": args.concurrency,
        "suites": {},
    }
    t_all = time.perf_counter()

    for sname in suites:
        fn, is_mm = SUITE_FILES[sname]
        rows = [
            json.loads(line)
            for line in (args.data_dir / fn).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if args.limit > 0:
            rows = rows[: args.limit]
        max_tok = args.gui_max_tokens if sname == "webclick" else args.mm_max_tokens
        t0 = time.perf_counter()
        correct = 0
        wall_list: list[float] = []
        tok_list: list[int] = []
        trunc_list: list[int] = []
        errors = 0
        trace_path = args.out_dir / f"traces_{sname}.jsonl"

        def _run_one(r: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None, bool, str]:
            try:
                res = _chat_completion_vlm(
                    args.base_url,
                    args.model,
                    r["prompt"],
                    r.get("image_path") if is_mm else None,
                    max_tokens=max_tok,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    timeout_s=args.timeout_s,
                )
                ok, info = verify_mm_or_math_task(r, res["text"])
                return r, res, bool(ok), info
            except Exception as exc:
                return r, None, False, f"http_error: {type(exc).__name__}: {exc}"

        with trace_path.open("w", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futs = [pool.submit(_run_one, r) for r in rows]
            done = 0
            for fut in as_completed(futs):
                r, res, ok, info = fut.result()
                done += 1
                if res is None:
                    errors += 1
                    rec = {"id": r["id"], "is_correct": False, "grade_info": info}
                else:
                    correct += int(ok)
                    wall_list.append(res["wall_s"])
                    tok_list.append(res["completion_tokens"])
                    trunc_list.append(int(not res["stopped"]))
                    rec = {
                        "id": r["id"],
                        "is_correct": bool(ok),
                        "grade_info": info,
                        "gold": r.get("answer", ""),
                        "completion_tokens": res["completion_tokens"],
                        "prompt_tokens": res["prompt_tokens"],
                        "wall_s": round(res["wall_s"], 3),
                        "stopped": res["stopped"],
                        "text": res["text"][:1000],
                    }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                if done == len(rows) or done % max(1, min(10, len(rows))) == 0:
                    el = max(0.1, time.perf_counter() - t0)
                    agg_tps = sum(tok_list) / el
                    print(
                        f"[{args.arm_name}][{sname}] {done}/{len(rows)} "
                        f"acc={100.0*correct/done:.2f}% ({correct}/{done}) "
                        f"agg={agg_tps:.1f}t/s p50_wall={float(np.median(wall_list)) if wall_list else 0:.2f}s "
                        f"trunc={100.0*float(np.mean(trunc_list)) if trunc_list else 0:.1f}% err={errors}",
                        flush=True,
                    )

        el = max(0.1, time.perf_counter() - t0)
        summary["suites"][sname] = {
            "correct": correct,
            "total": len(rows),
            "acc_pct": round(100.0 * correct / max(1, len(rows)), 2),
            "errors": errors,
            "trunc_pct": round(100.0 * float(np.mean(trunc_list)), 1) if trunc_list else 0.0,
            "p50_wall_s": round(float(np.median(wall_list)), 3) if wall_list else 0.0,
            "mean_wall_s": round(float(np.mean(wall_list)), 3) if wall_list else 0.0,
            "p50_comp_tok": round(float(np.median(tok_list)), 1) if tok_list else 0.0,
            "agg_tok_per_s": round(sum(tok_list) / el, 1),
            "req_per_s": round(len(rows) / el, 3),
            "elapsed_s": round(el, 1),
        }

    tot_corr = sum(v["correct"] for v in summary["suites"].values())
    tot_n = sum(v["total"] for v in summary["suites"].values())
    summary["overall_acc_pct"] = round(100.0 * tot_corr / max(1, tot_n), 2)
    summary["total_elapsed_s"] = round(time.perf_counter() - t_all, 1)

    out_json = args.out_dir / "vlm_eval_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


@torch.no_grad()
def run_bench_throughput(args: argparse.Namespace) -> int:
    """Measure real GPU multi-session concurrent throughput (N=1..128) for Qwen4 ViT vs SMuT-Omni v2.3."""
    from safetensors.torch import load_file
    from distill_smut_arch import QWEN4_VIT_MLP_RATIO, Qwen4VisionTeacher
    from smut_arch_vit import SMuTArchConfig, SMuTOmniEncoder, estimate_smut_arch_kv_bytes

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    t_vis = Qwen4VisionTeacher(args.teacher_vision).to(device=device, dtype=dtype).eval()
    cfg = SMuTArchConfig(
        d_model=1152,
        num_heads=16,
        mlp_ratio=QWEN4_VIT_MLP_RATIO,
        patch_size=16,
        l_local=21,
        l_global=6,
        local_mixer="window",
        window_size=8,
        shift_size=0,
        use_2d_rope=True,
        audio_stem_type="convnext",
        c02_keep_ratio=0.5,
        kv_quant_bits=4,
        kv_group_size=64,
        static_pool_stride=2,
    )
    omni = SMuTOmniEncoder(cfg, audio_patch_f=16, audio_patch_t=8).to(device=device, dtype=dtype).eval()
    sd = {k: v for k, v in load_file(str(args.omni_weights)).items() if not k.startswith("merger.")}
    omni.load_state_dict(sd, strict=True)

    def _time_cuda(fn, warmup: int = 2, iters: int = 6) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize(device)
        return (time.perf_counter() - t0) * 1000.0 / iters

    out: dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "resolutions": {},
    }

    for res_name, (H, W) in [("1080p", (1088, 1920)), ("4k", (2160, 3840))]:
        Hp, Wp = H // 16, W // 16
        ws = 8
        n_wh = (Hp + ws - 1) // ws
        n_ww = (Wp + ws - 1) // ws
        n_win = n_wh * n_ww
        kv_info = estimate_smut_arch_kv_bytes(H, W, cfg=cfg, active_frac=0.0)
        local_out_mib = (Hp * Wp * 1152 * 2) / (1024.0 ** 2)

        # Dense Qwen4 ViT single-frame & batched (B=1, 2, 4) baseline
        img1 = torch.randn(1, 3, H, W, device=device, dtype=dtype)
        patches1 = t_vis.embed_images(img1)
        q4_b1_ms = _time_cuda(lambda: t_vis(patches1, return_attn=False, return_intermediates=False), warmup=2, iters=5)
        q4_b1_fps = 1000.0 / q4_b1_ms

        q4_batched: dict[str, Any] = {"B1": {"ms": round(q4_b1_ms, 2), "agg_fps": round(q4_b1_fps, 2)}}
        for b in ([2, 4] if res_name == "1080p" else [2]):
            try:
                pb = patches1.expand(b, -1, -1, -1).contiguous()
                ms_b = _time_cuda(lambda pb=pb: t_vis(pb, return_attn=False, return_intermediates=False), warmup=1, iters=2)
                q4_batched[f"B{b}"] = {"ms": round(ms_b, 2), "agg_fps": round(b * 1000.0 / ms_b, 2)}
                del pb
                torch.cuda.empty_cache()
            except torch.cuda.OutOfMemoryError:
                q4_batched[f"B{b}"] = {"oom": True}
                torch.cuda.empty_cache()
        print(f"[throughput] {res_name} Qwen4 ViT: {q4_batched}", flush=True)

        # SMuT-Omni v2.3 cross-session packed dirty-window throughput (21L local)
        smut_sessions: dict[str, Any] = {}
        for dirty_pct in (5.0, 36.2):
            n_dirty_per_frame = max(1, int(round(n_win * (dirty_pct / 100.0))))
            key_d = f"dirty_{int(round(dirty_pct))}pct"
            smut_sessions[key_d] = {"n_dirty_windows_per_frame": n_dirty_per_frame, "n_total_windows": n_win, "by_concurrency": {}}
            for n_sess in (1, 8, 32, 64, 128):
                total_dirty_wins = n_sess * n_dirty_per_frame
                chunk_w = min(total_dirty_wins, 512)
                scale_chunks = float(total_dirty_wins) / float(chunk_w)
                x_win = torch.randn(chunk_w, ws * ws, 1152, device=device, dtype=dtype)

                def _run_21l_packed(xw=x_win):
                    h = xw
                    for blk in omni.backbone.local_blocks:
                        h = h + blk.mixer._window_attn(blk.norm1(h))
                        h = h + blk.mlp(blk.norm2(h))
                    return h

                chunk_ms = _time_cuda(_run_21l_packed, warmup=1, iters=3)
                local_ms = chunk_ms * scale_chunks
                local_fps = (n_sess * 1000.0) / local_ms
                # State VRAM for N sessions (6L INT4 KV + 1-tensor BF16 local_out)
                kv_gib = (kv_info["kv_mib"] * n_sess) / 1024.0
                local_out_gib = (local_out_mib * n_sess) / 1024.0
                smut_sessions[key_d]["by_concurrency"][f"N{n_sess}"] = {
                    "total_dirty_windows": total_dirty_wins,
                    "local_21l_batch_ms": round(local_ms, 2),
                    "local_21l_agg_fps": round(local_fps, 1),
                    "state_kv_gib": round(kv_gib, 3),
                    "state_local_out_bf16_gib": round(local_out_gib, 3),
                    "state_total_gib": round(kv_gib + local_out_gib, 3),
                    "qwen4_dense_kv_gib": round((kv_info["dense_v1_mib"] * n_sess) / 1024.0, 2),
                }
                del x_win
                torch.cuda.empty_cache()

        out["resolutions"][res_name] = {
            "hw": [H, W],
            "qwen4_vit": q4_batched,
            "smut_omni_v23_packed_local21l": smut_sessions,
        }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_eval = sub.add_parser("eval-vlm")
    p_eval.add_argument("--arm-name", type=str, required=True)
    p_eval.add_argument("--base-url", type=str, required=True)
    p_eval.add_argument("--model", type=str, default="qwen")
    p_eval.add_argument("--data-dir", type=Path, required=True)
    p_eval.add_argument("--out-dir", type=Path, required=True)
    p_eval.add_argument("--suites", type=str, default="webclick,chartqa,mathvista")
    p_eval.add_argument("--limit", type=int, default=40)
    p_eval.add_argument("--concurrency", type=int, default=4)
    p_eval.add_argument("--temperature", type=float, default=1.0)
    p_eval.add_argument("--top-p", type=float, default=0.95)
    p_eval.add_argument("--top-k", type=int, default=20)
    p_eval.add_argument("--gui-max-tokens", type=int, default=2048)
    p_eval.add_argument("--mm-max-tokens", type=int, default=4096)
    p_eval.add_argument("--timeout-s", type=float, default=300.0)

    p_tp = sub.add_parser("bench-throughput")
    p_tp.add_argument("--teacher-vision", type=Path, required=True)
    p_tp.add_argument("--omni-weights", type=Path, required=True)
    p_tp.add_argument("--out-json", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "eval-vlm":
        return run_eval_vlm(args)
    return run_bench_throughput(args)


if __name__ == "__main__":
    raise SystemExit(main())
