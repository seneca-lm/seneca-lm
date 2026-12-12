#!/usr/bin/env python3
"""Comprehensive Paper-Ready Post-Run Evaluation for SENECA-X Experimental Models (E0-E5).

Computes and archives everything needed for a technical report / paper:
  1. Exact parameter breakdown (total, non-embedding, core, engram).
  2. Per-Domain Holdout PPL over the zero-leakage 5-domain canary
     (`en_edu`, `python`, `math`, `de`, `long4k`) at 512 ctx, 2048 ctx, and 4096 ctx.
  3. Standard 6-suite zero-shot benchmarks (LAMBADA, HellaSwag, PIQA, ARC-E, WinoGrande, MMLU)
     posted directly to `/v1/internal/benchmarks` (visible in Server Manager & seneca-lm.net).
  4. Complete training curve (`round_metrics`) + heterogeneous DiLoCo/DyLU per-GPU telemetry
     (`submissions`: staleness, DyLU tokens, cosine_sim, norm_ratio, throughput).
  5. Fixed EN / DE / Python / Math deterministic generation samples + prefill speed benchmark.
  6. Auto-updates `paper_results/summary_table.md` and `summary_table.json` across all evaluated runs.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sqlite3
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

SENECA_STATE = Path.home() / ".local" / "state" / "seneca"
DB_PATH = SENECA_STATE / "coordinator.db"
STORAGE_ROOT = SENECA_STATE / "storage"
PAPER_DIR = SENECA_STATE / "paper_results"
TOKENIZER_PATH = Path.home() / "wtable-prototype" / "data_v4" / "tokenizer.json"
CANARY_DIR = STORAGE_ROOT / "datasets" / "seneca-x-2b-v1"
CANARY_BIN = CANARY_DIR / "canary_5domain.bin"
CANARY_META = CANARY_DIR / "canary_domains.json"
COORDINATOR_URL = "http://127.0.0.1:8780"
SENECA_ENV_PATH = SENECA_STATE / "seneca.env"


def load_internal_secret() -> str:
    env_val = os.environ.get("SENECA_INTERNAL_SECRET", "").strip()
    if env_val:
        return env_val
    if SENECA_ENV_PATH.is_file():
        for line in SENECA_ENV_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if line.startswith("SENECA_INTERNAL_SECRET="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return "dev-internal-secret"


def save_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


@torch.no_grad()
def eval_per_domain_ppl(model: torch.nn.Module, is_block_diff: bool = False) -> dict[str, Any]:
    """Evaluates per-domain PPL on canary_5domain.bin at 512, 2048, and 4096 context."""
    if not CANARY_BIN.is_file() or not CANARY_META.is_file():
        return {"error": "canary_5domain.bin or canary_domains.json missing"}
    meta = json.loads(CANARY_META.read_text(encoding="utf-8"))
    domains: list[str] = meta["domains"]
    blk_tok = int(meta["block_tokens"])  # 2048
    n_dom = len(domains)
    raw = np.memmap(CANARY_BIN, dtype=np.uint16, mode="r")

    def _domain_block(dom_idx: int, cycle: int) -> np.ndarray:
        off = (cycle * n_dom + dom_idx) * blk_tok
        return np.asarray(raw[off : off + blk_tok], dtype=np.int64)

    def _eval_seqs(seqs: list[np.ndarray]) -> float | None:
        total_loss = 0.0
        total_n = 0
        for arr in seqs:
            if len(arr) < 32:
                continue
            x = torch.from_numpy(arr[:-1]).unsqueeze(0)
            y = torch.from_numpy(arr[1:]).unsqueeze(0)
            # Align length to 16 for block-diffusion
            if is_block_diff:
                L = (x.size(1) // 16) * 16
                if L < 16:
                    continue
                x, y = x[:, :L], y[:, :L]
            _, loss = model(x, y, deep_supervision=False, run_mtp=False, return_logits=False)
            lv = float(loss.item())
            if math.isfinite(lv):
                total_loss += lv * x.size(1)
                total_n += x.size(1)
        if total_n == 0:
            return None
        return round(math.exp(min(20.0, total_loss / total_n)), 3)

    res: dict[str, Any] = {
        "objective": "block_diffusion_nll" if is_block_diff else "autoregressive_pure_ce",
        "ctx_512": {},
        "ctx_2048": {},
        "ctx_4096": {},
    }

    # 1. 512 ctx (16 blocks per domain = 8,192 tokens/domain)
    for d_idx, dom in enumerate(domains):
        seqs = [_domain_block(d_idx, c)[:513] for c in range(16)]
        res["ctx_512"][dom] = _eval_seqs(seqs)

    # 2. 2048 ctx (16 full 2048-token blocks per domain = 32,768 tokens/domain -> 163,840 tokens total)
    for d_idx, dom in enumerate(domains):
        seqs = [_domain_block(d_idx, c) for c in range(16)]
        res["ctx_2048"][dom] = _eval_seqs(seqs)

    # 3. 4096 ctx on long4k (12 pairs of consecutive 2048-token long4k blocks = 49,152 tokens)
    long_idx = domains.index("long4k") if "long4k" in domains else 0
    long_seqs = [
        np.concatenate([_domain_block(long_idx, c * 2), _domain_block(long_idx, c * 2 + 1)])[:4096]
        for c in range(12)
    ]
    t0 = time.perf_counter()
    res["ctx_4096"]["long4k"] = _eval_seqs(long_seqs)
    res["prefill_4096_sec_per_seq"] = round((time.perf_counter() - t0) / max(1, len(long_seqs)), 2)

    # Macro averages
    for key in ("ctx_512", "ctx_2048"):
        vals = [v for v in res[key].values() if isinstance(v, (int, float)) and v > 0]
        if vals:
            # Geometric mean of PPL (= exp(mean CE))
            res[f"{key}_geom_mean"] = round(math.exp(sum(math.log(v) for v in vals) / len(vals)), 3)
    return res


@torch.no_grad()
def generate_paper_samples(model: torch.nn.Module, is_block_diff: bool = False) -> list[dict[str, str]]:
    if not TOKENIZER_PATH.is_file() or is_block_diff:
        return []
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    prompts = [
        ("EN Science", "The theory of gravity explains why"),
        ("DE Knowledge", "Künstliche Intelligenz verändert die Wissenschaft, weil"),
        ("Python", 'def binary_search(arr: list[int], target: int) -> int:\n    """Return index of target or -1."""\n'),
        ("Math", "Problem: A train travels 180 kilometers in 2.5 hours. What is its average speed?\nSolution:"),
    ]
    out = []
    for label, prompt in prompts:
        ids = [0] + tok.encode(prompt).ids
        gen = list(ids)
        for _ in range(48):
            x = torch.tensor([gen[-512:]], dtype=torch.long)
            logits, _ = model(x, targets=None, deep_supervision=False, run_mtp=False, return_logits=True)
            nxt = logits[0, -1].float()
            # Mild repetition penalty + greedy for reproducible paper samples
            for tid in set(gen[-32:]):
                if nxt[tid] > 0:
                    nxt[tid] /= 1.15
                else:
                    nxt[tid] *= 1.15
            tok_id = int(torch.argmax(nxt).item())
            if tok_id == 1:
                break
            gen.append(tok_id)
        out.append({"label": label, "prompt": prompt, "completion": tok.decode(gen[len(ids):])})
    return out


def collect_db_telemetry(run_id: str) -> dict[str, Any]:
    con = sqlite3.connect(str(DB_PATH), timeout=20)
    con.row_factory = sqlite3.Row
    cur = con.cursor()
    run_row = cur.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
    if run_row is None:
        con.close()
        raise RuntimeError(f"Run {run_id} not found in coordinator.db")

    rounds = [
        dict(r)
        for r in cur.execute(
            """
            SELECT round_number, global_tokens, mean_inner_loss, val_ppl_before, val_ppl_after,
                   accepted_count, quarantined_count, bisection_triggered, community_tok_per_sec, created_at
            FROM round_metrics WHERE run_id=? ORDER BY round_number ASC
            """,
            (run_id,),
        ).fetchall()
    ]

    # Per-GPU heterogeneous DiLoCo / DyLU stats
    gpu_stats_rows = cur.execute(
        """
        SELECT w.gpu_name, w.backend,
               COUNT(*) AS total_subs,
               SUM(CASE WHEN s.status='accepted' THEN 1 ELSE 0 END) AS accepted_subs,
               SUM(CASE WHEN s.status LIKE 'rejected%' THEN 1 ELSE 0 END) AS rejected_subs,
               AVG(s.tokens_processed) AS avg_tokens,
               AVG(s.tok_per_sec) AS avg_tok_s,
               AVG(CASE WHEN s.target_round IS NOT NULL THEN MAX(0, s.target_round - 1 - s.base_round) END) AS avg_staleness,
               AVG(s.cosine_sim) AS avg_cosine,
               AVG(s.norm_ratio) AS avg_norm_ratio
        FROM submissions s
        JOIN workers w ON s.worker_id = w.id
        WHERE s.run_id=?
        GROUP BY w.gpu_name, w.backend
        ORDER BY avg_tok_s DESC
        """,
        (run_id,),
    ).fetchall()
    con.close()

    wall_sec = None
    if len(rounds) >= 2:
        try:
            t0 = datetime.fromisoformat(str(rounds[0]["created_at"]).replace("Z", "+00:00"))
            t1 = datetime.fromisoformat(str(rounds[-1]["created_at"]).replace("Z", "+00:00"))
            wall_sec = round((t1 - t0).total_seconds(), 1)
        except Exception:
            pass

    return {
        "run": dict(run_row),
        "manifest": json.loads(run_row["manifest_json"]),
        "round_count": len(rounds),
        "wall_clock_sec": wall_sec,
        "rounds": rounds,
        "heterogeneous_gpu_stats": [
            {
                "gpu_name": r["gpu_name"],
                "backend": r["backend"],
                "total_subs": int(r["total_subs"]),
                "accepted_subs": int(r["accepted_subs"]),
                "rejected_subs": int(r["rejected_subs"]),
                "avg_dylu_tokens": round(float(r["avg_tokens"] or 0)),
                "avg_tok_per_sec": round(float(r["avg_tok_s"] or 0), 1),
                "avg_staleness": round(float(r["avg_staleness"] or 0), 3),
                "avg_cosine_sim": round(float(r["avg_cosine"] or 0), 4) if r["avg_cosine"] is not None else None,
                "avg_norm_ratio": round(float(r["avg_norm_ratio"] or 0), 3) if r["avg_norm_ratio"] is not None else None,
            }
            for r in gpu_stats_rows
        ],
    }


def rebuild_paper_summary_table() -> None:
    """Builds consolidated paper_results/summary_table.md + .json across all evaluated runs."""
    reports = []
    for p in sorted(PAPER_DIR.glob("*_paper_report.json")):
        try:
            reports.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            pass
    if not reports:
        return

    lines = [
        "# SENECA-X Experimental Lab — Paper Summary Table (2.0B Tokens · 4k Native Context)",
        "",
        "| Run | Arch | Params (Total / Core / Engram) | Tokens | Canary PPL (512 / 2k / 4k long) | EN | Python | Math | DE | 6-Suite Avg | LAMBADA | HellaSwag | PIQA | ARC-E | WinoG | MMLU |",
        "| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    summary_rows = []
    for r in reports:
        pb = r.get("param_breakdown") or {}
        p_str = f"{pb.get('total_m', 0):.1f}M / {pb.get('core_m', 0):.1f}M / {pb.get('engram_m', 0):.1f}M"
        dp = r.get("domain_ppl") or {}
        c512 = dp.get("ctx_512_geom_mean")
        c2k = dp.get("ctx_2048_geom_mean")
        c4k = (dp.get("ctx_4096") or {}).get("long4k")
        ppl_str = f"{c512 or '—'} / {c2k or '—'} / {c4k or '—'}"
        d2k = dp.get("ctx_2048") or {}
        b = r.get("benchmarks") or {}
        sc = b.get("scores") or {}
        tok_b = (r.get("global_tokens") or 0) / 1e9
        lines.append(
            f"| `{r['run_id']}` | `{r['arch']}` | {p_str} | {tok_b:.2f}B | {ppl_str} | "
            f"{d2k.get('en_edu', '—')} | {d2k.get('python', '—')} | {d2k.get('math', '—')} | {d2k.get('de', '—')} | "
            f"**{b.get('avg_score', '—')}%** | {sc.get('lambada', '—')} | {sc.get('hellaswag', '—')} | "
            f"{sc.get('piqa', '—')} | {sc.get('arc_easy', '—')} | {sc.get('winogrande', '—')} | {sc.get('mmlu', '—')} |"
        )
        summary_rows.append(
            {
                "run_id": r["run_id"],
                "arch": r["arch"],
                "param_breakdown": pb,
                "global_tokens": r.get("global_tokens"),
                "current_round": r.get("current_round"),
                "latest_val_ppl": r.get("latest_val_ppl"),
                "domain_ppl": dp,
                "benchmarks": b,
            }
        )
    (PAPER_DIR / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_json_atomic(PAPER_DIR / "summary_table.json", {"updated_at": datetime.now(timezone.utc).isoformat(), "runs": summary_rows})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--checkpoint", default="", help="Optional explicit checkpoint path")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--n-samples", type=int, default=200)
    ap.add_argument("--skip-benchmarks", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(max(2, args.threads))
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    db_info = collect_db_telemetry(args.run_id)
    run = db_info["run"]
    manifest = db_info["manifest"]
    arch = manifest["arch"]
    ckpt_path = Path(args.checkpoint) if args.checkpoint else (STORAGE_ROOT / run["latest_checkpoint_key"])
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"[PaperEval] Starting full paper eval for {args.run_id} ({arch}) @ R#{run['current_round']} ({run['global_tokens']:,} tok)", flush=True)
    from seneca.shared.models import MODEL_PRESETS, build_model

    cfg = MODEL_PRESETS[arch]
    model = build_model(arch)
    sd = load_file(str(ckpt_path), device="cpu")
    model.load_state_dict(sd, strict=True)
    model.eval()

    total_p = sum(p.numel() for p in model.parameters())
    emb_p = sum(p.numel() for n, p in model.named_parameters() if n.startswith("emb.") or "tok_emb" in n or "embed" in n)
    engram_p = sum(p.numel() for n, p in model.named_parameters() if "engram" in n)
    param_breakdown = {
        "total": total_p,
        "total_m": round(total_p / 1e6, 2),
        "embedding_m": round(emb_p / 1e6, 2),
        "engram_m": round(engram_p / 1e6, 2),
        "core_m": round((total_p - engram_p) / 1e6, 2),
        "non_embedding_m": round((total_p - emb_p) / 1e6, 2),
    }

    is_bd = bool(getattr(cfg, "use_block_diffusion", False))
    print(f"[PaperEval] Params: {param_breakdown}", flush=True)

    # Mandatory Architecture Integrity Checks (Causality + Engram Gradient/Activation Health)
    integrity_checks: dict[str, Any] = {}
    with torch.no_grad():
        gen = torch.Generator(device="cpu").manual_seed(2026)
        prefix = torch.randint(10, cfg.vocab_size - 10, (1, 128), generator=gen)
        s1 = torch.cat([prefix, torch.randint(10, cfg.vocab_size - 10, (1, 128), generator=gen)], dim=1)
        s2 = torch.cat([prefix, torch.randint(10, cfg.vocab_size - 10, (1, 128), generator=gen)], dim=1)
        l1, _ = model(s1, targets=None)
        l2, _ = model(s2, targets=None)
        leak = float((l1[:, :128, :] - l2[:, :128, :]).abs().max().item())
        integrity_checks["prefix_invariance_max_diff"] = round(leak, 6)
        integrity_checks["strictly_causal"] = bool(leak < 1e-4)
        if model.engram is not None:
            g_abs = float(model.engram.gate.detach().abs().max().item())
            p_abs = float(model.engram.proj.weight.detach().abs().max().item())
            saved_gate = model.engram.gate.detach().clone()
            model.engram.gate.zero_()
            l1_no_eng, _ = model(s1, targets=None)
            model.engram.gate.copy_(saved_gate)
            abl_diff = float((l1 - l1_no_eng).abs().max().item())
            integrity_checks["engram_gate_abs"] = round(g_abs, 6)
            integrity_checks["engram_proj_max_abs"] = round(p_abs, 6)
            integrity_checks["engram_ablation_max_logit_diff"] = round(abl_diff, 6)
            integrity_checks["engram_active"] = bool(g_abs > 1e-6 and abl_diff > 1e-5)
    print(f"[PaperEval] Integrity checks: {integrity_checks}", flush=True)

    print("[PaperEval] Evaluating 5-domain holdout PPL (512 / 2048 / 4096 ctx, pure exp(CE)) ...", flush=True)
    domain_ppl = eval_per_domain_ppl(model, is_block_diff=is_bd)
    print(f"[PaperEval] Domain PPL done: 512={domain_ppl.get('ctx_512_geom_mean')} | 2048={domain_ppl.get('ctx_2048_geom_mean')} | 4096_long={domain_ppl.get('ctx_4096')}", flush=True)

    samples = generate_paper_samples(model, is_block_diff=is_bd)
    del model, sd
    gc.collect()

    bench_res = None
    if not args.skip_benchmarks and not is_bd:
        print(f"[PaperEval] Running 6-suite zero-shot benchmarks (n={args.n_samples}) ...", flush=True)
        try:
            from seneca.tools.eval_benchmarks import evaluate_checkpoint_benchmarks

            bench_res = evaluate_checkpoint_benchmarks(
                checkpoint_path=ckpt_path,
                tokenizer_path=TOKENIZER_PATH,
                arch=arch,
                n_samples=args.n_samples,
                device_str="cpu",
                batch_size=8,
            )
            # Post to coordinator so Server Manager & seneca-lm.net show the scores immediately
            sec = load_internal_secret()
            req = urllib.request.Request(
                f"{COORDINATOR_URL}/v1/internal/benchmarks",
                data=json.dumps(
                    {
                        "run_id": args.run_id,
                        "round_number": int(run["current_round"]),
                        "global_tokens": int(run["global_tokens"]),
                        "val_ppl": run["latest_val_ppl"],
                        "n_samples": bench_res["n_samples"],
                        "avg_score": bench_res["avg_score"],
                        "scores": bench_res["scores"],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json", "X-Seneca-Internal-Secret": sec},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                print(f"[PaperEval] Posted 6-suite benchmark to coordinator: {resp.read().decode()}", flush=True)
        except Exception as exc:
            print(f"[PaperEval] 6-suite benchmark warn: {exc}", flush=True)
            bench_res = {"error": str(exc)}

    report = {
        "run_id": args.run_id,
        "title": run["title"],
        "arch": arch,
        "arch_config": cfg.to_dict(),
        "param_breakdown": param_breakdown,
        "checkpoint_path": str(ckpt_path),
        "current_round": int(run["current_round"]),
        "global_tokens": int(run["global_tokens"]),
        "target_tokens": int(manifest["target_tokens"]),
        "latest_val_ppl": run["latest_val_ppl"],
        "wall_clock_sec": db_info["wall_clock_sec"],
        "round_count": db_info["round_count"],
        "integrity_checks": integrity_checks,
        "domain_ppl": domain_ppl,
        "benchmarks": bench_res,
        "heterogeneous_gpu_stats": db_info["heterogeneous_gpu_stats"],
        "samples": samples,
        "rounds": db_info["rounds"],
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "eval_duration_sec": round(time.perf_counter() - t0, 1),
    }
    out_path = PAPER_DIR / f"{args.run_id}_paper_report.json"
    save_json_atomic(out_path, report)
    rebuild_paper_summary_table()
    print(f"[PaperEval] COMPLETE {args.run_id} in {report['eval_duration_sec']}s -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
