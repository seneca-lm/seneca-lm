"""Standalone 6-Suite Zero-Shot Benchmark Runner for SENECA LoopedLM v4.

Evaluates:
  1. LAMBADA (last-word exact match)
  2. HellaSwag (4-way normalized log-likelihood)
  3. PIQA (2-way normalized log-likelihood)
  4. ARC-Easy (4-way normalized log-likelihood)
  5. WinoGrande (2-way raw log-likelihood)
  6. MMLU (4-way normalized log-likelihood)

Works both for external community users evaluating public Hugging Face weights:
    python -m seneca.tools.eval_benchmarks --hf-repo seneca-lm/SENECA-mini-preview --n 200
and for automated periodic server evaluation posting results to the Coordinator:
    python -m seneca.tools.eval_benchmarks --checkpoint model.safetensors --tokenizer tokenizer.json --n 200
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
import urllib.request
import zipfile
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from seneca.aggregator.outer_opt import OuterNesterovOptimizer
from seneca.shared.models import build_model


def _ensure_hf_cache() -> Path:
    default_base = Path.home() / ".cache" / "server-manager-web-hf"
    base = Path(os.getenv("SENECA_BENCH_CACHE", str(default_base if default_base.exists() else Path.home() / ".cache" / "seneca_benchmarks")))
    for sub in ("hub", "datasets", "xet"):
        (base / sub).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(base))
    os.environ.setdefault("HF_HUB_CACHE", str(base / "hub"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(base / "datasets"))
    os.environ.setdefault("HF_XET_CACHE", str(base / "xet"))
    return base


@torch.no_grad()
def score_continuations_batch(
    model: torch.nn.Module,
    tok: Tokenizer,
    pairs: list[tuple[str, str]],
    device: torch.device,
    batch_size: int = 8,
) -> list[tuple[float, float, bool]]:
    """Scores (prompt, continuation) pairs via length-sorted causal mini-batches."""
    if not pairs:
        return []
    pad_id = tok.token_to_id("<pad>")
    if pad_id is None:
        pad_id = 2
    ctx = min(int(model.cfg.context), 1024)

    encoded = []
    results: list[tuple[float, float, bool]] = [(-1e9, -1e9, False)] * len(pairs)
    for orig_idx, (prompt, continuation) in enumerate(pairs):
        p_ids = tok.encode(prompt).ids
        c_ids = tok.encode(continuation).ids
        if not c_ids:
            continue
        if len(p_ids) + len(c_ids) > ctx:
            p_ids = p_ids[-(ctx - len(c_ids)) :]
        seq = p_ids + c_ids
        if len(seq) < 2:
            continue
        encoded.append((len(seq) - 1, orig_idx, seq[:-1], p_ids, c_ids, len(continuation)))

    encoded.sort(key=lambda t: t[0])
    use_amp = device.type == "cuda"

    for i in range(0, len(encoded), batch_size):
        chunk = encoded[i : i + batch_size]
        max_len = max(c[0] for c in chunk)
        bsz = len(chunk)
        x_np = np.full((bsz, max_len), pad_id, dtype=np.int64)
        for row, (slen, _oi, x_ids, _p, _c, _clen) in enumerate(chunk):
            x_np[row, :slen] = x_ids

        x = torch.from_numpy(x_np).to(device)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(x, targets=None, deep_supervision=False, run_mtp=False, return_logits=True)
        else:
            logits, _ = model(x, targets=None, deep_supervision=False, run_mtp=False, return_logits=True)

        for row, (_slen, orig_idx, _x_ids, p_ids, c_ids, cont_chars) in enumerate(chunk):
            start = max(0, len(p_ids) - 1)
            cont_logits = logits[row, start : start + len(c_ids)].float()
            targets = torch.tensor(c_ids, dtype=torch.long, device=device)
            log_probs = F.log_softmax(cont_logits, dim=-1)
            tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            total_lp = float(tok_lp.sum().item())
            norm_lp = total_lp / max(1, cont_chars)
            exact = bool((cont_logits.argmax(dim=-1) == targets).all().item())
            results[orig_idx] = (total_lp, norm_lp, exact)

    return results


def _load_piqa(limit: int, cache_base: Path) -> list[dict[str, Any]]:
    from datasets import load_dataset
    for repo in ("baber/piqa", "regisss/piqa", "gimmaru/piqa", "ybisk/piqa"):
        try:
            ds = load_dataset(repo, split=f"validation[:{limit}]")
            items = [
                {
                    "prompt": f"Question: {r['goal'].strip()}\nAnswer:",
                    "choices": [" " + r["sol1"].strip(), " " + r["sol2"].strip()],
                    "label": int(r["label"]),
                }
                for r in ds
            ]
            if items:
                return items
        except Exception:
            continue
    try:
        cache = cache_base / "piqa"
        cache.mkdir(parents=True, exist_ok=True)
        q_file, l_file = cache / "valid.jsonl", cache / "valid-labels.lst"
        if not q_file.is_file():
            urllib.request.urlretrieve(
                "https://storage.googleapis.com/ai2-mosaic/public/physicaliqa/physicaliqa-train-dev.zip",
                cache / "piqa.zip",
            )
            with zipfile.ZipFile(cache / "piqa.zip") as zf:
                for name in zf.namelist():
                    if name.endswith("dev.jsonl"):
                        q_file.write_bytes(zf.read(name))
                    elif name.endswith("dev-labels.lst"):
                        l_file.write_bytes(zf.read(name))
        if q_file.is_file() and l_file.is_file():
            qs = [json.loads(ln) for ln in q_file.read_text(encoding="utf-8").splitlines() if ln.strip()][:limit]
            ls = [int(ln.strip()) for ln in l_file.read_text(encoding="utf-8").splitlines() if ln.strip()][:limit]
            return [
                {
                    "prompt": f"Question: {q['goal'].strip()}\nAnswer:",
                    "choices": [" " + q["sol1"].strip(), " " + q["sol2"].strip()],
                    "label": lb,
                }
                for q, lb in zip(qs, ls)
            ]
    except Exception:
        pass
    return []


def load_benchmark_suites(limit: int = 200) -> dict[str, dict[str, Any]]:
    cache_base = _ensure_hf_cache()
    from datasets import load_dataset

    suites: dict[str, dict[str, Any]] = {}

    # 1. LAMBADA
    try:
        ds = load_dataset("EleutherAI/lambada_openai", "en", split=f"test[:{limit}]")
        items = []
        for r in ds:
            parts = r["text"].strip().rsplit(" ", 1)
            if len(parts) == 2:
                items.append({"prompt": parts[0], "target": " " + parts[1]})
        if items:
            suites["lambada"] = {"kind": "gen_exact", "label": "LAMBADA", "items": items}
    except Exception as exc:
        print(f"[Bench] Skipping LAMBADA: {exc}", flush=True)

    # 2. HellaSwag
    try:
        ds = load_dataset("Rowan/hellaswag", split=f"validation[:{limit}]")
        items = [
            {
                "prompt": (r["ctx_a"] + " " + r["ctx_b"].capitalize()).strip(),
                "choices": [" " + e.strip() for e in r["endings"]],
                "label": int(r["label"]),
            }
            for r in ds
        ]
        if items:
            suites["hellaswag"] = {"kind": "mc_norm", "label": "HellaSwag", "items": items}
    except Exception as exc:
        print(f"[Bench] Skipping HellaSwag: {exc}", flush=True)

    # 3. PIQA
    piqa_items = _load_piqa(limit, cache_base)
    if piqa_items:
        suites["piqa"] = {"kind": "mc_norm", "label": "PIQA", "items": piqa_items}

    # 4. ARC-Easy
    try:
        ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split=f"test[:{limit}]")
        items = []
        for r in ds:
            labels = r["choices"]["label"]
            texts = r["choices"]["text"]
            if r["answerKey"] in labels:
                items.append({
                    "prompt": f"Question: {r['question'].strip()}\nAnswer:",
                    "choices": [" " + t.strip() for t in texts],
                    "label": labels.index(r["answerKey"]),
                })
        if items:
            suites["arc_easy"] = {"kind": "mc_norm", "label": "ARC-Easy", "items": items}
    except Exception as exc:
        print(f"[Bench] Skipping ARC-Easy: {exc}", flush=True)

    # 5. WinoGrande
    try:
        ds = load_dataset("allenai/winogrande", "winogrande_xl", split=f"validation[:{limit}]")
        items = []
        for r in ds:
            sent = r["sentence"]
            if "_" in sent:
                pre, post = sent.split("_", 1)
                items.append({
                    "prompt": pre.rstrip(),
                    "choices": [(" " + r["option1"] + post), (" " + r["option2"] + post)],
                    "label": int(r["answer"]) - 1,
                })
        if items:
            suites["winogrande"] = {"kind": "mc_raw", "label": "WinoGrande", "items": items}
    except Exception as exc:
        print(f"[Bench] Skipping WinoGrande: {exc}", flush=True)

    # 6. MMLU
    try:
        ds = load_dataset("cais/mmlu", "all", split="test")
        step = max(1, len(ds) // limit)
        items = []
        letters = ["A", "B", "C", "D"]
        for i in range(0, len(ds), step):
            if len(items) >= limit:
                break
            r = ds[i]
            ch = r["choices"]
            if len(ch) != 4:
                continue
            q = r["question"].strip()
            prompt = f"Question: {q}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:"
            items.append({
                "prompt": prompt,
                "choices": [f" {letters[j]}. {ch[j]}" for j in range(4)],
                "label": int(r["answer"]),
            })
        if items:
            suites["mmlu"] = {"kind": "mc_norm", "label": "MMLU", "items": items}
    except Exception as exc:
        print(f"[Bench] Skipping MMLU: {exc}", flush=True)

    return suites


def evaluate_checkpoint_benchmarks(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    arch: str = "looped_v4_450m",
    n_samples: int = 200,
    device_str: str = "auto",
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Runs the 6-suite zero-shot benchmark on a SENECA safetensors checkpoint."""
    t0 = time.perf_counter()
    if device_str == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device_str)
    bsz = batch_size or (16 if dev.type == "cuda" else 8)

    tok = Tokenizer.from_file(str(tokenizer_path))
    model = build_model(arch)
    sd = OuterNesterovOptimizer.load_safetensors_bytes(Path(checkpoint_path).read_bytes())
    target_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    model.load_state_dict({k: v.to(device=dev, dtype=target_dtype) for k, v in sd.items()}, strict=True)
    model.to(dev)
    model.eval()

    suites = load_benchmark_suites(limit=n_samples)
    scores: dict[str, float] = {}
    for key, spec in suites.items():
        ts = time.perf_counter()
        items = spec["items"]
        correct = 0
        if spec["kind"] == "gen_exact":
            pairs = [(it["prompt"], it["target"]) for it in items]
            scored = score_continuations_batch(model, tok, pairs, dev, batch_size=bsz)
            for _lp, _nlp, exact in scored:
                correct += int(exact)
        else:
            pairs = []
            spans = []
            for it in items:
                s0 = len(pairs)
                for ch in it["choices"]:
                    pairs.append((it["prompt"], ch))
                spans.append((s0, len(pairs), it["label"]))
            scored = score_continuations_batch(model, tok, pairs, dev, batch_size=bsz)
            use_norm = spec["kind"] == "mc_norm"
            for s0, s1, label in spans:
                vals = [scored[k][1] if use_norm else scored[k][0] for k in range(s0, s1)]
                correct += int(int(np.argmax(vals)) == label)
        pct = round(100.0 * correct / max(1, len(items)), 2)
        scores[key] = pct
        print(f"  [Bench] {spec['label']:10s} (n={len(items)}): {pct:5.2f}% ({time.perf_counter() - ts:.1f}s)", flush=True)

    avg_score = round(sum(scores.values()) / max(1, len(scores)), 2)
    elapsed = round(time.perf_counter() - t0, 1)
    print(f"[Bench] 6-Suite Average (n={n_samples}): {avg_score:.2f}% in {elapsed}s", flush=True)
    return {
        "n_samples": n_samples,
        "avg_score": avg_score,
        "scores": scores,
        "elapsed_sec": elapsed,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="SENECA 6-Suite Zero-Shot Benchmark Runner")
    p.add_argument("--hf-repo", default="", help="Download latest weights + tokenizer from Hugging Face (e.g. seneca-lm/SENECA-mini-preview)")
    p.add_argument("--checkpoint", default="", help="Path to local .safetensors checkpoint")
    p.add_argument("--tokenizer", default="", help="Path to local tokenizer.json")
    p.add_argument("--arch", default="looped_v4_450m")
    p.add_argument("--n", type=int, default=200, help="Questions per benchmark (default: 200; use 400 for tighter CI)")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--batch-size", type=int, default=0)
    p.add_argument("--json-out", default="", help="Optional path to save JSON results")
    args = p.parse_args(argv)

    ckpt_path = args.checkpoint
    tok_path = args.tokenizer
    if args.hf_repo:
        from huggingface_hub import hf_hub_download
        ckpt_path = hf_hub_download(repo_id=args.hf_repo, filename="model.safetensors")
        tok_path = hf_hub_download(repo_id=args.hf_repo, filename="tokenizer.json")
    if not ckpt_path or not tok_path:
        p.error("Provide either --hf-repo or both --checkpoint and --tokenizer")

    res = evaluate_checkpoint_benchmarks(
        checkpoint_path=ckpt_path,
        tokenizer_path=tok_path,
        arch=args.arch,
        n_samples=args.n,
        device_str=args.device,
        batch_size=(args.batch_size or None),
    )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
