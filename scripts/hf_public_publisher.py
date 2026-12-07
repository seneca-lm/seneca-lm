"""Hourly Public Hugging Face Open-Weights Publisher & Periodic 6-Suite Benchmark Daemon.

Publishes the latest SENECA LoopedLM v4 checkpoint cleanly to the public Hugging Face repo
(`seneca-lm/SENECA-mini-preview`) once per hour (only when a newer round is available),
with a live Model Card (usage quickstart + benchmark table + live metrics), and runs the
6-suite zero-shot benchmark (`LAMBADA, HellaSwag, PIQA, ARC-Easy, WinoGrande, MMLU`) on CPU
every N hours so results stream directly into https://seneca-lm.net!
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time
import urllib.request

from huggingface_hub import HfApi

INTEGRATION_PATH = Path.home() / ".local" / "state" / "server-manager-web" / "data-sources" / "integrationen.json"
SENECA_STATE = Path.home() / ".local" / "state" / "seneca"
DB_PATH = SENECA_STATE / "coordinator.db"
STORAGE_ROOT = SENECA_STATE / "storage"
ENV_PATH = SENECA_STATE / "seneca.env"
STATUS_PATH = SENECA_STATE / "public_publisher_status.json"

PUBLIC_REPO_ID = os.getenv("SENECA_PUBLIC_HF_REPO", "seneca-lm/SENECA-mini-preview")
TOKENIZER_PATH = Path(os.getenv("SENECA_TOKENIZER_PATH", "/home/drluc/wtable-prototype/data_v4/tokenizer.json"))
COORDINATOR_URL = os.getenv("SENECA_COORDINATOR_URL", "http://127.0.0.1:8780").rstrip("/")
PUBLISH_INTERVAL_SEC = max(600, int(os.getenv("SENECA_PUBLIC_PUBLISH_INTERVAL", "3600")))   # default 1h
BENCH_INTERVAL_SEC = max(1800, int(os.getenv("SENECA_BENCH_INTERVAL", "14400")))            # default 4h
BENCH_N = max(50, int(os.getenv("SENECA_BENCH_N", "200")))


def load_hf_token() -> str:
    env_tok = os.getenv("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    if INTEGRATION_PATH.is_file():
        doc = json.loads(INTEGRATION_PATH.read_text(encoding="utf-8"))
        return str(doc.get("hf_token") or "").strip()
    return ""


def load_internal_secret() -> str:
    sec = os.getenv("SENECA_INTERNAL_SECRET", "").strip()
    if sec:
        return sec
    if ENV_PATH.is_file():
        for ln in ENV_PATH.read_text(encoding="utf-8").splitlines():
            if ln.startswith("SENECA_INTERNAL_SECRET="):
                return ln.split("=", 1)[1].strip().strip('"').strip("'")
    return "seneca-internal-dev-secret"


def read_live_run_state() -> dict | None:
    if not DB_PATH.is_file():
        return None
    con = sqlite3.connect(str(DB_PATH), timeout=15)
    con.row_factory = sqlite3.Row
    try:
        row = con.execute(
            "SELECT run_id, title, current_round, global_tokens, latest_checkpoint_key, latest_val_ppl, manifest_json "
            "FROM runs WHERE status='active' ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
        if not row:
            return None
        benches = []
        has_bt = con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='benchmark_results'").fetchone()
        if has_bt:
            brows = con.execute(
                "SELECT round_number, global_tokens, n_samples, avg_score, scores_json, created_at "
                "FROM benchmark_results WHERE run_id=? ORDER BY round_number DESC LIMIT 5",
                (row["run_id"],),
            ).fetchall()
            benches = [dict(r) for r in brows]
        return {**dict(row), "manifest": json.loads(row["manifest_json"]), "benchmarks": benches}
    finally:
        con.close()


def build_model_card(state: dict) -> str:
    rnd = int(state["current_round"])
    gtok = int(state["global_tokens"])
    target = int(state["manifest"].get("target_tokens", 25_000_000_000))
    pct = 100.0 * gtok / max(1, target)
    ppl = state["latest_val_ppl"]
    ppl_str = f"{float(ppl):.2f}" if ppl is not None else "—"
    ts = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())

    bench_md = "_First automated 6-suite zero-shot benchmark run in progress — check back shortly!_"
    if state.get("benchmarks"):
        latest = state["benchmarks"][0]
        sc = json.loads(latest.get("scores_json") or "{}")
        bench_md = (
            f"Evaluated at **Round #{latest['round_number']}** (`{latest['global_tokens']/1e6:.1f}M` tokens, `n={latest['n_samples']}` per benchmark):\n\n"
            "| Benchmark | Score (%) |\n|---|---:|\n"
            f"| **LAMBADA** (last-word exact) | {sc.get('lambada', '—')} |\n"
            f"| **HellaSwag** (4-way norm) | {sc.get('hellaswag', '—')} |\n"
            f"| **PIQA** (2-way norm) | {sc.get('piqa', '—')} |\n"
            f"| **ARC-Easy** (4-way norm) | {sc.get('arc_easy', '—')} |\n"
            f"| **WinoGrande** (2-way) | {sc.get('winogrande', '—')} |\n"
            f"| **MMLU** (4-way norm) | {sc.get('mmlu', '—')} |\n"
            f"| **6-Suite Average** | **{latest['avg_score']:.2f}%** |\n"
        )

    return f"""---
license: apache-2.0
language:
- en
- de
tags:
- seneca
- looped-transformer
- diloco
- decentralized-training
- open-weights
---

# SENECA-mini-preview (`looped_v4_450m`) — Live Open-Weights Checkpoint

**SENECA-mini-preview** is a **455M-parameter Looped Transformer (LoopedLM v4)** trained completely in the open via **Semi-Async DiLoCo**, **Moonlight-Muon**, and **4-Layer Byzantine Defense**.

> **Live Training Dashboard:** https://seneca-lm.net  
> **Source Code & Join Guide:** https://github.com/seneca-lm/seneca-lm

---

## Live Checkpoint Status
- **Updated:** `{ts}`
- **Round:** `#{rnd}`
- **Tokens Trained:** `{gtok:,}` (`{gtok/1e9:.3f} B` / `{target/1e9:.0f} B` · `{pct:.2f}%`)
- **Private Holdout Perplexity (`val_ppl`):** `{ppl_str}`
- **Architecture:** `looped_v4_450m` (`d_model=1280`, 4 entry + 14×k looped core + 4 exit = **36 effective layers** at `k=2`, up to **78 layers** at `k=5`, 49k EN+DE+Code BPE tokenizer, GQA 20:4, SWA 2048 + Global Attention, Value Residuals, Loop-Index FiLM)

*(This repository is updated automatically every hour while training is running — check the commit history for earlier snapshots!)*

---

## Automated Zero-Shot Benchmarks
{bench_md}

---

## Quickstart — Load & Generate Locally

```bash
pip install "git+https://github.com/seneca-lm/seneca-lm.git" huggingface_hub tokenizers
```

```python
import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from seneca.shared.models import build_model
from seneca.aggregator.outer_opt import OuterNesterovOptimizer

ckpt = hf_hub_download("{PUBLIC_REPO_ID}", "model.safetensors")
tok_path = hf_hub_download("{PUBLIC_REPO_ID}", "tokenizer.json")

tok = Tokenizer.from_file(tok_path)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = build_model("looped_v4_450m").to(device)
sd = OuterNesterovOptimizer.load_safetensors_bytes(open(ckpt, "rb").read())
model.load_state_dict({{k: v.to(device=device, dtype=torch.bfloat16 if device == "cuda" else torch.float32) for k, v in sd.items()}})
model.eval()

prompt = "The theory of gravity explains why"
ids = tok.encode(prompt).ids
for _ in range(48):
    x = torch.tensor([ids[-512:]], dtype=torch.long, device=device)
    with torch.no_grad():
        logits, _ = model(x, deep_supervision=False, run_mtp=False, return_logits=True)
    next_id = int(torch.argmax(logits[0, -1]).item())
    ids.append(next_id)
print(tok.decode(ids))
```

## Reproduce the 6-Suite Benchmark Yourself

```bash
pip install "git+https://github.com/seneca-lm/seneca-lm.git" datasets huggingface_hub tokenizers
python -m seneca.tools.eval_benchmarks --hf-repo {PUBLIC_REPO_ID} --n 200
```

## Join the Training Run with Your GPU

```bash
seneca-node join --anon
# or launch the local 1-click Web UI:
seneca-node ui
```
"""


def publish_public_checkpoint(api: HfApi, state: dict, force_tokenizer: bool = False) -> None:
    ckpt_file = STORAGE_ROOT / state["latest_checkpoint_key"]
    if not ckpt_file.is_file():
        print(f"[PublicHF] Checkpoint missing: {ckpt_file}", flush=True)
        return
    api.create_repo(repo_id=PUBLIC_REPO_ID, repo_type="model", private=False, exist_ok=True)
    rnd = int(state["current_round"])
    gtok = int(state["global_tokens"])
    ppl = state["latest_val_ppl"]

    cfg_doc = {
        "model_type": "seneca_looped_v4",
        "arch": state["manifest"].get("arch", "looped_v4_450m"),
        "round": rnd,
        "global_tokens": gtok,
        "val_ppl": round(float(ppl), 3) if ppl is not None else None,
        "license": "apache-2.0",
        "homepage": "https://seneca-lm.net",
        "repository": "https://github.com/seneca-lm/seneca-lm",
    }

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        (tdir / "config.json").write_text(json.dumps(cfg_doc, indent=2), encoding="utf-8")
        (tdir / "README.md").write_text(build_model_card(state), encoding="utf-8")

        t0 = time.perf_counter()
        print(f"[PublicHF] Uploading Round #{rnd} ({gtok/1e6:.1f}M tok, ppl={ppl}) to {PUBLIC_REPO_ID} ...", flush=True)
        api.upload_file(
            path_or_fileobj=str(ckpt_file),
            path_in_repo="model.safetensors",
            repo_id=PUBLIC_REPO_ID,
            repo_type="model",
            commit_message=f"Checkpoint Round #{rnd} ({gtok/1e6:.1f}M tokens, val_ppl={f'{ppl:.2f}' if ppl else 'n/a'})",
        )
        api.upload_file(
            path_or_fileobj=str(tdir / "config.json"),
            path_in_repo="config.json",
            repo_id=PUBLIC_REPO_ID,
            repo_type="model",
            commit_message=f"Update config.json (Round #{rnd})",
        )
        api.upload_file(
            path_or_fileobj=str(tdir / "README.md"),
            path_in_repo="README.md",
            repo_id=PUBLIC_REPO_ID,
            repo_type="model",
            commit_message=f"Update live Model Card (Round #{rnd})",
        )
        if TOKENIZER_PATH.is_file():
            existing = set(api.list_repo_files(repo_id=PUBLIC_REPO_ID, repo_type="model"))
            if force_tokenizer or "tokenizer.json" not in existing:
                api.upload_file(
                    path_or_fileobj=str(TOKENIZER_PATH),
                    path_in_repo="tokenizer.json",
                    repo_id=PUBLIC_REPO_ID,
                    repo_type="model",
                    commit_message="Add 49k EN+DE+Code BPE tokenizer",
                )
        print(f"[PublicHF] Published Round #{rnd} to https://huggingface.co/{PUBLIC_REPO_ID} in {time.perf_counter()-t0:.1f}s!", flush=True)


def run_and_post_benchmarks(state: dict) -> dict | None:
    from seneca.tools.eval_benchmarks import evaluate_checkpoint_benchmarks

    ckpt_file = STORAGE_ROOT / state["latest_checkpoint_key"]
    if not ckpt_file.is_file() or not TOKENIZER_PATH.is_file():
        return None
    rnd = int(state["current_round"])
    gtok = int(state["global_tokens"])
    ppl = state["latest_val_ppl"]
    arch = state["manifest"].get("arch", "looped_v4_450m")

    print(f"[PublicBench] Running 6-suite zero-shot benchmark (n={BENCH_N}) on Round #{rnd} (CPU) ...", flush=True)
    res = evaluate_checkpoint_benchmarks(
        checkpoint_path=ckpt_file,
        tokenizer_path=TOKENIZER_PATH,
        arch=arch,
        n_samples=BENCH_N,
        device_str="cpu",
        batch_size=8,
    )
    sec = load_internal_secret()
    req = urllib.request.Request(
        f"{COORDINATOR_URL}/v1/internal/benchmarks",
        data=json.dumps({
            "run_id": state["run_id"],
            "round_number": rnd,
            "global_tokens": gtok,
            "val_ppl": ppl,
            "n_samples": res["n_samples"],
            "avg_score": res["avg_score"],
            "scores": res["scores"],
        }).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-Seneca-Internal-Secret": sec},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as r:
        print("[PublicBench] Saved benchmark snapshot:", r.read().decode(), flush=True)
    return res


def main() -> int:
    tok = load_hf_token()
    if not tok:
        print("[PublicHF] Missing HF token — exiting.", flush=True)
        return 1
    api = HfApi(token=tok)
    last_published_round = -1
    last_publish_ts = 0.0
    last_bench_round = -1
    last_bench_ts = 0.0

    # Check if we already have benchmark rows on startup so we don't spam on restarts
    init_state = read_live_run_state()
    if init_state and init_state.get("benchmarks"):
        last_bench_round = int(init_state["benchmarks"][0]["round_number"])

    print(
        f"[PublicHF] Watching {DB_PATH} -> public repo {PUBLIC_REPO_ID} "
        f"(publish every {PUBLISH_INTERVAL_SEC}s, 6-suite bench n={BENCH_N} every {BENCH_INTERVAL_SEC}s)",
        flush=True,
    )
    while True:
        try:
            state = read_live_run_state()
            now = time.monotonic()
            if state and int(state["current_round"]) > 0:
                cur_r = int(state["current_round"])

                # 1. Hourly public HF open-weights upload (runs immediately on first launch so repo is live right away!)
                need_pub = (cur_r > last_published_round) and (last_publish_ts == 0.0 or (now - last_publish_ts) >= PUBLISH_INTERVAL_SEC)
                if need_pub:
                    try:
                        publish_public_checkpoint(api, state)
                        last_published_round = cur_r
                        last_publish_ts = time.monotonic()
                    except Exception as exc:
                        print(f"[PublicHF] Publish error (will retry next cycle): {exc}", flush=True)
                        last_publish_ts = time.monotonic() - PUBLISH_INTERVAL_SEC + 300  # retry in 5 min

                # 2. Periodic 6-suite benchmark (immediately if 0 benchmarks exist yet, else every BENCH_INTERVAL_SEC on new round)
                need_bench = (
                    (last_bench_round < 0)
                    or (cur_r > last_bench_round and (now - last_bench_ts) >= BENCH_INTERVAL_SEC)
                )
                if need_bench:
                    try:
                        run_and_post_benchmarks(state)
                        last_bench_round = cur_r
                        last_bench_ts = time.monotonic()
                        # Refresh README.md on HF immediately with the fresh benchmark scores!
                        fresh = read_live_run_state() or state
                        with tempfile.TemporaryDirectory() as td:
                            rm_p = Path(td) / "README.md"
                            rm_p.write_text(build_model_card(fresh), encoding="utf-8")
                            api.upload_file(
                                path_or_fileobj=str(rm_p),
                                path_in_repo="README.md",
                                repo_id=PUBLIC_REPO_ID,
                                repo_type="model",
                                commit_message=f"Add 6-suite zero-shot benchmark scores (Round #{cur_r}, n={BENCH_N})",
                            )
                    except Exception as exc:
                        print(f"[PublicBench] Error: {exc}", flush=True)

                if need_pub or need_bench:
                    STATUS_PATH.write_text(json.dumps({
                        "repo_id": PUBLIC_REPO_ID,
                        "last_published_round": last_published_round,
                        "last_bench_round": last_bench_round,
                        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    }, indent=2), encoding="utf-8")
        except Exception as exc:
            print(f"[PublicHF] Loop warning: {exc}", flush=True)
        time.sleep(60)


if __name__ == "__main__":
    raise SystemExit(main())
