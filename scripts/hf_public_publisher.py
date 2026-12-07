"""Hourly Public Hugging Face Open-Weights Publisher, Chart Generator & 6-Suite Benchmark Daemon.

Publishes the latest SENECA LoopedLM v4 checkpoint + open telemetry cleanly to the public
Hugging Face repo (`seneca-lm/SENECA-mini-preview`) once per hour:
  - model.safetensors          (latest BF16 checkpoint)
  - config.json                (architecture + round + token + val_ppl metadata)
  - tokenizer.json             (49k EN+DE+Code BPE tokenizer)
  - training_curves.png        (high-DPI dark-mode 3-panel chart: Val-PPL log, Inner Loss, 6-Suite Benchmarks)
  - metrics/rounds.csv         (full per-round CSV history for researchers & community plotting)
  - metrics/rounds.jsonl       (full per-round JSONL history)
  - metrics/benchmarks.json    (full 6-suite zero-shot benchmark history)
  - metrics/samples.json       (periodic EN / DE / Code generation samples)
  - README.md                  (auto-updated Model Card embedding chart, benchmark history, samples & quickstart)
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile
import time
import urllib.request

from huggingface_hub import CommitOperationAdd, HfApi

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
        rid = row["run_id"]

        rounds = [
            dict(r)
            for r in con.execute(
                "SELECT round_number, global_tokens, mean_inner_loss, val_ppl_before, val_ppl_after, "
                "accepted_count, quarantined_count, bisection_triggered, community_tok_per_sec, created_at "
                "FROM round_metrics WHERE run_id=? ORDER BY round_number ASC",
                (rid,),
            ).fetchall()
        ]

        benches = []
        if con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='benchmark_results'").fetchone():
            benches = [
                dict(r)
                for r in con.execute(
                    "SELECT round_number, global_tokens, val_ppl, n_samples, avg_score, scores_json, created_at "
                    "FROM benchmark_results WHERE run_id=? ORDER BY round_number ASC",
                    (rid,),
                ).fetchall()
            ]

        samples = []
        if con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='model_samples'").fetchone():
            samples = [
                dict(r)
                for r in con.execute(
                    "SELECT round_number, global_tokens, val_ppl, samples_json, created_at "
                    "FROM model_samples WHERE run_id=? ORDER BY round_number DESC LIMIT 12",
                    (rid,),
                ).fetchall()
            ]

        return {
            **dict(row),
            "manifest": json.loads(row["manifest_json"]),
            "rounds": rounds,
            "benchmarks": benches,
            "samples": samples,
        }
    finally:
        con.close()


def _fmt_tok(n: float) -> str:
    n = float(n or 0)
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if n >= 1e6:
        return f"{n / 1e6:.0f}M"
    if n >= 1e3:
        return f"{n / 1e3:.0f}k"
    return str(int(n))


def _load_font(size: int, bold: bool = False):
    from PIL import ImageFont
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for path in candidates:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def render_training_curves_png(state: dict, out_path: Path) -> bool:
    """Renders a crisp 2x-supersampled dark-mode 3-panel telemetry PNG using Pillow (zero extra deps)."""
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return False

    W, H = 1600, 940
    S = 2  # 2x supersampling for sharp anti-aliased lines & text
    img = Image.new("RGB", (W * S, H * S), (9, 10, 14))
    draw = ImageDraw.Draw(img, "RGBA")

    f_title = _load_font(26 * S, bold=True)
    f_sub = _load_font(15 * S)
    f_panel = _load_font(17 * S, bold=True)
    f_tick = _load_font(12 * S)
    f_leg = _load_font(13 * S, bold=True)

    rnd = int(state["current_round"])
    gtok = int(state["global_tokens"])
    target = int(state["manifest"].get("target_tokens", 25_000_000_000))
    pct = 100.0 * gtok / max(1, target)
    ppl = state["latest_val_ppl"]
    ppl_str = f"{float(ppl):.2f}" if ppl is not None else "—"
    ts = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())

    # Header bar
    draw.text((36 * S, 24 * S), "SENECA-mini-preview (455M LoopedLM v4) — Open Training Telemetry", fill=(237, 237, 239, 255), font=f_title)
    draw.text(
        (36 * S, 60 * S),
        f"Round #{rnd}  ·  {gtok / 1e9:.3f}B / {target / 1e9:.0f}B tokens ({pct:.2f}%)  ·  Holdout Val-PPL: {ppl_str}  ·  seneca-lm.net  ·  {ts}",
        fill=(155, 160, 175, 255),
        font=f_sub,
    )

    def draw_panel(box, title, subtitle, series_list, log_y=False, y_fmt=None, legend_items=None):
        x0, y0, x1, y1 = [c * S for c in box]
        draw.rounded_rectangle((x0, y0, x1, y1), radius=14 * S, fill=(17, 19, 26, 255), outline=(42, 46, 58, 255), width=1 * S)
        draw.text((x0 + 20 * S, y0 + 16 * S), title, fill=(237, 237, 239, 255), font=f_panel)
        if subtitle:
            sw = draw.textlength(subtitle, font=f_tick)
            draw.text((x1 - 20 * S - sw, y0 + 20 * S), subtitle, fill=(139, 145, 160, 255), font=f_tick)

        px0 = x0 + 74 * S
        py0 = y0 + (72 if legend_items else 54) * S
        px1 = x1 - 24 * S
        py1 = y1 - 42 * S
        pw = max(1, px1 - px0)
        ph = max(1, py1 - py0)

        if legend_items:
            lx = x0 + 20 * S
            ly = y0 + 44 * S
            for label, col in legend_items:
                draw.ellipse((lx, ly + 4 * S, lx + 9 * S, ly + 13 * S), fill=(*col, 255))
                draw.text((lx + 14 * S, ly), label, fill=(215, 220, 230, 255), font=f_leg)
                lx += int(draw.textlength(label, font=f_leg)) + 28 * S

        valid = [s for s in series_list if s["points"]]
        if not valid:
            draw.text((px0 + pw // 2 - 70 * S, py0 + ph // 2 - 8 * S), "Waiting for data ...", fill=(130, 135, 148, 255), font=f_sub)
            return

        map_y = (lambda v: math.log10(max(1e-6, v))) if log_y else (lambda v: v)
        unmap_y = (lambda lv: 10 ** lv) if log_y else (lambda lv: lv)

        xs = [p[0] for s in valid for p in s["points"]]
        tys = [map_y(p[1]) for s in valid for p in s["points"] if (not log_y or p[1] > 0)]
        min_x, max_x = min(xs), max(xs)
        if max_x == min_x:
            max_x = min_x + 1e6
        min_ty, max_ty = min(tys), max(tys)
        span = max(0.05, max_ty - min_ty)
        min_ty -= span * 0.10
        max_ty += span * 0.10

        to_x = lambda x: px0 + ((x - min_x) / (max_x - min_x)) * pw
        to_y = lambda y: py0 + ph - ((map_y(y) - min_ty) / (max_ty - min_ty)) * ph

        # Horizontal gridlines & Y ticks
        for i in range(5):
            frac = i / 4.0
            ty = min_ty + frac * (max_ty - min_ty)
            yv = unmap_y(ty)
            gy = int(py0 + ph - frac * ph)
            draw.line((px0, gy, px1, gy), fill=(35, 39, 50, 255), width=1 * S)
            lbl = y_fmt(yv) if y_fmt else (f"{yv:.0f}" if yv >= 100 else f"{yv:.1f}")
            lw = draw.textlength(lbl, font=f_tick)
            draw.text((px0 - 10 * S - lw, gy - 7 * S), lbl, fill=(139, 145, 160, 255), font=f_tick)

        # X ticks (Tokens)
        for i in range(5):
            frac = i / 4.0
            xv = min_x + frac * (max_x - min_x)
            gx = int(to_x(xv))
            lbl = _fmt_tok(xv)
            lw = draw.textlength(lbl, font=f_tick)
            draw.text((gx - lw / 2, py1 + 10 * S), lbl, fill=(139, 145, 160, 255), font=f_tick)

        # Draw each series
        for s in valid:
            col = s["color"]
            pts = [(to_x(x), to_y(y)) for x, y in s["points"] if (not log_y or y > 0)]
            if not pts:
                continue
            if s.get("fill") and len(pts) >= 2:
                poly = pts + [(pts[-1][0], py1), (pts[0][0], py1)]
                draw.polygon(poly, fill=(*col, 32))
            if len(pts) >= 2:
                draw.line(pts, fill=(*col, 255), width=int(s.get("width", 2.4) * S), joint="curve")
            if len(pts) <= 45:
                r_dot = int(s.get("dot", 3.5) * S)
                for cx, cy in pts:
                    draw.ellipse((cx - r_dot, cy - r_dot, cx + r_dot, cy + r_dot), fill=(*col, 255))
            # End value callout for single-series panels
            if s.get("callout") and pts:
                lx, ly = pts[-1]
                raw_y = s["points"][-1][1]
                tag = y_fmt(raw_y) if y_fmt else f"{raw_y:.2f}"
                tw = draw.textlength(tag, font=f_leg)
                tx = min(px1 - tw - 8 * S, max(px0 + 4 * S, lx - tw - 10 * S))
                ty = max(py0 + 4 * S, ly - 24 * S)
                draw.rounded_rectangle((tx - 6 * S, ty - 3 * S, tx + tw + 6 * S, ty + 18 * S), radius=5 * S, fill=(24, 28, 38, 235), outline=(*col, 200), width=1 * S)
                draw.text((tx, ty), tag, fill=(*col, 255), font=f_leg)

    rounds = state.get("rounds") or []
    ppl_pts = [(float(r["global_tokens"]), float(r["val_ppl_after"])) for r in rounds if r.get("val_ppl_after") and float(r["val_ppl_after"]) > 0]
    loss_pts = [(float(r["global_tokens"]), float(r["mean_inner_loss"])) for r in rounds if r.get("mean_inner_loss") and float(r["mean_inner_loss"]) > 0]

    draw_panel(
        (36, 98, 788, 495),
        "Holdout Perplexity (Val-PPL)",
        "log scale · lower is better",
        [{"points": ppl_pts, "color": (52, 211, 153), "fill": True, "width": 2.6, "callout": True}],
        log_y=True,
        y_fmt=lambda v: f"{v:.0f}" if v >= 100 else f"{v:.1f}",
    )
    draw_panel(
        (812, 98, 1564, 495),
        "Mean Inner Training Loss",
        "Semi-Async DiLoCo · Moonlight-Muon",
        [{"points": loss_pts, "color": (212, 175, 95), "fill": True, "width": 2.6, "callout": True}],
        log_y=False,
        y_fmt=lambda v: f"{v:.2f}",
    )

    benches = state.get("benchmarks") or []
    bench_specs = [
        ("avg", "6-Suite Avg", (255, 255, 255), 3.0),
        ("lambada", "LAMBADA", (52, 211, 153), 2.0),
        ("hellaswag", "HellaSwag", (212, 175, 95), 2.0),
        ("piqa", "PIQA", (96, 165, 250), 2.0),
        ("arc_easy", "ARC-Easy", (244, 114, 182), 2.0),
        ("winogrande", "WinoGrande", (167, 139, 250), 2.0),
        ("mmlu", "MMLU", (251, 146, 60), 2.0),
    ]
    b_series = []
    b_legend = []
    latest_b = benches[-1] if benches else None
    latest_sc = json.loads(latest_b.get("scores_json") or "{}") if latest_b else {}
    for key, label, col, w_line in bench_specs:
        pts = []
        for b in benches:
            sc = json.loads(b.get("scores_json") or "{}")
            val = b["avg_score"] if key == "avg" else sc.get(key)
            if val is not None:
                pts.append((float(b["global_tokens"]), float(val)))
        if pts:
            b_series.append({"points": pts, "color": col, "width": w_line, "fill": False, "dot": 4.2})
            lv = latest_b["avg_score"] if key == "avg" else latest_sc.get(key)
            b_legend.append((f"{label}: {lv:.1f}%" if lv is not None else label, col))

    b_sub = f"n={latest_b['n_samples']} per suite · latest Round #{latest_b['round_number']}" if latest_b else "n=200 per suite · updated every 4h"
    draw_panel(
        (36, 518, 1564, 912),
        "Zero-Shot 6-Benchmark Evolution (%)",
        b_sub,
        b_series,
        log_y=False,
        y_fmt=lambda v: f"{v:.0f}%",
        legend_items=b_legend,
    )

    out_img = img.resize((W, H), Image.Resampling.LANCZOS).convert("RGB")
    out_img.save(str(out_path), format="PNG", optimize=True)
    return True


def write_open_metrics_files(state: dict, metrics_dir: Path) -> None:
    """Exports full raw training rounds, benchmarks, and model samples as CSV & JSON for open inspection."""
    metrics_dir.mkdir(parents=True, exist_ok=True)
    rounds = state.get("rounds") or []

    # 1. metrics/rounds.csv
    csv_fields = [
        "round", "global_tokens", "mean_inner_loss", "val_ppl_before", "val_ppl_after",
        "accepted_count", "quarantined_count", "bisection_triggered", "community_tok_per_sec", "created_at",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=csv_fields)
    writer.writeheader()
    jsonl_lines = []
    for r in rounds:
        rec = {
            "round": r["round_number"],
            "global_tokens": r["global_tokens"],
            "mean_inner_loss": round(float(r["mean_inner_loss"] or 0.0), 4),
            "val_ppl_before": round(float(r["val_ppl_before"]), 3) if r.get("val_ppl_before") is not None else None,
            "val_ppl_after": round(float(r["val_ppl_after"]), 3) if r.get("val_ppl_after") is not None else None,
            "accepted_count": r["accepted_count"],
            "quarantined_count": r["quarantined_count"],
            "bisection_triggered": bool(r["bisection_triggered"]),
            "community_tok_per_sec": round(float(r["community_tok_per_sec"] or 0.0), 1),
            "created_at": r["created_at"],
        }
        writer.writerow(rec)
        jsonl_lines.append(json.dumps(rec, ensure_ascii=False))
    (metrics_dir / "rounds.csv").write_text(buf.getvalue(), encoding="utf-8")
    (metrics_dir / "rounds.jsonl").write_text("\n".join(jsonl_lines) + ("\n" if jsonl_lines else ""), encoding="utf-8")

    # 2. metrics/benchmarks.json
    b_out = []
    for b in state.get("benchmarks") or []:
        b_out.append({
            "round": b["round_number"],
            "global_tokens": b["global_tokens"],
            "val_ppl": round(float(b["val_ppl"]), 2) if b.get("val_ppl") is not None else None,
            "n_samples": b["n_samples"],
            "avg_score": round(float(b["avg_score"]), 2),
            "scores": json.loads(b.get("scores_json") or "{}"),
            "created_at": b["created_at"],
        })
    (metrics_dir / "benchmarks.json").write_text(json.dumps(b_out, indent=2), encoding="utf-8")

    # 3. metrics/samples.json
    s_out = []
    for s in state.get("samples") or []:
        s_out.append({
            "round": s["round_number"],
            "global_tokens": s["global_tokens"],
            "val_ppl": round(float(s["val_ppl"]), 2) if s.get("val_ppl") is not None else None,
            "samples": json.loads(s.get("samples_json") or "[]"),
            "created_at": s["created_at"],
        })
    (metrics_dir / "samples.json").write_text(json.dumps(s_out, ensure_ascii=False, indent=2), encoding="utf-8")


def build_model_card(state: dict) -> str:
    rnd = int(state["current_round"])
    gtok = int(state["global_tokens"])
    target = int(state["manifest"].get("target_tokens", 25_000_000_000))
    pct = 100.0 * gtok / max(1, target)
    ppl = state["latest_val_ppl"]
    ppl_str = f"{float(ppl):.2f}" if ppl is not None else "—"
    ts = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())

    # Full benchmark evolution table
    benches = state.get("benchmarks") or []
    if benches:
        rows_md = [
            "| Round | Tokens | Val-PPL | LAMBADA | HellaSwag | PIQA | ARC-Easy | WinoGrande | MMLU | **6-Suite Avg** |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for b in benches[-12:]:
            sc = json.loads(b.get("scores_json") or "{}")
            vp = f"{float(b['val_ppl']):.2f}" if b.get("val_ppl") is not None else "—"
            rows_md.append(
                f"| `#{b['round_number']}` | `{_fmt_tok(b['global_tokens'])}` | `{vp}` | "
                f"{sc.get('lambada', '—')}% | {sc.get('hellaswag', '—')}% | {sc.get('piqa', '—')}% | "
                f"{sc.get('arc_easy', '—')}% | {sc.get('winogrande', '—')}% | {sc.get('mmlu', '—')}% | "
                f"**{float(b['avg_score']):.2f}%** |"
            )
        bench_md = f"Automated zero-shot evaluations (`n={benches[-1]['n_samples']}` per benchmark, updated every 4h):\n\n" + "\n".join(rows_md)
    else:
        bench_md = "_First automated 6-suite zero-shot benchmark run in progress — check back shortly!_"

    # Latest generation samples
    samples_md = ""
    if state.get("samples"):
        s0 = state["samples"][0]
        parsed = json.loads(s0.get("samples_json") or "[]")
        if parsed:
            blocks = []
            for it in parsed:
                txt = (it.get("prompt", "") + it.get("output", "")).replace("```", "'''")
                blocks.append(f"**[{it.get('lang', 'TXT')}]**\n```text\n{txt}\n```")
            samples_md = (
                f"\n---\n\n## Latest Uncurated Generation Samples (Round `#{s0['round_number']}` · `{_fmt_tok(s0['global_tokens'])}` tokens)\n\n"
                + "\n".join(blocks)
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

![SENECA Live Training Curves](training_curves.png)

---

## Live Checkpoint Status
- **Updated:** `{ts}`
- **Round:** `#{rnd}`
- **Tokens Trained:** `{gtok:,}` (`{gtok/1e9:.3f} B` / `{target/1e9:.0f} B` · `{pct:.2f}%`)
- **Private Holdout Perplexity (`val_ppl`):** `{ppl_str}`
- **Architecture:** `looped_v4_450m` (`d_model=1280`, 4 entry + 14×k looped core + 4 exit = **36 effective layers** at `k=2`, up to **78 layers** at `k=5`, 49k EN+DE+Code BPE tokenizer, GQA 20:4, SWA 2048 + Global Attention, Value Residuals, Loop-Index FiLM)

### Raw Open Telemetry Data (Updated Hourly)
- [`metrics/rounds.csv`](metrics/rounds.csv) — full per-round Loss, Holdout `val_ppl`, Tokens & Throughput (CSV)
- [`metrics/rounds.jsonl`](metrics/rounds.jsonl) — full per-round telemetry (JSONL)
- [`metrics/benchmarks.json`](metrics/benchmarks.json) — historical 6-suite zero-shot benchmark runs
- [`metrics/samples.json`](metrics/samples.json) — historical EN / DE / Code text generation snapshots

---

## Automated Zero-Shot Benchmarks
{bench_md}
{samples_md}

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


def publish_public_checkpoint(
    api: HfApi,
    state: dict,
    include_weights: bool = True,
    force_tokenizer: bool = False,
) -> None:
    ckpt_file = STORAGE_ROOT / state["latest_checkpoint_key"]
    if include_weights and not ckpt_file.is_file():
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
        cfg_path = tdir / "config.json"
        readme_path = tdir / "README.md"
        chart_path = tdir / "training_curves.png"
        metrics_dir = tdir / "metrics"

        cfg_path.write_text(json.dumps(cfg_doc, indent=2), encoding="utf-8")
        readme_path.write_text(build_model_card(state), encoding="utf-8")
        render_training_curves_png(state, chart_path)
        write_open_metrics_files(state, metrics_dir)

        ops: list[CommitOperationAdd] = [
            CommitOperationAdd(path_in_repo="config.json", path_or_fileobj=str(cfg_path)),
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(readme_path)),
            CommitOperationAdd(path_in_repo="training_curves.png", path_or_fileobj=str(chart_path)),
        ]
        for mf in sorted(metrics_dir.iterdir()):
            if mf.is_file():
                ops.append(CommitOperationAdd(path_in_repo=f"metrics/{mf.name}", path_or_fileobj=str(mf)))

        if include_weights:
            ops.append(CommitOperationAdd(path_in_repo="model.safetensors", path_or_fileobj=str(ckpt_file)))

        if TOKENIZER_PATH.is_file():
            existing = set(api.list_repo_files(repo_id=PUBLIC_REPO_ID, repo_type="model"))
            if force_tokenizer or "tokenizer.json" not in existing:
                ops.append(CommitOperationAdd(path_in_repo="tokenizer.json", path_or_fileobj=str(TOKENIZER_PATH)))

        t0 = time.perf_counter()
        kind = "checkpoint + curves + metrics" if include_weights else "curves + metrics + Model Card"
        print(f"[PublicHF] Publishing Round #{rnd} ({kind}) to {PUBLIC_REPO_ID} ...", flush=True)
        api.create_commit(
            repo_id=PUBLIC_REPO_ID,
            repo_type="model",
            operations=ops,
            commit_message=(
                f"Round #{rnd} ({gtok/1e6:.1f}M tokens, val_ppl={f'{ppl:.2f}' if ppl else 'n/a'}) — {kind}"
            ),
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

    init_state = read_live_run_state()
    if init_state and init_state.get("benchmarks"):
        last_bench_round = int(init_state["benchmarks"][-1]["round_number"])
        last_bench_ts = time.monotonic()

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

                # 1. Hourly public HF open-weights + training_curves.png + metrics/* upload
                need_pub = (cur_r > last_published_round) and (last_publish_ts == 0.0 or (now - last_publish_ts) >= PUBLISH_INTERVAL_SEC)
                if need_pub:
                    try:
                        publish_public_checkpoint(api, state, include_weights=True)
                        last_published_round = cur_r
                        last_publish_ts = time.monotonic()
                    except Exception as exc:
                        print(f"[PublicHF] Publish error (will retry in 5m): {exc}", flush=True)
                        last_publish_ts = time.monotonic() - PUBLISH_INTERVAL_SEC + 300

                # 2. Periodic 6-suite benchmark (immediately if 0 exist yet, else every BENCH_INTERVAL_SEC)
                need_bench = (
                    (last_bench_round < 0)
                    or (cur_r > last_bench_round and (now - last_bench_ts) >= BENCH_INTERVAL_SEC)
                )
                if need_bench:
                    try:
                        run_and_post_benchmarks(state)
                        last_bench_round = cur_r
                        last_bench_ts = time.monotonic()
                        fresh = read_live_run_state() or state
                        publish_public_checkpoint(api, fresh, include_weights=False)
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
