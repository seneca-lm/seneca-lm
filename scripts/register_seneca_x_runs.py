#!/usr/bin/env python3
"""Register the 6 SENECA-X experimental runs (E0-E5) and sync seneca-x-2b-v1 shards into coordinator.db.

Strictly non-destructive: NEVER modifies or deletes existing runs such as `seneca-mini-preview`.
Can be re-run safely (idempotent) or launched with `--watch` to register shards as `build_seneca_x_2b.py` writes them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from safetensors.torch import save_file

from seneca.shared.manifest import RunManifest
from seneca.shared.models import build_model

SENECA_STATE = Path.home() / ".local" / "state" / "seneca"
DB_PATH = SENECA_STATE / "coordinator.db"
STORAGE_ROOT = SENECA_STATE / "storage"
DATASET_NAME = "seneca-x-2b-v1"
DATASET_DIR = STORAGE_ROOT / "datasets" / DATASET_NAME
CANARY_PATH = DATASET_DIR / "canary_5domain.bin"

SHARD_TOKENS = 6_291_456
TARGET_SHARDS = 320

SENECA_X_RUNS = [
    ("seneca-x-e0-dense",     "SENECA-X E0 · Dense 16L Baseline (140M · 4k)",              "seneca_x_e0_dense"),
    ("seneca-x-e1-looped",    "SENECA-X E1 · Looped 3× Uniform (89M · 4k)",                "seneca_x_e1_looped"),
    ("seneca-x-e2-mor",       "SENECA-X E2 · Per-Token MoR 1–4× (89M · 4k)",               "seneca_x_e2_mor"),
    ("seneca-x-e3-deltanet",  "SENECA-X E3 · 3:1 Gated DeltaNet + MoR (93M · 4k)",         "seneca_x_e3_deltanet"),
    ("seneca-x-e4-engram",    "SENECA-X E4 · DeltaNet + MoR + Engram (127M · 4k)",         "seneca_x_e4_engram"),
    ("seneca-x-e5-blockdiff", "SENECA-X E5 · Looped Block-Diffusion B=16 (88M · 4k)",      "seneca_x_e5_blockdiff"),
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def ensure_runs(con: sqlite3.Connection) -> None:
    cur = con.cursor()
    now_iso = datetime.now(timezone.utc).isoformat()
    for run_id, title, arch in SENECA_X_RUNS:
        existing = cur.execute("SELECT run_id, status FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if existing:
            print(f"[Run] Already registered: {run_id} (status={existing[1]})", flush=True)
            continue

        ckpt_rel = f"runs/{run_id}/checkpoints/round_00000.safetensors"
        ckpt_abs = STORAGE_ROOT / ckpt_rel
        ckpt_abs.parent.mkdir(parents=True, exist_ok=True)
        if not ckpt_abs.is_file():
            torch.manual_seed(42)
            model = build_model(arch)
            sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
            tmp = ckpt_abs.with_suffix(".safetensors.tmp")
            save_file(sd, str(tmp))
            tmp.replace(ckpt_abs)
            n_params = sum(t.numel() for t in sd.values())
            print(f"[Init] Created {ckpt_rel} ({n_params / 1e6:.2f}M params, {ckpt_abs.stat().st_size / (1024**2):.1f} MiB)", flush=True)
        ckpt_sha = _sha256_file(ckpt_abs)

        manifest = RunManifest(
            run_id=run_id,
            title=title,
            mode="pretrain_diloco",
            arch=arch,
            tokenizer_sha256="",
            dataset_name=DATASET_NAME,
            target_tokens=2_000_000_000,
            inner_steps=80,
            inner_lr=0.0005,
            inner_weight_decay=0.05,
            lr_schedule="wsd",
            lr_warmup_frac=0.05,
            lr_decay_frac=0.20,
            lr_min_ratio=0.08,
            outer_lr=0.5,
            outer_momentum=0.7,
            delayed_nesterov_n=4,
            dylu_enabled=True,
            effective_batch_tokens=65_536,
            round_quorum=2,
            max_staleness=3,
            lease_ttl_sec=5400,
            heartbeat_timeout_sec=900,
            cosine_min_sim=0.05,
            trim_ratio=0.15,
            max_norm_ratio=3.0,
            max_val_ppl_regression=0.03,
            canary_path=str(CANARY_PATH),
        )
        cur.execute(
            """
            INSERT INTO runs (
                run_id, title, manifest_json, status, current_round, global_tokens,
                latest_checkpoint_key, latest_checkpoint_sha256, latest_val_ppl, created_at
            ) VALUES (?, ?, ?, 'paused', 0, 0, ?, ?, NULL, ?)
            """,
            (run_id, title, manifest.model_dump_json(), ckpt_rel, ckpt_sha, now_iso),
        )
        con.commit()
        print(f"[Run] Registered {run_id} ({arch}) as PAUSED", flush=True)


def sync_shards(con: sqlite3.Connection) -> tuple[int, int]:
    """Registers all completed shard_XXXXX.bin files for all 6 SENECA-X runs."""
    if not DATASET_DIR.is_dir():
        return 0, 0
    files = sorted(
        f for f in DATASET_DIR.iterdir()
        if f.is_file() and f.name.startswith("shard_") and f.suffix == ".bin" and f.stat().st_size == SHARD_TOKENS * 2
    )
    if not files:
        return 0, 0

    cur = con.cursor()
    sha_cache: dict[str, str] = {}
    manifest_file = DATASET_DIR / "manifest.json"
    if manifest_file.is_file():
        try:
            m = json.loads(manifest_file.read_text(encoding="utf-8"))
            for s in m.get("shards", []):
                if s.get("shard_id") and s.get("sha256"):
                    sha_cache[s["shard_id"]] = s["sha256"]
        except Exception:
            pass

    inserted_total = 0
    for run_id, _, _ in SENECA_X_RUNS:
        existing_idx = {
            int(r[0])
            for r in cur.execute("SELECT shard_index FROM dataset_shards WHERE run_id=?", (run_id,)).fetchall()
        }
        new_rows = []
        for f in files:
            idx = int(f.stem.split("_")[1])
            if idx in existing_idx:
                continue
            sha = sha_cache.get(f.name)
            if not sha:
                sha = _sha256_file(f)
                sha_cache[f.name] = sha
            obj_key = f"datasets/{DATASET_NAME}/{f.name}"
            new_rows.append((run_id, idx, obj_key, sha, SHARD_TOKENS, "pending", 0))
        if new_rows:
            cur.executemany(
                """
                INSERT INTO dataset_shards (
                    run_id, shard_index, object_key, sha256, num_tokens, status, lease_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                new_rows,
            )
            inserted_total += len(new_rows)
    if inserted_total:
        con.commit()
    return len(files), inserted_total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sync-only", action="store_true", help="Only sync newly built shards")
    ap.add_argument("--watch", action="store_true", help="Poll every 45s until all 320 shards are synced")
    args = ap.parse_args()

    if not DB_PATH.is_file():
        print(f"ERROR: coordinator.db not found at {DB_PATH}", file=sys.stderr)
        sys.exit(1)

    con = sqlite3.connect(str(DB_PATH), timeout=30)
    try:
        if not args.sync_only:
            ensure_runs(con)
        n_files, n_ins = sync_shards(con)
        print(f"[Sync] {n_files}/{TARGET_SHARDS} shards on disk, inserted {n_ins} new DB rows.", flush=True)
        if args.watch:
            while n_files < TARGET_SHARDS:
                time.sleep(45)
                n_files, n_ins = sync_shards(con)
                if n_ins > 0:
                    print(f"[Watch] {n_files}/{TARGET_SHARDS} shards on disk (+{n_ins} rows synced).", flush=True)
            print(f"[Watch] All {TARGET_SHARDS} shards synced! Exiting cleanly.", flush=True)
    finally:
        con.close()


if __name__ == "__main__":
    main()
