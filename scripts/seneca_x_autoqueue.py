#!/usr/bin/env python3
"""SENECA-X Lab Auto-Queue Daemon (E0 -> E1 -> E2 -> E3 -> E4 -> E5).

Watches `coordinator.db` every 15s:
- Only acts when the currently ACTIVE run is part of the SENECA-X queue and has reached
  `global_tokens >= target_tokens` (2.0B tokens).
- Never interferes with `seneca-mini-preview` or manual Night-Pause (`status='paused'`).
- When a SENECA-X run hits `target_tokens`:
    1. Permanently archives its final checkpoint as `final_2B_r<round>.safetensors`.
    2. Marks the completed run as `status = 'completed'`.
    3. Launches `eval_seneca_x_paper.py` asynchronously on CPU (Nice=15) to compute
       5-domain PPL (512/2048/4096), 6-suite zero-shot benchmarks & full paper JSON export.
    4. Copies the active `round_quorum` to the next queued run and switches it to `active`
       so running local R9700 + Vast.ai GPUs seamlessly start the next experiment!
    5. After the final run (`E5`), triggers graceful drain (`STOP_AFTER_ROUND` on local + Vast)
       so no cloud money is wasted once the 6-model sweep finishes.
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SENECA_STATE = Path.home() / ".local" / "state" / "seneca"
DB_PATH = SENECA_STATE / "coordinator.db"
STORAGE_ROOT = SENECA_STATE / "storage"
SENECA_ENV_PATH = SENECA_STATE / "seneca.env"
STOP_AFTER_ROUND_FLAG = SENECA_STATE / "STOP_AFTER_ROUND"
SENECA_VAST_DIR = Path.home() / ".local" / "state" / "server-manager-web" / "cloud" / "seneca_v4"
COORDINATOR_URL = "http://127.0.0.1:8780"
EVAL_SCRIPT = Path(__file__).resolve().with_name("eval_seneca_x_paper.py")
POLL_SEC = 15

SENECA_X_QUEUE = [
    "seneca-x-e0-dense",
    "seneca-x-e1-looped",
    "seneca-x-e2-mor",
    "seneca-x-e3-deltanet",
    "seneca-x-e4-engram",
    "seneca-x-e5-blockdiff",
]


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


def post_internal(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        f"{COORDINATOR_URL}{path}",
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "X-Seneca-Internal-Secret": load_internal_secret(),
        },
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def archive_final_checkpoint(run_id: str, latest_key: str, rnd: int) -> Path | None:
    if not latest_key:
        return None
    src = STORAGE_ROOT / latest_key
    if not src.is_file():
        return None
    dst = src.parent / f"final_2B_r{rnd:05d}.safetensors"
    if not dst.is_file():
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    return dst


def launch_paper_eval(run_id: str, ckpt_path: Path | None) -> None:
    unit = f"seneca-x-eval-{run_id}"
    log_path = SENECA_STATE / "paper_results" / f"{run_id}_eval.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["systemctl", "--user", "reset-failed", f"{unit}.service"], capture_output=True)
    cmd = [
        "systemd-run", "--user", "--collect", f"--unit={unit}",
        "--property=Nice=15",
        "--property=IOSchedulingClass=idle",
        f"--setenv=HF_HOME={Path.home() / '.local/state/server-manager-web/crowd-eval/hf_home'}",
        f"--setenv=SENECA_BENCH_CACHE={Path.home() / '.local/state/server-manager-web/crowd-eval/hf_home'}",
        "--setenv=PYTHONUNBUFFERED=1",
        f"--property=StandardOutput=append:{log_path}",
        "--property=StandardError=inherit",
        sys.executable, "-u", str(EVAL_SCRIPT),
        "--run-id", run_id,
    ]
    if ckpt_path is not None:
        cmd += ["--checkpoint", str(ckpt_path)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    print(f"[AutoQueue] Launched paper eval unit {unit} (rc={res.returncode})", flush=True)


def trigger_final_fleet_drain() -> None:
    STOP_AFTER_ROUND_FLAG.write_text("autoqueue_complete\n", encoding="utf-8")
    for s in range(1, 5):
        base = SENECA_VAST_DIR if s == 1 else (SENECA_VAST_DIR / f"slot_{s}")
        unit = "seneca-vast-pod.service" if s == 1 else f"seneca-vast-pod-{s}.service"
        active = subprocess.run(["systemctl", "--user", "is-active", unit], capture_output=True, text=True).stdout.strip()
        if active == "active":
            base.mkdir(parents=True, exist_ok=True)
            (base / "STOP_AFTER_ROUND").write_text("autoqueue_complete\n", encoding="utf-8")
            print(f"[AutoQueue] Set graceful drain flag on Vast slot #{s}", flush=True)


def check_once() -> None:
    if not DB_PATH.is_file():
        return
    con = sqlite3.connect(str(DB_PATH), timeout=20)
    try:
        cur = con.cursor()
        row = cur.execute(
            "SELECT run_id, status, current_round, global_tokens, latest_checkpoint_key, manifest_json "
            "FROM runs WHERE status='active' ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
        if not row:
            return
        run_id, _status, rnd, gtok, ckpt_key, m_raw = row
        if run_id not in SENECA_X_QUEUE:
            return
        manifest = json.loads(m_raw)
        target = int(manifest.get("target_tokens") or 2_000_000_000)
        if int(gtok or 0) < target:
            return

        # Active SENECA-X run reached target_tokens!
        cur_quorum = int(manifest.get("round_quorum") or 4)
        print(
            f"[AutoQueue] {run_id} reached target! R#{rnd}, {gtok:,} / {target:,} tok. Finalizing...",
            flush=True,
        )
        final_ckpt = archive_final_checkpoint(run_id, ckpt_key, int(rnd))
        cur.execute("UPDATE runs SET status='completed' WHERE run_id=?", (run_id,))
        con.commit()

        # Find next incomplete run in SENECA-X queue
        start_idx = SENECA_X_QUEUE.index(run_id) + 1
        next_run = None
        for cand in SENECA_X_QUEUE[start_idx:]:
            c_row = cur.execute(
                "SELECT run_id, status, global_tokens, manifest_json FROM runs WHERE run_id=?",
                (cand,),
            ).fetchone()
            if not c_row:
                continue
            c_m = json.loads(c_row[3])
            c_target = int(c_m.get("target_tokens") or 2_000_000_000)
            if c_row[1] != "completed" and int(c_row[2] or 0) < c_target:
                # Carry over active fleet's round_quorum for seamless GPU transition!
                if int(c_m.get("round_quorum") or 2) != cur_quorum:
                    c_m["round_quorum"] = cur_quorum
                    cur.execute("UPDATE runs SET manifest_json=? WHERE run_id=?", (json.dumps(c_m), cand))
                    con.commit()
                next_run = cand
                break
    finally:
        con.close()

    # Switch coordinator to next run OR drain fleet if all 6 finished
    if next_run:
        try:
            res = post_internal("/v1/internal/runs/switch", {"run_id": next_run})
            print(f"[AutoQueue] Switched active run: {run_id} (completed) -> {next_run} (quorum={cur_quorum}) | {res}", flush=True)
        except Exception as exc:
            print(f"[AutoQueue] Switch via HTTP failed ({exc}), updating DB directly...", flush=True)
            con2 = sqlite3.connect(str(DB_PATH), timeout=20)
            con2.execute("UPDATE runs SET status='active' WHERE run_id=?", (next_run,))
            con2.commit()
            con2.close()
    else:
        print("[AutoQueue] ALL 6 SENECA-X experiments completed! Triggering graceful fleet drain.", flush=True)
        trigger_final_fleet_drain()

    # Kick off full paper evaluation in background CPU unit
    launch_paper_eval(run_id, final_ckpt)


def main() -> int:
    print(f"[AutoQueue] Watching SENECA-X queue ({' -> '.join(SENECA_X_QUEUE)}) every {POLL_SEC}s ...", flush=True)
    while True:
        try:
            check_once()
        except Exception as exc:
            print(f"[AutoQueue] Poll error: {exc}", flush=True)
        time.sleep(POLL_SEC)


if __name__ == "__main__":
    raise SystemExit(main())
