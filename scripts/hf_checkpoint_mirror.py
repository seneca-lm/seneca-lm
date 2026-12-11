"""Background Hugging Face Checkpoint Mirror for SENECA (Multi-Run: SENECA-mini-preview + SENECA-X E0-E5).

Dynamically tracks the currently ACTIVE run in `coordinator.db`, compresses each new round checkpoint
with zstd-1, and uploads it to a private Hugging Face model repo (`<owner>/seneca-v4-checkpoints`)
so Vast.ai GPU pods pull checkpoints at datacenter 10 Gbps (<2s instead of saturating home upload).

Security:
  - Reads the HF token exclusively from `~/.local/state/server-manager-web/data-sources/integrationen.json`
  - Never prints or logs the token
  - Creates the target repo with `private=True`
"""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
import time

INTEGRATION_PATH = Path.home() / ".local" / "state" / "server-manager-web" / "data-sources" / "integrationen.json"
SENECA_STATE = Path.home() / ".local" / "state" / "seneca"
DB_PATH = SENECA_STATE / "coordinator.db"
RUNS_DIR = SENECA_STATE / "storage" / "runs"
STATUS_PATH = SENECA_STATE / "hf_mirror_status.json"
KEEP_REMOTE_ROUNDS = 2


def load_hf_config() -> tuple[str | None, str | None]:
    if not INTEGRATION_PATH.is_file():
        return None, None
    try:
        doc = json.loads(INTEGRATION_PATH.read_text(encoding="utf-8"))
        tok = str(doc.get("hf_token") or "").strip()
        repo_base = str(doc.get("repo") or "").strip()
        if not tok or "/" not in repo_base:
            return None, None
        owner = repo_base.split("/", 1)[0]
        return tok, f"{owner}/seneca-v4-checkpoints"
    except Exception:
        return None, None


def get_active_run_id() -> str | None:
    if not DB_PATH.is_file():
        return None
    try:
        con = sqlite3.connect(str(DB_PATH), timeout=10)
        row = con.execute(
            "SELECT run_id FROM runs WHERE status='active' ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
        con.close()
        return str(row[0]) if row else None
    except Exception:
        return None


def write_status(**fields) -> None:
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc = {}
    if STATUS_PATH.is_file():
        try:
            doc = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
        except Exception:
            doc = {}
    doc.update(fields)
    doc["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    tmp = STATUS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    tmp.replace(STATUS_PATH)


def latest_local_round(run_id: str) -> tuple[int, Path] | None:
    ckpt_dir = RUNS_DIR / run_id / "checkpoints"
    if not ckpt_dir.is_dir():
        return None
    best_r = -1
    best_p: Path | None = None
    for f in ckpt_dir.glob("round_*.safetensors"):
        try:
            r = int(f.stem.split("_")[1])
            if r > best_r and f.stat().st_size > 1024:
                best_r = r
                best_p = f
        except Exception:
            pass
    return (best_r, best_p) if best_p is not None else None


def ensure_zst(ckpt_path: Path) -> Path:
    import zstandard as zstd

    zst_path = ckpt_path.with_suffix(".safetensors.zst")
    if zst_path.is_file() and zst_path.stat().st_mtime >= ckpt_path.stat().st_mtime and zst_path.stat().st_size > 1024:
        return zst_path
    tmp = zst_path.with_suffix(f".zst.tmp.{os.getpid()}")
    cctx = zstd.ZstdCompressor(level=1, threads=min(8, os.cpu_count() or 2))
    with open(ckpt_path, "rb") as fin, open(tmp, "wb") as fout:
        cctx.copy_stream(fin, fout)
    tmp.replace(zst_path)
    return zst_path


def prune_old_remote(api, repo_id: str, latest_r: int, clear_all: bool = False) -> None:
    try:
        files = api.list_repo_files(repo_id=repo_id, repo_type="model")
        for fn in files:
            if fn.startswith("round_") and fn.endswith(".safetensors.zst"):
                try:
                    r = int(fn.split("_")[1].split(".")[0])
                    if clear_all or r < latest_r - (KEEP_REMOTE_ROUNDS - 1) or r > latest_r:
                        api.delete_file(
                            path_in_repo=fn,
                            repo_id=repo_id,
                            repo_type="model",
                            commit_message=f"Prune superseded checkpoint {fn}",
                        )
                        print(f"[HF-Mirror] Pruned old remote {fn}", flush=True)
                except Exception:
                    pass
    except Exception as exc:
        print(f"[HF-Mirror] Prune warning: {exc}", flush=True)


def main() -> int:
    from huggingface_hub import HfApi

    tok, repo_id = load_hf_config()
    if not tok or not repo_id:
        print("[HF-Mirror] No Hugging Face token/owner configured — exiting.", flush=True)
        write_status(configured=False, state="unconfigured")
        return 1

    api = HfApi(token=tok)
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    print(f"[HF-Mirror] Multi-run private checkpoint mirror active -> {repo_id}", flush=True)

    current_run_id: str | None = None
    uploaded_keys: set[tuple[str, int]] = set()
    write_status(
        configured=True,
        repo=repo_id,
        state="idle",
        run_id=None,
        latest_round=None,
        uploading_round=None,
        error=None,
    )

    while True:
        try:
            active_run = get_active_run_id()
            if not active_run:
                time.sleep(5.0)
                continue

            if active_run != current_run_id:
                print(f"[HF-Mirror] Tracking active run: {current_run_id} -> {active_run}", flush=True)
                if current_run_id is not None:
                    prune_old_remote(api, repo_id, -1, clear_all=True)
                current_run_id = active_run
                uploaded_keys.clear()

            cur = latest_local_round(active_run)
            if cur is not None:
                r_num, r_path = cur
                if (active_run, r_num) not in uploaded_keys:
                    t0 = time.perf_counter()
                    zst_path = ensure_zst(r_path)
                    sz_mb = zst_path.stat().st_size / (1024**2)
                    remote_name = zst_path.name
                    print(f"[HF-Mirror] Uploading {active_run}/{remote_name} ({sz_mb:.1f} MB) -> {repo_id} ...", flush=True)
                    write_status(state="uploading", run_id=active_run, uploading_round=r_num, error=None)
                    api.upload_file(
                        path_or_fileobj=str(zst_path),
                        path_in_repo=remote_name,
                        repo_id=repo_id,
                        repo_type="model",
                        commit_message=f"{active_run} round {r_num:05d}",
                    )
                    dt = max(0.1, time.perf_counter() - t0)
                    uploaded_keys.add((active_run, r_num))
                    print(
                        f"[HF-Mirror] Uploaded {active_run}/{remote_name} in {dt:.1f}s ({sz_mb / dt:.1f} MB/s)!",
                        flush=True,
                    )
                    write_status(
                        state="synced",
                        run_id=active_run,
                        latest_round=r_num,
                        uploading_round=None,
                        last_upload_sec=round(dt, 1),
                        last_mb_per_sec=round(sz_mb / dt, 2),
                        error=None,
                    )
                    prune_old_remote(api, repo_id, r_num)
        except Exception as exc:
            err = str(exc)[:240]
            print(f"[HF-Mirror] Upload error: {err}", flush=True)
            write_status(state="error", uploading_round=None, error=err)
            time.sleep(20.0)
            continue
        time.sleep(5.0)


if __name__ == "__main__":
    raise SystemExit(main())
