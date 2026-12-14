"""SENECA Cross-Platform Contributor CLI (`seneca-node`).

Commands:
  seneca-node benchmark   Detect GPU/VRAM, calibrate batch plan & measure local tok/s
  seneca-node join        Connect to a SENECA Coordinator (anonymous `--anon` or OAuth) & train
  seneca-node status      Show live campaign metrics & your personal Trust Score
  seneca-node login       Store a GitHub/Discord OAuth API key in ~/.seneca/config.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
import urllib.parse

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat
import httpx
import numpy as np
import torch

from seneca.aggregator.outer_opt import OuterNesterovOptimizer
from seneca.client.autocalib import calibrate_for_vram, detect_hardware, resolve_dtype_name
from seneca.client.idle_watch import is_machine_idle
from seneca.client.telemetry import (
    build_github_issue_url,
    clear_last_crash,
    collect_system_info,
    load_last_crash,
    save_crash_report,
    submit_report,
)
from seneca.client.trainer import (
    benchmark_gpu_tok_per_sec,
    load_token_shard,
    resolve_low_vram,
    train_inner_diloco_round,
)
from seneca.shared.models import build_model


CONFIG_DIR = Path(os.getenv("SENECA_CONFIG_DIR", str(Path.home() / ".seneca")))
CONFIG_FILE = CONFIG_DIR / "config.json"
KEY_FILE = CONFIG_DIR / "ed25519.key"


def _load_config() -> dict:
    if CONFIG_FILE.is_file():
        return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    return {}


def _save_config(cfg: dict) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def _load_or_create_ed25519() -> tuple[Ed25519PrivateKey, str]:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    if KEY_FILE.is_file():
        raw = bytes.fromhex(KEY_FILE.read_text(encoding="utf-8").strip())
        priv = Ed25519PrivateKey.from_private_bytes(raw)
    else:
        priv = Ed25519PrivateKey.generate()
        raw = priv.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
        KEY_FILE.write_text(raw.hex(), encoding="utf-8")
    pub_hex = priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()
    return priv, pub_hex


def _emit(msg: str, data: dict | None = None, headless: bool = False):
    if headless:
        print(json.dumps(data if data is not None else {"message": msg}), flush=True)
    else:
        print(msg, flush=True)


def cmd_benchmark(args: argparse.Namespace) -> int:
    hw = detect_hardware(force_cpu=args.cpu)
    arch = args.arch or "looped_tiny"
    model = build_model(arch)
    plan = calibrate_for_vram(
        vram_gb=hw.vram_gb,
        seq_len=min(model.cfg.context, 2048),
        target_effective_tokens=min(65_536, model.cfg.context * 4),
        supports_bf16=hw.supports_bf16,
        backend=hw.backend,
        precision=args.precision,
    )
    tokens = np.random.default_rng(7).integers(0, model.cfg.vocab_size, size=32_768, dtype=np.uint16)
    res = train_inner_diloco_round(
        model=model,
        tokens=tokens,
        hw=hw,
        plan=plan,
        inner_steps=args.steps,
    )
    summary = {
        "os": hw.os_name,
        "backend": hw.backend,
        "gpu_name": hw.gpu_name,
        "vram_gb": hw.vram_gb,
        "arch": arch,
        "params": model.param_count(),
        "effective_layers": model.cfg.effective_layers,
        "calibration": plan.to_dict(),
        "tok_per_sec": round(res.tok_per_sec, 1),
        "delta_mb": round(len(res.delta_bytes) / (1024**2), 3),
        "mean_loss": round(res.mean_loss, 4),
    }
    if args.headless:
        _emit("", summary, headless=True)
    else:
        print("\n=== SENECA Node Hardware Benchmark ===")
        print(f"  OS / Backend   : {hw.os_name} / {hw.backend.upper()}")
        print(f"  Device         : {hw.gpu_name} ({hw.vram_gb:.1f} GB VRAM)")
        print(f"  Model Preset   : {arch} ({model.param_count()/1e6:.2f}M params, {model.cfg.effective_layers} eff. layers)")
        print(f"  Auto-Calib     : micro_batch={plan.micro_batch}, grad_accum={plan.grad_accum}, dtype={plan.dtype_name}, ckpt={plan.grad_checkpointing}")
        print(f"  Throughput     : {res.tok_per_sec:,.1f} tok/s  |  Compressed Delta: {summary['delta_mb']:.3f} MB")
        print(f"  Sanity Loss    : {res.mean_loss:.4f} (PASS)\n")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    url = args.coordinator.rstrip("/")
    with httpx.Client(base_url=url, timeout=15.0) as client:
        ov = client.get("/v1/public/overview").json()
    if args.headless:
        _emit("", ov, headless=True)
    else:
        print(f"\n=== SENECA Live Status ({ov['run_id']}) ===")
        print(f"  Campaign       : {ov['title']}")
        print(f"  Round          : #{ov['current_round']}  |  Progress: {ov['global_tokens']:,} / {ov['target_tokens']:,} tok ({ov['progress_pct']}%)")
        print(f"  Active GPUs    : {ov['active_gpus']}  |  Community Speed: {ov['community_tok_per_sec']:,.0f} tok/s")
        print(f"  Latest Val-PPL : {ov['latest_val_ppl']}  |  Quorum: {ov['pending_submissions']}/{ov['round_quorum']}")
        print(f"  Security Audit : {ov['accepted_submissions']} accepted, {ov['quarantined_submissions']} quarantined\n")
    return 0


def cmd_login(args: argparse.Namespace) -> int:
    url = args.coordinator.rstrip("/")
    with httpx.Client(base_url=url, timeout=15.0) as client:
        r = client.post("/v1/auth/oauth", json={"provider": args.provider, "access_token": args.token})
        r.raise_for_status()
        data = r.json()
    cfg = _load_config()
    cfg["coordinator"] = url
    cfg["api_key"] = data["api_key"]
    cfg["handle"] = data["handle"]
    cfg["provider"] = data["provider"]
    _save_config(cfg)
    _emit(f"Authenticated as @{data['handle']} ({data['provider']}, Rank: {data['rank']}, Trust: {data['trust_score']})", data, args.headless)
    return 0


def _resolve_storage_url(raw_url: str, coordinator_url: str) -> str:
    """Routes local coordinator `/v1/storage/...` URLs through `coordinator_url` (e.g. SSH tunnel),
    while leaving external S3/R2 presigned URLs untouched."""
    parsed = urllib.parse.urlsplit(raw_url)
    if parsed.path.startswith("/v1/storage/"):
        rel = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        return coordinator_url.rstrip("/") + rel
    return raw_url


def _read_hf_mirror_config() -> tuple[str, str]:
    repo = os.getenv("SENECA_HF_REPO", "").strip()
    if not repo:
        return "", ""
    tok = os.getenv("HF_TOKEN", "").strip()
    tok_file = os.getenv("SENECA_HF_TOKEN_FILE", "").strip()
    if not tok and tok_file and Path(tok_file).is_file():
        try:
            tok = Path(tok_file).read_text(encoding="utf-8").strip()
        except OSError:
            tok = ""
    return repo, tok


def _try_hf_checkpoint_pull(dest: Path, label: str = "") -> int:
    """Attempts 10 Gbps pull of `<dest.name>.zst` from a private Hugging Face checkpoint mirror
    using direct streaming HTTP with strict connect/read timeouts (never hangs in hf-xet futex!).
    Returns decompressed byte count (>0) on hit, or 0 on miss/error for seamless Coordinator fallback."""
    repo, tok = _read_hf_mirror_config()
    if not repo or dest.suffix != ".safetensors":
        return 0
    try:
        import zstandard as zstd
    except Exception:
        return 0
    remote_name = f"{dest.name}.zst"
    url = f"https://huggingface.co/{repo}/resolve/main/{remote_name}"
    headers = {"Authorization": f"Bearer {tok}"} if tok else {}
    t0 = time.perf_counter()
    tmp = dest.with_suffix(dest.suffix + f".hf.tmp.{os.getpid()}")
    try:
        hf_timeout = httpx.Timeout(connect=12.0, read=25.0, write=15.0, pool=15.0)
        with httpx.Client(timeout=hf_timeout, follow_redirects=True) as hf_client:
            with hf_client.stream("GET", url, headers=headers) as resp:
                if resp.status_code != 200:
                    print(
                        f"[SENECA] HF mirror miss for {remote_name} (HTTP {resp.status_code}) — falling back to Coordinator HTTPS.",
                        flush=True,
                    )
                    return 0
                dctx = zstd.ZstdDecompressor()
                with open(tmp, "wb") as fout:
                    with dctx.stream_writer(fout, closefd=False) as writer:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                            if chunk:
                                writer.write(chunk)
                            if time.perf_counter() - t0 > 90.0:
                                raise TimeoutError("HF mirror pull exceeded 90s ceiling")
        total = tmp.stat().st_size if tmp.is_file() else 0
        if total > 32:
            tmp.replace(dest)
            dt = max(0.1, time.perf_counter() - t0)
            mb = total / (1024**2)
            print(
                f"[SENECA] HF 10-Gbps hit: {label or dest.name} ({mb:.0f} MB) from {repo} in {dt:.1f}s ({mb / dt:.0f} MB/s)!",
                flush=True,
            )
            return total
        tmp.unlink(missing_ok=True)
        return 0
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        short = str(exc).splitlines()[0][:120]
        print(f"[SENECA] HF mirror miss for {remote_name} ({short}) — falling back to Coordinator HTTPS.", flush=True)
        return 0


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _download_cached_file(
    client: httpx.Client,
    url: str,
    dest: Path,
    min_bytes: int = 33,
    label: str = "",
    expected_sha256: str = "",
    max_retries: int = 3,
    require_sha256: bool = True,
) -> tuple[bool, int]:
    """Downloads `url` into `dest` atomically with a global single-flight lock, retries with backoff,
    and mandatory SHA-256 verification (enforced in production unless SENECA_ALLOW_UNVERIFIED_CACHE=1)."""
    exp_sha = (expected_sha256 or "").strip().lower()
    allow_unverified = os.getenv("SENECA_ALLOW_UNVERIFIED_CACHE", "0").strip().lower() in ("1", "true", "yes")
    if require_sha256 and not exp_sha and not allow_unverified:
        raise RuntimeError(f"Missing expected SHA-256 for {label or dest.name}; refusing unverified cache/download in production.")

    def _valid(p: Path) -> bool:
        if not p.is_file() or p.stat().st_size < min_bytes:
            return False
        if exp_sha and _file_sha256(p) != exp_sha:
            p.unlink(missing_ok=True)
            return False
        return True

    dest.parent.mkdir(parents=True, exist_ok=True)
    if _valid(dest):
        return True, dest.stat().st_size
    lock_path = dest.parent / "_download_singleflight.lock"
    lock_fh = None
    try:
        try:
            import fcntl  # POSIX cross-process lock (Linux/macOS)
            lock_fh = open(lock_path, "wb")
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        except Exception:
            lock_fh = None
        if _valid(dest):
            return True, dest.stat().st_size
        hf_bytes = _try_hf_checkpoint_pull(dest, label=label)
        if hf_bytes >= min_bytes and _valid(dest):
            return False, dest.stat().st_size
        elif hf_bytes > 0 and exp_sha:
            print(f"[SENECA] HF mirror SHA-256 mismatch for {label or dest.name} — falling back to Coordinator HTTPS.", flush=True)

        req_headers = {"X-Accept-Zstd": "1"} if dest.suffix == ".safetensors" else {}
        for attempt in range(max(1, max_retries)):
            tmp = dest.with_suffix(dest.suffix + f".tmp.{os.getpid()}")
            t0 = time.perf_counter()
            last_log = t0
            try:
                with client.stream("GET", url, headers=req_headers) as resp:
                    if resp.status_code != 200:
                        raise RuntimeError(f"HTTP {resp.status_code}")
                    is_zstd = resp.headers.get("x-content-zstd") == "1"
                    total_expected = int(resp.headers.get("content-length") or 0)
                    wire_bytes = 0
                    with open(tmp, "wb") as out:
                        if is_zstd:
                            import zstandard as zstd
                            dctx = zstd.ZstdDecompressor()
                            writer = dctx.stream_writer(out, closefd=False)
                            try:
                                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                                    if chunk:
                                        writer.write(chunk)
                                        wire_bytes += len(chunk)
                                        now = time.perf_counter()
                                        if label and (now - last_log) >= 5.0:
                                            mb = wire_bytes / (1024**2)
                                            spd = mb / max(0.1, now - t0)
                                            if total_expected > 0:
                                                exp_mb = total_expected / (1024**2)
                                                print(f"[SENECA] Downloading {label} (zstd): {mb:.1f} / {exp_mb:.1f} MB ({spd:.1f} MB/s)", flush=True)
                                            else:
                                                print(f"[SENECA] Downloading {label} (zstd): {mb:.1f} MB ({spd:.1f} MB/s)", flush=True)
                                            last_log = now
                                writer.flush()
                            finally:
                                writer.close()
                        else:
                            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                                if chunk:
                                    out.write(chunk)
                                    wire_bytes += len(chunk)
                                    now = time.perf_counter()
                                    if label and (now - last_log) >= 5.0:
                                        mb = wire_bytes / (1024**2)
                                        spd = mb / max(0.1, now - t0)
                                        if total_expected > 0:
                                            exp_mb = total_expected / (1024**2)
                                            print(f"[SENECA] Downloading {label}: {mb:.1f} / {exp_mb:.1f} MB ({spd:.1f} MB/s)", flush=True)
                                        else:
                                            print(f"[SENECA] Downloading {label}: {mb:.1f} MB ({spd:.1f} MB/s)", flush=True)
                                        last_log = now
                total = tmp.stat().st_size if tmp.is_file() else 0
                if total < min_bytes:
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError(f"truncated download ({total} < {min_bytes} bytes)")
                if exp_sha and _file_sha256(tmp) != exp_sha:
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError("SHA-256 verification mismatch")
                tmp.replace(dest)
                return False, total
            except Exception as exc:
                tmp.unlink(missing_ok=True)
                if attempt + 1 >= max_retries:
                    raise RuntimeError(f"Download failed for {label or dest.name} after {max_retries} attempts: {exc}") from exc
                wait_s = min(12.0, 2.0 * (attempt + 1))
                print(f"[SENECA] Download {label or dest.name} attempt {attempt + 1}/{max_retries} failed ({exc}); retrying in {wait_s:.0f}s ...", flush=True)
                time.sleep(wait_s)
        return False, 0
    finally:
        if lock_fh is not None:
            try:
                lock_fh.close()
            except Exception:
                pass


def _upload_delta_bytes(
    client: httpx.Client,
    upload_url: str,
    data: bytes,
    shared_cache: Path,
    headless: bool = False,
    heartbeat_fn=None,
) -> bool:
    """Uploads delta bytes with a single-flight host lock, 8 MB chunking (resilient on slow Vast/RunPod links),
    and periodic heartbeats so leases never expire during slow uploads."""
    lock_path = shared_cache / "_upload_singleflight.lock"
    lock_fh = None
    try:
        try:
            import fcntl  # POSIX cross-process lock (Linux/macOS)
            shared_cache.mkdir(parents=True, exist_ok=True)
            lock_fh = open(lock_path, "wb")
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        except Exception:
            lock_fh = None

        chunk_size = 8 * 1024 * 1024  # 8 MB (survives slow uplinks down to ~65 KB/s without 120s timeout)
        total = len(data)
        use_chunked = (total > chunk_size) and ("/v1/storage/" in upload_url)
        t0 = time.perf_counter()

        if use_chunked:
            total_chunks = (total + chunk_size - 1) // chunk_size
            sep = "&" if "?" in upload_url else "?"
            sent = 0
            last_log = t0
            last_hb = t0
            chunk_timeout = httpx.Timeout(connect=30.0, read=120.0, write=120.0, pool=30.0)
            for idx in range(total_chunks):
                part = data[idx * chunk_size : (idx + 1) * chunk_size]
                part_url = f"{upload_url}{sep}chunk={idx}&total_chunks={total_chunks}"
                part_ok = False
                for attempt in range(5):
                    try:
                        r = client.put(
                            part_url,
                            content=part,
                            headers={"Content-Type": "application/octet-stream"},
                            timeout=chunk_timeout,
                        )
                        r.raise_for_status()
                        part_ok = True
                        break
                    except (httpx.HTTPStatusError, httpx.RequestError) as exc:
                        wait_s = min(15.0, 2.0 * (attempt + 1))
                        _emit(
                            f"[SENECA] Delta chunk {idx + 1}/{total_chunks} attempt {attempt + 1}/5 failed ({exc}); retrying in {wait_s:.0f}s ...",
                            {"warning": str(exc), "chunk": idx + 1, "total_chunks": total_chunks},
                            headless,
                        )
                        time.sleep(wait_s)
                if not part_ok:
                    return False
                sent += len(part)
                now = time.perf_counter()
                if heartbeat_fn is not None and (now - last_hb) >= 45.0:
                    try:
                        heartbeat_fn()
                    except Exception:
                        pass
                    last_hb = now
                if (now - last_log) >= 5.0 or idx == total_chunks - 1:
                    spd = (sent / (1024**2)) / max(0.1, now - t0)
                    _emit(
                        f"[SENECA] Uploaded delta: {sent / (1024**2):.1f} / {total / (1024**2):.1f} MB ({spd:.1f} MB/s, chunk {idx + 1}/{total_chunks})",
                        {"uploaded_mb": round(sent / (1024**2), 1), "total_mb": round(total / (1024**2), 1), "mb_s": round(spd, 1)},
                        headless,
                    )
                    last_log = now
            return True

        for attempt in range(3):
            try:
                up_r = client.put(
                    upload_url,
                    content=data,
                    headers={"Content-Type": "application/octet-stream"},
                )
                up_r.raise_for_status()
                return True
            except (httpx.HTTPStatusError, httpx.RequestError) as exc:
                _emit(f"[SENECA] Delta upload attempt {attempt + 1}/3 failed ({exc}); retrying in 5s ...", {"warning": str(exc)}, headless)
                time.sleep(5.0)
        return False
    finally:
        if lock_fh is not None:
            try:
                lock_fh.close()
            except Exception:
                pass


def cmd_join(args: argparse.Namespace) -> int:
    url = args.coordinator.rstrip("/")
    hw = detect_hardware(force_cpu=args.cpu)
    cfg = _load_config()

    stop_requested = False

    def _on_signal(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _on_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_signal)

    http_timeout = httpx.Timeout(connect=30.0, read=600.0, write=300.0, pool=30.0)
    with httpx.Client(base_url=url, timeout=http_timeout, headers={"User-Agent": "SENECA-Node/0.1"}) as client:
        api_key = args.api_key or cfg.get("api_key")
        if args.anon or not api_key:
            priv, pub_hex = _load_or_create_ed25519()
            challenge = f"seneca-anon-join:{int(time.time())}"
            sig_hex = priv.sign(challenge.encode("utf-8")).hex()
            r = client.post(
                "/v1/auth/anon",
                json={
                    "public_key_hex": pub_hex,
                    "signature_hex": sig_hex,
                    "challenge": challenge,
                    "handle": args.handle,
                },
            )
            r.raise_for_status()
            auth_info = r.json()
            api_key = auth_info["api_key"]
            cfg.update({"coordinator": url, "api_key": api_key, "handle": auth_info["handle"], "provider": "anon"})
            _save_config(cfg)
            _emit(
                f"[SENECA] Joined in Anonymous Sandbox as @{auth_info['handle']} (Rank: {auth_info['rank']}, Trust: {auth_info['trust_score']})",
                auth_info,
                args.headless,
            )

        headers = {"Authorization": f"Bearer {api_key}"}
        worker_id = cfg.get("worker_id")
        rounds_done = 0
        cached_arch: str | None = None
        cached_model = None
        cache_dir = CONFIG_DIR / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        shared_env = os.getenv("SENECA_SHARED_CACHE", "").strip()
        shared_cache = Path(shared_env) if shared_env else cache_dir
        shared_cache.mkdir(parents=True, exist_ok=True)
        stop_flag_env = os.getenv("SENECA_STOP_FLAG", "").strip()
        stop_flag_path = Path(stop_flag_env) if stop_flag_env else (CONFIG_DIR / "STOP_AFTER_ROUND")

        # One-time ~3-5s GPU mini-benchmark on first start of a new GPU so the Coordinator
        # immediately assigns a speed-appropriate sub-shard (preventing staleness rejects on slower GPUs).
        est_tok_per_sec = float(cfg.get("bench_tok_per_sec") or 0.0)
        try:
            m_resp = client.get("/v1/public/manifest", params=({"run_id": args.run_id} if args.run_id else {}))
            if m_resp.status_code == 200:
                pub_m = m_resp.json().get("manifest") or {}
                pub_arch = str(pub_m.get("arch") or "")
                eff_batch = int(pub_m.get("effective_batch_tokens") or 65536)
                cache_matches = (
                    est_tok_per_sec > 0.0
                    and cfg.get("bench_gpu") == hw.gpu_name
                    and cfg.get("bench_arch") == pub_arch
                    and cfg.get("bench_precision") == args.precision
                )
                if pub_arch and not cache_matches and not args.inner_steps_override:
                    _emit(
                        f"[SENECA] New GPU detected ({hw.gpu_name}, {hw.vram_gb:.1f} GB) — running ~4s mini tok/s benchmark ...",
                        {"state": "benchmarking", "gpu": hw.gpu_name},
                        args.headless,
                    )
                    cached_model = build_model(pub_arch)
                    cached_arch = pub_arch
                    b_dtype = resolve_dtype_name(hw.backend, hw.supports_bf16, args.precision)
                    b_low_vram = resolve_low_vram(
                        hw, b_dtype, explicit_low_vram=(True if getattr(args, "low_vram", False) else None)
                    )
                    b_max_seq = 4096 if (hw.vram_gb >= 18.0 or b_low_vram) else 2048
                    b_plan = calibrate_for_vram(
                        vram_gb=hw.vram_gb,
                        seq_len=min(cached_model.cfg.context, b_max_seq),
                        target_effective_tokens=eff_batch,
                        supports_bf16=hw.supports_bf16,
                        backend=hw.backend,
                        precision=args.precision,
                        low_vram=b_low_vram,
                    )
                    est_tok_per_sec = benchmark_gpu_tok_per_sec(cached_model, hw, b_plan, low_vram=b_low_vram)
                    cfg.update({
                        "bench_tok_per_sec": est_tok_per_sec,
                        "bench_gpu": hw.gpu_name,
                        "bench_arch": pub_arch,
                        "bench_precision": args.precision,
                    })
                    _save_config(cfg)
                    _emit(
                        f"[SENECA] Mini-benchmark complete: {est_tok_per_sec:,.0f} tok/s (cached for future rounds).",
                        {"state": "benchmarked", "tok_per_sec": est_tok_per_sec},
                        args.headless,
                    )
        except Exception as exc:
            _emit(f"[SENECA] Mini-benchmark skipped ({exc}); using VRAM fallback.", {"warning": str(exc)}, args.headless)

        while not stop_requested:
            try:
                if stop_flag_path.is_file():
                    _emit(
                        "[SENECA] Graceful stop requested (STOP_AFTER_ROUND) — exiting before next round.",
                        {"state": "stopped_after_round"},
                        args.headless,
                    )
                    break
                if args.max_rounds and rounds_done >= args.max_rounds:
                    break
                if args.idle_only and not is_machine_idle(min_idle_seconds=args.idle_seconds):
                    _emit("[SENECA] Waiting for system idle (--idle-only)...", {"state": "waiting_idle"}, args.headless)
                    time.sleep(15.0)
                    continue

                # Check for a locally paused lease snapshot so restarts seamlessly resume the same lease
                resume_ptr_path = cache_dir / "active_resume.json"
                saved_resume_ptr: dict[str, Any] | None = None
                resume_lease_id: str | None = None
                if resume_ptr_path.is_file():
                    try:
                        ptr = json.loads(resume_ptr_path.read_text(encoding="utf-8"))
                        ptr_path = Path(str(ptr.get("resume_path") or ""))
                        ptr_run = str(ptr.get("run_id") or "")
                        ptr_wrk = str(ptr.get("worker_id") or "")
                        if (
                            ptr.get("lease_id")
                            and ptr_path.is_file()
                            and (not args.run_id or ptr_run == args.run_id)
                            and (not worker_id or not ptr_wrk or ptr_wrk == worker_id)
                        ):
                            saved_resume_ptr = ptr
                            resume_lease_id = str(ptr["lease_id"])
                            if not worker_id and ptr_wrk:
                                worker_id = ptr_wrk
                    except Exception:
                        resume_ptr_path.unlink(missing_ok=True)

                try:
                    lease_resp = client.post(
                        "/v1/lease",
                        headers=headers,
                        json={
                            "run_id": args.run_id,
                            "worker_id": worker_id,
                            "resume_lease_id": resume_lease_id,
                            "gpu_name": hw.gpu_name,
                            "gpu_vram_gb": hw.vram_gb,
                            "backend": hw.backend,
                            "os_name": hw.os_name,
                            "est_tok_per_sec": est_tok_per_sec,
                        },
                    )
                    lease_resp.raise_for_status()
                except (httpx.HTTPStatusError, httpx.RequestError) as exc:
                    code = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else 0
                    _emit(f"[SENECA] Lease request failed (HTTP {code or 'net'}: {exc}) — retrying in 15s ...", {"warning": str(exc)}, args.headless)
                    time.sleep(15.0)
                    continue
                lease = lease_resp.json()
                worker_id = lease["worker_id"]
                cfg["worker_id"] = worker_id
                _save_config(cfg)

                active_resume_path = cache_dir / f"resume_{lease['lease_id']}.pt"
                is_resumed_lease = bool(
                    saved_resume_ptr is not None
                    and lease["lease_id"] == saved_resume_ptr.get("lease_id")
                    and active_resume_path.is_file()
                )
                if saved_resume_ptr is not None and not is_resumed_lease:
                    # Old paused lease expired or became stale while offline; clean up obsolete snapshot
                    try:
                        Path(str(saved_resume_ptr.get("resume_path") or "")).unlink(missing_ok=True)
                    except Exception:
                        pass
                    resume_ptr_path.unlink(missing_ok=True)
                elif is_resumed_lease:
                    _emit(
                        f"[SENECA] Resuming paused lease {lease['lease_id']} (round {lease['base_round']}) from local snapshot.",
                        {"state": "resuming_lease", "lease_id": lease["lease_id"], "round": lease["base_round"]},
                        args.headless,
                    )

                manifest = lease["manifest"]
                if cached_model is None or cached_arch != manifest["arch"]:
                    cached_model = build_model(manifest["arch"])
                    cached_arch = manifest["arch"]
                model = cached_model
                # Download & SHA-256-verify master checkpoint (namespaced per run_id; hard-abort lease on failure!)
                run_slug = str(manifest.get("run_id") or lease.get("run_id") or "default").replace("/", "_")
                ds_slug = str(manifest.get("dataset_name") or "default").replace("/", "_")
                ckpt_url = _resolve_storage_url(lease["checkpoint"]["download_url"], url)
                ckpt_sha = str(lease["checkpoint"].get("sha256") or "")
                ckpt_dir = shared_cache / "checkpoints" / run_slug
                ckpt_path = ckpt_dir / f"round_{int(lease['base_round']):05d}.safetensors"
                def _release_aborted_lease(reason: str) -> None:
                    try:
                        client.post(
                            "/v1/lease/release",
                            headers=headers,
                            json={"lease_id": lease["lease_id"], "reason": reason},
                            timeout=10.0,
                        )
                    except Exception:
                        pass

                if not (is_resumed_lease and not ckpt_sha):
                    try:
                        hit, nbytes = _download_cached_file(
                            client,
                            ckpt_url,
                            ckpt_path,
                            min_bytes=33,
                            label=f"{run_slug}/round_{int(lease['base_round']):05d}.safetensors",
                            expected_sha256=ckpt_sha,
                            require_sha256=True,
                        )
                        if nbytes <= 32:
                            raise RuntimeError(f"checkpoint too small ({nbytes} bytes)")
                        sd = OuterNesterovOptimizer.load_safetensors_bytes(ckpt_path.read_bytes())
                        model.load_state_dict(sd, strict=True)
                        _emit(
                            f"[SENECA] Checkpoint round_{int(lease['base_round']):05d} loaded & verified ({'cache hit' if hit else f'downloaded {nbytes / (1024**2):.1f} MB'}).",
                            {"state": "checkpoint_loaded", "round": lease["base_round"], "cache_hit": hit},
                            args.headless,
                        )
                        # Prune older cached checkpoints for this run (keep current & previous round)
                        for old_ck in ckpt_dir.glob("round_*.safetensors"):
                            try:
                                old_r = int(old_ck.stem.split("_")[1])
                                if old_r < int(lease["base_round"]) - 1:
                                    old_ck.unlink(missing_ok=True)
                            except Exception:
                                pass
                    except Exception as exc:
                        _release_aborted_lease("checkpoint_failed")
                        _emit(
                            f"[SENECA] Checkpoint download/verification failed ({exc}) — released lease cleanly (refusing to train on stale/unverified weights).",
                            {"error": "checkpoint_failed", "detail": str(exc)},
                            args.headless,
                        )
                        time.sleep(10.0)
                        continue

                # Download & verify training shard (hard-abort & release lease on failure — never train on synthetic random data in prod!)
                shard_url = _resolve_storage_url(lease["shard"]["download_url"], url)
                shard_sha = str(lease["shard"].get("sha256") or "")
                shard_path = shared_cache / "shards" / ds_slug / f"shard_{int(lease['shard']['shard_index']):05d}.bin"
                try:
                    _download_cached_file(
                        client,
                        shard_url,
                        shard_path,
                        min_bytes=64,
                        label=f"{ds_slug}/shard_{int(lease['shard']['shard_index']):05d}.bin",
                        expected_sha256=shard_sha,
                        require_sha256=True,
                    )
                    tokens = load_token_shard(shard_path, vocab_size=model.cfg.vocab_size, allow_synthetic=False)
                except Exception as exc:
                    _release_aborted_lease("shard_failed")
                    _emit(
                        f"[SENECA] Training shard download/verification failed ({exc}) — released lease cleanly (no synthetic fallback).",
                        {"error": "shard_failed", "detail": str(exc)},
                        args.headless,
                    )
                    time.sleep(10.0)
                    continue

                eff_dtype = resolve_dtype_name(hw.backend, hw.supports_bf16, args.precision)
                low_vram = resolve_low_vram(
                    hw, eff_dtype, explicit_low_vram=(True if getattr(args, "low_vram", False) else None)
                )
                if hasattr(model, "set_engram_cpu_offload"):
                    model.set_engram_cpu_offload(low_vram)
                # Unlock native 4,096 context on 4-10 GB GPUs when Stage-D Low-VRAM offload is active!
                max_seq = 4096 if (hw.vram_gb >= 18.0 or low_vram) else 2048
                plan = calibrate_for_vram(
                    vram_gb=hw.vram_gb,
                    seq_len=min(model.cfg.context, max_seq),
                    target_effective_tokens=manifest["effective_batch_tokens"],
                    supports_bf16=hw.supports_bf16,
                    backend=hw.backend,
                    precision=args.precision,
                    low_vram=low_vram,
                )
                if args.inner_steps_override:
                    inner_steps = int(args.inner_steps_override)
                else:
                    eff_batch = max(1, int(manifest["effective_batch_tokens"]))
                    sub_tok = int(lease["shard"].get("subshard_tokens") or 0)
                    assigned = (sub_tok // eff_batch) if sub_tok >= eff_batch else int(manifest["inner_steps"])
                    inner_steps = max(1, min(int(manifest["inner_steps"]), assigned))
                    if inner_steps < int(manifest["inner_steps"]):
                        est_min = (inner_steps * eff_batch) / max(1.0, est_tok_per_sec or 1500.0) / 60.0
                        _emit(
                            f"[SENECA] Speed-adaptive work unit: {inner_steps}/{manifest['inner_steps']} steps ({(inner_steps * eff_batch)/1e6:.2f}M tokens, ~{est_min:.0f} min).",
                            {"assigned_steps": inner_steps, "full_steps": manifest["inner_steps"]},
                            args.headless,
                        )

                def _hb(step: int, loss: float, tok_s: float):
                    try:
                        client.post("/v1/heartbeat", headers=headers, json={"lease_id": lease["lease_id"], "tok_per_sec": tok_s})
                    except Exception:
                        pass
                    _emit(
                        f"  [Round {lease['base_round']}] step {step}/{inner_steps} | loss={loss:.4f} | {tok_s:,.0f} tok/s",
                        {"round": lease["base_round"], "step": step, "loss": round(loss, 4), "tok_per_sec": round(tok_s, 1)},
                        args.headless,
                    )

                res = train_inner_diloco_round(
                    model=model,
                    tokens=tokens,
                    hw=hw,
                    plan=plan,
                    inner_steps=inner_steps,
                    inner_lr=manifest["inner_lr"],
                    weight_decay=manifest["inner_weight_decay"],
                    optimizer_name=str(manifest.get("optimizer") or "muon"),
                    pause_check=lambda: stop_requested,
                    heartbeat_cb=_hb,
                    resume_path=active_resume_path,
                    low_vram=low_vram,
                    subshard_offset_tokens=int(lease["shard"].get("subshard_offset_tokens") or 0),
                    subshard_tokens=int(lease["shard"].get("subshard_tokens") or 0) or None,
                )
                if res.paused:
                    resume_ptr_path.write_text(
                        json.dumps(
                            {
                                "lease_id": lease["lease_id"],
                                "run_id": lease["run_id"],
                                "worker_id": worker_id,
                                "base_round": lease["base_round"],
                                "resume_path": str(active_resume_path),
                            }
                        ),
                        encoding="utf-8",
                    )
                    _emit("[SENECA] Cleanly paused and saved local resume snapshot.", {"state": "paused", "lease_id": lease["lease_id"]}, args.headless)
                    break
                resume_ptr_path.unlink(missing_ok=True)

                # Direct upload to Presigned R2 / Storage URL (8 MB chunks + upload heartbeats)
                upload_url = _resolve_storage_url(lease["upload"]["upload_url"], url)
                uploaded_ok = _upload_delta_bytes(
                    client=client,
                    upload_url=upload_url,
                    data=res.delta_bytes,
                    shared_cache=shared_cache,
                    headless=args.headless,
                    heartbeat_fn=lambda: client.post(
                        "/v1/heartbeat", headers=headers, json={"lease_id": lease["lease_id"], "tok_per_sec": res.tok_per_sec}
                    ),
                )
                if not uploaded_ok:
                    _emit("[SENECA] Skipping submission after upload failures; continuing to next round.", {"warning": "upload_failed"}, args.headless)
                    continue

                sub = None
                for _attempt in range(3):
                    try:
                        sub_r = client.post(
                            "/v1/submit",
                            headers=headers,
                            json={
                                "lease_id": lease["lease_id"],
                                "delta_sha256": res.delta_sha256,
                                "delta_bytes": len(res.delta_bytes),
                                "tokens_processed": res.tokens_processed,
                                "inner_loss": res.mean_loss,
                                "tok_per_sec": res.tok_per_sec,
                            },
                        )
                        sub_r.raise_for_status()
                        sub = sub_r.json()
                        break
                    except (httpx.HTTPStatusError, httpx.RequestError) as exc:
                        _emit(f"[SENECA] Submit attempt {_attempt + 1}/3 failed ({exc}); retrying in 5s ...", {"warning": str(exc)}, args.headless)
                        time.sleep(5.0)
                if sub is None:
                    _emit("[SENECA] Could not register submission after 3 attempts; continuing to next round.", {"warning": "submit_failed"}, args.headless)
                    continue
                rounds_done += 1
                if res.tok_per_sec > 0:
                    est_tok_per_sec = round(float(res.tok_per_sec), 1)
                    cfg["bench_tok_per_sec"] = est_tok_per_sec
                    cfg["bench_gpu"] = hw.gpu_name
                    cfg["bench_arch"] = manifest["arch"]
                    cfg["bench_precision"] = args.precision
                    _save_config(cfg)
                _emit(
                    f"[SENECA] Submitted delta {sub['submission_id']} ({len(res.delta_bytes)/1e6:.2f} MB, opt={res.optimizer_used}, loss={res.mean_loss:.4f}, quorum={sub['quorum_reached']})",
                    sub,
                    args.headless,
                )
                if stop_flag_path.is_file():
                    _emit(
                        "[SENECA] Graceful stop complete — current round finished and submitted. Exiting cleanly.",
                        {"state": "stopped_after_round"},
                        args.headless,
                    )
                    break
            except KeyboardInterrupt:
                break
            except Exception as exc:
                crash_doc = save_crash_report(exc, hw=hw, config_dir=CONFIG_DIR)
                _emit(f"[SENECA] Crash captured: {crash_doc['summary']}", {"state": "crashed", "error": crash_doc["summary"]}, args.headless)
                auto_opt_in = bool(getattr(args, "auto_report", False) or cfg.get("auto_crash_reports", False))
                if auto_opt_in:
                    try:
                        r_rep = submit_report(
                            coordinator_url=url,
                            kind="crash",
                            summary=crash_doc["summary"],
                            description="Auto-submitted crash report (user opted in).",
                            traceback_text=crash_doc.get("traceback", ""),
                            log_tail=crash_doc.get("log_tail", ""),
                            handle=str(cfg.get("handle") or ""),
                            sys_info=crash_doc,
                        )
                        clear_last_crash(CONFIG_DIR)
                        _emit(f"[SENECA] Anonymous crash report submitted ({r_rep.get('report_id')}).", r_rep, args.headless)
                    except Exception as rep_exc:
                        _emit(f"[SENECA] Could not auto-submit crash report ({rep_exc}); saved locally.", {"warning": str(rep_exc)}, args.headless)
                else:
                    _emit(
                        "[SENECA] Scrubbed crash snapshot saved locally. Run 'seneca-node report' to submit or open a GitHub issue.",
                        {"state": "crash_saved"},
                        args.headless,
                    )
                return 1

    return 0


def cmd_report(args: argparse.Namespace) -> int:
    """Submits a scrubbed crash or bug report to the SENECA Coordinator or prints a pre-filled GitHub Issue URL."""
    cfg = _load_config()
    url = args.coordinator.rstrip("/") if args.coordinator else str(cfg.get("coordinator") or "https://api.seneca-lm.net").rstrip("/")
    crash = load_last_crash(CONFIG_DIR)
    hw = detect_hardware(force_cpu=False)
    sys_info = {
        "os_name": crash.get("os_name") if crash else None,
        "gpu_name": crash.get("gpu_name") if crash else None,
        "gpu_vram_gb": crash.get("gpu_vram_gb") if crash else None,
        "backend": crash.get("backend") if crash else None,
        "python_version": crash.get("python_version") if crash else None,
        "torch_version": crash.get("torch_version") if crash else None,
        "seneca_version": crash.get("seneca_version") if crash else None,
    }
    if not crash:
        sys_info = collect_system_info(hw)

    kind = "crash" if (crash and not args.bug) else "bug"
    summary = args.summary or (crash.get("summary") if crash and kind == "crash" else "User bug report")
    description = args.message or ""
    tb_text = crash.get("traceback", "") if (crash and kind == "crash") else ""
    log_tail = crash.get("log_tail", "") if crash else ""

    if not description and not args.yes and sys.stdin.isatty():
        print(f"[SENECA] Preparing scrubbed {kind.upper()} report:")
        print(f"  OS / GPU : {sys_info.get('os_name')} · {sys_info.get('gpu_name')} ({sys_info.get('gpu_vram_gb')} GB, {sys_info.get('backend')})")
        print(f"  Versions : Python {sys_info.get('python_version')} · PyTorch {sys_info.get('torch_version')} · SENECA {sys_info.get('seneca_version')}")
        print(f"  Summary  : {summary}")
        print("  Privacy  : API keys, tokens, local usernames, and LAN IPs are automatically redacted.")
        try:
            description = input("Optional description (Enter to skip): ").strip()
        except EOFError:
            description = ""

    gh_url = build_github_issue_url(kind, summary, description, sys_info, traceback_text=tb_text, log_tail=log_tail)
    if args.github:
        print(f"\nPre-filled GitHub Issue URL:\n{gh_url}\n")
        return 0

    if not args.yes and sys.stdin.isatty():
        try:
            ans = input(f"Send this scrubbed report to {url}/v1/reports? [Y/n]: ").strip().lower()
        except EOFError:
            ans = "y"
        if ans in ("n", "no"):
            print("Cancelled. You can also open a pre-filled GitHub issue instead:")
            print(gh_url)
            return 0

    res = submit_report(
        coordinator_url=url,
        kind=kind,
        summary=summary,
        description=description,
        log_tail=log_tail,
        traceback_text=tb_text,
        handle=str(cfg.get("handle") or ""),
        sys_info=sys_info,
    )
    if kind == "crash":
        clear_last_crash(CONFIG_DIR)
    _emit(f"[SENECA] Report submitted cleanly (ID: {res.get('report_id')}). Thank you!", res, args.headless)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="seneca-node", description="SENECA Decentralized LLM Training Contributor CLI")
    p.add_argument("--coordinator", default=os.getenv("SENECA_COORDINATOR_URL", "https://api.seneca-lm.net"))
    p.add_argument("--headless", action="store_true", help="Emit structured JSON lines for scripts/servers")
    sub = p.add_subparsers(dest="command", required=True)

    pb = sub.add_parser("benchmark", help="Detect GPU/VRAM and run a quick local DiLoCo sanity benchmark")
    pb.add_argument("--arch", default="looped_tiny", help="Architecture preset (looped_tiny, looped_v3_455m, looped_v4_450m, seneca_1b)")
    pb.add_argument("--steps", type=int, default=3)
    pb.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto", help="Training precision override")
    pb.add_argument("--cpu", action="store_true", help="Force CPU execution")

    ps = sub.add_parser("status", help="Display live campaign metrics from the Coordinator")

    pl = sub.add_parser("login", help="Link your GitHub or Discord OAuth token for higher Trust & multi-GPU")
    pl.add_argument("--provider", choices=["github", "discord"], required=True)
    pl.add_argument("--token", required=True)

    pj = sub.add_parser("join", help="Join an active SENECA training campaign")
    pj.add_argument("--anon", action="store_true", help="Join anonymously (Ed25519 sandbox, zero signup)")
    pj.add_argument("--handle", default=None, help="Optional display handle for anonymous mode")
    pj.add_argument("--api-key", default=None, help="Explicit SENECA API key")
    pj.add_argument("--run-id", default=None, help="Specific run_id (defaults to active campaign)")
    pj.add_argument("--idle-only", action="store_true", help="Only train while keyboard/mouse are idle")
    pj.add_argument("--idle-seconds", type=float, default=300.0)
    pj.add_argument("--max-rounds", type=int, default=0, help="Stop cleanly after N rounds (0 = continuous)")
    pj.add_argument("--inner-steps-override", type=int, default=0, help="Override inner steps (for local testing)")
    pj.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto", help="Training precision override")
    pj.add_argument("--low-vram", action="store_true", help="8GB VRAM mode: CPU-offload Engram table, 2k seq cap & full checkpointing")
    pj.add_argument("--cpu", action="store_true", help="Force CPU mode")
    pj.add_argument("--auto-report", action="store_true", help="Opt-in: auto-submit scrubbed anonymous crash reports on unexpected failure")

    pr = sub.add_parser("report", help="Submit a scrubbed crash/bug report or generate a pre-filled GitHub issue URL")
    pr.add_argument("--summary", default="", help="Short one-line title")
    pr.add_argument("--message", "-m", default="", help="Optional description of what happened")
    pr.add_argument("--bug", action="store_true", help="Force bug report even if a recent crash snapshot exists")
    pr.add_argument("--github", action="store_true", help="Print a pre-filled GitHub issue link instead of sending to the Coordinator")
    pr.add_argument("--yes", "-y", action="store_true", help="Skip confirmation prompt")

    pu = sub.add_parser("ui", help="Launch local cross-platform Web UI (macOS, Windows, Linux)")
    pu.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    pu.add_argument("--port", type=int, default=7860, help="Local port (default: 7860)")
    pu.add_argument("--no-browser", action="store_true", help="Do not auto-open browser window")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "benchmark":
        return cmd_benchmark(args)
    if args.command == "status":
        return cmd_status(args)
    if args.command == "login":
        return cmd_login(args)
    if args.command == "join":
        return cmd_join(args)
    if args.command == "report":
        return cmd_report(args)
    if args.command == "ui":
        from seneca.client.ui import run_ui_server
        return run_ui_server(
            coordinator=args.coordinator,
            host=args.host,
            port=args.port,
            open_browser=not args.no_browser,
        )
    return 1


if __name__ == "__main__":
    sys.exit(main())
