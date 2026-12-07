"""Privacy-first Crash Capture & Bug Report helpers for SENECA contributors.

- Always scrubs tokens, API keys, presigned signatures, local usernames in paths, and private LAN IPs.
- Never sends anything silently unless the user explicitly opts in (`--auto-report` or UI opt-in toggle)
  or invokes `seneca-node report` / clicks 'Report Bug / Crash' in the local Web UI.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import sys
import traceback
import urllib.parse
from typing import Any

import httpx

GITHUB_ISSUES_NEW_URL = "https://github.com/seneca-lm/seneca-lm/issues/new"

_SCRUB_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Authorization headers & bearer tokens
    (re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s\"']+"), r"\1<redacted>"),
    (re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._\-]{12,}"), r"\1<redacted>"),
    # API keys / OAuth / HF / GitHub / JWT tokens
    (re.compile(r"\b(snk|hf|gho|ghp|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{8,}\b"), r"\1_<redacted>"),
    (re.compile(r"\beyJ[A-Za-z0-9_\-]{20,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b"), "<jwt-redacted>"),
    (re.compile(r"(?i)(\"?(?:api_key|access_token|hf_token|token|password|secret)\"?\s*[:=]\s*\"?)[^\"'\s,}]+"), r"\1<redacted>"),
    # Presigned storage signatures
    (re.compile(r"([?&]sig=)[0-9a-fA-F]{16,}"), r"\1<sig-redacted>"),
    # Local OS usernames in filesystem paths
    (re.compile(r"([A-Za-z]:\\Users\\)[^\\/\s\"']+"), r"\1<user>"),
    (re.compile(r"(/home/)[^/\s\"']+"), r"\1<user>"),
    (re.compile(r"(/Users/)[^/\s\"']+"), r"\1<user>"),
    # Private RFC1918 LAN IPs
    (re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b"), "<lan-ip>"),
    (re.compile(r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"), "<lan-ip>"),
    (re.compile(r"\b172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b"), "<lan-ip>"),
]


def scrub_text(text: str | None, max_len: int = 12000) -> str:
    """Removes credentials, tokens, user home usernames, and private LAN IPs from report text."""
    if not text:
        return ""
    out = str(text)
    for pat, repl in _SCRUB_PATTERNS:
        out = pat.sub(repl, out)
    if len(out) > max_len:
        out = "... (truncated) ...\n" + out[-(max_len - 22):]
    return out


def get_seneca_version() -> str:
    try:
        from importlib.metadata import version
        return version("seneca-lm")
    except Exception:
        return "0.1.0-dev"


def collect_system_info(hw: Any = None) -> dict[str, Any]:
    """Collects non-identifying hardware & software environment metadata."""
    torch_ver = "unknown"
    cuda_ver = ""
    hip_ver = ""
    try:
        import torch
        torch_ver = str(getattr(torch, "__version__", "unknown"))
        cuda_ver = str(getattr(torch.version, "cuda", "") or "")
        hip_ver = str(getattr(torch.version, "hip", "") or "")
    except Exception:
        pass

    gpu_name = getattr(hw, "gpu_name", "Unknown") if hw is not None else "Unknown"
    vram_gb = float(getattr(hw, "vram_gb", 0.0) or 0.0) if hw is not None else 0.0
    backend = str(getattr(hw, "backend", "unknown")) if hw is not None else "unknown"
    os_name = f"{platform.system()} {platform.release()}"
    accel = f"ROCm {hip_ver}" if hip_ver else (f"CUDA {cuda_ver}" if cuda_ver else backend)
    return {
        "os_name": os_name[:64],
        "gpu_name": str(gpu_name)[:120],
        "gpu_vram_gb": round(vram_gb, 2),
        "backend": accel[:32],
        "python_version": platform.python_version()[:32],
        "torch_version": torch_ver[:48],
        "seneca_version": get_seneca_version()[:32],
    }


def _crash_file(config_dir: Path | None = None) -> Path:
    base = config_dir or Path(os.getenv("SENECA_CONFIG_DIR", str(Path.home() / ".seneca")))
    return base / "last_crash.json"


def save_crash_report(
    exc: BaseException | str,
    hw: Any = None,
    log_tail: str = "",
    round_idx: int | None = None,
    config_dir: Path | None = None,
) -> dict[str, Any]:
    """Persists a scrubbed crash snapshot locally to `last_crash.json`."""
    if isinstance(exc, BaseException):
        summary = f"{type(exc).__name__}: {exc}"
        tb_str = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    else:
        summary = str(exc)
        tb_str = str(exc)

    sys_info = collect_system_info(hw)
    doc = {
        "kind": "crash",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "round": round_idx,
        "summary": scrub_text(summary, max_len=200),
        "traceback": scrub_text(tb_str, max_len=8000),
        "log_tail": scrub_text(log_tail, max_len=10000),
        **sys_info,
    }
    p = _crash_file(config_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return doc


def load_last_crash(config_dir: Path | None = None) -> dict[str, Any] | None:
    p = _crash_file(config_dir)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def clear_last_crash(config_dir: Path | None = None) -> None:
    _crash_file(config_dir).unlink(missing_ok=True)


def submit_report(
    coordinator_url: str,
    kind: str = "bug",
    summary: str = "",
    description: str = "",
    log_tail: str = "",
    traceback_text: str = "",
    hw: Any = None,
    handle: str = "",
    sys_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Submits a scrubbed crash or bug report to `POST /v1/reports` on the Coordinator."""
    info = sys_info or collect_system_info(hw)
    payload = {
        "kind": "crash" if kind == "crash" else "bug",
        "handle": scrub_text(handle, max_len=64),
        "summary": scrub_text(summary or ("Unexpected SENECA worker crash" if kind == "crash" else "Bug report"), max_len=200),
        "description": scrub_text(description, max_len=4000),
        "os_name": scrub_text(info.get("os_name", ""), max_len=64),
        "gpu_name": scrub_text(info.get("gpu_name", ""), max_len=120),
        "gpu_vram_gb": float(info.get("gpu_vram_gb") or 0.0),
        "backend": scrub_text(info.get("backend", ""), max_len=32),
        "python_version": scrub_text(info.get("python_version", ""), max_len=32),
        "torch_version": scrub_text(info.get("torch_version", ""), max_len=48),
        "seneca_version": scrub_text(info.get("seneca_version", ""), max_len=32),
        "traceback": scrub_text(traceback_text, max_len=8000),
        "log_tail": scrub_text(log_tail, max_len=12000),
    }
    url = coordinator_url.rstrip("/") + "/v1/reports"
    with httpx.Client(timeout=20.0, headers={"User-Agent": "SENECA-Node/0.1"}) as client:
        r = client.post(url, json=payload)
        r.raise_for_status()
        return r.json()


def build_github_issue_url(
    kind: str,
    summary: str,
    description: str,
    sys_info: dict[str, Any],
    traceback_text: str = "",
    log_tail: str = "",
) -> str:
    """Builds a pre-filled, scrubbed GitHub Issue URL on seneca-lm/seneca-lm."""
    prefix = "[Crash]" if kind == "crash" else "[Bug]"
    title = f"{prefix} {scrub_text(summary or 'Issue report', max_len=110)}"
    env_block = (
        f"- **OS:** {sys_info.get('os_name', 'Unknown')}\n"
        f"- **GPU:** {sys_info.get('gpu_name', 'Unknown')} ({sys_info.get('gpu_vram_gb', 0)} GB)\n"
        f"- **Backend:** {sys_info.get('backend', 'Unknown')}\n"
        f"- **PyTorch:** {sys_info.get('torch_version', 'Unknown')} · **Python:** {sys_info.get('python_version', 'Unknown')}\n"
        f"- **SENECA:** {sys_info.get('seneca_version', 'Unknown')}"
    )
    parts = [f"### Description\n{scrub_text(description or '_Describe what happened here._', max_len=1200)}", f"### Environment\n{env_block}"]
    if traceback_text:
        parts.append(f"### Traceback\n```\n{scrub_text(traceback_text, max_len=1200)}\n```")
    if log_tail:
        parts.append(f"### Recent Logs\n```\n{scrub_text(log_tail, max_len=1000)}\n```")
    body = "\n\n".join(parts)
    q = urllib.parse.urlencode({"title": title, "body": body})
    return f"{GITHUB_ISSUES_NEW_URL}?{q}"
