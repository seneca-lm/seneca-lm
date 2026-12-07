"""Cross-platform local Web UI for `seneca-node` (macOS, Windows, Linux).

Zero external dependencies beyond Python stdlib + existing `seneca-lm` client stack.
Starts a local-only HTTP server (`127.0.0.1:7860`) and opens the user's default browser
with live hardware detection, 1-click Start / Stop-After-Round / Stop-Now / Benchmark,
account management, live tok/s & loss sparklines, and an auto-scrolling console.
"""
from __future__ import annotations

from collections import deque
import http.server
import json
import os
from pathlib import Path
import re
import signal
import socketserver
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser

from seneca.client.autocalib import detect_hardware
from seneca.client.cli import CONFIG_DIR, CONFIG_FILE, _load_config, _save_config
from seneca.client.telemetry import (
    build_github_issue_url,
    clear_last_crash,
    collect_system_info,
    load_last_crash,
    save_crash_report,
    submit_report,
)

STEP_RE = re.compile(
    r"\[Round\s+(\d+)\]\s+step\s+(\d+)/(\d+)\s*\|\s*loss=([0-9.]+)\s*\|\s*([0-9,]+(?:\.[0-9]+)?)\s*tok/s"
)
ROUND_DONE_RE = re.compile(r"Submitted round\s+(\d+)|Round\s+(\d+)\s+accepted|round_accepted", re.I)


class NodeUIController:
    """Manages one child `seneca-node` process (join or benchmark) and streams live telemetry."""

    def __init__(self, default_coordinator: str = "http://127.0.0.1:8780"):
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._mode: str = "idle"  # idle | training | benchmark
        self._draining: bool = False
        self._manual_stop: bool = False
        self._started_at: float | None = None
        self._logs: deque[str] = deque(maxlen=400)
        self._points: deque[dict] = deque(maxlen=300)
        self._last_metric: dict = {
            "round": None,
            "step": 0,
            "total_steps": 0,
            "loss": None,
            "tok_per_sec": 0.0,
            "rounds_completed": 0,
        }
        self._last_error: str | None = None
        self._hw_cache: dict | None = None
        self._default_coordinator = default_coordinator
        self._stop_flag = CONFIG_DIR / "STOP_AFTER_ROUND"

    def hardware(self) -> dict:
        if self._hw_cache is None:
            hw = detect_hardware(force_cpu=False)
            self._hw_cache = {
                "os": hw.os_name,
                "backend": hw.backend,
                "gpu_name": hw.gpu_name,
                "vram_gb": hw.vram_gb,
                "supports_bf16": hw.supports_bf16,
            }
        return self._hw_cache

    def _is_running_unlocked(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _append_log(self, line: str) -> None:
        clean = line.rstrip("\r\n")
        if not clean:
            return
        with self._lock:
            self._logs.append(clean)
            m = STEP_RE.search(clean)
            if m:
                rnd = int(m.group(1))
                step = int(m.group(2))
                tot = int(m.group(3))
                loss = float(m.group(4))
                tps = float(m.group(5).replace(",", ""))
                self._last_metric.update(
                    round=rnd,
                    step=step,
                    total_steps=tot,
                    loss=loss,
                    tok_per_sec=tps,
                )
                self._points.append({
                    "t": int(time.time() * 1000),
                    "round": rnd,
                    "step": step,
                    "total_steps": tot,
                    "loss": loss,
                    "tok_per_sec": tps,
                })
            elif ROUND_DONE_RE.search(clean):
                self._last_metric["rounds_completed"] = int(self._last_metric.get("rounds_completed") or 0) + 1

    def _reader_thread(self, proc: subprocess.Popen, mode: str) -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                self._append_log(line)
        except Exception as exc:
            self._append_log(f"[UI] Log stream ended: {exc}")
        rc = proc.wait()
        crashed = False
        log_snapshot = ""
        with self._lock:
            if self._proc is proc:
                self._proc = None
                self._mode = "idle"
                self._draining = False
                if rc not in (0, -signal.SIGINT, -signal.SIGTERM) and mode == "training" and not self._manual_stop:
                    self._last_error = f"Process exited with code {rc}"
                    crashed = True
                    log_snapshot = "\n".join(list(self._logs)[-50:])
                self._manual_stop = False
                self._logs.append(f"[UI] {mode} finished (exit code {rc}).")
        if crashed:
            crash = load_last_crash(CONFIG_DIR)
            if crash is None:
                crash = save_crash_report(
                    f"Worker exited unexpectedly (exit code {rc})",
                    hw=self._hw_profile(),
                    log_tail=log_snapshot,
                    round_idx=self._last_metric.get("round"),
                    config_dir=CONFIG_DIR,
                )
            elif not crash.get("log_tail") and log_snapshot:
                crash = save_crash_report(
                    crash.get("summary") or f"Worker exited with code {rc}",
                    hw=self._hw_profile(),
                    log_tail=log_snapshot,
                    round_idx=self._last_metric.get("round"),
                    config_dir=CONFIG_DIR,
                )
            cfg = _load_config()
            if cfg.get("auto_crash_reports"):
                try:
                    coord = str(cfg.get("coordinator") or self._default_coordinator).strip().rstrip("/")
                    res = submit_report(
                        coordinator_url=coord,
                        kind="crash",
                        summary=crash.get("summary", f"Worker exit {rc}"),
                        description="Auto-submitted anonymous crash report (opt-in enabled in SENECA UI).",
                        traceback_text=crash.get("traceback", ""),
                        log_tail=crash.get("log_tail", log_snapshot),
                        handle=str(cfg.get("handle") or ""),
                        sys_info=crash,
                    )
                    clear_last_crash(CONFIG_DIR)
                    self._append_log(f"[UI] Anonymous crash report submitted ({res.get('report_id')}).")
                except Exception as exc:
                    self._append_log(f"[UI] Auto crash report failed ({exc}); you can submit manually via Report Bug / Crash.")

    def _hw_profile(self):
        if self._hw is None:
            self.hardware()
        return detect_hardware(force_cpu=False)

    def status(self) -> dict:
        cfg = _load_config()
        with self._lock:
            running = self._is_running_unlocked()
            if not running and self._mode != "idle":
                self._mode = "idle"
                self._draining = False
            elapsed_s = int(time.time() - self._started_at) if (running and self._started_at) else 0
            return {
                "running": running,
                "mode": self._mode,
                "draining": self._draining or self._stop_flag.is_file(),
                "elapsed_sec": elapsed_s,
                "hardware": self.hardware(),
                "config": {
                    "coordinator": cfg.get("coordinator") or self._default_coordinator,
                    "handle": cfg.get("handle") or "",
                    "provider": cfg.get("provider") or "",
                    "signed_in": bool(cfg.get("api_key")),
                    "auto_crash_reports": bool(cfg.get("auto_crash_reports", False)),
                },
                "metrics": dict(self._last_metric),
                "points": list(self._points)[-120:],
                "logs": "\n".join(self._logs),
                "error": self._last_error,
                "last_crash": load_last_crash(CONFIG_DIR),
            }

    def set_prefs(self, body: dict) -> dict:
        cfg = _load_config()
        if "auto_crash_reports" in body:
            cfg["auto_crash_reports"] = bool(body["auto_crash_reports"])
        _save_config(cfg)
        return self.status()

    def dismiss_crash(self) -> dict:
        clear_last_crash(CONFIG_DIR)
        with self._lock:
            self._last_error = None
        return self.status()

    def send_report(self, body: dict) -> dict:
        cfg = _load_config()
        coord = str(body.get("coordinator") or cfg.get("coordinator") or self._default_coordinator).strip().rstrip("/")
        kind = "crash" if str(body.get("kind") or "").lower() == "crash" else "bug"
        crash = load_last_crash(CONFIG_DIR)
        with self._lock:
            live_logs = "\n".join(list(self._logs)[-50:])
        sys_info = {
            k: crash[k] for k in ("os_name", "gpu_name", "gpu_vram_gb", "backend", "python_version", "torch_version", "seneca_version")
            if crash and k in crash
        } or collect_system_info(self._hw_profile())
        summary = str(body.get("summary") or "").strip() or (crash.get("summary") if crash and kind == "crash" else "User bug report")
        description = str(body.get("description") or "").strip()
        tb_text = (crash.get("traceback") or "") if (crash and kind == "crash") else ""
        log_tail = live_logs or (crash.get("log_tail") or "" if crash else "")

        gh_url = build_github_issue_url(kind, summary, description, sys_info, traceback_text=tb_text, log_tail=log_tail)
        if bool(body.get("github_only", False)):
            return {"ok": True, "github_url": gh_url}

        res = submit_report(
            coordinator_url=coord,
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
            with self._lock:
                self._last_error = None
        self._append_log(f"[UI] Submitted scrubbed {kind} report (ID: {res.get('report_id')}).")
        return {"ok": True, "report": res, "github_url": gh_url, "status": self.status()}

    def login(self, coordinator: str, provider: str, token: str) -> dict:
        coord = coordinator.strip().rstrip("/")
        if not coord or not token.strip():
            raise ValueError("Coordinator URL and token are required.")
        cmd = [
            sys.executable, "-m", "seneca.client.cli",
            "--coordinator", coord,
            "login", "--provider", provider or "github", "--token", token.strip(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        if res.returncode != 0:
            raise RuntimeError((res.stderr or res.stdout or "Login failed")[-300:])
        self._append_log((res.stdout or "Logged in cleanly.").strip())
        return self.status()

    def start(self, body: dict) -> dict:
        with self._lock:
            if self._is_running_unlocked():
                raise RuntimeError("A SENECA task is already running.")
            self._last_error = None
            self._draining = False
            self._stop_flag.unlink(missing_ok=True)
            mode = str(body.get("mode") or "training")
            coord = str(body.get("coordinator") or _load_config().get("coordinator") or self._default_coordinator).strip().rstrip("/")
            precision = str(body.get("precision") or "auto")
            force_cpu = bool(body.get("cpu", False))

            if mode == "benchmark":
                cmd = [
                    sys.executable, "-u", "-m", "seneca.client.cli",
                    "benchmark",
                    "--arch", str(body.get("arch") or "looped_v4_450m"),
                    "--steps", str(max(2, min(20, int(body.get("steps") or 4)))),
                    "--precision", precision,
                ]
                if force_cpu:
                    cmd.append("--cpu")
            else:
                mode = "training"
                cmd = [
                    sys.executable, "-u", "-m", "seneca.client.cli",
                    "--coordinator", coord,
                    "join",
                    "--precision", precision,
                ]
                if bool(body.get("anon", False)):
                    cmd.append("--anon")
                    handle = str(body.get("handle") or "").strip()
                    if handle:
                        cmd.extend(["--handle", handle])
                if bool(body.get("idle_only", False)):
                    cmd.append("--idle-only")
                max_rounds = int(body.get("max_rounds") or 0)
                if max_rounds > 0:
                    cmd.extend(["--max-rounds", str(max_rounds)])
                if force_cpu:
                    cmd.append("--cpu")
                if bool(body.get("auto_report", False)):
                    cmd.append("--auto-report")
                self._manual_stop = False
                self._points.clear()
                self._last_metric = {
                    "round": None,
                    "step": 0,
                    "total_steps": 0,
                    "loss": None,
                    "tok_per_sec": 0.0,
                    "rounds_completed": 0,
                }

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["SENECA_STOP_FLAG"] = str(self._stop_flag)
            env["SENECA_CONFIG_DIR"] = str(CONFIG_DIR)

            self._logs.append(f"[UI] Starting {mode} ({' '.join(cmd[3:])}) ...")
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
            )
            self._proc = proc
            self._mode = mode
            self._started_at = time.time()
            t = threading.Thread(target=self._reader_thread, args=(proc, mode), daemon=True)
            t.start()
        return self.status()

    def stop_after_round(self) -> dict:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        self._stop_flag.write_text("stop_after_round\n", encoding="utf-8")
        with self._lock:
            self._draining = True
            self._logs.append("[UI] Stop-After-Round armed — finishing & submitting active round before exit.")
        return self.status()

    def cancel_drain(self) -> dict:
        self._stop_flag.unlink(missing_ok=True)
        with self._lock:
            self._draining = False
            self._logs.append("[UI] Stop-After-Round cancelled — training will continue normally.")
        return self.status()

    def stop_now(self) -> dict:
        self._stop_flag.unlink(missing_ok=True)
        with self._lock:
            proc = self._proc
            self._draining = False
            self._manual_stop = True
        if proc is not None and proc.poll() is None:
            self._append_log("[UI] Sending clean pause/stop signal (saving local snapshot) ...")
            try:
                proc.terminate()
                proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                proc.kill()
            except Exception:
                pass
        return self.status()


UI_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SENECA Node — Distributed LLM Contributor</title>
<style>
  :root {
    --bg: #0b0f17; --card: #121826; --inset: #0d121d; --line: rgba(255,255,255,.09);
    --text: #eef2f7; --muted: #8b98ad; --accent: #e6c288; --good: #22c55e; --warn: #f59e0b; --bad: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: radial-gradient(circle at top right, #172033, var(--bg) 55%);
    color: var(--text); min-height: 100vh; padding: 18px;
  }
  .wrap { max-width: 1180px; margin: 0 auto; display: grid; gap: 14px; }
  .header {
    display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
    padding: 14px 18px; background: var(--card); border: 1px solid var(--line); border-radius: 14px;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .logo {
    width: 38px; height: 38px; border-radius: 10px; display: grid; place-items: center;
    background: linear-gradient(135deg, rgba(230,194,136,.24), rgba(107,164,255,.18));
    border: 1px solid rgba(230,194,136,.4); font-size: 20px; font-weight: 700; color: var(--accent);
  }
  .brand h1 { margin: 0; font-size: 18px; letter-spacing: .02em; }
  .brand small { color: var(--muted); font-size: 12.5px; }
  .pill {
    display: inline-flex; align-items: center; gap: 6px; padding: 5px 11px; border-radius: 999px;
    font-size: 12px; font-weight: 600; background: rgba(255,255,255,.06); border: 1px solid var(--line);
  }
  .pill.good { background: rgba(34,197,94,.16); border-color: rgba(34,197,94,.4); color: #86efac; }
  .pill.warn { background: rgba(245,158,11,.16); border-color: rgba(245,158,11,.4); color: #fcd34d; }
  .pill.bad  { background: rgba(239,68,68,.16);  border-color: rgba(239,68,68,.4);  color: #fca5a5; }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); }
  .pill.good .dot { background: var(--good); box-shadow: 0 0 8px var(--good); }
  .pill.warn .dot { background: var(--warn); }
  .card {
    background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 15px 17px;
  }
  .kpis { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }
  .kpi { background: var(--inset); border: 1px solid var(--line); border-radius: 10px; padding: 11px 13px; }
  .kpi span { display: block; font-size: 11.5px; color: var(--muted); margin-bottom: 4px; }
  .kpi strong { font-size: 20px; font-variant-numeric: tabular-nums; }
  .bar-track { height: 9px; border-radius: 999px; background: rgba(255,255,255,.08); overflow: hidden; margin-top: 12px; }
  .bar-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #10b981, #e6c288); transition: width .35s ease; }
  .grid { display: grid; grid-template-columns: minmax(0, .95fr) minmax(0, 1.05fr); gap: 14px; align-items: start; }
  .form-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
  label { display: grid; gap: 5px; font-size: 12px; color: var(--muted); }
  input, select {
    background: var(--inset); color: var(--text); border: 1px solid var(--line); border-radius: 8px;
    padding: 8px 10px; font-size: 13px; width: 100%;
  }
  .full { grid-column: 1 / -1; }
  .checks { display: flex; gap: 16px; flex-wrap: wrap; align-items: center; margin: 10px 0 4px; }
  .check { display: inline-flex; align-items: center; gap: 6px; color: var(--text); font-size: 13px; cursor: pointer; }
  .check input { width: auto; }
  .actions { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; }
  button {
    border: 1px solid var(--line); background: rgba(255,255,255,.06); color: var(--text);
    padding: 8px 14px; border-radius: 9px; font-size: 13px; font-weight: 600; cursor: pointer;
  }
  button:hover:not(:disabled) { background: rgba(255,255,255,.12); }
  button:disabled { opacity: .45; cursor: not-allowed; }
  button.primary { background: linear-gradient(135deg, #e6c288, #cfa15a); color: #11151d; border: none; }
  button.primary:hover:not(:disabled) { filter: brightness(1.06); }
  button.danger { background: rgba(239,68,68,.16); border-color: rgba(239,68,68,.45); color: #fecaca; }
  .section-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 10px; }
  .section-head h2 { margin: 0; font-size: 14px; letter-spacing: .01em; }
  .spark { width: 100%; height: 110px; background: var(--inset); border: 1px solid var(--line); border-radius: 10px; display: block; margin-bottom: 10px; }
  pre.console {
    margin: 0; height: 340px; overflow-y: auto; padding: 11px 12px; border-radius: 10px;
    background: #070a10; border: 1px solid var(--line); font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 12px; line-height: 1.48; color: #dbe4f0; white-space: pre-wrap; word-break: break-word;
  }
  details.acct { margin-top: 12px; padding-top: 10px; border-top: 1px solid var(--line); }
  details.acct summary { cursor: pointer; font-size: 12.5px; color: var(--muted); }
  .toast { font-size: 12.5px; color: var(--accent); margin-top: 8px; min-height: 18px; }
  .crash-banner {
    display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
    padding: 12px 16px; border-radius: 12px;
    background: rgba(239,68,68,.14); border: 1px solid rgba(239,68,68,.45); color: #fecaca;
  }
  .crash-banner small { display: block; color: #fca5a5; margin-top: 2px; font-size: 12px; }
  dialog.rep-dlg {
    background: var(--card); color: var(--text); border: 1px solid var(--line); border-radius: 14px;
    padding: 18px 20px; width: min(560px, 94vw); box-shadow: 0 24px 60px rgba(0,0,0,.6);
  }
  dialog.rep-dlg::backdrop { background: rgba(5,8,15,.72); }
  textarea {
    background: var(--inset); color: var(--text); border: 1px solid var(--line); border-radius: 8px;
    padding: 8px 10px; font-size: 13px; width: 100%; font-family: inherit; resize: vertical;
  }
  @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } .kpis { grid-template-columns: repeat(2, 1fr); } }
</style>
</head>
<body>
<div class="wrap">
  <header class="header">
    <div class="brand">
      <div class="logo">∞</div>
      <div>
        <h1>SENECA Node</h1>
        <small id="hw-line">Detecting GPU &amp; backend …</small>
      </div>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
      <button type="button" id="btn-report-open" style="padding:5px 11px;font-size:12px">Report Bug / Crash</button>
      <span id="acct-pill" class="pill">Anonymous</span>
      <span id="state-pill" class="pill"><span class="dot"></span><span id="state-txt">Idle</span></span>
    </div>
  </header>

  <div id="crash-banner" class="crash-banner" hidden>
    <div>
      <strong>Unexpected crash captured</strong>
      <small id="crash-summary">—</small>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap">
      <button type="button" id="btn-crash-send" class="primary">Send Crash Report</button>
      <button type="button" id="btn-crash-dismiss">Dismiss</button>
    </div>
  </div>

  <section class="card">
    <div class="kpis">
      <div class="kpi"><span>Throughput</span><strong id="k-tps">0 tok/s</strong></div>
      <div class="kpi"><span>Current Round &amp; Step</span><strong id="k-step">—</strong></div>
      <div class="kpi"><span>Inner Loss</span><strong id="k-loss">—</strong></div>
      <div class="kpi"><span>Completed Rounds / Uptime</span><strong id="k-rounds">0 · 0m</strong></div>
    </div>
    <div class="bar-track"><div id="prog-bar" class="bar-fill"></div></div>
  </section>

  <div class="grid">
    <section class="card">
      <div class="section-head">
        <h2>Training Control</h2>
        <button type="button" id="btn-bench">Run Hardware Benchmark</button>
      </div>
      <div class="form-grid">
        <label class="full">Coordinator URL
          <input id="f-coord" type="url" placeholder="https://api.seneca-lm.net">
        </label>
        <label>Precision
          <select id="f-prec">
            <option value="auto" selected>Auto (BF16 CUDA/ROCm · FP32 MPS)</option>
            <option value="bf16">BF16</option>
            <option value="fp16">FP16</option>
            <option value="fp32">FP32</option>
          </select>
        </label>
        <label>Max Rounds (0 = continuous)
          <input id="f-rounds" type="number" min="0" max="10000" value="0">
        </label>
      </div>
      <div class="checks">
        <label class="check"><input id="f-idle" type="checkbox"> Only train when PC is idle</label>
        <label class="check"><input id="f-anon" type="checkbox"> Anonymous Sandbox</label>
        <label class="check"><input id="f-cpu" type="checkbox"> Force CPU</label>
        <label class="check" title="Opt-in: automatically submit scrubbed anonymous crash reports on unexpected exit"><input id="f-autorep" type="checkbox"> Auto Crash-Reports (anonymous)</label>
      </div>
      <div class="actions">
        <button type="button" id="btn-start" class="primary">Start Training</button>
        <button type="button" id="btn-drain" disabled>Stop After Round</button>
        <button type="button" id="btn-stop" class="danger" disabled>Stop Now</button>
      </div>
      <div id="toast" class="toast"></div>

      <details class="acct">
        <summary>Account Sign-In (GitHub / Discord / Dev Token)</summary>
        <div class="form-grid" style="margin-top:10px">
          <label>Provider
            <select id="l-prov"><option value="github">GitHub</option><option value="discord">Discord</option></select>
          </label>
          <label>OAuth Token
            <input id="l-tok" type="password" placeholder="GitHub or Discord OAuth token">
          </label>
        </div>
        <div class="actions">
          <button type="button" id="btn-login">Sign In &amp; Save</button>
        </div>
      </details>
    </section>

    <section class="card">
      <div class="section-head">
        <h2>Live Telemetry &amp; Console</h2>
        <label class="check" style="font-size:12px;color:var(--muted)"><input id="f-scroll" type="checkbox" checked> Auto-Scroll</label>
      </div>
      <svg id="spark" class="spark" viewBox="0 0 600 110" preserveAspectRatio="none"></svg>
      <pre id="console" class="console">Ready. Click "Start Training" to join the SENECA cluster.</pre>
    </section>
  </div>
</div>

<dialog id="rep-dlg" class="rep-dlg">
  <div class="section-head" style="margin-bottom:12px">
    <h2>Report Bug or Crash</h2>
    <button type="button" id="rep-close" style="padding:4px 10px">✕</button>
  </div>
  <div class="form-grid">
    <label>Type
      <select id="rep-kind">
        <option value="bug">Bug Report</option>
        <option value="crash">Crash Report</option>
      </select>
    </label>
    <label>Short Summary
      <input id="rep-summary" type="text" maxlength="180" placeholder="e.g. OOM during step 10 on RTX 3060">
    </label>
    <label class="full">What happened? (optional)
      <textarea id="rep-desc" rows="4" maxlength="3500" placeholder="Steps to reproduce or what you observed …"></textarea>
    </label>
  </div>
  <small style="display:block;color:var(--muted);margin-top:8px;font-size:11.5px">
    Privacy: Hardware/PyTorch versions &amp; recent logs are attached. All API keys, tokens, local usernames, and private LAN IPs are automatically redacted before sending.
  </small>
  <div class="actions" style="justify-content:space-between">
    <button type="button" id="rep-gh">Open GitHub Issue ↗</button>
    <button type="button" id="rep-submit" class="primary">Send to SENECA</button>
  </div>
  <div id="rep-msg" class="toast"></div>
</dialog>

<script>
const $ = id => document.getElementById(id);
let initializedCoord = false;
let lastLogs = '';

async function req(url, body) {
  const opt = body ? { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) } : {};
  const r = await fetch(url, opt);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || ('HTTP ' + r.status));
  return data;
}

function drawSpark(points) {
  const svg = $('spark');
  if (!points || points.length < 2) {
    svg.innerHTML = '<text x="16" y="60" fill="#64748b" font-size="13">Waiting for live training steps …</text>';
    return;
  }
  const W = 600, H = 110, pad = 10;
  const tpsVals = points.map(p => p.tok_per_sec);
  const lossVals = points.map(p => p.loss);
  const norm = (vals, flip) => {
    const lo = Math.min(...vals), hi = Math.max(...vals);
    const span = Math.max(1e-6, hi - lo);
    return vals.map((v, i) => {
      const x = pad + (i / (vals.length - 1)) * (W - 2 * pad);
      const frac = (v - lo) / span;
      const y = flip ? (pad + frac * (H - 2 * pad)) : (H - pad - frac * (H - 2 * pad));
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
  };
  const lastTps = Math.round(tpsVals[tpsVals.length - 1]).toLocaleString();
  const lastLoss = lossVals[lossVals.length - 1].toFixed(3);
  svg.innerHTML =
    `<polyline fill="none" stroke="#e6c288" stroke-width="2.2" points="${norm(tpsVals, false)}"/>` +
    `<polyline fill="none" stroke="#60a5fa" stroke-width="1.8" stroke-dasharray="4 3" points="${norm(lossVals, true)}"/>` +
    `<text x="12" y="18" fill="#e6c288" font-size="11.5" font-weight="600">tok/s: ${lastTps}</text>` +
    `<text x="140" y="18" fill="#60a5fa" font-size="11.5" font-weight="600">loss: ${lastLoss}</text>`;
}

function render(s) {
  const hw = s.hardware || {};
  $('hw-line').textContent = `${hw.gpu_name || 'Unknown'} · ${hw.vram_gb || 0} GB · ${(hw.backend || 'cpu').toUpperCase()} (${hw.os || ''})`;

  const cfg = s.config || {};
  if (!initializedCoord && cfg.coordinator) {
    $('f-coord').value = cfg.coordinator;
    $('f-anon').checked = !cfg.signed_in;
    $('f-autorep').checked = Boolean(cfg.auto_crash_reports);
    initializedCoord = true;
  }
  const lc = s.last_crash || null;
  $('crash-banner').hidden = !lc;
  if (lc) {
    $('crash-summary').textContent = `${lc.summary || 'Worker crashed'} (${lc.gpu_name || 'GPU'} · ${lc.torch_version || ''})`;
  }
  $('acct-pill').textContent = cfg.signed_in ? `@${cfg.handle || 'User'} (${cfg.provider || 'auth'})` : 'Anonymous';
  $('acct-pill').className = 'pill ' + (cfg.signed_in ? 'good' : '');

  const pill = $('state-pill');
  if (s.running && s.draining) {
    pill.className = 'pill warn'; $('state-txt').textContent = 'Stopping after round …';
  } else if (s.running) {
    pill.className = 'pill good'; $('state-txt').textContent = s.mode === 'benchmark' ? 'Benchmarking' : 'Training Live';
  } else if (s.error) {
    pill.className = 'pill bad'; $('state-txt').textContent = 'Error';
  } else {
    pill.className = 'pill'; $('state-txt').textContent = 'Idle';
  }

  const m = s.metrics || {};
  $('k-tps').textContent = `${Math.round(m.tok_per_sec || 0).toLocaleString()} tok/s`;
  $('k-step').textContent = m.total_steps ? `R${m.round ?? 0} · ${m.step}/${m.total_steps}` : '—';
  $('k-loss').textContent = m.loss != null ? Number(m.loss).toFixed(4) : '—';
  const mins = Math.floor((s.elapsed_sec || 0) / 60);
  $('k-rounds').textContent = `${m.rounds_completed || 0} · ${mins}m`;
  const pct = m.total_steps ? Math.min(100, (100 * m.step) / m.total_steps) : 0;
  $('prog-bar').style.width = pct.toFixed(1) + '%';

  $('btn-start').disabled = s.running;
  $('btn-bench').disabled = s.running;
  $('btn-drain').disabled = !s.running || s.mode !== 'training';
  $('btn-drain').textContent = s.draining ? 'Cancel Stop-After-Round' : 'Stop After Round';
  $('btn-drain').dataset.draining = s.draining ? '1' : '0';
  $('btn-stop').disabled = !s.running;

  drawSpark(s.points || []);

  const con = $('console');
  if (s.logs && s.logs !== lastLogs) {
    const nearBottom = con.scrollHeight - con.scrollTop - con.clientHeight < 36;
    con.textContent = s.logs;
    lastLogs = s.logs;
    if ($('f-scroll').checked || nearBottom) con.scrollTop = con.scrollHeight;
  }
}

async function poll() {
  try { render(await req('/api/status')); } catch {}
}

function setToast(msg) { $('toast').textContent = msg || ''; }

$('btn-start').onclick = async () => {
  try {
    setToast('Starting training …');
    render(await req('/api/start', {
      mode: 'training',
      coordinator: $('f-coord').value.trim(),
      precision: $('f-prec').value,
      max_rounds: Number($('f-rounds').value || 0),
      idle_only: $('f-idle').checked,
      anon: $('f-anon').checked,
      cpu: $('f-cpu').checked,
      auto_report: $('f-autorep').checked,
    }));
    setToast('Training started.');
  } catch (e) { setToast('Error: ' + e.message); }
};

$('btn-bench').onclick = async () => {
  try {
    setToast('Running local GPU benchmark …');
    render(await req('/api/start', {
      mode: 'benchmark',
      precision: $('f-prec').value,
      cpu: $('f-cpu').checked,
      steps: 4,
    }));
  } catch (e) { setToast('Error: ' + e.message); }
};

$('btn-drain').onclick = async () => {
  try {
    const draining = $('btn-drain').dataset.draining === '1';
    render(await req(draining ? '/api/cancel-drain' : '/api/drain', {}));
    setToast(draining ? 'Stop-After-Round cancelled.' : 'Will stop cleanly after current round.');
  } catch (e) { setToast('Error: ' + e.message); }
};

$('btn-stop').onclick = async () => {
  try {
    setToast('Stopping cleanly …');
    render(await req('/api/stop', {}));
    setToast('Stopped.');
  } catch (e) { setToast('Error: ' + e.message); }
};

$('btn-login').onclick = async () => {
  try {
    setToast('Signing in …');
    render(await req('/api/login', {
      coordinator: $('f-coord').value.trim(),
      provider: $('l-prov').value,
      token: $('l-tok').value,
    }));
    $('l-tok').value = '';
    $('f-anon').checked = false;
    setToast('Signed in successfully!');
  } catch (e) { setToast('Login error: ' + e.message); }
};

$('f-autorep').onchange = async () => {
  try {
    render(await req('/api/prefs', { auto_crash_reports: $('f-autorep').checked }));
    setToast($('f-autorep').checked ? 'Opt-in enabled: anonymous crash reports will auto-submit.' : 'Auto crash reports disabled.');
  } catch (e) { setToast('Prefs error: ' + e.message); }
};

function openReportModal(kind, summary) {
  $('rep-kind').value = kind || 'bug';
  $('rep-summary').value = summary || '';
  $('rep-desc').value = '';
  $('rep-msg').textContent = '';
  $('rep-dlg').showModal();
}

$('btn-report-open').onclick = () => openReportModal('bug', '');
$('btn-crash-send').onclick = () => openReportModal('crash', $('crash-summary').textContent || 'Worker crash');
$('btn-crash-dismiss').onclick = async () => {
  try { render(await req('/api/dismiss-crash', {})); } catch {}
};
$('rep-close').onclick = () => $('rep-dlg').close();

$('rep-submit').onclick = async () => {
  try {
    $('rep-msg').textContent = 'Sending scrubbed report …';
    const res = await req('/api/report', {
      coordinator: $('f-coord').value.trim(),
      kind: $('rep-kind').value,
      summary: $('rep-summary').value.trim(),
      description: $('rep-desc').value.trim(),
    });
    if (res.status) render(res.status);
    $('rep-msg').textContent = `Submitted! Report ID: ${res.report?.report_id || 'ok'}. Thank you!`;
    setTimeout(() => $('rep-dlg').close(), 1200);
  } catch (e) { $('rep-msg').textContent = 'Error: ' + e.message; }
};

$('rep-gh').onclick = async () => {
  try {
    const res = await req('/api/report', {
      coordinator: $('f-coord').value.trim(),
      kind: $('rep-kind').value,
      summary: $('rep-summary').value.trim(),
      description: $('rep-desc').value.trim(),
      github_only: true,
    });
    if (res.github_url) window.open(res.github_url, '_blank', 'noopener');
  } catch (e) { $('rep-msg').textContent = 'Error: ' + e.message; }
};

poll();
setInterval(poll, 2000);
</script>
</body>
</html>
"""


def run_ui_server(
    coordinator: str = "http://127.0.0.1:8780",
    host: str = "127.0.0.1",
    port: int = 7860,
    open_browser: bool = True,
) -> int:
    ctrl = NodeUIController(default_coordinator=coordinator)

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = urllib.parse.urlsplit(self.path).path
            if path in ("/", "/index.html"):
                raw = UI_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if path == "/api/status":
                self._send_json(200, ctrl.status())
                return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            path = urllib.parse.urlsplit(self.path).path
            length = int(self.headers.get("Content-Length") or 0)
            body = {}
            if length > 0:
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                except Exception:
                    self._send_json(400, {"error": "Invalid JSON"})
                    return
            try:
                if path == "/api/start":
                    self._send_json(200, ctrl.start(body))
                elif path == "/api/drain":
                    self._send_json(200, ctrl.stop_after_round())
                elif path == "/api/cancel-drain":
                    self._send_json(200, ctrl.cancel_drain())
                elif path == "/api/stop":
                    self._send_json(200, ctrl.stop_now())
                elif path == "/api/login":
                    self._send_json(200, ctrl.login(body.get("coordinator", ""), body.get("provider", "github"), body.get("token", "")))
                elif path == "/api/prefs":
                    self._send_json(200, ctrl.set_prefs(body))
                elif path == "/api/dismiss-crash":
                    self._send_json(200, ctrl.dismiss_crash())
                elif path == "/api/report":
                    self._send_json(200, ctrl.send_report(body))
                else:
                    self._send_json(404, {"error": "Not found"})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})

    class ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    srv = ThreadedServer((host, port), Handler)
    url = f"http://{host}:{port}"
    print(f"[SENECA UI] Running at {url} (Ctrl+C to stop)", flush=True)
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[SENECA UI] Shutting down ...", flush=True)
        ctrl.stop_now()
    finally:
        srv.server_close()
    return 0
