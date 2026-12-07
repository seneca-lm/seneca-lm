"""Cross-platform user idle detection (Windows, Linux, macOS) for `--idle-only` mode."""
from __future__ import annotations

import ctypes
import platform
import re
import subprocess


def get_system_idle_seconds() -> float:
    """Returns seconds since last mouse/keyboard input on Windows, Linux, or macOS."""
    sys_name = platform.system().lower()
    if sys_name == "windows":
        try:
            class LASTINPUTINFO(ctypes.Structure):
                _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]

            lii = LASTINPUTINFO()
            lii.cbSize = ctypes.sizeof(LASTINPUTINFO)
            if ctypes.windll.user32.GetLastInputInfo(ctypes.byref(lii)):
                tick = ctypes.windll.kernel32.GetTickCount()
                elapsed_ms = (tick - lii.dwTime) & 0xFFFFFFFF
                return elapsed_ms / 1000.0
        except Exception:
            return 0.0
    elif sys_name == "darwin":
        try:
            proc = subprocess.run(
                ["ioreg", "-c", "IOHIDSystem"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if proc.returncode == 0:
                m = re.search(r'"HIDIdleTime"\s*=\s*(\d+)', proc.stdout)
                if m:
                    return int(m.group(1)) / 1e9
        except Exception:
            return 0.0
    elif sys_name == "linux":
        try:
            proc = subprocess.run(["xprintidle"], capture_output=True, text=True, timeout=1.0, check=False)
            if proc.returncode == 0 and proc.stdout.strip().isdigit():
                return int(proc.stdout.strip()) / 1000.0
        except Exception:
            return 0.0
    return 0.0


def is_machine_idle(min_idle_seconds: float = 300.0) -> bool:
    return get_system_idle_seconds() >= min_idle_seconds
