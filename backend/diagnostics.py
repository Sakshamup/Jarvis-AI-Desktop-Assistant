"""Lightweight, bounded in-memory diagnostics and system resource helpers (read-only)."""

from collections import deque
import re
import threading
import time

START_TIME = time.time()
_LOCK = threading.Lock()
_EVENTS: deque[dict] = deque(maxlen=40)
_SECRET_RE = re.compile(r"(gsk_[A-Za-z0-9_-]+|Bearer\s+[A-Za-z0-9._-]+)", re.I)

try:
    import psutil
    psutil.cpu_percent(interval=None)  # prime non-blocking delta
except Exception:
    psutil = None


def _sanitize(text: str) -> str:
    cleaned = _SECRET_RE.sub("[REDACTED]", str(text or ""))
    cleaned = " ".join(cleaned.splitlines()).strip()
    return cleaned[:160]


def record_event(component: str, level: str, message: str) -> None:
    """Record a sanitized diagnostic event in a bounded in-memory ring buffer."""
    lvl = level if level in ("info", "warn", "error") else "info"
    entry = {
        "ts": time.strftime("%H:%M:%S"),
        "component": str(component)[:24],
        "level": lvl,
        "message": _sanitize(message),
    }
    with _LOCK:
        _EVENTS.appendleft(entry)


def get_events() -> list[dict]:
    """Return newest-first diagnostic events."""
    with _LOCK:
        return list(_EVENTS)


def uptime_seconds() -> int:
    return max(0, int(time.time() - START_TIME))


def get_resources() -> dict:
    """Read local CPU and memory metrics without heavy dependencies or blocking."""
    if psutil is None:
        return {
            "available": False,
            "cpu_percent": None,
            "ram_percent": None,
            "ram_used_gb": None,
            "ram_total_gb": None,
            "ram_available_gb": None,
            "process_rss_mb": None,
        }
    try:
        vm = psutil.virtual_memory()
        proc_rss = psutil.Process().memory_info().rss / (1024 ** 2)
        return {
            "available": True,
            "cpu_percent": round(float(psutil.cpu_percent(interval=None)), 1),
            "ram_percent": round(float(vm.percent), 1),
            "ram_used_gb": round((vm.total - vm.available) / (1024 ** 3), 2),
            "ram_total_gb": round(vm.total / (1024 ** 3), 2),
            "ram_available_gb": round(vm.available / (1024 ** 3), 2),
            "process_rss_mb": round(float(proc_rss), 1),
        }
    except Exception:
        return {
            "available": False,
            "cpu_percent": None,
            "ram_percent": None,
            "ram_used_gb": None,
            "ram_total_gb": None,
            "ram_available_gb": None,
            "process_rss_mb": None,
        }
