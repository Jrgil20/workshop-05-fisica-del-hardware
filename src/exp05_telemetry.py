"""1 Hz host/GPU telemetry sampler shared by EXP-05 scripts.

CSV schema (core, per spark-implementation-plan.md):
  ts_iso, run_id, mem_available_gib, mem_used_gib, proc_rss_gib,
  gpu_util_pct, gpu_mem_used_mib, gpu_power_w
Documented Spark deviation: appended external_gpu_util_pct column because
EXP-05 must log external tenant GPU utilization and flag contention >= 10%.
"""
from __future__ import annotations

import csv
import io
import math
import os
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from exp05_metrics import (
    CONTENTION_THRESHOLD_PCT,
    TELEMETRY_COLUMNS,
    classify_contention,
)

try:  # psutil is a pinned dependency; /proc fallback keeps unit tests robust.
    import psutil  # type: ignore
except Exception:  # pragma: no cover
    psutil = None


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def read_meminfo_gib() -> dict[str, float | None]:
    """Read /proc/meminfo and return binary GiB values (Linux)."""
    path = Path("/proc/meminfo")
    if not path.is_file():
        return {"mem_total_gib": None, "mem_available_gib": None, "mem_used_gib": None}
    info: dict[str, int] = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if ":" not in line:
                continue
            key, rest = line.split(":", 1)
            parts = rest.strip().split()
            if parts:
                try:
                    info[key.strip()] = int(parts[0])  # kB
                except ValueError:
                    pass
    except OSError:
        return {"mem_total_gib": None, "mem_available_gib": None, "mem_used_gib": None}
    to_gib = 1.0 / (1024.0 * 1024.0)  # kB -> GiB
    total = info.get("MemTotal")
    available = info.get("MemAvailable", info.get("MemFree"))
    used = None
    if total is not None and available is not None:
        used = total - available
    return {
        "mem_total_gib": total * to_gib if total is not None else None,
        "mem_available_gib": available * to_gib if available is not None else None,
        "mem_used_gib": used * to_gib if used is not None else None,
    }


def get_process_rss_bytes(pid: int | None) -> int | None:
    if not pid:
        return None
    if psutil is not None:
        try:
            return int(psutil.Process(int(pid)).memory_info().rss)
        except Exception:
            return None
    # /proc fallback
    statm = Path(f"/proc/{int(pid)}/statm")
    try:
        fields = statm.read_text().split()
        if len(fields) >= 2:
            return int(fields[1]) * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        return None
    return None


def get_process_rss_gb(pid: int | None) -> float | None:
    b = get_process_rss_bytes(pid)
    return b / 1e9 if b is not None else None


def _run_short(cmd: list[str], timeout: float = 2.0) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (FileNotFoundError, PermissionError, subprocess.TimeoutExpired, OSError):
        return None


def query_nvidia_smi(timeout: float = 2.0) -> dict[str, float | None] | None:
    """Query device-level GPU util/mem/power via nvidia-smi CSV. None if unavailable."""
    if shutil.which("nvidia-smi") is None:
        return None
    cmd = [
        "nvidia-smi",
        "--query-gpu=utilization.gpu,memory.used,power.draw",
        "--format=csv,noheader,nounits",
    ]
    proc = _run_short(cmd, timeout=timeout)
    if proc is None or proc.returncode != 0 or not proc.stdout.strip():
        return None
    first = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in first.split(",")]
    if len(parts) < 3:
        return None
    try:
        util = float(parts[0])
        mem = float(parts[1])
        power = float(parts[2])
    except ValueError:
        # e.g. "[N/A]" fields
        def _f(v: str) -> float | None:
            try:
                return float(v)
            except ValueError:
                return None
        util, mem, power = _f(parts[0]), _f(parts[1]), _f(parts[2])
    return {"gpu_util_pct": util, "gpu_mem_used_mib": mem, "gpu_power_w": power}


def query_nvidia_smi_name(timeout: float = 2.0) -> dict[str, Any] | None:
    if shutil.which("nvidia-smi") is None:
        return None
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total,utilization.gpu,memory.used,power.draw",
        "--format=csv,noheader,nounits",
    ]
    proc = _run_short(cmd, timeout=timeout)
    if proc is None or proc.returncode != 0 or not proc.stdout.strip():
        return None
    parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
    keys = ["name", "driver_version", "memory_total_mib", "gpu_util_pct",
            "memory_used_mib", "power_draw_w"]
    out: dict[str, Any] = {}
    for i, key in enumerate(keys):
        val = parts[i] if i < len(parts) else None
        if key == "name" or key == "driver_version":
            out[key] = val
        else:
            try:
                out[key] = float(val) if val not in (None, "[N/A]", "") else None
            except ValueError:
                out[key] = None
    return out


def parse_pmon_external_util(text: str, own_pids: set[int] | None = None) -> float | None:
    """Parse `nvidia-smi pmon` output and sum SM% of processes not owned by us.

    Returns None if no parseable data lines were found.
    """
    own = {str(int(p)) for p in (own_pids or set())}
    saw_data = False
    total = 0.0
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if len(parts) < 4:
            continue
        # Columns: gpu, pid, type, sm, mem, ...
        pid = parts[1]
        sm_raw = parts[3]
        saw_data = True
        if pid == "-":
            continue
        if pid in own:
            continue
        try:
            sm = float(sm_raw)
        except ValueError:
            continue
        total += sm
    if not saw_data:
        return None
    return max(0.0, min(100.0, total))


def query_nvidia_pmon_external(own_pids: set[int] | None = None,
                               timeout: float = 2.0) -> float | None:
    if shutil.which("nvidia-smi") is None:
        return None
    # Default pmon columns include gpu, pid, type, sm%, mem% (widest compatibility).
    cmd = ["nvidia-smi", "pmon", "-c", "1"]
    proc = _run_short(cmd, timeout=timeout)
    if proc is None or proc.returncode != 0:
        return None
    return parse_pmon_external_util(proc.stdout, own_pids)


def sample_external_gpu_baseline(samples: int = 3, interval: float = 0.2) -> dict[str, Any]:
    """Sample external GPU utilization when our own server is not running.

    Device utilization at idle is attributed to external tenants.
    """
    vals: list[float] = []
    for i in range(max(1, int(samples))):
        q = query_nvidia_smi()
        if q is None:
            break
        val = q.get("gpu_util_pct")
        if val is not None and math.isfinite(val):
            vals.append(float(val))
        if i < samples - 1:
            time.sleep(max(0.0, float(interval)))
    return classify_contention(vals, CONTENTION_THRESHOLD_PCT)


def _fmt_num(value: Any, digits: int = 6) -> str:
    if value is None:
        return ""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return ""
    if math.isnan(num) or math.isinf(num):
        return ""
    return f"{num:.{digits}f}"


class TelemetrySampler:
    """Background 1 Hz sampler writing telemetry CSV rows.

    Can be used as a context manager. Safe to call without nvidia-smi/psutil
    (fields become blank/NaN). CSV append mode shares one file across runs.
    """

    def __init__(
        self,
        csv_path: str | os.PathLike[str],
        interval: float = 1.0,
        run_id: str = "idle",
        our_pids: set[int] | None = None,
        own_active_fn: Callable[[], bool] | None = None,
        query_gpu: bool = True,
        nvidia_smi_fn: Callable[[], dict[str, Any] | None] | None = None,
        pmon_fn: Callable[[set[int]], float | None] | None = None,
    ):
        self.csv_path = Path(csv_path)
        self.interval = max(0.02, float(interval))
        self._run_id = run_id
        self._our_pids: set[int] = set(our_pids or set())
        self._own_active_fn = own_active_fn
        self._query_gpu = bool(query_gpu)
        self._nvidia_smi_fn = nvidia_smi_fn or query_nvidia_smi
        self._pmon_fn = pmon_fn or query_nvidia_pmon_external
        self._pmon_enabled = bool(query_gpu)
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._fh = None
        self._writer = None
        self._started = False
        self._stopped = False
        self._external_history: list[tuple[str, float | None]] = []
        self._row_count = 0

    # ---- configuration updates -------------------------------------------------
    def set_run_id(self, run_id: str) -> None:
        with self._lock:
            self._run_id = str(run_id)

    def set_our_pids(self, pids: set[int] | list[int] | None) -> None:
        with self._lock:
            self._our_pids = {int(p) for p in (pids or []) if p}

    def set_own_active_fn(self, fn: Callable[[], bool] | None) -> None:
        with self._lock:
            self._own_active_fn = fn

    @property
    def row_count(self) -> int:
        with self._lock:
            return self._row_count

    # ---- lifecycle -------------------------------------------------------------
    def _open_csv(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        exists = self.csv_path.is_file() and self.csv_path.stat().st_size > 0
        self._fh = self.csv_path.open("a", encoding="utf-8", newline="")
        self._writer = csv.writer(self._fh)
        if not exists:
            self._writer.writerow(TELEMETRY_COLUMNS)
            self._fh.flush()

    def start(self) -> "TelemetrySampler":
        with self._lock:
            if self._started:
                return self
            self._open_csv()
            self._started = True
            self._stopped = False
            self._stop_event.clear()
        self.sample_once()
        self._thread = threading.Thread(target=self._loop, name="exp05-telemetry", daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        while not self._stop_event.wait(self.interval):
            try:
                self.sample_once()
            except Exception:
                # Telemetry must never crash the benchmark.
                continue

    def stop(self) -> None:
        with self._lock:
            if not self._started or self._stopped:
                return
            self._stopped = True
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self.interval * 2 + 1.0))
        try:
            self.sample_once()
        except Exception:
            pass
        with self._lock:
            if self._fh is not None:
                try:
                    self._fh.flush()
                    self._fh.close()
                except Exception:
                    pass
                self._fh = None
                self._writer = None

    def __enter__(self) -> "TelemetrySampler":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    # ---- sampling --------------------------------------------------------------
    def _current_run_id(self) -> str:
        with self._lock:
            return self._run_id

    def _current_own_pids(self) -> set[int]:
        with self._lock:
            return set(self._our_pids)

    def _compute_external_util(self, gpu_info: dict[str, Any] | None) -> float | None:
        if gpu_info is None:
            return None
        with self._lock:
            own_pids = set(self._our_pids)
            own_active_fn = self._own_active_fn
            pmon_enabled = self._pmon_enabled
        if pmon_enabled:
            ext = self._pmon_fn(own_pids)
            if ext is not None:
                return float(ext)
            # If pmon fails, disable pmon for subsequent samples (avoid overhead).
            with self._lock:
                self._pmon_enabled = False
        device_util = gpu_info.get("gpu_util_pct")
        if device_util is None:
            return None
        if own_active_fn is not None:
            try:
                active = bool(own_active_fn())
            except Exception:
                active = True
            return None if active else float(device_util)
        if own_pids:
            # Own server exists but no active-state oracle: cannot attribute device util.
            return None
        return float(device_util)

    def sample_once(self) -> dict[str, Any]:
        ts = utc_now_iso()
        mem = read_meminfo_gib()
        pids = self._current_own_pids()
        rss_bytes = 0
        rss_found = False
        for pid in pids:
            b = get_process_rss_bytes(pid)
            if b is not None:
                rss_bytes += b
                rss_found = True
        proc_rss_gib = (rss_bytes / (1024.0 ** 3)) if rss_found else None
        gpu_info = self._nvidia_smi_fn() if self._query_gpu else None
        external = self._compute_external_util(gpu_info) if gpu_info is not None else None
        run_id = self._current_run_id()
        row = {
            "ts_iso": ts,
            "run_id": run_id,
            "mem_available_gib": mem.get("mem_available_gib"),
            "mem_used_gib": mem.get("mem_used_gib"),
            "proc_rss_gib": proc_rss_gib,
            "gpu_util_pct": gpu_info.get("gpu_util_pct") if gpu_info else None,
            "gpu_mem_used_mib": gpu_info.get("gpu_mem_used_mib") if gpu_info else None,
            "gpu_power_w": gpu_info.get("gpu_power_w") if gpu_info else None,
            "external_gpu_util_pct": external,
        }
        with self._lock:
            self._external_history.append((run_id, external))
            if self._writer is not None:
                self._writer.writerow([
                    row["ts_iso"],
                    row["run_id"],
                    _fmt_num(row["mem_available_gib"], 4),
                    _fmt_num(row["mem_used_gib"], 4),
                    _fmt_num(row["proc_rss_gib"], 6),
                    _fmt_num(row["gpu_util_pct"], 3),
                    _fmt_num(row["gpu_mem_used_mib"], 2),
                    _fmt_num(row["gpu_power_w"], 2),
                    _fmt_num(row["external_gpu_util_pct"], 3),
                ])
                self._row_count += 1
                try:
                    self._fh.flush()
                except Exception:
                    pass
        return row

    def get_external_values(self, run_id: str | None = None) -> list[float]:
        with self._lock:
            vals = [
                v for rid, v in self._external_history
                if (run_id is None or rid == run_id)
                and v is not None and math.isfinite(float(v))
            ]
        return [float(v) for v in vals]

    def external_summary(
        self,
        run_id: str | None = None,
        baseline_values: list[float] | None = None,
        threshold_pct: float = CONTENTION_THRESHOLD_PCT,
    ) -> dict[str, Any]:
        vals = self.get_external_values(run_id)
        if baseline_values:
            vals.extend(float(v) for v in baseline_values if v is not None and math.isfinite(float(v)))
        return classify_contention(vals, threshold_pct)


class ExternalUtilTracker:
    """Simple synchronous device-util sampler for pre-run baseline."""

    def __init__(self, nvidia_smi_fn: Callable[[], dict[str, Any] | None] | None = None):
        self._fn = nvidia_smi_fn or query_nvidia_smi

    def sample(self, count: int = 3, interval: float = 0.2) -> list[float]:
        vals: list[float] = []
        for i in range(max(1, int(count))):
            q = self._fn()
            if q is None:
                break
            v = q.get("gpu_util_pct")
            if v is not None and math.isfinite(float(v)):
                vals.append(float(v))
            if i < count - 1:
                time.sleep(interval)
        return vals
