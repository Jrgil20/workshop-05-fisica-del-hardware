#!/usr/bin/env python3
"""EXP-05 preflight: host/RAM/GPU/port/llama.cpp/GGUF validation -> env_snapshot.json.

Usage:
  python src/00_preflight.py
  python src/00_preflight.py --config config/matrix.json --out artifacts/env_snapshot.json
  python src/00_preflight.py --dry-run --out results/dry_run/preflight_local.json

Documented Spark deviations handled:
  * llama-bench/llama-cli may be absent (only llama-server/llama-quantize built);
    absence is recorded, not treated as a crash.
  * The 4th GGUF (~394 MB) is validated statically (GGUF header/metadata/tensor
    extent) and optionally via quick llama-server start/health dry-load; if
    truncated/invalid it is recorded as model_unavailable.
  * Local dry-run with absent model paths/llama.cpp produces a clear report
    without crashing and exits 0; a real run aborts (exit 1) on failed gates.
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from exp05_metrics import read_json, resolve_path, write_json
from exp05_runner import (
    PROJECT_ROOT,
    check_memory_headroom,
    get_server_bin,
    load_config,
)
from exp05_server import (
    LlamaServer,
    binary_report,
    build_server_command,
    find_llama_binaries,
    is_port_free,
    validate_host_port,
)
from exp05_telemetry import (
    query_nvidia_smi,
    query_nvidia_smi_name,
    read_meminfo_gib,
    utc_now_iso,
)
from exp05_gguf import model_static_availability


def _run_capture(cmd: list[str], timeout: float = 5.0) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
        return {
            "cmd": cmd,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except (FileNotFoundError, PermissionError, subprocess.TimeoutExpired, OSError) as exc:
        return {"cmd": cmd, "returncode": None, "error": str(exc), "stdout": "", "stderr": ""}


def _cpu_model() -> str | None:
    path = Path("/proc/cpuinfo")
    if path.is_file():
        try:
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.lower().startswith("model name") and ":" in line:
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or None


def _git_info(project_root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if shutil.which("git") is None:
        return {"available": False}
    r = _run_capture(["git", "-C", str(project_root), "rev-parse", "HEAD"], timeout=5)
    out["head"] = r.get("stdout") or None
    out["returncode"] = r.get("returncode")
    r2 = _run_capture(["git", "-C", str(project_root), "rev-parse", "--abbrev-ref", "HEAD"], timeout=5)
    out["branch"] = r2.get("stdout") or None
    r3 = _run_capture(["git", "-C", str(project_root), "status", "--porcelain"], timeout=5)
    status = r3.get("stdout") or ""
    out["dirty"] = bool(status.strip())
    out["available"] = bool(out.get("head"))
    return out


def _llama_git_info() -> dict[str, Any]:
    llama_dir = Path("~/llama.cpp").expanduser()
    if not llama_dir.is_dir() or shutil.which("git") is None:
        return {"available": False, "path": str(llama_dir)}
    r = _run_capture(["git", "-C", str(llama_dir), "rev-parse", "HEAD"], timeout=5)
    r2 = _run_capture(["git", "-C", str(llama_dir), "log", "-1", "--format=%s"], timeout=5)
    return {
        "available": bool(r.get("stdout")),
        "path": str(llama_dir),
        "head": r.get("stdout") or None,
        "subject": r2.get("stdout") or None,
    }


def _nvidia_compute_apps() -> list[dict[str, Any]] | None:
    if shutil.which("nvidia-smi") is None:
        return None
    r = _run_capture(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
         "--format=csv,noheader,nounits"],
        timeout=3,
    )
    if r.get("returncode") != 0:
        return None
    apps = []
    for line in (r.get("stdout") or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            mem_mib = float(parts[2])
        except ValueError:
            mem_mib = None
        apps.append({
            "pid": parts[0],
            "process_name": parts[1],
            "used_memory_mib": mem_mib,
        })
    return apps


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EXP-05 preflight validation")
    p.add_argument("--config", default=str(PROJECT_ROOT / "config" / "matrix.json"))
    p.add_argument("--out", default=None, help="Output env_snapshot.json path")
    p.add_argument("--artifacts-dir", default=None)
    p.add_argument("--llama-bin-dir", default=None, help="Override llama.cpp build/bin directory")
    p.add_argument("--dry-run", action="store_true",
                   help="Write report and exit 0 even if gates fail (no model loads)")
    p.add_argument("--skip-load-check", action="store_true",
                   help="Skip quick llama-server load/health check for statically valid models")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config_path = resolve_path(args.config, PROJECT_ROOT)
    config = load_config(config_path)
    artifacts_dir = resolve_path(
        args.artifacts_dir or config.get("paths", {}).get("artifacts_dir", "artifacts"),
        PROJECT_ROOT,
    )
    out_path = Path(args.out).expanduser() if args.out else artifacts_dir / "env_snapshot.json"
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path

    generated_at = utc_now_iso()
    errors: list[str] = []
    warnings: list[str] = []
    deviations: list[dict[str, Any]] = list(config.get("deviations", []))

    # ---- Host / hardware -------------------------------------------------------
    meminfo = read_meminfo_gib()
    hw_cfg = config.get("hardware", {})
    min_mem = float(hw_cfg.get("min_mem_available_gib", 45.0))
    mem_available = meminfo.get("mem_available_gib")
    if mem_available is None:
        mem_ok = True
        warnings.append("MemAvailable unavailable (non-/proc system); RAM gate skipped")
    else:
        mem_ok = bool(mem_available >= min_mem)
        if not mem_ok:
            errors.append(
                f"MemAvailable {mem_available:.2f} GiB < required {min_mem:.2f} GiB"
            )

    nvidia_info = query_nvidia_smi_name()
    gpu_sample = query_nvidia_smi()
    gpu_util = None
    if gpu_sample is not None:
        gpu_util = gpu_sample.get("gpu_util_pct")
    threshold = float(hw_cfg.get("contention_threshold_pct", 10.0))
    preflight_contended = bool(gpu_util is not None and float(gpu_util) >= threshold)
    if preflight_contended:
        warnings.append(
            f"External GPU utilization at preflight is {gpu_util:.1f}% >= {threshold:.1f}% "
            "(runs would be marked contended=true)"
        )
    if nvidia_info is None:
        warnings.append("nvidia-smi unavailable; GPU metrics/contention attribution disabled")

    # ---- Ports -----------------------------------------------------------------
    port_cfg = config.get("ports", {})
    host = str(port_cfg.get("server_host", "127.0.0.1"))
    port = int(port_cfg.get("server_port", 8105))
    try:
        validate_host_port(host, port, config)
        port_validation_ok = True
    except ValueError as exc:
        port_validation_ok = False
        errors.append(str(exc))
    port_free = is_port_free(host, port)
    if not port_free:
        errors.append(f"port {host}:{port} is already in use")
    if not port_validation_ok:
        port_free = False

    # ---- llama.cpp binaries ----------------------------------------------------
    binaries = find_llama_binaries(config, PROJECT_ROOT)
    if args.llama_bin_dir:
        override = resolve_path(args.llama_bin_dir, PROJECT_ROOT)
        binaries = {
            "bin_dir": override,
            "llama_server": override / "llama-server",
            "llama_bench": override / "llama-bench",
            "llama_cli": override / "llama-cli",
            "llama_quantize": override / "llama-quantize",
        }
    bin_report = {k: binary_report(v) for k, v in binaries.items() if k != "bin_dir"}
    server_bin = binaries["llama_server"]
    server_present = bool(bin_report["llama_server"]["exists"] and bin_report["llama_server"]["executable"])
    if not server_present:
        errors.append(f"llama-server missing or not executable: {server_bin}")
    bench_present = bool(bin_report["llama_bench"]["exists"] and bin_report["llama_bench"]["executable"])
    if not bench_present:
        deviations.append({
            "id": "DEVIATION_LLAMA_BENCH_ABSENT",
            "fact": f"llama-bench not found/executable at {binaries['llama_bench']}",
            "handling": "Suite A/B measurements use llama-server /completion timings (server primary path); llama-bench JSON parser remains available if binary appears.",
        })
    versions: dict[str, Any] = {}
    if server_present:
        versions["llama_server_version"] = _run_capture([str(server_bin), "--version"], timeout=8)
    if bench_present:
        versions["llama_bench_version"] = _run_capture([str(binaries["llama_bench"]), "--version"], timeout=8)
    cuda_libs = sorted(
        p.name for p in binaries["bin_dir"].glob("*ggml*cuda*")
    ) if binaries["bin_dir"].is_dir() else []
    cuda_lib_present = bool(cuda_libs) or (
        binaries["bin_dir"].is_dir() and (binaries["bin_dir"] / "libggml-cuda.so").exists()
    )
    if server_present and not cuda_lib_present:
        warnings.append("libggml-cuda.so not detected in llama.cpp bin directory")

    # ---- Models ----------------------------------------------------------------
    min_model_bytes = int(hw_cfg.get("min_model_bytes", 100_000_000))
    load_check_enabled = bool(
        (not args.skip_load_check) and (not args.dry_run) and server_present and port_free
    )
    server_logs_dir = artifacts_dir / "server_logs"
    if load_check_enabled or not args.dry_run:
        server_logs_dir.mkdir(parents=True, exist_ok=True)
    model_reports: list[dict[str, Any]] = []
    loaded_ok = 0
    for model_cfg in config.get("models", []):
        model_path = resolve_path(model_cfg["path"], PROJECT_ROOT)
        info = model_static_availability(model_path, min_bytes=min_model_bytes)
        weights = info.get("weights") or {}
        status = "available" if info.get("available_static") else "model_unavailable"
        unavailable_reason = info.get("unavailable_reason")
        load_check: dict[str, Any] = {
            "performed": False,
            "ok": None,
            "reason": "skipped",
        }
        if status == "model_unavailable":
            # Clear explicit deviation record for truncated/suspect files.
            deviations.append({
                "id": f"MODEL_UNAVAILABLE_{model_cfg['id']}",
                "fact": f"{model_cfg['id']} ({model_path}) is unavailable: {unavailable_reason}",
                "handling": "Recorded as model_unavailable; runners skip this model and continue with remaining models.",
            })
        elif load_check_enabled:
            started = time.monotonic()
            server = LlamaServer(
                server_bin=server_bin,
                model_path=model_path,
                config=config,
                context_tokens=0,
                kv_precision="FP16",
                port=port,
                host=host,
                log_path=server_logs_dir / f"preflight_load_{model_cfg['id']}.log",
                context_override=512,
                startup_timeout=float(config.get("server", {}).get("load_check_timeout_s", 180)),
            )
            try:
                server.start()
                log_info = server.log_info()
                load_check = {
                    "performed": True,
                    "ok": True,
                    "elapsed_s": round(time.monotonic() - started, 3),
                    "context_override": 512,
                    "gpu_layers_offloaded_pct": log_info.get("gpu_layers_offloaded_pct"),
                    "server_context_tokens": log_info.get("server_context_tokens"),
                    "reason": None,
                }
            except Exception as exc:
                load_check = {
                    "performed": True,
                    "ok": False,
                    "elapsed_s": round(time.monotonic() - started, 3),
                    "reason": str(exc),
                }
                status = "model_unavailable"
                unavailable_reason = f"load_check_failed: {exc}"
                errors.append(f"load check failed for {model_cfg['id']}: {exc}")
            finally:
                stop_result = server.stop()
                load_check["stop_result"] = stop_result
        else:
            skipped_reason = "dry_run" if args.dry_run else (
                "skip_load_check_flag" if args.skip_load_check else (
                    "llama_server_missing" if not server_present else "port_not_free"
                )
            )
            load_check = {"performed": False, "ok": None, "reason": skipped_reason}
        if status == "available":
            loaded_ok += 1
        model_reports.append({
            "id": model_cfg.get("id"),
            "label": model_cfg.get("label"),
            "slot": model_cfg.get("slot"),
            "requested_architecture": model_cfg.get("architecture"),
            "quant": model_cfg.get("quant"),
            "path": str(model_path),
            "exists": info.get("exists"),
            "size_bytes": info.get("size_bytes"),
            "status": status,
            "available_static": bool(info.get("available_static")),
            "unavailable_reason": unavailable_reason,
            "reason": unavailable_reason,
            "architecture": info.get("architecture"),
            "model_name": info.get("model_name"),
            "expert_count": info.get("expert_count"),
            "expert_used_count": info.get("expert_used_count"),
            "parameter_count": info.get("parameter_count"),
            "total_gb": weights.get("total_gb"),
            "active_gb": weights.get("active_gb"),
            "weights": weights,
            "estimated_total_gb": model_cfg.get("estimated_total_gb"),
            "estimated_active_gb": model_cfg.get("estimated_active_gb"),
            "estimated_peak_unified_gb": model_cfg.get("estimated_peak_unified_gb"),
            "gguf": {
                "valid_header": info.get("valid_header"),
                "metadata_complete": info.get("metadata_complete"),
                "tensors_complete": info.get("tensors_complete"),
                "header_error": info.get("header_error"),
                "version": info.get("version"),
                "tensor_count": info.get("tensor_count"),
                "tensor_count_read": info.get("tensor_count_read"),
                "required_file_size": info.get("required_file_size"),
                "data_start": info.get("data_start"),
                "truncated": info.get("truncated"),
                "truncation_detail": info.get("truncation_detail"),
                "static_valid": info.get("static_valid"),
                "status": info.get("status"),
                "reason": info.get("reason"),
                "weights": weights,
            },
            "load_check": load_check,
        })

    if loaded_ok == 0:
        errors.append("no configured model is available (all missing or invalid)")
    elif loaded_ok < len(model_reports):
        warnings.append(
            f"{len(model_reports) - loaded_ok} of {len(model_reports)} models unavailable; "
            "remaining models will be benchmarked honestly with skipped entries recorded"
        )

    # ---- Headroom guard detail for models -------------------------------------
    for model_cfg in config.get("models", []):
        pass  # per-model headroom evaluated in runner before each launch

    would_abort = bool(errors) or not port_free or not server_present or not mem_ok or loaded_ok == 0

    env_snapshot = {
        "experiment": config.get("experiment", "EXP-05"),
        "generated_at_utc": generated_at,
        "dry_run": bool(args.dry_run),
        "would_abort": bool(would_abort),
        "abort_reasons": list(errors),
        "checks": {
            "mem_available_gib": mem_available,
            "mem_total_gib": meminfo.get("mem_total_gib"),
            "min_mem_available_gib": min_mem,
            "mem_ok": bool(mem_ok),
            "safe_peak_ceiling_gib": hw_cfg.get("safe_peak_ceiling_gib", 60.0),
            "port": port,
            "host": host,
            "port_free": bool(port_free),
            "port_validation_ok": bool(port_validation_ok),
            "llama_server_present": server_present,
            "llama_bench_present": bench_present,
            "llama_bench_deviation": (
                "present" if bench_present else "absent_on_spark_server_primary_path"
            ),
            "llama_cli_present": bool(bin_report["llama_cli"]["exists"]),
            "llama_quantize_present": bool(bin_report["llama_quantize"]["exists"]),
            "cuda_lib_present": cuda_lib_present,
            "models_total": len(model_reports),
            "models_available": [m["id"] for m in model_reports if m["status"] == "available"],
            "models_unavailable": [m["id"] for m in model_reports if m["status"] != "available"],
            "gpu_util_pct_preflight": gpu_util,
            "preflight_contended": preflight_contended,
            "contention_threshold_pct": threshold,
            "load_check_enabled": load_check_enabled,
            "min_model_bytes": min_model_bytes,
        },
        "hardware": {
            "platform": platform.platform(),
            "system": platform.system(),
            "machine": platform.machine(),
            "processor": _cpu_model(),
            "cpu_count": os.cpu_count(),
            "python_version": platform.python_version(),
            "mem_total_gib": meminfo.get("mem_total_gib"),
            "mem_available_gib": mem_available,
            "mem_used_gib": meminfo.get("mem_used_gib"),
            "gpu": nvidia_info,
            "gpu_sample": gpu_sample,
            "nvidia_compute_apps": _nvidia_compute_apps(),
            "target_gpu": hw_cfg.get("gpu"),
            "nominal_bandwidth_gbs": hw_cfg.get("nominal_bandwidth_gbs", 273.0),
        },
        "llama_cpp": {
            "bin_dir": str(binaries["bin_dir"]),
            "binaries": bin_report,
            "cuda_libs": cuda_libs,
            "cuda_lib_present": cuda_lib_present,
            "versions": versions,
            "git": _llama_git_info(),
        },
        "git": _git_info(PROJECT_ROOT),
        "software": {
            "python_executable": sys.executable,
            "python_version": platform.python_version(),
            "config_path": str(config_path),
        },
        "models": model_reports,
        "deviations": deviations,
        "warnings": warnings,
        "errors": errors,
        "summary": {
            "models_available": [m["id"] for m in model_reports if m["status"] == "available"],
            "models_unavailable": [
                {"id": m["id"], "reason": m["unavailable_reason"]}
                for m in model_reports if m["status"] != "available"
            ],
            "benchmark_plan": [
                {
                    "model_id": m["id"],
                    "status": m["status"],
                    "active_gb": m["active_gb"],
                    "total_gb": m["total_gb"],
                    "reason": m["unavailable_reason"],
                }
                for m in model_reports
            ],
        },
    }
    write_json(out_path, env_snapshot)

    print(f"Preflight report written: {out_path}")
    print(f"  mem_ok={mem_ok} (available={mem_available} GiB, required>={min_mem} GiB)")
    print(f"  port={host}:{port} free={port_free}")
    print(f"  llama-server={server_present} llama-bench={bench_present}")
    print(f"  models_available={env_snapshot['checks']['models_available']}")
    print(f"  models_unavailable={[m['id'] for m in model_reports if m['status'] != 'available']}")
    print(f"  would_abort={would_abort} dry_run={bool(args.dry_run)}")
    if args.dry_run:
        return 0
    return 1 if would_abort else 0


if __name__ == "__main__":
    raise SystemExit(main())
