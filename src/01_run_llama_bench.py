#!/usr/bin/env python3
"""EXP-05 Suite A/B measurement runner.

Spark deviation (documented in config/matrix.json DEV-01): llama-bench is absent
from ~/llama.cpp/build/bin/ on the Spark, so the primary path measures Suite A
(4 models x 3 contexts, FP16 KV) and Suite B (32k context, Q8_0 KV) through
llama-server /completion non-streaming `timings`:
  - warm-up 100 prompt / 50 gen excluded (timed=false),
  - unique high-entropy prompt per repeat (n-gram overlap verified 0%),
  - --cache-reuse 0 --no-context-shift -np 1 -ngl 99 -fa 1 -c context+1280,
  - 100% GPU offload and per-slot context verified from stderr logs,
  - 1 Hz telemetry sidecar and contended flag if external GPU util >= 10%.

llama-bench JSON parsing is implemented; if the binary is present it can be used
with --backend llama-bench (or additionally with --also-llama-bench).

Usage (plan):
  python src/01_run_llama_bench.py --config config/matrix.json
Options:
  --artifacts-dir artifacts --suite A|B|all --models M1,M1b
  --backend auto|server|llama-bench --also-llama-bench
  --port 8105 --llama-bin-dir PATH --repeats N --append
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from exp05_metrics import (
    append_jsonl,
    format_context_tag,
    parse_llama_bench_json,
    resolve_path,
    write_json,
)
from exp05_prompts import PromptGenerator
from exp05_runner import (
    PROJECT_ROOT,
    artifacts_dir_from,
    get_bench_bin,
    get_server_bin,
    load_config,
    load_env_snapshot,
    make_cell_id,
    resolve_model_info,
    run_measurement_cell,
)
from exp05_server import (
    executable_exists,
    validate_host_port,
)
from exp05_telemetry import TelemetrySampler, utc_now_iso


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EXP-05 Suite A/B llama-server/llama-bench runner")
    p.add_argument("--config", default="config/matrix.json")
    p.add_argument("--artifacts-dir", default=None)
    p.add_argument("--backend", choices=["auto", "server", "llama-bench"], default="auto")
    p.add_argument("--also-llama-bench", action="store_true",
                   help="When server is primary, also run llama-bench sweeps if binary exists")
    p.add_argument("--suite", choices=["A", "B", "all"], default="all")
    p.add_argument("--models", default=None, help="Comma-separated model IDs (default: all)")
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--llama-bin-dir", default=None)
    p.add_argument("--repeats", type=int, default=None)
    p.add_argument("--append", action="store_true",
                   help="Append to existing artifacts instead of starting fresh")
    return p


def _prepare_artifact_files(artifacts_dir: Path, append: bool) -> None:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (artifacts_dir / "figures").mkdir(parents=True, exist_ok=True)
    (artifacts_dir / "server_logs").mkdir(parents=True, exist_ok=True)
    if not append:
        for name in ("raw_server_runs.jsonl", "raw_llama_bench.jsonl",
                     "server_lifecycle.jsonl", "telemetry_1hz.csv"):
            p = artifacts_dir / name
            if p.exists():
                p.unlink()


def _select_models(config: dict[str, Any], models_arg: str | None) -> list[dict[str, Any]]:
    models = config.get("models", [])
    if not models_arg:
        return list(models)
    wanted = {m.strip() for m in models_arg.split(",") if m.strip()}
    selected = [m for m in models if m.get("id") in wanted]
    missing = wanted - {m.get("id") for m in selected}
    if missing:
        raise SystemExit(f"Unknown model IDs requested: {sorted(missing)}")
    return selected


def _cell_plan(config: dict[str, Any], suite_choice: str) -> list[dict[str, Any]]:
    measurement = config.get("measurement", {})
    contexts = [int(c) for c in measurement.get("contexts", [1000, 8000, 32000])]
    kv_a = str(measurement.get("suite_a_kv_precision", "FP16"))
    kv_b = str(measurement.get("suite_b_kv_precision", "Q8_0"))
    ctx_b = int(measurement.get("suite_b_context", 32000))
    cells: list[dict[str, Any]] = []
    if suite_choice in ("A", "all"):
        for ctx in contexts:
            cells.append({"suite": "A", "context_tokens": ctx, "kv_precision": kv_a})
    if suite_choice in ("B", "all"):
        cells.append({"suite": "B", "context_tokens": ctx_b, "kv_precision": kv_b})
    return cells


def _run_server_backend(
    *,
    config: dict[str, Any],
    selected_models: list[dict[str, Any]],
    artifacts_dir: Path,
    server_bin: Path,
    port: int,
    suite_choice: str,
    repeats_override: int | None,
    env_snapshot: dict[str, Any] | None,
    append: bool,
) -> dict[str, Any]:
    raw_path = artifacts_dir / "raw_server_runs.jsonl"
    log_dir = artifacts_dir / "server_logs"
    prompts_cfg = config.get("prompts", {})
    generator = PromptGenerator(
        seed=int(config.get("seed", 42)),
        vocab_size=int(prompts_cfg.get("vocab_size", 4096)),
        word_length=int(prompts_cfg.get("word_length", 8)),
        alphabet=str(prompts_cfg.get("word_alphabet", "abcdefghijklmnopqrstuvwxyz")),
    )
    cells = _cell_plan(config, suite_choice)
    interval = float(config.get("measurement", {}).get("telemetry_interval_s", 1.0))
    sampler = TelemetrySampler(
        csv_path=artifacts_dir / "telemetry_1hz.csv",
        interval=interval,
        run_id="idle",
        query_gpu=True,
    )
    summary = {
        "backend": "llama-server",
        "models_available": [],
        "models_unavailable": [],
        "cells_ok": [],
        "cells_failed": [],
        "cells_skipped": [],
    }
    sampler.start()
    try:
        for model_cfg in selected_models:
            info = resolve_model_info(model_cfg, config, PROJECT_ROOT, env_snapshot)
            if not info["available"]:
                rec = {
                    "record_type": "model_unavailable",
                    "model_id": model_cfg["id"],
                    "label": model_cfg.get("label"),
                    "path": info["path"],
                    "status": "model_unavailable",
                    "reason": info.get("unavailable_reason") or "static validation failed",
                    "source": "static_validation",
                    "architecture": info.get("architecture"),
                    "size_bytes": info.get("size_bytes"),
                    "active_gb": info.get("active_gb"),
                    "total_gb": info.get("total_gb"),
                    "ts_iso": utc_now_iso(),
                }
                append_jsonl(raw_path, rec)
                summary["models_unavailable"].append({"id": model_cfg["id"], "reason": rec["reason"]})
                print(f"[skip] {model_cfg['id']}: model_unavailable ({rec['reason']})")
                continue
            summary["models_available"].append(model_cfg["id"])
            model_loaded_any = False
            model_unavailable_recorded = False
            for cell in cells:
                ctx = cell["context_tokens"]
                kv = cell["kv_precision"]
                suite = cell["suite"]
                cell_id = make_cell_id(model_cfg, ctx, kv, suite)
                result = run_measurement_cell(
                    config=config,
                    model_cfg=model_cfg,
                    model_info=info,
                    generator=generator,
                    suite=suite,
                    context_tokens=ctx,
                    kv_precision=kv,
                    artifacts_dir=artifacts_dir,
                    raw_jsonl_path=raw_path,
                    server_bin=server_bin,
                    port=port,
                    telemetry=sampler,
                    log_dir=log_dir,
                    repeats_override=repeats_override,
                )
                status = result.get("status")
                if status == "ok":
                    model_loaded_any = True
                    summary["cells_ok"].append(cell_id)
                    print(f"[ok] {model_cfg['id']} {cell_id}: {len(result.get('records', []))} repeats")
                elif status == "server_start_failed":
                    if not model_loaded_any:
                        rec = {
                            "record_type": "model_unavailable",
                            "model_id": model_cfg["id"],
                            "label": model_cfg.get("label"),
                            "path": info["path"],
                            "status": "model_unavailable",
                            "reason": result.get("reason"),
                            "source": "server_start_failed",
                            "cell_id": cell_id,
                            "context_tokens": ctx,
                            "kv_precision": kv,
                            "architecture": info.get("architecture"),
                            "size_bytes": info.get("size_bytes"),
                            "active_gb": info.get("active_gb"),
                            "total_gb": info.get("total_gb"),
                            "ts_iso": utc_now_iso(),
                        }
                        append_jsonl(raw_path, rec)
                        summary["models_unavailable"].append({
                            "id": model_cfg["id"], "reason": rec["reason"],
                        })
                        model_unavailable_recorded = True
                        print(f"[skip] {model_cfg['id']}: server_start_failed ({rec['reason'][:200]})")
                        break
                    rec = {
                        "record_type": "cell_failure",
                        "failure_kind": "server_start_failed",
                        "run_id": cell_id,
                        "cell_id": cell_id,
                        "suite": suite,
                        "model_id": model_cfg["id"],
                        "context_tokens": ctx,
                        "kv_precision": kv,
                        "reason": result.get("reason"),
                        "ts_iso": utc_now_iso(),
                    }
                    append_jsonl(raw_path, rec)
                    summary["cells_failed"].append({"cell_id": cell_id, "reason": rec["reason"]})
                    print(f"[fail] {model_cfg['id']} {cell_id}: {rec['reason'][:200]}")
                else:
                    summary["cells_failed"].append({"cell_id": cell_id, "reason": result.get("reason")})
                    print(f"[fail] {model_cfg['id']} {cell_id}: {status} ({result.get('reason')})")
            if model_unavailable_recorded:
                continue
    finally:
        sampler.stop()
    return summary


# ---------------------------------------------------------------------------
# llama-bench fallback/parsing path
# ---------------------------------------------------------------------------

def _run_bench_cmd(cmd: list[str], cwd: Path | None = None, timeout: float = 3600.0) -> dict[str, Any]:
    env = os.environ.copy()
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
            cwd=str(cwd) if cwd else None, env=env, check=False,
        )
        return {
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"returncode": None, "stdout": "", "stderr": str(exc), "error": str(exc)}


def _run_llama_bench_backend(
    *,
    config: dict[str, Any],
    selected_models: list[dict[str, Any]],
    artifacts_dir: Path,
    bench_bin: Path,
    suite_choice: str,
    repeats_override: int | None,
    env_snapshot: dict[str, Any] | None,
) -> dict[str, Any]:
    raw_server_path = artifacts_dir / "raw_server_runs.jsonl"
    raw_bench_path = artifacts_dir / "raw_llama_bench.jsonl"
    measurement = config.get("measurement", {})
    contexts = [int(c) for c in measurement.get("contexts", [1000, 8000, 32000])]
    n_predict = int(measurement.get("n_predict", 256))
    repeats = int(repeats_override if repeats_override is not None else measurement.get("repeats", 3))
    warmup = measurement.get("warmup", {})
    warmup_prompt = int(warmup.get("prompt_tokens", 100))
    warmup_gen = int(warmup.get("n_predict", 50))
    ctx_b = int(measurement.get("suite_b_context", 32000))
    kv_a = str(measurement.get("suite_a_kv_precision", "FP16"))
    kv_b = str(measurement.get("suite_b_kv_precision", "Q8_0"))
    kv_flags = config.get("server", {}).get("kv_precision_flags", {})
    summary = {
        "backend": "llama-bench",
        "models_available": [],
        "models_unavailable": [],
        "cells_ok": [],
        "cells_failed": [],
        "cells_skipped": [],
    }
    for model_cfg in selected_models:
        info = resolve_model_info(model_cfg, config, PROJECT_ROOT, env_snapshot)
        if not info["available"]:
            append_jsonl(raw_server_path, {
                "record_type": "model_unavailable",
                "model_id": model_cfg["id"],
                "label": model_cfg.get("label"),
                "path": info["path"],
                "status": "model_unavailable",
                "reason": info.get("unavailable_reason"),
                "source": "static_validation",
                "ts_iso": utc_now_iso(),
            })
            summary["models_unavailable"].append({"id": model_cfg["id"], "reason": info.get("unavailable_reason")})
            continue
        summary["models_available"].append(model_cfg["id"])
        model_path = info["path"]
        base_cmd = [
            str(bench_bin), "-m", model_path,
            "-ngl", str(int(config.get("server", {}).get("ngl", 99))),
            "-fa", str(int(config.get("server", {}).get("flash_attention", 1))),
        ]
        # Uncounted warm-up pass (discarded)
        warm_cmd = base_cmd + ["-p", str(warmup_prompt), "-n", str(warmup_gen), "-r", "1", "-o", "json"]
        warm_res = _run_bench_cmd(warm_cmd, timeout=1800)
        append_jsonl(raw_server_path, {
            "record_type": "warmup",
            "timed": False,
            "phase": "warmup",
            "backend": "llama-bench",
            "model_id": model_cfg["id"],
            "command": warm_cmd,
            "returncode": warm_res.get("returncode"),
            "error": warm_res.get("error") or (warm_res.get("stderr") or "")[-500:],
            "warmup_excluded": True,
            "ts_iso": utc_now_iso(),
        })
        if suite_choice in ("A", "all"):
            flags = kv_flags.get(kv_a, {"ctk": "f16", "ctv": "f16"})
            commands = [
                ("prefill", base_cmd + [
                    "-p", ",".join(str(c) for c in contexts), "-n", "0",
                    "-ctk", flags["ctk"], "-ctv", flags["ctv"],
                    "-r", str(repeats), "-o", "json",
                ]),
                ("decode", base_cmd + [
                    "-p", "0", "-n", str(n_predict),
                    "-d", ",".join(str(c) for c in contexts),
                    "-ctk", flags["ctk"], "-ctv", flags["ctv"],
                    "-r", str(repeats), "-o", "json",
                ]),
            ]
            for phase, cmd in commands:
                res = _run_bench_cmd(cmd)
                if res.get("returncode") != 0:
                    summary["cells_failed"].append({"model_id": model_cfg["id"], "phase": phase, "reason": res.get("error") or res.get("stderr")})
                    continue
                try:
                    parsed = parse_llama_bench_json(res["stdout"])
                except Exception as exc:
                    summary["cells_failed"].append({"model_id": model_cfg["id"], "phase": phase, "reason": str(exc)})
                    continue
                for idx, entry in enumerate(parsed):
                    n_prompt = entry.get("n_prompt") or 0
                    if phase == "prefill":
                        ctx = int(n_prompt) if n_prompt else contexts[min(idx, len(contexts) - 1)]
                    else:
                        ctx = entry.get("n_ctx") or contexts[min(idx, len(contexts) - 1)]
                    entry.update({
                        "record_type": "llama_bench",
                        "model_id": model_cfg["id"],
                        "model_path": model_path,
                        "architecture": info.get("architecture") or model_cfg.get("architecture"),
                        "quant": model_cfg.get("quant"),
                        "suite": "A",
                        "phase": phase,
                        "context_tokens": int(ctx),
                        "kv_precision": kv_a,
                        "run_id": make_cell_id(model_cfg, int(ctx), kv_a, "A"),
                        "model_active_gb": info.get("active_gb"),
                        "model_total_gb": info.get("total_gb"),
                        "warmup_performed": True,
                        "warmup_excluded": True,
                        "command": cmd,
                        "ts_iso": utc_now_iso(),
                    })
                    append_jsonl(raw_bench_path, entry)
                    summary["cells_ok"].append(entry["run_id"])
        if suite_choice in ("B", "all"):
            flags = kv_flags.get(kv_b, {"ctk": "q8_0", "ctv": "q8_0"})
            cmd = base_cmd + [
                "-p", "0", "-n", str(n_predict), "-d", str(ctx_b),
                "-ctk", flags["ctk"], "-ctv", flags["ctv"],
                "-r", str(repeats), "-o", "json",
            ]
            res = _run_bench_cmd(cmd)
            if res.get("returncode") != 0:
                summary["cells_failed"].append({"model_id": model_cfg["id"], "phase": "decode_q8_32k", "reason": res.get("error") or res.get("stderr")})
            else:
                try:
                    parsed = parse_llama_bench_json(res["stdout"])
                except Exception as exc:
                    summary["cells_failed"].append({"model_id": model_cfg["id"], "phase": "decode_q8_32k", "reason": str(exc)})
                else:
                    for entry in parsed:
                        entry.update({
                            "record_type": "llama_bench",
                            "model_id": model_cfg["id"],
                            "model_path": model_path,
                            "architecture": info.get("architecture") or model_cfg.get("architecture"),
                            "quant": model_cfg.get("quant"),
                            "suite": "B",
                            "phase": "decode",
                            "context_tokens": int(entry.get("n_ctx") or ctx_b),
                            "kv_precision": kv_b,
                            "run_id": make_cell_id(model_cfg, ctx_b, kv_b, "B"),
                            "model_active_gb": info.get("active_gb"),
                            "model_total_gb": info.get("total_gb"),
                            "warmup_performed": True,
                            "warmup_excluded": True,
                            "command": cmd,
                            "ts_iso": utc_now_iso(),
                        })
                        append_jsonl(raw_bench_path, entry)
                        summary["cells_ok"].append(entry["run_id"])
    return summary


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config_path = resolve_path(args.config, PROJECT_ROOT)
    config = load_config(config_path)
    artifacts_dir = artifacts_dir_from(config, args.artifacts_dir)
    selected_models = _select_models(config, args.models)
    port = int(args.port if args.port is not None else config.get("ports", {}).get("server_port", 8105))
    validate_host_port(config.get("ports", {}).get("server_host", "127.0.0.1"), port, config)

    server_override = (
        str(resolve_path(args.llama_bin_dir, PROJECT_ROOT) / "llama-server")
        if args.llama_bin_dir else None
    )
    bench_override = (
        str(resolve_path(args.llama_bin_dir, PROJECT_ROOT) / "llama-bench")
        if args.llama_bin_dir else None
    )
    server_bin = get_server_bin(config, PROJECT_ROOT, server_override)
    bench_bin = get_bench_bin(config, PROJECT_ROOT, bench_override)
    server_available = executable_exists(server_bin)
    bench_available = executable_exists(bench_bin)

    backend = args.backend
    if backend == "auto":
        if server_available:
            backend = "server"
        elif bench_available:
            backend = "llama-bench"
        else:
            print(
                f"ERROR: neither llama-server ({server_bin}) nor llama-bench ({bench_bin}) "
                "is available/executable",
                file=sys.stderr,
            )
            return 1
    elif backend == "server" and not server_available:
        print(f"ERROR: llama-server missing/not executable: {server_bin}", file=sys.stderr)
        return 1
    elif backend == "llama-bench" and not bench_available:
        print(f"ERROR: llama-bench missing/not executable: {bench_bin}", file=sys.stderr)
        return 1

    _prepare_artifact_files(artifacts_dir, args.append)
    env_snapshot = load_env_snapshot(artifacts_dir)
    started = time.monotonic()
    summary: dict[str, Any]
    if backend == "server":
        print(f"Backend: llama-server ({server_bin}) [primary; llama-bench available={bench_available}]")
        summary = _run_server_backend(
            config=config,
            selected_models=selected_models,
            artifacts_dir=artifacts_dir,
            server_bin=server_bin,
            port=port,
            suite_choice=args.suite,
            repeats_override=args.repeats,
            env_snapshot=env_snapshot,
            append=args.append,
        )
        if args.also_llama_bench and bench_available:
            bench_summary = _run_llama_bench_backend(
                config=config,
                selected_models=selected_models,
                artifacts_dir=artifacts_dir,
                bench_bin=bench_bin,
                suite_choice=args.suite,
                repeats_override=args.repeats,
                env_snapshot=env_snapshot,
            )
            summary["llama_bench_additional"] = bench_summary
    else:
        print(f"Backend: llama-bench ({bench_bin})")
        summary = _run_llama_bench_backend(
            config=config,
            selected_models=selected_models,
            artifacts_dir=artifacts_dir,
            bench_bin=bench_bin,
            suite_choice=args.suite,
            repeats_override=args.repeats,
            env_snapshot=env_snapshot,
        )
    summary["elapsed_s"] = round(time.monotonic() - started, 3)
    summary["finished_at_utc"] = utc_now_iso()
    summary["config_path"] = str(config_path)
    summary["artifacts_dir"] = str(artifacts_dir)
    summary["selected_models"] = [m.get("id") for m in selected_models]
    summary["suite"] = args.suite
    summary["port"] = port
    summary["llama_bench_available"] = bench_available
    write_json(artifacts_dir / "run01_summary.json", summary)
    print(
        f"Done backend={summary['backend']} ok_cells={len(summary['cells_ok'])} "
        f"failed_cells={len(summary['cells_failed'])} "
        f"models_available={summary['models_available']} "
        f"models_unavailable={[m['id'] for m in summary['models_unavailable']]} "
        f"elapsed={summary['elapsed_s']}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
