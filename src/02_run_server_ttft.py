#!/usr/bin/env python3
"""EXP-05 Suite C server TTFT verification, canary and prefix-cache negative control.

Design note (documented Spark deviation): because llama-bench is absent on the
Spark, 01_run_llama_bench.py already orchestrates Suite A/B through llama-server
and captures per-repeat TTFT (`prompt_ms`), prefill and decode timings. This
script reuses the exact same server runtime (exp05_server / exp05_runner) to:
  - C1 canary: deterministic temp=0, top_k=1, top_p=1.0, seed=42 on available
    models with FP16 and Q8_0 KV (32k context) -> canary_outputs.jsonl
  - C2 prefix-trap: qwen3-4b at 8k, unique cold prompt vs identical prompt
    with/without cache_prompt -> prefix_trap records in raw_server_runs.jsonl
  - Summarize TTFT/prefill/decode medians from raw_server_runs.jsonl if present
    into ttft_summary.json (no duplicated expensive benchmark runs).

Usage:
  python src/02_run_server_ttft.py --config config/matrix.json --port 8105
  python src/02_run_server_ttft.py --suite C1   # canary only
  python src/02_run_server_ttft.py --suite C2   # prefix-trap only
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from exp05_metrics import (
    append_jsonl,
    median,
    read_jsonl,
    resolve_path,
    stdev,
    write_json,
)
from exp05_prompts import PromptGenerator
from exp05_runner import (
    PROJECT_ROOT,
    artifacts_dir_from,
    get_server_bin,
    load_config,
    load_env_snapshot,
    resolve_model_info,
    run_canary_cell,
    run_prefix_trap_cell,
)
from exp05_server import executable_exists, validate_host_port
from exp05_telemetry import TelemetrySampler, utc_now_iso


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EXP-05 Suite C canary/prefix-trap + TTFT summary")
    p.add_argument("--config", default="config/matrix.json")
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--artifacts-dir", default=None)
    p.add_argument("--llama-bin-dir", default=None)
    p.add_argument("--suite", choices=["C1", "C2", "all"], default="all")
    p.add_argument("--models", default=None)
    return p


def _summarize_ttft(raw_runs_path: Path) -> dict[str, Any]:
    records = read_jsonl(raw_runs_path) if raw_runs_path.is_file() else []
    measurements = [
        r for r in records
        if r.get("record_type") == "measurement" and r.get("timed") is True
    ]
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for r in measurements:
        key = (
            r.get("run_id"), r.get("model_id"), r.get("context_tokens"),
            r.get("kv_precision"), r.get("suite"),
        )
        groups.setdefault(key, []).append(r)
    cells = []
    for key, rows in sorted(groups.items(), key=lambda kv: str(kv[0])):
        run_id, model_id, ctx, kv, suite = key
        ttft_vals = [r.get("ttft_ms") for r in rows]
        prefill_vals = [r.get("prefill_tok_s") for r in rows]
        decode_vals = [r.get("decode_tok_s") for r in rows]
        cells.append({
            "run_id": run_id,
            "model_id": model_id,
            "context_tokens": ctx,
            "kv_precision": kv,
            "suite": suite,
            "n_repeats": len(rows),
            "ttft_ms_median": median(ttft_vals),
            "ttft_ms_std": stdev(ttft_vals),
            "prefill_tok_s_median": median(prefill_vals),
            "prefill_tok_s_std": stdev(prefill_vals),
            "decode_tok_s_median": median(decode_vals),
            "decode_tok_s_std": stdev(decode_vals),
            "contended_any": any(bool(r.get("contended")) for r in rows),
        })
    return {
        "experiment": "EXP-05",
        "generated_at_utc": utc_now_iso(),
        "source": str(raw_runs_path),
        "measurement_count": len(measurements),
        "cells": cells,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config_path = resolve_path(args.config, PROJECT_ROOT)
    config = load_config(config_path)
    artifacts_dir = artifacts_dir_from(config, args.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (artifacts_dir / "figures").mkdir(parents=True, exist_ok=True)
    (artifacts_dir / "server_logs").mkdir(parents=True, exist_ok=True)
    port = int(args.port if args.port is not None else config.get("ports", {}).get("server_port", 8105))
    validate_host_port(config.get("ports", {}).get("server_host", "127.0.0.1"), port, config)

    server_override = (
        str(resolve_path(args.llama_bin_dir, PROJECT_ROOT) / "llama-server")
        if args.llama_bin_dir else None
    )
    server_bin = get_server_bin(config, PROJECT_ROOT, server_override)
    if not executable_exists(server_bin):
        print(f"ERROR: llama-server missing/not executable: {server_bin}", file=sys.stderr)
        return 1

    env_snapshot = load_env_snapshot(artifacts_dir)
    prompts_cfg = config.get("prompts", {})
    generator = PromptGenerator(
        seed=int(config.get("seed", 42)),
        vocab_size=int(prompts_cfg.get("vocab_size", 4096)),
        word_length=int(prompts_cfg.get("word_length", 8)),
        alphabet=str(prompts_cfg.get("word_alphabet", "abcdefghijklmnopqrstuvwxyz")),
    )
    raw_jsonl_path = artifacts_dir / "raw_server_runs.jsonl"
    canary_jsonl_path = artifacts_dir / "canary_outputs.jsonl"
    log_dir = artifacts_dir / "server_logs"

    all_models = config.get("models", [])
    if args.models:
        wanted = {m.strip() for m in args.models.split(",") if m.strip()}
        selected = [m for m in all_models if m.get("id") in wanted]
    else:
        selected = list(all_models)

    summary: dict[str, Any] = {
        "backend": "llama-server",
        "suite": args.suite,
        "canary_ran": [],
        "canary_skipped": [],
        "prefix_trap": [],
        "models_unavailable": [],
        "elapsed_s": None,
    }
    started = time.monotonic()
    interval = float(config.get("measurement", {}).get("telemetry_interval_s", 1.0))
    sampler = TelemetrySampler(
        csv_path=artifacts_dir / "telemetry_1hz.csv",
        interval=interval,
        run_id="idle",
        query_gpu=True,
    )
    sampler.start()
    try:
        if args.suite in ("C1", "all"):
            kv_precisions = list(
                config.get("server", {}).get("kv_precision_flags", {}).keys()
            ) or ["FP16", "Q8_0"]
            for model_cfg in selected:
                info = resolve_model_info(model_cfg, config, PROJECT_ROOT, env_snapshot)
                if not info["available"]:
                    rec = {
                        "record_type": "canary_skipped",
                        "status": "model_unavailable",
                        "run_id": f"{prompts_cfg.get('canary', {}).get('id', 'C1-canary')}-{model_cfg['id']}",
                        "model_id": model_cfg["id"],
                        "path": info["path"],
                        "reason": info.get("unavailable_reason") or "static validation failed",
                        "ts_iso": utc_now_iso(),
                    }
                    append_jsonl(canary_jsonl_path, rec)
                    summary["canary_skipped"].append({"model_id": model_cfg["id"], "reason": rec["reason"]})
                    summary["models_unavailable"].append(model_cfg["id"])
                    print(f"[canary-skip] {model_cfg['id']}: {rec['reason']}")
                    continue
                for kv in kv_precisions:
                    result = run_canary_cell(
                        config=config,
                        model_cfg=model_cfg,
                        model_info=info,
                        generator=generator,
                        kv_precision=kv,
                        artifacts_dir=artifacts_dir,
                        canary_jsonl_path=canary_jsonl_path,
                        raw_jsonl_path=raw_jsonl_path,
                        server_bin=server_bin,
                        port=port,
                        telemetry=sampler,
                        log_dir=log_dir,
                    )
                    if result.get("status") == "ok":
                        rec = result["record"]
                        summary["canary_ran"].append({
                            "run_id": rec["run_id"],
                            "model_id": rec["model_id"],
                            "kv_precision": rec["kv_precision"],
                            "canary_pass": rec["canary_pass"],
                        })
                        print(
                            f"[canary-ok] {model_cfg['id']} {kv}: "
                            f"pass={rec['canary_pass']} cache_n={rec.get('cache_n')}"
                        )
                    else:
                        summary["canary_skipped"].append({
                            "model_id": model_cfg["id"],
                            "kv_precision": kv,
                            "reason": result.get("reason"),
                        })
                        print(f"[canary-fail] {model_cfg['id']} {kv}: {result.get('status')} {result.get('reason')}")
        if args.suite in ("C2", "all"):
            trap_cfg = prompts_cfg.get("prefix_trap", {})
            target_id = trap_cfg.get("model_id", "M1")
            target_cfg = next((m for m in all_models if m.get("id") == target_id), None)
            if target_cfg is None:
                print(f"[prefix-trap-skip] configured model {target_id} not found")
                append_jsonl(raw_jsonl_path, {
                    "record_type": "prefix_trap_skipped",
                    "run_id": trap_cfg.get("id", "C2-prefix-trap"),
                    "status": "model_not_configured",
                    "reason": f"model {target_id} not found in config",
                    "ts_iso": utc_now_iso(),
                })
            else:
                info = resolve_model_info(target_cfg, config, PROJECT_ROOT, env_snapshot)
                if not info["available"]:
                    append_jsonl(raw_jsonl_path, {
                        "record_type": "prefix_trap_skipped",
                        "run_id": trap_cfg.get("id", "C2-prefix-trap"),
                        "status": "model_unavailable",
                        "model_id": target_id,
                        "reason": info.get("unavailable_reason"),
                        "ts_iso": utc_now_iso(),
                    })
                    summary["prefix_trap"].append({"model_id": target_id, "status": "model_unavailable"})
                    print(f"[prefix-trap-skip] {target_id}: {info.get('unavailable_reason')}")
                else:
                    result = run_prefix_trap_cell(
                        config=config,
                        model_cfg=target_cfg,
                        model_info=info,
                        generator=generator,
                        artifacts_dir=artifacts_dir,
                        raw_jsonl_path=raw_jsonl_path,
                        server_bin=server_bin,
                        port=port,
                        telemetry=sampler,
                        log_dir=log_dir,
                    )
                    summary["prefix_trap"].append({
                        "status": result.get("status"),
                        "run_id": result.get("run_id"),
                        "records": len(result.get("records", [])),
                    })
                    print(f"[prefix-trap] {result.get('status')} run_id={result.get('run_id')}")
    finally:
        sampler.stop()

    summary["elapsed_s"] = round(time.monotonic() - started, 3)
    summary["finished_at_utc"] = utc_now_iso()
    summary["config_path"] = str(config_path)
    summary["port"] = port
    summary["artifacts_dir"] = str(artifacts_dir)
    write_json(artifacts_dir / "run02_summary.json", summary)
    ttft_summary = _summarize_ttft(raw_jsonl_path)
    write_json(artifacts_dir / "ttft_summary.json", ttft_summary)
    print(
        f"Done suite={args.suite} canary_ok={len(summary['canary_ran'])} "
        f"canary_skipped={len(summary['canary_skipped'])} "
        f"prefix_trap={summary['prefix_trap']} elapsed={summary['elapsed_s']}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
