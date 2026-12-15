#!/usr/bin/env python3
"""EXP-05 aggregation, bandwidth efficiency, audit traps & anomalies top-10.

Usage (plan):
  python src/04_aggregate_and_audit.py --artifacts artifacts/
Outputs:
  artifacts/metrics.json
  artifacts/anomalies_top10.json   (top-level JSON array of exactly 10 traces)

Computes medians/stds, exact GGUF-size/metadata active GB, BW_eff (%),
Trap #1-#4 audit checks (warmup_excluded, prompt_uniqueness_verified,
gpu_offload_100pct, moe_active_gb_used), H1-H5 hypothesis flags, honest
model_unavailable entries, canary/prefix-trap/telemetry summaries.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Any

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from exp05_analysis import select_anomalies_top10
from exp05_metrics import (
    CONTENTION_THRESHOLD_PCT,
    NOMINAL_BW_GBS,
    TELEMETRY_CORE_COLUMNS,
    append_jsonl,
    compute_bw_metrics,
    median,
    read_jsonl,
    resolve_path,
    stdev,
    write_json,
)
from exp05_runner import (
    PROJECT_ROOT,
    artifacts_dir_from,
    load_config,
    load_env_snapshot,
    make_cell_id,
    resolve_model_info,
)
from exp05_telemetry import utc_now_iso


def _finite_or_none(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        num = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return num


def _r6(v: Any) -> float | None:
    num = _finite_or_none(v)
    return round(num, 6) if num is not None else None


def _med_std(rows: list[dict[str, Any]], key: str) -> tuple[float | None, float | None]:
    vals = [r.get(key) for r in rows if _finite_or_none(r.get(key)) is not None]
    return _r6(median(vals)), _r6(stdev(vals))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EXP-05 aggregate metrics and audit")
    p.add_argument("--config", default="config/matrix.json")
    p.add_argument("--artifacts", "--artifacts-dir", dest="artifacts", default=None)
    p.add_argument("--out-metrics", default=None)
    p.add_argument("--out-anomalies", default=None)
    return p


def _model_info_from_snapshot(entry: dict[str, Any]) -> dict[str, Any]:
    weights = entry.get("weights") or {}
    load_check = entry.get("load_check") or {}
    status = entry.get("status", "model_unavailable")
    available = bool(status == "available" and not (load_check.get("performed") and not load_check.get("ok")))
    reason = entry.get("unavailable_reason") or entry.get("reason")
    if load_check.get("performed") and not load_check.get("ok"):
        reason = "preflight_load_check_failed: " + str(load_check.get("reason"))
    return {
        "id": entry.get("id"),
        "label": entry.get("label"),
        "slot": entry.get("slot"),
        "requested_architecture": entry.get("requested_architecture"),
        "quant": entry.get("quant"),
        "path": entry.get("path"),
        "exists": entry.get("exists"),
        "size_bytes": entry.get("size_bytes"),
        "status": "available" if available else "model_unavailable",
        "available": available,
        "unavailable_reason": None if available else (reason or "unavailable"),
        "reason": reason,
        "architecture": entry.get("architecture"),
        "model_name": entry.get("model_name"),
        "total_gb": entry.get("total_gb", weights.get("total_gb")),
        "active_gb": entry.get("active_gb", weights.get("active_gb")),
        "weights": weights,
        "active_source": weights.get("active_source"),
        "expert_count": entry.get("expert_count"),
        "expert_used_count": entry.get("expert_used_count"),
        "parameter_count": entry.get("parameter_count"),
        "static": {
            "valid_header": (entry.get("gguf") or {}).get("valid_header"),
            "static_valid": (entry.get("gguf") or {}).get("static_valid"),
            "truncated": (entry.get("gguf") or {}).get("truncated"),
            "truncation_detail": (entry.get("gguf") or {}).get("truncation_detail"),
            "status": (entry.get("gguf") or {}).get("status"),
            "reason": (entry.get("gguf") or {}).get("reason"),
        },
    }


def _resolve_aggregation_models(
    config: dict[str, Any],
    env_snapshot: dict[str, Any] | None,
    raw_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    snap_by_id = {}
    if env_snapshot:
        for entry in env_snapshot.get("models", []):
            if entry.get("id"):
                snap_by_id[entry["id"]] = entry
    artifact_unavail: dict[str, dict[str, Any]] = {}
    for r in raw_records:
        if r.get("record_type") == "model_unavailable" and r.get("model_id"):
            artifact_unavail[r["model_id"]] = r
    infos = []
    for model_cfg in config.get("models", []):
        path = resolve_path(model_cfg["path"], PROJECT_ROOT)
        if path.is_file():
            info = resolve_model_info(model_cfg, config, PROJECT_ROOT, env_snapshot)
        elif env_snapshot and model_cfg.get("id") in snap_by_id:
            info = _model_info_from_snapshot(snap_by_id[model_cfg["id"]])
        else:
            info = resolve_model_info(model_cfg, config, PROJECT_ROOT, env_snapshot)
        if model_cfg["id"] in artifact_unavail:
            rec = artifact_unavail[model_cfg["id"]]
            info["available"] = False
            info["status"] = "model_unavailable"
            info["unavailable_reason"] = rec.get("reason") or info.get("unavailable_reason")
            info["reason"] = info["unavailable_reason"]
            info["artifact_unavailable_source"] = rec.get("source")
        infos.append(info)
    return infos


def _empty_cell_metrics() -> dict[str, Any]:
    return {
        "base_mem_gb": None,
        "base_mem_gb_std": None,
        "peak_mem_gb": None,
        "peak_mem_gb_std": None,
        "delta_kv_gb": None,
        "delta_kv_gb_std": None,
        "ttft_ms": None,
        "ttft_ms_std": None,
        "prefill_tok_s": None,
        "prefill_tok_s_std": None,
        "decode_tok_s": None,
        "decode_tok_s_std": None,
        "prompt_n_median": None,
        "predicted_n_median": None,
        "request_wall_ms_median": None,
        "theoretical_decode_tok_s": None,
        "bw_efficiency_pct": None,
        "effective_read_gb": None,
        "bw_efficiency_effective_pct": None,
        "gpu_layers_offloaded_pct": None,
        "gpu_offload_100pct_all": None,
        "context_size_verified": None,
        "server_context_tokens_median": None,
        "concurrent_ext_gpu_util_median_pct": None,
        "concurrent_ext_gpu_util_max_pct": None,
        "contended_flag": None,
        "contention_status": None,
        "repeats_count": 0,
        "run_ids": [],
        "prompt_hashes": [],
        "prompt_uniqueness_verified": None,
        "cache_n_all_zero": None,
        "warmup_performed": None,
        "warmup_excluded": None,
        "warmup_record_count": 0,
        "prompt_max_overlap_pct": None,
    }


def _aggregate_cell(
    *,
    config: dict[str, Any],
    model_cfg: dict[str, Any],
    model_info: dict[str, Any],
    suite: str,
    context_tokens: int,
    kv_precision: str,
    rows: list[dict[str, Any]],
    raw_records: list[dict[str, Any]],
    failure_by_cell: dict[str, dict[str, Any]],
    cell_summary_by_cell: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    cell_id = make_cell_id(model_cfg, context_tokens, kv_precision, suite)
    threshold = float(config.get("hardware", {}).get("contention_threshold_pct", CONTENTION_THRESHOLD_PCT))
    nominal_bw = float(config.get("hardware", {}).get("nominal_bandwidth_gbs", NOMINAL_BW_GBS))
    base = {
        "model_id": model_cfg["id"],
        "model_label": model_cfg.get("label"),
        "architecture": model_info.get("architecture") or model_cfg.get("architecture"),
        "model_quant": model_cfg.get("quant"),
        "suite": suite,
        "run_id": cell_id,
        "cell_id": cell_id,
        "context_tokens": int(context_tokens),
        "kv_precision": kv_precision,
        "active_gb": _r6(model_info.get("active_gb")),
        "total_gb": _r6(model_info.get("total_gb")),
        "active_gb_source": model_info.get("active_source"),
        "status": "missing_data",
        "status_reason": None,
    }
    if not model_info.get("available"):
        base.update({
            "status": "model_unavailable",
            "status_reason": model_info.get("unavailable_reason") or "model unavailable",
        })
        base.update(_empty_cell_metrics())
        return base
    if not rows:
        failure = failure_by_cell.get(cell_id)
        if failure:
            base["status"] = "failed"
            base["status_reason"] = f"{failure.get('failure_kind')}: {failure.get('reason')}"
        else:
            base["status"] = "missing_data"
            base["status_reason"] = "no timed measurement records for this cell"
        base.update(_empty_cell_metrics())
        return base

    metrics = _empty_cell_metrics()
    ttft_med, ttft_std = _med_std(rows, "ttft_ms")
    prefill_med, prefill_std = _med_std(rows, "prefill_tok_s")
    decode_med, decode_std = _med_std(rows, "decode_tok_s")
    base_med, base_std = _med_std(rows, "base_mem_gb")
    peak_med, peak_std = _med_std(rows, "peak_mem_gb")
    delta_med, delta_std = _med_std(rows, "delta_kv_gb")
    prompt_n_med, _ = _med_std(rows, "prompt_n")
    predicted_n_med, _ = _med_std(rows, "predicted_n")
    wall_med, _ = _med_std(rows, "request_wall_ms")
    active_gb = _finite_or_none(model_info.get("active_gb"))
    total_gb = _finite_or_none(model_info.get("total_gb"))
    bw = compute_bw_metrics(active_gb, decode_med, total_gb, delta_med, nominal_bw)

    offload_vals = [_finite_or_none(r.get("gpu_layers_offloaded_pct")) for r in rows]
    offload_pct = median([v for v in offload_vals if v is not None])
    offload_all_100 = all(
        bool(r.get("gpu_offload_100pct"))
        and _finite_or_none(r.get("gpu_layers_offloaded_pct")) == 100.0
        and r.get("gpu_layers_offloaded") == r.get("gpu_layers_total")
        and r.get("gpu_layers_total") not in (None, 0)
        for r in rows
    )
    ctx_verified = all(bool(r.get("context_verified")) for r in rows)
    ctx_logged = [r.get("server_context_tokens") for r in rows if r.get("server_context_tokens") is not None]
    ctx_median = median(ctx_logged)

    ext_med_vals = [_finite_or_none(r.get("concurrent_ext_gpu_util_median_pct")) for r in rows]
    ext_med_vals = [v for v in ext_med_vals if v is not None]
    ext_max_vals = [_finite_or_none(r.get("concurrent_ext_gpu_util_max_pct")) for r in rows]
    ext_max_vals = [v for v in ext_max_vals if v is not None]
    ext_median = median(ext_med_vals)
    ext_max = max(ext_max_vals) if ext_max_vals else None
    contention_measured = bool(ext_med_vals or ext_max_vals)
    if contention_measured:
        contended = bool(
            any(bool(r.get("contended")) for r in rows)
            or (ext_median is not None and ext_median >= threshold)
            or (ext_max is not None and ext_max >= threshold)
        )
        contention_status = "measured"
    else:
        contended = bool(any(bool(r.get("contended")) for r in rows))
        contention_status = "unknown_no_external_gpu_util"

    hashes = [r.get("prompt_sha256") for r in rows if r.get("prompt_sha256")]
    hashes_unique = len(hashes) == len(set(hashes)) and len(hashes) == len(rows)
    overlap_vals = [_finite_or_none(r.get("prompt_max_overlap_pct_vs_prior")) for r in rows]
    overlap_zero = all(v == 0.0 for v in overlap_vals if v is not None) and all(
        bool(r.get("prompt_unique_vs_prior")) for r in rows
    )
    cache_vals = [r.get("cache_n") for r in rows if r.get("cache_n") is not None]
    cache_all_zero = all(int(v) == 0 for v in cache_vals)
    cell_summary = cell_summary_by_cell.get(cell_id)
    summary_verified = None
    if cell_summary:
        summary_verified = (cell_summary.get("prompt_uniqueness") or {}).get("verified")
    prompt_unique = bool(
        hashes_unique and overlap_zero and cache_all_zero
        and (summary_verified if summary_verified is not None else True)
    )
    warmup_performed = all(bool(r.get("warmup_performed")) for r in rows)
    warmup_excluded = all(
        bool(r.get("warmup_excluded")) and r.get("timed") is True and r.get("phase") != "warmup"
        for r in rows
    )
    warmup_record_count = sum(
        1 for r in raw_records
        if r.get("record_type") == "warmup" and (r.get("cell_id") == cell_id or r.get("run_id") == f"{cell_id}-warmup")
    )
    max_overlap = max((v for v in overlap_vals if v is not None), default=0.0)

    metrics.update({
        "base_mem_gb": base_med,
        "base_mem_gb_std": base_std,
        "peak_mem_gb": peak_med,
        "peak_mem_gb_std": peak_std,
        "delta_kv_gb": delta_med,
        "delta_kv_gb_std": delta_std,
        "ttft_ms": ttft_med,
        "ttft_ms_std": ttft_std,
        "prefill_tok_s": prefill_med,
        "prefill_tok_s_std": prefill_std,
        "decode_tok_s": decode_med,
        "decode_tok_s_std": decode_std,
        "prompt_n_median": prompt_n_med,
        "predicted_n_median": predicted_n_med,
        "request_wall_ms_median": wall_med,
        "theoretical_decode_tok_s": _r6(bw.get("theoretical_decode_tok_s")),
        "bw_efficiency_pct": _r6(bw.get("bw_efficiency_pct")),
        "effective_read_gb": _r6(bw.get("effective_read_gb")),
        "bw_efficiency_effective_pct": _r6(bw.get("bw_efficiency_effective_pct")),
        "gpu_layers_offloaded_pct": _r6(offload_pct),
        "gpu_offload_100pct_all": bool(offload_all_100),
        "context_size_verified": bool(ctx_verified),
        "server_context_tokens_median": _r6(ctx_median),
        "concurrent_ext_gpu_util_median_pct": _r6(ext_median),
        "concurrent_ext_gpu_util_max_pct": _r6(ext_max),
        "contended_flag": bool(contended),
        "contention_status": contention_status,
        "contended_threshold_pct": threshold,
        "repeats_count": len(rows),
        "run_ids": sorted({r.get("run_id") for r in rows if r.get("run_id")}),
        "prompt_hashes": sorted(hashes),
        "prompt_uniqueness_verified": prompt_unique,
        "cache_n_all_zero": bool(cache_all_zero),
        "warmup_performed": bool(warmup_performed),
        "warmup_excluded": bool(warmup_excluded),
        "warmup_record_count": warmup_record_count,
        "prompt_max_overlap_pct": _r6(max_overlap),
    })
    base["status"] = "ok"
    base["status_reason"] = None
    base.update(metrics)
    return base


def _summarize_telemetry(csv_path: Path) -> dict[str, Any]:
    if not csv_path.is_file():
        return {
            "path": str(csv_path),
            "exists": False,
            "row_count": 0,
            "columns": [],
            "core_columns_present": [],
            "missing_core_columns": list(TELEMETRY_CORE_COLUMNS),
            "header_ok": False,
            "run_ids": [],
            "rows_per_run": {},
        }
    columns: list[str] = []
    rows = 0
    run_ids: set[str] = set()
    rows_per_run: dict[str, int] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        columns = list(reader.fieldnames or [])
        for row in reader:
            rows += 1
            rid = row.get("run_id", "")
            run_ids.add(rid)
            rows_per_run[rid] = rows_per_run.get(rid, 0) + 1
    missing = [c for c in TELEMETRY_CORE_COLUMNS if c not in columns]
    header_ok = bool(columns[:len(TELEMETRY_CORE_COLUMNS)] == TELEMETRY_CORE_COLUMNS)
    return {
        "path": str(csv_path),
        "exists": True,
        "row_count": rows,
        "columns": columns,
        "core_columns_present": [c for c in TELEMETRY_CORE_COLUMNS if c in columns],
        "missing_core_columns": missing,
        "extra_columns": [c for c in columns if c not in TELEMETRY_CORE_COLUMNS],
        "header_ok": header_ok,
        "run_ids": sorted(run_ids),
        "rows_per_run": dict(sorted(rows_per_run.items())),
    }


def _summarize_prefix_trap(raw_records: list[dict[str, Any]]) -> dict[str, Any]:
    trap_records = [
        r for r in raw_records
        if r.get("record_type") in ("prefix_trap", "prefix_trap_skipped")
    ]
    groups: dict[str, dict[str, Any]] = {}
    for r in trap_records:
        rid = r.get("run_id") or "C2-prefix-trap"
        g = groups.setdefault(rid, {"run_id": rid, "calls": {}, "status": "ok"})
        if r.get("record_type") == "prefix_trap_skipped":
            g["status"] = "skipped"
            g["skip_reason"] = r.get("reason")
            g["skip_status"] = r.get("status")
        else:
            g["calls"][r.get("call_label")] = r
    summaries = []
    for rid, g in sorted(groups.items()):
        calls = g["calls"]
        unique_cold = calls.get("unique_cold")
        identical_cold = calls.get("identical_cold")
        warmup = calls.get("identical_cache_warmup")
        hit = calls.get("identical_cache_hit_probe")
        unique_prefill = _finite_or_none(unique_cold.get("prompt_per_second")) if unique_cold else None
        hit_prefill = _finite_or_none(hit.get("prompt_per_second")) if hit else None
        hit_cache_n = hit.get("cache_n") if hit else None
        inflation_ratio = None
        if unique_prefill and hit_prefill and unique_prefill > 0:
            inflation_ratio = hit_prefill / unique_prefill
        trap_observed = bool(
            (hit_cache_n is not None and int(hit_cache_n) > 0)
            or (inflation_ratio is not None and inflation_ratio >= 2.0)
        )
        summaries.append({
            "run_id": rid,
            "status": g["status"],
            "skip_reason": g.get("skip_reason"),
            "call_labels": sorted(calls),
            "unique_cold_prefill_tok_s": _r6(unique_prefill),
            "identical_cold_prefill_tok_s": _r6(identical_cold.get("prompt_per_second")) if identical_cold else None,
            "cache_warmup_prefill_tok_s": _r6(warmup.get("prompt_per_second")) if warmup else None,
            "cache_hit_prefill_tok_s": _r6(hit_prefill),
            "cache_hit_cache_n": hit_cache_n,
            "identical_cold_cache_n": identical_cold.get("cache_n") if identical_cold else None,
            "inflation_ratio_hit_vs_unique_cold": _r6(inflation_ratio),
            "prefix_cache_inflation_observed": trap_observed,
        })
    return {"runs": summaries, "record_count": len(trap_records)}


def _summarize_canary(canary_records: list[dict[str, Any]]) -> dict[str, Any]:
    canaries = [r for r in canary_records if r.get("record_type") == "canary"]
    skipped = [r for r in canary_records if r.get("record_type") == "canary_skipped"]
    passes = [r for r in canaries if r.get("canary_pass") is True]
    failures = [r for r in canaries if r.get("canary_pass") is not True]
    per_model: dict[str, dict[str, Any]] = {}
    for r in canaries:
        mid = r.get("model_id")
        kv = r.get("kv_precision")
        per_model.setdefault(mid, {})[kv] = {
            "run_id": r.get("run_id"),
            "canary_pass": r.get("canary_pass"),
            "canary_checks": r.get("canary_checks"),
            "output_sha256": r.get("output_sha256"),
            "output_word_count": r.get("output_word_count"),
            "gpu_offload_100pct": r.get("gpu_offload_100pct"),
            "context_verified": r.get("context_verified"),
            "contended": r.get("contended"),
        }
    return {
        "total": len(canaries),
        "passed": len(passes),
        "failed": len(failures),
        "skipped": len(skipped),
        "all_pass": bool(len(canaries) > 0 and len(failures) == 0),
        "pass_rate": (len(passes) / len(canaries)) if canaries else None,
        "per_model": per_model,
        "failed_runs": [r.get("run_id") for r in failures],
        "skipped_records": [
            {"run_id": r.get("run_id"), "model_id": r.get("model_id"),
             "reason": r.get("reason"), "status": r.get("status")}
            for r in skipped
        ],
    }


def _evaluate_hypotheses(
    *,
    config: dict[str, Any],
    cells: list[dict[str, Any]],
    models_out: list[dict[str, Any]],
    canary_summary: dict[str, Any],
) -> dict[str, Any]:
    context_cfg = [int(c) for c in config.get("measurement", {}).get("contexts", [1000, 8000, 32000])]
    ctx_1k = 1000 if 1000 in context_cfg else context_cfg[0]
    ctx_8k = 8000 if 8000 in context_cfg else context_cfg[min(1, len(context_cfg) - 1)]
    ctx_32k = int(config.get("measurement", {}).get("suite_b_context", 32000))
    kv_a = str(config.get("measurement", {}).get("suite_a_kv_precision", "FP16"))
    kv_b = str(config.get("measurement", {}).get("suite_b_kv_precision", "Q8_0"))
    nominal_bw = float(config.get("hardware", {}).get("nominal_bandwidth_gbs", NOMINAL_BW_GBS))
    cell_map = {
        (c["model_id"], c["suite"], int(c["context_tokens"]), c["kv_precision"]): c
        for c in cells
    }
    model_ids = [m["id"] for m in models_out]
    hypotheses: dict[str, Any] = {}

    # H1: prefill/decode ratio >= 5x at 1k and 8k for every available model
    h1_details = []
    for mid in model_ids:
        c1 = cell_map.get((mid, "A", ctx_1k, kv_a))
        c8 = cell_map.get((mid, "A", ctx_8k, kv_a))
        if not (c1 and c8 and c1["status"] == "ok" and c8["status"] == "ok"):
            continue
        r1 = (c1["prefill_tok_s"] / c1["decode_tok_s"]) if c1["decode_tok_s"] else None
        r8 = (c8["prefill_tok_s"] / c8["decode_tok_s"]) if c8["decode_tok_s"] else None
        ok = bool(r1 is not None and r8 is not None and r1 >= 5.0 and r8 >= 5.0)
        h1_details.append({
            "model_id": mid,
            "prefill_decode_ratio_1k": _r6(r1),
            "prefill_decode_ratio_8k": _r6(r8),
            "pass": ok,
        })
    if not h1_details:
        hypotheses["H1"] = {"passed": None, "status": "insufficient_data",
                            "criterion": "prefill/decode >= 5.0 at 1k and 8k for every model",
                            "details": []}
    else:
        passed = all(d["pass"] for d in h1_details)
        hypotheses["H1"] = {
            "passed": passed, "status": "pass" if passed else "fail",
            "criterion": "prefill/decode >= 5.0 at 1k and 8k for every available model",
            "details": h1_details,
        }

    # H2: inverse active-weight decode scaling (M1 > M1b > M2 at 1k) + BW_eff 55-85%
    order_ids = ["M1", "M1b", "M2"]
    cells_1k = [cell_map.get((mid, "A", ctx_1k, kv_a)) for mid in order_ids]
    missing_order = [mid for mid, c in zip(order_ids, cells_1k) if not (c and c["status"] == "ok")]
    if missing_order:
        hypotheses["H2"] = {
            "passed": None, "status": "insufficient_data",
            "criterion": "decode(M1) > decode(M1b) > decode(M2) at 1k and isolated BW_eff 55-85%",
            "details": [{"missing_models": missing_order}],
        }
    else:
        decodes = [c["decode_tok_s"] for c in cells_1k]
        ordering_ok = bool(decodes[0] is not None and decodes[0] > decodes[1] > decodes[2])
        bw_details = []
        bw_ok = True
        isolated_ok = True
        for mid, c in zip(order_ids, cells_1k):
            bw = c.get("bw_efficiency_pct")
            in_range = bool(bw is not None and 55.0 <= bw <= 85.0)
            if not in_range:
                bw_ok = False
            if c.get("contended_flag"):
                isolated_ok = False
            bw_details.append({
                "model_id": mid,
                "decode_tok_s": c.get("decode_tok_s"),
                "bw_efficiency_pct": bw,
                "bw_in_55_85": in_range,
                "contended_flag": c.get("contended_flag"),
                "contention_status": c.get("contention_status"),
            })
        passed = bool(ordering_ok and bw_ok and isolated_ok)
        hypotheses["H2"] = {
            "passed": passed, "status": "pass" if passed else "fail",
            "criterion": "decode(M1 4B Q4) > decode(M1b 4B Q8) > decode(M2 9B Q4); isolated BW_eff 55-85%",
            "ordering_ok": ordering_ok,
            "bw_range_ok": bw_ok,
            "isolated_window_ok": isolated_ok,
            "details": bw_details,
        }

    # H3: MoE decode near 4B Q8 dense (active weights), not naive 26B ceiling
    moe_models = [
        m for m in models_out
        if (m.get("architecture") == "moe" or (m.get("weights") or {}).get("model_type") == "moe")
    ]
    moe_cells = []
    for m in moe_models:
        c = cell_map.get((m["id"], "A", ctx_1k, kv_a))
        if c and c["status"] == "ok":
            moe_cells.append((m, c))
    m1b_cell = cell_map.get(("M1b", "A", ctx_1k, kv_a))
    if not moe_cells or not (m1b_cell and m1b_cell["status"] == "ok"):
        reason = "no measured MoE cell at 1k" if not moe_cells else "M1b 1k cell missing"
        hypotheses["H3"] = {
            "passed": None, "status": "insufficient_data",
            "criterion": "MoE decode >= 2.5x naive total-weight ceiling and 0.60-1.15x decode(M1b 4B Q8) at 1k",
            "details": [{"reason": reason}],
        }
    else:
        details = []
        for m, c in moe_cells:
            total_gb = _finite_or_none(m.get("total_gb"))
            naive_ceiling = (nominal_bw / total_gb) if total_gb and total_gb > 0 else None
            threshold_tok_s = (2.5 * naive_ceiling) if naive_ceiling is not None else None
            decode = c.get("decode_tok_s")
            ratio_vs_m1b = (
                decode / m1b_cell["decode_tok_s"]
                if decode is not None and m1b_cell.get("decode_tok_s") else None
            )
            ok = bool(
                decode is not None and threshold_tok_s is not None and decode >= threshold_tok_s
                and ratio_vs_m1b is not None and 0.60 <= ratio_vs_m1b <= 1.15
            )
            details.append({
                "model_id": m["id"],
                "decode_tok_s": decode,
                "total_gb": total_gb,
                "active_gb": m.get("active_gb"),
                "naive_total_ceiling_tok_s": _r6(naive_ceiling),
                "threshold_2_5x_ceiling_tok_s": _r6(threshold_tok_s),
                "ratio_vs_M1b_decode": _r6(ratio_vs_m1b),
                "pass": ok,
            })
        passed = all(d["pass"] for d in details)
        hypotheses["H3"] = {
            "passed": passed, "status": "pass" if passed else "fail",
            "criterion": "MoE decode >= 2.5x naive total-weight ceiling and 0.60-1.15x decode(M1b 4B Q8) at 1k",
            "details": details,
        }

    # H4: linear KV growth & 32k decode degradation
    h4_details = []
    for mid in model_ids:
        c1 = cell_map.get((mid, "A", ctx_1k, kv_a))
        c8 = cell_map.get((mid, "A", ctx_8k, kv_a))
        c32 = cell_map.get((mid, "A", ctx_32k, kv_a))
        if not (c1 and c8 and c32 and c1["status"] == "ok" and c8["status"] == "ok" and c32["status"] == "ok"):
            continue
        d8 = _finite_or_none(c8.get("delta_kv_gb"))
        d32 = _finite_or_none(c32.get("delta_kv_gb"))
        mem_ok = bool(d8 is not None and d32 is not None and d32 > 2.5 * d8)
        dec1 = _finite_or_none(c1.get("decode_tok_s"))
        dec32 = _finite_or_none(c32.get("decode_tok_s"))
        decode_ok = bool(dec1 is not None and dec32 is not None and dec32 < dec1)
        h4_details.append({
            "model_id": mid,
            "delta_kv_gb_8k": d8,
            "delta_kv_gb_32k": d32,
            "delta_ratio_32k_over_8k": _r6(d32 / d8) if (d8 and d8 > 0 and d32 is not None) else None,
            "memory_scaling_ok": mem_ok,
            "decode_1k_tok_s": dec1,
            "decode_32k_tok_s": dec32,
            "decode_degraded_32k": decode_ok,
            "pass": bool(mem_ok and decode_ok),
        })
    if not h4_details:
        hypotheses["H4"] = {
            "passed": None, "status": "insufficient_data",
            "criterion": "delta_kv_gb(32k) > 2.5x delta_kv_gb(8k) and decode(32k) < decode(1k)",
            "details": [],
        }
    else:
        passed = all(d["pass"] for d in h4_details)
        hypotheses["H4"] = {
            "passed": passed, "status": "pass" if passed else "fail",
            "criterion": "delta_kv_gb(32k) > 2.5x delta_kv_gb(8k) and decode(32k) < decode(1k) across models",
            "details": h4_details,
        }

    # H5: Q8_0 KV savings >=35%, decode ratio >=0.90, canary 100% pass
    h5_details = []
    canary_by_model = canary_summary.get("per_model", {})
    for mid in model_ids:
        c16 = cell_map.get((mid, "A", ctx_32k, kv_a))
        c8 = cell_map.get((mid, "B", ctx_32k, kv_b))
        if not (c16 and c8 and c16["status"] == "ok" and c8["status"] == "ok"):
            continue
        d16 = _finite_or_none(c16.get("delta_kv_gb"))
        d8 = _finite_or_none(c8.get("delta_kv_gb"))
        savings = ((d16 - d8) / d16 * 100.0) if (d16 is not None and d16 > 0 and d8 is not None) else None
        dec16 = _finite_or_none(c16.get("decode_tok_s"))
        dec8 = _finite_or_none(c8.get("decode_tok_s"))
        dec_ratio = (dec8 / dec16) if (dec16 and dec8 is not None) else None
        canary_entries = canary_by_model.get(mid, {})
        canary_present = bool(canary_entries)
        canary_all_pass = bool(
            canary_present and all(v.get("canary_pass") is True for v in canary_entries.values())
        ) if canary_present else None
        passed = bool(
            savings is not None and savings >= 35.0
            and dec_ratio is not None and dec_ratio >= 0.90
            and canary_all_pass is True
        )
        h5_details.append({
            "model_id": mid,
            "delta_kv_fp16_gb": d16,
            "delta_kv_q8_gb": d8,
            "kv_mem_savings_pct": _r6(savings),
            "decode_fp16_tok_s": dec16,
            "decode_q8_tok_s": dec8,
            "decode_ratio_q8_over_fp16": _r6(dec_ratio),
            "canary_present": canary_present,
            "canary_all_pass": canary_all_pass,
            "pass": passed,
        })
    if not h5_details:
        hypotheses["H5"] = {
            "passed": None, "status": "insufficient_data",
            "criterion": "KV Q8_0 savings >= 35%, decode ratio >= 0.90, 100% canary pass at 32k",
            "details": [],
        }
    else:
        passed = all(d["pass"] for d in h5_details)
        hypotheses["H5"] = {
            "passed": passed, "status": "pass" if passed else "fail",
            "criterion": "KV Q8_0 savings >= 35%, decode ratio >= 0.90, 100% canary pass at 32k",
            "details": h5_details,
        }
    return hypotheses


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config_path = resolve_path(args.config, PROJECT_ROOT)
    config = load_config(config_path)
    artifacts_dir = artifacts_dir_from(config, args.artifacts)
    env_snapshot = load_env_snapshot(artifacts_dir)
    out_metrics = resolve_path(args.out_metrics, PROJECT_ROOT) if args.out_metrics else artifacts_dir / "metrics.json"
    out_anomalies = resolve_path(args.out_anomalies, PROJECT_ROOT) if args.out_anomalies else artifacts_dir / "anomalies_top10.json"

    raw_server_runs = read_jsonl(artifacts_dir / "raw_server_runs.jsonl")
    raw_bench_path = artifacts_dir / "raw_llama_bench.jsonl"
    raw_bench_runs = read_jsonl(raw_bench_path) if raw_bench_path.is_file() else []
    canary_records = read_jsonl(artifacts_dir / "canary_outputs.jsonl")
    telemetry_summary = _summarize_telemetry(artifacts_dir / "telemetry_1hz.csv")
    lifecycle_records = read_jsonl(artifacts_dir / "server_lifecycle.jsonl")

    model_infos = _resolve_aggregation_models(config, env_snapshot, raw_server_runs)
    info_by_id = {m["id"]: m for m in model_infos}

    measurements = [
        r for r in raw_server_runs
        if r.get("record_type") == "measurement" and r.get("timed") is True
    ]
    failure_by_cell: dict[str, dict[str, Any]] = {}
    cell_summary_by_cell: dict[str, dict[str, Any]] = {}
    unavailable_records: list[dict[str, Any]] = []
    for r in raw_server_runs:
        rtype = r.get("record_type")
        if rtype == "cell_failure" and r.get("cell_id"):
            failure_by_cell[r["cell_id"]] = r
        elif rtype == "cell_summary" and r.get("cell_id"):
            cell_summary_by_cell[r["cell_id"]] = r
        elif rtype == "model_unavailable":
            unavailable_records.append(r)
    for r in canary_records:
        if r.get("record_type") == "canary_skipped" and r.get("status") == "model_unavailable":
            unavailable_records.append({
                "record_type": "model_unavailable",
                "model_id": r.get("model_id"),
                "reason": r.get("reason"),
                "source": "canary",
            })

    measurements_by_key: dict[tuple, list[dict[str, Any]]] = {}
    for r in measurements:
        key = (
            r.get("model_id"), r.get("suite"), int(r.get("context_tokens")),
            r.get("kv_precision"),
        )
        measurements_by_key.setdefault(key, []).append(r)

    measurement_cfg = config.get("measurement", {})
    contexts = [int(c) for c in measurement_cfg.get("contexts", [1000, 8000, 32000])]
    kv_a = str(measurement_cfg.get("suite_a_kv_precision", "FP16"))
    kv_b = str(measurement_cfg.get("suite_b_kv_precision", "Q8_0"))
    ctx_b = int(measurement_cfg.get("suite_b_context", 32000))

    cells: list[dict[str, Any]] = []
    for model_cfg in config.get("models", []):
        info = info_by_id[model_cfg["id"]]
        for ctx in contexts:
            rows = measurements_by_key.get((model_cfg["id"], "A", ctx, kv_a), [])
            cells.append(_aggregate_cell(
                config=config, model_cfg=model_cfg, model_info=info, suite="A",
                context_tokens=ctx, kv_precision=kv_a, rows=rows,
                raw_records=raw_server_runs, failure_by_cell=failure_by_cell,
                cell_summary_by_cell=cell_summary_by_cell,
            ))
        rows_b = measurements_by_key.get((model_cfg["id"], "B", ctx_b, kv_b), [])
        cells.append(_aggregate_cell(
            config=config, model_cfg=model_cfg, model_info=info, suite="B",
            context_tokens=ctx_b, kv_precision=kv_b, rows=rows_b,
            raw_records=raw_server_runs, failure_by_cell=failure_by_cell,
            cell_summary_by_cell=cell_summary_by_cell,
        ))

    # Model summaries
    models_out = []
    for model_cfg, info in zip(config.get("models", []), model_infos):
        weights = info.get("weights") or {}
        model_cells = [c for c in cells if c["model_id"] == model_cfg["id"]]
        models_out.append({
            "id": model_cfg["id"],
            "label": model_cfg.get("label"),
            "slot": model_cfg.get("slot"),
            "configured_architecture": model_cfg.get("architecture"),
            "architecture": info.get("architecture") or model_cfg.get("architecture"),
            "quant": model_cfg.get("quant"),
            "path": info.get("path"),
            "exists": info.get("exists"),
            "size_bytes": info.get("size_bytes"),
            "status": info.get("status"),
            "reason": info.get("unavailable_reason"),
            "total_gb": _r6(info.get("total_gb")),
            "active_gb": _r6(info.get("active_gb")),
            "active_source": info.get("active_source"),
            "weight_bytes_total": weights.get("total_bytes"),
            "weight_bytes_active": weights.get("active_bytes"),
            "active_fraction": _r6(weights.get("active_fraction")),
            "expert_count": info.get("expert_count"),
            "expert_used_count": info.get("expert_used_count"),
            "parameter_count": info.get("parameter_count") or (info.get("gguf") or {}).get("parameter_count"),
            "weights": weights,
            "estimated_total_gb": model_cfg.get("estimated_total_gb"),
            "estimated_active_gb": model_cfg.get("estimated_active_gb"),
            "estimated_peak_unified_gb": model_cfg.get("estimated_peak_unified_gb"),
            "static_validation": info.get("static"),
            "cells_ok": sum(1 for c in model_cells if c["status"] == "ok"),
            "cells_unavailable": sum(1 for c in model_cells if c["status"] == "model_unavailable"),
            "cells_failed": sum(1 for c in model_cells if c["status"] == "failed"),
            "cells_missing": sum(1 for c in model_cells if c["status"] == "missing_data"),
        })

    canary_summary = _summarize_canary(canary_records)
    prefix_trap_summary = _summarize_prefix_trap(raw_server_runs)

    # Audit checks (Traps #1-#4 + extras)
    ok_cells = [c for c in cells if c["status"] == "ok"]
    warmup_fail_cells = [c["run_id"] for c in ok_cells if not (
        c.get("warmup_performed") and c.get("warmup_excluded") and c.get("warmup_record_count", 0) >= 1
    )]
    warmup_bad_measurements = [
        r.get("run_id") for r in measurements
        if r.get("phase") == "warmup" or r.get("timed") is not True or r.get("warmup_excluded") is not True
        or r.get("warmup_performed") is not True
    ]
    warmup_excluded = bool(
        len(ok_cells) > 0 and not warmup_fail_cells and not warmup_bad_measurements
    )

    prompt_fail_cells = [c["run_id"] for c in ok_cells if not c.get("prompt_uniqueness_verified")]
    cache_hits = [r.get("run_id") for r in measurements if r.get("cache_n") not in (None, 0)]
    prompt_uniqueness_verified = bool(
        len(ok_cells) > 0 and not prompt_fail_cells and not cache_hits
    )

    offload_bad_rows = [
        f"{r.get('run_id')}:rep{r.get('repeat')}" for r in measurements
        if not (r.get("gpu_offload_100pct") is True and r.get("gpu_layers_offloaded") == r.get("gpu_layers_total"))
    ]
    gpu_offload_100pct = bool(len(measurements) > 0 and not offload_bad_rows)
    context_bad_rows = [
        f"{r.get('run_id')}:rep{r.get('repeat')}" for r in measurements
        if not r.get("context_verified")
    ]
    context_size_verified = bool(len(measurements) > 0 and not context_bad_rows)

    moe_details = []
    moe_ids = [
        m["id"] for m in models_out
        if m.get("configured_architecture") == "moe"
        or (m.get("weights") or {}).get("model_type") == "moe"
        or (m.get("expert_count") or 0) > 1
    ]
    moe_ok = bool(moe_ids)
    moe_measured_cells = 0
    available_moe_evaluated = 0
    for mid in moe_ids:
        m = next(x for x in models_out if x["id"] == mid)
        if m.get("status") != "available":
            moe_details.append({
                "model_id": mid,
                "status": m.get("status"),
                "reason": m.get("reason"),
                "measured_cells": 0,
                "note": "skipped from active-GB audit: model_unavailable (no measured cells)",
            })
            continue
        available_moe_evaluated += 1
        weights = m.get("weights") or {}
        active_gb = _finite_or_none(m.get("active_gb"))
        total_gb = _finite_or_none(m.get("total_gb"))
        source = m.get("active_source")
        metadata_ok = bool(
            active_gb is not None and total_gb is not None and active_gb < total_gb
            and source and "expert" in str(source)
        )
        m_cells = [c for c in ok_cells if c["model_id"] == mid]
        cell_ok = True
        for c in m_cells:
            moe_measured_cells += 1
            if not (c.get("active_gb") is not None and c.get("active_gb") < c.get("total_gb", 0)):
                cell_ok = False
            expected_bw = compute_bw_metrics(
                active_gb, c.get("decode_tok_s"), total_gb, c.get("delta_kv_gb"),
                float(config.get("hardware", {}).get("nominal_bandwidth_gbs", NOMINAL_BW_GBS)),
            )
            if (c.get("bw_efficiency_pct") is not None and expected_bw["bw_efficiency_pct"] is not None
                    and abs(c["bw_efficiency_pct"] - expected_bw["bw_efficiency_pct"]) > 1e-3):
                cell_ok = False
        detail = {
            "model_id": mid,
            "status": m.get("status"),
            "active_gb": active_gb,
            "total_gb": total_gb,
            "active_source": source,
            "expert_count": m.get("expert_count"),
            "expert_used_count": m.get("expert_used_count"),
            "metadata_uses_active_weights": metadata_ok,
            "measured_cells": len(m_cells),
            "cells_use_active_gb": cell_ok,
        }
        if not metadata_ok:
            moe_ok = False
            detail["failure"] = "active_gb metadata unavailable or not using expert_used/expert_count"
        elif not m_cells:
            moe_ok = False
            detail["failure"] = "MoE model available but no measured cells; active-GB usage not empirically exercised"
        elif not cell_ok:
            moe_ok = False
            detail["failure"] = "measured MoE cell BW formula mismatch or active_gb >= total_gb"
        moe_details.append(detail)
    if not moe_ids:
        moe_ok = False
        moe_details.append({"failure": "no MoE model configured"})
    if moe_ids and available_moe_evaluated == 0:
        moe_ok = False
        moe_details.append({"failure": "all configured MoE models are model_unavailable; no active-GB audit possible"})
    moe_active_gb_used = bool(moe_ok and moe_measured_cells > 0)

    canary_no_loop = bool(
        canary_summary["total"] > 0 and canary_summary["failed"] == 0
        and all(
            (r.get("canary_checks") or {}).get("no_repetition_loop", True)
            for r in canary_records if r.get("record_type") == "canary"
        )
    )

    lifecycle_clean = bool(
        len(lifecycle_records) > 0
        and all(
            isinstance(r.get("stop_result"), dict)
            and (not r["stop_result"].get("was_running") or r["stop_result"].get("exit_code") is not None)
            for r in lifecycle_records
            if r.get("record_type") == "server_stop"
        )
        and any(r.get("record_type") == "server_stop" for r in lifecycle_records)
    )

    audit_checks = {
        "warmup_excluded": warmup_excluded,
        "prompt_uniqueness_verified": prompt_uniqueness_verified,
        "gpu_offload_100pct": gpu_offload_100pct,
        "moe_active_gb_used": bool(moe_active_gb_used),
        "context_size_verified": context_size_verified,
        "canary_no_repetition_loop": canary_no_loop,
        "server_lifecycle_clean": lifecycle_clean,
    }
    audit_details = {
        "warmup_excluded": {
            "cell_failures": warmup_fail_cells,
            "bad_measurement_records": warmup_bad_measurements,
            "warmup_records_total": sum(1 for r in raw_server_runs if r.get("record_type") == "warmup"),
            "measured_cells": len(ok_cells),
            "note": "Warm-up records (timed=false, phase=warmup) are excluded from all medians/stds.",
        },
        "prompt_uniqueness_verified": {
            "cell_failures": prompt_fail_cells,
            "cache_n_nonzero_runs": cache_hits,
            "ngram_n": int(measurement_cfg.get("prompt_ngram_n", 5)),
            "note": "Per-cell unique SHA-256 and 0% word n-gram overlap verified across repeats.",
        },
        "gpu_offload_100pct": {
            "bad_rows": offload_bad_rows,
            "measurement_rows": len(measurements),
            "note": "Verified from llama-server stderr: offloaded X/X layers to GPU (100%).",
        },
        "moe_active_gb_used": {
            "moe_models": moe_details,
            "note": "MoE BW efficiency must use active weights (expert_used_count/expert_count) not total file size.",
        },
        "context_size_verified": {
            "bad_rows": context_bad_rows,
            "note": "Parsed n_ctx_per_slot/n_ctx from stderr must be >= requested server context (32k -> 33280).",
        },
        "canary_no_repetition_loop": {
            "canary_total": canary_summary["total"],
            "canary_failed": canary_summary["failed"],
        },
        "server_lifecycle_clean": {
            "server_stop_records": sum(1 for r in lifecycle_records if r.get("record_type") == "server_stop"),
            "forced_kills": sum(
                1 for r in lifecycle_records
                if (r.get("stop_result") or {}).get("forced_kill")
            ),
            "note": "Only own Popen llama-server PIDs are terminated; see server_lifecycle.jsonl.",
        },
    }

    hypotheses = _evaluate_hypotheses(
        config=config, cells=cells, models_out=models_out,
        canary_summary=canary_summary,
    )

    trap_records = [
        r for r in raw_server_runs
        if r.get("record_type") in ("prefix_trap", "prefix_trap_skipped")
    ]
    anomalies = select_anomalies_top10(
        raw_records=raw_server_runs,
        cells=cells,
        canary_records=canary_records,
        trap_records=trap_records,
        unavailable_records=unavailable_records,
        limit=10,
    )

    metrics = {
        "experiment": config.get("experiment", "EXP-05"),
        "generated_at_utc": utc_now_iso(),
        "nominal_bandwidth_gbs": float(config.get("hardware", {}).get("nominal_bandwidth_gbs", NOMINAL_BW_GBS)),
        "seed": int(config.get("seed", 42)),
        "config_summary": {
            "contexts": contexts,
            "suite_a_kv_precision": kv_a,
            "suite_b_context": ctx_b,
            "suite_b_kv_precision": kv_b,
            "n_predict": int(measurement_cfg.get("n_predict", 256)),
            "repeats": int(measurement_cfg.get("repeats", 3)),
            "warmup": measurement_cfg.get("warmup"),
            "generation": measurement_cfg.get("generation"),
        },
        "models": models_out,
        "cells": cells,
        "audit_checks": audit_checks,
        "audit_details": audit_details,
        "hypotheses": hypotheses,
        "canary_summary": canary_summary,
        "prefix_trap_summary": prefix_trap_summary,
        "telemetry_summary": telemetry_summary,
        "data_sources": {
            "artifacts_dir": str(artifacts_dir),
            "raw_server_runs_records": len(raw_server_runs),
            "measurement_records": len(measurements),
            "raw_llama_bench_records": len(raw_bench_runs),
            "canary_records": len(canary_records),
            "server_lifecycle_records": len(lifecycle_records),
            "env_snapshot_present": env_snapshot is not None,
        },
        "deviations": config.get("deviations", []),
    }
    write_json(out_metrics, metrics)
    write_json(out_anomalies, anomalies)
    print(f"metrics written: {out_metrics}")
    print(f"anomalies written: {out_anomalies} (count={len(anomalies)})")
    print(f"audit_checks={audit_checks}")
    print("models: " + ", ".join(
        f"{m['id']}={m['status']}({m['cells_ok']} cells)" for m in models_out
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
