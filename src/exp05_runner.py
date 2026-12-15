"""Shared measurement orchestration for EXP-05 scripts 01 and 02.

Handles model static validation, memory headroom guard, llama-server cell
lifecycle (finally cleanup), warm-up exclusion, unique prompts, timing/memory
collection, contention tagging, canary evaluation and prefix-trap probing.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

from exp05_gguf import model_static_availability
from exp05_metrics import (
    CONTENTION_THRESHOLD_PCT,
    append_jsonl,
    classify_contention,
    format_context_tag,
    read_json,
    read_jsonl,
    resolve_path,
)
from exp05_prompts import (
    PromptGenerator,
    pairwise_ngram_overlap,
    verify_prompt_uniqueness,
)
from exp05_server import (
    CompletionError,
    LlamaServer,
    ServerStartError,
    is_port_free,
    server_context_for,
    validate_host_port,
)
from exp05_telemetry import (
    TelemetrySampler,
    get_process_rss_gb,
    query_nvidia_smi,
    read_meminfo_gib,
    utc_now_iso,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    return read_json(path)


def artifacts_dir_from(config: dict[str, Any], cli_value: str | None = None) -> Path:
    if cli_value:
        return resolve_path(cli_value, PROJECT_ROOT)
    return resolve_path(config.get("paths", {}).get("artifacts_dir", "artifacts"), PROJECT_ROOT)


def load_env_snapshot(artifacts_dir: Path) -> dict[str, Any] | None:
    p = artifacts_dir / "env_snapshot.json"
    if not p.is_file():
        return None
    try:
        return read_json(p)
    except Exception:
        return None


def _compact_gguf_report(info: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "path", "exists", "size_bytes", "valid_header", "metadata_complete",
        "tensors_complete", "header_error", "version", "tensor_count", "kv_count",
        "architecture", "model_name", "expert_count", "expert_used_count",
        "parameter_count", "alignment", "tensor_count_read", "tensor_bytes_total",
        "expert_tensor_count", "expert_tensor_bytes", "dense_tensor_bytes",
        "unknown_tensor_types", "data_start", "required_file_size", "truncated",
        "truncation_detail", "status", "reason", "static_valid", "loadable_static",
        "weights", "metadata",
    ]
    return {k: info.get(k) for k in keys if k in info}


def resolve_model_info(
    model_cfg: dict[str, Any],
    config: dict[str, Any],
    project_root: Path = PROJECT_ROOT,
    env_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate model static availability and derive exact weight metadata."""
    path = resolve_path(model_cfg["path"], project_root)
    min_bytes = int(config.get("hardware", {}).get("min_model_bytes", 100_000_000))
    info = model_static_availability(path, min_bytes=min_bytes)
    weights = info.get("weights") or {}
    status = "available" if info.get("available_static") else "model_unavailable"
    reason = info.get("unavailable_reason")

    # Honor preflight load-check failure/success if snapshot matches this path/size.
    if env_snapshot:
        for entry in env_snapshot.get("models", []):
            if entry.get("id") != model_cfg.get("id"):
                continue
            entry_path = entry.get("path")
            if entry_path and os.path.expanduser(str(entry_path)) != str(info.get("path", path)):
                continue
            entry_size = entry.get("size_bytes")
            if entry_size is not None and info.get("size_bytes") is not None and entry_size != info.get("size_bytes"):
                continue  # stale snapshot
            load_check = entry.get("load_check") or {}
            if load_check.get("performed") and not load_check.get("ok", False):
                status = "model_unavailable"
                reason = (
                    "preflight_load_check_failed: "
                    + str(load_check.get("reason") or "llama-server load/health failed")
                )
            elif status == "model_unavailable" and entry.get("status") == "model_unavailable" and entry.get("unavailable_reason"):
                reason = entry.get("unavailable_reason")
            break

    active_gb = weights.get("active_gb")
    total_gb = weights.get("total_gb")
    return {
        "id": model_cfg["id"],
        "label": model_cfg.get("label"),
        "slot": model_cfg.get("slot"),
        "requested_architecture": model_cfg.get("architecture"),
        "quant": model_cfg.get("quant"),
        "path": str(path),
        "exists": info.get("exists"),
        "size_bytes": info.get("size_bytes"),
        "status": status,
        "available": status == "available",
        "unavailable_reason": reason,
        "reason": reason,
        "architecture": info.get("architecture"),
        "model_name": info.get("model_name"),
        "total_gb": total_gb,
        "active_gb": active_gb,
        "weights": weights,
        "active_source": weights.get("active_source"),
        "expert_count": info.get("expert_count"),
        "expert_used_count": info.get("expert_used_count"),
        "static": {
            "valid_header": info.get("valid_header"),
            "static_valid": info.get("static_valid"),
            "truncated": info.get("truncated"),
            "truncation_detail": info.get("truncation_detail"),
            "status": info.get("status"),
            "reason": info.get("reason"),
        },
        "gguf": _compact_gguf_report(info),
    }


def check_memory_headroom(model_cfg: dict[str, Any] | None, config: dict[str, Any]) -> dict[str, Any]:
    mem = read_meminfo_gib()
    available = mem.get("mem_available_gib")
    hw = config.get("hardware", {})
    min_mem = float(hw.get("min_mem_available_gib", 45.0))
    headroom = float(hw.get("model_headroom_gib", 8.0))
    est_peak = float((model_cfg or {}).get("estimated_peak_unified_gb", 0.0) or 0.0)
    required = max(min_mem, est_peak + headroom)
    if available is None:
        return {
            "ok": True,
            "status": "unknown_meminfo_unavailable",
            "mem_available_gib": None,
            "required_gib": required,
            "min_mem_available_gib": min_mem,
            "estimated_peak_gb": est_peak,
            "headroom_gib": headroom,
        }
    ok = available >= required
    return {
        "ok": bool(ok),
        "status": "ok" if ok else "insufficient_memory_headroom",
        "mem_available_gib": available,
        "required_gib": required,
        "min_mem_available_gib": min_mem,
        "estimated_peak_gb": est_peak,
        "headroom_gib": headroom,
    }


def make_cell_id(model_cfg: dict[str, Any], context_tokens: int, kv_precision: str, suite: str) -> str:
    ctx_tag = format_context_tag(context_tokens)
    if suite.upper() == "B":
        prefix = model_cfg.get("suite_b_prefix", f"B{model_cfg.get('id', 'X')}")
        return f"{prefix}-{ctx_tag}-q8"
    prefix = model_cfg.get("run_prefix", f"A{model_cfg.get('id', 'X')}")
    return f"{prefix}-{ctx_tag}"


def get_server_bin(config: dict[str, Any], project_root: Path = PROJECT_ROOT, override: str | None = None) -> Path:
    if override:
        return resolve_path(override, project_root)
    bin_dir = resolve_path(
        config.get("paths", {}).get("llama_cpp_bin_dir", "~/llama.cpp/build/bin"),
        project_root,
    )
    return bin_dir / "llama-server"


def get_bench_bin(config: dict[str, Any], project_root: Path = PROJECT_ROOT, override: str | None = None) -> Path:
    if override:
        return resolve_path(override, project_root)
    bin_dir = resolve_path(
        config.get("paths", {}).get("llama_cpp_bin_dir", "~/llama.cpp/build/bin"),
        project_root,
    )
    return bin_dir / "llama-bench"


def _external_baseline(
    threshold_pct: float = CONTENTION_THRESHOLD_PCT,
) -> tuple[dict[str, Any], list[float]]:
    """Sample external GPU utilization while our own server is not running."""
    vals: list[float] = []
    for i in range(3):
        q = query_nvidia_smi()
        if q is None:
            break
        v = q.get("gpu_util_pct")
        if v is not None and math.isfinite(float(v)):
            vals.append(float(v))
        if i < 2:
            time.sleep(0.2)
    summary = classify_contention(vals, threshold_pct)
    return summary, vals


def contention_for_run(
    telemetry: TelemetrySampler | None,
    run_id: str,
    baseline_values: list[float] | None,
    threshold_pct: float = CONTENTION_THRESHOLD_PCT,
) -> dict[str, Any]:
    vals: list[float] = []
    if baseline_values:
        vals.extend(float(v) for v in baseline_values if v is not None and math.isfinite(float(v)))
    if telemetry is not None:
        vals.extend(telemetry.get_external_values(run_id))
    summary = classify_contention(vals, threshold_pct)
    summary["baseline_sample_count"] = len(baseline_values or [])
    return summary


def _set_telemetry_context(
    telemetry: TelemetrySampler | None,
    run_id: str,
    server: LlamaServer | None,
) -> None:
    if telemetry is None:
        return
    telemetry.set_run_id(run_id)
    if server is not None and server.pid:
        telemetry.set_our_pids({server.pid})
        telemetry.set_own_active_fn(lambda s=server: bool(s.own_request_active))
    else:
        telemetry.set_our_pids(set())
        telemetry.set_own_active_fn(None)
    try:
        telemetry.sample_once()
    except Exception:
        pass


def _prompt_overlap_vs_prior(prior_texts: list[str], new_text: str, n: int) -> tuple[bool, float]:
    if not prior_texts:
        return True, 0.0
    pairs = pairwise_ngram_overlap(prior_texts + [new_text], n)
    last_idx = len(prior_texts)
    overlaps = [p for p in pairs if last_idx in p["pair"]]
    max_pct = max((p["overlap_pct"] for p in overlaps), default=0.0)
    hashes_ok = True
    return hashes_ok and max_pct == 0.0, float(max_pct)


def _generate_prompt(
    generator: PromptGenerator,
    server: LlamaServer,
    context_tokens: int,
    seed_material: str,
    config: dict[str, Any],
    salt: str = "",
) -> dict[str, Any]:
    measurement = config.get("measurement", {})
    max_attempts = int(measurement.get("prompt_max_tokenize_attempts", 4))
    return generator.generate_prompt(
        context_tokens,
        seed_material,
        salt=salt,
        tokenize_fn=server.tokenize,
        max_tokenize_attempts=max_attempts,
        tolerance_ratio=0.01,
    )


def run_measurement_cell(
    *,
    config: dict[str, Any],
    model_cfg: dict[str, Any],
    model_info: dict[str, Any],
    generator: PromptGenerator,
    suite: str,
    context_tokens: int,
    kv_precision: str,
    artifacts_dir: Path,
    raw_jsonl_path: Path,
    server_bin: Path,
    port: int,
    telemetry: TelemetrySampler | None,
    log_dir: Path,
    repeats_override: int | None = None,
    generation_override: dict[str, Any] | None = None,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Run warm-up + timed repeats for one (model, context, kv) cell.

    Returns dict with status: ok | server_start_failed | cell_failed | skipped_memory.
    Never kills external processes; llama-server is always stopped in finally.
    """
    validate_host_port(
        config.get("ports", {}).get("server_host", "127.0.0.1"),
        port,
        config,
    )
    cell_id = make_cell_id(model_cfg, context_tokens, kv_precision, suite)
    measurement_cfg = config.get("measurement", {})
    n_predict = int(measurement_cfg.get("n_predict", 256))
    repeats = int(repeats_override if repeats_override is not None else measurement_cfg.get("repeats", 3))
    warmup_cfg = measurement_cfg.get("warmup", {})
    warmup_prompt_tokens = int(warmup_cfg.get("prompt_tokens", 100))
    warmup_n_predict = int(warmup_cfg.get("n_predict", 50))
    gen_cfg = dict(measurement_cfg.get("generation", {}))
    if generation_override:
        gen_cfg.update(generation_override)
    seed = int(gen_cfg.get("seed", 42))
    temperature = float(gen_cfg.get("temperature", 0.0))
    top_k = int(gen_cfg.get("top_k", 1))
    top_p = float(gen_cfg.get("top_p", 1.0))
    threshold = float(config.get("hardware", {}).get("contention_threshold_pct", CONTENTION_THRESHOLD_PCT))
    ngram_n = int(measurement_cfg.get("prompt_ngram_n", 5))
    server_ctx = server_context_for(context_tokens, config)

    # Hard pre-run guard (also enforced by preflight)
    guard = check_memory_headroom(model_cfg, config)
    if not guard["ok"]:
        failure = {
            "record_type": "cell_failure",
            "failure_kind": "insufficient_memory_headroom",
            "run_id": cell_id,
            "cell_id": cell_id,
            "suite": suite,
            "model_id": model_cfg["id"],
            "context_tokens": int(context_tokens),
            "kv_precision": kv_precision,
            "reason": (
                f"MemAvailable {guard['mem_available_gib']:.2f} GiB < required "
                f"{guard['required_gib']:.2f} GiB"
            ),
            "memory_guard": guard,
            "ts_iso": utc_now_iso(),
        }
        append_jsonl(raw_jsonl_path, failure)
        return {"status": "skipped_memory", "cell_id": cell_id, "reason": failure["reason"], "records": []}

    if not is_port_free("127.0.0.1", port):
        failure = {
            "record_type": "cell_failure",
            "failure_kind": "port_not_free",
            "run_id": cell_id,
            "cell_id": cell_id,
            "suite": suite,
            "model_id": model_cfg["id"],
            "context_tokens": int(context_tokens),
            "kv_precision": kv_precision,
            "reason": f"port 127.0.0.1:{port} is not free; refusing to touch external listener",
            "ts_iso": utc_now_iso(),
        }
        append_jsonl(raw_jsonl_path, failure)
        return {"status": "port_not_free", "cell_id": cell_id, "reason": failure["reason"], "records": []}

    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{cell_id}.log"
    lifecycle_path = artifacts_dir / "server_lifecycle.jsonl"
    server = LlamaServer(
        server_bin=server_bin,
        model_path=model_info["path"],
        config=config,
        context_tokens=context_tokens,
        kv_precision=kv_precision,
        port=port,
        host="127.0.0.1",
        log_path=log_path,
        startup_timeout=float(config.get("server", {}).get("startup_timeout_s", 600)),
    )
    baseline_summary, baseline_vals = _external_baseline()
    records: list[dict[str, Any]] = []
    try:
        try:
            server.start()
        except ServerStartError as exc:
            return {
                "status": "server_start_failed",
                "cell_id": cell_id,
                "reason": str(exc),
                "records": [],
                "stop_result": server.stop(),
            }

        _set_telemetry_context(telemetry, cell_id, server)
        log_info = server.log_info()
        offload_pct = log_info.get("gpu_layers_offloaded_pct")
        offload_ok = bool(log_info.get("gpu_offload_100pct"))
        ctx_tokens_log = log_info.get("server_context_tokens")
        context_verified = bool(
            ctx_tokens_log is not None and int(ctx_tokens_log) >= int(server_ctx)
        )
        # Refresh log info once after health in case context lines flushed late.
        if ctx_tokens_log is None or not offload_ok:
            log_info = server.log_info()
            offload_pct = log_info.get("gpu_layers_offloaded_pct")
            offload_ok = bool(log_info.get("gpu_offload_100pct"))
            ctx_tokens_log = log_info.get("server_context_tokens")
            context_verified = bool(
                ctx_tokens_log is not None and int(ctx_tokens_log) >= int(server_ctx)
            )

        # ---- Warm-up (excluded from metrics, written with timed=false) ----------
        warmup_meta = _generate_prompt(
            generator, server, warmup_prompt_tokens,
            f"warmup|{model_cfg['id']}|{cell_id}", config,
        )
        try:
            warmup_res = server.measure(
                warmup_meta["text"], warmup_n_predict,
                seed=seed, temperature=temperature, top_k=top_k, top_p=top_p,
                cache_prompt=False,
            )
        except CompletionError as exc:
            failure = {
                "record_type": "cell_failure",
                "failure_kind": "warmup_completion_failed",
                "run_id": cell_id,
                "cell_id": cell_id,
                "suite": suite,
                "model_id": model_cfg["id"],
                "context_tokens": int(context_tokens),
                "kv_precision": kv_precision,
                "reason": str(exc),
                "ts_iso": utc_now_iso(),
            }
            append_jsonl(raw_jsonl_path, failure)
            return {"status": "cell_failed", "cell_id": cell_id, "reason": str(exc), "records": []}
        warmup_record = {
            "record_type": "warmup",
            "timed": False,
            "phase": "warmup",
            "warmup_excluded": True,
            "run_id": f"{cell_id}-warmup",
            "cell_id": cell_id,
            "suite": suite,
            "model_id": model_cfg["id"],
            "context_tokens": int(context_tokens),
            "kv_precision": kv_precision,
            "prompt_target_tokens": warmup_prompt_tokens,
            "prompt_n": warmup_res["prompt_n"],
            "prompt_ms": warmup_res["prompt_ms"],
            "predicted_n": warmup_res["predicted_n"],
            "predicted_ms": warmup_res["predicted_ms"],
            "predicted_per_second": warmup_res["predicted_per_second"],
            "prompt_per_second": warmup_res["prompt_per_second"],
            "cache_n": warmup_res.get("cache_n"),
            "request_wall_ms": warmup_res["request_wall_ms"],
            "prompt_sha256": warmup_meta["sha256"],
            "ts_iso": utc_now_iso(),
        }
        append_jsonl(raw_jsonl_path, warmup_record)
        if telemetry is not None:
            telemetry.sample_once()

        prior_prompts: list[str] = []
        prior_hashes: set[str] = set()
        prompt_metas: list[dict[str, Any]] = []
        cell_base_rss_gb = get_process_rss_gb(server.pid)

        for rep in range(1, repeats + 1):
            seed_material = f"{model_cfg['id']}|{cell_id}|rep{rep}"
            prompt_meta = _generate_prompt(generator, server, context_tokens, seed_material, config)
            prompt_text = prompt_meta["text"]
            unique_ok, max_overlap = _prompt_overlap_vs_prior(prior_prompts, prompt_text, ngram_n)
            hash_unique = prompt_meta["sha256"] not in prior_hashes
            unique_ok = bool(unique_ok and hash_unique)
            prior_prompts.append(prompt_text)
            prior_hashes.add(prompt_meta["sha256"])
            prompt_metas.append({
                "sha256": prompt_meta["sha256"],
                "text": prompt_text,
                "word_count": prompt_meta["word_count"],
                "target_tokens": prompt_meta["target_tokens"],
                "tokenizer_count": prompt_meta["tokenizer_count"],
                "tokenize_attempts": prompt_meta["tokenize_attempts"],
            })

            base_mem_gb = get_process_rss_gb(server.pid)
            mem_before = read_meminfo_gib()
            gpu_before = query_nvidia_smi()
            try:
                res = server.measure(
                    prompt_text, n_predict,
                    seed=seed, temperature=temperature, top_k=top_k, top_p=top_p,
                    cache_prompt=False,
                )
            except CompletionError as exc:
                failure = {
                    "record_type": "cell_failure",
                    "failure_kind": "completion_failed",
                    "run_id": cell_id,
                    "cell_id": cell_id,
                    "suite": suite,
                    "model_id": model_cfg["id"],
                    "context_tokens": int(context_tokens),
                    "kv_precision": kv_precision,
                    "repeat": rep,
                    "reason": str(exc),
                    "ts_iso": utc_now_iso(),
                }
                append_jsonl(raw_jsonl_path, failure)
                return {
                    "status": "cell_failed",
                    "cell_id": cell_id,
                    "reason": str(exc),
                    "records": records,
                }
            peak_mem_gb = get_process_rss_gb(server.pid)
            mem_after = read_meminfo_gib()
            gpu_after = query_nvidia_smi()
            if base_mem_gb is None:
                base_mem_gb = cell_base_rss_gb
            delta_kv_proc_gb = None
            if base_mem_gb is not None and peak_mem_gb is not None:
                delta_kv_proc_gb = max(0.0, float(peak_mem_gb) - float(base_mem_gb))
            gpu_mem_before_gb = None
            gpu_mem_after_gb = None
            gpu_mem_delta_gb = None
            if gpu_before and gpu_after:
                gb0 = gpu_before.get("gpu_mem_used_mib")
                gb1 = gpu_after.get("gpu_mem_used_mib")
                if gb0 is not None:
                    gpu_mem_before_gb = float(gb0) / 1024.0
                if gb1 is not None:
                    gpu_mem_after_gb = float(gb1) / 1024.0
                if gb0 is not None and gb1 is not None:
                    gpu_mem_delta_gb = max(0.0, (float(gb1) - float(gb0)) / 1024.0)
            # Prefer process RSS delta; on unified-memory Spark GPU allocations may
            # not lift RSS, so fall back to net nvidia-smi memory delta when positive.
            if delta_kv_proc_gb is not None and delta_kv_proc_gb > 0:
                delta_kv_gb = delta_kv_proc_gb
                delta_kv_source = "proc_rss_delta"
            elif gpu_mem_delta_gb is not None and gpu_mem_delta_gb > 0:
                delta_kv_gb = gpu_mem_delta_gb
                delta_kv_source = "gpu_mem_delta"
            elif delta_kv_proc_gb is not None:
                delta_kv_gb = delta_kv_proc_gb
                delta_kv_source = "proc_rss_delta_zero_or_none"
            else:
                delta_kv_gb = None
                delta_kv_source = "unavailable"
            contention = contention_for_run(telemetry, cell_id, baseline_vals, threshold)
            if telemetry is not None:
                try:
                    telemetry.sample_once()
                except Exception:
                    pass

            rec = {
                "record_type": "measurement",
                "timed": True,
                "phase": "measurement",
                "suite": suite,
                "run_id": cell_id,
                "cell_id": cell_id,
                "model_id": model_cfg["id"],
                "model_label": model_cfg.get("label"),
                "model_path": model_info["path"],
                "model_architecture": model_info.get("architecture") or model_cfg.get("architecture"),
                "model_quant": model_cfg.get("quant"),
                "context_tokens": int(context_tokens),
                "kv_precision": kv_precision,
                "repeat": rep,
                "repeats_planned": repeats,
                "seed": seed,
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
                "n_predict": n_predict,
                "prompt_target_tokens": int(context_tokens),
                "prompt_word_count": prompt_meta["word_count"],
                "prompt_tokenizer_count": prompt_meta["tokenizer_count"],
                "prompt_tokenize_attempts": prompt_meta["tokenize_attempts"],
                "prompt_n": res["prompt_n"],
                "prompt_ms": res["prompt_ms"],
                "prompt_per_second": res["prompt_per_second"],
                "predicted_n": res["predicted_n"],
                "predicted_ms": res["predicted_ms"],
                "predicted_per_second": res["predicted_per_second"],
                "cache_n": res.get("cache_n"),
                "raw_timings": res.get("raw_timings"),
                "ttft_ms": res["ttft_ms"],
                "prefill_tok_s": res["prefill_tok_s"],
                "decode_tok_s": res["decode_tok_s"],
                "request_wall_ms": res["request_wall_ms"],
                "prompt_sha256": prompt_meta["sha256"],
                "prompt_preview": prompt_meta["preview"],
                "prompt_unique_vs_prior": unique_ok,
                "prompt_hash_unique_vs_prior": hash_unique,
                "prompt_max_overlap_pct_vs_prior": max_overlap,
                "prompt_ngram_n": ngram_n,
                "base_mem_gb": base_mem_gb,
                "peak_mem_gb": peak_mem_gb,
                "delta_kv_gb": delta_kv_gb,
                "delta_kv_gb_source": delta_kv_source,
                "delta_kv_proc_rss_gb": delta_kv_proc_gb,
                "gpu_mem_before_gb": gpu_mem_before_gb,
                "gpu_mem_after_gb": gpu_mem_after_gb,
                "system_mem_before_gb": mem_before.get("mem_used_gib") * 1.073741824 if mem_before.get("mem_used_gib") is not None else None,
                "system_mem_after_gb": mem_after.get("mem_used_gib") * 1.073741824 if mem_after.get("mem_used_gib") is not None else None,
                "gpu_mem_delta_gb": gpu_mem_delta_gb,
                "gpu_layers_offloaded": log_info.get("gpu_layers_offloaded"),
                "gpu_layers_total": log_info.get("gpu_layers_total"),
                "gpu_layers_offloaded_pct": offload_pct,
                "gpu_offload_100pct": offload_ok,
                "server_context_requested": int(server_ctx),
                "server_context_tokens": ctx_tokens_log,
                "context_verified": context_verified,
                "warmup_performed": True,
                "warmup_excluded": True,
                "concurrent_ext_gpu_util_median_pct": contention.get("median_pct"),
                "concurrent_ext_gpu_util_max_pct": contention.get("max_pct"),
                "concurrent_ext_gpu_util_samples": contention.get("sample_count"),
                "pre_run_external_gpu_util_pct": baseline_summary.get("median_pct"),
                "contended": bool(contention["contended"]),
                "contention_status": contention.get("status"),
                "contended_threshold_pct": threshold,
                "backend": "llama-server",
                "model_active_gb": model_info.get("active_gb"),
                "model_total_gb": model_info.get("total_gb"),
                "model_active_source": model_info.get("active_source"),
                "server_log": str(log_path),
                "ts_iso": utc_now_iso(),
            }
            append_jsonl(raw_jsonl_path, rec)
            records.append(rec)

        # Record cell-level prompt uniqueness verification metadata in a summary record.
        if prompt_metas:
            verif = verify_prompt_uniqueness(
                [{"sha256": m["sha256"], "text": m["text"]} for m in prompt_metas],
                n=ngram_n,
            )
            append_jsonl(raw_jsonl_path, {
                "record_type": "cell_summary",
                "cell_id": cell_id,
                "suite": suite,
                "model_id": model_cfg["id"],
                "context_tokens": int(context_tokens),
                "kv_precision": kv_precision,
                "prompt_uniqueness": {
                    "verified": verif["verified"],
                    "hashes_unique": verif["hashes_unique"],
                    "ngram_n": ngram_n,
                    "shared_ngrams": verif["shared_ngrams"],
                    "max_pairwise_overlap_pct": verif["max_pairwise_overlap_pct"],
                },
                "repeats": len(prompt_metas),
                "ts_iso": utc_now_iso(),
            })
        return {
            "status": "ok",
            "cell_id": cell_id,
            "records": records,
            "offload_ok": offload_ok,
            "context_verified": context_verified,
        }
    finally:
        stop_result = server.stop()
        if telemetry is not None:
            telemetry.set_our_pids(set())
            telemetry.set_own_active_fn(None)
            try:
                telemetry.sample_once()
            except Exception:
                pass
            telemetry.set_run_id("idle")
        append_jsonl(lifecycle_path, {
            "record_type": "server_stop",
            "run_id": cell_id,
            "started": server.started_at is not None,
            "stop_result": stop_result,
            "ts_iso": utc_now_iso(),
        })


def evaluate_canary_output(
    output_text: str,
    expected_answer: str = "399",
    expected_format_token: str = "canary_ok",
) -> dict[str, Any]:
    text = output_text or ""
    stripped = text.strip()
    words = stripped.split()
    non_empty = len(stripped) > 0
    min_length_ok = len(stripped) >= 20 and len(words) >= 5
    # 4-gram repetition loop detector
    repetition_loop = False
    max_4gram_count = 0
    if len(words) >= 8:
        counts: dict[tuple[str, ...], int] = {}
        for i in range(len(words) - 3):
            g = tuple(words[i:i + 4])
            counts[g] = counts.get(g, 0) + 1
        max_4gram_count = max(counts.values()) if counts else 0
        total_ngrams = len(words) - 3
        if max_4gram_count >= 4 or (max_4gram_count >= 3 and max_4gram_count / max(1, total_ngrams) >= 0.25):
            repetition_loop = True
    # Character repetition loop (e.g. "aaaaaaaa...")
    char_loop = bool(re.search(r"(.)\1{39,}", stripped))
    if char_loop:
        repetition_loop = True
    expected_answer_present = expected_answer in text
    format_token_present = expected_format_token in text
    json_line_found = False
    for line in reversed(stripped.splitlines()):
        line_s = line.strip()
        if line_s.startswith("{") and line_s.endswith("}"):
            try:
                obj = json.loads(line_s)
                if isinstance(obj, dict):
                    json_line_found = True
                    break
            except Exception:
                pass
    pass_flag = bool(non_empty and min_length_ok and not repetition_loop)
    return {
        "non_empty": non_empty,
        "min_length_ok": min_length_ok,
        "no_repetition_loop": not repetition_loop,
        "max_4gram_count": max_4gram_count,
        "char_loop": char_loop,
        "contains_expected_answer": expected_answer_present,
        "contains_expected_format_token": format_token_present,
        "json_line_found": json_line_found,
        "canary_pass": pass_flag,
    }


def run_canary_cell(
    *,
    config: dict[str, Any],
    model_cfg: dict[str, Any],
    model_info: dict[str, Any],
    generator: PromptGenerator,
    kv_precision: str,
    artifacts_dir: Path,
    canary_jsonl_path: Path,
    raw_jsonl_path: Path,
    server_bin: Path,
    port: int,
    telemetry: TelemetrySampler | None,
    log_dir: Path,
) -> dict[str, Any]:
    """Run Suite C1 deterministic canary on one (model, kv precision)."""
    prompts_cfg = config.get("prompts", {})
    canary_cfg = prompts_cfg.get("canary", {})
    measurement_cfg = config.get("measurement", {})
    context_tokens = int(canary_cfg.get("context_tokens", 32000))
    n_predict = int(canary_cfg.get("n_predict", measurement_cfg.get("n_predict", 256)))
    gen_cfg = measurement_cfg.get("generation", {})
    seed = int(gen_cfg.get("seed", 42))
    temperature = float(gen_cfg.get("temperature", 0.0))
    top_k = int(gen_cfg.get("top_k", 1))
    top_p = float(gen_cfg.get("top_p", 1.0))
    warmup_cfg = measurement_cfg.get("warmup", {})
    warmup_prompt_tokens = int(warmup_cfg.get("prompt_tokens", 100))
    warmup_n_predict = int(warmup_cfg.get("n_predict", 50))
    threshold = float(config.get("hardware", {}).get("contention_threshold_pct", CONTENTION_THRESHOLD_PCT))
    run_id = f"{canary_cfg.get('id', 'C1-canary')}-{model_cfg['id']}-{kv_precision}"
    server_ctx = server_context_for(context_tokens, config)

    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{run_id}.log"
    server = LlamaServer(
        server_bin=server_bin,
        model_path=model_info["path"],
        config=config,
        context_tokens=context_tokens,
        kv_precision=kv_precision,
        port=port,
        host="127.0.0.1",
        log_path=log_path,
        startup_timeout=float(config.get("server", {}).get("startup_timeout_s", 600)),
    )
    baseline_summary, baseline_vals = _external_baseline()
    try:
        try:
            server.start()
        except ServerStartError as exc:
            rec = {
                "record_type": "canary_skipped",
                "status": "server_start_failed",
                "run_id": run_id,
                "model_id": model_cfg["id"],
                "kv_precision": kv_precision,
                "reason": str(exc),
                "ts_iso": utc_now_iso(),
            }
            append_jsonl(canary_jsonl_path, rec)
            return {"status": "server_start_failed", "run_id": run_id, "reason": str(exc)}
        _set_telemetry_context(telemetry, run_id, server)
        log_info = server.log_info()
        if log_info.get("server_context_tokens") is None:
            log_info = server.log_info()
        offload_ok = bool(log_info.get("gpu_offload_100pct"))
        ctx_tokens_log = log_info.get("server_context_tokens")
        context_verified = bool(ctx_tokens_log is not None and int(ctx_tokens_log) >= server_ctx)
        # Warm-up excluded
        warmup_meta = _generate_prompt(generator, server, warmup_prompt_tokens, f"warmup|{run_id}", config)
        try:
            server.measure(
                warmup_meta["text"], warmup_n_predict,
                seed=seed, temperature=temperature, top_k=top_k, top_p=top_p,
                cache_prompt=False,
            )
        except CompletionError as exc:
            rec = {
                "record_type": "canary_skipped",
                "status": "warmup_failed",
                "run_id": run_id,
                "model_id": model_cfg["id"],
                "kv_precision": kv_precision,
                "reason": str(exc),
                "ts_iso": utc_now_iso(),
            }
            append_jsonl(canary_jsonl_path, rec)
            return {"status": "warmup_failed", "run_id": run_id, "reason": str(exc)}

        canary_prompt = str(canary_cfg.get("prompt", "Reply with JSON {\"answer\": 399, \"format\": \"canary_ok\"}"))
        import hashlib
        prompt_sha = hashlib.sha256(canary_prompt.encode("utf-8")).hexdigest()
        try:
            res = server.measure(
                canary_prompt, n_predict,
                seed=seed, temperature=temperature, top_k=top_k, top_p=top_p,
                cache_prompt=False, keep_content=True,
            )
        except CompletionError as exc:
            rec = {
                "record_type": "canary_skipped",
                "status": "completion_failed",
                "run_id": run_id,
                "model_id": model_cfg["id"],
                "kv_precision": kv_precision,
                "reason": str(exc),
                "ts_iso": utc_now_iso(),
            }
            append_jsonl(canary_jsonl_path, rec)
            return {"status": "completion_failed", "run_id": run_id, "reason": str(exc)}
        content = res.get("content", "") or ""
        checks = evaluate_canary_output(
            content,
            expected_answer=str(canary_cfg.get("expected_answer", "399")),
            expected_format_token=str(canary_cfg.get("expected_format_token", "canary_ok")),
        )
        contention = contention_for_run(telemetry, run_id, baseline_vals, threshold)
        rec = {
            "record_type": "canary",
            "run_id": run_id,
            "model_id": model_cfg["id"],
            "model_path": model_info["path"],
            "kv_precision": kv_precision,
            "context_tokens": context_tokens,
            "prompt_id": canary_cfg.get("id", "C1-canary"),
            "prompt_sha256": prompt_sha,
            "prompt_template": "plain_completion_fixed_prompt",
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "seed": seed,
            "n_predict": n_predict,
            "output": content,
            "output_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            "output_word_count": len(content.split()),
            "prompt_n": res["prompt_n"],
            "prompt_ms": res["prompt_ms"],
            "prompt_per_second": res["prompt_per_second"],
            "predicted_n": res["predicted_n"],
            "predicted_ms": res["predicted_ms"],
            "predicted_per_second": res["predicted_per_second"],
            "cache_n": res.get("cache_n"),
            "raw_timings": res.get("raw_timings"),
            "ttft_ms": res["ttft_ms"],
            "prefill_tok_s": res["prefill_tok_s"],
            "decode_tok_s": res["decode_tok_s"],
            "request_wall_ms": res["request_wall_ms"],
            "canary_checks": checks,
            "canary_pass": checks["canary_pass"],
            "gpu_layers_offloaded": log_info.get("gpu_layers_offloaded"),
            "gpu_layers_total": log_info.get("gpu_layers_total"),
            "gpu_layers_offloaded_pct": log_info.get("gpu_layers_offloaded_pct"),
            "gpu_offload_100pct": offload_ok,
            "server_context_requested": int(server_ctx),
            "server_context_tokens": ctx_tokens_log,
            "context_verified": context_verified,
            "warmup_performed": True,
            "warmup_excluded": True,
            "concurrent_ext_gpu_util_median_pct": contention.get("median_pct"),
            "concurrent_ext_gpu_util_max_pct": contention.get("max_pct"),
            "pre_run_external_gpu_util_pct": baseline_summary.get("median_pct"),
            "contended": bool(contention["contended"]),
            "contended_threshold_pct": threshold,
            "server_log": str(log_path),
            "ts_iso": utc_now_iso(),
        }
        append_jsonl(canary_jsonl_path, rec)
        return {"status": "ok", "run_id": run_id, "record": rec}
    finally:
        stop_result = server.stop()
        if telemetry is not None:
            try:
                telemetry.sample_once()
            except Exception:
                pass
        _set_telemetry_context(telemetry, "idle", None)
        append_jsonl(artifacts_dir / "server_lifecycle.jsonl", {
            "record_type": "server_stop",
            "run_id": run_id,
            "started": server.started_at is not None,
            "stop_result": stop_result,
            "ts_iso": utc_now_iso(),
        })


def run_prefix_trap_cell(
    *,
    config: dict[str, Any],
    model_cfg: dict[str, Any],
    model_info: dict[str, Any],
    generator: PromptGenerator,
    artifacts_dir: Path,
    raw_jsonl_path: Path,
    server_bin: Path,
    port: int,
    telemetry: TelemetrySampler | None,
    log_dir: Path,
) -> dict[str, Any]:
    """Run Suite C2 prefix-cache negative control at 8k on qwen3-4b."""
    prompts_cfg = config.get("prompts", {})
    trap_cfg = prompts_cfg.get("prefix_trap", {})
    measurement_cfg = config.get("measurement", {})
    context_tokens = int(trap_cfg.get("context_tokens", 8000))
    kv_precision = str(trap_cfg.get("kv_precision", "FP16"))
    n_predict = int(trap_cfg.get("n_predict", measurement_cfg.get("n_predict", 256)))
    gen_cfg = measurement_cfg.get("generation", {})
    seed = int(gen_cfg.get("seed", 42))
    temperature = float(gen_cfg.get("temperature", 0.0))
    top_k = int(gen_cfg.get("top_k", 1))
    top_p = float(gen_cfg.get("top_p", 1.0))
    warmup_cfg = measurement_cfg.get("warmup", {})
    warmup_prompt_tokens = int(warmup_cfg.get("prompt_tokens", 100))
    warmup_n_predict = int(warmup_cfg.get("n_predict", 50))
    threshold = float(config.get("hardware", {}).get("contention_threshold_pct", CONTENTION_THRESHOLD_PCT))
    run_id = str(trap_cfg.get("id", "C2-prefix-trap"))
    server_ctx = server_context_for(context_tokens, config)

    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{run_id}.log"
    server = LlamaServer(
        server_bin=server_bin,
        model_path=model_info["path"],
        config=config,
        context_tokens=context_tokens,
        kv_precision=kv_precision,
        port=port,
        host="127.0.0.1",
        log_path=log_path,
        startup_timeout=float(config.get("server", {}).get("startup_timeout_s", 600)),
    )
    baseline_summary, baseline_vals = _external_baseline()
    records: list[dict[str, Any]] = []
    try:
        try:
            server.start()
        except ServerStartError as exc:
            append_jsonl(raw_jsonl_path, {
                "record_type": "prefix_trap_skipped",
                "run_id": run_id,
                "status": "server_start_failed",
                "reason": str(exc),
                "ts_iso": utc_now_iso(),
            })
            return {"status": "server_start_failed", "run_id": run_id, "reason": str(exc)}
        _set_telemetry_context(telemetry, run_id, server)
        log_info = server.log_info()
        if log_info.get("server_context_tokens") is None:
            log_info = server.log_info()
        offload_ok = bool(log_info.get("gpu_offload_100pct"))
        ctx_tokens_log = log_info.get("server_context_tokens")
        context_verified = bool(ctx_tokens_log is not None and int(ctx_tokens_log) >= server_ctx)
        # Warm-up excluded
        warmup_meta = _generate_prompt(generator, server, warmup_prompt_tokens, f"warmup|{run_id}", config)
        server.measure(
            warmup_meta["text"], warmup_n_predict,
            seed=seed, temperature=temperature, top_k=top_k, top_p=top_p,
            cache_prompt=False,
        )
        prompt_a = _generate_prompt(generator, server, context_tokens, f"{run_id}|unique-a", config)
        prompt_b = _generate_prompt(
            generator, server, context_tokens,
            str(trap_cfg.get("fluctuation_prompt_seed", "C2-prefix-trap-unique")),
            config,
        )
        calls = [
            ("unique_cold", prompt_a, False),
            ("identical_cold", prompt_b, False),
            ("identical_cache_warmup", prompt_b, True),
            ("identical_cache_hit_probe", prompt_b, True),
        ]
        for label, meta, cache_prompt in calls:
            res = server.measure(
                meta["text"], n_predict,
                seed=seed, temperature=temperature, top_k=top_k, top_p=top_p,
                cache_prompt=cache_prompt,
            )
            contention = contention_for_run(telemetry, run_id, baseline_vals, threshold)
            rec = {
                "record_type": "prefix_trap",
                "timed": False,
                "phase": "C2-prefix-trap",
                "suite": "C",
                "run_id": run_id,
                "call_label": label,
                "model_id": model_cfg["id"],
                "context_tokens": context_tokens,
                "kv_precision": kv_precision,
                "cache_prompt_requested": bool(cache_prompt),
                "n_predict": n_predict,
                "prompt_sha256": meta["sha256"],
                "prompt_word_count": meta["word_count"],
                "prompt_tokenizer_count": meta["tokenizer_count"],
                "prompt_n": res["prompt_n"],
                "prompt_ms": res["prompt_ms"],
                "prompt_per_second": res["prompt_per_second"],
                "predicted_n": res["predicted_n"],
                "predicted_ms": res["predicted_ms"],
                "predicted_per_second": res["predicted_per_second"],
                "cache_n": res.get("cache_n"),
                "raw_timings": res.get("raw_timings"),
                "ttft_ms": res["ttft_ms"],
                "prefill_tok_s": res["prefill_tok_s"],
                "decode_tok_s": res["decode_tok_s"],
                "request_wall_ms": res["request_wall_ms"],
                "gpu_layers_offloaded_pct": log_info.get("gpu_layers_offloaded_pct"),
                "gpu_offload_100pct": offload_ok,
                "server_context_requested": int(server_ctx),
                "server_context_tokens": ctx_tokens_log,
                "context_verified": context_verified,
                "warmup_performed": True,
                "warmup_excluded": True,
                "concurrent_ext_gpu_util_median_pct": contention.get("median_pct"),
                "concurrent_ext_gpu_util_max_pct": contention.get("max_pct"),
                "pre_run_external_gpu_util_pct": baseline_summary.get("median_pct"),
                "contended": bool(contention["contended"]),
                "contended_threshold_pct": threshold,
                "ts_iso": utc_now_iso(),
            }
            append_jsonl(raw_jsonl_path, rec)
            records.append(rec)
        return {"status": "ok", "run_id": run_id, "records": records}
    finally:
        stop_result = server.stop()
        if telemetry is not None:
            try:
                telemetry.sample_once()
            except Exception:
                pass
        _set_telemetry_context(telemetry, "idle", None)
        append_jsonl(artifacts_dir / "server_lifecycle.jsonl", {
            "record_type": "server_stop",
            "run_id": run_id,
            "started": server.started_at is not None,
            "stop_result": stop_result,
            "ts_iso": utc_now_iso(),
        })
