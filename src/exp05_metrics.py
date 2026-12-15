"""Parsing, math and schema helpers shared by EXP-05 scripts and tests."""
from __future__ import annotations

import json
import math
import re
import statistics
from pathlib import Path
from typing import Any, Iterable

NOMINAL_BW_GBS = 273.0
CONTENTION_THRESHOLD_PCT = 10.0
TELEMETRY_CORE_COLUMNS = [
    "ts_iso",
    "run_id",
    "mem_available_gib",
    "mem_used_gib",
    "proc_rss_gib",
    "gpu_util_pct",
    "gpu_mem_used_mib",
    "gpu_power_w",
]
# Documented Spark deviation: external GPU utilization must be logged at 1 Hz.
TELEMETRY_EXTRA_COLUMNS = ["external_gpu_util_pct"]
TELEMETRY_COLUMNS = TELEMETRY_CORE_COLUMNS + TELEMETRY_EXTRA_COLUMNS

MEASUREMENT_REQUIRED_FIELDS = [
    "record_type",
    "timed",
    "phase",
    "run_id",
    "model_id",
    "context_tokens",
    "kv_precision",
    "repeat",
    "ttft_ms",
    "prefill_tok_s",
    "decode_tok_s",
    "prompt_sha256",
    "gpu_layers_offloaded_pct",
    "contended",
    "warmup_excluded",
]


class TimingsParseError(ValueError):
    """Raised when a /completion response lacks usable timings."""


class BenchParseError(ValueError):
    """Raised when llama-bench JSON output cannot be parsed."""


def _finite_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _int_or_none(value: Any) -> int | None:
    num = _finite_number(value)
    if num is None:
        return None
    return int(num)


def parse_server_timings(payload: dict[str, Any]) -> dict[str, Any]:
    """Parse llama-server /completion non-streaming `timings` object.

    Expected fields: prompt_n, prompt_ms, prompt_per_second, predicted_n,
    predicted_ms, predicted_per_second, optional cache_n. Derives missing
    *_per_second values from n/ms and exposes normalized ttft/prefill/decode.
    """
    if not isinstance(payload, dict):
        raise TimingsParseError("completion payload is not a JSON object")
    timings = payload.get("timings")
    if not isinstance(timings, dict):
        # Some llama.cpp builds place timing fields at top level or use tokens_* counters.
        timings = {}
        if any(k in payload for k in ("prompt_ms", "prompt_n", "predicted_ms", "predicted_n")):
            timings = payload
    raw = dict(timings) if isinstance(timings, dict) else {}

    prompt_n = _int_or_none(raw.get("prompt_n"))
    prompt_ms = _finite_number(raw.get("prompt_ms"))
    prompt_per_second = _finite_number(raw.get("prompt_per_second"))
    predicted_n = _int_or_none(raw.get("predicted_n"))
    predicted_ms = _finite_number(raw.get("predicted_ms"))
    predicted_per_second = _finite_number(raw.get("predicted_per_second"))
    cache_n = _int_or_none(raw.get("cache_n"))

    # Fallbacks from top-level llama.cpp counters if timings is partial
    if prompt_n is None:
        prompt_n = _int_or_none(payload.get("tokens_evaluated"))
    if predicted_n is None:
        predicted_n = _int_or_none(payload.get("tokens_predicted"))

    if prompt_n is None or prompt_ms is None:
        raise TimingsParseError(
            "missing prompt_n/prompt_ms in /completion response timings"
        )
    if predicted_n is None or predicted_ms is None:
        raise TimingsParseError(
            "missing predicted_n/predicted_ms in /completion response timings"
        )
    if prompt_n < 0 or predicted_n < 0 or prompt_ms < 0 or predicted_ms < 0:
        raise TimingsParseError("negative timing values in /completion response")
    if prompt_ms == 0 and prompt_n > 0:
        raise TimingsParseError("prompt_ms is zero for non-empty prompt")
    if predicted_ms == 0 and predicted_n > 0:
        raise TimingsParseError("predicted_ms is zero for generated tokens")

    if prompt_per_second is None and prompt_ms > 0:
        prompt_per_second = prompt_n / (prompt_ms / 1000.0)
    if predicted_per_second is None and predicted_ms > 0:
        predicted_per_second = predicted_n / (predicted_ms / 1000.0)
    if prompt_per_second is None:
        prompt_per_second = 0.0
    if predicted_per_second is None:
        predicted_per_second = 0.0

    ttft_ms = prompt_ms
    prefill_tok_s = prompt_per_second
    decode_tok_s = predicted_per_second

    return {
        "prompt_n": int(prompt_n),
        "prompt_ms": float(prompt_ms),
        "prompt_per_second": float(prompt_per_second),
        "predicted_n": int(predicted_n),
        "predicted_ms": float(predicted_ms),
        "predicted_per_second": float(predicted_per_second),
        "cache_n": cache_n,
        "ttft_ms": float(ttft_ms),
        "prefill_tok_s": float(prefill_tok_s),
        "decode_tok_s": float(decode_tok_s),
        "raw_timings": raw,
    }


def parse_llama_bench_json(output: str | list | dict) -> list[dict[str, Any]]:
    """Parse llama-bench `-o json` output (array of entries) into normalized records.

    Supports JSON array, single object, or text containing a JSON array with
    leading/trailing log lines.
    """
    if isinstance(output, str):
        text = output.strip()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            # Extract the largest bracketed JSON array/object from mixed stdout/logs
            start = text.find("[")
            end = text.rfind("]")
            if start == -1 or end == -1 or end <= start:
                raise BenchParseError("no JSON array found in llama-bench output")
            try:
                parsed = json.loads(text[start:end + 1])
            except json.JSONDecodeError as exc:
                raise BenchParseError(f"invalid llama-bench JSON: {exc}") from exc
    else:
        parsed = output
    if isinstance(parsed, dict):
        entries = [parsed]
    elif isinstance(parsed, list):
        entries = parsed
    else:
        raise BenchParseError("llama-bench JSON must be an array or object")

    records: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise BenchParseError(f"llama-bench entry #{idx} is not an object")
        test = entry.get("test")
        avg_ts = _finite_number(entry.get("avg_ts"))
        std_ts = _finite_number(entry.get("stddev_ts"))
        if avg_ts is None:
            # Some builds use "tokens_per_second" or "avg_tps"
            avg_ts = _finite_number(
                entry.get("tokens_per_second", entry.get("avg_tps"))
            )
        if test is None or avg_ts is None:
            raise BenchParseError(
                f"llama-bench entry #{idx} missing test or avg_ts"
            )
        test_str = str(test)
        n_prompt = _int_or_none(entry.get("n_prompt"))
        n_gen = _int_or_none(entry.get("n_gen"))
        if n_prompt is None:
            if test_str.startswith("pp"):
                match = re.search(r"pp(\d+)", test_str)
                n_prompt = int(match.group(1)) if match else None
            else:
                n_prompt = 0
        if n_gen is None:
            if test_str.startswith("tg"):
                match = re.search(r"tg(\d+)", test_str)
                n_gen = int(match.group(1)) if match else None
            else:
                n_gen = 0
        if test_str.startswith("pp"):
            kind = "prefill"
            prompt_tokens = n_prompt
            gen_tokens = 0
        elif test_str.startswith("tg"):
            kind = "decode"
            prompt_tokens = 0
            gen_tokens = n_gen
        else:
            kind = "unknown"
            prompt_tokens = n_prompt
            gen_tokens = n_gen
        records.append({
            "record_type": "llama_bench",
            "backend": "llama-bench",
            "test": test_str,
            "kind": kind,
            "n_prompt": prompt_tokens,
            "n_gen": gen_tokens,
            "avg_ts": avg_ts,
            "stddev_ts": std_ts if std_ts is not None else 0.0,
            "samples_ts": entry.get("samples_ts"),
            "model_filename": entry.get("model_filename"),
            "model_type": entry.get("model_type"),
            "model_size": _finite_number(entry.get("model_size")),
            "model_n_params": _finite_number(entry.get("model_n_params")),
            "ngl": _int_or_none(entry.get("ngl")),
            "n_gpu_layers": _int_or_none(entry.get("n_gpu_layers")),
            "n_threads": _int_or_none(entry.get("n_threads")),
            "n_batch": _int_or_none(entry.get("n_batch")),
            "n_ubatch": _int_or_none(entry.get("n_ubatch")),
            "n_ctx": _int_or_none(entry.get("n_ctx")),
            "type_k": entry.get("type_k"),
            "type_v": entry.get("type_v"),
            "raw": entry,
        })
    return records


_OFFLOAD_PATTERNS = [
    re.compile(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to\s+GPU", re.IGNORECASE),
    re.compile(r"offload(?:ed|ing)?[^0-9\n]*?(\d+)\s*/\s*(\d+)\s+layers", re.IGNORECASE),
]
_CTX_PATTERNS = [
    ("n_ctx_per_slot", re.compile(r"n_ctx_per_slot\s*=\s*(\d+)", re.IGNORECASE)),
    ("n_ctx_per_seq", re.compile(r"n_ctx_per_seq\s*=\s*(\d+)", re.IGNORECASE)),
    ("n_ctx", re.compile(r"\bn_ctx\s*=\s*(\d+)", re.IGNORECASE)),
]


def parse_server_log(log_text: str) -> dict[str, Any]:
    """Parse llama-server stderr logs for GPU offload and per-slot context size."""
    text = log_text or ""
    offloaded = None
    total_layers = None
    for pattern in _OFFLOAD_PATTERNS:
        matches = pattern.findall(text)
        if matches:
            offloaded = int(matches[-1][0])
            total_layers = int(matches[-1][1])
            break
    if offloaded is None:
        # Variant: "offloading 32 repeating layers to GPU" plus "n_layer = 33"
        m = re.search(r"offloading\s+(\d+)\s+repeating\s+layers\s+to\s+GPU", text, re.IGNORECASE)
        m_layer = re.search(r"n_layer\s*=\s*(\d+)", text, re.IGNORECASE)
        if m and m_layer:
            offloaded = int(m.group(1))
            total_layers = int(m_layer.group(1))
    pct = None
    if offloaded is not None and total_layers and total_layers > 0:
        pct = 100.0 * offloaded / total_layers
    offload_ok = bool(
        offloaded is not None and total_layers is not None and total_layers > 0
        and offloaded == total_layers and abs((pct or 0.0) - 100.0) < 1e-9
    )

    ctx_kind = None
    ctx_value = None
    for kind, pattern in _CTX_PATTERNS:
        matches = re.findall(pattern, text)
        if matches:
            ctx_kind = kind
            ctx_value = int(matches[-1])
            break
    return {
        "gpu_layers_offloaded": offloaded,
        "gpu_layers_total": total_layers,
        "gpu_layers_offloaded_pct": pct,
        "gpu_offload_100pct": offload_ok,
        "server_context_tokens": ctx_value,
        "server_context_source": ctx_kind,
        "log_has_gpu_offload": offloaded is not None,
    }


def median(values: Iterable[float]) -> float | None:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return None
    return float(statistics.median(vals))


def stdev(values: Iterable[float]) -> float | None:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return None
    if len(vals) == 1:
        return 0.0
    return float(statistics.stdev(vals))


def compute_bw_metrics(
    active_gb: float | None,
    decode_tok_s: float | None,
    total_gb: float | None = None,
    delta_kv_gb: float | None = None,
    nominal_bw_gbs: float = NOMINAL_BW_GBS,
) -> dict[str, Any]:
    """Compute theoretical decode ceiling and bandwidth efficiency (%).

    BW_eff (%) = [(decode_tok_s * active_gb_read_per_token) / nominal_bw] * 100
    effective_read_gb = active_gb + delta_kv_gb (reported separately).
    """
    if active_gb is None or active_gb <= 0 or nominal_bw_gbs is None or nominal_bw_gbs <= 0:
        return {
            "theoretical_decode_tok_s": None,
            "bw_efficiency_pct": None,
            "effective_read_gb": None,
            "bw_efficiency_effective_pct": None,
        }
    theoretical = nominal_bw_gbs / float(active_gb)
    bw_eff = None
    if decode_tok_s is not None and math.isfinite(float(decode_tok_s)):
        bw_eff = ((float(decode_tok_s) * float(active_gb)) / float(nominal_bw_gbs)) * 100.0
    kv_read = None
    if delta_kv_gb is not None and math.isfinite(float(delta_kv_gb)) and float(delta_kv_gb) >= 0:
        kv_read = float(delta_kv_gb)
    effective_read = float(active_gb) + (kv_read or 0.0)
    bw_eff_effective = None
    if decode_tok_s is not None and math.isfinite(float(decode_tok_s)):
        bw_eff_effective = (
            (float(decode_tok_s) * effective_read) / float(nominal_bw_gbs)
        ) * 100.0
    return {
        "theoretical_decode_tok_s": theoretical,
        "bw_efficiency_pct": bw_eff,
        "effective_read_gb": effective_read,
        "bw_efficiency_effective_pct": bw_eff_effective,
        "active_gb_used": float(active_gb),
        "total_gb_reported": float(total_gb) if total_gb is not None else None,
    }


def classify_contention(
    external_util_values: Iterable[float | None],
    threshold_pct: float = CONTENTION_THRESHOLD_PCT,
) -> dict[str, Any]:
    """Classify a run as contended if external GPU utilization >= threshold.

    Conservative rule: any observed external sample >= threshold, or median >=
    threshold, marks contended=true (never silently average contended runs).
    """
    vals = []
    for v in external_util_values:
        if v is None:
            continue
        num = _finite_number(v)
        if num is not None:
            vals.append(num)
    if not vals:
        return {
            "contended": False,
            "median_pct": None,
            "max_pct": None,
            "sample_count": 0,
            "threshold_pct": float(threshold_pct),
            "status": "unknown_no_external_gpu_util",
        }
    med = float(statistics.median(vals))
    mx = float(max(vals))
    contended = bool(med >= threshold_pct or mx >= threshold_pct)
    return {
        "contended": contended,
        "median_pct": med,
        "max_pct": mx,
        "sample_count": len(vals),
        "threshold_pct": float(threshold_pct),
        "status": "measured",
    }


def is_contended(external_util_values: Iterable[float | None],
                 threshold_pct: float = CONTENTION_THRESHOLD_PCT) -> bool:
    return bool(classify_contention(external_util_values, threshold_pct)["contended"])


# ---------------------------------------------------------------------------
# JSON / JSONL helpers
# ---------------------------------------------------------------------------

def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        return []
    records = []
    with p.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {p}:{lineno}: {exc}") from exc
            if isinstance(obj, dict):
                records.append(obj)
    return records


def append_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, sort_keys=False) + "\n")
        fh.flush()


def write_json(path: str | Path, obj: Any, indent: int = 2) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=indent)
        fh.write("\n")


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def format_context_tag(context_tokens: int) -> str:
    mapping = {1000: "1k", 8000: "8k", 32000: "32k"}
    return mapping.get(int(context_tokens), str(int(context_tokens)))


def resolve_path(value: str, project_root: Path) -> Path:
    p = Path(str(value)).expanduser()
    if not p.is_absolute():
        p = project_root / p
    return p
