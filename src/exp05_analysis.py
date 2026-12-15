"""Deterministic anomaly/edge-case trace selection for EXP-05 (exactly 10)."""
from __future__ import annotations

import math
from typing import Any


CATEGORY_PRIORITY = [
    "ttft_outlier",
    "low_bw_efficiency",
    "high_variance",
    "contended_spike",
    "prefix_trap_inflation",
    "canary_deviation",
    "model_unavailable",
]


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(num) or math.isinf(num):
        return default
    return num


def build_anomaly_candidates(
    raw_records: list[dict[str, Any]],
    cells: list[dict[str, Any]],
    canary_records: list[dict[str, Any]],
    trap_records: list[dict[str, Any]],
    unavailable_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build deterministic candidate traces across all audit-anomaly categories."""
    candidates: list[dict[str, Any]] = []
    measurements = [
        r for r in raw_records
        if r.get("record_type") == "measurement" and r.get("timed") is True
    ]

    # 1. Highest TTFT outliers (per raw measurement trace)
    for r in measurements:
        trace_key = f"measurement:{r.get('run_id')}:rep{r.get('repeat')}"
        candidates.append({
            "trace_key": trace_key,
            "category": "ttft_outlier",
            "score": _finite(r.get("ttft_ms")),
            "metric": "ttft_ms",
            "reason": "highest TTFT (ms) raw measurement traces",
            "trace": r,
        })

    # 2. Lowest BW_eff (%) aggregated cells
    for c in cells:
        if c.get("status") != "ok":
            continue
        bw = c.get("bw_efficiency_pct")
        if bw is None:
            continue
        candidates.append({
            "trace_key": f"cell_low_bw:{c.get('run_id')}",
            "category": "low_bw_efficiency",
            "score": max(0.0, 100.0 - _finite(bw)),
            "metric": "bw_efficiency_pct",
            "reason": "lowest bandwidth efficiency (%) cell",
            "trace": c,
        })

    # 3. Largest std/median variance (coefficient of variation)
    for c in cells:
        if c.get("status") != "ok":
            continue
        cvs = []
        for key in ("ttft_ms", "prefill_tok_s", "decode_tok_s"):
            med = c.get(key)
            std = c.get(f"{key}_std")
            if med is not None and _finite(med) > 0 and std is not None:
                cvs.append((_finite(std) / _finite(med), key))
        if cvs:
            max_cv, worst_key = max(cvs, key=lambda x: x[0])
            candidates.append({
                "trace_key": f"cell_variance:{c.get('run_id')}",
                "category": "high_variance",
                "score": max_cv * 100.0,
                "metric": f"{worst_key}_cv_pct",
                "reason": "largest std/median variance (%) across repeats",
                "trace": c,
            })

    # 4. Contended spikes (measurement / trap raw traces with contention)
    for r in raw_records:
        if r.get("record_type") not in ("measurement", "prefix_trap", "canary"):
            continue
        ext_med = r.get("concurrent_ext_gpu_util_median_pct")
        ext_max = r.get("concurrent_ext_gpu_util_max_pct")
        if r.get("contended") or (_finite(ext_max) >= 10.0):
            key = r.get("trace_key") or (
                f"contended:{r.get('record_type')}:{r.get('run_id')}:"
                f"{r.get('repeat', r.get('call_label', 'x'))}"
            )
            candidates.append({
                "trace_key": key,
                "category": "contended_spike",
                "score": max(_finite(ext_max), _finite(ext_med)),
                "metric": "external_gpu_util_pct",
                "reason": "contended=true / external GPU utilization >= 10%",
                "trace": r,
            })

    # 5. Prefix-trap inflation traces
    for r in trap_records:
        if r.get("record_type") == "prefix_trap":
            candidates.append({
                "trace_key": f"prefix_trap:{r.get('run_id')}:{r.get('call_label')}",
                "category": "prefix_trap_inflation",
                "score": _finite(r.get("prefill_tok_s")),
                "metric": "prefill_tok_s",
                "reason": "C2 prefix-cache inflation probe trace",
                "trace": r,
            })
        elif r.get("record_type") == "prefix_trap_skipped":
            candidates.append({
                "trace_key": f"prefix_trap_skipped:{r.get('run_id')}",
                "category": "prefix_trap_inflation",
                "score": 0.0,
                "metric": "status",
                "reason": "C2 prefix-cache trap skipped/unavailable",
                "trace": r,
            })

    # 6. Canary / format deviations
    for r in canary_records:
        if r.get("record_type") == "canary_skipped":
            candidates.append({
                "trace_key": f"canary_skipped:{r.get('run_id')}",
                "category": "canary_deviation",
                "score": 25.0,
                "metric": "status",
                "reason": "canary skipped (unavailable/failure)",
                "trace": r,
            })
            continue
        if r.get("record_type") != "canary":
            continue
        checks = r.get("canary_checks") or {}
        if not r.get("canary_pass", False):
            score = 1000.0
        else:
            score = 0.0
        if not checks.get("no_repetition_loop", True):
            score += 500.0
        if not checks.get("contains_expected_format_token", True):
            score += 100.0
        if not checks.get("contains_expected_answer", True):
            score += 50.0
        if not checks.get("json_line_found", True):
            score += 25.0
        # Include every canary record as candidate; score ranks deviations first.
        candidates.append({
            "trace_key": f"canary:{r.get('run_id')}",
            "category": "canary_deviation",
            "score": score,
            "metric": "canary_pass",
            "reason": "canary coherence/format deviation score",
            "trace": r,
        })

    # 7. Missing / unavailable models (edge-case traces)
    seen_unavail = set()
    for r in unavailable_records:
        mid = r.get("model_id") or r.get("id") or "unknown"
        key = f"model_unavailable:{mid}"
        if key in seen_unavail:
            continue
        seen_unavail.add(key)
        candidates.append({
            "trace_key": key,
            "category": "model_unavailable",
            "score": 1.0,
            "metric": "status",
            "reason": "configured model unavailable (missing/truncated/invalid GGUF or load failure)",
            "trace": r,
        })
    return candidates


def select_anomalies_top10(
    raw_records: list[dict[str, Any]],
    cells: list[dict[str, Any]],
    canary_records: list[dict[str, Any]],
    trap_records: list[dict[str, Any]],
    unavailable_records: list[dict[str, Any]] | None = None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Deterministically select exactly `limit` (default 10) anomaly traces.

    Round-robin across audit categories in fixed priority order, then fill from
    remaining candidates sorted by score/trace_key. Errors are impossible: if
    fewer real traces exist, explicit insufficient_data placeholders are added
    (never fabricated metrics).
    """
    candidates = build_anomaly_candidates(
        raw_records, cells, canary_records, trap_records, unavailable_records or []
    )
    by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORY_PRIORITY}
    for cand in candidates:
        if cand["category"] not in by_cat:
            by_cat[cand["category"]] = []
        by_cat[cand["category"]].append(cand)
    for cat in by_cat:
        by_cat[cat].sort(key=lambda x: (-_finite(x["score"]), str(x["trace_key"])))
    selected: list[dict[str, Any]] = []
    used_keys: set[str] = set()
    # Round-robin selection guarantees coverage of every available source category.
    while len(selected) < limit:
        progressed = False
        for cat in CATEGORY_PRIORITY:
            if len(selected) >= limit:
                break
            queue = by_cat.get(cat, [])
            while queue:
                cand = queue.pop(0)
                if cand["trace_key"] in used_keys:
                    continue
                used_keys.add(cand["trace_key"])
                selected.append(cand)
                progressed = True
                break
            if len(selected) >= limit:
                break
        if not progressed:
            break
    if len(selected) < limit:
        # Fill from any remaining candidates deterministically
        remaining = [
            c for c in candidates if c["trace_key"] not in used_keys
        ]
        remaining.sort(key=lambda x: (
            CATEGORY_PRIORITY.index(x["category"]) if x["category"] in CATEGORY_PRIORITY else 99,
            -_finite(x["score"]),
            str(x["trace_key"]),
        ))
        for cand in remaining:
            if len(selected) >= limit:
                break
            if cand["trace_key"] in used_keys:
                continue
            used_keys.add(cand["trace_key"])
            selected.append(cand)
    if len(selected) < limit:
        for i in range(len(selected) + 1, limit + 1):
            selected.append({
                "trace_key": f"insufficient_data:{i}",
                "category": "insufficient_data",
                "score": 0.0,
                "metric": "none",
                "reason": "fewer than 10 real anomaly traces available; explicit edge placeholder",
                "trace": {
                    "note": "insufficient real traces to fill anomalies_top10; no metrics fabricated",
                    "slot": i,
                },
            })

    out = []
    for rank, cand in enumerate(selected[:limit], 1):
        out.append({
            "rank": rank,
            "category": cand["category"],
            "trace_key": cand["trace_key"],
            "score": round(_finite(cand["score"]), 6),
            "metric": cand.get("metric"),
            "selection_reason": cand.get("reason"),
            "trace": cand.get("trace"),
        })
    return out
