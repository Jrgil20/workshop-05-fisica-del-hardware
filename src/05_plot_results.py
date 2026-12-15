#!/usr/bin/env python3
"""EXP-05 offline plotting from artifacts/metrics.json.

Usage (plan):
  python src/05_plot_results.py --metrics artifacts/metrics.json --out artifacts/figures/
Generates:
  prefill_vs_decode.png (log scale)
  kv_cache_scaling.png
  bw_efficiency_dense_vs_moe.png
  kv_quantization_q8_vs_fp16.png
  ttft_scaling.png
Missing/unavailable models are excluded from measured series and noted in the
figure subtitle/caption so results stay honest about model_unavailable entries.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from exp05_metrics import read_json, resolve_path, write_json
from exp05_runner import PROJECT_ROOT

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EXP-05 publication plots")
    p.add_argument("--metrics", default="artifacts/metrics.json")
    p.add_argument("--out", "--out-dir", dest="out", default="artifacts/figures")
    p.add_argument("--formats", default="png", help="Comma-separated: png,svg")
    p.add_argument("--dpi", type=int, default=150)
    return p


def _save(fig, out_dir: Path, name: str, formats: list[str], dpi: int) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        p = out_dir / f"{name}.{fmt}"
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        paths.append(str(p))
    plt.close(fig)
    return paths


def _placeholder(title: str, message: str):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axis("off")
    ax.set_title(title)
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=11, color="#555555")
    return fig


def _unavailable_note(metrics: dict[str, Any]) -> str:
    unavailable = [
        f"{m.get('id')} ({m.get('reason') or m.get('status')})"
        for m in metrics.get("models", [])
        if m.get("status") != "available"
    ]
    if not unavailable:
        return ""
    return "\nUnavailable (model_unavailable): " + "; ".join(unavailable[:4])


def plot_prefill_vs_decode(metrics: dict[str, Any], out_dir: Path, formats: list[str], dpi: int) -> list[str]:
    cells = [
        c for c in metrics.get("cells", [])
        if c.get("status") == "ok" and c.get("suite") == "A" and c.get("kv_precision") == "FP16"
    ]
    title = "EXP-05 Prefill vs Decode throughput (Suite A, FP16 KV)"
    if not cells:
        return _save(_placeholder(title, "No measurement data available" + _unavailable_note(metrics)),
                     out_dir, "prefill_vs_decode", formats, dpi)
    labels = [f"{c['model_id']}\n{c['context_tokens'] // 1000 if c['context_tokens'] >= 1000 else c['context_tokens']}k" for c in cells]
    prefill = [c.get("prefill_tok_s") or 0.0 for c in cells]
    decode = [c.get("decode_tok_s") or 0.0 for c in cells]
    import numpy as np
    x = np.arange(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(max(10, 0.55 * len(labels) + 2), 5))
    ax.bar(x - width / 2, prefill, width, label="Prefill tok/s", color="#3b82f6")
    ax.bar(x + width / 2, decode, width, label="Decode tok/s", color="#f97316")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("tokens/s (log scale)")
    ax.set_title(title + _unavailable_note(metrics), fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return _save(fig, out_dir, "prefill_vs_decode", formats, dpi)


def plot_kv_cache_scaling(metrics: dict[str, Any], out_dir: Path, formats: list[str], dpi: int) -> list[str]:
    cells = [
        c for c in metrics.get("cells", [])
        if c.get("status") == "ok" and c.get("suite") == "A" and c.get("kv_precision") == "FP16"
        and c.get("delta_kv_gb") is not None
    ]
    title = "EXP-05 Measured KV-cache memory growth vs context (Suite A, FP16 KV)"
    if not cells:
        return _save(_placeholder(title, "No delta_kv_gb measurement data available" + _unavailable_note(metrics)),
                     out_dir, "kv_cache_scaling", formats, dpi)
    model_ids = sorted({c["model_id"] for c in cells})
    fig, ax = plt.subplots(figsize=(9, 5))
    markers = ["o", "s", "^", "D", "v"]
    for i, mid in enumerate(model_ids):
        rows = sorted(
            [c for c in cells if c["model_id"] == mid],
            key=lambda c: c["context_tokens"],
        )
        xs = [c["context_tokens"] / 1000.0 for c in rows]
        ys = [c["delta_kv_gb"] for c in rows]
        ax.plot(xs, ys, marker=markers[i % len(markers)], label=mid)
    ax.set_xlabel("Context tokens (thousands)")
    ax.set_ylabel("Measured delta KV memory (GB)")
    ax.set_title(title + _unavailable_note(metrics), fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, out_dir, "kv_cache_scaling", formats, dpi)


def plot_bw_efficiency(metrics: dict[str, Any], out_dir: Path, formats: list[str], dpi: int) -> list[str]:
    cells = [
        c for c in metrics.get("cells", [])
        if c.get("status") == "ok" and c.get("suite") == "A" and c.get("kv_precision") == "FP16"
        and c.get("context_tokens") == 1000
    ]
    if not cells:
        cells = [
            c for c in metrics.get("cells", [])
            if c.get("status") == "ok" and c.get("suite") == "A"
        ]
    title = "EXP-05 Dense vs MoE decode vs theoretical bandwidth ceiling (1k ctx, FP16 KV)"
    if not cells:
        return _save(_placeholder(title, "No BW efficiency data available" + _unavailable_note(metrics)),
                     out_dir, "bw_efficiency_dense_vs_moe", formats, dpi)
    labels = [f"{c['model_id']}\n{c.get('architecture', '?')}\n{float(c['context_tokens']) / 1000:g}k" for c in cells]
    measured = [c.get("decode_tok_s") or 0.0 for c in cells]
    ceiling = [c.get("theoretical_decode_tok_s") or 0.0 for c in cells]
    bw_eff = [c.get("bw_efficiency_pct") or 0.0 for c in cells]
    import numpy as np
    x = np.arange(len(labels))
    width = 0.38
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.bar(x - width / 2, measured, width, label="Measured decode tok/s", color="#10b981")
    ax1.bar(x + width / 2, ceiling, width, label="Theoretical ceiling (273/active GB)", color="#94a3b8")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7)
    ax1.set_ylabel("tokens/s")
    ax1.set_title("Decode vs active-weight ceiling", fontsize=10)
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)
    ax2.bar(x, bw_eff, color="#6366f1")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7)
    ax2.set_ylabel("Bandwidth efficiency (%)")
    ax2.set_title("BW efficiency (%) = decode*active_GB/273*100", fontsize=10)
    ax2.axhline(55, color="#f59e0b", linestyle="--", linewidth=1, label="55% lower bound")
    ax2.axhline(85, color="#ef4444", linestyle="--", linewidth=1, label="85% upper bound")
    ax2.legend(fontsize=7)
    ax2.grid(axis="y", alpha=0.3)
    fig.suptitle(title + _unavailable_note(metrics), fontsize=9)
    fig.tight_layout()
    return _save(fig, out_dir, "bw_efficiency_dense_vs_moe", formats, dpi)


def plot_kv_quantization(metrics: dict[str, Any], out_dir: Path, formats: list[str], dpi: int) -> list[str]:
    cells = metrics.get("cells", [])
    pairs: dict[str, dict[str, Any]] = {}
    for c in cells:
        if c.get("status") == "ok" and c.get("context_tokens") == 32000:
            if c.get("suite") == "A" and c.get("kv_precision") == "FP16":
                pairs.setdefault(c["model_id"], {})["FP16"] = c
            elif c.get("suite") == "B" and c.get("kv_precision") == "Q8_0":
                pairs.setdefault(c["model_id"], {})["Q8_0"] = c
    complete = {mid: d for mid, d in pairs.items() if "FP16" in d and "Q8_0" in d}
    title = "EXP-05 KV-cache quantization at 32k: FP16 vs Q8_0"
    if not complete:
        return _save(_placeholder(title, "No complete FP16/Q8_0 32k cell pairs available" + _unavailable_note(metrics)),
                     out_dir, "kv_quantization_q8_vs_fp16", formats, dpi)
    mids = sorted(complete)
    import numpy as np
    x = np.arange(len(mids))
    width = 0.38
    mem16 = [complete[m]["FP16"].get("delta_kv_gb") or 0.0 for m in mids]
    mem8 = [complete[m]["Q8_0"].get("delta_kv_gb") or 0.0 for m in mids]
    dec16 = [complete[m]["FP16"].get("decode_tok_s") or 0.0 for m in mids]
    dec8 = [complete[m]["Q8_0"].get("decode_tok_s") or 0.0 for m in mids]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))
    ax1.bar(x - width / 2, mem16, width, label="FP16 KV delta (GB)", color="#64748b")
    ax1.bar(x + width / 2, mem8, width, label="Q8_0 KV delta (GB)", color="#0ea5e9")
    ax1.set_xticks(x)
    ax1.set_xticklabels(mids)
    ax1.set_ylabel("delta KV memory (GB)")
    ax1.set_title("Measured KV memory at 32k")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)
    ax2.bar(x - width / 2, dec16, width, label="FP16 KV decode tok/s", color="#f97316")
    ax2.bar(x + width / 2, dec8, width, label="Q8_0 KV decode tok/s", color="#10b981")
    ax2.set_xticks(x)
    ax2.set_xticklabels(mids)
    ax2.set_ylabel("decode tok/s")
    ax2.set_title("Decode speed at 32k")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.3)
    fig.suptitle(title + _unavailable_note(metrics), fontsize=9)
    fig.tight_layout()
    return _save(fig, out_dir, "kv_quantization_q8_vs_fp16", formats, dpi)


def plot_ttft_scaling(metrics: dict[str, Any], out_dir: Path, formats: list[str], dpi: int) -> list[str]:
    cells = [
        c for c in metrics.get("cells", [])
        if c.get("status") == "ok" and c.get("suite") == "A" and c.get("kv_precision") == "FP16"
        and c.get("ttft_ms") is not None
    ]
    title = "EXP-05 TTFT (prompt_ms) vs context (Suite A, FP16 KV)"
    if not cells:
        return _save(_placeholder(title, "No TTFT measurement data available" + _unavailable_note(metrics)),
                     out_dir, "ttft_scaling", formats, dpi)
    model_ids = sorted({c["model_id"] for c in cells})
    fig, ax = plt.subplots(figsize=(9, 5))
    markers = ["o", "s", "^", "D", "v"]
    for i, mid in enumerate(model_ids):
        rows = sorted([c for c in cells if c["model_id"] == mid], key=lambda c: c["context_tokens"])
        xs = [c["context_tokens"] / 1000.0 for c in rows]
        ys = [c["ttft_ms"] for c in rows]
        ax.plot(xs, ys, marker=markers[i % len(markers)], label=mid)
    ax.set_xlabel("Context tokens (thousands)")
    ax.set_ylabel("TTFT / prompt_ms (ms)")
    ax.set_title(title + _unavailable_note(metrics), fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, out_dir, "ttft_scaling", formats, dpi)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    metrics_path = resolve_path(args.metrics, PROJECT_ROOT)
    out_dir = resolve_path(args.out, PROJECT_ROOT)
    formats = [f.strip().lower() for f in args.formats.split(",") if f.strip()]
    if not formats:
        formats = ["png"]
    for fmt in formats:
        if fmt not in ("png", "svg", "pdf"):
            print(f"Unsupported format: {fmt}", file=sys.stderr)
            return 1
    metrics = read_json(metrics_path)
    generated: list[str] = []
    generated += plot_prefill_vs_decode(metrics, out_dir, formats, args.dpi)
    generated += plot_kv_cache_scaling(metrics, out_dir, formats, args.dpi)
    generated += plot_bw_efficiency(metrics, out_dir, formats, args.dpi)
    generated += plot_kv_quantization(metrics, out_dir, formats, args.dpi)
    generated += plot_ttft_scaling(metrics, out_dir, formats, args.dpi)
    write_json(out_dir / "plot_manifest.json", {
        "metrics": str(metrics_path),
        "out_dir": str(out_dir),
        "formats": formats,
        "figures": generated,
    })
    print(f"Figures written: {len(generated)} files in {out_dir}")
    for p in generated:
        print(f"  {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
