#!/usr/bin/env python3
"""EXP-05 standalone 1 Hz telemetry sampler (reusable daemon thread library).

Usage:
  python src/03_telemetry_sampler.py --out artifacts/telemetry_1hz.csv --run-id manual --duration 5
  python src/03_telemetry_sampler.py --pid 12345 --duration 3 --interval 1.0

Other scripts import TelemetrySampler from exp05_telemetry and write the same CSV
schema: ts_iso, run_id, mem_available_gib, mem_used_gib, proc_rss_gib,
gpu_util_pct, gpu_mem_used_mib, gpu_power_w, external_gpu_util_pct.
"""
from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from exp05_runner import PROJECT_ROOT
from exp05_telemetry import TelemetrySampler, utc_now_iso
from exp05_metrics import resolve_path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EXP-05 1 Hz telemetry sampler")
    p.add_argument("--out", default="artifacts/telemetry_1hz.csv")
    p.add_argument("--run-id", default="manual")
    p.add_argument("--interval", type=float, default=1.0)
    p.add_argument("--duration", type=float, default=None,
                   help="Seconds to sample; omit to run until SIGINT")
    p.add_argument("--pid", action="append", default=[],
                   help="Track RSS of PID (repeatable)")
    p.add_argument("--no-gpu", action="store_true", help="Disable nvidia-smi polling")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_path = resolve_path(args.out, PROJECT_ROOT)
    pids: set[int] = set()
    for value in args.pid:
        for part in str(value).split(","):
            part = part.strip()
            if part:
                try:
                    pids.add(int(part))
                except ValueError:
                    print(f"Ignoring invalid pid: {part}", file=sys.stderr)
    sampler = TelemetrySampler(
        csv_path=out_path,
        interval=args.interval,
        run_id=args.run_id,
        our_pids=pids,
        query_gpu=not args.no_gpu,
    )
    stop_requested = False

    def _handle_signal(signum, frame):  # noqa: ANN001
        nonlocal stop_requested
        stop_requested = True

    old_int = None
    old_term = None
    try:
        old_int = signal.signal(signal.SIGINT, _handle_signal)
        old_term = signal.signal(signal.SIGTERM, _handle_signal)
    except (ValueError, NotImplementedError):
        pass
    try:
        sampler.start()
        started = time.monotonic()
        if args.duration is None:
            while not stop_requested:
                time.sleep(0.1)
        else:
            deadline = started + max(0.0, float(args.duration))
            while not stop_requested and time.monotonic() < deadline:
                time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
    finally:
        sampler.stop()
        if old_int is not None:
            try:
                signal.signal(signal.SIGINT, old_int)
                signal.signal(signal.SIGTERM, old_term)
            except Exception:
                pass
    print(f"telemetry written: {out_path} rows={sampler.row_count} finished_at={utc_now_iso()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
