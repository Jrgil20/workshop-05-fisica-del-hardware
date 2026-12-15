# EXP-05 Implementation Notes — Cold Staging Deliverables

Phase 1 CPU cold staging completed offline on the laptop (no SSH, no model loads,
no git commit/push). Scripts live in `src/`; `scripts` is a symlink to `src` so
the plan's `python scripts/0N_*.py` commands work unchanged.

## Files

| Path | Purpose |
| :--- | :--- |
| `config/matrix.json` | 4 cached GGUFs, contexts 1000/8000/32000, FP16/Q8_0 KV, port 8105, seed 42, repeats 3+warmup, n_predict 256, prompts/canary, documented Spark deviations |
| `src/00_preflight.py` | Host/RAM/GPU/port/llama.cpp/GGUF validation -> `env_snapshot.json`; static GGUF header+metadata+tensor-extent truncation check and optional quick llama-server load/health check |
| `src/01_run_llama_bench.py` | Suite A/B measurements: llama-server `/completion` non-streaming `timings` primary path; llama-bench JSON fallback if binary exists |
| `src/02_run_server_ttft.py` | Suite C1 canary (FP16 + Q8_0) + C2 prefix-trap + TTFT summary from Suite A/B runs |
| `src/03_telemetry_sampler.py` | Standalone/library 1 Hz telemetry sampler |
| `src/04_aggregate_and_audit.py` | Medians/stds, exact GGUF active/total GB, BW_eff (%), audits, hypotheses H1–H5, `metrics.json`, `anomalies_top10.json` |
| `src/05_plot_results.py` | Offline PNG/SVG figures |
| `src/exp05_*.py` | Shared modules: GGUF parser, prompts, metrics/parsers, telemetry, server lifecycle, runner, anomaly selection |
| `tests/test_exp05.py` | 23 CPU unit tests (mock HTTP/server, parsers, math, uniqueness, contention, anomalies, cleanup) |
| `tests/mock_llama_server.py` | Pure-Python mock llama-server (no model loads) |
| `tests/run_dry_run.py` | End-to-end CLI dry-run write to `results/dry_run_report.json` |
| `results/dry_run_report.json` | Exact commands, exit codes, observed checks marked dry-run/mock |
| `requirements.lock` / `requirements.in` | Exact pinned deps from staging venv (`httpx`, `numpy`, `pandas`, `matplotlib`, `psutil` + transitive pins) |

## Commands

```bash
# Local CPU dry-run (no SSH, no real models)
P=/tmp/opencode/staging-venv/bin/python
$P -m unittest discover -s tests -v
$P tests/run_dry_run.py
$P src/00_preflight.py --config config/matrix.json --out results/dry_run/preflight_local_fallback.json --artifacts-dir results/dry_run/preflight_artifacts --dry-run

# Spark hot burst (planned CLI, unchanged)
python scripts/00_preflight.py
python scripts/01_run_llama_bench.py --config config/matrix.json
python scripts/02_run_server_ttft.py --config config/matrix.json --port 8105
python scripts/04_aggregate_and_audit.py --artifacts artifacts/
python scripts/05_plot_results.py --metrics artifacts/metrics.json --out artifacts/figures/
```

## Documented Spark Deviations

| ID | Verified environment fact | Handling in code |
| :--- | :--- | :--- |
| DEV-01 | `~/llama.cpp/build/bin/` has only `llama-server` and `llama-quantize`; `llama-bench`/`llama-cli` absent | `01_run_llama_bench.py` auto-detects binaries; when llama-bench is absent it measures Suite A (4 models × 3 contexts FP16) and Suite B (32k Q8_0) through `llama-server` `127.0.0.1:8105` using non-streaming `/completion` `timings` (`prompt_n/ms/per_second`, `predicted_n/ms/per_second`, `cache_n`), warm-up excluded, unique high-entropy prompt per repeat (0% word n-gram overlap + hash verified), `--cache-reuse 0 --no-context-shift -np 1 -ngl 99 -fa 1 -c context+1280` (`-c 33280` at 32k), stderr log verification of `offloaded X/X layers to GPU` (100%) and per-slot context. llama-bench JSON parser and `--backend llama-bench` remain supported. |
| DEV-02 | `~/models/gemma-4-26B-A4B-it-GGUF/gemma-4-26B-A4B-it-Q8_0.gguf` is only 394 MB (likely truncated) | Preflight parses GGUF v2/v3 header/metadata/tensor descriptors, computes expected tensor-file extent and marks truncated/corrupt files `model_unavailable` with reason; optional `llama-server` load/health check verifies loadability. `matrix.json` still lists all 4 models; runners skip unavailable models, write `model_unavailable` records, and continue remaining models. Aggregation emits unavailable cells honestly and `moe_active_gb_used` is false with explanation if no MoE cells can be measured. |
| DEV-03 | Shared host safety: port 8105 must be loopback only; never kill other processes | `validate_host_port` requires `127.0.0.1` + rejects off-limits ports (`8080/8084/8085/8086/8090`); `LlamaServer` spawns its own Popen, logs stderr, and in `finally` calls `terminate()`, waits, then `kill()` on its own PID only; `is_port_free` refuses to start on a busy port. No global process-kill commands exist in `src/`. Lifecycle outcomes recorded in `artifacts/server_lifecycle.jsonl`. |
| DEV-04 | Runs must be solo with 1 Hz external GPU logging and contended flag at >= 10% | `03_telemetry_sampler.py` writes `telemetry_1hz.csv` core columns per plan plus appended `external_gpu_util_pct` (nvidia-smi pmon non-own PIDs, else idle device-util baseline/new origin). Each cell records external median/max util and `contended=true` if median or max external >= 10% (threshold in `config/matrix.json`). |

Note: `telemetry_1hz.csv` keeps the plan's 8 core columns in order and appends
`external_gpu_util_pct` as a documented deviation required by the external-load
logging constraint. Telemetry columns are written as blank when nvidia-smi/psutil
is unavailable (e.g., laptop dry-run), never fabricated.

## Schema Summary

- `artifacts/env_snapshot.json`: `dry_run`, `would_abort`, `checks`, `hardware`, `llama_cpp`, `git`, `software`, `models[]` (status, unavailable_reason, size_bytes, active_gb/total_gb, expert metadata, weights, load_check), `deviations`, `errors`, `summary`.
- `artifacts/raw_server_runs.jsonl`: record types `measurement` (timed=true), `warmup` (timed=false, phase=warmup), `cell_summary`, `cell_failure`, `model_unavailable`, `prefix_trap`, `prefix_trap_skipped`.
- `artifacts/raw_llama_bench.jsonl`: normalized `llama_bench` records (only when llama-bench path used).
- `artifacts/telemetry_1hz.csv`: `ts_iso, run_id, mem_available_gib, mem_used_gib, proc_rss_gib, gpu_util_pct, gpu_mem_used_mib, gpu_power_w, external_gpu_util_pct`.
- `artifacts/canary_outputs.jsonl`: canary records with full output, seed 42, temp 0/top_k 1/top_p 1, timings, checks, offload/context verification; `canary_skipped` for unavailable models.
- `artifacts/metrics.json`: per-cell `active_gb`, `total_gb`, `base_mem_gb`, `peak_mem_gb`, `delta_kv_gb`, `ttft_ms`, `prefill_tok_s`, `decode_tok_s` (median + std), `theoretical_decode_tok_s`, `bw_efficiency_pct = decode*active_gb/273*100`, `effective_read_gb`/`bw_efficiency_effective_pct`, `gpu_layers_offloaded_pct`, `concurrent_ext_gpu_util_median_pct`, `contended_flag`, plus `audit_checks` (`warmup_excluded`, `prompt_uniqueness_verified`, `gpu_offload_100pct`, `moe_active_gb_used` + extras), `hypotheses` H1–H5, `canary_summary`, `prefix_trap_summary`, `telemetry_summary`, `models` with honest `model_unavailable` statuses.
- `artifacts/anomalies_top10.json`: top-level JSON array of exactly 10 deterministic anomaly traces (round-robin across TTFT outliers, low BW_eff, high variance, contended spikes, prefix-trap, canary deviations, model_unavailable; explicit placeholders only if fewer than 10 real traces exist).
- `artifacts/figures/*.png`: prefill vs decode, KV scaling, Dense vs MoE BW efficiency, KV Q8 vs FP16, TTFT scaling.
