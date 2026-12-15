# EXP-05 Implementation Plan — Hardware Physics: Prefill vs. Decode, KV-Cache & Dense vs. MoE on `dgx-spark`

## 1. Summary & Feasibility Verdict

| Field | Value |
| :--- | :--- |
| **Experiment** | EXP-05 — Hardware Physics: Prefill (Compute-Bound) vs. Decode (Memory-Bandwidth-Bound), KV-Cache Scaling & Dense vs. MoE |
| **Target Host** | `dgx-spark` (`spark-0fbc`, NVIDIA GB10 Grace Blackwell, `aarch64`, 121 GiB unified LPDDR5X, 0 GiB swap, 273 GB/s nominal BW) |
| **Measured Memory Headroom** | `67 GiB` available (`53 GiB` used by active tenant `lora_venv/bin/python` at `~47.2 GiB`) -> **safe working ceiling `<= 60 GiB`** |
| **Feasibility Verdict** | **FEASIBLE WITH ADJUSTMENTS** (cached model substitutions + bandwidth-contention gating) |
| **Critical Contention Caveat** | At survey time (`2026-12-15 08:50`), another tenant consumed **96% GPU utilization** and **47.2 GiB** unified RAM. Because GB10 shares a single `273 GB/s` LPDDR5X bus across all GPU/CPU tenants, running EXP-05 during 96% external GPU load will **artificially depress measured `tok/s` and BW efficiency (%)**. |
| **Operational Rule** | Run timing-critical sweeps during a low-contention window (`nvidia-smi` external GPU util `< 10%`). If a shared window is unavoidable, log concurrent `gpu_util_pct` and `mem_used_mib` at 1 Hz alongside every run and tag runs as `contended=true` vs. `isolated=true`. |
| **Assigned Server Port** | `127.0.0.1:8105` (`-np 1` single-slot; off-limits ports `8080`, `8084`, `8085`, `8086`, `8090` are strictly avoided) |
| **Total Estimated Burst Time** | `~75–105 min` (fits comfortably inside a single `<= 2 h` Spark session) |

---

## 2. Scale Adjustments vs. Spec

Zero-download strategy: leverage the **already-cached GGUF models** in `~/models/` and the **already-compiled CUDA `llama.cpp` binaries** in `~/llama.cpp/build/bin/`.

| Spec Slot | Original Spec (`README.md`) | Spark Plan Adaptation (Cached on Disk) | Quant | Total Weights | Active Weights / Token | Theoretical Decode Ceiling (`273 / Active_GB`) | Peak Unified Mem (`32k` ctx, FP16 KV) | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **M1 (Dense Small)** | 4B–8B `Q4_K_M` (~5.0 GB) | `~/models/qwen3-4b/qwen3-4b-q4_k_m.gguf` | `Q4_K_M` | ~2.5 GB | ~2.5 GB | `~109.2 tok/s` | `~9–10 GiB` | **Cached / Primary** |
| **M1b (Dense 4B Q8 Control)** | *(Added for apples-to-apples MoE control)* | `~/models/gemma-3-4b-it-GGUF/gemma-3-4b-it-Q8_0.gguf` | `Q8_0` | ~4.1 GB | ~4.1 GB | `~66.6 tok/s` | `~10–11 GiB` | **Cached / Primary** |
| **M2 (Dense Medium)** | 32B or 70B `Q4_K_M` (~19–40 GB) | `~/models/qwen3.5-9b/Qwen3.5-9B-Q4_K_M.gguf` | `Q4_K_M` | ~5.7 GB | ~5.7 GB | `~47.9 tok/s` | `~13–15 GiB` | **Cached / Primary** |
| **M3 (MoE)** | ~30B total / 3–4B active `Q4_K_M` (~2.5 GB active) | `~/models/gemma-4-26B-A4B-it-GGUF/gemma-4-26B-A4B-it-Q8_0.gguf` | `Q8_0` | ~27.5 GB | ~4.3 GB | `~63.5 tok/s` *(vs. `9.9` if total GB misused)* | `~36–40 GiB` | **Cached / Primary** |
| **M2-70B (Spec Upper Bound)** | 70B `Q4_K_M` (~40 GB) | *Omitted while shared* | `Q4_K_M` | ~40.0 GB | ~40.0 GB | `~6.8 tok/s` | `~55–60+ GiB` | **Infeasible while shared** (0 GiB swap; OOM risk under 67 GiB available) |

### Key Design Rationales

- **Why add `M1b` (`gemma-3-4b-it-Q8_0.gguf`)?** The cached MoE (`gemma-4-26B-A4B-it-Q8_0.gguf`) is quantized at `Q8_0` with `~4B` active parameters. Pairing it with a `4B` Dense model at the **exact same `Q8_0` precision** eliminates quantization-format confounding when proving that decode speed tracks *active* bytes rather than *total* resident bytes (Audit Trap #4).
- **Why `Qwen3.5-9B-Q4_K_M.gguf` instead of 32B/70B?** Zero download overhead, stays `<= 15 GiB` peak (leaving `> 50 GiB` headroom), and provides a `2.28×` active-weight step over `qwen3-4b-q4_k_m.gguf` (`2.5 GB -> 5.7 GB`) to verify `tok/s ∝ 1 / Active_GB`. *(Optional stretch: a cached or user-approved 32B `Q4_K_M` at `~32 GiB` peak is feasible if time and download budget permit, but not required to prove H1–H5.)*
- **Why dual-tool (`llama-bench` + `llama-server`)?**
  - `~/llama.cpp/build/bin/llama-bench`: Native CUDA micro-benchmark for clean `pp` (prefill), `tg` (decode), `-d` (KV-cache depth), and `-ctk/-ctv` (KV quantization) with zero HTTP/prefix-cache overhead and structured JSON output.
  - `~/llama.cpp/build/bin/llama-server` (`127.0.0.1:8105`, `-np 1`): Realistic end-to-end TTFT (`prompt_ms`), unique high-entropy prompts per repeat (defeating prefix caching), live unified-memory delta telemetry, and deterministic canary prompt verification (`temp=0`).
- **Exact File-Size & Active-GB Verification:** Before computing final `BW efficiency (%)`, inspect actual GGUF file sizes (`stat -c%s`) and `llama.cpp` model metadata (`general.parameter_count`, `expert_used_count`, `expert_count`) at runtime to replace the approximate GB estimates above with exact measured bytes.

---

## 3. Environment Setup

No Docker (`docker.sock` is permission-denied) and no mutations to `~/lora_venv`. Reuse the prebuilt CUDA `llama.cpp` toolchain and isolate Python telemetry/plotting in a dedicated lightweight `.venv`.

| Component | Path / Version Constraint | Purpose |
| :--- | :--- | :--- |
| **Inference Engine** | `~/llama.cpp/build/bin/llama-bench`, `~/llama.cpp/build/bin/llama-server` (`libggml-cuda.so`, CUDA 13.0) | Native GB10 CUDA execution (`-ngl 99`) |
| **Python Runtime** | `/usr/bin/python3` (`3.12.3`) -> `~/lab-ia-local/exp-05/.venv` | Isolated orchestrator, telemetry sampler, stats & plots |
| **Pinned Python Packages** | `httpx`, `numpy`, `pandas`, `matplotlib`, `psutil` (CPU-only; no PyTorch needed for EXP-05) | HTTP client for `llama-server`, memory polling, CSV/JSON aggregation, figures |
| **Lockfile** | `~/lab-ia-local/exp-05/requirements.lock` (generated via `pip freeze`) | Delegation Contract reproducibility |
| **Deterministic Seeds** | `SEED=42` (`random.Random(42)` / `np.random.default_rng(42)` for prompt generator; `--seed 42` + `temperature=0.0, top_k=1, top_p=1.0` for canary) | Deterministic synthetic prompts & canary audit |
| **Library Path** | `LD_LIBRARY_PATH="$HOME/llama.cpp/build/bin:${LD_LIBRARY_PATH:-}"` | Ensures `libggml-cuda.so` & `libllama.so` resolve cleanly |

### Setup Verification Checklist
1. Confirm `~/llama.cpp/build/bin/llama-bench --version` and `ldd ~/llama.cpp/build/bin/llama-bench | grep ggml-cuda`.
2. Confirm all 4 cached GGUF files exist and record exact byte sizes + `sha256sum` prefix (or `stat`).
3. Create `~/lab-ia-local/exp-05/.venv`, install minimal telemetry deps, freeze to `requirements.lock`.
4. Record `git rev-parse HEAD` of the experiment repo and `~/llama.cpp` commit/build string in `env_snapshot.json`.

---

## 4. Directory Layout & Scripts

All Spark-side assets live strictly under `~/lab-ia-local/exp-05/`.

```text
~/lab-ia-local/exp-05/
├── .venv/                         # Isolated Python 3.12 venv (no torch, lightweight)
├── requirements.lock              # Pinned pip freeze output
├── config/
│   └── matrix.json                # Model paths, active_gb metadata, context depths, seeds, port 8105
├── scripts/
│   ├── 00_preflight.py            # Checks RAM headroom (>= 45 GiB free), GPU util, GGUF paths, llama.cpp CUDA, port 8105 free
│   ├── 01_run_llama_bench.py      # Runs llama-bench matrix (pp/tg/depth + KV FP16 vs Q8_0) with 1 Hz telemetry sidecar
│   ├── 02_run_server_ttft.py      # Manages llama-server (127.0.0.1:8105, -np 1) via Popen: warm-up, unique-entropy prompts, TTFT, RSS/VRAM delta, canary
│   ├── 03_telemetry_sampler.py    # Reusable 1 Hz daemon thread polling /proc/meminfo, psutil RSS, nvidia-smi GPU util & memory
│   ├── 04_aggregate_and_audit.py  # Computes medians/stds, BW efficiency (%), detects Traps #1-#4, exports metrics.json & 10 worst/anomaly traces
│   └── 05_plot_results.py         # Generates publication plots (prefill vs decode, KV scaling, Dense vs MoE BW efficiency)
└── artifacts/
    ├── env_snapshot.json          # Hardware, driver, CUDA, llama.cpp build, git commit, model file sizes
    ├── raw_llama_bench.jsonl      # Unmodified llama-bench JSON outputs per run
    ├── raw_server_runs.jsonl      # Per-repetition TTFT, prefill/decode tok/s, timings, memory deltas, offload audit
    ├── telemetry_1hz.csv          # Timestamped host RAM, process RSS, GPU util (%), external tenant load
    ├── canary_outputs.jsonl       # Deterministic (temp=0) canary prompt responses across all 4 models & KV precisions
    ├── anomalies_top10.json       # Exactly 10 worst-case / anomaly / edge-case traces (Delegation Contract)
    ├── metrics.json               # Consolidated schema-validated metrics + hypothesis pass/fail flags
    └── figures/                   # PNG/SVG charts rendered offline or post-burst
```

| Script | Single Responsibility |
| :--- | :--- |
| `00_preflight.py` | Abort-safe preflight: verifies `MemAvailable`, `nvidia-smi` tenant utilization, GGUF readability, CUDA offload support, and port `8105` availability. |
| `01_run_llama_bench.py` | Executes controlled `llama-bench` sweeps (`pp`, `tg`, `-d`, `-ctk/-ctv`) with `3` repeats + `1` warm-up; tags every run with concurrent GPU utilization. |
| `02_run_server_ttft.py` | Spawns and gracefully terminates (`Popen.terminate()`) `llama-server` per model/context config on `127.0.0.1:8105` (`-np 1`), feeds unique synthetic-entropy prompts per repeat, measures TTFT, KV memory delta, and runs the canary prompt. |
| `03_telemetry_sampler.py` | Background Python thread logging `MemAvailable`, `MemUsed`, server RSS, and `nvidia-smi` utilization/power at 1 Hz. |
| `04_aggregate_and_audit.py` | Validates Audit Traps #1–#4, computes `BW_eff (%)`, evaluates H1–H5 thresholds, and writes `metrics.json` + `anomalies_top10.json`. |
| `05_plot_results.py` | Offline/post-burst plotting of roofline/bandwidth efficiency, KV-cache memory growth, and Dense vs. MoE comparison. |

---

## 5. Run Matrix

All runs use `n_predict = 256` output tokens, `-ngl 99` (100% GPU offload verified in logs), `1` uncounted warm-up pass (`100` prompt / `50` gen), and **`3` timed repetitions** (reporting median and std). Every configuration stays strictly **`<= 60 GiB` peak unified memory**.

### Suite A — Core Matrix: Prefill vs. Decode & Context Scaling (`llama-bench` + `llama-server` TTFT)

| Run ID | Model (Cached Path) | Arch / Quant | Active GB | Context (`C`) | KV Precision | Est. Peak Unified Mem | Est. Wall Time (3 reps + warmup) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `A1-1k` | `qwen3-4b-q4_k_m.gguf` | Dense 4B / `Q4_K_M` | ~2.5 | `1,000` | `FP16` | `~4.5 GiB` | `~1.5 min` |
| `A1-8k` | `qwen3-4b-q4_k_m.gguf` | Dense 4B / `Q4_K_M` | ~2.5 | `8,000` | `FP16` | `~5.8 GiB` | `~2.0 min` |
| `A1-32k` | `qwen3-4b-q4_k_m.gguf` | Dense 4B / `Q4_K_M` | ~2.5 | `32,000` | `FP16` | `~9.5 GiB` | `~4.0 min` |
| `A2-1k` | `gemma-3-4b-it-Q8_0.gguf` | Dense 4B / `Q8_0` | ~4.1 | `1,000` | `FP16` | `~6.0 GiB` | `~1.5 min` |
| `A2-8k` | `gemma-3-4b-it-Q8_0.gguf` | Dense 4B / `Q8_0` | ~4.1 | `8,000` | `FP16` | `~7.2 GiB` | `~2.5 min` |
| `A2-32k` | `gemma-3-4b-it-Q8_0.gguf` | Dense 4B / `Q8_0` | ~4.1 | `32,000` | `FP16` | `~10.8 GiB` | `~4.5 min` |
| `A3-1k` | `Qwen3.5-9B-Q4_K_M.gguf` | Dense 9B / `Q4_K_M` | ~5.7 | `1,000` | `FP16` | `~8.0 GiB` | `~2.0 min` |
| `A3-8k` | `Qwen3.5-9B-Q4_K_M.gguf` | Dense 9B / `Q4_K_M` | ~5.7 | `8,000` | `FP16` | `~9.8 GiB` | `~3.0 min` |
| `A3-32k` | `Qwen3.5-9B-Q4_K_M.gguf` | Dense 9B / `Q4_K_M` | ~5.7 | `32,000` | `FP16` | `~14.5 GiB` | `~6.5 min` |
| `A4-1k` | `gemma-4-26B-A4B-it-Q8_0.gguf` | MoE 26B-A4B / `Q8_0` | ~4.3 | `1,000` | `FP16` | `~30.5 GiB` | `~3.0 min` |
| `A4-8k` | `gemma-4-26B-A4B-it-Q8_0.gguf` | MoE 26B-A4B / `Q8_0` | ~4.3 | `8,000` | `FP16` | `~32.5 GiB` | `~4.5 min` |
| `A4-32k` | `gemma-4-26B-A4B-it-Q8_0.gguf` | MoE 26B-A4B / `Q8_0` | ~4.3 | `32,000` | `FP16` | `~38.0 GiB` | `~9.0 min` |

### Suite B — Secondary Experiment: KV-Cache Quantization at `32,000` Tokens (`FP16` vs. `Q8_0`)

Requires `-fa 1` (Flash Attention enabled in `llama.cpp` for quantized V-cache `-ctv q8_0`). Compare directly against `A*-32k` (`FP16` baseline, also run with `-fa 1` for parity).

| Run ID | Model | Context (`C`) | KV Precision (`-ctk / -ctv`) | Est. Peak Unified Mem | Est. Wall Time |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `B1-32k-q8` | `qwen3-4b-q4_k_m.gguf` | `32,000` | `q8_0 / q8_0` | `~7.0 GiB` | `~3.5 min` |
| `B2-32k-q8` | `gemma-3-4b-it-Q8_0.gguf` | `32,000` | `q8_0 / q8_0` | `~8.5 GiB` | `~4.0 min` |
| `B3-32k-q8` | `Qwen3.5-9B-Q4_K_M.gguf` | `32,000` | `q8_0 / q8_0` | `~11.5 GiB` | `~5.5 min` |
| `B4-32k-q8` | `gemma-4-26B-A4B-it-Q8_0.gguf` | `32,000` | `q8_0 / q8_0` | `~34.5 GiB` | `~8.0 min` |

### Suite C — Canary Prompt & Prefix-Cache Negative Control

| Run ID | Scope | Purpose | Est. Peak Mem | Est. Wall Time |
| :--- | :--- | :--- | :--- | :--- |
| `C1-canary` | All 4 models (`FP16` + `Q8_0` KV) via `llama-server` (`temp=0`, `seed=42`) | Verify zero quality/coherence collapse under KV `Q8_0` quantization (Delegation Contract) | `<= 38 GiB` | `~4.0 min` |
| `C2-prefix-trap` | `qwen3-4b-q4_k_m.gguf` at `8k` ctx: identical prompt twice vs. unique-entropy prompts | Empirical proof of Audit Trap #2 (prefix caching inflation) vs. cold prefill control | `~6.0 GiB` | `~2.0 min` |

- **Total Matrix Peak Memory:** `<= 38–40 GiB` (at least `20 GiB` below the `60 GiB` safe ceiling and `27 GiB` below the `67 GiB` measured available RAM).
- **Total Matrix Wall Time:** `~71 min` compute + `~15 min` setup/preflight/aggregation = **`~86 min` total** (fits in a single `2 h` Spark burst).

---

## 6. Execution Order (Cold Staging, Hot Burst)

| Phase | Location | Duration | Concrete Actions | Exit Gate |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 0: Cold Staging** | Local laptop (offline) | `~30 min` | Write `config/matrix.json` and `scripts/00..05*.py`; unit-test prompt entropy generator (verify 0% n-gram overlap between repeats), JSON/CSV parser, and `BW_eff` math with mock `llama-bench`/`llama-server` payloads. | All local unit tests pass; scripts lint-clean; zero hardcoded off-limits ports. |
| **Phase 1: Spark Preflight & Venv** | `dgx-spark` | `~10 min` | Transfer scripts to `~/lab-ia-local/exp-05/`, create `.venv`, freeze `requirements.lock`, run `00_preflight.py`. Check external GPU util (`nvidia-smi`). | `MemAvailable >= 45 GiB`, port `8105` free, CUDA `llama-bench` verified, `env_snapshot.json` written. |
| **Phase 2: Hot Burst — `llama-bench`** | `dgx-spark` | `~35 min` | Run `01_run_llama_bench.py` for Suite A (`M1 -> M1b -> M2 -> M3`) and Suite B (`FP16` vs `Q8_0` KV at 32k) with 1 Hz telemetry sidecar. | `raw_llama_bench.jsonl` complete; 100% GPU layers confirmed; peak RAM `<= 60 GiB`. |
| **Phase 3: Hot Burst — `llama-server` TTFT & Canary** | `dgx-spark` | `~35 min` | Run `02_run_server_ttft.py` on `127.0.0.1:8105` (`-np 1`, `--cache-reuse 0`): warm-up + 3 unique-entropy repeats per `(model, ctx)` + Suite B + Suite C (`C1-canary`, `C2-prefix-trap`). Clean server shutdown after each model. | `raw_server_runs.jsonl`, `canary_outputs.jsonl`, and `telemetry_1hz.csv` complete; port `8105` closed cleanly. |
| **Phase 4: Post-Lab Audit & Plotting** | `dgx-spark` or laptop | `~15 min` | Run `04_aggregate_and_audit.py` and `05_plot_results.py`; sync `artifacts/` back to local repo and fill in `README.md` result tables. | `metrics.json`, `anomalies_top10.json`, and figures pass all Delegation Contract checks. |

---

## 7. Telemetry & Artifacts (Delegation Contract)

Every required clause from `00-guia-maestra` §6 and `exp-05/README.md` §4–§5 is mapped to a concrete artifact:

| Contract Requirement | Artifact Path | Exact Schema / Contents |
| :--- | :--- | :--- |
| **Reproducibility** | `requirements.lock`, `artifacts/env_snapshot.json` | Exact `pip freeze`, `git rev-parse HEAD`, `llama-bench --version`, driver `580.173.02`, CUDA `13.0`, exact GGUF byte sizes, `SEED=42`. |
| **Structured Metrics** | `artifacts/metrics.json` | Per `(model, ctx, kv_type)`: `active_gb`, `total_gb`, `base_mem_gb`, `peak_mem_gb`, `delta_kv_gb`, `ttft_ms` (median, std), `prefill_tok_s` (median, std), `decode_tok_s` (median, std), `theoretical_decode_tok_s`, `bw_efficiency_pct`, `gpu_layers_offloaded_pct`, `concurrent_ext_gpu_util_median_pct`, `contended_flag`. |
| **1 Hz Hardware Telemetry** | `artifacts/telemetry_1hz.csv` | Columns: `ts_iso, run_id, mem_available_gib, mem_used_gib, proc_rss_gib, gpu_util_pct, gpu_mem_used_mib, gpu_power_w`. |
| **Bandwidth Efficiency Formula** | Computed in `04_aggregate_and_audit.py` | `BW_eff (%) = [(decode_tok_s * active_gb_read_per_token) / 273.0] * 100` (with KV-cache read bytes at context `C` also reported separately as `effective_read_gb = active_gb + kv_bytes_per_token_step` to explain 32k decode drop). |
| **Canary Prompt Audit** | `artifacts/canary_outputs.jsonl` | Fixed reasoning + formatting canary (`temp=0.0, top_k=1, top_p=1.0, seed=42`, canonical chat template) evaluated on all 4 models in both `FP16` and `Q8_0` KV-cache modes to verify zero repetition/degradation. |
| **10 Real Failures / Worst-Case Anomalies** | `artifacts/anomalies_top10.json` | **Exactly 10** raw, uncensored traces selected deterministically from: highest TTFT outliers, lowest `BW_eff (%)` runs, largest `std/median` variance runs, any `contended=true` spikes, `C2-prefix-trap` inflation trace, and any canary/format deviation. |
| **Audit Trap Proofs** | `metrics.json -> audit_checks` | Programmatic booleans for: `warmup_excluded`, `prompt_uniqueness_verified`, `gpu_offload_100pct`, `moe_active_gb_used`. |

---

## 8. Acceptance Checks Mapped to Hypotheses

| Hypothesis | Scientific Claim | Quantitative Pass Criteria (Isolated Window: Ext. GPU Util `< 10%`) | Failure / Discrepancy Trigger |
| :--- | :--- | :--- | :--- |
| **H1: Compute-Bound Prefill vs. Memory-Bound Decode** | Prefill (`GEMM`) achieves orders-of-magnitude higher throughput than decode (`GEMV`) on GB10 across all models. | `prefill_tok_s / decode_tok_s >= 5.0×` at `C = 1k` and `8k` for every model (`M1`, `M1b`, `M2`, `M3`). | Ratio `< 5.0×` -> check `-ngl 99` offload or Flash Attention `-fa 1`. |
| **H2: Inverse Active-Weight Decode Scaling** | Decode speed scales inversely with active weights transferred per token (`tok/s ≈ η · 273 / Active_GB`). | At `C = 1k`, `decode(M1 4B Q4) > decode(M1b 4B Q8) > decode(M2 9B Q4)`, and isolated `BW_eff (%)` falls within **`55%–85%`** of `273 GB/s`. | `BW_eff < 55%` -> inspect contention log (`concurrent_ext_gpu_util`), CPU offload, or kernel launch overhead; `BW_eff > 95%` -> check `active_gb` miscalculation. |
| **H3: MoE Decouples Capacity from Decode Latency** | MoE (`26B total / 4B active, Q8_0`) decodes near a `4B Q8_0` dense model (`M1b`), NOT a `26B` dense model (`~9.9 tok/s` ceiling). | `decode(M3 MoE 26B-A4B Q8) >= 2.5×` the naive total-weight ceiling (`273 / 27.5 ≈ 9.9 tok/s`, i.e. `>= 25 tok/s`) AND within `0.60×–1.15×` of `decode(M1b 4B Q8)` at `C = 1k`. | `decode(M3) < 15 tok/s` -> check expert routing overhead, partial CPU offload, or active-GB formula. |
| **H4: Linear KV-Cache Growth & Decode Degradation at 32k** | Moving from `1k -> 8k -> 32k` tokens increases KV memory roughly linearly (`O(C)`) and reduces decode `tok/s` due to extra KV read traffic per token. | `delta_kv_gb(32k) > 2.5× delta_kv_gb(8k)` (for full-attention models; note sliding-window layers in Gemma-3/4 if sub-linear) AND `decode_tok_s(32k) < decode_tok_s(1k)` across all models. | Zero memory growth or `prefill(32k) > 5,000 tok/s` -> Audit Trap #2 (prefix caching leak) or server context clamping (`-c < 32768`). |
| **H5: KV-Cache `Q8_0` Quantization Savings** | Quantizing KV-cache from `FP16` to `Q8_0` at `32k` cuts KV memory footprint by `~40%–50%` while preserving or improving decode speed and canary coherence. | `kv_mem_savings_pct >= 35%` at `32k` context, `decode_tok_s(Q8_0) >= 0.90× decode_tok_s(FP16)`, and `100%` canary pass rate (no repetition loops). | Savings `< 25%` -> verify `-fa 1 -ctk q8_0 -ctv q8_0` were actually applied in server startup logs. |

---

## 9. Risks & Mitigations

| Risk | Severity | Failure Signature | Concrete Mitigation |
| :--- | :--- | :--- | :--- |
| **1. Shared-Tenant Memory Bandwidth Contention** | **High** | Active tenant (`lora_venv` at 96% GPU util) shares the `273 GB/s` LPDDR5X bus, cutting measured `decode_tok_s` and `BW_eff` by `30%–70%`. | Check `nvidia-smi` before Phase 2/3; prefer an idle window (`< 10%` external GPU util). Always run `03_telemetry_sampler.py` at 1 Hz and flag any run with external GPU util `> 10%` as `contended=true` in `metrics.json` (never silently average contended and isolated runs). |
| **2. Unified Memory OOM (Zero Swap)** | **High** | `dgx-spark` has `0 GiB` swap and `67 GiB` available; exceeding `60 GiB` triggers Linux OOM killer, potentially disrupting the shared host. | Enforce hard pre-run guard in `00_preflight.py` and before each model launch (`if MemAvailable < estimated_peak + 8 GiB: abort`). Never load two models concurrently; shut down `llama-server` cleanly before loading the next model. |
| **3. `llama-server` Multi-Slot KV Blowup (`-np`)** | **Medium** | Default `llama-server` parallel slots (`-np > 1`) multiply KV-cache allocation or divide `-c` across slots, causing either unexpected OOM or silent context truncation at `32k`. | Always pass **`-np 1 -c 33280`** (32,000 prompt + 256 gen + chat-template margin) and `--no-context-shift`. Verify `n_ctx_per_slot >= 33280` in startup stderr logs. |
| **4. Prefix Caching Contamination (Audit Trap #2)** | **Medium** | `prefill_tok_s` jumps anomalously (`> 5,000 tok/s`) on repeats 2 & 3 because `llama-server` reuses KV state from repeat 1. | Pass `--cache-reuse 0` to `llama-server`, prepend a unique random UUID + generate distinct deterministic-seed random-vocabulary text per repetition (`seed + rep_idx`), and verify `0` cached prompt tokens in `/completion` response `timings`. |
| **5. Cold-Start NVMe Contamination (Audit Trap #1)** | **Medium** | Repeat 1 TTFT is `10×` slower than repeats 2–3 due to page-cache miss on `~27.5 GB` MoE GGUF. | Run an uncounted warm-up (`100` prompt / `50` gen) after model load; flag any run where `rep1_ttft > 1.5× median(rep2, rep3)` in `04_aggregate_and_audit.py`. |
| **6. Silent Partial CPU Offload (Audit Trap #3)** | **Medium** | Decode drops below `2 tok/s` because some layers fell back to ARM CPU. | Always pass `-ngl 99` and programmatically parse `llama.cpp` stderr for `offloaded X/X layers to GPU` (assert `offloaded == total`). |
| **7. Gemma-4 / Qwen3.5 `llama.cpp` Compatibility** | **Low–Med** | Cached `gemma-4-26B-A4B-it-Q8_0.gguf` or `Qwen3.5-9B-Q4_K_M.gguf` requires recent `llama.cpp` arch support or specific `-fa 1` flags. | Validate all 4 GGUFs with a 1-second `--dry-run` / `llama-bench -p 16 -n 8 -r 1` during `00_preflight.py` before starting the full sweep. |

---

## 10. Commands Cheat-Sheet

> [!IMPORTANT]
> **Cluster Safety Rules:** Never use `sudo`, never modify `~/lora_venv`, never terminate other tenants' processes, and never bind to off-limits ports (`8080`, `8084`, `8085`, `8086`, `8090`). Use **`127.0.0.1:8105`** exclusively for EXP-05 `llama-server` runs, and stop your own server cleanly via `Ctrl+C` (interactive) or Python `subprocess.Popen.terminate()`.

### 1. Environment Setup (Run Once on `dgx-spark`)
```bash
mkdir -p ~/lab-ia-local/exp-05/{config,scripts,artifacts/figures}
cd ~/lab-ia-local/exp-05
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install httpx numpy pandas matplotlib psutil
pip freeze > requirements.lock
```

### 2. Preflight: Check Memory Headroom, Tenant GPU Util, Port `8105` & CUDA `llama.cpp`
```bash
free -h
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,power.draw --format=csv
ss -tln | grep -E ':8105\b' || echo "Port 8105 is free"
export LD_LIBRARY_PATH="$HOME/llama.cpp/build/bin:${LD_LIBRARY_PATH:-}"
~/llama.cpp/build/bin/llama-bench --version
stat -c "%s %n" \
  ~/models/qwen3-4b/qwen3-4b-q4_k_m.gguf \
  ~/models/gemma-3-4b-it-GGUF/gemma-3-4b-it-Q8_0.gguf \
  ~/models/qwen3.5-9b/Qwen3.5-9B-Q4_K_M.gguf \
  ~/models/gemma-4-26B-A4B-it-GGUF/gemma-4-26B-A4B-it-Q8_0.gguf
```

### 3. `llama-bench` Smoke Test & Core Sweep Snippets
```bash
export LD_LIBRARY_PATH="$HOME/llama.cpp/build/bin:${LD_LIBRARY_PATH:-}"

# Quick 1-rep CUDA offload sanity check on MoE 26B-A4B
~/llama.cpp/build/bin/llama-bench \
  -m ~/models/gemma-4-26B-A4B-it-GGUF/gemma-4-26B-A4B-it-Q8_0.gguf \
  -ngl 99 -fa 1 -p 128 -n 32 -r 1 -o json

# Prefill (pp) sweep at 1k, 8k, 32k (3 reps, FP16 KV)
~/llama.cpp/build/bin/llama-bench \
  -m ~/models/qwen3.5-9b/Qwen3.5-9B-Q4_K_M.gguf \
  -ngl 99 -fa 1 -p 1000,8000,32000 -n 0 -r 3 -o json

# Decode (tg=256) at KV depth 1k, 8k, 32k (FP16 vs Q8_0 KV)
~/llama.cpp/build/bin/llama-bench \
  -m ~/models/qwen3.5-9b/Qwen3.5-9B-Q4_K_M.gguf \
  -ngl 99 -fa 1 -p 0 -n 256 -d 1000,8000,32000 -ctk f16 -ctv f16 -r 3 -o json

~/llama.cpp/build/bin/llama-bench \
  -m ~/models/qwen3.5-9b/Qwen3.5-9B-Q4_K_M.gguf \
  -ngl 99 -fa 1 -p 0 -n 256 -d 32000 -ctk q8_0 -ctv q8_0 -r 3 -o json
```

### 4. `llama-server` Single-Slot TTFT & Canary Launch (Bound Strictly to `127.0.0.1:8105`)
```bash
export LD_LIBRARY_PATH="$HOME/llama.cpp/build/bin:${LD_LIBRARY_PATH:-}"

# FP16 KV-cache mode (stop with Ctrl+C when done; orchestrator uses Popen.terminate())
~/llama.cpp/build/bin/llama-server \
  -m ~/models/gemma-4-26B-A4B-it-GGUF/gemma-4-26B-A4B-it-Q8_0.gguf \
  --host 127.0.0.1 --port 8105 \
  -ngl 99 -fa 1 -np 1 -c 33280 \
  --cache-reuse 0 --no-context-shift \
  -ctk f16 -ctv f16

# Q8_0 KV-cache mode (Suite B at 32k context)
~/llama.cpp/build/bin/llama-server \
  -m ~/models/gemma-4-26B-A4B-it-GGUF/gemma-4-26B-A4B-it-Q8_0.gguf \
  --host 127.0.0.1 --port 8105 \
  -ngl 99 -fa 1 -np 1 -c 33280 \
  --cache-reuse 0 --no-context-shift \
  -ctk q8_0 -ctv q8_0
```

### 5. Orchestrated Pipeline Execution (On `dgx-spark`)
```bash
cd ~/lab-ia-local/exp-05
source .venv/bin/activate
python scripts/00_preflight.py
python scripts/01_run_llama_bench.py --config config/matrix.json
python scripts/02_run_server_ttft.py --config config/matrix.json --port 8105
python scripts/04_aggregate_and_audit.py --artifacts artifacts/
python scripts/05_plot_results.py --metrics artifacts/metrics.json --out artifacts/figures/
```
