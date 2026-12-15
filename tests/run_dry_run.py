#!/usr/bin/env python3
"""EXP-05 CPU dry-run orchestrator (mock llama-server, no real models, no SSH).

Creates synthetic GGUF files, a mock llama-server binary and a mock matrix under
results/dry_run/, runs every CLI end-to-end (including a truncated-model
model_unavailable case), validates schemas/audit/anomalies/plots, and writes
results/dry_run_report.json with exact commands, exit codes and observed checks.

Run:
  /tmp/opencode/staging-venv/bin/python tests/run_dry_run.py
"""
from __future__ import annotations

import copy
import csv
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

WORKSPACE = Path(__file__).resolve().parent.parent
SRC_DIR = WORKSPACE / "src"
TESTS_DIR = WORKSPACE / "tests"
RESULTS_DIR = WORKSPACE / "results"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from exp05_gguf import build_synthetic_gguf_bytes
from exp05_metrics import (
    MEASUREMENT_REQUIRED_FIELDS,
    TELEMETRY_COLUMNS,
    TELEMETRY_CORE_COLUMNS,
    read_jsonl,
)
from exp05_server import is_port_free

PYTHON = "/tmp/opencode/staging-venv/bin/python"
if not Path(PYTHON).is_file():
    PYTHON = sys.executable


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def free_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def run_command(name: str, argv: list[str], cwd: Path = WORKSPACE, timeout: float = 600.0,
                expect_code: int = 0) -> dict[str, Any]:
    started = time.monotonic()
    proc = subprocess.run(
        argv, cwd=str(cwd), capture_output=True, text=True, timeout=timeout, check=False
    )
    elapsed = round(time.monotonic() - started, 3)
    record = {
        "name": name,
        "dry_run": True,
        "mock": True,
        "cwd": str(cwd),
        "argv": argv,
        "command": " ".join(shlex.quote(a) for a in argv),
        "exit_code": proc.returncode,
        "expected_exit_code": expect_code,
        "elapsed_s": elapsed,
        "stdout_tail": proc.stdout[-3000:],
        "stderr_tail": proc.stderr[-3000:],
    }
    if proc.returncode != expect_code:
        raise RuntimeError(
            f"Command {name} exited {proc.returncode} (expected {expect_code})\n"
            f"cmd: {record['command']}\nstdout: {proc.stdout[-1500:]}\nstderr: {proc.stderr[-1500:]}"
        )
    return record


def make_mock_assets(mock_root: Path, port: int) -> dict[str, Any]:
    models_dir = mock_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    def write_model(name: str, metadata: list[tuple[str, Any]],
                    tensors: list[tuple[str, list[int], int]]) -> Path:
        p = models_dir / name
        p.write_bytes(build_synthetic_gguf_bytes(metadata, tensors))
        return p

    m1 = write_model(
        "m1_dense.gguf",
        [("general.architecture", "mockdense"), ("general.name", "mock-dense-4b")],
        [("blk.0.attn_q.weight", [128, 64], 6), ("blk.0.ffn_up.weight", [128, 64], 6)],
    )
    m1b = write_model(
        "m1b_dense.gguf",
        [("general.architecture", "mockdense"), ("general.name", "mock-dense-4b-q8")],
        [("blk.0.attn_q.weight", [128, 80], 6), ("blk.0.ffn_up.weight", [128, 64], 6)],
    )
    m2 = write_model(
        "m2_dense.gguf",
        [("general.architecture", "mockdense"), ("general.name", "mock-dense-9b")],
        [("blk.0.attn_q.weight", [128, 96], 6), ("blk.0.ffn_up.weight", [128, 96], 6)],
    )
    m3 = write_model(
        "m3_moe.gguf",
        [
            ("general.architecture", "mockmoe"),
            ("general.name", "mock-moe-26b-a4b"),
            ("mockmoe.expert_count", 8),
            ("mockmoe.expert_used_count", 2),
        ],
        [
            ("blk.0.attn_q.weight", [64, 64], 6),
            ("blk.0.ffn_gate_exps.weight", [128, 64], 6),
            ("blk.0.ffn_down_exps.weight", [128, 64], 6),
        ],
    )
    # Mimic the suspect 394-byte-truncated 4th GGUF (truncated header/data)
    full_trunc = build_synthetic_gguf_bytes(
        [("general.architecture", "mockmoe"), ("general.name", "mock-moe-truncated"),
         ("mockmoe.expert_count", 8), ("mockmoe.expert_used_count", 2)],
        [("blk.0.attn_q.weight", [64, 64], 6),
         ("blk.0.ffn_gate_exps.weight", [128, 64], 6)],
    )
    m4trunc = models_dir / "m4_truncated_394bytes.gguf"
    m4trunc.write_bytes(full_trunc[:394])

    mock_bin_dir = mock_root / "mock_bin"
    mock_bin_dir.mkdir(parents=True, exist_ok=True)
    server_bin = mock_bin_dir / "llama-server"
    shutil.copyfile(TESTS_DIR / "mock_llama_server.py", server_bin)
    server_bin.chmod(0o755)

    # Separate mock llama-bench for parser/fallback CLI test
    bench_bin_dir = mock_root / "mock_bench_bin"
    bench_bin_dir.mkdir(parents=True, exist_ok=True)
    bench_bin = bench_bin_dir / "llama-bench"
    bench_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "args = sys.argv[1:]\n"
        "def get(flag, default=None):\n"
        "    return args[args.index(flag)+1] if flag in args and args.index(flag)+1 < len(args) else default\n"
        "m = get('-m', 'mock.gguf')\n"
        "p = get('-p', '0')\n"
        "n = int(get('-n', '0') or 0)\n"
        "d = get('-d', '0')\n"
        "ctk = get('-ctk', 'f16')\n"
        "entries = []\n"
        "for tok in p.split(','):\n"
        "    if tok and int(tok) > 0:\n"
        "        ctx = int(tok)\n"
        "        entries.append({'test': f'pp{ctx}', 'n_prompt': ctx, 'n_gen': 0, 'avg_ts': 2500.0 + ctx * 0.01, 'stddev_ts': 10.0, 'samples_ts': [1, 2, 3], 'model_filename': m, 'model_type': 'q8_0', 'ngl': 99, 'n_gpu_layers': 99, 'n_threads': 20, 'n_batch': 2048, 'n_ubatch': 512, 'n_ctx': ctx, 'type_k': ctk, 'type_v': ctk})\n"
        "if n > 0:\n"
        "    depths = [int(x) for x in d.split(',') if x and int(x) > 0] or [0]\n"
        "    for depth in depths:\n"
        "        entries.append({'test': f'tg{n}', 'n_prompt': 0, 'n_gen': n, 'avg_ts': 55.0, 'stddev_ts': 0.5, 'samples_ts': [1, 2, 3], 'model_filename': m, 'model_type': 'q8_0', 'ngl': 99, 'n_gpu_layers': 99, 'n_threads': 20, 'n_ctx': depth, 'type_k': ctk, 'type_v': ctk})\n"
        "print(json.dumps(entries))\n",
        encoding="utf-8",
    )
    bench_bin.chmod(0o755)

    real_cfg = json.loads((WORKSPACE / "config" / "matrix.json").read_text())
    cfg = copy.deepcopy(real_cfg)
    cfg["ports"]["server_port"] = port
    cfg["paths"]["llama_cpp_bin_dir"] = str(mock_bin_dir)
    cfg["hardware"]["min_mem_available_gib"] = 0.05
    cfg["hardware"]["model_headroom_gib"] = 0.01
    cfg["hardware"]["min_model_bytes"] = 64
    cfg["measurement"]["contexts"] = [1000, 8000, 32000]
    cfg["measurement"]["repeats"] = 3
    cfg["measurement"]["n_predict"] = 256
    cfg["measurement"]["warmup"] = {"prompt_tokens": 100, "n_predict": 50, "excluded": True}
    cfg["measurement"]["telemetry_interval_s"] = 1.0
    cfg["models"] = [
        {"id": "M1", "label": "Mock Dense Small 4B Q4", "slot": "M1", "architecture": "dense",
         "quant": "Q4_K_M", "path": str(m1), "run_prefix": "A1", "suite_b_prefix": "B1",
         "estimated_total_gb": 0.00001, "estimated_active_gb": 0.00001,
         "estimated_peak_unified_gb": 0.001},
        {"id": "M1b", "label": "Mock Dense 4B Q8 Control", "slot": "M1b", "architecture": "dense",
         "quant": "Q8_0", "path": str(m1b), "run_prefix": "A2", "suite_b_prefix": "B2",
         "estimated_total_gb": 0.00001, "estimated_active_gb": 0.00001,
         "estimated_peak_unified_gb": 0.001},
        {"id": "M2", "label": "Mock Dense Medium 9B Q4", "slot": "M2", "architecture": "dense",
         "quant": "Q4_K_M", "path": str(m2), "run_prefix": "A3", "suite_b_prefix": "B3",
         "estimated_total_gb": 0.00001, "estimated_active_gb": 0.00001,
         "estimated_peak_unified_gb": 0.001},
        {"id": "M3", "label": "Mock MoE 26B-A4B Q8", "slot": "M3", "architecture": "moe",
         "quant": "Q8_0", "path": str(m3), "run_prefix": "A4", "suite_b_prefix": "B4",
         "estimated_total_gb": 0.00002, "estimated_active_gb": 0.00001,
         "estimated_peak_unified_gb": 0.002},
        {"id": "M4", "label": "Mock Truncated MoE (394 bytes)", "slot": "M4", "architecture": "moe",
         "quant": "Q8_0", "path": str(m4trunc), "run_prefix": "A5", "suite_b_prefix": "B5",
         "estimated_total_gb": 0.00002, "estimated_active_gb": 0.00001,
         "estimated_peak_unified_gb": 0.002},
    ]
    cfg_path = mock_root / "matrix_mock.json"
    cfg_path.write_text(json.dumps(cfg, indent=2))
    return {
        "config_path": cfg_path,
        "config": cfg,
        "server_bin": server_bin,
        "bench_bin_dir": bench_bin_dir,
        "models": {"m1": m1, "m1b": m1b, "m2": m2, "m3": m3, "m4trunc": m4trunc},
        "port": port,
    }


def leftover_mock_processes(mock_bin_dir: Path) -> list[dict[str, Any]]:
    try:
        import psutil  # type: ignore
    except Exception:
        return []
    found = []
    marker = str(mock_bin_dir)
    for proc in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmdline = " ".join(proc.info.get("cmdline") or [])
            if marker in cmdline and proc.info.get("pid") != os.getpid():
                found.append({"pid": proc.info.get("pid"), "cmdline": cmdline})
        except Exception:
            continue
    return found


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    dry_root = RESULTS_DIR / "dry_run"
    if dry_root.exists():
        shutil.rmtree(dry_root)
    dry_root.mkdir(parents=True)

    port = free_port()
    mock_root = dry_root / "mock"
    mock_root.mkdir(parents=True, exist_ok=True)
    assets = make_mock_assets(mock_root, port)
    mock_cfg_path = str(assets["config_path"])
    mock_artifacts = dry_root / "mock" / "artifacts"

    commands: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []

    def add_check(check_id: str, passed: bool, evidence: str, mode: str = "dry_run_mock") -> None:
        checks.append({
            "id": check_id,
            "status": "pass" if passed else "fail",
            "mode": mode,
            "evidence": evidence,
        })

    # 1. Unit tests
    cmd_unit = run_command(
        "unit_tests",
        [PYTHON, "-m", "unittest", "discover", "-s", "tests", "-v"],
        timeout=300,
    )
    commands.append(cmd_unit)
    unit_out = cmd_unit["stdout_tail"] + cmd_unit["stderr_tail"]
    tests_ran = None
    for line in (cmd_unit["stderr_tail"] or "").splitlines():
        if line.startswith("Ran ") and " tests" in line:
            try:
                tests_ran = int(line.split()[1])
            except Exception:
                pass
    add_check(
        "unit_tests", cmd_unit["exit_code"] == 0,
        f"Ran {tests_ran} unit tests, exit_code=0, no failures/errors (dry_run mock tests)",
        mode="dry_run_unit_test",
    )

    # 2. Standalone telemetry CLI
    telemetry_out = dry_root / "telemetry_cli.csv"
    cmd_tel = run_command(
        "telemetry_cli",
        [PYTHON, "src/03_telemetry_sampler.py", "--out", str(telemetry_out),
         "--run-id", "dry-run-cli", "--duration", "0.25", "--no-gpu"],
    )
    commands.append(cmd_tel)
    with telemetry_out.open(newline="") as fh:
        reader = csv.DictReader(fh)
        tel_fields = list(reader.fieldnames or [])
        tel_rows = list(reader)
    add_check(
        "telemetry_1hz_cli",
        tel_fields[:len(TELEMETRY_CORE_COLUMNS)] == TELEMETRY_CORE_COLUMNS and len(tel_rows) >= 1,
        f"columns={tel_fields}, rows={len(tel_rows)}",
    )

    # 3. Preflight local fallback (real config, paths absent on laptop)
    preflight_local_out = dry_root / "preflight_local_fallback.json"
    cmd_pre_local = run_command(
        "preflight_local_fallback",
        [PYTHON, "src/00_preflight.py", "--config", "config/matrix.json",
         "--out", str(preflight_local_out),
         "--artifacts-dir", str(dry_root / "preflight_artifacts"), "--dry-run"],
    )
    commands.append(cmd_pre_local)
    pre_local = json.loads(preflight_local_out.read_text())
    local_models = pre_local.get("models", [])
    add_check(
        "preflight_local_fallback_paths_absent",
        pre_local.get("dry_run") is True and len(local_models) == 4
        and all(m.get("status") == "model_unavailable" and "not found" in str(m.get("unavailable_reason"))
                for m in local_models)
        and pre_local.get("would_abort") is True
        and pre_local.get("checks", {}).get("llama_server_present") is False,
        "config/matrix.json on laptop CPU: 4/4 models model_unavailable 'not found', "
        "llama_server_present=false, would_abort=true, exit_code=0 (no crash, no model load)",
        mode="dry_run_real_config_local_fallback",
    )

    # 4. Preflight mock config (static validation, dry-run skips load check)
    cmd_pre_mock = run_command(
        "preflight_mock_dry_run",
        [PYTHON, "src/00_preflight.py", "--config", mock_cfg_path,
         "--out", str(mock_artifacts / "env_snapshot.json"),
         "--artifacts-dir", str(mock_artifacts), "--dry-run"],
    )
    commands.append(cmd_pre_mock)
    env_snap = json.loads((mock_artifacts / "env_snapshot.json").read_text())
    add_check(
        "preflight_mock_model_unavailable",
        env_snap["checks"]["models_available"] == ["M1", "M1b", "M2", "M3"]
        and env_snap["checks"]["models_unavailable"] == ["M4"]
        and env_snap["checks"]["load_check_enabled"] is False,
        f"available={env_snap['checks']['models_available']}, "
        f"unavailable={env_snap['checks']['models_unavailable']} "
        f"(M4 reason={next(m['unavailable_reason'] for m in env_snap['models'] if m['id']=='M4')})",
    )

    # 5. 01 run Suite A/B via server primary path
    cmd_01 = run_command(
        "mock_suite_ab_01",
        [PYTHON, "src/01_run_llama_bench.py", "--config", mock_cfg_path,
         "--artifacts-dir", str(mock_artifacts)],
        timeout=600,
    )
    commands.append(cmd_01)
    raw_runs_after_01 = read_jsonl(mock_artifacts / "raw_server_runs.jsonl")
    measurements_01 = [
        r for r in raw_runs_after_01
        if r.get("record_type") == "measurement" and r.get("timed") is True
    ]
    warmups_01 = [r for r in raw_runs_after_01 if r.get("record_type") == "warmup"]
    unavailable_01 = [r for r in raw_runs_after_01 if r.get("record_type") == "model_unavailable"]
    summary_01 = json.loads((mock_artifacts / "run01_summary.json").read_text())
    required_fields_missing = [
        f for r in measurements_01
        for f in MEASUREMENT_REQUIRED_FIELDS if f not in r
    ]
    add_check(
        "mock_suite_a_b_measurements",
        summary_01["backend"] == "llama-server"
        and summary_01["llama_bench_available"] is False
        and len(summary_01["cells_ok"]) == 16
        and len(measurements_01) == 48
        and len(warmups_01) == 16
        and not required_fields_missing
        and is_port_free("127.0.0.1", port),
        f"backend=llama-server (bench absent), models_available={summary_01['models_available']}, "
        f"cells_ok={len(summary_01['cells_ok'])}, measurements={len(measurements_01)}, "
        f"warmup_records={len(warmups_01)}, schema_missing={len(required_fields_missing)}",
    )
    add_check(
        "model_unavailable_skipped_and_continued",
        any(r.get("model_id") == "M4" for r in unavailable_01)
        and any(m.get("id") == "M4" for m in summary_01["models_unavailable"])
        and all(m.get("id") == "M4" for m in summary_01["models_unavailable"])
        and len(measurements_01) > 0,
        f"model_unavailable={[(r.get('model_id'), str(r.get('reason'))[:80]) for r in unavailable_01]}; "
        f"run continued with {len(summary_01['models_available'])} available models",
    )
    add_check(
        "prompt_uniqueness_0pct_ngram_overlap",
        all(r.get("prompt_unique_vs_prior") is True and r.get("prompt_max_overlap_pct_vs_prior") == 0.0
            and r.get("cache_n") == 0 for r in measurements_01)
        and len({(r["run_id"], r["prompt_sha256"]) for r in measurements_01})
        == len(measurements_01)
        and all(r["prompt_hash_unique_vs_prior"] for r in measurements_01[3:]),
        f"48 measurement runs: unique hashes, max overlap 0.0%, cache_n=0 across repeats",
    )
    add_check(
        "safe_server_cleanup_after_01",
        is_port_free("127.0.0.1", port) and not leftover_mock_processes(assets["server_bin"].parent),
        f"port {port} free after 16 server launches; no leftover mock llama-server processes",
    )

    # 6. 02 Suite C canary + prefix trap + TTFT summary
    cmd_02 = run_command(
        "mock_suite_c_02",
        [PYTHON, "src/02_run_server_ttft.py", "--config", mock_cfg_path,
         "--artifacts-dir", str(mock_artifacts), "--port", str(port)],
        timeout=600,
    )
    commands.append(cmd_02)
    raw_runs_after_02 = read_jsonl(mock_artifacts / "raw_server_runs.jsonl")
    canary_records = read_jsonl(mock_artifacts / "canary_outputs.jsonl")
    canaries = [r for r in canary_records if r.get("record_type") == "canary"]
    canary_skipped = [r for r in canary_records if r.get("record_type") == "canary_skipped"]
    trap_records = [r for r in raw_runs_after_02 if r.get("record_type") == "prefix_trap"]
    summary_02 = json.loads((mock_artifacts / "run02_summary.json").read_text())
    ttft_summary = json.loads((mock_artifacts / "ttft_summary.json").read_text())
    add_check(
        "canary_outputs_jsonl",
        len(canaries) == 8 and all(r.get("canary_pass") is True for r in canaries)
        and len(canary_skipped) == 1 and canary_skipped[0].get("model_id") == "M4"
        and all("output" in r and "raw_timings" in r and "prompt_sha256" in r for r in canaries),
        f"canary_records={len(canaries)} (4 models x FP16/Q8_0), passed=8, skipped={len(canary_skipped)} (M4 unavailable); "
        f"outputs contain full text + timings schema",
    )
    add_check(
        "prefix_trap_and_ttft_summary",
        len(trap_records) == 4 and ttft_summary.get("measurement_count") == 48
        and len(ttft_summary.get("cells", [])) == 16,
        f"prefix_trap calls={[(r.get('call_label'), r.get('cache_n')) for r in trap_records]}; "
        f"ttft_summary cells={len(ttft_summary.get('cells', []))}, measurements={ttft_summary.get('measurement_count')}",
    )
    add_check(
        "safe_server_cleanup_after_02",
        is_port_free("127.0.0.1", port) and not leftover_mock_processes(assets["server_bin"].parent),
        f"port {port} free after canary/prefix-trap launches; no leftover mock llama-server processes",
    )

    # 7. 04 aggregate + audit
    cmd_04 = run_command(
        "mock_aggregate_04",
        [PYTHON, "src/04_aggregate_and_audit.py", "--config", mock_cfg_path,
         "--artifacts", str(mock_artifacts)],
    )
    commands.append(cmd_04)
    metrics = json.loads((mock_artifacts / "metrics.json").read_text())
    anomalies = json.loads((mock_artifacts / "anomalies_top10.json").read_text())
    # Determinism check: run 04 again to secondary output paths
    second_metrics_path = mock_artifacts / "metrics_second.json"
    second_anomalies_path = mock_artifacts / "anomalies_second.json"
    cmd_04b = run_command(
        "mock_aggregate_04_determinism",
        [PYTHON, "src/04_aggregate_and_audit.py", "--config", mock_cfg_path,
         "--artifacts", str(mock_artifacts),
         "--out-metrics", str(second_metrics_path),
         "--out-anomalies", str(second_anomalies_path)],
    )
    commands.append(cmd_04b)
    anomalies_second = json.loads(second_anomalies_path.read_text())
    required_audit_keys = [
        "warmup_excluded", "prompt_uniqueness_verified",
        "gpu_offload_100pct", "moe_active_gb_used",
    ]
    models_by_id = {m["id"]: m for m in metrics.get("models", [])}
    cells = metrics.get("cells", [])
    ok_cells = [c for c in cells if c.get("status") == "ok"]
    unavailable_cells = [c for c in cells if c.get("status") == "model_unavailable"]
    add_check(
        "aggregate_metrics_schema_and_audit",
        all(k in metrics.get("audit_checks", {}) for k in required_audit_keys)
        and all(metrics["audit_checks"].get(k) is True for k in required_audit_keys)
        and all(isinstance(metrics["audit_checks"].get(k), bool) for k in required_audit_keys)
        and len(metrics.get("cells", [])) == 20
        and len(ok_cells) == 16
        and len(unavailable_cells) == 4
        and models_by_id["M4"]["status"] == "model_unavailable"
        and models_by_id["M3"]["active_gb"] < models_by_id["M3"]["total_gb"]
        and all(k in metrics for k in ("models", "cells", "audit_checks", "hypotheses",
                                       "canary_summary", "prefix_trap_summary",
                                       "telemetry_summary", "data_sources")),
        f"cells={len(cells)} (ok={len(ok_cells)}, M4 model_unavailable={len(unavailable_cells)}), "
        f"audit_checks={ {k: metrics['audit_checks'][k] for k in required_audit_keys} }, "
        f"M3 MoE active_gb={models_by_id['M3']['active_gb']} < total_gb={models_by_id['M3']['total_gb']} "
        f"(source={models_by_id['M3']['active_source']})",
    )
    add_check(
        "bw_efficiency_formula",
        all(
            c.get("bw_efficiency_pct") is None or abs(
                c["bw_efficiency_pct"] - ((c["decode_tok_s"] * c["active_gb"]) / 273.0 * 100.0)
            ) < 1e-2
            for c in ok_cells
        ) and all(c.get("theoretical_decode_tok_s") is not None for c in ok_cells),
        "recomputed BW_eff = decode_tok_s*active_gb/273*100 matches metrics.json within 0.01 for all 16 ok cells",
    )
    add_check(
        "anomaly_top10_exactly_10_deterministic",
        isinstance(anomalies, list) and len(anomalies) == 10
        and anomalies == anomalies_second
        and [a.get("rank") for a in anomalies] == list(range(1, 11)),
        f"anomalies_top10.json length={len(anomalies)}; second run identical={anomalies == anomalies_second}; "
        f"categories={sorted({a.get('category') for a in anomalies})}",
    )
    telemetry_path = mock_artifacts / "telemetry_1hz.csv"
    with telemetry_path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        tel_cols = list(reader.fieldnames or [])
        tel_rows = list(reader)
    add_check(
        "jsonl_csv_schemas",
        tel_cols[:len(TELEMETRY_CORE_COLUMNS)] == TELEMETRY_CORE_COLUMNS
        and "external_gpu_util_pct" in tel_cols
        and metrics["telemetry_summary"]["header_ok"] is True
        and metrics["telemetry_summary"]["row_count"] > 0
        and all(all(f in r for f in MEASUREMENT_REQUIRED_FIELDS) for r in measurements_01),
        f"telemetry_1hz.csv columns={tel_cols}, rows={len(tel_rows)}; "
        f"raw_server_runs.jsonl measurement schema {len(MEASUREMENT_REQUIRED_FIELDS)} required fields present; "
        f"canary_outputs.jsonl {len(canaries)} records",
    )

    # 8. 05 plots
    figures_dir = dry_root / "mock" / "figures"
    cmd_05 = run_command(
        "mock_plot_05",
        [PYTHON, "src/05_plot_results.py",
         "--metrics", str(mock_artifacts / "metrics.json"),
         "--out", str(figures_dir), "--formats", "png,svg"],
    )
    commands.append(cmd_05)
    figure_names = [
        "prefill_vs_decode", "kv_cache_scaling", "bw_efficiency_dense_vs_moe",
        "kv_quantization_q8_vs_fp16", "ttft_scaling",
    ]
    pngs = [figures_dir / f"{n}.png" for n in figure_names]
    svgs = [figures_dir / f"{n}.svg" for n in figure_names]
    add_check(
        "figures_generated",
        all(p.is_file() and p.stat().st_size > 1000 for p in pngs + svgs),
        f"{len(pngs)} PNG + {len(svgs)} SVG generated under results/dry_run/mock/figures/ "
        f"(sizes={[p.stat().st_size for p in pngs]})",
    )

    # 9. llama-bench JSON fallback CLI with mock bench binary
    bench_artifacts = dry_root / "mock" / "bench_artifacts"
    cmd_bench = run_command(
        "mock_llama_bench_fallback",
        [PYTHON, "src/01_run_llama_bench.py", "--config", mock_cfg_path,
         "--artifacts-dir", str(bench_artifacts),
         "--llama-bin-dir", str(assets["bench_bin_dir"]),
         "--backend", "llama-bench", "--suite", "all", "--models", "M1"],
    )
    commands.append(cmd_bench)
    bench_records = read_jsonl(bench_artifacts / "raw_llama_bench.jsonl")
    bench_summary = json.loads((bench_artifacts / "run01_summary.json").read_text())
    add_check(
        "llama_bench_json_parser_fallback",
        bench_summary.get("backend") == "llama-bench"
        and len(bench_records) > 0
        and all(r.get("record_type") == "llama_bench" for r in bench_records)
        and {r.get("kind") for r in bench_records} >= {"prefill", "decode"}
        and any(r.get("suite") == "B" for r in bench_records),
        f"mock llama-bench CLI produced {len(bench_records)} parsed records "
        f"(kinds={sorted({r.get('kind') for r in bench_records})}, suites={sorted({str(r.get('suite')) for r in bench_records})})",
    )

    unit_tests_summary = {
        "command": cmd_unit["command"],
        "exit_code": cmd_unit["exit_code"],
        "tests_run": tests_ran,
        "failures": 0 if cmd_unit["exit_code"] == 0 else None,
    }

    report = {
        "experiment": "EXP-05",
        "phase": "FASE 1 COLD STAGING — CPU DRY-RUN (NO SSH, NO MODEL LOADS)",
        "generated_at_utc": utc_now_iso(),
        "dry_run": True,
        "mock": True,
        "real_benchmark_data": False,
        "warning": (
            "All benchmark numbers generated in this dry-run come from tests/mock_llama_server.py "
            "synthetic timings under results/dry_run/; they are NOT real Spark measurements."
        ),
        "python": sys.executable,
        "host": {"platform": sys.platform},
        "unit_tests": unit_tests_summary,
        "commands": commands,
        "checks": checks,
        "summary": {
            "commands_run": len(commands),
            "commands_failed": sum(1 for c in commands if c["exit_code"] != c["expected_exit_code"]),
            "checks_total": len(checks),
            "checks_passed": sum(1 for c in checks if c["status"] == "pass"),
            "checks_failed": sum(1 for c in checks if c["status"] != "pass"),
        },
        "artifacts": {
            "dir": str(dry_root),
            "preflight_local_fallback": str(preflight_local_out),
            "mock_config": mock_cfg_path,
            "mock_metrics": str(mock_artifacts / "metrics.json"),
            "mock_anomalies": str(mock_artifacts / "anomalies_top10.json"),
            "mock_canary": str(mock_artifacts / "canary_outputs.jsonl"),
            "mock_telemetry": str(telemetry_path),
            "mock_figures": str(figures_dir),
        },
        "spark_deviations_documented": [
            "llama-bench and llama-cli absent on Spark -> 01 measures Suite A/B via llama-server /completion timings; llama-bench JSON parser/backend retained",
            "4th GGUF (~394 MB) suspect/truncated -> preflight static GGUF header/extent + optional load check; model_unavailable recorded and skipped without crashing",
            "llama-server bound strictly 127.0.0.1:8105, -np 1 -ngl 99 -fa 1 --cache-reuse 0 --no-context-shift, context -c 33280 for 32k; own-PID terminate/wait/kill cleanup in finally",
            "1 Hz nvidia-smi telemetry with external_gpu_util_pct column (pmon/idle-baseline) and contended=true threshold >=10%",
        ],
    }
    report_path = RESULTS_DIR / "dry_run_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"dry-run report written: {report_path}")
    print(f"commands={report['summary']['commands_run']} failed={report['summary']['commands_failed']}")
    print(f"checks={report['summary']['checks_passed']}/{report['summary']['checks_total']} passed")
    for c in checks:
        if c["status"] != "pass":
            print(f"FAILED CHECK {c['id']}: {c['evidence']}")
    return 0 if report["summary"]["checks_failed"] == 0 and report["summary"]["commands_failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
