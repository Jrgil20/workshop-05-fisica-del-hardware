#!/usr/bin/env python3
"""CPU dry-run/unit tests for EXP-05 (no model loads, no SSH, no GPU).

Run with:
  /tmp/opencode/staging-venv/bin/python -m unittest discover -s tests -v
"""
from __future__ import annotations

import copy
import csv
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
SRC_DIR = WORKSPACE / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from exp05_analysis import select_anomalies_top10
from exp05_gguf import (
    build_synthetic_gguf_bytes,
    inspect_gguf,
    model_static_availability,
)
from exp05_metrics import (
    CONTENTION_THRESHOLD_PCT,
    MEASUREMENT_REQUIRED_FIELDS,
    TELEMETRY_COLUMNS,
    TELEMETRY_CORE_COLUMNS,
    BenchParseError,
    TimingsParseError,
    classify_contention,
    compute_bw_metrics,
    is_contended,
    parse_llama_bench_json,
    parse_server_log,
    parse_server_timings,
)
from exp05_prompts import (
    PromptGenerator,
    max_pairwise_overlap_pct,
    pairwise_ngram_overlap,
    verify_prompt_uniqueness,
)
from exp05_runner import (
    PROJECT_ROOT,
    evaluate_canary_output,
    resolve_model_info,
    run_measurement_cell,
)
from exp05_server import (
    CompletionError,
    LlamaServer,
    ServerStartError,
    build_server_command,
    is_port_free,
    validate_host_port,
)
from exp05_telemetry import (
    TelemetrySampler,
    parse_pmon_external_util,
)
from exp05_metrics import read_jsonl

RESULTS_DIR = WORKSPACE / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def free_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def make_mock_bin(tmp: Path) -> Path:
    mock_bin_dir = tmp / "mock_bin"
    mock_bin_dir.mkdir(parents=True, exist_ok=True)
    target = mock_bin_dir / "llama-server"
    shutil.copyfile(WORKSPACE / "tests" / "mock_llama_server.py", target)
    target.chmod(0o755)
    return target


def make_synthetic_model(path: Path, moe: bool = False) -> Path:
    metadata = [("general.architecture", "mockmoe" if moe else "mock"), ("general.name", "synthetic-mock")]
    tensors = [("blk.0.attn_q.weight", [32, 32], 6)]  # Q8_0: 1024 elems -> 1088 bytes
    if moe:
        metadata += [("mockmoe.expert_count", 8), ("mockmoe.expert_used_count", 2)]
        tensors.append(("blk.0.ffn_gate_exps.weight", [64, 32], 6))  # 2176 bytes
    data = build_synthetic_gguf_bytes(metadata, tensors)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def load_real_config() -> dict:
    with (WORKSPACE / "config" / "matrix.json").open() as fh:
        return json.load(fh)


def make_mock_config(tmp: Path, model_path: Path, port: int, model_id: str = "M1") -> dict:
    cfg = copy.deepcopy(load_real_config())
    cfg["ports"]["server_port"] = port
    cfg["hardware"]["min_mem_available_gib"] = 0.01
    cfg["hardware"]["model_headroom_gib"] = 0.01
    cfg["hardware"]["min_model_bytes"] = 64
    cfg["measurement"]["contexts"] = [1000]
    cfg["measurement"]["repeats"] = 3
    cfg["measurement"]["suite_b_context"] = 1000
    cfg["models"] = [{
        "id": model_id,
        "label": "Synthetic Mock Dense",
        "slot": model_id,
        "architecture": "dense",
        "quant": "Q8_0",
        "path": str(model_path),
        "run_prefix": "A1",
        "suite_b_prefix": "B1",
        "estimated_total_gb": 0.000001,
        "estimated_active_gb": 0.000001,
        "estimated_peak_unified_gb": 0.0001,
    }]
    return cfg


class TestGGUF(unittest.TestCase):
    def test_dense_gguf_valid_and_weights(self):
        with tempfile.TemporaryDirectory(dir=RESULTS_DIR) as td:
            p = make_synthetic_model(Path(td) / "dense.gguf")
            info = inspect_gguf(p)
            self.assertTrue(info["valid_header"])
            self.assertFalse(info["truncated"])
            self.assertEqual(info["status"], "static_ok")
            self.assertTrue(info["static_valid"])
            w = info["weights"]
            self.assertEqual(w["model_type"], "dense")
            self.assertEqual(w["active_bytes"], w["total_bytes"])
            self.assertAlmostEqual(w["active_gb"], p.stat().st_size / 1e9)
            avail = model_static_availability(p, min_bytes=64)
            self.assertTrue(avail["available_static"])
            self.assertIsNone(avail["unavailable_reason"])

    def test_truncated_gguf_detected_as_model_unavailable(self):
        with tempfile.TemporaryDirectory(dir=RESULTS_DIR) as td:
            good = make_synthetic_model(Path(td) / "good.gguf")
            trunc = Path(td) / "truncated.gguf"
            raw = good.read_bytes()
            trunc.write_bytes(raw[: max(8, len(raw) // 2)])
            info = inspect_gguf(trunc)
            self.assertTrue(info["truncated"])
            self.assertEqual(info["status"], "model_unavailable")
            self.assertIn("truncated_gguf", info["reason"])
            avail = model_static_availability(trunc, min_bytes=1)
            self.assertFalse(avail["available_static"])
            self.assertIn("truncated_gguf", avail["unavailable_reason"])

    def test_missing_gguf_no_crash(self):
        with tempfile.TemporaryDirectory(dir=RESULTS_DIR) as td:
            p = Path(td) / "does-not-exist.gguf"
            info = inspect_gguf(p)
            self.assertFalse(info["exists"])
            self.assertEqual(info["status"], "model_unavailable")
            self.assertIn("not found", info["reason"])
            avail = model_static_availability(p, min_bytes=1)
            self.assertFalse(avail["available_static"])

    def test_moe_active_weights_from_metadata(self):
        with tempfile.TemporaryDirectory(dir=RESULTS_DIR) as td:
            p = make_synthetic_model(Path(td) / "moe.gguf", moe=True)
            info = inspect_gguf(p)
            self.assertTrue(info["valid_header"])
            self.assertEqual(info["expert_count"], 8)
            self.assertEqual(info["expert_used_count"], 2)
            w = info["weights"]
            self.assertEqual(w["model_type"], "moe")
            # dense 1088 + expert 2176 * 2/8 = 1088 + 544 = 1632
            self.assertEqual(w["active_bytes"], 1632)
            self.assertEqual(w["total_bytes"], p.stat().st_size)
            self.assertLess(w["active_gb"], w["total_gb"])
            self.assertIn("expert_used", w["active_source"])


class TestParsingAndMath(unittest.TestCase):
    def test_timings_parser_derives_rates_and_ttft(self):
        payload = {
            "content": "x",
            "timings": {
                "prompt_n": 1000,
                "prompt_ms": 250.0,
                "prompt_per_second": None,
                "predicted_n": 256,
                "predicted_ms": 2000.0,
                "predicted_per_second": None,
                "cache_n": 0,
            },
        }
        t = parse_server_timings(payload)
        self.assertEqual(t["prompt_n"], 1000)
        self.assertEqual(t["predicted_n"], 256)
        self.assertAlmostEqual(t["prefill_tok_s"], 4000.0)
        self.assertAlmostEqual(t["decode_tok_s"], 128.0)
        self.assertAlmostEqual(t["ttft_ms"], 250.0)
        self.assertEqual(t["cache_n"], 0)
        self.assertEqual(t["raw_timings"]["prompt_n"], 1000)

    def test_timings_parser_keeps_explicit_rates_and_optional_cache_n(self):
        t = parse_server_timings({
            "timings": {
                "prompt_n": 8000,
                "prompt_ms": 1000.0,
                "prompt_per_second": 8000.0,
                "predicted_n": 256,
                "predicted_ms": 2560.0,
                "predicted_per_second": 100.0,
            }
        })
        self.assertEqual(t["prefill_tok_s"], 8000.0)
        self.assertEqual(t["decode_tok_s"], 100.0)
        self.assertIsNone(t["cache_n"])

    def test_timings_parser_invalid_payload_raises(self):
        with self.assertRaises(TimingsParseError):
            parse_server_timings({"content": "no timings"})
        with self.assertRaises(TimingsParseError):
            parse_server_timings({"timings": {"prompt_n": 10, "prompt_ms": 0,
                                              "predicted_n": 5, "predicted_ms": 1}})

    def test_bw_efficiency_formula_and_effective_read(self):
        active_gb = 2.5
        decode_tok_s = 128.0
        bw = compute_bw_metrics(active_gb, decode_tok_s, total_gb=2.5, delta_kv_gb=0.5)
        self.assertAlmostEqual(bw["theoretical_decode_tok_s"], 273.0 / 2.5)
        expected_bw_eff = ((decode_tok_s * active_gb) / 273.0) * 100.0
        self.assertAlmostEqual(bw["bw_efficiency_pct"], expected_bw_eff)
        self.assertAlmostEqual(bw["effective_read_gb"], 3.0)
        self.assertAlmostEqual(
            bw["bw_efficiency_effective_pct"],
            ((decode_tok_s * 3.0) / 273.0) * 100.0,
        )
        bw_none = compute_bw_metrics(None, 10.0)
        self.assertIsNone(bw_none["bw_efficiency_pct"])
        self.assertIsNone(bw_none["theoretical_decode_tok_s"])

    def test_llama_bench_json_parser(self):
        sample = [
            {"test": "pp1000", "n_prompt": 1000, "n_gen": 0, "avg_ts": 2500.5,
             "stddev_ts": 12.3, "samples_ts": [2490, 2500, 2511], "model_filename": "x.gguf"},
            {"test": "tg256", "n_prompt": 0, "n_gen": 256, "avg_ts": 55.2,
             "stddev_ts": 0.7, "model_filename": "x.gguf", "n_ctx": 8000},
        ]
        records = parse_llama_bench_json(json.dumps(sample))
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["kind"], "prefill")
        self.assertEqual(records[0]["n_prompt"], 1000)
        self.assertAlmostEqual(records[0]["avg_ts"], 2500.5)
        self.assertEqual(records[0]["backend"], "llama-bench")
        self.assertEqual(records[1]["kind"], "decode")
        self.assertEqual(records[1]["n_gen"], 256)
        self.assertEqual(records[1]["n_ctx"], 8000)
        noisy = "llama_bench: loading...\n" + json.dumps(sample) + "\ndone"
        self.assertEqual(len(parse_llama_bench_json(noisy)), 2)
        with self.assertRaises(BenchParseError):
            parse_llama_bench_json("not json at all")

    def test_server_log_parser(self):
        log = (
            "llama_model_loader: loaded meta data\n"
            "load_tensors: offloaded 33/33 layers to GPU\n"
            "llama_context: n_ctx = 33280, n_batch = 2048\n"
            "server_context: n_ctx_per_slot = 33280\n"
        )
        parsed = parse_server_log(log)
        self.assertEqual(parsed["gpu_layers_offloaded"], 33)
        self.assertEqual(parsed["gpu_layers_total"], 33)
        self.assertEqual(parsed["gpu_layers_offloaded_pct"], 100.0)
        self.assertTrue(parsed["gpu_offload_100pct"])
        self.assertEqual(parsed["server_context_tokens"], 33280)
        partial = parse_server_log("load_tensors: offloaded 20/33 layers to GPU\nn_ctx = 2280")
        self.assertFalse(partial["gpu_offload_100pct"])
        self.assertEqual(partial["server_context_tokens"], 2280)
        missing = parse_server_log("nothing useful")
        self.assertIsNone(missing["gpu_layers_offloaded"])
        self.assertFalse(missing["gpu_offload_100pct"])


class TestPrompts(unittest.TestCase):
    def test_prompt_uniqueness_zero_ngram_overlap(self):
        gen = PromptGenerator(seed=42, vocab_size=4096, word_length=8)
        prompts = [gen.generate_prompt(1000, f"M1|A1-1k|rep{r}") for r in (1, 2, 3)]
        hashes = [p["sha256"] for p in prompts]
        self.assertEqual(len(set(hashes)), 3)
        pairs = pairwise_ngram_overlap([p["text"] for p in prompts], n=5)
        self.assertTrue(all(p["shared_ngrams"] == 0 for p in pairs), pairs)
        self.assertEqual(max_pairwise_overlap_pct([p["text"] for p in prompts], 5), 0.0)
        verif = verify_prompt_uniqueness(prompts, n=5)
        self.assertTrue(verif["verified"])
        self.assertEqual(verif["shared_ngrams"], 0)
        # Deterministic generation for same seed material
        again = gen.generate_prompt(1000, "M1|A1-1k|rep1")
        self.assertEqual(again["sha256"], prompts[0]["sha256"])

    def test_prompt_tokenize_calibration(self):
        gen = PromptGenerator(seed=42, vocab_size=4096, word_length=8)
        calls = []

        def fake_tokenize(text):
            calls.append(len(text))
            # Simulate tokenizer splitting every word into 2 tokens
            return list(range(len(text.split()) * 2))

        meta = gen.generate_prompt(1000, "calib-test", tokenize_fn=fake_tokenize, max_tokenize_attempts=4)
        self.assertLessEqual(abs(meta["tokenizer_count"] - 1000), 10)
        self.assertGreaterEqual(len(calls), 1)
        self.assertLessEqual(meta["tokenize_attempts"], 4)
        # Warm-up prompt uniqueness at 100 tokens
        warm = [gen.generate_prompt(100, f"warmup-{i}")["text"] for i in range(2)]
        self.assertEqual(max_pairwise_overlap_pct(warm, 5), 0.0)


class TestContention(unittest.TestCase):
    def test_contended_threshold_10pct(self):
        self.assertFalse(is_contended([9.99]))
        self.assertTrue(is_contended([10.0]))
        self.assertTrue(is_contended([95.0]))
        self.assertFalse(is_contended([0.0, 4.0, 5.0]))
        self.assertFalse(is_contended([]))
        s = classify_contention([0.0, 15.0], threshold_pct=10.0)
        self.assertTrue(s["contended"])
        self.assertEqual(s["median_pct"], 7.5)
        self.assertEqual(s["max_pct"], 15.0)
        self.assertEqual(s["sample_count"], 2)
        s2 = classify_contention([4.0, 6.0])
        self.assertFalse(s2["contended"])
        self.assertEqual(s2["median_pct"], 5.0)
        s3 = classify_contention([None, None])
        self.assertEqual(s3["status"], "unknown_no_external_gpu_util")
        self.assertFalse(s3["contended"])
        self.assertTrue(is_contended([12.0], threshold_pct=10.0))
        self.assertFalse(is_contended([12.0], threshold_pct=20.0))

    def test_pmon_external_parse(self):
        text = (
            "# gpu pid type sm mem enc dec jpg ofa command\n"
            "# Idx # C/G % % % % % % ...\n"
            "0 1111 C 40 50 - - - - python\n"
            "0 2222 C 7.5 10 - - - - python\n"
            "0 - - - - - - - - -\n"
        )
        self.assertEqual(parse_pmon_external_util(text, {1111}), 7.5)
        self.assertEqual(parse_pmon_external_util(text, set()), 47.5)
        self.assertIsNone(parse_pmon_external_util("# only header\n", set()))


class TestTelemetry(unittest.TestCase):
    def test_telemetry_sampler_csv_schema(self):
        with tempfile.TemporaryDirectory(dir=RESULTS_DIR) as td:
            csv_path = Path(td) / "telemetry_1hz.csv"
            fake_gpu = lambda: {"gpu_util_pct": 12.5, "gpu_mem_used_mib": 1024.0, "gpu_power_w": 45.0}
            sampler = TelemetrySampler(
                csv_path=csv_path,
                interval=0.05,
                run_id="unit-run",
                query_gpu=True,
                nvidia_smi_fn=fake_gpu,
                pmon_fn=lambda pids: 12.5,
            )
            sampler.start()
            time.sleep(0.14)
            sampler.sample_once()
            sampler.stop()
            self.assertGreaterEqual(sampler.row_count, 2)
            with csv_path.open(newline="") as fh:
                reader = csv.DictReader(fh)
                self.assertEqual(reader.fieldnames, TELEMETRY_COLUMNS)
                self.assertEqual(reader.fieldnames[:len(TELEMETRY_CORE_COLUMNS)], TELEMETRY_CORE_COLUMNS)
                rows = list(reader)
            self.assertGreaterEqual(len(rows), 2)
            for row in rows:
                self.assertEqual(row["run_id"], "unit-run")
                self.assertTrue(row["ts_iso"].endswith("Z"))
                if row["mem_available_gib"]:
                    float(row["mem_available_gib"])
                if row["proc_rss_gib"]:
                    float(row["proc_rss_gib"])
                self.assertAlmostEqual(float(row["gpu_util_pct"]), 12.5)
                self.assertAlmostEqual(float(row["external_gpu_util_pct"]), 12.5)
            # Append across a second sampler keeps one header and adds rows
            sampler2 = TelemetrySampler(
                csv_path=csv_path, interval=0.05, run_id="unit-run-2",
                query_gpu=False,
            )
            sampler2.start()
            sampler2.stop()
            with csv_path.open(newline="") as fh:
                rows2 = list(csv.DictReader(fh))
            self.assertGreater(len(rows2), len(rows))
            self.assertEqual(rows2[-1]["run_id"], "unit-run-2")


class TestServerRuntimeAndCleanup(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory(dir=RESULTS_DIR)
        self.tmp = Path(self._td.name)
        self.config = copy.deepcopy(load_real_config())
        self.mock_bin = make_mock_bin(self.tmp)
        self.model = make_synthetic_model(self.tmp / "mock.gguf")

    def tearDown(self):
        self._td.cleanup()

    def test_command_flags_and_port_guards(self):
        port = free_port()
        cmd = build_server_command(
            self.mock_bin, self.model, self.config, 32000, "FP16",
            host="127.0.0.1", port=port,
        )
        self.assertEqual(cmd[0], str(self.mock_bin))
        self.assertIn("--host", cmd)
        self.assertEqual(cmd[cmd.index("--host") + 1], "127.0.0.1")
        self.assertEqual(cmd[cmd.index("--port") + 1], str(port))
        for flag, value in [("-np", "1"), ("-ngl", "99"), ("-fa", "1"),
                            ("-c", "33280"), ("--cache-reuse", "0"),
                            ("-ctk", "f16"), ("-ctv", "f16")]:
            self.assertIn(flag, cmd)
            self.assertEqual(cmd[cmd.index(flag) + 1], value)
        self.assertIn("--no-context-shift", cmd)
        q8_cmd = build_server_command(self.mock_bin, self.model, self.config, 32000, "Q8_0",
                                      host="127.0.0.1", port=port)
        self.assertEqual(q8_cmd[q8_cmd.index("-ctk") + 1], "q8_0")
        self.assertEqual(q8_cmd[q8_cmd.index("-ctv") + 1], "q8_0")
        with self.assertRaises(ValueError):
            build_server_command(self.mock_bin, self.model, self.config, 1000, "FP16",
                                 host="127.0.0.1", port=8085)
        with self.assertRaises(ValueError):
            build_server_command(self.mock_bin, self.model, self.config, 1000, "FP16",
                                 host="0.0.0.0", port=port)
        with self.assertRaises(ValueError):
            validate_host_port("127.0.0.2", port, self.config)
        # Source must not contain destructive global process-kill tools
        src = (SRC_DIR / "exp05_server.py").read_text()
        for forbidden in ("pkill", "killall", "fuser"):
            self.assertNotIn(forbidden, src)
        self.assertNotIn("os.kill(", src)

    def test_mock_server_start_measure_logs_stop_and_bystander_alive(self):
        port = free_port()
        bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        log_path = self.tmp / "server.log"
        server = LlamaServer(
            self.mock_bin, self.model, self.config, 1000, "FP16",
            port=port, host="127.0.0.1", log_path=log_path,
        )
        try:
            server.start()
            self.assertTrue(is_port_free("127.0.0.1", port) is False)
            log_info = server.log_info()
            self.assertTrue(log_info["gpu_offload_100pct"])
            self.assertEqual(log_info["server_context_tokens"], 2280)
            tokens = server.tokenize("one two three")
            self.assertEqual(len(tokens), 3)
            res = server.measure("alpha beta gamma", 16, seed=42)
            self.assertEqual(res["prompt_n"], 3)
            self.assertEqual(res["predicted_n"], 16)
            self.assertIn("ttft_ms", res)
            self.assertIn("prefill_tok_s", res)
            self.assertIn("decode_tok_s", res)
            stop = server.stop()
            self.assertIsNotNone(stop["exit_code"])
            self.assertTrue(is_port_free("127.0.0.1", port))
            self.assertIsNone(bystander.poll())
            # Idempotent stop
            self.assertEqual(server.stop(), stop)
        finally:
            server.stop()
            if bystander.poll() is None:
                bystander.terminate()
                bystander.wait(timeout=5)

    def test_cleanup_in_finally_on_exception(self):
        port = free_port()
        log_path = self.tmp / "server2.log"
        server = LlamaServer(
            self.mock_bin, self.model, self.config, 1000, "FP16",
            port=port, host="127.0.0.1", log_path=log_path,
        )
        with self.assertRaises(RuntimeError):
            with server:
                self.assertTrue(is_port_free("127.0.0.1", port) is False)
                raise RuntimeError("boom")
        self.assertIsNotNone(server.proc)
        self.assertIsNotNone(server.proc.poll())
        self.assertTrue(is_port_free("127.0.0.1", port))
        self.assertIsNotNone(server.stop_result)

    def test_port_busy_refuses_without_killing_external_listener(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        port = sock.getsockname()[1]
        server = LlamaServer(
            self.mock_bin, self.model, self.config, 1000, "FP16",
            port=port, host="127.0.0.1", log_path=self.tmp / "busy.log",
        )
        try:
            with self.assertRaises(ServerStartError):
                server.start()
            self.assertIsNone(server.proc)
            # external listener socket still bound
            probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                probe.settimeout(1.0)
                probe.connect(("127.0.0.1", port))
            finally:
                probe.close()
        finally:
            sock.close()

    def test_measurement_cell_mock_end_to_end(self):
        port = free_port()
        cfg = make_mock_config(self.tmp, self.model, port)
        model_cfg = cfg["models"][0]
        info = resolve_model_info(model_cfg, cfg, PROJECT_ROOT, None)
        self.assertTrue(info["available"])
        gen = PromptGenerator(seed=42, vocab_size=4096, word_length=8)
        artifacts = self.tmp / "artifacts"
        artifacts.mkdir()
        raw_path = artifacts / "raw_server_runs.jsonl"
        sampler = TelemetrySampler(
            artifacts / "telemetry_1hz.csv", interval=0.2, run_id="idle", query_gpu=False
        )
        sampler.start()
        try:
            result = run_measurement_cell(
                config=cfg, model_cfg=model_cfg, model_info=info, generator=gen,
                suite="A", context_tokens=1000, kv_precision="FP16",
                artifacts_dir=artifacts, raw_jsonl_path=raw_path,
                server_bin=self.mock_bin, port=port, telemetry=sampler,
                log_dir=artifacts / "server_logs",
            )
        finally:
            sampler.stop()
        self.assertEqual(result["status"], "ok", result)
        self.assertEqual(len(result["records"]), 3)
        self.assertTrue(is_port_free("127.0.0.1", port))
        raw = read_jsonl(raw_path)
        types = [r["record_type"] for r in raw]
        self.assertEqual(types.count("warmup"), 1)
        self.assertEqual(types.count("measurement"), 3)
        self.assertEqual(types.count("cell_summary"), 1)
        warmup = [r for r in raw if r["record_type"] == "warmup"][0]
        self.assertFalse(warmup["timed"])
        self.assertTrue(warmup["warmup_excluded"])
        measurements = [r for r in raw if r["record_type"] == "measurement"]
        for i, r in enumerate(measurements, 1):
            for field in MEASUREMENT_REQUIRED_FIELDS:
                self.assertIn(field, r)
            self.assertTrue(r["timed"])
            self.assertEqual(r["repeat"], i)
            self.assertTrue(r["warmup_excluded"])
            self.assertTrue(r["warmup_performed"])
            self.assertTrue(r["gpu_offload_100pct"])
            self.assertEqual(r["gpu_layers_offloaded_pct"], 100.0)
            self.assertTrue(r["context_verified"])
            self.assertEqual(r["server_context_tokens"], 2280)
            self.assertEqual(r["cache_n"], 0)
            self.assertTrue(r["prompt_unique_vs_prior"])
            self.assertEqual(r["prompt_max_overlap_pct_vs_prior"], 0.0)
            self.assertAlmostEqual(r["ttft_ms"], r["prompt_ms"])
            self.assertAlmostEqual(r["prefill_tok_s"], r["prompt_per_second"])
            self.assertAlmostEqual(r["decode_tok_s"], r["predicted_per_second"])
            self.assertEqual(r["n_predict"], 256)
            self.assertFalse(r["contended"])
        self.assertEqual(len({r["prompt_sha256"] for r in measurements}), 3)
        summary = [r for r in raw if r["record_type"] == "cell_summary"][0]
        self.assertTrue(summary["prompt_uniqueness"]["verified"])
        lifecycle = read_jsonl(artifacts / "server_lifecycle.jsonl")
        self.assertTrue(any(r["record_type"] == "server_stop" for r in lifecycle))
        for r in lifecycle:
            if r["record_type"] == "server_stop":
                self.assertIsNotNone(r["stop_result"]["exit_code"])
        self.assertTrue((artifacts / "telemetry_1hz.csv").is_file())


class TestCanaryAndAnomalies(unittest.TestCase):
    def test_canary_evaluation(self):
        good = (
            "7 shelves * (12*5 - 3) = 7 * 57 = 399 non-defective components remain.\n"
            "{\"answer\": 399, \"format\": \"canary_ok\"}"
        )
        res = evaluate_canary_output(good)
        self.assertTrue(res["canary_pass"])
        self.assertTrue(res["no_repetition_loop"])
        self.assertTrue(res["contains_expected_answer"])
        self.assertTrue(res["contains_expected_format_token"])
        self.assertTrue(res["json_line_found"])
        loop = "the same loop repeats again and again " * 12
        res_loop = evaluate_canary_output(loop)
        self.assertFalse(res_loop["no_repetition_loop"])
        self.assertFalse(res_loop["canary_pass"])
        res_empty = evaluate_canary_output("")
        self.assertFalse(res_empty["canary_pass"])
        res_short = evaluate_canary_output("hi")
        self.assertFalse(res_short["min_length_ok"])

    def test_anomaly_top10_exactly_10_and_deterministic(self):
        raw = []
        cells = []
        for i in range(15):
            rid = f"A{i // 3 + 1}-{(i % 3) + 1}k"
            raw.append({
                "record_type": "measurement", "timed": True, "phase": "measurement",
                "run_id": rid, "model_id": f"M{i % 3}", "repeat": i % 3 + 1,
                "context_tokens": [1000, 8000, 32000][i % 3],
                "kv_precision": "FP16",
                "ttft_ms": 100.0 + i * 50.0,
                "prefill_tok_s": 3000.0 + i * 10,
                "decode_tok_s": 100.0 - i * 2,
                "prompt_sha256": f"hash{i}",
                "gpu_layers_offloaded_pct": 100.0,
                "contended": (i == 7),
                "concurrent_ext_gpu_util_median_pct": 128.0 if i == 7 else 0.0,
                "concurrent_ext_gpu_util_max_pct": 128.0 if i == 7 else 0.0,
                "warmup_excluded": True,
            })
        for i in range(5):
            cells.append({
                "record_type": "cell", "status": "ok", "run_id": f"A{i+1}-1k",
                "model_id": f"M{i % 3}", "suite": "A", "context_tokens": 1000,
                "kv_precision": "FP16",
                "ttft_ms": 100.0 + i, "ttft_ms_std": 5.0 * (i + 1),
                "prefill_tok_s": 3000.0, "prefill_tok_s_std": 10.0 * (i + 1),
                "decode_tok_s": 100.0 - i * 5, "decode_tok_s_std": 2.0 * (i + 1),
                "bw_efficiency_pct": 60.0 + i * 5.0,
            })
        canary = [{
            "record_type": "canary", "run_id": "C1-M1-FP16", "model_id": "M1",
            "kv_precision": "FP16", "canary_pass": False,
            "canary_checks": {"no_repetition_loop": False,
                              "contains_expected_format_token": False},
        }]
        trap = [{
            "record_type": "prefix_trap", "run_id": "C2-prefix-trap",
            "call_label": "identical_cache_hit_probe", "prefill_tok_s": 90000.0,
            "cache_n": 8000, "contended": False,
        }]
        unavailable = [{
            "record_type": "model_unavailable", "model_id": "M3",
            "reason": "truncated_gguf",
        }]
        a1 = select_anomalies_top10(raw, cells, canary, trap, unavailable, limit=10)
        a2 = select_anomalies_top10(
            list(reversed(raw)), list(reversed(cells)), canary, trap, unavailable, limit=10
        )
        self.assertEqual(len(a1), 10)
        self.assertEqual(len(a2), 10)
        self.assertEqual(json.dumps(a1, sort_keys=True), json.dumps(a2, sort_keys=True))
        self.assertEqual([x["rank"] for x in a1], list(range(1, 11)))
        cats = {x["category"] for x in a1}
        self.assertIn("ttft_outlier", cats)
        self.assertIn("low_bw_efficiency", cats)
        self.assertIn("high_variance", cats)
        self.assertIn("contended_spike", cats)
        self.assertIn("prefix_trap_inflation", cats)
        self.assertIn("canary_deviation", cats)
        # Exactly 10 even with no data (honest placeholders)
        empty = select_anomalies_top10([], [], [], [], [], limit=10)
        self.assertEqual(len(empty), 10)
        self.assertTrue(all(x["category"] == "insufficient_data" for x in empty))


class TestPreflightLocalFallback(unittest.TestCase):
    def test_preflight_dry_run_paths_absent_no_crash(self):
        with tempfile.TemporaryDirectory(dir=RESULTS_DIR) as td:
            tmp = Path(td)
            cfg = load_real_config()
            cfg["ports"]["server_port"] = free_port()
            cfg["paths"]["llama_cpp_bin_dir"] = str(tmp / "missing_llama_bin")
            for m in cfg["models"]:
                m["path"] = str(tmp / "missing_models" / f"{m['id']}.gguf")
            cfg_path = tmp / "missing_matrix.json"
            cfg_path.write_text(json.dumps(cfg))
            out_path = tmp / "preflight.json"
            proc = subprocess.run(
                [sys.executable, str(SRC_DIR / "00_preflight.py"),
                 "--config", str(cfg_path), "--out", str(out_path),
                 "--artifacts-dir", str(tmp / "artifacts"), "--dry-run"],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            self.assertTrue(out_path.is_file())
            report = json.loads(out_path.read_text())
            self.assertTrue(report["dry_run"])
            self.assertTrue(report["would_abort"])
            self.assertEqual(len(report["models"]), 4)
            for m in report["models"]:
                self.assertEqual(m["status"], "model_unavailable")
                self.assertIn("not found", m["unavailable_reason"])
            self.assertFalse(report["checks"]["llama_server_present"])
            self.assertIn("mem_ok", report["checks"])
            self.assertIn("mem_available_gib", report["checks"])
            self.assertTrue(any("llama-server" in e for e in report["errors"]))
            self.assertTrue(any("DEVIATION_LLAMA_BENCH_ABSENT" == d["id"] for d in report["deviations"]))


if __name__ == "__main__":
    unittest.main()
