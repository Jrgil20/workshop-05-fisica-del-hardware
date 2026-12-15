#!/usr/bin/env python3
"""Tiny pure-Python mock llama-server for EXP-05 CPU dry-runs/tests.

No model loading, no GPU, no external calls. Serves /health, /tokenize and
/completion with deterministic synthetic timings and writes llama.cpp-like
startup stderr lines for offload/context log parsing tests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CACHE: dict[str, int] = {}
MOCK_VERSION = "mock-llama-server-exp05-0.0"


def parse_args(argv: list[str]) -> dict:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("-m", "--model", default="")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8105)
    ap.add_argument("-c", "--ctx-size", dest="ctx", type=int, default=2048)
    ap.add_argument("-ngl", type=int, default=0)
    ap.add_argument("-fa", type=int, default=0)
    ap.add_argument("-np", type=int, default=1)
    ap.add_argument("--cache-reuse", type=int, default=0)
    ap.add_argument("--no-context-shift", action="store_true")
    ap.add_argument("-ctk", default="f16")
    ap.add_argument("-ctv", default="f16")
    ap.add_argument("--version", action="store_true")
    args, _unknown = ap.parse_known_args(argv)
    return vars(args)


def make_handler(args: dict):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *fmt_args):  # silence request logs
            return

        def _send_json(self, code: int, payload: dict):
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self):  # noqa: N802
            if self.path in ("/health", "/health/"):
                self._send_json(200, {"status": "ok"})
            elif self.path in ("/v1/models", "/models"):
                self._send_json(200, {"object": "list", "data": [{"id": "mock"}]})
            else:
                self._send_json(404, {"error": {"message": "not found"}})

        def do_POST(self):  # noqa: N802
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"bad json: {exc}"}})
                return
            if self.path == "/tokenize":
                text = body.get("content", "")
                tokens = list(range(len(text.split())))
                self._send_json(200, {"tokens": tokens})
                return
            if self.path == "/completion":
                prompt = str(body.get("prompt", ""))
                n_predict = int(body.get("n_predict", 256))
                cache_prompt = bool(body.get("cache_prompt", False))
                words = prompt.split()
                prompt_tokens = max(1, len(words))
                digest = hashlib.sha256((args["model"] + "|" + prompt).encode("utf-8")).hexdigest()
                h = int(digest[:8], 16)
                model_factor = 0.85 + (int(hashlib.sha256(args["model"].encode()).hexdigest()[:4], 16) % 40) / 100.0
                cache_n = 0
                if cache_prompt and digest in CACHE:
                    cache_n = CACHE[digest]
                    prompt_ms = max(0.05, prompt_tokens * 0.00005)
                else:
                    if cache_prompt:
                        CACHE[digest] = prompt_tokens
                    # Synthetic deterministic timings (not real hardware measurements)
                    prompt_ms = (25.0 + prompt_tokens * 0.18 * model_factor + (h % 13) * 0.1)
                prompt_per_second = prompt_tokens / (prompt_ms / 1000.0)
                predicted_n = n_predict
                per_tok_ms = (4.2 * model_factor) + ((h >> 4) % 9) * 0.07
                predicted_ms = predicted_n * per_tok_ms
                predicted_per_second = predicted_n / (predicted_ms / 1000.0)
                if "warehouse" in prompt and "canary_ok" in prompt:
                    content = (
                        "7 shelves * (12*5 - 3) = 7 * 57 = 399 non-defective components remain.\n"
                        "{\"answer\": 399, \"format\": \"canary_ok\"}"
                    )
                else:
                    content = f"mock synthetic completion for {prompt_tokens} prompt tokens (not a real model output)"
                payload = {
                    "id": "mock-cmpl",
                    "object": "text_completion",
                    "model": "mock",
                    "content": content,
                    "tokens_predicted": predicted_n,
                    "tokens_evaluated": prompt_tokens,
                    "truncated": False,
                    "timings": {
                        "prompt_n": prompt_tokens,
                        "prompt_ms": prompt_ms,
                        "prompt_per_second": prompt_per_second,
                        "predicted_n": predicted_n,
                        "predicted_ms": predicted_ms,
                        "predicted_per_second": predicted_per_second,
                        "cache_n": cache_n,
                    },
                }
                self._send_json(200, payload)
                return
            self._send_json(404, {"error": {"message": "not found"}})

    return Handler


def main(argv: list[str] | None = None) -> int:
    args = parse_args(list(sys.argv[1:] if argv is None else argv))
    if args.get("version"):
        print(MOCK_VERSION)
        return 0
    # llama.cpp-like startup stderr lines parsed by exp05_metrics.parse_server_log
    print(f"llama_model_loader: loaded meta data from {args['model']}", flush=True)
    print(f"load_tensors: offloaded 33/33 layers to GPU", flush=True)
    print(f"llama_context: n_ctx = {args['ctx']}, n_batch = 2048, n_ubatch = 512", flush=True)
    print(f"server_context: n_ctx_per_slot = {args['ctx']}", flush=True)
    print(f"main: server is listening on http://{args['host']}:{args['port']}", flush=True)
    httpd = ThreadingHTTPServer((args["host"], int(args["port"])), make_handler(args))
    httpd.daemon_threads = True
    try:
        httpd.serve_forever(poll_interval=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
