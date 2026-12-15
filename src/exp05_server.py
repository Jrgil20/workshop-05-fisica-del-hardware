"""Safe llama-server process lifecycle and HTTP client helpers for EXP-05.

Spark deviations handled here:
  * llama-bench is absent on the Spark; llama-server /completion non-streaming
    timings are the primary measurement path.
  * Server must bind 127.0.0.1:8105, use -np 1 -ngl 99 -fa 1, --cache-reuse 0,
    --no-context-shift, per-slot context >= context tokens + margin.
  * Only our own Popen child is terminated (terminate/wait/kill own PID); no
    global process-kill commands or signals to external processes.
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx

from exp05_metrics import (
    parse_server_log,
    parse_server_timings,
    resolve_path,
)


class ServerError(Exception):
    """Base class for llama-server runtime errors."""


class ServerStartError(ServerError):
    """Raised when llama-server fails to start or become healthy."""


class CompletionError(ServerError):
    """Raised when a /completion request fails."""


def validate_host_port(host: str, port: int, config: dict[str, Any]) -> None:
    """Enforce loopback-only binding and off-limits port protection."""
    if str(host) != "127.0.0.1":
        raise ValueError(f"EXP-05 servers must bind to 127.0.0.1, got host={host!r}")
    try:
        port_i = int(port)
    except (TypeError, ValueError):
        raise ValueError(f"invalid port {port!r}")
    if not (1 <= port_i <= 65535):
        raise ValueError(f"port out of range: {port_i}")
    offlimits = config.get("ports", {}).get("offlimits_ports", [8080, 8084, 8085, 8086, 8090])
    if port_i in {int(p) for p in offlimits}:
        raise ValueError(f"port {port_i} is off-limits (reserved by other tenants/course)")


def is_port_free(host: str, port: int) -> bool:
    """Return True if we can bind 127.0.0.1:port exclusively (no listening process)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((str(host), int(port)))
        return True
    except OSError:
        return False
    finally:
        try:
            sock.close()
        except Exception:
            pass


def server_context_for(context_tokens: int, config: dict[str, Any]) -> int:
    overhead = int(config.get("server", {}).get("server_context_overhead_tokens", 1280))
    return int(context_tokens) + overhead


def build_server_command(
    server_bin: str | os.PathLike[str],
    model_path: str | os.PathLike[str],
    config: dict[str, Any],
    context_tokens: int,
    kv_precision: str,
    *,
    host: str | None = None,
    port: int | None = None,
    context_override: int | None = None,
    extra_args: list[str] | None = None,
) -> list[str]:
    server_cfg = config.get("server", {})
    host_value = host or config.get("ports", {}).get("server_host", "127.0.0.1")
    port_value = int(port if port is not None else config.get("ports", {}).get("server_port", 8105))
    validate_host_port(host_value, port_value, config)
    kv_flags = server_cfg.get("kv_precision_flags", {})
    if kv_precision not in kv_flags:
        raise ValueError(f"unknown kv_precision {kv_precision!r}; expected one of {list(kv_flags)}")
    ctk = kv_flags[kv_precision]["ctk"]
    ctv = kv_flags[kv_precision]["ctv"]
    srv_ctx = int(context_override) if context_override is not None else server_context_for(context_tokens, config)
    cmd = [
        str(server_bin),
        "-m", str(model_path),
        "--host", str(host_value),
        "--port", str(port_value),
        "-ngl", str(int(server_cfg.get("ngl", 99))),
        "-fa", str(int(server_cfg.get("flash_attention", 1))),
        "-np", str(int(server_cfg.get("np", 1))),
        "-c", str(srv_ctx),
        "--cache-reuse", str(int(server_cfg.get("cache_reuse", 0))),
    ]
    if bool(server_cfg.get("no_context_shift", True)):
        cmd.append("--no-context-shift")
    cmd += ["-ctk", str(ctk), "-ctv", str(ctv)]
    if extra_args:
        cmd += [str(a) for a in extra_args]
    return cmd


class LlamaServer:
    """Context-managed llama-server Popen wrapper with guaranteed own-PID cleanup."""

    def __init__(
        self,
        server_bin: str | os.PathLike[str],
        model_path: str | os.PathLike[str],
        config: dict[str, Any],
        context_tokens: int,
        kv_precision: str,
        *,
        port: int | None = None,
        host: str | None = None,
        log_path: str | os.PathLike[str],
        context_override: int | None = None,
        startup_timeout: float | None = None,
        extra_args: list[str] | None = None,
    ):
        self.server_bin = Path(str(server_bin)).expanduser()
        self.model_path = Path(str(model_path)).expanduser()
        self.config = config
        self.context_tokens = int(context_tokens)
        self.kv_precision = kv_precision
        self.host = host or config.get("ports", {}).get("server_host", "127.0.0.1")
        self.port = int(port if port is not None else config.get("ports", {}).get("server_port", 8105))
        self.log_path = Path(log_path)
        self.context_override = context_override
        self.server_context_requested = (
            int(context_override) if context_override is not None
            else server_context_for(context_tokens, config)
        )
        server_cfg = config.get("server", {})
        self.startup_timeout = float(
            startup_timeout if startup_timeout is not None
            else server_cfg.get("startup_timeout_s", 600)
        )
        self.request_timeout = float(server_cfg.get("request_timeout_s", 1800))
        self.terminate_timeout = float(server_cfg.get("terminate_timeout_s", 15))
        self.health_path = str(server_cfg.get("health_path", "/health"))
        self.completion_path = str(server_cfg.get("completion_path", "/completion"))
        self.tokenize_path = str(server_cfg.get("tokenize_path", "/tokenize"))
        self.extra_args = extra_args
        self.command = build_server_command(
            self.server_bin, self.model_path, config, self.context_tokens,
            self.kv_precision, host=self.host, port=self.port,
            context_override=self.context_override, extra_args=self.extra_args,
        )
        self.proc: subprocess.Popen | None = None
        self._log_fh = None
        self._client: httpx.Client | None = None
        self.started_at: float | None = None
        self.stop_result: dict[str, Any] | None = None
        self.own_request_active = False

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def pid(self) -> int | None:
        return int(self.proc.pid) if self.proc is not None else None

    def read_log(self, tail_chars: int | None = None) -> str:
        if not self.log_path.is_file():
            return ""
        text = self.log_path.read_text(encoding="utf-8", errors="replace")
        if tail_chars is not None and len(text) > tail_chars:
            return text[-tail_chars:]
        return text

    def log_info(self) -> dict[str, Any]:
        return parse_server_log(self.read_log())

    def _make_env(self) -> dict[str, str]:
        env = os.environ.copy()
        bin_dir = str(self.server_bin.parent)
        ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{bin_dir}:{ld}" if ld else bin_dir
        return env

    def start(self) -> "LlamaServer":
        if self.proc is not None:
            raise ServerError("server already started")
        if not self.server_bin.is_file():
            raise ServerStartError(f"llama-server binary not found: {self.server_bin}")
        if not self.model_path.is_file():
            raise ServerStartError(f"model file not found: {self.model_path}")
        if not is_port_free(self.host, self.port):
            raise ServerStartError(
                f"port {self.host}:{self.port} is not free; refusing to touch external listener"
            )
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = self.log_path.open("wb")
        try:
            self.proc = subprocess.Popen(
                self.command,
                stdin=subprocess.DEVNULL,
                stdout=self._log_fh,
                stderr=subprocess.STDOUT,
                env=self._make_env(),
            )
        except OSError as exc:
            self._close_log()
            raise ServerStartError(f"failed to spawn llama-server: {exc}") from exc
        self.started_at = time.monotonic()
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(connect=2.0, read=5.0, write=10.0, pool=5.0),
            trust_env=False,
        )
        try:
            self._wait_ready()
        except Exception:
            self.stop()
            raise
        return self

    def _close_log(self) -> None:
        if self._log_fh is not None:
            try:
                self._log_fh.flush()
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None

    def _close_client(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None

    def _health_ok_once(self, client: httpx.Client) -> bool:
        try:
            resp = client.get(self.health_path, timeout=1.5)
            if resp.status_code == 200:
                return True
            if resp.status_code == 404:
                # Compatibility fallback for builds without /health
                r2 = client.get("/v1/models", timeout=1.5)
                return r2.status_code == 200
        except httpx.HTTPError:
            return False
        return False

    def _wait_ready(self) -> None:
        assert self._client is not None and self.proc is not None
        deadline = time.monotonic() + self.startup_timeout
        last_sleep = 0.15
        while time.monotonic() < deadline:
            code = self.proc.poll()
            if code is not None:
                log_tail = self.read_log(tail_chars=4000)
                raise ServerStartError(
                    f"llama-server exited during startup with code {code}; "
                    f"stderr tail: {log_tail[-1500:]}"
                )
            if self._health_ok_once(self._client):
                return
            time.sleep(last_sleep)
            last_sleep = min(0.5, last_sleep * 1.3)
        log_tail = self.read_log(tail_chars=4000)
        raise ServerStartError(
            f"llama-server did not become healthy within {self.startup_timeout:.1f}s; "
            f"stderr tail: {log_tail[-1500:]}"
        )

    def stop(self) -> dict[str, Any]:
        """Terminate only our own Popen child; safe to call multiple times."""
        if self.stop_result is not None:
            return self.stop_result
        result: dict[str, Any] = {
            "pid": self.pid,
            "was_running": False,
            "terminated": False,
            "forced_kill": False,
            "exit_code": None,
        }
        self._close_client()
        proc = self.proc
        if proc is not None:
            if proc.poll() is None:
                result["was_running"] = True
                try:
                    proc.terminate()  # own Popen PID only
                    result["terminated"] = True
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=self.terminate_timeout)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()  # own Popen PID only after grace period
                        result["forced_kill"] = True
                    except ProcessLookupError:
                        pass
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        pass
            result["exit_code"] = proc.poll()
        self._close_log()
        self._close_client()
        self.stop_result = result
        return result

    def __enter__(self) -> "LlamaServer":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    # ---- HTTP helpers ----------------------------------------------------------
    def _ensure_client(self) -> httpx.Client:
        if self._client is None:
            raise ServerError("server client is not running")
        return self._client

    def set_request_timeout(self, seconds: float) -> None:
        if self._client is not None:
            self._client.timeout = httpx.Timeout(
                connect=5.0, read=float(seconds), write=60.0, pool=5.0
            )

    def tokenize(self, text: str, timeout: float = 120.0) -> list[int] | None:
        """Call /tokenize; return token id list or None if endpoint unavailable."""
        client = self._ensure_client()
        try:
            resp = client.post(self.tokenize_path, json={"content": text}, timeout=timeout)
        except httpx.HTTPError:
            return None
        if resp.status_code != 200:
            return None
        try:
            data = resp.json()
        except Exception:
            return None
        tokens = data.get("tokens")
        if isinstance(tokens, list):
            return tokens
        return None

    def build_completion_payload(
        self,
        prompt: str,
        n_predict: int,
        *,
        seed: int = 42,
        temperature: float = 0.0,
        top_k: int = 1,
        top_p: float = 1.0,
        cache_prompt: bool = False,
    ) -> dict[str, Any]:
        return {
            "prompt": prompt,
            "n_predict": int(n_predict),
            "temperature": float(temperature),
            "top_k": int(top_k),
            "top_p": float(top_p),
            "seed": int(seed),
            "stream": False,
            "cache_prompt": bool(cache_prompt),
            "n_keep": 0,
        }

    def completion(
        self,
        prompt: str,
        n_predict: int,
        *,
        seed: int = 42,
        temperature: float = 0.0,
        top_k: int = 1,
        top_p: float = 1.0,
        cache_prompt: bool = False,
        timeout: float | None = None,
    ) -> tuple[dict[str, Any], float]:
        """POST non-streaming /completion; returns (json_payload, wall_ms)."""
        client = self._ensure_client()
        payload = self.build_completion_payload(
            prompt, n_predict, seed=seed, temperature=temperature,
            top_k=top_k, top_p=top_p, cache_prompt=cache_prompt,
        )
        req_timeout = float(timeout if timeout is not None else self.request_timeout)
        self.own_request_active = True
        started = time.perf_counter()
        try:
            resp = client.post(self.completion_path, json=payload, timeout=req_timeout)
        except httpx.HTTPError as exc:
            raise CompletionError(f"/completion request failed: {exc}") from exc
        finally:
            wall_ms = (time.perf_counter() - started) * 1000.0
            self.own_request_active = False
        if resp.status_code != 200:
            body = resp.text[:1000]
            raise CompletionError(
                f"/completion HTTP {resp.status_code}: {body}"
            )
        try:
            data = resp.json()
        except Exception as exc:
            raise CompletionError(f"/completion returned invalid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise CompletionError("/completion response is not a JSON object")
        return data, wall_ms

    def measure(
        self,
        prompt: str,
        n_predict: int,
        *,
        seed: int = 42,
        temperature: float = 0.0,
        top_k: int = 1,
        top_p: float = 1.0,
        cache_prompt: bool = False,
        timeout: float | None = None,
        keep_content: bool = False,
    ) -> dict[str, Any]:
        """Completion call with parsed timings and optional response content."""
        data, wall_ms = self.completion(
            prompt, n_predict, seed=seed, temperature=temperature,
            top_k=top_k, top_p=top_p, cache_prompt=cache_prompt, timeout=timeout,
        )
        timings = parse_server_timings(data)
        out = dict(timings)
        out["request_wall_ms"] = wall_ms
        out["http_status"] = 200
        if keep_content:
            out["content"] = data.get("content", "")
        return out


def find_llama_binaries(config: dict[str, Any], project_root: Path) -> dict[str, Path]:
    bin_dir_cfg = config.get("paths", {}).get("llama_cpp_bin_dir", "~/llama.cpp/build/bin")
    bin_dir = resolve_path(bin_dir_cfg, project_root)
    return {
        "bin_dir": bin_dir,
        "llama_server": bin_dir / "llama-server",
        "llama_bench": bin_dir / "llama-bench",
        "llama_cli": bin_dir / "llama-cli",
        "llama_quantize": bin_dir / "llama-quantize",
    }


def binary_report(path: Path) -> dict[str, Any]:
    exists = path.is_file()
    return {
        "path": str(path),
        "exists": exists,
        "executable": bool(exists and os.access(path, os.X_OK)),
    }


def executable_exists(path: Path) -> bool:
    return bool(path.is_file() and os.access(path, os.X_OK))
