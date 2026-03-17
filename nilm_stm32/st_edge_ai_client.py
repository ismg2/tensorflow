"""
ST Edge AI Developer Cloud – REST API client.

Docs: https://stm32ai-cs.st.com/api/docs
API base: https://stm32ai-cs.st.com/api/v1

Workflow:
  1. login()         → JWT token
  2. upload_model()  → model_id
  3. benchmark()     → job_id
  4. poll_results()  → latency / memory report
"""

from __future__ import annotations

import os
import time
import json
import getpass
from pathlib import Path
from typing import Optional

import requests

API_BASE = "https://stm32ai-cs.st.com/api/v1"

# STM32MP25 board identifier used by the Edge AI cloud service
STM32MP25_BOARD = "STM32MP257F-EV1"

# Inference engine to target on the MPU (OpenVINO-compatible NPU backend on MP25)
DEFAULT_ENGINE = "stedgeai-NN-core"

POLL_INTERVAL  = 10   # seconds between status polls
POLL_TIMEOUT   = 600  # seconds before giving up


class STEdgeAIClient:
    """Thin REST wrapper for the ST Edge AI Developer Cloud."""

    def __init__(self, username: str | None = None, password: str | None = None):
        self.session = requests.Session()
        self.session.headers.update({"Accept": "application/json"})
        self._token: str | None = None

        user = username or os.environ.get("ST_EDGE_AI_USER") or input("ST Edge AI username: ")
        pwd  = password or os.environ.get("ST_EDGE_AI_PASSWORD") or getpass.getpass("ST Edge AI password: ")
        self.login(user, pwd)

    # ------------------------------------------------------------------
    # Auth
    # ------------------------------------------------------------------
    def login(self, username: str, password: str) -> None:
        resp = self.session.post(
            f"{API_BASE}/auth/login_user",
            json={"username": username, "password": password},
            timeout=30,
        )
        resp.raise_for_status()
        self._token = resp.json()["access_token"]
        self.session.headers["Authorization"] = f"Bearer {self._token}"
        print("  [auth] Login successful")

    # ------------------------------------------------------------------
    # Model upload
    # ------------------------------------------------------------------
    def upload_model(self, onnx_path: str | Path, name: str | None = None) -> str:
        """Upload an ONNX file; returns the model_id assigned by the service."""
        onnx_path = Path(onnx_path)
        model_name = name or onnx_path.stem

        with open(onnx_path, "rb") as f:
            resp = self.session.post(
                f"{API_BASE}/models",
                files={"file": (onnx_path.name, f, "application/octet-stream")},
                data={"name": model_name, "framework": "onnx"},
                timeout=120,
            )
        resp.raise_for_status()
        model_id = resp.json()["id"]
        print(f"  [upload] {model_name} → model_id={model_id}")
        return model_id

    # ------------------------------------------------------------------
    # Benchmark
    # ------------------------------------------------------------------
    def submit_benchmark(
        self,
        model_id: str,
        board: str = STM32MP25_BOARD,
        engine: str = DEFAULT_ENGINE,
        quantize: bool = False,
    ) -> str:
        """Submit a benchmark job; returns job_id."""
        payload = {
            "modelId":  model_id,
            "board":    board,
            "engine":   engine,
            "quantize": quantize,
        }
        resp = self.session.post(
            f"{API_BASE}/benchmark",
            json=payload,
            timeout=60,
        )
        resp.raise_for_status()
        job_id = resp.json()["id"]
        print(f"  [benchmark] job submitted  job_id={job_id}  board={board}")
        return job_id

    # ------------------------------------------------------------------
    # Poll for results
    # ------------------------------------------------------------------
    def poll_results(self, job_id: str) -> dict:
        """Block until benchmark completes; return result dict."""
        deadline = time.time() + POLL_TIMEOUT
        while time.time() < deadline:
            resp = self.session.get(
                f"{API_BASE}/benchmark/{job_id}",
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            status = data.get("status", "").lower()

            print(f"  [poll] job_id={job_id}  status={status}", end="\r", flush=True)

            if status == "done":
                print()
                return data
            if status in ("failed", "error", "cancelled"):
                print()
                raise RuntimeError(f"Benchmark job {job_id} ended with status: {status}\n{data}")

            time.sleep(POLL_INTERVAL)

        raise TimeoutError(f"Benchmark job {job_id} did not complete within {POLL_TIMEOUT}s")

    # ------------------------------------------------------------------
    # High-level helper: upload + benchmark + results in one call
    # ------------------------------------------------------------------
    def run(
        self,
        onnx_path: str | Path,
        board: str = STM32MP25_BOARD,
        engine: str = DEFAULT_ENGINE,
        quantize: bool = False,
    ) -> dict:
        model_id = self.upload_model(onnx_path)
        job_id   = self.submit_benchmark(model_id, board=board, engine=engine, quantize=quantize)
        results  = self.poll_results(job_id)
        return results


# ---------------------------------------------------------------------------
# Pretty-print helpers
# ---------------------------------------------------------------------------
def print_benchmark_report(name: str, results: dict) -> None:
    print(f"\n{'='*60}")
    print(f"  Benchmark results – {name}")
    print(f"{'='*60}")

    # The cloud response schema may vary; handle gracefully
    inference = results.get("inference", results)

    fields = [
        ("board",            "Board"),
        ("engine",           "Inference engine"),
        ("latency_ms",       "Latency (ms)"),
        ("throughput_fps",   "Throughput (fps)"),
        ("ram_kb",           "RAM usage (KB)"),
        ("flash_kb",         "Flash usage (KB)"),
        ("macc",             "MACCs"),
        ("quantization",     "Quantization"),
    ]
    for key, label in fields:
        val = inference.get(key) or results.get(key)
        if val is not None:
            print(f"  {label:<25} {val}")

    print()
    # Dump raw JSON for completeness
    print("  Raw response:")
    print(json.dumps(results, indent=4))
