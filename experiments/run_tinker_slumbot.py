#!/usr/bin/env python3
# ABOUTME: Managed runner for Slumbot 200bb HUNL evaluation over one Tinker :free loopback bridge ($0, 0% Mac GPU).
# ABOUTME: Starts tinker_openai_bridge.py, runs slumbot_eval.py against https://slumbot.com/api, and shuts down cleanly.
"""Run Slumbot 200bb HUNL evaluation on a Tinker ``:free`` checkpoint via one loopback bridge."""

from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
BRIDGE_SCRIPT = REPO_ROOT / "experiments/tinker_openai_bridge.py"
SLUMBOT_SCRIPT = REPO_ROOT / "experiments/slumbot_eval.py"


def wait_bridge_ready(port: int, proc: subprocess.Popen[str], timeout_s: float = 180.0) -> dict:
    deadline = time.monotonic() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Tinker bridge exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=3.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if data.get("status") == "ok":
                    return data
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"Tinker bridge on port {port} did not become ready in {timeout_s}s")


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="Bridge model key (e.g. grpo_v5, base) or label=uri")
    p.add_argument("--port", type=int, default=9941)
    p.add_argument("--hands", type=int, default=100)
    p.add_argument("--seed", type=int, default=20261212)
    p.add_argument("--reasoning-effort", default="low")
    p.add_argument("--max-tokens", type=int, default=3072)
    p.add_argument("--out", type=Path, required=True, help="Output JSONL path (resumable)")
    p.add_argument("--summary-copy", type=Path, default=None, help="Optional tracked copy of summary JSON")
    p.add_argument("--python", default=sys.executable)
    args = p.parse_args(argv)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    bridge_log_path = args.out.parent / f"bridge_{args.model.split('=')[0]}.log"
    bridge_log = bridge_log_path.open("w", encoding="utf-8")
    bridge_cmd = [
        args.python,
        "-B",
        str(BRIDGE_SCRIPT),
        "--model",
        args.model,
        "--port",
        str(args.port),
        "--max-workers",
        "4",
    ]
    bridge_proc = subprocess.Popen(
        bridge_cmd,
        stdout=bridge_log,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        health = wait_bridge_ready(args.port, bridge_proc)
        print(f"[slumbot-runner] bridge ready: {health}", flush=True)
        eval_cmd = [
            args.python,
            "-B",
            str(SLUMBOT_SCRIPT),
            "eval",
            "--endpoint",
            f"http://127.0.0.1:{args.port}",
            "--model",
            args.model.split("=")[0],
            "--reasoning-effort",
            args.reasoning_effort,
            "--max-tokens",
            str(args.max_tokens),
            "--hands",
            str(args.hands),
            "--seed",
            str(args.seed),
            "--out",
            str(args.out),
        ]
        rc = subprocess.call(eval_cmd)
        summary_src = args.out.with_suffix(".summary.json")
        if rc == 0 and args.summary_copy and summary_src.is_file():
            args.summary_copy.parent.mkdir(parents=True, exist_ok=True)
            args.summary_copy.write_text(summary_src.read_text(encoding="utf-8"), encoding="utf-8")
            print(f"[slumbot-runner] copied summary to {args.summary_copy}", flush=True)
        return rc
    finally:
        if bridge_proc.poll() is None:
            bridge_proc.send_signal(signal.SIGTERM)
            try:
                bridge_proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                bridge_proc.kill()
        bridge_log.close()


if __name__ == "__main__":
    raise SystemExit(main())
