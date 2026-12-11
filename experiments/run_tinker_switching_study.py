#!/usr/bin/env python3
# ABOUTME: Managed runner for multi-seed SwitchingBot in-game learning studies over one Tinker :free bridge.
# ABOUTME: Starts one Tinker :free loopback bridge per checkpoint, runs paired sessions in parallel, analyzes, and closes cleanly.
"""Run multi-seed SwitchingBot studies on Tinker ``:free`` via one managed loopback bridge.

Ensures strictly ONE Tinker ``:free`` sampler is open at a time, runs multiple paired
``inkling_learning_study.py`` lanes concurrently against that sampler, runs the full
3-layer bootstrap analysis at completion, and cleanly shuts down the bridge.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
BRIDGE_SCRIPT = REPO_ROOT / "experiments/tinker_openai_bridge.py"
STUDY_SCRIPT = REPO_ROOT / "experiments/inkling_learning_study.py"


def parse_seeds(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ".." in part:
            a, b = part.split("..", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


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
    parser = argparse.ArgumentParser(description="Run SwitchingBot study on Tinker :free.")
    parser.add_argument("--model", required=True, help="Bridge model key (base, sft_v3, grpo_v3, grpo_v4) or label=uri")
    parser.add_argument("--port", type=int, default=9935)
    parser.add_argument("--seeds", default="3000001..3000003")
    parser.add_argument(
        "--directions",
        default="station_to_overfolder,overfolder_to_station,sham_stationary_h40",
    )
    parser.add_argument(
        "--arms",
        default="no_memory,sliding_tracker,fresh_obs_notes,frozen_notes_h40,tracker_plus_notes",
    )
    parser.add_argument(
        "--sham-arms",
        default="fresh_obs_notes,sliding_tracker",
        help="Subset of arms to run for sham_stationary_* directions (saves redundant sham runs).",
    )
    parser.add_argument("--parallel", type=int, default=6)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args(argv)

    seeds = parse_seeds(args.seeds)
    directions = [d.strip() for d in args.directions.split(",") if d.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    sham_arms = {a.strip() for a in args.sham_arms.split(",") if a.strip()}

    args.runs_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = args.out_dir / "lane-logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Build lane schedule: seed-by-seed so complete paired seeds finish early.
    lanes: list[tuple[int, str, str]] = []
    for seed in seeds:
        for direction in directions:
            for arm in arms:
                if direction.startswith("sham_") and sham_arms and arm not in sham_arms:
                    continue
                lanes.append((seed, direction, arm))

    print(
        f"[study-runner] model={args.model} port={args.port} lanes={len(lanes)} "
        f"parallel={args.parallel} runs={args.runs_dir} out={args.out_dir}",
        flush=True,
    )

    bridge_log_path = log_dir / f"bridge_{args.model.split('=')[0]}.log"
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
        str(max(16, args.parallel * 4)),
    ]
    bridge_proc = subprocess.Popen(
        bridge_cmd,
        cwd=str(REPO_ROOT),
        stdout=bridge_log,
        stderr=subprocess.STDOUT,
        text=True,
    )

    url = f"http://127.0.0.1:{args.port}"
    failed = 0
    t_start = time.time()
    try:
        health = wait_bridge_ready(args.port, bridge_proc)
        print(f"[study-runner] bridge ready: {health}", flush=True)

        def _run_lane(lane: tuple[int, str, str]) -> tuple[tuple[int, str, str], int, float]:
            seed, direction, arm = lane
            t0 = time.time()
            lane_log = log_dir / f"{direction}__{arm}__seed-{seed}.log"
            cmd = [
                "python3",
                "-B",
                str(STUDY_SCRIPT),
                "--url",
                url,
                "--runs",
                str(args.runs_dir),
                "--out",
                str(args.out_dir),
                "--seeds",
                str(seed),
                "--directions",
                direction,
                "--arms",
                arm,
                "--execute",
            ]
            with lane_log.open("w", encoding="utf-8") as handle:
                res = subprocess.run(cmd, cwd=str(REPO_ROOT), stdout=handle, stderr=subprocess.STDOUT)
            return lane, int(res.returncode), round(time.time() - t0, 1)

        completed = 0
        failed_lanes: list[tuple[int, str, str]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel) as pool:
            futs = [pool.submit(_run_lane, lane) for lane in lanes]
            for fut in concurrent.futures.as_completed(futs):
                lane, rc, dt = fut.result()
                completed += 1
                seed, direction, arm = lane
                status = "OK" if rc == 0 else f"FAIL(rc={rc})"
                if rc != 0:
                    failed_lanes.append(lane)
                print(
                    f"[study-runner] [{completed}/{len(lanes)}] {status} "
                    f"seed={seed} {direction} {arm} ({dt}s)",
                    flush=True,
                )

        if failed_lanes:
            print(f"[study-runner] retrying {len(failed_lanes)} failed lane(s)...", flush=True)
            still_failed = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.parallel, len(failed_lanes))) as pool:
                futs = [pool.submit(_run_lane, lane) for lane in failed_lanes]
                for fut in concurrent.futures.as_completed(futs):
                    lane, rc, dt = fut.result()
                    seed, direction, arm = lane
                    status = "OK" if rc == 0 else f"FAIL(rc={rc})"
                    if rc != 0:
                        still_failed += 1
                    print(f"[study-runner] [retry] {status} seed={seed} {direction} {arm} ({dt}s)", flush=True)
            failed = still_failed

        # Aggregate 3-layer analysis across all requested seeds/directions/arms.
        analyze_cmd = [
            "python3",
            "-B",
            str(STUDY_SCRIPT),
            "--url",
            url,
            "--runs",
            str(args.runs_dir),
            "--out",
            str(args.out_dir),
            "--seeds",
            ",".join(str(s) for s in seeds),
            "--directions",
            *directions,
            "--arms",
            *arms,
            "--analyze-only",
        ]
        print("[study-runner] running aggregate analysis...", flush=True)
        res_a = subprocess.run(analyze_cmd, cwd=str(REPO_ROOT))
        if res_a.returncode != 0:
            failed += 1
            print(f"[study-runner] analyze-only failed with rc={res_a.returncode}", flush=True)
    finally:
        if bridge_proc.poll() is None:
            bridge_proc.send_signal(signal.SIGTERM)
            try:
                bridge_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                bridge_proc.kill()
        bridge_log.close()

    print(
        f"[study-runner] DONE model={args.model} failed={failed} elapsed={round(time.time() - t_start, 1)}s",
        flush=True,
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
