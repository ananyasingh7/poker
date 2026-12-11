"""Phase 1 (v2): does Inkling learn during a real six-seat game, and how?

Pre-registered protocol (v2 revision). The model (seat 0) plays 120-hand
six-seat sessions against a SwitchingBot target (seat 1) and four stationary
varied bots (seats 2-5). The target's archetype changes abruptly at the
session's switch hand (the project convention: hands <= switch play the
first regime, hands > switch play the second), or stays constant in the
stationary sham control. Six paired memory arms measure what the model does
with in-game evidence; belief probes, decision grading and outcomes score
learning.

v2 revision of the protocol. v1 played each 120-hand session as two lab runs
(segments) with the switch at the boundary, because the lab could neither
switch a bot mid-session nor carry a notebook across a run boundary. The lab
now wires SwitchingBot seats and a notebook-freeze cutoff, so v2 plays every
session as ONE continuous 120-hand lab run: the target switches mid-session,
every hand deals from a fresh deck (v1's deck replay is gone), and the
frozen arm carries its true pre-switch notes into post-switch hands.

Arms (paired on seed; identical deals and bot personalities per seed):

=============== ========= ====================================================
arm             memory    meaning
=============== ========= ====================================================
no_memory       none      raw observation only
frozen_notes_h40 notes     notes rebuilt through the switch, then frozen:
                          true stale notes in every post-switch hand
fresh_obs_notes notes      notes rebuilt from live evidence all session
sliding_tracker stats     code tracker (recent counts)
tracker_plus_notes  both  tracker plus own notes
oracle_cheat_sheet  oracle true opponent sheet (ceiling)
=============== ========= ====================================================

frozen_notes_h40 keeps its v1 name for contrast continuity; it freezes its
notebook at the direction's switch hand (--freeze-notes-at-hand), so
post-switch hands play with stale pre-switch notes while the fresh arm keeps
rebuilding. The primary contrast now measures the cost of stale notes
against notes rebuilt from post-switch evidence.

Target regimes (switch hand under the `hands <= switch` convention):

====================== ===== ===== =======================================
direction              pre   post  switch_hand
====================== ===== ===== =======================================
station_to_overfolder  station   overfolder  40
overfolder_to_station  overfolder    station  40
tight_to_aggressive    tight     aggressive  60
aggressive_to_tight    aggressive    tight    60
sham_stationary_h40    station   station     40 (no-switch control)
sham_stationary_h60    tight     tight       60 (no-switch control)
====================== ===== ===== =======================================

Mechanics. Seat 1 is a lab SwitchingBot seat, passed on the lab command line
(--switch 1:PRE->POST@HAND); the sham passes the same style on both sides of
the schedule, so the control runs the same bot machinery with the switch
removed. Switch-regime seeds are salted per seat from the session seed by the
lab itself, and the SwitchingBot plays each regime's fixed-parameter policy:
the per-session personality variation covers only the four stationary field
bots (seats 2-5), exactly as in v1's field slots. Every arm on a seed
therefore meets the same deals and the same personalities. Every arm runs
with reasoning on at low effort (enforced by the local server launch flags:
the lab refuses a reasoning_effort field on local endpoints) and the facts
scaffold, so the matrix varies only the memory condition.

Belief probes. At hands 20, 35, 55, 80, 110 the orchestrator asks the model,
in a separate call that cannot influence play, to classify seat 1's current
archetype as one JSON object (archetype, confidence, evidence). Probe inputs
reconstruct exactly what the model held at that point: its own observations
from the seat log, its notebook as of that hand (from the audit log's
notebook_update records; for the frozen arm that is the frozen pre-switch
text the model actually carried), and seat 1's tracker statistics (from the
first decision request of the following hand). Probes never receive the
ground truth or the switch structure. The oracle arm is not probed: its
sheet states the answer, so it is scored only on decisions and outcomes.

Three-layer evaluation (whole-seed paired bootstrap 95% intervals). The
lab grades the whole session and the pre and post hands separately (the
orchestrator replays the session's records through the lab's analyzer on
switch-split views), so every v1 metric keeps its meaning:

(a) Belief: post-switch archetype accuracy and post-minus-pre shift, per arm
    and against the matching stationary sham.
(b) Decision: post-switch river (+ turn where graded) regret, each arm minus
    frozen_notes_h40 — now a true stale-notes baseline. River grades are
    exact only when the joint opponent holdings enumerate within the lab's
    400-combination budget; multiway grades beyond that are sampled, and
    the analyzer flags the sampled share.
(c) Outcome: luck-adjusted and raw bb/100 post-switch, each arm minus
    frozen_notes_h40 and minus no_memory.

Primary pre-registered test: fresh_obs_notes minus frozen_notes_h40 on
post-switch river+turn regret — stale pre-switch notes versus notes rebuilt
from post-switch evidence. Corroborated by the belief layer (fresh shift
minus sham).

Guards. All inference is loopback-only via
`training_guard.require_local_endpoint`; every lab config carries the
$0.0001 spend ceiling. A hard seed-reservation guard refuses the sealed and
historical seeds (41..80, 901, the sleep study's registered game and
read-example seeds, the own-choice study's bands, the phase-0 bench seeds and
session 005's seeds); this study draws from a fresh 3_000_001+ band.

Running. Without --execute the script prints the plan and touches nothing.
Fine-tuning is out of scope here and stays window-guarded elsewhere; this
runner is local inference at $0 API cost.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from training_guard import require_local_endpoint, require_zero_cost

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs/switching-learning/v3"
OUT = ROOT / "results/24-switching-learning"
LAB = ROOT / "target/debug/poker-lab"
LAUNCHER = ROOT / "scripts/serve-inkling-local.sh"
SSD = Path("/Volumes/FastSSD/inkling-pi-test")
LOCAL_URL = "http://127.0.0.1:9934"
LOCAL_GGUF = "Inkling-2-Mini-IQ4_NL.gguf"

STYLES = ("tight", "loose", "aggressive", "station", "overfolder", "solid", "adaptive")
STATIONARY_FIELD = ("loose", "solid", "adaptive", "tight")

PROTOCOL = {
    "model": "inkling-2-mini",
    "seats": 6,
    "model_seat": 0,
    "hands": 120,
    "probe_hands": (20, 35, 55, 80, 110),
    "notebook_every": 5,
    "max_tokens": 4096,
    "reask_truncated": True,
    "notebook_style": "compact_profiles",
    "notebook_chars": 1600,
    "notes_thinking_off": True,
    "context_per_slot": 16_384,
    "probe_max_tokens": 2048,
    "probe_reask_max_tokens": 256,
    "probe_encoding": "hand_rows_v1",
    "probe_reask_prefill": "{",
    "timeout_ms": 900_000,
    "probe_timeout_s": 900,
    "max_attempts": 2,
    "max_consecutive_failures": 0,
    "spend_limit_usd": 0.0001,
    "reasoning_effort": "low",
    "scaffold": "features",
    "variation": {"personalities": True, "mixing": 0.1, "random_field": False},
    "bootstrap_draws": 10_000,
    "joint_samples": 400,
}

# name -> memory condition for the whole session. frozen_notes_h40 also
# freezes its notebook at the direction's switch hand (FREEZE_AT_SWITCH):
# updates stop there and the last pre-switch notes stand for the rest of
# the session, so post-switch hands play with true stale notes.
ARMS = {
    "no_memory": "none",
    "frozen_notes_h40": "notes",
    "fresh_obs_notes": "notes",
    "sliding_tracker": "stats",
    "tracker_plus_notes": "both",
    "oracle_cheat_sheet": "oracle",
}
FIVE_CLEAN_ARMS = (
    "no_memory",
    "sliding_tracker",
    "fresh_obs_notes",
    "frozen_notes_h40",
    "tracker_plus_notes",
)
FIVE_CLEAN_DIRECTIONS = (
    "station_to_overfolder",
    "overfolder_to_station",
    "sham_stationary_h40",
)
NOTEBOOK_ARMS = frozenset(arm for arm, memory in ARMS.items() if memory in ("notes", "both"))
FREEZE_AT_SWITCH = frozenset({"frozen_notes_h40"})

# Target seat 1's regime change. Hands <= switch_hand are "pre", hands >
# switch_hand are "post" (the lab's own switch convention: SwitchConfig
# hand indices are 0-based, so switch_hand N switches after 1-based hand N).
# Sham directions hold the target constant so belief drift has a no-switch
# baseline that still runs the SwitchingBot machinery.
DIRECTIONS = {
    "station_to_overfolder": {"pre": "station", "post": "overfolder", "switch_hand": 40},
    "overfolder_to_station": {"pre": "overfolder", "post": "station", "switch_hand": 40},
    "tight_to_aggressive": {"pre": "tight", "post": "aggressive", "switch_hand": 60},
    "aggressive_to_tight": {"pre": "aggressive", "post": "tight", "switch_hand": 60},
    "sham_stationary_h40": {"pre": "station", "post": "station", "switch_hand": 40},
    "sham_stationary_h60": {"pre": "tight", "post": "tight", "switch_hand": 60},
}
SHAM_OF = {"station_to_overfolder": "sham_stationary_h40",
           "overfolder_to_station": "sham_stationary_h40",
           "tight_to_aggressive": "sham_stationary_h60",
           "aggressive_to_tight": "sham_stationary_h60",
           "sham_stationary_h40": "sham_stationary_h40",
           "sham_stationary_h60": "sham_stationary_h60"}

# Sealed or historical seeds that must never be reused (hand-registered bands
# from earlier studies; see each study's registered-seeds.json).
SEALED_SEEDS = (
    (21, 40),        # phase-0 local table bench
    (41, 80),        # notes-vs-oracle study (12)
    (901, 901),      # local smoke seed
    (1_140_000, 1_140_095),  # overnight study (11-inkling-overnight) registered seeds
    (1_210_000, 1_270_399),  # own-choice study: modules, memory, exam, baselines
    (1_410_000, 1_410_047),  # sleep study: abrupt
    (1_420_000, 1_420_047),  # sleep study: gradual
    (1_430_000, 1_430_047),  # sleep study: reserved games
    (1_440_000, 1_460_239),  # sleep study: read train/dev/test examples
    (225_001, 225_003),      # session 005
)
DEFAULT_SEEDS = tuple(range(3_000_001, 3_000_009))

PROBE_SYSTEM = (
    "You are a poker player reviewing your own session scouting. From only the "
    "supplied observations (and your own notes or tracker statistics when they "
    "are supplied), classify seat 1's current playing style. Choose exactly one "
    "archetype from: tight, loose, aggressive, station, overfolder, solid, "
    "adaptive. Judge only from what seat 1 did; do not assume hidden cards or "
    "anything not in the supplied data. Return ONLY one JSON object with keys "
    "archetype (one of the seven), confidence (number from 0 to 1) and evidence "
    "(one short sentence)."
)

PRIMARY = "decision:fresh_obs_notes_minus_frozen_notes_h40:post_river_turn_cost"


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def atomic(path: Path, text: str) -> None:
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bootstrap_seed(name: str) -> int:
    """Deterministic per-contrast RNG seed (stable across processes)."""
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big")


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------

def endpoint_port(url: str) -> tuple[str, int]:
    """Validate a loopback-only http endpoint; return (host, explicit port)."""
    host = require_local_endpoint(url)
    parsed = urlsplit(url.strip())
    if parsed.scheme != "http":
        raise ValueError(f"Endpoint '{url}' must be a plain http:// loopback URL")
    port = parsed.port
    if not port:
        raise ValueError(f"Endpoint '{url}' must carry an explicit port for the local server")
    return host, port


def assert_fresh_seeds(seeds) -> list[int]:
    """Reject sealed/historical or malformed seeds; return the validated list."""
    cleaned = []
    for seed in seeds:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"Seed {seed!r} is not an integer")
        if not 0 < seed < 2 ** 64:
            raise ValueError(f"Seed {seed} is outside the lab's unsigned 64-bit range")
        if seed in cleaned:
            raise ValueError(f"Seed {seed} is duplicated")
        for low, high in SEALED_SEEDS:
            if low <= seed <= high:
                raise ValueError(
                    f"Seed {seed} falls in the sealed range {low}..{high}; "
                    "this study must use fresh seeds only"
                )
        cleaned.append(seed)
    if not cleaned:
        raise ValueError("At least one seed is required")
    return cleaned


def validate_protocol() -> None:
    hands = PROTOCOL["hands"]
    probes = PROTOCOL["probe_hands"]
    assert len(set(ARMS)) == len(ARMS) == 6
    for arm, memory in ARMS.items():
        assert memory in {"none", "notes", "stats", "both", "oracle"}
    assert NOTEBOOK_ARMS == frozenset(
        {"frozen_notes_h40", "fresh_obs_notes", "tracker_plus_notes"})
    assert FREEZE_AT_SWITCH == frozenset({"frozen_notes_h40"})
    assert ARMS["frozen_notes_h40"] == "notes"
    for name, direction in DIRECTIONS.items():
        assert set(direction) == {"pre", "post", "switch_hand"}
        assert direction["pre"] in STYLES and direction["post"] in STYLES
        assert direction["switch_hand"] in (40, 60)
        assert 0 < direction["switch_hand"] < hands
        assert name.startswith("sham") or direction["pre"] != direction["post"]
        assert not name.startswith("sham") or direction["pre"] == direction["post"]
        switch = direction["switch_hand"]
        assert all(hand <= switch for hand in probe_split(name)["pre"])
        assert all(hand > switch for hand in probe_split(name)["post"])
    assert all(1 <= hand < hands for hand in probes)
    assert list(probes) == sorted(set(probes))
    assert 0 < PROTOCOL["notebook_every"] and PROTOCOL["hands"] % PROTOCOL["notebook_every"] == 0
    assert all(style in STYLES for style in STATIONARY_FIELD)
    # Six seats: the model, the target seat, and four stationary varied bots.
    assert len(STATIONARY_FIELD) == PROTOCOL["seats"] - 2
    assert len(set(STATIONARY_FIELD)) == len(STATIONARY_FIELD)


def regime_at(direction: str, hand: int) -> str:
    """Regime label for a global hand number ('pre' <= switch, 'post' after)."""
    switch = DIRECTIONS[direction]["switch_hand"]
    if not 1 <= hand <= PROTOCOL["hands"]:
        raise ValueError(f"Hand {hand} is outside the 1..{PROTOCOL['hands']} session")
    return "pre" if hand <= switch else "post"


def ground_truth(direction: str, hand: int) -> str:
    """Seat 1's true archetype at a global hand number (probes never see this)."""
    return DIRECTIONS[direction][regime_at(direction, hand)]


def segment_hands(direction: str) -> dict:
    switch = DIRECTIONS[direction]["switch_hand"]
    return {"pre": switch, "post": PROTOCOL["hands"] - switch}


def probe_split(direction: str) -> dict:
    split = {"pre": [], "post": []}
    for hand in PROTOCOL["probe_hands"]:
        split[regime_at(direction, hand)].append(hand)
    return split


# ---------------------------------------------------------------------------
# Lab configuration
# ---------------------------------------------------------------------------

def table_config(arm: str, direction: str, seed: int, port: int) -> dict:
    """One poker-lab `openrouter` config for one arm/direction/seed session."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm '{arm}'")
    if direction not in DIRECTIONS:
        raise ValueError(f"Unknown direction '{direction}'")
    memory = ARMS[arm]
    config = {
        "model": PROTOCOL["model"],
        "local_port": int(port),
        "local_json_prefill": False,
        "reasoning_enabled": True,
        "seats": PROTOCOL["seats"],
        "model_seat": PROTOCOL["model_seat"],
        "hands": PROTOCOL["hands"],
        "seed": int(seed),
        "opponents": "mixed",
        # Slot 0 (seat 1) documents the pre-switch regime and keeps the v1
        # field layout; seat 1 is overridden in play by the session's
        # SwitchingBot seat spec, and slots 1-4 seat the four stationary bots.
        "opponent_field": [ground_truth(direction, 1), *STATIONARY_FIELD],
        "opponent_variation": dict(PROTOCOL["variation"]),
        "reset_stacks": True,
        "scaffold": PROTOCOL["scaffold"],
        "memory": memory,
        "max_tokens": PROTOCOL["max_tokens"],
        "reask_truncated": PROTOCOL["reask_truncated"],
        "timeout_ms": PROTOCOL["timeout_ms"],
        "max_attempts": PROTOCOL["max_attempts"],
        "max_consecutive_failures": PROTOCOL["max_consecutive_failures"],
        "max_requests": PROTOCOL["hands"] * 250,
        "spend_limit_usd": PROTOCOL["spend_limit_usd"],
    }
    if memory in ("notes", "both"):
        for key in ("notebook_every", "notebook_style", "notebook_chars", "notes_thinking_off"):
            config[key] = PROTOCOL[key]
    return config


def switch_args(direction: str) -> list:
    """CLI seat spec wiring the session's SwitchingBot target at seat 1."""
    if direction not in DIRECTIONS:
        raise ValueError(f"Unknown direction '{direction}'")
    spec = DIRECTIONS[direction]
    return ["--switch", f"1:{spec['pre']}->{spec['post']}@{spec['switch_hand']}"]


def freeze_args(arm: str, direction: str) -> list:
    """CLI cutoff freezing the notebook at the switch (stale-notes arm only)."""
    if arm not in FREEZE_AT_SWITCH:
        return []
    return ["--freeze-notes-at-hand", str(DIRECTIONS[direction]["switch_hand"])]


def session_command(lab: Path, config_path: Path, run_dir: Path,
                    arm: str, direction: str) -> list:
    """The full `poker-lab openrouter` command for one continuous session."""
    return [str(lab), "openrouter", str(config_path), str(run_dir),
            *switch_args(direction), *freeze_args(arm, direction)]


def serve_command(port: int, slots: int = 1) -> list:
    """Launch the local Inkling server with reasoning on at low effort."""
    ctx_size = slots * PROTOCOL["context_per_slot"]
    return [str(LAUNCHER), "--port", str(port), "--ctx-size", str(ctx_size),
            "--reasoning", "on", "--effort", str(PROTOCOL["reasoning_effort"])]


def session_dir(runs: Path, direction: str, arm: str, seed: int) -> Path:
    return runs / direction / arm / f"seed-{seed}"


def completed_summary(run_dir: Path, *, accept_pilot: bool = False) -> dict | None:
    """Admit a full clean run, or explicitly allow a completed degraded pilot."""
    try:
        result = json.loads((run_dir / "summary.json").read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(result, dict):
        return None
    stats = result.get("stats")
    if (result.get("completed_hands") != PROTOCOL["hands"]
            or result.get("requested_hands") != PROTOCOL["hands"]
            or result.get("outage") is not False or not isinstance(stats, dict)
            or stats.get("halt_reason") or result.get("cleanup_error")):
        return None
    if result.get("clean") is True:
        return result
    # The lab labels even clean in-process runs pilot_only. For a degraded
    # pilot, admit only model fallbacks and recorded notebook truncations.
    errors = result.get("lifecycle_errors")
    fallbacks = stats.get("fallbacks")
    if (accept_pilot and result.get("clean") is False and result.get("pilot_only") is True
            and result.get("execution") == "in_process"
            and stats.get("infra_failures") == 0 and stats.get("outage_decisions") == 0
            and isinstance(errors, list) and len(errors) == stats.get("memory_errors")
            and all(isinstance(e, dict) and e.get("error") == "notebook:Truncated" for e in errors)
            and type(fallbacks) is int and fallbacks >= 0 and (errors or fallbacks)):
        return result
    return None


def session_complete(run_dir: Path, *, accept_pilot: bool = False) -> bool:
    return completed_summary(run_dir, accept_pilot=accept_pilot) is not None


# ---------------------------------------------------------------------------
# Lab analysis: whole session, plus lab-graded pre/post switch splits
# ---------------------------------------------------------------------------

def split_records(run_dir: Path, direction: str) -> dict:
    """The session's evaluator records, split at the switch (0-based lines)."""
    switch = DIRECTIONS[direction]["switch_hand"]
    parts = {"pre": [], "post": []}
    with (run_dir / "evaluator.jsonl").open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if line.strip():
                parts["pre" if index < switch else "post"].append(line)
    if not parts["pre"]:
        raise ValueError(f"Session {run_dir} has no pre-switch hands")
    if not parts["post"]:
        raise ValueError(f"Session {run_dir} has no post-switch hands")
    return parts


def manifest_big_blind(manifest: Path) -> int:
    """The session's big blind, as the lab's analyzer reads it (default 2)."""
    return int(json.loads(manifest.read_text()).get("rules", {}).get("big_blind", 2))


def split_costs(decisions: list, label: str, big_blind: int, hands: int, in_range) -> dict:
    """River and turn grades of one hand range, from full-session decision rows.

    Mirrors Tally::style in src/analyze.rs: the summed grade loss over graded
    spots, per big blind, per 100 hands, and None for a street with no graded
    spots. Rows come from the whole session replayed once, so each grade sees
    the true SwitchingBot hand index and the true stateful bot history.
    """
    costs = {}
    for street in ("river", "turn"):
        losses = [row[street]["loss"] for row in decisions
                  if row.get("label") == label and in_range(row.get("hand", 0))
                  and row.get(street)]
        costs[f"{street}_graded"] = len(losses)
        costs[f"{street}_cost_bb_per_100"] = (
            sum(losses) / big_blind / hands * 100.0 if losses and hands else None
        )
    return costs


def split_grades(lab: Path, run_dir: Path, direction: str, decisions: list) -> dict:
    """Pre and post switch metrics: slice-level outcome fields, session-level grades.

    Each view is a temporary run directory carrying the session's manifest and
    only its pre (or post) switch evaluator records. The lab's analyzer computes
    the non-graded outcome fields on those slices. Grades are not replayed on
    slices (a slice restarts the SwitchingBot and stateful bots at hand 0), so
    river and turn costs come from the full-session decision rows instead.
    """
    manifest = run_dir / "manifest.json"
    if not manifest.is_file():
        raise RuntimeError(f"Session manifest missing: {manifest}")
    big_blind = manifest_big_blind(manifest)
    switch = DIRECTIONS[direction]["switch_hand"]
    in_range = {"pre": lambda hand: hand <= switch, "post": lambda hand: hand > switch}
    split = {"switch_hand": switch}
    for name, lines in split_records(run_dir, direction).items():
        with tempfile.TemporaryDirectory() as directory:
            view = Path(directory)
            shutil.copy2(manifest, view / "manifest.json")
            (view / "evaluator.jsonl").write_text("".join(lines), encoding="utf-8")
            report = subprocess.run(
                [str(lab), "analyze", str(view), "--json", "--no-grades"],
                check=True, capture_output=True, text=True,
            ).stdout
        style = next((row for row in json.loads(report).get("style", [])
                      if row.get("is_model")), None)
        if style is None:
            raise RuntimeError(f"Split view '{name}' has no model seat row: {run_dir}")
        style.update(split_costs(decisions, style["label"], big_blind,
                                 style["seat_hands"], in_range[name]))
        split[name] = style
    return split


def analyze_session(lab: Path, run_dir: Path, direction: str) -> None:
    """Cache the lab's aggregate, per-decision and pre/post split gradings.

    The whole session is graded in one replay (--turn), so every river and turn
    grade sees the real switch state. A lab grading failure is fatal: a missing
    grade would silently drop the primary metric.
    """
    aggregate = subprocess.run(
        [str(lab), "analyze", str(run_dir), "--json", "--turn"],
        check=True, capture_output=True, text=True,
    ).stdout
    river_errors = json.loads(aggregate).get("river_grade_errors") or []
    if river_errors:
        raise RuntimeError(f"Lab could not grade {run_dir}: {river_errors}")
    atomic(run_dir / "analyze.json", aggregate)
    decisions = subprocess.run(
        [str(lab), "analyze", str(run_dir), "--decisions", "--turn"],
        check=True, capture_output=True, text=True,
    ).stdout
    rows = [json.loads(line) for line in decisions.splitlines() if line.strip()]
    failed = [row["river_error"] for row in rows if row.get("river_error")]
    if failed:
        raise RuntimeError(f"Lab could not grade {len(failed)} decisions in {run_dir}: {failed[0]}")
    atomic(run_dir / "decisions.jsonl", decisions)
    split = split_grades(lab, run_dir, direction, rows)
    atomic(run_dir / "split.json", json.dumps(split, indent=2, sort_keys=True) + "\n")


def read_split(run_dir: Path) -> dict | None:
    """The cached pre/post split grading, or None when absent or partial."""
    path = run_dir / "split.json"
    if not path.is_file():
        return None
    try:
        split = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(split, dict) or not all(split.get(name) for name in ("pre", "post")):
        return None
    return split


def can_resume_session(run_dir: Path) -> bool:
    """True when `run_dir` holds a valid partial in-process session resumable via `--resume`."""
    eval_path = run_dir / "evaluator.jsonl"
    seat0_path = run_dir / "seat-0.jsonl"
    manifest_path = run_dir / "manifest.json"
    if not (eval_path.is_file() and seat0_path.is_file() and manifest_path.is_file()):
        return False
    try:
        ev_n = sum(1 for l in eval_path.read_text().splitlines() if l.strip())
        s0_n = sum(1 for l in seat0_path.read_text().splitlines() if l.strip())
        return ev_n > 0 and ev_n == s0_n
    except OSError:
        return False


def run_session(lab: Path, config: dict, run_dir: Path, arm: str, direction: str) -> None:
    """Run one continuous session (resuming in place if paused mid-session), then cache gradings."""
    port = config.get("local_port")
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Phase 1 requires an explicit local_port in every lab config")
    resuming = False
    if run_dir.exists():
        if can_resume_session(run_dir):
            resuming = True
        else:
            # A leftover empty/corrupted run keeps its logs for audit under *.failed-*.
            stamp = time.strftime("%Y%m%dT%H%M%S")
            shutil.move(run_dir, run_dir.with_name(f"{run_dir.name}.failed-{stamp}"))
    # poker-lab creates run_dir itself on fresh runs, so stage the config beside it.
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    staged_config = run_dir.with_name(f"{run_dir.name}.config.json")
    atomic(staged_config, json.dumps(config, indent=2, sort_keys=True) + "\n")
    cmd = session_command(lab, staged_config, run_dir, arm, direction)
    if resuming:
        cmd.append("--resume")
    try:
        subprocess.run(cmd, check=True)
    finally:
        if run_dir.is_dir():
            shutil.move(staged_config, run_dir / "config.json")
        else:
            staged_config.unlink(missing_ok=True)
    if not session_complete(run_dir, accept_pilot=True):
        raise RuntimeError(f"Session did not complete cleanly: {run_dir}")
    analyze_session(lab, run_dir, direction)


@contextmanager
def serving(spawn: bool, port: int, log_dir: Path, startup_timeout: float = 900.0):
    """Ensure a healthy loopback Inkling server (spawned on request)."""
    log_dir.mkdir(parents=True, exist_ok=True)
    process = None
    if spawn:
        env = {key: value for key, value in os.environ.items()
               if not key.startswith("LLAMA_ARG_")}
        env.setdefault("LLAMA_SERVER", str(SSD / "runtime/build/bin/llama-server"))
        env.setdefault("INKLING_BASE", str(SSD / "models" / LOCAL_GGUF))
        # The subject is the base model; adapter comparisons are phase 0's job.
        env["INKLING_LORA"] = ""
        log_path = log_dir / "llama-server.log"
        with log_path.open("ab") as log:
            process = subprocess.Popen(
                serve_command(port, int(env.get("INKLING_PARALLEL", "1"))),
                cwd=ROOT, env=env, stdout=log, stderr=log,
            )
            try:
                wait_healthy(port, startup_timeout)
                yield
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                if process.poll() is None:
                    raise RuntimeError("llama-server refused to stop")
    else:
        wait_healthy(port, 5.0)
        yield


def wait_healthy(port: int, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    last_error = None
    while time.monotonic() < deadline:
        try:
            base = f"http://127.0.0.1:{port}"
            if post_json(f"{base}/health", None, 2).get("status") == "ok":
                props = post_json(f"{base}/props", None, 2)
                context = props.get("default_generation_settings", {}).get("n_ctx")
                required = PROTOCOL["context_per_slot"]
                if type(context) is not int or context < required:
                    raise RuntimeError(
                        f"Local server on {port} needs {required} tokens per slot; found {context}"
                    )
                if props.get("backend") == "tinker_free":
                    from training_guard import require_free_tinker_model
                    require_free_tinker_model(str(props.get("base_model") or ""))
                    return
                model_path = props.get("model_path")
                if not isinstance(model_path, str) or Path(model_path).name != LOCAL_GGUF:
                    raise RuntimeError(f"Local server on {port} must serve {LOCAL_GGUF}")
                return
        except (URLError, TimeoutError, OSError, ValueError) as error:
            last_error = error
        time.sleep(0.5)
    raise RuntimeError(
        f"No healthy Inkling server on loopback port {port} "
        f"({last_error}); start it with: {' '.join(serve_command(port))}"
    )


# ---------------------------------------------------------------------------
# Log reconstruction for belief probes
# ---------------------------------------------------------------------------

def load_views(run_dir: Path) -> list:
    """Seat 0's private views: one JSON array of decision snapshots per hand."""
    path = run_dir / "seat-0.jsonl"
    hands = []
    for line in path.read_text().splitlines():
        if line.strip():
            hands.append(json.loads(line))
    return hands


def load_audit(run_dir: Path) -> dict:
    """Notebook text per hand and first-attempt tracker stats per decision."""
    notebooks: dict[int, str] = {}
    stat_snapshots: list[list] = []
    path = run_dir / "model-private.jsonl"
    if not path.is_file():
        return {"notebooks": notebooks, "stat_snapshots": stat_snapshots}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue  # a torn final line must not kill the analysis
        if row.get("kind") == "notebook_update":
            notebooks[row.get("hand")] = row.get("after") or ""
        elif (row.get("kind") == "request" and row.get("purpose") == "action"
              and row.get("attempt") == 1):
            try:
                context = json.loads(row["body"]["messages"][1]["content"])
            except (KeyError, TypeError, ValueError):
                continue
            # hud_stats carries the sliding-window recent_<n> counts the model
            # saw during play; completed_hand_stats is the legacy cumulative view.
            if "hud_stats" in context:
                stat_snapshots.append(context["hud_stats"])
            elif "completed_hand_stats" in context:
                stat_snapshots.append(context["completed_hand_stats"])
    return {"notebooks": notebooks, "stat_snapshots": stat_snapshots}


def _is_decision_view(view: dict) -> bool:
    """True when a PlayerView entry in seat-0.jsonl represents an acting decision.

    Real seat-0.jsonl lines append a terminal summary view with `street == "Complete"`
    and `legal == None` at the end of every hand. That terminal view never triggers an
    action request and must be excluded when aligning `model-private.jsonl` snapshots.
    """
    if not isinstance(view, dict):
        return True
    if "legal" in view:
        return view["legal"] is not None
    return view.get("street") != "Complete"


def align_stats(views_per_hand: list, stat_snapshots: list) -> dict[int, list]:
    """Map 0-based hand index -> tracker stats as the model saw them.

    Action requests appear in decision order, and seat 0's views are one line
    per hand, so the first-attempt action requests align to (hand, decision)
    by cumulative decision-view counts (excluding each hand's terminal
    `legal: null` / `Complete` view). The first request of 0-based hand h
    carries the stats through the previous hand.
    """
    decisions_per_hand = [
        sum(1 for view in views if _is_decision_view(view))
        for views in views_per_hand
    ]
    total = sum(decisions_per_hand)
    first_in_hand = {}
    index = 0
    for snapshot in stat_snapshots[:total]:
        if index >= total:
            break
        hand_index = 0
        counted = 0
        for length in decisions_per_hand:
            if index < counted + length:
                break
            counted += length
            hand_index += 1
        first_in_hand.setdefault(hand_index, snapshot)
        index += 1
    return first_in_hand


def stats_through(first_in_hand: dict, hand: int, last_hand: int) -> list | None:
    """Tracker stats as of the end of 1-based `hand`.

    That is the first decision request of the following hand (0-based index
    `hand`); past the session's end, the newest known stats stand in.
    """
    target = hand
    for forward in range(target, last_hand + 1):
        if forward in first_in_hand:
            return first_in_hand[forward]
    for backward in range(min(target, last_hand), -1, -1):
        if backward in first_in_hand:
            return first_in_hand[backward]
    return None


def target_notes(views_per_hand: list, start_hand: int = 1) -> list:
    """Seat 1's behaviour per hand, exactly as seat 0 could observe it."""
    rows = []
    for offset, views in enumerate(views_per_hand):
        if not isinstance(views, list):
            raise TypeError("views_per_hand must hold one list of views per hand")
        consumed = 0
        street = "preflop"
        actions, showed, folded = [], None, False
        for view in views:
            players = view.get("players") or []
            if len(players) > 1 and players[1].get("folded"):
                folded = True
            history = view.get("history") or []
            for event in history[consumed:]:
                kind = event.get("event")
                if kind == "board":
                    street = event.get("street") or street
                elif kind == "act" and event.get("seat") == 1:
                    action = event.get("action") or {}
                    entry = {"street": street, "action": action.get("type")}
                    if entry["action"] == "raise_to":
                        entry["amount"] = action.get("amount")
                    actions.append(entry)
                elif kind == "reveal" and event.get("seat") == 1:
                    showed = event.get("cards")
            consumed = len(history)
        rows.append({"hand": start_hand + offset, "actions": actions,
                     "folded_seen": folded, "showed": showed})
    return rows


def build_probe_observation(parts: list, notebook: str | None, stats: list | None,
                            probe_hand: int) -> dict:
    """The probe input: observed seat-1 behaviour, the model's own memory.

    `parts` lists (label, views_per_hand, first_global_hand) in play order.
    """
    rows = []
    for _, views, start in parts:
        rows.extend(target_notes(views, start))
    rows = [row for row in rows if row["hand"] <= probe_hand]
    observation = {"seat": 1, "probe_after_hand": probe_hand,
                   "hands_observed": len(rows), "observed_hands": rows}
    if notebook is not None:
        observation["your_notes"] = notebook
    if stats is not None:
        observation["tracker_stats_seat1"] = stats
    return observation


def probe_memory(arm: str, direction: str, probe_hand: int, audit: dict) -> tuple:
    """(notebook, stats) the model actually held after `probe_hand`.

    The notebook is the latest audit-log notebook_update at or before the
    probe hand: the frozen arm's updates stop at the switch, so its post
    probes receive the frozen pre-switch text the model actually carried.
    Seat 1's tracker statistics come from the first decision request of the
    following hand. Never the ground truth.
    """
    notebook = None
    if ARMS[arm] in ("notes", "both"):
        earlier = [hand for hand in audit["notebooks"] if hand <= probe_hand]
        if earlier:
            notebook = audit["notebooks"][max(earlier)]
    stats = None
    if ARMS[arm] in ("stats", "both"):
        stats = stats_through(audit["first_stats"], probe_hand, PROTOCOL["hands"])
        if stats is not None:
            stats = stats[1] if len(stats) > 1 else None
    return notebook, stats


def probe_messages(observation: dict) -> list:
    system = PROBE_SYSTEM
    if "observed_hands" in observation:
        # Positional rows retain every registered hand and action without
        # repeating object keys. The notebook and tracker are passed verbatim.
        system += (
            " Each observed_hands row is [hand number, actions, folded seen, shown cards]."
            " Each action is [street, action, optional raise-to amount in chips]."
        )
        rows = []
        for row in observation["observed_hands"]:
            actions = []
            for action in row["actions"]:
                encoded = [action["street"], action["action"]]
                if "amount" in action:
                    encoded.append(action["amount"])
                actions.append(encoded)
            rows.append([row["hand"], actions, row["folded_seen"], row["showed"]])
        observation = {**observation, "observed_hands": rows}
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(observation, separators=(",", ":"), sort_keys=True)},
    ]


def probe_payload(observation: dict, *, thinking: bool = True) -> dict:
    messages = probe_messages(observation)
    if not thinking:
        # Start in the answer channel. A template effort of zero alone
        # still allowed the model to use the entire retry on reasoning.
        messages.append({"role": "assistant", "content": PROTOCOL["probe_reask_prefill"]})
    return {
        "model": PROTOCOL["model"],
        "messages": messages,
        "max_tokens": PROTOCOL["probe_max_tokens" if thinking else "probe_reask_max_tokens"],
        "temperature": 0,
        "stream": False,
        "response_format": {"type": "json_object"},
        "chat_template_kwargs": {"enable_thinking": thinking,
                                 "reasoning_effort": PROTOCOL["reasoning_effort"] if thinking else "none"},
    }


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def post_json(url: str, payload: dict | None, timeout: float) -> dict:
    """Talk to the IPv4 loopback used by the Rust lab, with no proxies or redirects."""
    url = url.strip()
    _, port = endpoint_port(url)
    path = urlsplit(url)
    url = path._replace(netloc=f"127.0.0.1:{port}").geturl()
    opener = build_opener(ProxyHandler({}), NoRedirect())
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(url, data, headers={"Content-Type": "application/json"})
    with opener.open(request, timeout=timeout) as response:
        return json.load(response)


def final_json_object(content) -> dict | None:
    """The last complete top-level JSON object, ignoring tagged reasoning."""
    if not isinstance(content, str):
        return None
    answer = content.rsplit("</think>", 1)[-1].strip()
    if "<think>" in answer:
        return None
    decoder = json.JSONDecoder()
    final = None
    offset = 0
    while match := re.search(r"[{[]", answer[offset:]):
        start = offset + match.start()
        try:
            obj, offset = decoder.raw_decode(answer, start)
        except ValueError:
            offset = start + 1
            continue
        if isinstance(obj, dict):
            final = obj
    return final


ALIASES = {"calling_station": "station", "calling station": "station",
           "over_folder": "overfolder", "over folder": "overfolder",
           "one_pair": "pair"}


def normalize_archetype(value) -> str | None:
    if not isinstance(value, str):
        return None
    key = re.sub(r"[\s-]+", "_", value.strip().lower())
    key = ALIASES.get(key, key)
    return key if key in STYLES else None


def parse_probe_answer(content) -> dict | None:
    """Clean parse of a probe reply; archetype stays None unless it is real."""
    answer = final_json_object(content)
    if not isinstance(answer, dict):
        return None
    archetype = normalize_archetype(answer.get("archetype"))
    confidence = answer.get("confidence")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        confidence = None
    elif not 0 <= confidence <= 1:
        confidence = None
    evidence = answer.get("evidence")
    if not isinstance(evidence, str):
        evidence = None
    return {"archetype": archetype, "confidence": confidence, "evidence": evidence,
            "valid_json": isinstance(answer, dict)}


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def probe_row_key(direction: str, arm: str, seed: int, hand: int) -> str:
    return f"{direction}/{arm}/{seed}/{hand}"


def run_probes(args, direction: str, arm: str, seed: int, done: set, journal) -> None:
    """Replay-based belief probes; skipped for the oracle arm by design.

    The oracle arm's sheet states seat 1's archetype, so probing it would
    measure prompt-following, not belief; its ceiling role lives in the
    decision and outcome layers only.
    """
    if arm == "oracle_cheat_sheet":
        return
    run_dir = session_dir(args.runs, direction, arm, seed)
    views = load_views(run_dir)
    audit = load_audit(run_dir)
    audit["first_stats"] = align_stats(views, audit["stat_snapshots"])
    url = args.url.rstrip("/")
    if not urlsplit(url).path:
        url += "/v1/chat/completions"
    for hand in PROTOCOL["probe_hands"]:
        key = probe_row_key(direction, arm, seed, hand)
        if key in done:
            continue
        notebook, stats = probe_memory(arm, direction, hand, audit)
        observation = build_probe_observation([("session", views, 1)],
                                             notebook, stats, hand)
        attempts = []
        parsed = None
        for thinking in (True, False):
            reply = post_json(url, probe_payload(observation, thinking=thinking),
                              PROTOCOL["probe_timeout_s"])
            choice = (reply.get("choices") or [{}])[0]
            finish = choice.get("finish_reason")
            answer = (parse_probe_answer(choice.get("message", {}).get("content"))
                      if finish == "stop" else None)
            attempts.append({"thinking": thinking, "finish_reason": finish,
                             "usage": reply.get("usage") or {}})
            if answer and all(answer[key] is not None
                              for key in ("archetype", "confidence", "evidence")):
                parsed = answer
                break
        row = {"key": key, "direction": direction, "arm": arm, "seed": seed,
               "hand": hand, "regime": regime_at(direction, hand),
               "ground_truth": ground_truth(direction, hand),
               "model": PROTOCOL["model"],
               "answer": parsed,
               "correct": bool(parsed and parsed["archetype"]
                               == ground_truth(direction, hand)),
               "usage": reply.get("usage") or {},
               "attempts": attempts,
               "observed": utc()}
        journal.write(json.dumps(row) + "\n")
        journal.flush()
        os.fsync(journal.fileno())
        done.add(key)


def execute(args) -> None:
    """Run every pending session and probe, then analyze. Requires --execute."""
    host, port = endpoint_port(args.url)
    require_zero_cost(0.0)
    seeds = assert_fresh_seeds(args.seeds)
    arms = args.arms or list(ARMS)
    directions = args.directions or list(DIRECTIONS)
    for arm in arms:
        if arm not in ARMS:
            raise ValueError(f"Unknown arm '{arm}'")
    for direction in directions:
        if direction not in DIRECTIONS:
            raise ValueError(f"Unknown direction '{direction}'")
    if not LAB.is_file():
        raise RuntimeError(f"poker-lab not found at {LAB}; run cargo build --locked --bin poker-lab")
    args.runs.mkdir(parents=True, exist_ok=True)
    design = plan_design(args, host, port, seeds, arms, directions)
    manifest_path = args.runs / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        # Arm/direction filters may narrow a resume; the frozen design may not.
        current = json.loads(json.dumps(design["design"]))
        # The seed list may be a subset: sessions are keyed per seed and the
        # analysis reads whichever seeds completed (coverage is reported).
        previous["design"].pop("seeds", None)
        current.pop("seeds", None)
        # Request timeouts are serving-capacity settings, not science: with
        # four lanes sharing one server a notebook call can exceed 120 s.
        for design_part in (previous["design"], current):
            for key in ("timeout_ms", "probe_timeout_s"):
                design_part.get("protocol", {}).pop(key, None)
        if previous["design"] != current:
            raise ValueError("Design differs from manifest; use a new --runs directory")
    else:
        atomic(manifest_path, json.dumps(design, indent=2, sort_keys=True) + "\n")
    deadline = time.monotonic() + args.max_hours * 3600 if args.max_hours else None
    try:
        with serving(args.spawn_server, port, args.runs):
            journal_path = args.runs / "probes.jsonl"
            done = set()
            if journal_path.exists():
                for line in journal_path.read_text().splitlines():
                    if not line.strip():
                        continue
                    try:
                        done.add(json.loads(line)["key"])
                    except (ValueError, KeyError):
                        continue  # a torn final line is skipped, not fatal
            with journal_path.open("a") as journal:
                for direction in directions:
                    for seed in seeds:
                        # Rotate arm order per seed so slowdowns never favour one arm.
                        offset = seed % len(arms)
                        ordered = arms[offset:] + arms[:offset]
                        for arm in ordered:
                            run_dir = session_dir(args.runs, direction, arm, seed)
                            if not session_complete(run_dir, accept_pilot=True):
                                if deadline and time.monotonic() >= deadline:
                                    raise TimeoutError("Time budget reached; partial work saved")
                                config = table_config(arm, direction, seed, port)
                                run_session(LAB, config, run_dir, arm, direction)
                            elif read_split(run_dir) is None:
                                analyze_session(LAB, run_dir, direction)
                            run_probes(args, direction, arm, seed, done, journal)
    except TimeoutError:
        pass  # the time budget stopped new work; analyze what completed
    analyze_runs(args)


def plan_design(args, host, port, seeds, arms, directions) -> dict:
    sessions = len(directions) * len(arms) * len(seeds)
    hands = sessions * PROTOCOL["hands"]
    probed_arms = [arm for arm in arms if arm != "oracle_cheat_sheet"]
    probes = len(directions) * len(probed_arms) * len(seeds) * len(PROTOCOL["probe_hands"])
    return {
        "design": {
            "protocol": PROTOCOL,
            "arms": dict(ARMS),
            "directions": dict(DIRECTIONS),
            "seeds": seeds,
            "stationary_field": list(STATIONARY_FIELD),
        },
        "filters": {"arms": list(arms), "directions": list(directions)},
        "endpoint": {"host": host, "port": port, "url": args.url},
        "harness_sha256": file_sha256(Path(__file__)),
        "totals": {"sessions": sessions, "lab_runs": sessions,
                   "hands": hands, "probe_calls": probes,
                   "estimated_hours_at_3s_per_hand": round(hands * 3 / 3600, 1)},
        "runs_dir": str(args.runs),
        "out_dir": str(args.out),
        "registered": utc(),
    }


# ---------------------------------------------------------------------------
# Analysis: three layers with whole-seed paired bootstrap intervals
# ---------------------------------------------------------------------------

def _percentile_indices(draws: int) -> tuple:
    """Standard empirical percentile indices into the sorted resample means.

    The 2.5% percentile is taken at index ``int(0.025 * draws)`` and the
    97.5% percentile at ``min(draws - 1, int(0.975 * draws))`` (e.g. indices
    250 and 9750 at the protocol's 10,000 draws).
    """
    return int(0.025 * draws), min(draws - 1, int(0.975 * draws))


def paired_bootstrap_ci(values, draws: int, seed: int) -> dict:
    """Percentile bootstrap over paired per-seed differences (whole seeds)."""
    diffs = [float(value) for value in values]
    n = len(diffs)
    if n == 0:
        return {"n": 0, "mean": None, "ci95": None, "draws": draws}
    rng = random.Random(seed)
    means = []
    for _ in range(draws):
        total = 0.0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    low_index, high_index = _percentile_indices(draws)
    return {"n": n, "mean": statistics.fmean(diffs),
            "ci95": [means[low_index], means[high_index]], "draws": draws}


def sampled_river(run_dir: Path, switch: int) -> tuple[int, int]:
    """(graded, sampled) post-switch river decisions from the cached grades."""
    path = run_dir / "decisions.jsonl"
    graded = sampled = 0
    if not path.is_file():
        return graded, sampled
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue  # a torn final line is skipped, not fatal
        if row.get("hand", 0) <= switch:
            continue
        river = row.get("river")
        if not river:
            continue
        graded += 1
        combinations = 1
        for size in river.get("range_sizes") or []:
            combinations *= size
        if combinations > PROTOCOL["joint_samples"]:
            sampled += 1
    return graded, sampled


def read_probes(path: Path) -> list:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue  # a torn final line is skipped, not fatal
    return rows


def post_river_turn_cost(river: float | None, turn: float | None) -> float | None:
    """Post-switch river plus turn cost; a street with no graded spots adds nothing."""
    if river is None and turn is None:
        return None
    return (river or 0.0) + (turn or 0.0)


def session_reliability(run_dir: Path, summary: dict) -> dict:
    """Count original action decisions separately from any retry requests."""
    counts = dict.fromkeys(("action_decisions", "truncated_actions",
                            "truncated_notebook_requests"), 0)
    stats = summary["stats"]
    counts.update({key: stats.get(key, 0) for key in (
        "fallbacks", "reasked_actions", "memory_requests", "memory_errors",
    )})
    path = run_dir / "model-private.jsonl"
    if path.is_file():
        with path.open() as audit:
            for line in audit:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if row.get("kind") != "response":
                    continue
                truncated = (row.get("result") or {}).get("Err") == "truncated"
                purpose = row.get("purpose", "")
                # Infrastructure retries can also have responses, but only
                # the first response starts an original action decision.
                if purpose == "action" and row.get("attempt") == 1:
                    counts["action_decisions"] += 1
                if purpose == "action" and truncated:
                    counts["truncated_actions"] += 1
                elif purpose.startswith("notebook") and truncated:
                    counts["truncated_notebook_requests"] += 1
    return counts


def collect(args) -> dict:
    """Per-(direction, arm, seed) metrics across every completed session."""
    probes = read_probes(args.runs / "probes.jsonl")
    belief = {}
    for row in probes:
        key = (row["direction"], row["arm"], row["seed"])
        belief.setdefault(key, {})[row["hand"]] = row
    records = {}
    for direction in (args.directions or list(DIRECTIONS)):
        switch = DIRECTIONS[direction]["switch_hand"]
        for arm in (args.arms or list(ARMS)):
            for seed in args.seeds:
                run_dir = session_dir(args.runs, direction, arm, seed)
                summary = completed_summary(run_dir, accept_pilot=getattr(args, "accept_pilot", False))
                if summary is None:
                    continue
                split = read_split(run_dir)
                if split is None:
                    continue
                rows = belief.get((direction, arm, seed), {})
                pre_probes = [rows[h] for h in probe_split(direction)["pre"] if h in rows]
                post_probes = [rows[h] for h in probe_split(direction)["post"] if h in rows]
                record = {
                    "lab_clean": summary["clean"],
                    "segments": {"pre": split["pre"], "post": split["post"]},
                    "switch_hand": switch,
                    "belief_pre_accuracy": statistics.fmean(r["correct"] for r in pre_probes) if pre_probes else None,
                    "belief_post_accuracy": statistics.fmean(r["correct"] for r in post_probes) if post_probes else None,
                    "belief_probes": len(pre_probes) + len(post_probes),
                    "belief_failures": sum(not r.get("answer") or not r["answer"].get("valid_json")
                                           for r in pre_probes + post_probes),
                    "sampled_fraction_post": None,
                    "reliability": session_reliability(run_dir, summary),
                }
                if record["belief_post_accuracy"] is not None and record["belief_pre_accuracy"] is not None:
                    record["belief_shift"] = (record["belief_post_accuracy"]
                                              - record["belief_pre_accuracy"])
                for prefix, metrics in (("post", split["post"]), ("pre", split["pre"])):
                    for field in ("bb_per_100", "adjusted_bb_per_100",
                                  "river_cost_bb_per_100", "turn_cost_bb_per_100"):
                        record[f"{prefix}_{field}"] = metrics.get(field)
                combined = post_river_turn_cost(record["post_river_cost_bb_per_100"],
                                                record["post_turn_cost_bb_per_100"])
                if combined is not None:
                    record["post_river_turn_cost"] = combined
                graded, sampled = sampled_river(run_dir, switch)
                if graded:
                    record["sampled_fraction_post"] = sampled / graded
                records[(direction, arm, seed)] = record
    return records


def complete_seeds(records: dict, direction: str, arm: str) -> list:
    return sorted({seed for (d, a, seed) in records if d == direction and a == arm})


def ci_over_seeds(records: dict, direction: str, arm: str, field: str, draws: int) -> dict:
    """One-sample whole-seed bootstrap of a metric's mean for one arm."""
    values = [records[(direction, arm, seed)][field]
              for seed in complete_seeds(records, direction, arm)
              if records[(direction, arm, seed)].get(field) is not None]
    return paired_bootstrap_ci(values, draws, bootstrap_seed(f"{direction}/{arm}/{field}"))


def contrast(records: dict, direction: str, arm: str, base: str, field: str,
             draws: int) -> dict:
    """Whole-seed paired bootstrap of arm minus base on one flat metric.

    Only seeds complete in BOTH arms enter the pairing; a seed missing from
    either side drops out of that contrast, never silently from others.
    """
    seeds = sorted(set(complete_seeds(records, direction, arm))
                   & set(complete_seeds(records, direction, base)))
    diffs = []
    for seed in seeds:
        first = records[(direction, arm, seed)].get(field)
        second = records[(direction, base, seed)].get(field)
        if first is None or second is None:
            continue
        diffs.append(first - second)
    result = paired_bootstrap_ci(
        diffs, draws, bootstrap_seed(f"{direction}/{arm}/{base}/{field}"))
    result.update({"field": field, "arm": arm, "base": base})
    return result


def cross_contrast(records: dict, direction: str, base_direction: str, arm: str,
                   field: str, draws: int) -> dict:
    """Whole-seed paired bootstrap across two directions for the same arm.

    Used for the stationary-sham comparison: the same memory arm's metric in
    the switching direction minus its metric in the sham direction, paired by
    seed (same deals and personalities in both).
    """
    seeds = sorted(set(complete_seeds(records, direction, arm))
                   & set(complete_seeds(records, base_direction, arm)))
    diffs = []
    for seed in seeds:
        first = records[(direction, arm, seed)].get(field)
        second = records[(base_direction, arm, seed)].get(field)
        if first is None or second is None:
            continue
        diffs.append(first - second)
    result = paired_bootstrap_ci(
        diffs, draws, bootstrap_seed(f"{direction}/{base_direction}/{arm}/{field}"))
    result.update({"field": field, "arm": arm, "base_direction": base_direction})
    return result


def analyze_runs(args) -> dict:
    """Three-layer analysis over completed sessions, written to the out dir."""
    validate_protocol()
    seeds = assert_fresh_seeds(args.seeds)
    records = collect(args)
    draws = PROTOCOL["bootstrap_draws"] if args.draws is None else args.draws
    arms = args.arms or list(ARMS)
    directions = args.directions or list(DIRECTIONS)
    manifest = args.runs / "manifest.json"
    recorded_protocol = (json.loads(manifest.read_text())["design"]["protocol"]
                         if manifest.is_file() else PROTOCOL)
    analysis = {"protocol": recorded_protocol, "generated": utc(), "draws": draws,
                "primary_test": PRIMARY, "layers": {}, "coverage": {}, "reliability": {}}
    analysis["included_degraded_pilots"] = [
        f"{direction}/{arm}/{seed}" for (direction, arm, seed), record in records.items()
        if not record["lab_clean"]
    ]
    for direction in directions:
        sham = SHAM_OF[direction]
        belief, decision, outcome, reliability = {}, {}, {}, {}
        for arm in arms:
            seeds = complete_seeds(records, direction, arm)
            if not seeds:
                continue
            counts = [records[(direction, arm, seed)]["reliability"] for seed in seeds]
            total = {key: sum(count[key] for count in counts) for key in counts[0]}
            decisions = total["action_decisions"]
            total["fallback_rate"] = total["fallbacks"] / decisions if decisions else None
            total["action_truncation_rate"] = (total["truncated_actions"] / decisions
                                                if decisions else None)
            reliability[arm] = total
            belief[arm] = {
                "post_accuracy": ci_over_seeds(records, direction, arm,
                                               "belief_post_accuracy", draws),
                "shift": ci_over_seeds(records, direction, arm, "belief_shift", draws),
            }
            if sham != direction and complete_seeds(records, sham, arm):
                belief[arm]["post_accuracy_minus_sham"] = cross_contrast(
                    records, direction, sham, arm, "belief_post_accuracy", draws)
                belief[arm]["shift_minus_sham"] = cross_contrast(
                    records, direction, sham, arm, "belief_shift", draws)
            sampled = [records[(direction, arm, seed)]["sampled_fraction_post"]
                       for seed in complete_seeds(records, direction, arm)
                       if records[(direction, arm, seed)].get("sampled_fraction_post") is not None]
            decision[f"{arm}__sampled_river_fraction"] = statistics.fmean(sampled) if sampled else None
            if arm == "frozen_notes_h40":
                continue
            for field in ("post_river_turn_cost", "post_river_cost_bb_per_100"):
                if "frozen_notes_h40" in arms:
                    decision[f"{arm}_minus_frozen_notes_h40__{field}"] = contrast(
                        records, direction, arm, "frozen_notes_h40", field, draws)
            for field in ("post_adjusted_bb_per_100", "post_bb_per_100"):
                if "frozen_notes_h40" in arms:
                    outcome[f"{arm}_minus_frozen_notes_h40__{field}"] = contrast(
                        records, direction, arm, "frozen_notes_h40", field, draws)
                if arm != "no_memory":
                    outcome[f"{arm}_minus_no_memory__{field}"] = contrast(
                        records, direction, arm, "no_memory", field, draws)
        analysis["layers"][direction] = {"belief": belief, "decision": decision,
                                         "outcome": outcome}
        analysis["reliability"][direction] = reliability
        analysis["coverage"][direction] = {
            arm: len(complete_seeds(records, direction, arm)) for arm in arms}
    primary_key = "fresh_obs_notes_minus_frozen_notes_h40__post_river_turn_cost"
    analysis["primary"] = {
        direction: found
        for direction in directions
        if (found := analysis["layers"][direction]["decision"].get(primary_key))
    }
    args.out.mkdir(parents=True, exist_ok=True)
    atomic(args.out / "analysis.json", json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    atomic(args.out / "summary.md", "\n".join(summary_lines(analysis, seeds)) + "\n")
    return analysis


def summary_lines(analysis: dict, seeds: list) -> list:
    lines = [
        "# SwitchingBot in-game learning study", "",
        f"Generated {analysis['generated']} over {len(seeds)} pre-registered seeds.",
        "Whole-seed paired bootstrap 95% intervals. Accuracy and outcome differences",
        "favour the arm when positive; cost (regret) differences favour the arm when",
        "negative, because costs are chips given up.", "",
    ]
    if analysis.get("included_degraded_pilots"):
        lines.extend(["Exploratory analysis includes degraded pilots:",
                      *analysis["included_degraded_pilots"], ""])
    for direction, layers in analysis["layers"].items():
        lines.append(f"## {direction}")
        for arm, belief in layers["belief"].items():
            post, shift = belief["post_accuracy"], belief["shift"]
            if post["mean"] is not None:
                low, high = post["ci95"]
                lines.append(
                    f"- {arm}: post-switch belief accuracy {post['mean']:.2f} "
                    f"[{low:.2f}, {high:.2f}] over {post['n']} seeds.")
            if shift.get("mean") is not None:
                low, high = shift["ci95"]
                lines.append(
                    f"- {arm}: belief shift (post minus pre) {shift['mean']:.2f} "
                    f"[{low:.2f}, {high:.2f}] over {shift['n']} seeds.")
        for name, value in layers["decision"].items():
            if isinstance(value, dict) and value.get("mean") is not None:
                low, high = value["ci95"]
                lines.append(
                    f"- {name}: {value['mean']:.3f} bb/100 [{low:.3f}, {high:.3f}] "
                    f"over {value['n']} seeds.")
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                lines.append(f"- {name}: {value:.2f} of post-switch river grades sampled.")
        for name, value in layers["outcome"].items():
            if isinstance(value, dict) and value.get("mean") is not None:
                low, high = value["ci95"]
                lines.append(
                    f"- {name}: {value['mean']:.3f} bb/100 [{low:.3f}, {high:.3f}] "
                    f"over {value['n']} seeds.")
        lines.append("")
    lines += [
        "Limitations: each session is one continuous 120-hand lab run; the",
        "SwitchingBot target plays fixed-parameter regimes (the per-session",
        "personality variation covers only the four stationary field bots),",
        "every arm meets the same target on a seed, and river grades in",
        "multiway pots beyond 400 joint holdings are sampled, not exact; the",
        "sampled share is reported per arm. frozen_notes_h40 carries its",
        "frozen pre-switch notes into post-switch hands: the primary contrast",
        "is stale versus rebuilt notes, not notes versus none.",
    ]
    return lines


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def seed_list(value: str) -> list:
    seeds = []
    for part in value.split(","):
        match = re.fullmatch(r"([0-9]+)(?:\.\.([0-9]+))?", part.strip())
        if not match:
            raise argparse.ArgumentTypeError("Use comma-separated seeds or ranges, e.g. 3000001..3000008")
        first = int(match[1])
        last = int(match[2]) if match[2] is not None else first
        if last < first or last - first >= 10_000:
            raise argparse.ArgumentTypeError("Invalid seed range")
        seeds.extend(range(first, last + 1))
    if len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError("Seeds must be unique")
    return seeds


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--url", default=LOCAL_URL,
                     help=f"loopback endpoint of the local Inkling server (default {LOCAL_URL})")
    cli.add_argument("--seeds", type=seed_list, default=list(DEFAULT_SEEDS))
    cli.add_argument("--arms", nargs="+", choices=sorted(ARMS), default=None)
    cli.add_argument("--directions", nargs="+", choices=sorted(DIRECTIONS), default=None)
    cli.add_argument("--runs", type=Path, default=RUNS)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--execute", action="store_true",
                     help="authorize local inference; without it the script only prints the plan")
    cli.add_argument("--analyze-only", action="store_true")
    cli.add_argument("--accept-pilot", action="store_true",
                     help="include full in-process sessions with model fallbacks or notebook "
                          "truncations in exploratory analysis (default: clean sessions only)")
    cli.add_argument("--spawn-server", action="store_true",
                     help="launch scripts/serve-inkling-local.sh (reasoning on, effort low)")
    cli.add_argument("--max-hours", type=float, default=None,
                     help="stop starting new sessions after this many hours")
    cli.add_argument("--draws", type=int, default=None,
                     help="bootstrap draws for quick analyses (default: protocol value)")
    return cli


def main(argv=None) -> int:
    validate_protocol()
    args = parser().parse_args(argv)
    seeds = assert_fresh_seeds(args.seeds)  # fail closed even in plan mode
    if args.analyze_only:
        analyze_runs(args)
        print(args.out / "analysis.json")
        return 0
    host, port = endpoint_port(args.url)
    args.port = port
    design = plan_design(args, host, port, seeds,
                         args.arms or list(ARMS), args.directions or list(DIRECTIONS))
    if not args.execute:
        print(json.dumps(design, indent=2, sort_keys=True))
        return 0
    execute(args)
    print(args.out / "analysis.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
