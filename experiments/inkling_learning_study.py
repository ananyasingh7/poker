"""Phase 1: does Inkling learn during a real six-seat game, and how?

Pre-registered protocol (v1). The model (seat 0) plays 120-hand six-seat
sessions against a SwitchingBot target (seat 1) and four stationary varied
bots (seats 2-5). The target's archetype changes abruptly at the session's
switch hand (the project convention: hands <= switch play the first regime,
hands > switch play the second), or stays constant in the stationary sham
control. Six paired memory arms measure what the model does with in-game
evidence; belief probes, decision grading and outcomes score learning.

Arms (paired on seed; identical deals and bot personalities per seed):

=========== =========== =========== ============================================
arm        pre memory  post memory meaning
=========== =========== =========== ============================================
no_memory  none        none        raw observation only
frozen_notes_h40       notes       none        notes until the switch, none
                                                after: no stale notes exist
                                                (see limitations)
fresh_obs_notes        notes       notes       notes rebuilt from live evidence
sliding_tracker        stats       stats       code tracker (recent counts)
tracker_plus_notes     both        both        tracker plus own notes
oracle_cheat_sheet     oracle      oracle      true opponent sheet (ceiling)
=========== =========== =========== ============================================

Every arm runs with reasoning on at low effort (enforced by the local server
launch flags: the lab refuses a reasoning_effort field on local endpoints)
and the facts scaffold, so the matrix varies only the memory condition.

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

Mechanics and pre-registered limitations. The Rust lab fixes each seat's bot
for a whole session and cannot inject a notebook, so one 120-hand session is
played as two lab runs (segments) with the switch exactly at the boundary:
segment "pre" covers hands 1..switch, segment "post" the rest. Every arm and
the sham share the same boundary, same seed, and therefore the same deals and
bot personalities (stacks reset every hand in the lab), so paired contrasts
are not contaminated by segmentation. Two costs are accepted and pre-registered:

1. The model's notebook, tracker and the adaptive bot's learned state reset at
   the boundary, and the lab cannot inject notebook text. Post-switch,
   `frozen_notes_h40` therefore plays with no notebook at all (identical in
   expectation to `no_memory`'s post segment; both are still run so every
   arm's data is self-contained). The fresh-minus-frozen contrast estimates
   the value of building notes from post-switch evidence versus having none;
   a true stale-notes condition (frozen text carried past the switch) is out
   of scope until the lab supports mid-session switching or notebook
   injection.
2. Segment two replays the same deal sequence as segment one (same seed), so
   the 120 hands contain 120 dealt hands but only `switch` distinct pre decks
   plus the post decks' reruns of them. All arms share this; it affects
   absolute levels, not paired contrasts.

Belief probes. At hands 20, 35, 55, 80, 110 the orchestrator asks the model,
in a separate call that cannot influence play, to classify seat 1's current
archetype as one JSON object (archetype, confidence, evidence). Probe inputs
reconstruct exactly what the model held at that point: its own observations
from the seat log, its notebook as of that hand (from the audit log's
notebook_update records, present because every probe hand is a multiple of
the five-hand notebook cadence), and seat 1's tracker statistics (from the
first decision request of the following hand). Probes never receive the
ground truth or the switch structure. The oracle arm is not probed: its
sheet states the answer, so it is scored only on decisions and outcomes.

Three-layer evaluation (whole-seed paired bootstrap 95% intervals):

(a) Belief: post-switch archetype accuracy and post-minus-pre shift, per arm
    and against the matching stationary sham.
(b) Decision: post-switch river (+ turn where graded) regret, each arm minus
    frozen_notes_h40 — which, per the limitation below, is the no-notes
    condition after the switch, not a stale-notes condition. River grades
    are exact only when the joint opponent
    holdings enumerate within the lab's 400-combination budget; multiway
    grades beyond that are sampled, and the analyzer flags the sampled share.
(c) Outcome: luck-adjusted and raw bb/100 post-switch, each arm minus
    frozen_notes_h40 and minus no_memory.

Primary pre-registered test: fresh_obs_notes minus frozen_notes_h40 on
post-switch river+turn regret. The lab cannot inject or carry notebook
text across the switch, so the frozen arm plays post-switch with no notes
at all: the contrast measures whether notes rebuilt from post-switch
evidence beat no notes — it does not measure the cost of stale (wrong)
notes. Corroborated by the belief layer (fresh shift minus sham).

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
import time
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from training_guard import require_local_endpoint, require_zero_cost

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs/switching-learning/v1"
OUT = ROOT / "results/24-switching-learning"
LAB = ROOT / "target/debug/poker-lab"
LAUNCHER = ROOT / "scripts/serve-inkling-local.sh"
SSD = Path("/Volumes/FastSSD/inkling-pi-test")
LOCAL_URL = "http://127.0.0.1:9934"

STYLES = ("tight", "loose", "aggressive", "station", "overfolder", "solid", "adaptive")
STATIONARY_FIELD = ("loose", "solid", "adaptive", "tight")

PROTOCOL = {
    "model": "inkling-2-mini",
    "seats": 6,
    "model_seat": 0,
    "hands": 120,
    "probe_hands": (20, 35, 55, 80, 110),
    "notebook_every": 5,
    "max_tokens": 2048,
    "probe_max_tokens": 512,
    "timeout_ms": 120_000,
    "probe_timeout_s": 120,
    "max_attempts": 2,
    "max_consecutive_failures": 0,
    "spend_limit_usd": 0.0001,
    "reasoning_effort": "low",
    "scaffold": "features",
    "variation": {"personalities": True, "mixing": 0.1, "random_field": False},
    "bootstrap_draws": 10_000,
    "joint_samples": 400,
}

# name -> memory condition per segment. Despite its task-era name,
# `frozen_notes_h40` does not freeze anything after the switch: the lab
# cannot inject notebook text, so its post segment runs with NO notes. The
# primary contrast is notes rebuilt from post-switch evidence vs no notes —
# not updating vs stale notes.
ARMS = {
    "no_memory": {"pre": "none", "post": "none"},
    "frozen_notes_h40": {"pre": "notes", "post": "none"},
    "fresh_obs_notes": {"pre": "notes", "post": "notes"},
    "sliding_tracker": {"pre": "stats", "post": "stats"},
    "tracker_plus_notes": {"pre": "both", "post": "both"},
    "oracle_cheat_sheet": {"pre": "oracle", "post": "oracle"},
}
NOTEBOOK_ARMS = frozenset({"frozen_notes_h40", "fresh_obs_notes", "tracker_plus_notes"})

# Target seat 1's regime change. Hands <= switch_hand are "pre", hands >
# switch_hand are "post" (the lab's own switch convention). Sham directions
# hold the target constant so belief drift has a no-switch baseline.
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
    temporary = path.with_suffix(path.suffix + ".tmp")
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
    assert len(set(ARMS)) == len(ARMS) and len(ARMS) == 6
    for arm, modes in ARMS.items():
        assert set(modes) == {"pre", "post"}
        assert all(mode in {"none", "notes", "stats", "both", "oracle"} for mode in modes.values())
        assert (arm in NOTEBOOK_ARMS) == ("notes" in modes.values() or "both" in modes.values())
    for name, direction in DIRECTIONS.items():
        assert set(direction) == {"pre", "post", "switch_hand"}
        assert direction["pre"] in STYLES and direction["post"] in STYLES
        assert direction["switch_hand"] in (40, 60)
        assert 0 < direction["switch_hand"] < hands
        assert name.startswith("sham") or direction["pre"] != direction["post"]
        assert not name.startswith("sham") or direction["pre"] == direction["post"]
    assert all(1 <= hand < hands for hand in probes)
    assert list(probes) == sorted(set(probes))
    assert 0 < PROTOCOL["notebook_every"] and PROTOCOL["hands"] % PROTOCOL["notebook_every"] == 0
    assert all(style in STYLES for style in STATIONARY_FIELD)
    # Six seats: the model, the target seat, and four stationary varied bots.
    assert len(STATIONARY_FIELD) == PROTOCOL["seats"] - 2
    assert len(set(STATIONARY_FIELD)) == len(STATIONARY_FIELD)


def regime_at(direction: str, hand: int) -> str:
    """Segment label for a global hand number ('pre' <= switch, 'post' after)."""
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

def table_config(arm: str, direction: str, segment: str, seed: int, port: int) -> dict:
    """One poker-lab `openrouter` config for one arm/segment/seed."""
    if arm not in ARMS or segment not in ("pre", "post"):
        raise ValueError(f"Unknown arm '{arm}' or segment '{segment}'")
    memory = ARMS[arm][segment]
    hands = segment_hands(direction)[segment]
    field = [ground_truth(direction, 1 if segment == "pre" else PROTOCOL["hands"]),
             *STATIONARY_FIELD]
    config = {
        "model": PROTOCOL["model"],
        "local_port": int(port),
        "local_json_prefill": False,
        "reasoning_enabled": True,
        "seats": PROTOCOL["seats"],
        "model_seat": PROTOCOL["model_seat"],
        "hands": hands,
        "seed": int(seed),
        "opponents": "mixed",
        "opponent_field": field,
        "opponent_variation": dict(PROTOCOL["variation"]),
        "reset_stacks": True,
        "scaffold": PROTOCOL["scaffold"],
        "memory": memory,
        "max_tokens": PROTOCOL["max_tokens"],
        "timeout_ms": PROTOCOL["timeout_ms"],
        "max_attempts": PROTOCOL["max_attempts"],
        "max_consecutive_failures": PROTOCOL["max_consecutive_failures"],
        "max_requests": hands * 250,
        "spend_limit_usd": PROTOCOL["spend_limit_usd"],
    }
    if memory in ("notes", "both"):
        config["notebook_every"] = PROTOCOL["notebook_every"]
    return config


def serve_command(port: int, ctx_size: int = 8192) -> list:
    """Launch the local Inkling server with reasoning on at low effort."""
    return [str(LAUNCHER), "--port", str(port), "--ctx-size", str(ctx_size),
            "--reasoning", "on", "--effort", str(PROTOCOL["reasoning_effort"])]


def seg_dir(runs: Path, direction: str, arm: str, seed: int, segment: str) -> Path:
    return runs / "seg" / direction / arm / f"seed-{seed}" / segment


def session_complete(run_dir: Path) -> bool:
    """A segment is complete only when its summary reports a clean full run."""
    summary = run_dir / "summary.json"
    if not summary.is_file():
        return False
    try:
        result = json.loads(summary.read_text())
    except (OSError, ValueError):
        return False
    stats = result.get("stats") or {}
    return bool(
        result.get("completed_hands") == result.get("requested_hands")
        and result.get("clean") is True
        and result.get("outage") is False
        and not stats.get("halt_reason")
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
            if "completed_hand_stats" in context:
                stat_snapshots.append(context["completed_hand_stats"])
    return {"notebooks": notebooks, "stat_snapshots": stat_snapshots}


def align_stats(views_per_hand: list, stat_snapshots: list) -> dict[int, list]:
    """Map 0-based hand index -> tracker stats as the model saw them.

    Action requests appear in decision order, and seat 0's views are one line
    per hand, so the first-attempt action requests align to (hand, decision)
    by cumulative view counts. The first request of 0-based hand h carries the
    stats through the previous hand.
    """
    decisions_per_hand = [len(views) for views in views_per_hand]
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


def stats_through(first_in_hand: dict, local_hand: int, last_hand: int) -> list | None:
    """Tracker stats as of the end of 1-based `local_hand`.

    That is the first decision request of the following hand (0-based index
    `local_hand`); past the segment's end, the newest known stats stand in.
    """
    target = local_hand
    for hand in range(target, last_hand + 1):
        if hand in first_in_hand:
            return first_in_hand[hand]
    for hand in range(min(target, last_hand), -1, -1):
        if hand in first_in_hand:
            return first_in_hand[hand]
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

    `parts` lists (segment, views_per_hand, first_global_hand) in play order.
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


def probe_memory(arm: str, direction: str, probe_hand: int, audits: dict) -> tuple:
    """(notebook, stats) the model actually held after `probe_hand`.

    Only what the model really had enters the probe: the notebook from the
    audit log at the segment-local hand, and seat 1's tracker statistics from
    the first decision request of the following hand. Never the ground truth.
    """
    segment = regime_at(direction, probe_hand)
    hands = segment_hands(direction)
    audit = audits[segment]
    local_hand = probe_hand if segment == "pre" else probe_hand - hands["pre"]
    notebook = None
    if arm in NOTEBOOK_ARMS and ARMS[arm][segment] in ("notes", "both"):
        notebook = audit["notebooks"].get(local_hand)
    stats = None
    if ARMS[arm][segment] in ("stats", "both"):
        stats = stats_through(audit["first_stats"], local_hand, hands[segment])
        if stats is not None:
            stats = stats[1] if len(stats) > 1 else None
    return notebook, stats


def probe_messages(observation: dict) -> list:
    return [
        {"role": "system", "content": PROBE_SYSTEM},
        {"role": "user", "content": json.dumps(observation, sort_keys=True)},
    ]


def probe_payload(observation: dict) -> dict:
    return {
        "model": PROTOCOL["model"],
        "messages": probe_messages(observation),
        "max_tokens": PROTOCOL["probe_max_tokens"],
        "temperature": 0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": True,
                                 "reasoning_effort": PROTOCOL["reasoning_effort"]},
    }


def post_json(url: str, payload: dict | None, timeout: float) -> dict:
    """Talk to the loopback endpoint with proxies disabled (GET when no body)."""
    opener = build_opener(ProxyHandler({}))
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

def analyze_segment(lab: Path, run_dir: Path) -> None:
    """Cache the lab's own aggregate and per-decision gradings for a segment."""
    aggregate = subprocess.run(
        [str(lab), "analyze", str(run_dir), "--json", "--turn"],
        check=True, capture_output=True, text=True,
    ).stdout
    atomic(run_dir / "analyze.json", aggregate)
    decisions = subprocess.run(
        [str(lab), "analyze", str(run_dir), "--decisions"],
        check=True, capture_output=True, text=True,
    ).stdout
    atomic(run_dir / "decisions.jsonl", decisions)


def run_segment(lab: Path, config: dict, run_dir: Path) -> None:
    if run_dir.exists():
        # A leftover incomplete run keeps its logs for audit under *.failed-*.
        stamp = time.strftime("%Y%m%dT%H%M%S")
        shutil.move(run_dir, run_dir.with_name(f"{run_dir.name}.failed-{stamp}"))
    run_dir.mkdir(parents=True)
    config_path = run_dir / "config.json"
    atomic(config_path, json.dumps(config, indent=2, sort_keys=True) + "\n")
    subprocess.run(
        [str(lab), "openrouter", str(config_path), str(run_dir)],
        check=True,
    )
    if not session_complete(run_dir):
        raise RuntimeError(f"Segment did not complete cleanly: {run_dir}")
    analyze_segment(lab, run_dir)


@contextmanager
def serving(spawn: bool, port: int, log_dir: Path, startup_timeout: float = 180.0):
    """Ensure a healthy loopback Inkling server (spawned on request)."""
    log_dir.mkdir(parents=True, exist_ok=True)
    process = None
    if spawn:
        env = {key: value for key, value in os.environ.items()
               if not key.startswith("LLAMA_ARG_")}
        env.setdefault("LLAMA_SERVER", str(SSD / "runtime/build/bin/llama-server"))
        env.setdefault("INKLING_BASE", str(SSD / "models/Inkling-2-Mini-IQ4_NL.gguf"))
        # The subject is the base model; adapter comparisons are phase 0's job.
        env["INKLING_LORA"] = ""
        log_path = log_dir / "llama-server.log"
        with log_path.open("ab") as log:
            process = subprocess.Popen(
                serve_command(port), cwd=ROOT, env=env, stdout=log, stderr=log,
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
            if post_json(f"http://127.0.0.1:{port}/health", None, 2).get("status") == "ok":
                return
        except (URLError, TimeoutError, OSError, ValueError) as error:
            last_error = error
        time.sleep(0.5)
    raise RuntimeError(
        f"No healthy Inkling server on loopback port {port} "
        f"({last_error}); start it with: {' '.join(serve_command(port))}"
    )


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
    hands = segment_hands(direction)
    views = {segment: load_views(seg_dir(args.runs, direction, arm, seed, segment))
             for segment in ("pre", "post")}
    audits = {}
    for segment in ("pre", "post"):
        audit = load_audit(seg_dir(args.runs, direction, arm, seed, segment))
        audit["first_stats"] = align_stats(views[segment], audit["stat_snapshots"])
        audits[segment] = audit
    for hand in PROTOCOL["probe_hands"]:
        key = probe_row_key(direction, arm, seed, hand)
        if key in done:
            continue
        notebook, stats = probe_memory(arm, direction, hand, audits)
        parts = [(segment, views[segment],
                  1 if segment == "pre" else hands["pre"] + 1)
                 for segment in ("pre", "post")]
        observation = build_probe_observation(parts, notebook, stats, hand)
        payload = probe_payload(observation)
        reply = post_json(args.url, payload, PROTOCOL["probe_timeout_s"])
        content = (reply.get("choices") or [{}])[0].get("message", {}).get("content")
        parsed = parse_probe_answer(content)
        row = {"key": key, "direction": direction, "arm": arm, "seed": seed,
               "hand": hand, "segment": regime_at(direction, hand),
               "ground_truth": ground_truth(direction, hand),
               "model": PROTOCOL["model"],
               "answer": parsed,
               "correct": bool(parsed and parsed["archetype"]
                               == ground_truth(direction, hand)),
               "usage": reply.get("usage") or {},
               "observed": utc()}
        journal.write(json.dumps(row) + "\n")
        journal.flush()
        os.fsync(journal.fileno())
        done.add(key)


def execute(args) -> None:
    """Run every pending segment and probe, then analyze. Requires --execute."""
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
        if previous["design"] != design["design"]:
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
                            for segment in ("pre", "post"):
                                run_dir = seg_dir(args.runs, direction, arm, seed, segment)
                                if session_complete(run_dir):
                                    continue
                                if deadline and time.monotonic() >= deadline:
                                    raise TimeoutError("Time budget reached; partial work saved")
                                config = table_config(arm, direction, segment, seed, port)
                                run_segment(LAB, config, run_dir)
                            if all(session_complete(
                                    seg_dir(args.runs, direction, arm, seed, segment))
                                   for segment in ("pre", "post")):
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
        "totals": {"sessions": sessions, "segment_runs": sessions * 2,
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


def segment_metrics(run_dir: Path) -> dict | None:
    """Outcome and decision metrics for one segment from the lab's grading."""
    if not session_complete(run_dir):
        return None
    analyze_path = run_dir / "analyze.json"
    if not analyze_path.is_file():
        return None
    report = json.loads(analyze_path.read_text())
    seat = next((row for row in report.get("style", []) if row.get("is_model")), None)
    if seat is None:
        return None
    metrics = {
        "hands": seat.get("seat_hands"),
        "bb_per_100": seat.get("bb_per_100"),
        "adjusted_bb_per_100": seat.get("adjusted_bb_per_100"),
        "river_cost_bb_per_100": seat.get("river_cost_bb_per_100"),
        "turn_cost_bb_per_100": seat.get("turn_cost_bb_per_100"),
        "river_graded": seat.get("river_graded"),
        "turn_graded": seat.get("turn_graded"),
        "sampled_river": None,
        "graded_river": None,
    }
    decisions_path = run_dir / "decisions.jsonl"
    if decisions_path.is_file():
        graded = sampled = 0
        for line in decisions_path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            river = row.get("river")
            if not river:
                continue
            graded += 1
            combinations = 1
            for size in river.get("range_sizes") or []:
                combinations *= size
            if combinations > PROTOCOL["joint_samples"]:
                sampled += 1
        metrics["graded_river"] = graded
        metrics["sampled_river"] = sampled
    return metrics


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


def collect(args) -> dict:
    """Per-(direction, arm, seed) metrics across every completed session."""
    probes = read_probes(args.runs / "probes.jsonl")
    belief = {}
    for row in probes:
        key = (row["direction"], row["arm"], row["seed"])
        belief.setdefault(key, {})[row["hand"]] = row
    records = {}
    for direction in (args.directions or list(DIRECTIONS)):
        for arm in (args.arms or list(ARMS)):
            for seed in args.seeds:
                segments = {}
                for segment in ("pre", "post"):
                    segments[segment] = segment_metrics(
                        seg_dir(args.runs, direction, arm, seed, segment))
                if not all(segments.values()):
                    continue
                rows = belief.get((direction, arm, seed), {})
                pre_probes = [rows[h] for h in probe_split(direction)["pre"] if h in rows]
                post_probes = [rows[h] for h in probe_split(direction)["post"] if h in rows]
                record = {
                    "segments": segments,
                    "belief_pre_accuracy": statistics.fmean(r["correct"] for r in pre_probes) if pre_probes else None,
                    "belief_post_accuracy": statistics.fmean(r["correct"] for r in post_probes) if post_probes else None,
                    "belief_probes": len(pre_probes) + len(post_probes),
                    "belief_failures": sum(not r.get("answer") or not r["answer"].get("valid_json")
                                           for r in pre_probes + post_probes),
                    "sampled_fraction_post": None,
                }
                if record["belief_post_accuracy"] is not None and record["belief_pre_accuracy"] is not None:
                    record["belief_shift"] = (record["belief_post_accuracy"]
                                              - record["belief_pre_accuracy"])
                post_metrics = segments["post"]
                pre_metrics = segments["pre"]
                for prefix, metrics in (("post", post_metrics), ("pre", pre_metrics)):
                    for field in ("bb_per_100", "adjusted_bb_per_100",
                                  "river_cost_bb_per_100", "turn_cost_bb_per_100"):
                        record[f"{prefix}_{field}"] = metrics.get(field)
                river, turn = record["post_river_cost_bb_per_100"], record["post_turn_cost_bb_per_100"]
                if river is not None and turn is not None:
                    record["post_river_turn_cost"] = river + turn
                elif river is not None:
                    record["post_river_turn_cost"] = river
                if post_metrics.get("graded_river"):
                    record["sampled_fraction_post"] = (post_metrics["sampled_river"]
                                                       / post_metrics["graded_river"])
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
    analysis = {"protocol": PROTOCOL, "generated": utc(), "draws": draws,
                "primary_test": PRIMARY, "layers": {}, "coverage": {}}
    for direction in directions:
        sham = SHAM_OF[direction]
        belief, decision, outcome = {}, {}, {}
        for arm in arms:
            if not complete_seeds(records, direction, arm):
                continue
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
        "Limitations: the lab cannot switch a bot mid-session or inject notebook",
        "text, so each session is two segments with the switch at the boundary;",
        "notebooks, trackers and adaptive-bot state reset there, and the post",
        "segment replays the pre segment's deal sequence. frozen_notes_h40",
        "therefore plays post-switch with no notes: the primary contrast is",
        "notes rebuilt from post-switch evidence vs no notes, not stale vs",
        "fresh. River grades in multiway pots beyond 400 joint holdings are",
        "sampled, not exact; the sampled share is reported per arm.",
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
    cli.add_argument("--spawn-server", action="store_true",
                     help="launch scripts/serve-inkling-local.sh (reasoning on, effort low)")
    cli.add_argument("--max-hours", type=float, default=None,
                     help="stop starting new segments after this many hours")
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
