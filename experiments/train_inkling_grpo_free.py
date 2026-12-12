#!/usr/bin/env python3
# ABOUTME: Stage 2C Tinker :free GRPO/RLVR trainer wrapping the Rust poker-lab engine.
# ABOUTME: Optimizes verifiable chip-EV + negative river/turn regret with PFSP and strict cost/window guards.
"""Stage 2C Reinforcement Learning with Verifiable Rewards (GRPO / importance_sampling).

Wraps the Rust ``poker-lab`` referee as a multi-street RL environment on Tinker's
explicitly-free model ``thinkingmachines/Inkling-2-Mini:peft:65536:free`` ONLY:

1. Hard operational fences (:mod:`experiments.training_guard`):
   - ``require_free_tinker_model`` + exact canonical ``BASE_MODEL`` pin;
   - ``require_zero_cost`` (<= $0.0001) checked at startup and before every RL
     iteration, rollout, sample, forward-backward, and optimizer step;
   - ``require_training_window`` (23:30-05:30 local) checked at startup and
     throughout every iteration; crossing 05:30 mid-run discards any partial
     uncommitted step, preserves the latest resumable external checkpoint, logs
     a ``window_closed`` event, and exits cleanly with code 0;
   - ``save_weights_external`` ONLY with a strict rolling cap
     (:data:`DEFAULT_MAX_EXTERNAL_CHECKPOINTS`), retiring older checkpoints via
     ``delete_checkpoint_from_tinker_path`` so org storage stays bounded.

2. Multi-street group rollouts against ``poker-lab`` over a PFSP opponent pool
   (``varied``, ``switching``, ``adaptive``, ``self_play`` snapshots) using the
   ``policy.v1`` neuro-symbolic facts + 20-hand sliding-window HUD prompt and
   concise ``<think>...</think>`` CoT + strict JSON action output.

3. Verifiable dense chip-EV rewards combining all-in luck-adjusted hand bb EV,
   exact ``RiverGrader`` + approximate ``TurnGrader`` decision regret, and a
   strict illegal-JSON / illegal-action penalty, normalized within each
   identical-deal group (GRPO) with a per-token KL anchor to the starting
   Stage 2A/2B CoT SFT checkpoint (or free base model when starting from base).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import inspect
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from statistics import fmean, pstdev
from types import SimpleNamespace
from typing import Any, Callable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

import canonical_schema as cs  # noqa: E402
from training_guard import (  # noqa: E402
    DEFAULT_WINDOW_END,
    DEFAULT_WINDOW_START,
    HARD_MAX_USD,
    require_free_tinker_model,
    require_local_endpoint,
    require_training_window,
    require_zero_cost,
)

try:  # pragma: no cover - optional in offline test environments
    import tinker as _tinker
except ImportError:  # pragma: no cover
    _tinker = None

def _default_binary() -> Path:
    root = Path(__file__).resolve().parents[1]
    release = root / "target/release/poker-lab"
    debug = root / "target/debug/poker-lab"
    if release.is_file() and (
        not debug.is_file() or release.stat().st_mtime >= debug.stat().st_mtime
    ):
        return release
    return debug


BASE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
BINARY = _default_binary()

POOL = ("varied", "switching", "adaptive", "self_play")
VARIED_STYLES = ["station", "overfolder", "tight", "aggressive", "loose", "solid"]
SWITCHING_REGIMES = (
    ("station", "overfolder"),
    ("overfolder", "station"),
    ("tight", "aggressive"),
    ("aggressive", "tight"),
)
ALLOWED_SFT_TRAINERS = frozenset({"train_inkling_cot_free", "train_inkling_sft_free"})
POISONED_STEP140_MARKERS = ("e70a1d2c", "/weights/000140", "step140")

DEFAULT_LORA_RANK = 16
DEFAULT_LEARNING_RATE = 1e-5
DEFAULT_KL_COEF = 0.02
DEFAULT_GROUP_SIZE = 4
DEFAULT_HANDS = 20
DEFAULT_SEATS = 2
DEFAULT_SEED = 2_600_001
DEFAULT_MAX_TOKENS = 2048
DEFAULT_TEMPERATURE = 1.0
DEFAULT_MAX_EXTERNAL_CHECKPOINTS = 3
DEFAULT_INVALID_DECISION_ADV_PENALTY = 1.0
DEFAULT_EFFORT = 0.2
DEFAULT_ADV_CLIP = 2.0

POLICY_SCHEMA = cs.SCHEMA_VERSION
LEGACY_POLICY_SCHEMA = "policy.v1"
ACTION_CLASSES = ("fold", "check", "call", "raise_to")
THINK_OPEN = "<" + "think>"
THINK_CLOSE = "<" + "/think>"

SYSTEM_PROMPT = cs.canonical_system_prompt(has_memory=True, has_aids=True)

# Sealed or historical evaluation seed bands that training must never touch.
SEALED_SEED_RANGES: tuple[tuple[int, int], ...] = (
    (21, 40),
    (41, 80),
    (901, 901),
    (225_001, 225_003),
    (1_140_000, 1_140_095),
    (1_210_000, 1_270_399),
    (1_410_000, 1_460_239),
    (3_000_001, 3_000_099),
)

_RANK_CHARS = "23456789TJQKA"
_SUIT_CHARS = "cdhs"
_PLAYER_VIEW_KEYS = (
    "protocol",
    "seat",
    "button",
    "street",
    "hole",
    "board",
    "pot",
    "players",
    "history",
    "legal",
)
_ORACLE_MARKER_RE = re.compile(
    r"(supplied by the experimenter|accurate descriptions of fixed policies"
    r"|\boracle\b|cheat[\s-]*sheet)",
    re.IGNORECASE,
)
_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)
_SINGLE_THINK_RE = re.compile(
    r"^\s*<think>(.*?)</think>\s*(.+?)\s*$",
    re.IGNORECASE | re.DOTALL,
)


# ---------------------------------------------------------------------------
# Seed safety & math primitives
# ---------------------------------------------------------------------------


def is_sealed_seed(seed: int) -> bool:
    """Return True if ``seed`` falls inside any reserved evaluation seed band."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        return True
    return any(lo <= seed <= hi for lo, hi in SEALED_SEED_RANGES)


def draw_deal_seed(rng: random.Random) -> int:
    """Draw a positive 63-bit session seed strictly outside sealed seed bands."""
    while True:
        candidate = rng.getrandbits(63)
        if candidate > 0 and not is_sealed_seed(candidate):
            return candidate


def default_invalid_penalty(seats: int = DEFAULT_SEATS) -> float:
    """Strict illegal penalty exceeding the full 100bb-per-seat hand swing."""
    if isinstance(seats, bool) or not isinstance(seats, int) or not 2 <= seats <= 6:
        raise ValueError(f"seats must be an integer in 2..6, got {seats!r}")
    return float(100 * seats + 1)


@dataclass
class Decision:
    text: str
    prompt: list[int]
    tokens: list[int]
    logprobs: list[float]
    reference: list[float]
    valid: bool = True
    cot: str = ""
    street: str = ""
    regret_bb: float | None = None


@dataclass
class Hand:
    decisions: list[Decision] = field(default_factory=list)
    adjusted_bb: float = 0.0
    river_regret: float = 0.0
    turn_regret: float = 0.0
    invalid: int = 0
    seats: int = DEFAULT_SEATS

    def early_street_ev_bb(self) -> float:
        """Counterfactual hand EV before late-street (turn/river) regret.

        Since ``adjusted_bb`` already reflects chip loss from turn and river
        errors, adding back ``river_regret + turn_regret`` recovers the
        uncontaminated preflop/flop EV with zero double-counting.
        """
        return self.adjusted_bb + self.river_regret + self.turn_regret

    def reward(self, invalid_penalty: float | None = None) -> float:
        """Non-double-counted hand summary reward in big blinds.

        ``adjusted_bb`` already includes realized turn/river loss; when
        exact/approximate regret is non-zero, the hand-level diagnostic uses
        pure negative regret (or ``adjusted_bb`` when ungraded) minus the
        invalid-action penalty, never subtracting regret on top of ``adjusted_bb``.
        Per-decision GRPO training uses :func:`group_decision_datums` for
        exact street-level credit assignment.
        """
        penalty = (
            default_invalid_penalty(self.seats)
            if invalid_penalty is None
            else float(invalid_penalty)
        )
        values = (self.adjusted_bb, self.river_regret, self.turn_regret, penalty)
        if (
            not all(map(math.isfinite, values))
            or min(self.river_regret, self.turn_regret) < 0.0
            or penalty <= 0.0
            or isinstance(self.invalid, bool)
            or self.invalid < 0
        ):
            raise ValueError("Invalid referee reward inputs")
        total_regret = self.river_regret + self.turn_regret
        base = -total_regret if total_regret > 0.0 else self.adjusted_bb
        return base - penalty * self.invalid


def group_decision_datums(
    peers: Sequence[Hand],
    kl: float,
    *,
    invalid_adv_penalty: float = DEFAULT_INVALID_DECISION_ADV_PENALTY,
    adv_clip: float | None = DEFAULT_ADV_CLIP,
    target_max_tokens: int | None = None,
) -> tuple[list[dict[str, list[int] | list[float]]], list[float]]:
    """Street-level credit assignment across identical-deal GRPO peers.

    Eliminates both reward double-counting and multi-street credit conflation:
    1. Graded turn/river decisions (``decision.regret_bb is not None``) are
       scored purely by ``-decision.regret_bb`` (exact counterfactual EV loss).
    2. Ungraded early-street decisions (preflop/flop or self-play) are scored
       by ``hand.early_street_ev_bb() = adjusted_bb + river_regret + turn_regret``
       so late-street blunders never corrupt early-street gradients.
    3. Invalid decisions receive ``-invalid_adv_penalty`` in isolation without
       poisoning valid decisions made on earlier streets of the same hand.
    """
    hand_rewards = [h.reward() for h in peers]
    early_rewards = [h.early_street_ev_bb() for h in peers]
    early_advs = advantages(early_rewards)

    graded_refs: list[tuple[int, int, float]] = []
    for p_idx, hand in enumerate(peers):
        for d_idx, dec in enumerate(hand.decisions):
            if dec.valid and dec.regret_bb is not None:
                graded_refs.append((p_idx, d_idx, -float(dec.regret_bb)))
    graded_adv_map: dict[tuple[int, int], float] = {}
    if graded_refs:
        g_vals = [val for _, _, val in graded_refs]
        g_advs = advantages(g_vals)
        if all(a == 0.0 for a in g_advs) and any(v < 0.0 for v in g_vals):
            g_advs = [max(-1.0, v / 10.0) for v in g_vals]
        for (p_idx, d_idx, _), g_adv in zip(graded_refs, g_advs):
            graded_adv_map[(p_idx, d_idx)] = g_adv

    payloads: list[dict[str, list[int] | list[float]]] = []
    for p_idx, hand in enumerate(peers):
        for d_idx, dec in enumerate(hand.decisions):
            if not dec.valid:
                eff_adv = -float(invalid_adv_penalty)
            elif (p_idx, d_idx) in graded_adv_map:
                eff_adv = graded_adv_map[(p_idx, d_idx)]
            else:
                eff_adv = early_advs[p_idx]
            if (
                dec.valid
                and target_max_tokens is not None
                and target_max_tokens > 0
                and len(dec.tokens) > target_max_tokens
            ):
                eff_adv -= 0.25
            if adv_clip is not None and adv_clip > 0.0:
                eff_adv = max(-float(adv_clip), min(float(adv_clip), eff_adv))
            payloads.append(
                datum(dec, eff_adv, kl, invalid_adv_penalty=invalid_adv_penalty)
            )
    return payloads, hand_rewards


def advantages(rewards: Sequence[float]) -> list[float]:
    """Group-relative advantage normalization (GRPO) across identical-deal peers."""
    if not rewards:
        raise ValueError("Cannot normalize an empty reward group")
    clean = [float(r) for r in rewards]
    if not all(math.isfinite(r) for r in clean):
        raise ValueError("Non-finite reward in GRPO group")
    mean = fmean(clean)
    sd = pstdev(clean)
    if sd <= 1e-12:
        return [0.0 for _ in clean]
    return [(r - mean) / sd for r in clean]


def pfsp(
    pool_stats: dict[str, Sequence[float]],
    rng: random.Random,
    candidates: Sequence[str] = POOL,
    *,
    floor: float = 0.05,
    exponent: float = 2.0,
) -> str:
    """Prioritized Fictitious Self-Play (PFSP) sampler with Beta(1, 1) prior."""
    if not candidates:
        raise ValueError("PFSP candidate pool must be non-empty")
    weights: list[float] = []
    for candidate in candidates:
        wins, games = pool_stats.get(candidate, (0.0, 0.0))
        if games < 0 or wins < 0 or wins > games:
            raise ValueError(f"Invalid PFSP stats for {candidate!r}: {(wins, games)!r}")
        win_rate = (wins + 1.0) / (games + 2.0)
        weights.append(floor + (1.0 - win_rate) ** exponent)
    return rng.choices(list(candidates), weights=weights, k=1)[0]


def datum(
    decision: Decision,
    advantage: float,
    kl: float,
    *,
    invalid_adv_penalty: float = DEFAULT_INVALID_DECISION_ADV_PENALTY,
) -> dict[str, list[int] | list[float]]:
    """Build one shifted token sequence payload for Tinker ``importance_sampling``."""
    p, t = decision.prompt, decision.tokens
    old, ref = decision.logprobs, decision.reference
    if not p or not t or len(t) != len(old) or len(t) != len(ref):
        raise ValueError("Unaligned action tokens/logprobs")
    if not (math.isfinite(advantage) and math.isfinite(kl) and kl >= 0.0):
        raise ValueError("Invalid advantage or KL coefficient")
    if not all(math.isfinite(v) and v <= 0.0 for v in (*old, *ref)):
        raise ValueError("Invalid action logprob")
    eff_adv = float(advantage)
    if not decision.valid and eff_adv > -invalid_adv_penalty:
        # Ensure illegal JSON / illegal moves still receive negative gradient
        # even when every rollout in a group failed identically (pstdev == 0).
        eff_adv = -float(invalid_adv_penalty)
    pad = [0.0] * (len(p) - 1)
    token_adv = [eff_adv - kl * (lp - ref_lp) for lp, ref_lp in zip(old, ref)]
    return {
        "tokens": (p + t)[:-1],
        "target_tokens": (p + t)[1:],
        "logprobs": pad + list(old),
        "advantages": pad + token_adv,
    }


# ---------------------------------------------------------------------------
# policy.v1 prompt rendering & strict CoT + JSON action parsing
# ---------------------------------------------------------------------------


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON keys")
    return result


def _empty_hud_summary() -> dict[str, Any]:
    return {
        "stats": {"dealt": 0},
        "hud": {},
        "river_bet_rate": None,
        "fold_to_river_bet_rate": None,
    }


def _opponent_hud_payload(view: dict[str, Any]) -> dict[str, Any]:
    """Extract per-opponent sliding-window (recent_20) + session HUD counts."""
    hero_seat = view.get("seat")
    num_seats = len(view.get("players", ()))
    raw_hud = view.get("hud_stats")
    out: dict[str, Any] = {}
    if isinstance(raw_hud, list) and raw_hud:
        for seat, entry in enumerate(raw_hud):
            if seat == hero_seat or not isinstance(entry, dict):
                continue
            recent_key = next(
                (k for k in entry if isinstance(k, str) and k.startswith("recent_")),
                None,
            )
            window = (
                int(recent_key.split("_", 1)[1])
                if recent_key and recent_key.split("_", 1)[1].isdigit()
                else 20
            )
            seat_hud: dict[str, Any] = {"window": window}
            if recent_key is not None:
                seat_hud[recent_key] = entry[recent_key]
            if "session_total" in entry:
                seat_hud["session_total"] = entry["session_total"]
            out[f"seat_{seat}"] = seat_hud
        return out

    completed = view.get("completed_hand_stats")
    if isinstance(completed, list) and completed:
        for seat, stats in enumerate(completed):
            if seat != hero_seat and isinstance(stats, dict):
                out[f"seat_{seat}"] = {
                    "window": 20,
                    "recent_20": {"stats": stats},
                    "session_total": {"stats": stats},
                }
        return out
    if isinstance(completed, dict) and completed:
        for key, stats in completed.items():
            if str(key) != str(hero_seat) and isinstance(stats, dict):
                out[f"seat_{key}"] = {
                    "window": 20,
                    "recent_20": {"stats": stats},
                    "session_total": {"stats": stats},
                }
        return out

    # Hand 0 (before any hand completes): emit consistent zero-hand HUD structure.
    for seat in range(num_seats):
        if seat != hero_seat:
            out[f"seat_{seat}"] = {
                "window": 20,
                "recent_20": _empty_hud_summary(),
                "session_total": _empty_hud_summary(),
            }
    return out


def render_canonical_prompt(view: dict[str, Any]) -> str:
    """Render a poker-lab PlayerView (+ decision_aids + recent_20 HUD) in canonical Rust schema.

    Strips oracle-marked notebooks so RL never leaks privileged opponent descriptions.
    """
    obs = dict(view)
    notes = obs.get("private_notebook")
    if isinstance(notes, str) and _ORACLE_MARKER_RE.search(notes):
        obs.pop("private_notebook", None)
    return cs.serialize_observation(obs)


def render_policy_v1_prompt(view: dict[str, Any]) -> str:
    """Legacy policy.v1 JSON renderer (retained for backwards-compatible unit tests)."""
    legal = view.get("legal") if isinstance(view.get("legal"), dict) else {}
    call_val = legal.get("call")
    to_call = int(call_val) if isinstance(call_val, int) and not isinstance(call_val, bool) else 0
    pot = int(view.get("pot", 0))
    street = str(view.get("street", "preflop")).lower()

    game_state: dict[str, Any] = {
        "protocol": view.get("protocol", 2),
        "seat": view.get("seat", 0),
        "seats": len(view.get("players", ())) or DEFAULT_SEATS,
        "button": view.get("button", 0),
        "street": street,
        "hero_cards": list(view.get("hole", ())),
        "board": list(view.get("board", ())),
        "pot": pot,
        "to_call": to_call,
        "players": view.get("players", []),
        "history": view.get("history", []),
        "legal": legal,
    }
    if "bet_sizes" in view:
        game_state["bet_sizes"] = view["bet_sizes"]

    aids = view.get("decision_aids")
    facts: dict[str, Any] = dict(aids) if isinstance(aids, dict) else {}
    if "made_hand" in facts and "hand_category" not in facts:
        facts["hand_category"] = facts["made_hand"]
    odds = (to_call / (pot + to_call)) if to_call > 0 and (pot + to_call) > 0 else None
    facts.setdefault("pot", pot)
    facts.setdefault("to_call", to_call)
    facts.setdefault("pot_odds", round(odds, 4) if odds is not None else None)
    facts.setdefault(
        "breakeven_equity_pct", round(odds * 100.0, 2) if odds is not None else 0.0
    )

    payload: dict[str, Any] = {
        "schema": LEGACY_POLICY_SCHEMA,
        "game_state": game_state,
        "facts": facts,
        "hud": _opponent_hud_payload(view),
    }
    notes = view.get("private_notebook")
    if isinstance(notes, str) and notes.strip() and not _ORACLE_MARKER_RE.search(notes):
        payload["observations"] = [
            line.strip()[:200] for line in notes.splitlines() if line.strip()
        ][:8]
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def parse_cot_and_action(
    text: str, legal: dict[str, Any]
) -> tuple[str, dict[str, Any] | None]:
    """Extract concise CoT and validate the strict final JSON action against ``legal``."""
    if not isinstance(text, str) or not text.strip():
        return "", None
    if "```" in text:
        return "", None

    tags = _THINK_TAG_RE.findall(text)
    if tags:
        # Must be an exact single <think>...</think> block followed by one JSON line.
        if [t.lower() for t in tags] != [THINK_OPEN, THINK_CLOSE]:
            return "", None
        match = _SINGLE_THINK_RE.match(text)
        if not match:
            return "", None
        cot = match.group(1).strip()
        json_candidate = match.group(2).strip()
        if "\n" in json_candidate or "\r" in json_candidate:
            return cot, None
    else:
        lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
        if not lines:
            return "", None
        cot = "\n".join(lines[:-1]).strip()
        json_candidate = lines[-1]

    if not (json_candidate.startswith("{") and json_candidate.endswith("}")):
        return cot, None
    try:
        obj = json.loads(json_candidate, object_pairs_hook=_unique_json_object)
    except ValueError:
        return cot, None
    if not isinstance(obj, dict) or obj.keys() != {"action", "amount"}:
        return cot, None

    name, amount = obj["action"], obj["amount"]
    if name not in ACTION_CLASSES:
        return cot, None
    if name == "raise_to":
        if type(amount) is not int:  # rejects bool, float, None
            return cot, None
        lo, hi = legal.get("min_raise_to"), legal.get("max_raise_to")
        short = legal.get("short_all_in_to")
        if amount == short or (lo is not None and hi is not None and lo <= amount <= hi):
            return cot, {"action": "raise_to", "amount": amount}
        return cot, None

    if amount is not None:
        return cot, None
    if name in ("check", "fold") and bool(legal.get(name)):
        return cot, {"action": name, "amount": None}
    if name == "call" and legal.get("call") is not None:
        return cot, {"action": "call", "amount": None}
    return cot, None


def action(text: str, legal: dict[str, Any]) -> dict[str, Any] | None:
    """Return the validated ``policy.v1`` action dict, or ``None`` for Rust fallback."""
    _, parsed = parse_cot_and_action(text, legal)
    return parsed


# ---------------------------------------------------------------------------
# Rust poker-lab multi-street rollout & RiverGrader/TurnGrader bridge
# ---------------------------------------------------------------------------


def hand_number(view: dict[str, Any]) -> int:
    stats = view.get("completed_hand_stats")
    seat = view.get("seat", 0)
    if isinstance(stats, dict) and str(seat) in stats:
        return int(stats[str(seat)]["dealt"])
    if isinstance(stats, list) and 0 <= seat < len(stats):
        return int(stats[seat]["dealt"])
    return 0


def _card_to_u8(token: Any) -> int:
    if isinstance(token, int) and not isinstance(token, bool):
        if 0 <= token < 52:
            return token
        raise ValueError(f"Card index out of range: {token}")
    if not isinstance(token, str) or len(token) != 2:
        raise ValueError(f"Invalid card token: {token!r}")
    rank = _RANK_CHARS.index(token[0])
    suit = _SUIT_CHARS.index(token[1])
    return suit * 13 + rank


def _to_engine_player_view(view: dict[str, Any]) -> dict[str, Any]:
    """Convert OpenRouter's string-card observation back into Rust ``PlayerView``."""
    raw = {k: view[k] for k in _PLAYER_VIEW_KEYS}
    raw["hole"] = [_card_to_u8(c) for c in view["hole"]]
    raw["board"] = [_card_to_u8(c) for c in view["board"]]
    history = []
    for event in view["history"]:
        ev = dict(event)
        if "cards" in ev and isinstance(ev["cards"], list):
            ev["cards"] = [_card_to_u8(c) for c in ev["cards"]]
        history.append(ev)
    raw["history"] = history
    return raw


class _ParticipantBot:
    """Drives one exact Rust ``Style`` policy via ``poker-lab participant``."""

    def __init__(self, binary: Path, seat: int, style: str, session: str = "grpo"):
        self.seat = seat
        self.style = style
        self.session = session
        self.req_id = 0
        self.hand = 0
        self._stderr_log = tempfile.TemporaryFile(mode="w+")
        self.proc = subprocess.Popen(
            [str(binary), "participant"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            # Temp file, not PIPE: an undrained stderr pipe can fill and deadlock long sessions.
            stderr=self._stderr_log,
            text=True,
        )
        reply = self._rpc(None, {"kind": "init", "body": {"policy": {"kind": style}}})
        if reply.get("outcome", {}).get("kind") != "ready":
            self.close()
            raise RuntimeError(f"Failed to init participant {style}: {reply}")

    def _rpc(self, hand: int | None, message: dict[str, Any]) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.req_id += 1
        frame = {
            "identity": {
                "version": 2,
                "id": self.req_id,
                "session": self.session,
                "seat": self.seat,
                "hand": hand,
            },
            "message": message,
        }
        self.proc.stdin.write(json.dumps(frame, separators=(",", ":")) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            self._stderr_log.seek(0)
            err = self._stderr_log.read()
            raise RuntimeError(f"Participant worker exited unexpectedly: {err}")
        return json.loads(line)

    def decide(self, view: dict[str, Any], hand_index: int) -> dict[str, Any]:
        target_hand = hand_index + 1
        while self.hand < target_hand:
            ack = self._rpc(self.hand + 1, {"kind": "start_hand"})
            if ack.get("outcome", {}).get("kind") != "ack":
                raise RuntimeError(f"Participant start_hand failed: {ack}")
            self.hand += 1
        reply = self._rpc(
            target_hand,
            {
                "kind": "decide",
                "body": {"view": _to_engine_player_view(view), "allowance": 0},
            },
        )
        outcome = reply.get("outcome", {})
        if outcome.get("kind") != "action":
            raise RuntimeError(f"Participant decide failed: {reply}")
        act = outcome["body"]["action"]
        return {"action": act["type"], "amount": act.get("amount")}

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                try:
                    self._rpc(None, {"kind": "shutdown"})
                    self.proc.wait(timeout=3)
                except Exception:
                    self.proc.kill()
                    self.proc.wait()
        finally:
            for handle in (self.proc.stdin, self.proc.stdout, self._stderr_log):
                try:
                    handle.close()
                except Exception:
                    pass


def switching_regime(seed: int) -> tuple[str, str]:
    """Deterministic mid-session switching pair for ``seed``."""
    return SWITCHING_REGIMES[seed % len(SWITCHING_REGIMES)]


def _seat0_reached_turn_or_river(record_line: str) -> bool:
    """True iff seat 0 made at least one decision on the turn or river."""
    rec = json.loads(record_line)
    board_cards = 0
    for ev in rec.get("events", ()):
        kind = ev.get("event")
        if kind == "board":
            board_cards = len(ev.get("cards", ()))
        elif kind == "act" and ev.get("seat") == 0 and board_cards >= 4:
            return True
    return False


def _analyze_lines(
    binary: Path,
    grade_dir: Path,
    lines: Sequence[str],
    graded: bool,
) -> tuple[float, float, float]:
    """Return ``(total_adjusted_bb, total_river_regret_bb, total_turn_regret_bb)`` for hero."""
    (grade_dir / "evaluator.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    flag = "--turn" if graded else "--no-grades"
    report = json.loads(
        subprocess.check_output([str(binary), "analyze", str(grade_dir), "--json", flag])
    )
    if report["river_grade_errors"]:
        raise RuntimeError(str(report["river_grade_errors"]))
    row = next(r for r in report["style"] if r["label"] == "hero")
    n = len(lines)
    return tuple(
        (row[key] or 0.0) * n / 100.0
        for key in ("adjusted_bb_per_100", "river_cost_bb_per_100", "turn_cost_bb_per_100")
    )  # type: ignore[return-value]


def rust_rollout(
    policy: Callable[[str, int, bool], Decision],
    opponent: str,
    seed: int,
    hands: int,
    rng: random.Random,
    guard: Callable[[], None],
    *,
    opponent_policy: Callable[[str, int, bool], Decision] | None = None,
    seats: int = DEFAULT_SEATS,
    binary: Path = BINARY,
) -> list[Hand]:
    """Run one multi-street ``poker-lab`` trajectory and compute per-hand referee rewards."""
    if is_sealed_seed(seed):
        raise ValueError(f"Refusing rollout on sealed evaluation seed {seed}")
    if isinstance(seats, bool) or not isinstance(seats, int) or not 2 <= seats <= 6:
        raise ValueError(f"seats must be in 2..6, got {seats!r}")
    if opponent not in POOL:
        raise ValueError(f"Unknown opponent {opponent!r}; expected one of {POOL}")

    trajectory = [Hand(seats=seats) for _ in range(hands)]
    errors: list[BaseException] = []
    switch_at = max(1, hands // 2)
    pre_style, post_style = switching_regime(seed)
    opp_sampler = opponent_policy or policy
    workers: dict[tuple[int, str], _ParticipantBot] = {}

    def worker_for(seat: int, style: str) -> _ParticipantBot:
        key = (seat, style)
        if key not in workers:
            workers[key] = _ParticipantBot(binary, seat, style)
        return workers[key]

    def reply(body: dict[str, Any]) -> dict[str, Any] | None:
        guard()
        view = json.loads(body["messages"][1]["content"])
        idx = hand_number(view)
        seat = int(view["seat"])
        legal = view["legal"]
        if seat != 0 and opponent == "switching":
            if seat == 1:
                style = pre_style if idx < switch_at else post_style
            else:
                style = VARIED_STYLES[(seed + seat) % len(VARIED_STYLES)]
            return worker_for(seat, style).decide(view, idx)

        prompt_json = render_canonical_prompt(view)
        is_hero = seat == 0
        active_policy = policy if is_hero else opp_sampler
        dec = active_policy(prompt_json, rng.randrange(2**31), is_hero)
        cot, chosen = parse_cot_and_action(dec.text, legal)
        dec.cot = cot
        dec.valid = chosen is not None
        dec.street = str(view.get("street", "")).lower()
        if is_hero:
            trajectory[idx].decisions.append(dec)
            trajectory[idx].invalid += int(chosen is None)
        return chosen  # None triggers poker-lab's own legal fallback and error record

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            try:
                if errors:
                    self.send_error(503)
                    return
                length = int(self.headers["Content-Length"])
                chosen = reply(json.loads(self.rfile.read(length)))
                response = {
                    "choices": [
                        {
                            "message": {"content": json.dumps(chosen)},
                            "finish_reason": "stop",
                        }
                    ]
                }
                payload = json.dumps(response).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except BaseException as exc:  # noqa: BLE001 - surface WindowClosed/guards cleanly
                errors.append(exc)
                try:
                    self.send_error(503)
                except OSError:
                    pass

    try:
        with tempfile.TemporaryDirectory() as tmp, HTTPServer(("127.0.0.1", 0), Handler) as server:
            loopback_url = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
            require_local_endpoint(loopback_url)
            path = Path(tmp)
            cfg: dict[str, Any] = {
                "model": "hero",
                "seats": seats,
                "model_seat": 0,
                "hands": hands,
                "seed": seed,
                "reset_stacks": True,
                "opponents": "mixed",
                "memory": "stats",
                "scaffold": "features",
                "size_menu": True,
                "local_port": server.server_port,
                "max_attempts": 1,
                "max_consecutive_failures": 0,
                "spend_limit_usd": HARD_MAX_USD,
                "max_requests": hands * seats * 64,
                "timeout_ms": 240_000,
            }
            if opponent == "varied":
                cfg.update(
                    opponent_field=list(VARIED_STYLES),
                    opponent_variation={
                        "random_field": True,
                        "personalities": True,
                        "mixing": 0.1,
                    },
                )
            elif opponent == "adaptive":
                field_styles = (
                    ["adaptive"]
                    if seats == 2
                    else ["adaptive", "solid", "station", "overfolder", "tight"][: seats - 1]
                )
                cfg.update(opponent_field=field_styles)
            elif opponent in ("switching", "self_play"):
                cfg.update(
                    all_models=True,
                    models=["hero"] + [f"opponent_{s}" for s in range(1, seats)],
                )

            config_path = path / "config.json"
            config_path.write_text(json.dumps(cfg), encoding="utf-8")
            log_dir = path / "run"
            thread = threading.Thread(
                target=server.serve_forever, kwargs={"poll_interval": 0.02}
            )
            thread.start()
            try:
                proc = subprocess.run(
                    [str(binary), "openrouter", str(config_path), str(log_dir)],
                    capture_output=True,
                    text=True,
                )
            finally:
                server.shutdown()
                thread.join()

            if errors:
                raise errors[0]
            if proc.returncode != 0:
                raise RuntimeError(
                    f"poker-lab openrouter failed ({proc.returncode}): {proc.stderr.strip()}"
                )

            records = (log_dir / "evaluator.jsonl").read_text(encoding="utf-8").splitlines()
            if len(records) != hands:
                raise RuntimeError(f"Incomplete Rust rollout ({len(records)} != {hands})")

            grade_dir = path / "grade"
            grade_dir.mkdir()
            raw_manifest = json.loads((log_dir / "manifest.json").read_text(encoding="utf-8"))
            (grade_dir / "manifest.json").write_text(
                json.dumps(raw_manifest), encoding="utf-8"
            )

            if opponent == "adaptive":
                prev_river, prev_turn = 0.0, 0.0
                for i, hand in enumerate(trajectory):
                    adj, _, _ = _analyze_lines(binary, grade_dir, [records[i]], graded=False)
                    if _seat0_reached_turn_or_river(records[i]):
                        _, cum_river, cum_turn = _analyze_lines(
                            binary, grade_dir, records[: i + 1], graded=True
                        )
                        river = max(0.0, cum_river - prev_river)
                        turn = max(0.0, cum_turn - prev_turn)
                        prev_river, prev_turn = cum_river, cum_turn
                    else:
                        river, turn = 0.0, 0.0
                    hand.adjusted_bb, hand.river_regret, hand.turn_regret = adj, river, turn
            elif opponent == "switching":
                for i, hand in enumerate(trajectory):
                    style = pre_style if i < switch_at else post_style
                    extra = [
                        VARIED_STYLES[(seed + s) % len(VARIED_STYLES)]
                        for s in range(2, seats)
                    ]
                    seg_cfg = dict(raw_manifest["config"])
                    seg_cfg["all_models"] = False
                    seg_cfg["models"] = []
                    seg_cfg["opponents"] = "mixed"
                    seg_cfg["opponent_field"] = [style, *extra]
                    (grade_dir / "manifest.json").write_text(
                        json.dumps({**raw_manifest, "config": seg_cfg}),
                        encoding="utf-8",
                    )
                    graded = _seat0_reached_turn_or_river(records[i])
                    adj, river, turn = _analyze_lines(
                        binary, grade_dir, [records[i]], graded=graded
                    )
                    hand.adjusted_bb = adj
                    hand.river_regret = max(0.0, river)
                    hand.turn_regret = max(0.0, turn)
            else:
                graded_mode = opponent == "varied"
                for i, hand in enumerate(trajectory):
                    graded = graded_mode and _seat0_reached_turn_or_river(records[i])
                    adj, river, turn = _analyze_lines(
                        binary, grade_dir, [records[i]], graded=graded
                    )
                    hand.adjusted_bb = adj
                    hand.river_regret = max(0.0, river)
                    hand.turn_regret = max(0.0, turn)

            for i, hand in enumerate(trajectory):
                seat0 = [d for d in json.loads(records[i])["decisions"] if d["seat"] == 0]
                if (
                    len(seat0) != len(hand.decisions)
                    or sum(d["error"] is not None for d in seat0) != hand.invalid
                ):
                    raise RuntimeError("Policy trace disagrees with Rust decisions")
                # Assign street-level regret directly to turn/river decisions so
                # group_decision_datums routes counterfactual regret without double-counting.
                turn_decs = [d for d in hand.decisions if d.street == "turn" and d.valid]
                river_decs = [d for d in hand.decisions if d.street == "river" and d.valid]
                if opponent != "self_play":
                    for d in turn_decs:
                        d.regret_bb = hand.turn_regret / len(turn_decs)
                    for d in river_decs:
                        d.regret_bb = hand.river_regret / len(river_decs)
    finally:
        for bot in workers.values():
            bot.close()

    return trajectory


# ---------------------------------------------------------------------------
# Tinker free-tier backend adapter
# ---------------------------------------------------------------------------


def _resolved(value: Any) -> Any:
    return value.result() if hasattr(value, "result") else value


def _model_name_from_info(info: Any) -> str | None:
    model_data = getattr(info, "model_data", None)
    nested = getattr(getattr(model_data, "model", None), "name", None)
    return nested or getattr(model_data, "model_name", None)


class TinkerBackend:
    """Lazy Tinker adapter strictly pinned to ``BASE_MODEL`` and ``save_weights_external``."""

    def __init__(
        self,
        model: str,
        *,
        service: Any = None,
        sdk: Any = None,
        renderer_factory: Callable[[str, Any], Any] | None = None,
        tokenizer_factory: Callable[[str], Any] | None = None,
        lora_rank: int = DEFAULT_LORA_RANK,
        learning_rate: float = DEFAULT_LEARNING_RATE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        effort: float = DEFAULT_EFFORT,
        reask_on_truncation: bool = False,
    ):
        require_free_tinker_model(model)
        if model != BASE_MODEL:
            raise ValueError("Only the canonical free Inkling-2-Mini model is supported")
        self.model = model
        self.sdk = sdk if sdk is not None else _tinker
        if service is None:
            if self.sdk is None:
                raise RuntimeError("tinker SDK is not installed; live training unavailable")
            service = self.sdk.ServiceClient()
        self.service = service
        self._renderer_factory = renderer_factory
        self._tokenizer_factory = tokenizer_factory
        self.lora_rank = lora_rank
        self.learning_rate = learning_rate
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.effort = float(effort)
        self.reask_on_truncation = bool(reask_on_truncation)
        self.client: Any = None
        self.reference: Any = None
        self.tokenizer: Any = None
        self.renderer: Any = None
        self.header: list[int] = []
        self.answer_header: list[int] = []
        self.stops: list[int] = []
        self._snapshot_samplers: dict[str, Any] = {}

    def _tensor_data(self, values: list[int] | list[float], dtype: str) -> Any:
        if self.sdk is not None and hasattr(self.sdk, "TensorData"):
            td = self.sdk.TensorData
            try:
                return td(data=list(values), dtype=dtype, shape=[len(values)])
            except TypeError:
                if hasattr(td, "from_list"):
                    return td.from_list(list(values))
        return list(values)

    def _model_input(self, token_ids: list[int]) -> Any:
        if self.sdk is not None and hasattr(self.sdk, "ModelInput"):
            return self.sdk.ModelInput.from_ints(list(token_ids))
        return SimpleNamespace(tokens=list(token_ids), length=len(token_ids))

    def open(
        self,
        load_path: str | None,
        guard: Callable[[], None],
        *,
        anchor_path: str | None = None,
    ) -> None:
        guard()
        if load_path and hasattr(self.service, "create_training_client_from_state"):
            self.client = _resolved(
                self.service.create_training_client_from_state(
                    load_path, base_model=self.model
                )
            )
        else:
            self.client = _resolved(
                self.service.create_lora_training_client(
                    base_model=self.model, rank=self.lora_rank
                )
            )
            if load_path:
                guard()
                _resolved(self.client.load_state(load_path))

        info = self.client.get_info()
        actual_model = _model_name_from_info(info)
        if actual_model != self.model or info.lora_rank != self.lora_rank:
            raise RuntimeError(
                f"Expected free Inkling rank-{self.lora_rank} training client, "
                f"got model={actual_model!r} rank={getattr(info, 'lora_rank', None)!r}"
            )

        guard()
        # Anchor KL regularization to the starting Stage 2A/2B CoT SFT checkpoint
        # when provided, or to the canonical free base model when starting fresh.
        if anchor_path and anchor_path == load_path:
            # SDK 0.39.2: ``save_weights_external`` paths are HF-format exports and
            # are not guaranteed loadable by ``create_sampling_client(model_path=)``.
            # The just-loaded training client already holds exactly the anchor
            # weights, so snapshot those into a sampler instead.
            self.reference = _resolved(self.client.save_weights_and_get_sampling_client())
        elif anchor_path:
            self.reference = self._sampler_from_path(anchor_path, guard)
        else:
            self.reference = _resolved(
                self.service.create_sampling_client(base_model=self.model)
            )

        # SDK 0.39.2: TrainingClient.get_tokenizer() raises for thinkingmachines/*
        # models; the TML adapter must come from tinker_cookbook.tokenizer_utils.
        if self._tokenizer_factory is not None:
            self.tokenizer = self._tokenizer_factory(self.model)
        else:  # pragma: no cover - live tinker_cookbook import
            from tinker_cookbook import tokenizer_utils

            self.tokenizer = tokenizer_utils.get_tokenizer(self.model)
        if self._renderer_factory is not None:
            self.renderer = self._renderer_factory("tml_v0", self.tokenizer)
        else:  # pragma: no cover - live tinker_cookbook import
            from tinker_cookbook import renderers

            self.renderer = renderers.get_renderer("tml_v0", self.tokenizer)

        self._native_thinking = (
            "effort" in inspect.signature(self.renderer.build_generation_prompt).parameters
            and hasattr(self.renderer, "parse_response")
        )
        if self._native_thinking:
            self.header = []
            self.stops = list(self.renderer.get_stop_sequences())
            try:
                u = [{"role": "user", "content": "hello"}]
                ex = u + [{"role": "assistant", "content": "hello"}]
                full = self.renderer.build_supervised_examples(ex)[0][0].to_ints()
                off = self.renderer.build_generation_prompt(u).length
                hdr = list(full[off : off + 2])
                if self.tokenizer.decode(hdr) == "<|message_model|><|content_text|>":
                    self.answer_header = hdr
            except Exception:
                self.answer_header = []
        else:
            user = [{"role": "user", "content": "hello"}]
            example = user + [{"role": "assistant", "content": "hello"}]
            full = self.renderer.build_supervised_examples(example)[0][0].to_ints()
            offset = self.renderer.build_generation_prompt(user).length
            self.header = list(full[offset : offset + 2])
            if self.tokenizer.decode(self.header) != "<|message_model|><|content_text|>":
                raise RuntimeError("Unexpected Inkling answer header")
            end = next(
                t for t in reversed(full) if self.tokenizer.decode([t]) == "<|end_message|>"
            )
            self.stops = list(dict.fromkeys([end, *self.renderer.get_stop_sequences()]))

    def _make_sampler_fn(
        self, sampler: Any, guard: Callable[[], None]
    ) -> Callable[[str, int, bool], Decision]:
        def sample(user_content: str, seed: int, compute_ref: bool) -> Decision:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ]
            if self._native_thinking:
                prompt = self.renderer.build_generation_prompt(
                    messages, effort=self.effort
                ).to_ints()
            else:
                prompt = self.renderer.build_generation_prompt(messages).to_ints() + self.header
            if self.sdk is not None and hasattr(self.sdk, "SamplingParams"):
                params = self.sdk.SamplingParams(
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    seed=seed,
                    stop=self.stops,
                )
            else:
                params = {
                    "max_tokens": self.max_tokens,
                    "temperature": self.temperature,
                    "seed": seed,
                    "stop": list(self.stops),
                }
            guard()
            seq = _resolved(
                sampler.sample(
                    prompt=self._model_input(prompt),
                    num_samples=1,
                    sampling_params=params,
                )
            ).sequences[0]
            tokens = list(seq.tokens)
            visible = tokens[:-1] if tokens and tokens[-1] in self.stops else tokens
            ref: list[float] = []
            if compute_ref:
                guard()
                probs = _resolved(
                    self.reference.compute_logprobs(self._model_input(prompt + tokens))
                )
                ref = [float(x) for x in probs[len(prompt) :]]
            if seq.stop_reason != "stop":
                if self.reask_on_truncation and not compute_ref and self.answer_header:
                    reask_msgs = messages + [
                        {
                            "role": "user",
                            "content": 'Do not think. Output ONLY the single legal JSON action object {"action":...,"amount":...} right now.',
                        }
                    ]
                    reask_prompt = (
                        self.renderer.build_generation_prompt(reask_msgs, effort=0.0).to_ints()
                        + self.answer_header
                    )
                    if self.sdk is not None and hasattr(self.sdk, "SamplingParams"):
                        rparams = self.sdk.SamplingParams(
                            max_tokens=128,
                            temperature=0.0,
                            seed=seed,
                            stop=self.stops,
                        )
                    else:
                        rparams = {
                            "max_tokens": 128,
                            "temperature": 0.0,
                            "seed": seed,
                            "stop": list(self.stops),
                        }
                    guard()
                    rseq = _resolved(
                        sampler.sample(
                            prompt=self._model_input(reask_prompt),
                            num_samples=1,
                            sampling_params=rparams,
                        )
                    ).sequences[0]
                    rtoks = list(rseq.tokens)
                    rvis = rtoks[:-1] if rtoks and rtoks[-1] in self.stops else rtoks
                    rtext = (
                        self.tokenizer.decode(rvis)
                        .replace("<|end_message|>", "")
                        .replace("<|content_model_end_sampling|>", "")
                        .strip()
                    )
                    return Decision(
                        text=rtext,
                        prompt=list(reask_prompt),
                        tokens=rtoks,
                        logprobs=[float(x) for x in rseq.logprobs],
                        reference=[],
                        valid=True,
                    )
                text = ""
            elif self._native_thinking:
                parsed_msg, _term = self.renderer.parse_response(tokens)
                content = parsed_msg.get("content") if isinstance(parsed_msg, dict) else ""
                if isinstance(content, list):
                    think_parts = [
                        str(p.get("thinking") or "")
                        for p in content
                        if isinstance(p, dict) and p.get("type") == "thinking"
                    ]
                    text_parts = [
                        str(p.get("text") or "")
                        for p in content
                        if isinstance(p, dict) and p.get("type") == "text"
                    ]
                    t_str = "\n".join(p for p in think_parts if p).strip()
                    a_str = "\n".join(p for p in text_parts if p).strip()
                    text = f"<think>{t_str}</think>\n{a_str}" if t_str else a_str
                else:
                    text = str(content or "")
            else:
                text = self.tokenizer.decode(visible)
            return Decision(
                text=text,
                prompt=list(prompt),
                tokens=tokens,
                logprobs=[float(x) for x in seq.logprobs],
                reference=ref,
                valid=seq.stop_reason == "stop",
            )

        return sample

    def _sampler_from_path(self, path: str, guard: Callable[[], None]) -> Any:
        """Sampler for a saved path; external-weights are loaded via a training client."""
        cached = self._snapshot_samplers.get(path)
        if cached is not None:
            return cached
        if "/external_weights/" in path and hasattr(
            self.service, "create_training_client_from_state"
        ):
            guard()
            tmp = _resolved(
                self.service.create_training_client_from_state(path, base_model=self.model)
            )
            info = tmp.get_info()
            if (
                _model_name_from_info(info) != self.model
                or info.lora_rank != self.lora_rank
            ):
                raise RuntimeError(f"Checkpoint {path!r} is not a free rank-{self.lora_rank} Inkling")
            guard()
            sampler = _resolved(tmp.save_weights_and_get_sampling_client())
        else:
            guard()
            sampler = _resolved(self.service.create_sampling_client(model_path=path))
        self._snapshot_samplers[path] = sampler
        return sampler

    def policy(self, guard: Callable[[], None]) -> Callable[[str, int, bool], Decision]:
        guard()
        sampler = _resolved(self.client.save_weights_and_get_sampling_client())
        return self._make_sampler_fn(sampler, guard)

    def snapshot_policy(
        self, snapshot_path: str | None, guard: Callable[[], None]
    ) -> Callable[[str, int, bool], Decision]:
        guard()
        if snapshot_path is None:
            return self._make_sampler_fn(self.reference, guard)
        sampler = self._sampler_from_path(snapshot_path, guard)
        return self._make_sampler_fn(sampler, guard)

    def backward(self, payloads: Sequence[dict[str, Any]]) -> None:
        batch = []
        for p in payloads:
            loss_inputs = {
                "target_tokens": self._tensor_data(p["target_tokens"], "int64"),
                "logprobs": self._tensor_data(p["logprobs"], "float32"),
                "advantages": self._tensor_data(p["advantages"], "float32"),
            }
            if self.sdk is not None and hasattr(self.sdk, "Datum"):
                batch.append(
                    self.sdk.Datum(
                        model_input=self._model_input(p["tokens"]),
                        loss_fn_inputs=loss_inputs,
                    )
                )
            else:
                batch.append(
                    {"model_input": list(p["tokens"]), "loss_fn_inputs": loss_inputs}
                )
        _resolved(self.client.forward_backward(batch, "importance_sampling"))

    def step(self, lr: float | None = None) -> None:
        rate = self.learning_rate if lr is None else float(lr)
        if self.sdk is not None and hasattr(self.sdk, "AdamParams"):
            params = self.sdk.AdamParams(
                learning_rate=rate, beta1=0.9, beta2=0.95, eps=1e-8
            )
        else:
            params = {"learning_rate": rate, "beta1": 0.9, "beta2": 0.95, "eps": 1e-8}
        _resolved(self.client.optim_step(params))

    def save(self, step: int) -> str:
        path = str(_resolved(self.client.save_weights_external(f"grpo-{step:06d}")).path)
        # Cache a sampler of the exact saved weights so self-play snapshots never
        # depend on sampling directly from an external-format checkpoint path.
        self._snapshot_samplers[path] = _resolved(
            self.client.save_weights_and_get_sampling_client()
        )
        return path

    def delete(self, path: str) -> None:
        self._snapshot_samplers.pop(path, None)
        _resolved(
            self.service.create_rest_client().delete_checkpoint_from_tinker_path(path)
        )

    def close(self) -> None:
        if hasattr(self.service, "close"):
            # SDK 0.39.2: ``close(status, detail=None)`` requires a terminal status.
            _resolved(self.service.close("success"))


# ---------------------------------------------------------------------------
# Checkpoint management & Stage 2C GRPO training loop
# ---------------------------------------------------------------------------


class WindowClosed(RuntimeError):
    """Internal signal raised when the local clock exits 23:30-05:30 mid-run."""


def atomic(path: Path, value: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = value if isinstance(value, str) else json.dumps(value, allow_nan=False) + "\n"
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _write_jsonl_atomic(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    atomic(path, "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))


def parent_checkpoint(
    directory: Path | str | None, lora_rank: int = DEFAULT_LORA_RANK
) -> str | None:
    """Validate and resolve a Stage 2A/2B CoT SFT checkpoint on ``BASE_MODEL``."""
    if directory is None:
        return None
    folder = Path(directory)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    lines = [
        json.loads(line)
        for line in (folder / "checkpoints.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not lines:
        raise ValueError(f"No checkpoints found in {folder / 'checkpoints.jsonl'}")
    record = lines[-1]
    manifest_model = manifest.get("base_model")
    record_model = record.get("model")
    require_free_tinker_model(str(manifest_model or ""))
    require_free_tinker_model(str(record_model or ""))
    state_path = record.get("state_path")
    if (
        manifest.get("trainer") not in ALLOWED_SFT_TRAINERS
        or manifest_model != BASE_MODEL
        or manifest.get("lora_rank") != lora_rank
        or record_model != BASE_MODEL
        or not isinstance(state_path, str)
        or not state_path.strip()
    ):
        raise ValueError("Expected a Stage 2A/2B CoT SFT checkpoint on the free base")
    if any(marker in state_path for marker in POISONED_STEP140_MARKERS):
        raise ValueError("Refusing shortcut-poisoned Session 001 Step 140 checkpoint")
    return state_path


def _adapt_service(
    raw: Any,
    base_model: str,
    *,
    lora_rank: int,
    learning_rate: float,
    max_tokens: int,
    temperature: float,
) -> Any:
    """Accept either a high-level backend mock or a raw ``tinker.ServiceClient``."""
    if hasattr(raw, "open") and hasattr(raw, "backward"):
        if isinstance(raw, TinkerBackend):
            raw.lora_rank = lora_rank
            raw.learning_rate = learning_rate
            raw.max_tokens = max_tokens
            raw.temperature = temperature
        return raw
    return TinkerBackend(
        base_model,
        service=raw,
        lora_rank=lora_rank,
        learning_rate=learning_rate,
        max_tokens=max_tokens,
        temperature=temperature,
    )


def _open_backend(backend: Any, load_path: str | None, anchor_path: str | None, guard: Callable[[], None]) -> None:
    sig = inspect.signature(backend.open)
    if "anchor_path" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        backend.open(load_path, guard, anchor_path=anchor_path)
    else:
        backend.open(load_path, guard)


def _invoke_rollout(
    rollout_runner: Callable[..., list[Hand]],
    policy: Any,
    opponent: str,
    deal: int,
    hands: int,
    rng: random.Random,
    guard: Callable[[], None],
    *,
    opponent_policy: Any,
    seats: int,
) -> list[Hand]:
    sig = inspect.signature(rollout_runner)
    params = sig.parameters
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    kwargs: dict[str, Any] = {}
    if accepts_var_kw or "opponent_policy" in params:
        kwargs["opponent_policy"] = opponent_policy
    if accepts_var_kw or "seats" in params:
        kwargs["seats"] = seats
    return rollout_runner(policy, opponent, deal, hands, rng, guard, **kwargs)


def _pokerbench_grpo_datums(
    policy: Callable[[str, int, bool], Decision],
    spots: Sequence[dict[str, Any]],
    group_size: int,
    kl: float,
    rng: random.Random,
    guard: Callable[[], None],
    *,
    target_max_tokens: int | None = None,
    adv_clip: float | None = DEFAULT_ADV_CLIP,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Run G=group_size verifiable PokerBench GTO rollouts per spot and return GRPO datums."""
    payloads: list[dict[str, Any]] = []
    n_exact = 0
    n_type = 0
    n_inv = 0
    n_total = 0

    for row in spots:
        tr = cs.pokerbench_to_canonical(row, chip_scale=10, include_aids=True)
        obs = tr["observation"]
        user_json = cs.serialize_observation(obs)
        gold_act, gold_amt = tr["gold_canonical"]
        legal = obs["legal"]
        seeds = [rng.getrandbits(64) for _ in range(group_size)]

        def _one(s: int) -> Decision:
            guard()
            return policy(user_json, s, True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=group_size) as pool:
            decs = list(pool.map(_one, seeds))

        pb_rewards: list[float] = []
        for dec in decs:
            n_total += 1
            if not dec.valid or not dec.text.strip():
                dec.valid = False
                n_inv += 1
                pb_rewards.append(-1.5)
                continue
            try:
                pred = cs.parse_canonical_action(dec.text, legal=legal)
            except ValueError:
                dec.valid = False
                n_inv += 1
                pb_rewards.append(-1.5)
                continue
            pact = pred["action"]
            pamt = pred.get("amount")
            if pact == gold_act:
                n_type += 1
                exact = False
                if gold_act != "raise_to":
                    exact = True
                elif pamt is not None and gold_amt is not None:
                    exact = (pamt == gold_amt) or (
                        gold_amt > 0 and abs(pamt - gold_amt) / float(gold_amt) <= 0.12
                    )
                if exact:
                    n_exact += 1
                    rew = 1.0
                else:
                    rew = 0.35
            else:
                rew = -0.5
            if (
                target_max_tokens is not None
                and target_max_tokens > 0
                and len(dec.tokens) > target_max_tokens
            ):
                rew -= 0.2
            pb_rewards.append(rew)

        advs = advantages(pb_rewards)
        for dec, adv in zip(decs, advs):
            eff_adv = -float(DEFAULT_INVALID_DECISION_ADV_PENALTY) if not dec.valid else adv
            if adv_clip is not None and adv_clip > 0.0:
                eff_adv = max(-float(adv_clip), min(float(adv_clip), eff_adv))
            payloads.append(datum(dec, eff_adv, kl))

    stats = {
        "pb_exact_rate": (n_exact / n_total) if n_total else 0.0,
        "pb_type_rate": (n_type / n_total) if n_total else 0.0,
        "pb_invalid": float(n_inv),
        "pb_rollouts": float(n_total),
    }
    return payloads, stats


def run_training(
    run_dir: Path | str,
    *,
    iterations: int,
    service_factory: Callable[[str], Any] = TinkerBackend,
    rollout_runner: Callable[..., list[Hand]] = rust_rollout,
    clock: Callable[[], datetime] | None = None,
    base_model: str = BASE_MODEL,
    estimated_usd: float = 0.0,
    group_size: int = DEFAULT_GROUP_SIZE,
    hands: int = DEFAULT_HANDS,
    seats: int = DEFAULT_SEATS,
    seed: int = DEFAULT_SEED,
    kl: float = DEFAULT_KL_COEF,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    lora_rank: int = DEFAULT_LORA_RANK,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    max_external_checkpoints: int = DEFAULT_MAX_EXTERNAL_CHECKPOINTS,
    sft_run: Path | str | None = None,
    graded_only: bool = False,
    parallel_rollouts: bool | None = None,
    enforce_window: bool = True,
    pokerbench_spots: Path | str | None = None,
    pokerbench_batch: int = 2,
    target_max_tokens: int = 0,
) -> dict[str, Any]:
    """Run or resume Stage 2C GRPO training inside the 23:30-05:30 window."""
    # Resolve the clock at call time so module-level patches (and tests) take effect.
    now_fn: Callable[[], datetime] = clock or datetime.now
    require_free_tinker_model(base_model)
    if base_model != BASE_MODEL:
        raise ValueError("Only the canonical free Inkling-2-Mini is supported")
    require_zero_cost(estimated_usd, HARD_MAX_USD)
    if (
        estimated_usd < 0.0
        or group_size < 2
        or hands < 1
        or iterations < 1
        or isinstance(seats, bool)
        or not 2 <= seats <= 6
        or isinstance(max_external_checkpoints, bool)
        or max_external_checkpoints < 1
        or not (math.isfinite(kl) and kl > 0.0)
        or not (math.isfinite(learning_rate) and learning_rate > 0.0)
        or is_sealed_seed(seed)
    ):
        raise ValueError("Invalid GRPO configuration (or sealed seed)")

    # Entry window check raises RuntimeError immediately when started out of window.
    if enforce_window:
        require_training_window(now_fn())

    def guard() -> None:
        require_zero_cost(estimated_usd, HARD_MAX_USD)
        if not enforce_window:
            return
        try:
            require_training_window(now_fn())
        except RuntimeError as exc:
            raise WindowClosed(str(exc)) from exc

    directory = Path(run_dir)
    directory.mkdir(parents=True, exist_ok=True)
    state_file = directory / "grpo-checkpoint.json"
    checkpoints_file = directory / "checkpoints.jsonl"
    metrics_file = directory / "metrics.jsonl"
    manifest_file = directory / "manifest.json"

    parent = parent_checkpoint(sft_run, lora_rank=lora_rank)
    recipe = {
        "version": 2,
        "model": base_model,
        "parent": parent,
        "lora_rank": lora_rank,
        "group_size": group_size,
        "hands": hands,
        "seats": seats,
        "seed": seed,
        "kl": kl,
        "learning_rate": learning_rate,
        "max_external_checkpoints": max_external_checkpoints,
    }

    with (directory / "grpo.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state: dict[str, Any] = (
            json.loads(state_file.read_text(encoding="utf-8"))
            if state_file.exists()
            else {
                "recipe": recipe,
                "step": 0,
                "weights": None,
                "snapshots": [],
                "snapshot_pool": {},
                "pool": {},
                "metrics": [],
                "retire": [],
            }
        )
        if state.get("recipe") != recipe:
            raise ValueError("Cannot resume a changed GRPO recipe")
        # Normalize legacy single-string retire field if present.
        if isinstance(state.get("retire"), str):
            state["retire"] = [state["retire"]]
        state.setdefault("snapshots", [])
        state.setdefault("snapshot_pool", {})

        manifest = {
            "trainer": "train_inkling_grpo_free",
            "stage": "2C",
            "base_model": base_model,
            "parent_checkpoint": parent,
            "fresh_from_base": parent is None,
            "lora_rank": lora_rank,
            "group_size": group_size,
            "hands": hands,
            "seats": seats,
            "seed": seed,
            "kl": kl,
            "learning_rate": learning_rate,
            "training_window": [list(DEFAULT_WINDOW_START), list(DEFAULT_WINDOW_END)],
            "max_external_checkpoints": max_external_checkpoints,
            "updated": now_fn().isoformat(),
        }
        atomic(manifest_file, json.dumps(manifest, indent=2) + "\n")

        if state["step"] >= iterations and not state["retire"]:
            return {
                "exit_code": 0,
                "stopped": "already_complete",
                "step": state["step"],
                "steps_run": 0,
            }

        guard()
        service = _adapt_service(
            service_factory(base_model),
            base_model,
            lora_rank=lora_rank,
            learning_rate=learning_rate,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        steps_run = 0
        try:
            def flush_retire() -> None:
                while state["retire"]:
                    victim = state["retire"][0]
                    service.delete(victim)
                    state["retire"].pop(0)
                    atomic(state_file, state)

            def sync_checkpoint_ledger(final: bool = False) -> None:
                entries = list(state["snapshots"][-max_external_checkpoints:])
                rows = [
                    {
                        "step": item["step"],
                        "name": "final" if (final and idx == len(entries) - 1) else f"grpo-{item['step']:06d}",
                        "state_path": item["path"],
                        "model": base_model,
                        "external": True,
                        "saved_at": item["saved_at"],
                    }
                    for idx, item in enumerate(entries)
                ]
                _write_jsonl_atomic(checkpoints_file, rows)

            flush_retire()
            if state["step"] >= iterations:
                return {
                    "exit_code": 0,
                    "stopped": "already_complete",
                    "step": state["step"],
                    "steps_run": 0,
                }

            _open_backend(service, state["weights"] or parent, parent, guard)

            active_pool = ("varied", "switching", "adaptive") if graded_only else POOL
            pb_pool: list[dict[str, Any]] = []
            if pokerbench_spots is not None:
                pb_path = Path(pokerbench_spots)
                pb_pool = [
                    json.loads(line)
                    for line in pb_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            t_max = int(target_max_tokens) if target_max_tokens and target_max_tokens > 0 else None
            use_parallel = (
                (rollout_runner is rust_rollout and group_size > 1)
                if parallel_rollouts is None
                else bool(parallel_rollouts and group_size > 1)
            )
            while state["step"] < iterations:
                guard()
                step = int(state["step"])
                rng = random.Random(f"{seed}/{step}")
                opponent = pfsp(state["pool"], rng, active_pool)
                deal = draw_deal_seed(rng)
                policy = service.policy(guard)

                snapshot_key = "anchor"
                opp_policy = policy
                if opponent == "self_play":
                    candidates = ["anchor"] + [s["path"] for s in state["snapshots"]]
                    snapshot_key = pfsp(state["snapshot_pool"], rng, candidates)
                    snap_path = None if snapshot_key == "anchor" else snapshot_key
                    if hasattr(service, "snapshot_policy"):
                        opp_policy = service.snapshot_policy(snap_path, guard)
                    else:
                        opp_policy = policy

                rollout_seeds = [rng.getrandbits(64) for _ in range(group_size)]
                if use_parallel:
                    def _run_traj(rseed: int) -> list[Hand]:
                        guard()
                        traj = _invoke_rollout(
                            rollout_runner,
                            policy,
                            opponent,
                            deal,
                            hands,
                            random.Random(rseed),
                            guard,
                            opponent_policy=opp_policy,
                            seats=seats,
                        )
                        if len(traj) != hands:
                            raise ValueError("Incomplete trajectory")
                        return traj

                    with concurrent.futures.ThreadPoolExecutor(max_workers=group_size) as pool:
                        group = list(pool.map(_run_traj, rollout_seeds))
                else:
                    group = []
                    for rseed in rollout_seeds:
                        guard()
                        trajectory = _invoke_rollout(
                            rollout_runner,
                            policy,
                            opponent,
                            deal,
                            hands,
                            random.Random(rseed),
                            guard,
                            opponent_policy=opp_policy,
                            seats=seats,
                        )
                        if len(trajectory) != hands:
                            raise ValueError("Incomplete trajectory")
                        group.append(trajectory)

                payloads: list[dict[str, Any]] = []
                rewards: list[float] = []
                scores: list[float] = []
                for peers in zip(*group):
                    peer_payloads, returns = group_decision_datums(
                        peers, kl, target_max_tokens=t_max
                    )
                    rewards.extend(returns)
                    payloads.extend(peer_payloads)
                    for h in peers:
                        scores.append(
                            1.0 if h.adjusted_bb > 0.0 else (0.5 if h.adjusted_bb == 0.0 else 0.0)
                        )
                pb_stats: dict[str, float] = {}
                if pb_pool and pokerbench_batch > 0:
                    chosen = [pb_pool[rng.randrange(len(pb_pool))] for _ in range(pokerbench_batch)]
                    pb_payloads, pb_stats = _pokerbench_grpo_datums(
                        policy,
                        chosen,
                        group_size,
                        kl,
                        rng,
                        guard,
                        target_max_tokens=t_max,
                    )
                    payloads.extend(pb_payloads)
                if not payloads:
                    raise ValueError("No policy decisions recorded in group rollout")

                guard()
                service.backward(payloads)
                guard()
                if "lr" in inspect.signature(service.step).parameters:
                    service.step(learning_rate)
                else:
                    service.step()

                completed_step = step + 1
                weights = service.save(completed_step)
                if not weights:
                    raise RuntimeError("Missing external weights path")

                wins, games = state["pool"].get(opponent, [0.0, 0.0])
                state["pool"][opponent] = [wins + sum(scores), games + len(scores)]
                if opponent == "self_play":
                    sw, sg = state["snapshot_pool"].get(snapshot_key, [0.0, 0.0])
                    state["snapshot_pool"][snapshot_key] = [
                        sw + sum(scores),
                        sg + len(scores),
                    ]

                now_iso = now_fn().isoformat()
                state["snapshots"].append(
                    {"step": completed_step, "path": weights, "saved_at": now_iso}
                )
                while len(state["snapshots"]) > max_external_checkpoints:
                    evicted = state["snapshots"].pop(0)
                    evicted_path = evicted["path"]
                    if evicted_path != weights and evicted_path not in state["retire"]:
                        state["retire"].append(evicted_path)
                    state["snapshot_pool"].pop(evicted_path, None)

                state["step"] = completed_step
                state["weights"] = weights
                all_hands = [h for tr in group for h in tr]
                all_decisions = [d for h in all_hands for d in h.decisions]
                metric_row = {
                    "step": step,
                    "opponent": opponent,
                    "snapshot": snapshot_key if opponent == "self_play" else None,
                    "deal": deal,
                    "seats": seats,
                    "num_decisions": len(all_decisions),
                    "cot_share": (
                        sum(bool(d.cot) for d in all_decisions) / len(all_decisions)
                        if all_decisions
                        else 0.0
                    ),
                    "mean_reward": fmean(rewards),
                    "invalid": sum(h.invalid for h in all_hands),
                    "mean_adjusted_bb": fmean(h.adjusted_bb for h in all_hands),
                    "mean_river_regret": fmean(h.river_regret for h in all_hands),
                    "mean_turn_regret": fmean(h.turn_regret for h in all_hands),
                    "graded_opponent": opponent in ("varied", "switching", "adaptive"),
                    "checkpoint": weights,
                    **pb_stats,
                }
                state["metrics"].append(metric_row)
                atomic(state_file, state)
                sync_checkpoint_ledger(final=(completed_step == iterations))
                _write_jsonl_atomic(metrics_file, state["metrics"])
                flush_retire()
                steps_run += 1

            return {
                "exit_code": 0,
                "stopped": "complete",
                "step": state["step"],
                "steps_run": steps_run,
            }
        except WindowClosed:
            window_event = {
                "event": "window_closed",
                "next_step": state["step"],
                "checkpoint": state["weights"],
                "at": now_fn().isoformat(),
            }
            atomic(state_file, state)
            sync_checkpoint_ledger(final=False)
            _write_jsonl_atomic(metrics_file, [*state["metrics"], window_event])
            return {
                "exit_code": 0,
                "stopped": "outside_training_window",
                "step": state["step"],
                "steps_run": steps_run,
            }
        finally:
            service.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--iterations", required=True, type=int)
    parser.add_argument("--sft-run", type=Path, default=None)
    parser.add_argument("--lora-rank", type=int, default=DEFAULT_LORA_RANK)
    parser.add_argument("--group-size", type=int, default=DEFAULT_GROUP_SIZE)
    parser.add_argument("--hands", type=int, default=DEFAULT_HANDS)
    parser.add_argument("--seats", type=int, default=DEFAULT_SEATS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--kl", type=float, default=DEFAULT_KL_COEF)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--graded-only", action="store_true", help="Train on graded opponent pools only (varied, switching, adaptive)")
    parser.add_argument("--pokerbench-spots", type=Path, default=None, help="Optional PokerBench train JSONL to mix verifiable GTO rollouts every step")
    parser.add_argument("--pokerbench-batch", type=int, default=2, help="PokerBench spots per GRPO step when --pokerbench-spots is set")
    parser.add_argument("--target-max-tokens", type=int, default=0, help="Soft token budget penalty above this length (0 disables)")
    parser.add_argument(
        "--allow-anytime",
        action="store_true",
        help="Allow cloud-only Tinker :free GRPO outside 23:30-05:30 (still enforces :free + $0 cost)",
    )
    parser.add_argument(
        "--max-external-checkpoints",
        type=int,
        default=DEFAULT_MAX_EXTERNAL_CHECKPOINTS,
    )
    args = parser.parse_args(argv)
    try:
        summary = run_training(
            args.run_dir,
            iterations=args.iterations,
            sft_run=args.sft_run,
            lora_rank=args.lora_rank,
            group_size=args.group_size,
            hands=args.hands,
            seats=args.seats,
            seed=args.seed,
            kl=args.kl,
            learning_rate=args.learning_rate,
            max_tokens=args.max_tokens,
            graded_only=args.graded_only,
            max_external_checkpoints=args.max_external_checkpoints,
            enforce_window=not args.allow_anytime,
            pokerbench_spots=args.pokerbench_spots,
            pokerbench_batch=args.pokerbench_batch,
            target_max_tokens=args.target_max_tokens,
        )
    except (RuntimeError, ValueError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary), flush=True)
    return int(summary["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
