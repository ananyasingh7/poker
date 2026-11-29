# ABOUTME: Post-session analyzer for live_table_arena.py runs (single- and multi-human seats).
# ABOUTME: Emits per-seat poker metrics, Inkling live diagnostics, notable hands; JSON + Markdown, with --public-only redaction.
"""Post-match analyzer for elite live-table sessions.

Reads a ``live_table_arena.py`` session directory (``session.jsonl`` plus the
optional ``summary.json``) or a bare JSONL path, and optionally a PokerStars
hand-history file exported by ``pokerstars_export.py``.  Everything is
normalised into one ``Hand`` type; redaction happens at load time, so no
downstream metric or report can see a card the viewer was not allowed to see.

Outputs (in ``--out-dir``, default ``<session>/analysis`` or
``<session>/analysis_public`` with ``--public-only``):

* ``analysis.json``: structured summary (schema ``live_session_analysis/1``).
* ``report.md``: clean Markdown match report for post-match review.

Definitions used by the metrics:

* ``bb/100``: mean per-hand net in big blinds (each hand normalised by its own
  big blind) times 100; 95% CI from a seeded bootstrap over hands.
* VPIP: any voluntary preflop call/bet/raise.  PFR: any preflop raise.
* 3-bet: a preflop raise made after another seat already raised.  The 3-bet
  opportunity follows the arena HUD definition (a raise was made before the
  seat's first preflop action).
* 4-bet: the seat's raise made with exactly two raises already on the board
  (opener and cold 4-bets both count).  Opportunity: the seat acts while exactly
  two raises stand on the board.  A 4-bet is never also a 3-bet.
* Chips: PokerStars dollar figures are chip counts (the exporter's 1:1 unit).
* AF: postflop (bets + raises) / postflop calls.  ``None`` when there are no
  calls (the aggression count is still reported).  AFq: postflop (bets +
  raises) / all postflop actions (bets, raises, calls, checks, folds).
* WTSD: showdowns reached / hands that saw the flop.  W%: hands with positive
  net / hands dealt.
* Blueline / redline: bb/100 from hands that reached showdown (blueline) versus
  hands that ended without one (redline).  The two contributions sum to the total.
* Repair: a decision where the model's proposal had rejected (illegal or
  malformed) distribution entries, or fell back because the reply was illegal.

Privacy: ``--public-only`` keeps only hole cards that were shown at showdown.
Strategy distributions and raw model replies are never loaded in public mode.
Bluff and hero-call labels need a known hole card, so they are only assigned
where the card is public.

CLI::

    python experiments/analyze_live_session.py results/live_arena/run1
    python experiments/analyze_live_session.py results/live_arena/run1 \\
        --hh results/live_arena/run1/hands.txt --public-only
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import defaultdict
from decimal import Decimal
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

import live_table_arena as arena  # noqa: E402

SCHEMA_VERSION = "live_session_analysis/1"
SCRIPTED_PERSONALITIES = ("tight", "loose_passive", "lag", "calling_station")
DEFAULT_BOOTSTRAP = 2000
DEFAULT_TOP = 10
DEFAULT_NOTABLE_MAX = 25
SESSION_JSONL = "session.jsonl"
SUMMARY_JSON = "summary.json"
ILLEGAL_REASON_MARKERS = ("illegal", "below", "unknown action", "no json")
TIMEOUT_REASON_MARKERS = ("timed out", "timeout")
DECISION_CATEGORY = {"call_allin": "call"}
HOLE_CARD_COUNT = 2
# Decision keys that may survive --public-only.  Only classification inputs are
# kept (``reason`` and ``strategy_rejected`` feed fallback/repair labels and are
# never emitted).  The proposed distribution, the sampled choice and the raw
# model reply are dropped; anything unlisted is dropped too (allowlist, not denylist).
PUBLIC_DECISION_KEYS = ("seat", "street", "action", "amount", "latency_ms",
                        "fallback", "reason", "strategy_rejected")

_VERB_TO_ACTION = {"folds": "fold", "checks": "check", "calls": "call",
                   "bets": "bet", "raises": "raise"}


class HandParseError(ValueError):
    """A hand record or hand-history block cannot be turned into a Hand."""


class NoHandsError(RuntimeError):
    """No usable hands were found in any input."""


# ---------------------------------------------------------------------------
# Normalised hand model
# ---------------------------------------------------------------------------


@dataclass
class Hand:
    """One completed hand, normalised across JSONL and PokerStars sources."""

    number: int
    seats: List[str]
    big_blind: int  # chips
    actions: List[Dict[str, Any]]  # {"street", "seat", "action", "amount"}
    board: List[str]  # card strings, dealt board only
    showdown: List[str]  # seats that reached showdown
    won: Dict[str, int]  # chips collected per seat
    net: Dict[str, int]  # chips won minus invested, per seat
    pot: int  # chips in the pot(s)
    holes: Dict[str, List[str]]  # only cards the viewer may see
    decisions: List[Dict[str, Any]] = field(default_factory=list)
    source: str = "jsonl"
    integrity_warnings: List[str] = field(default_factory=list)


@dataclass
class LoadedSession:
    """Everything read from disk, after redaction, with warnings."""

    hands: List[Hand]
    summary: Dict[str, Any]
    warnings: List[str]
    sources: Dict[str, Optional[str]]
    hh_hands: List[Hand] = field(default_factory=list)


def _split_cards(text: str) -> List[str]:
    return [token for token in re.split(r"\s+", text.strip()) if token]


def _visible_holes(all_holes: Dict[str, List[str]], revealed: Set[str],
                   public_only: bool) -> Dict[str, List[str]]:
    """Operator mode keeps every dealt hand; public mode keeps shown ones."""
    if not public_only:
        return {k: list(v) for k, v in all_holes.items() if len(v) == HOLE_CARD_COUNT}
    return {k: list(v) for k, v in all_holes.items()
            if k in revealed and len(v) == HOLE_CARD_COUNT}


def _invested(actions: Sequence[Dict[str, Any]],
              blinds: Sequence[Tuple[str, int]],
              uncalled: Sequence[Tuple[str, int]],
              antes: Sequence[Tuple[str, int]] = ()) -> Dict[str, int]:
    """Chips each seat put in, from blinds/posts, actions and uncalled returns.

    Calls carry the increment; bets and raises carry the street total (the
    arena's history and PokerStars' "to" amount), so the increment is
    ``amount - already_committed_this_street``.  A bet can follow chips already
    in front of the seat, e.g. a big blind taking its option.

    Antes count toward invested but not toward the street commitment: a raise-to
    total does not include the ante, so subtracting it would absorb the ante.
    """
    invested: Dict[str, int] = defaultdict(int)
    street_commit: Dict[Tuple[str, str], int] = defaultdict(int)
    for seat, amount in blinds:
        invested[seat] += amount
        street_commit[("preflop", seat)] += amount
    for seat, amount in antes:
        invested[seat] += amount
    for act in actions:
        key = (act["street"], act["seat"])
        amount = int(act.get("amount") or 0)
        if act["action"] == "call":
            added = amount
        elif act["action"] in ("bet", "raise"):
            added = amount - street_commit[key]
        else:
            continue
        invested[act["seat"]] += added
        street_commit[key] += added
    for seat, amount in uncalled:
        invested[seat] -= amount
    return dict(invested)


def _seat_names_from_jsonl(record: Dict[str, Any]) -> List[str]:
    names = [str(s["name"]) for s in (record.get("seats") or []) if "name" in s]
    if not names:
        names = [str(d["name"]) for d in (record.get("dealt") or []) if "name" in d]
    return names


def _conservation_warnings(number: int, net: Dict[str, int], won: Dict[str, int],
                          pot_total: Optional[int]) -> List[str]:
    """Chips must be conserved: nets sum to zero (no rake) and winnings equal the pot."""
    warnings: List[str] = []
    net_sum = sum(net.values())
    if net_sum != 0:
        warnings.append(f"hand {number}: nets sum to {net_sum}, expected 0 (no rake)")
    if pot_total is not None and sum(won.values()) != int(pot_total):
        warnings.append(f"hand {number}: collected {sum(won.values())} "
                        f"but pot_total is {pot_total}")
    return warnings


def _is_int(value: Any) -> bool:
    """True for real integers; bool is an int subclass in Python, so exclude it."""
    return isinstance(value, int) and not isinstance(value, bool)


def _as_int(value: Any, what: str, number: int) -> int:
    """Chip amount: an int, or a float that is exactly a whole number."""
    if _is_int(value):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    raise HandParseError(f"hand {number}: {what} is not a whole number ({type(value).__name__})")


def _as_object_list(record: Dict[str, Any], key: str, number: int) -> List[Dict[str, Any]]:
    value = record.get(key)
    if value is None:
        return []
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise HandParseError(f"hand {number}: {key} must be a list of objects")
    return value


def _field(entry: Dict[str, Any], key: str, number: int) -> Any:
    if key not in entry or entry[key] is None:
        raise HandParseError(f"hand {number}: entry is missing {key!r}")
    return entry[key]


def _checked_cards(cards: Sequence[str], number: int, what: str) -> List[str]:
    """Card tokens must parse (arena.parse_card); a bad token skips the hand."""
    for card in cards:
        try:
            arena.parse_card(card)
        except ValueError as exc:
            raise HandParseError(f"hand {number}: {what} has an invalid card {card!r}") from exc
    if len(cards) > 5:
        raise HandParseError(f"hand {number}: {what} has {len(cards)} cards; at most 5")
    return list(cards)


def _is_real_number(value: Any) -> bool:
    """Finite, non-bool number: NaN/Infinity would write invalid JSON downstream."""
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _clean_decision(entry: Dict[str, Any], number: int,
                    integrity: List[str]) -> Dict[str, Any]:
    """Ignore malformed telemetry fields, recording a warning for each.

    Values are described by type only, never echoed, so nothing from the model
    reply can surface in the report.
    """
    cleaned = dict(entry)
    latency = cleaned.get("latency_ms")
    if latency is not None and not (_is_real_number(latency) and latency >= 0):
        del cleaned["latency_ms"]
        integrity.append(f"hand {number}: invalid latency_ms "
                         f"({type(latency).__name__}) ignored")
    if "strategy_rejected" in cleaned:
        value = cleaned["strategy_rejected"]
        if value is None:
            cleaned["strategy_rejected"] = 0
        elif not (_is_int(value) and value >= 0):
            cleaned["strategy_rejected"] = 0
            integrity.append(f"hand {number}: invalid strategy_rejected "
                             f"({type(value).__name__}) set to 0")
    return cleaned


def hand_from_jsonl_record(record: Any, public_only: bool,
                           table_big_blind: Optional[int] = None) -> Hand:
    """Normalise one ``session.jsonl`` hand record (see live_table_arena).

    ``table_big_blind`` (from summary.json) is preferred: a short-stacked big
    blind posts less than the table stake, which would inflate bb/100.
    Every malformed field raises HandParseError, so only this hand is skipped.
    """
    if not isinstance(record, dict) or not _is_int(record.get("hand_number")):
        raise HandParseError("record has no integer hand_number")
    number = record["hand_number"]
    seats = _seat_names_from_jsonl(record)
    if not seats:
        raise HandParseError(f"hand {number} lists no seats")
    big_blind = table_big_blind if table_big_blind else record.get("bb_amount")
    if not _is_int(big_blind) or big_blind <= 0:
        raise HandParseError(f"hand {number} has no positive big blind")

    raw_history = record.get("history")
    if raw_history is None:
        raw_history = record.get("actions")
    if raw_history is None:
        raw_history = []
    if not isinstance(raw_history, list) or any(not isinstance(e, dict) for e in raw_history):
        raise HandParseError(f"hand {number}: history must be a list of objects")
    actions: List[Dict[str, Any]] = []
    uncalled: List[Tuple[str, int]] = []
    for entry in raw_history:
        if entry.get("type") == "uncalled":
            uncalled.append((str(_field(entry, "seat", number)),
                             _as_int(_field(entry, "amount", number), "uncalled amount", number)))
            continue
        if entry.get("type") != "action":
            continue
        verb = str(entry.get("action", ""))
        kind = next((mapped for word, mapped in _VERB_TO_ACTION.items()
                     if word in verb), None)
        if kind is None:
            raise HandParseError(f"hand {number} has unknown action {verb!r}")
        amount = entry.get("amount")
        actions.append({
            "street": str(_field(entry, "street", number)),
            "seat": str(_field(entry, "seat", number)), "action": kind,
            "amount": None if amount is None else _as_int(amount, "action amount", number)})

    blinds: List[Tuple[str, int]] = []
    if record.get("sb_name") and record.get("sb_amount"):
        blinds.append((str(record["sb_name"]),
                       _as_int(record["sb_amount"], "small blind", number)))
    if record.get("bb_name") and record.get("bb_amount"):
        blinds.append((str(record["bb_name"]),
                       _as_int(record["bb_amount"], "big blind", number)))

    won: Dict[str, int] = defaultdict(int)
    for result in _as_object_list(record, "results", number):
        won[str(_field(result, "seat", number))] += _as_int(
            result.get("wins", 0), "wins", number)
    invested = _invested(actions, blinds, uncalled)
    names = set(seats) | set(invested) | set(won)
    computed_net = {name: won.get(name, 0) - invested.get(name, 0) for name in names}
    raw_net = record.get("net")
    if raw_net is None:
        raw_net = {}
    if not isinstance(raw_net, dict):
        raise HandParseError(f"hand {number}: net must be an object")
    recorded_net = {str(k): _as_int(v, "net", number) for k, v in raw_net.items()}
    integrity: List[str] = []
    if recorded_net:
        for name in sorted(set(recorded_net) | set(computed_net)):
            if recorded_net.get(name, 0) != computed_net.get(name, 0):
                integrity.append(
                    f"hand {number}: recorded net for {name} is "
                    f"{recorded_net.get(name, 0)} but history gives "
                    f"{computed_net.get(name, 0)}")
    net = recorded_net or computed_net
    pot_total: Optional[int] = None
    if "pot_total" in record:
        pot_total = _as_int(record["pot_total"], "pot_total", number)
    integrity.extend(_conservation_warnings(number, net, won, pot_total))

    all_holes: Dict[str, List[str]] = {}
    for dealt in _as_object_list(record, "dealt", number):
        if "name" in dealt:
            all_holes[str(dealt["name"])] = _checked_cards(
                _split_cards(str(dealt.get("hole") or "")), number, "hole cards")
    revealed_list = record.get("showdown_seats") or []
    if not isinstance(revealed_list, list):
        raise HandParseError(f"hand {number}: showdown_seats must be a list")
    revealed = {str(s) for s in revealed_list}
    board = _checked_cards(_split_cards(str(record.get("final_board") or "")),
                           number, "board")
    decisions = []
    for entry in _as_object_list(record, "decisions", number):
        kept = ({k: v for k, v in entry.items() if k in PUBLIC_DECISION_KEYS}
                if public_only else dict(entry))
        decisions.append(_clean_decision(kept, number, integrity))

    return Hand(
        number=number, seats=seats, big_blind=big_blind, actions=actions,
        board=board, showdown=sorted(revealed), won=dict(won),
        net=net, pot=pot_total if pot_total is not None else sum(won.values()),
        holes=_visible_holes(all_holes, revealed, public_only),
        decisions=decisions, source="jsonl", integrity_warnings=integrity)


_HH_HEADER = re.compile(r"^PokerStars Hand #(\d+):.*?\(\$([\d.]+)/\$([\d.]+) USD\)")
_HH_SEAT = re.compile(r"^Seat \d+: (.+?) \(\$[\d.]+ in chips\)")
_HH_STREET = re.compile(r"^\*\*\* (HOLE CARDS|FLOP|TURN|RIVER|SHOW DOWN|SUMMARY) \*\*\*")
_HH_DEALT = re.compile(r"^Dealt to (.+?) \[([^\]]*)\]")
_HH_POSTS = re.compile(r"^(.+?): posts .*?\$([\d.]+)")
_HH_ANTE = re.compile(r"^(.+?): posts the ante \$([\d.]+)")
_HH_ACTION = re.compile(
    r"^(.+?): (folds|checks|calls|bets|raises)(?: \$([\d.]+))?(?: to \$([\d.]+))?")
_HH_UNCALLED = re.compile(r"^Uncalled bet \(\$([\d.]+)\) returned to (.+)$")
_HH_COLLECTED = re.compile(r"^(.+?) collected \$([\d.]+) from ")
_HH_SHOWS = re.compile(r"^(.+?): shows \[([^\]]*)\]")
_HH_MUCKS = re.compile(r"^(.+?): mucks hand")
_STREET_BY_MARKER = {"FLOP": "flop", "TURN": "turn", "RIVER": "river"}


def _pokerstars_amount_scale(text: str) -> int:
    """1 when every dollar figure is whole (the exporter's 1:1 chips), else 100.

    Whole-dollar files keep the one-chip-per-dollar unit that the arena export
    reconciles against.  Any fractional dollar amount (e.g. $0.50) switches the
    whole file to integer cents so no chips are rounded away.
    """
    for token in re.findall(r"\$(\d+(?:\.\d+)?)", text):
        value = Decimal(token)
        if value != value.to_integral_value():
            return 100
    return 1


def _chips(dollars_text: str, scale: int = 1) -> int:
    """Chip count for a PokerStars dollar figure at ``scale`` units per dollar.

    Raises HandParseError for an amount finer than the scale can represent.
    """
    value = Decimal(dollars_text) * scale
    if value != value.to_integral_value():
        raise HandParseError(f"amount ${dollars_text} is finer than the file's unit")
    return int(value)


def parse_pokerstars_hands(text: str, public_only: bool,
                           warnings: Optional[List[str]] = None) -> List[Hand]:
    """Parse PokerStars hand histories (as written by pokerstars_export).

    A malformed block is skipped with a warning when ``warnings`` is given;
    without it the error propagates, so library callers see bad input.
    """
    hands: List[Hand] = []
    scale = _pokerstars_amount_scale(text)
    if scale != 1 and warnings is not None:
        warnings.append("PokerStars amounts include fractional dollars; chips are "
                        "read as cents (x100), so session.jsonl cross-checks are skipped")
    blocks = re.split(r"\n\s*\n", text.strip())
    for index, block in enumerate(blocks, start=1):
        try:
            hand = _parse_pokerstars_block(block, public_only, scale)
        except HandParseError as exc:
            if warnings is None:
                raise
            warnings.append(f"PokerStars block {index}: {exc}; skipped")
            continue
        if hand is not None:
            hands.append(hand)
    return hands


def _parse_pokerstars_block(block: str, public_only: bool, scale: int = 1) -> Optional[Hand]:
    """One blank-line-separated PokerStars hand -> Hand (None for a blank block)."""
    lines = [line.rstrip() for line in block.splitlines() if line.strip()]
    if not lines:
        return None
    header = _HH_HEADER.match(lines[0])
    if header is None:
        raise HandParseError(f"not a PokerStars hand header: {lines[0][:60]!r}")
    number = int(header.group(1))
    def scaled(text: str) -> int:
        return _chips(text, scale)

    big_blind = scaled(header.group(3))
    if big_blind <= 0:
        raise HandParseError(f"hand {number} has no positive big blind")
    seats: List[str] = []
    blinds: List[Tuple[str, int]] = []
    actions: List[Dict[str, Any]] = []
    antes: List[Tuple[str, int]] = []
    uncalled: List[Tuple[str, int]] = []
    won: Dict[str, int] = defaultdict(int)
    board: List[str] = []
    shown: Dict[str, List[str]] = {}
    all_holes: Dict[str, List[str]] = {}
    revealed_or_mucked: Set[str] = set()
    street = "preflop"
    in_actions = False
    seen_markers: Set[str] = set()
    for line in lines[1:]:
        seat_match = _HH_SEAT.match(line)
        if seat_match:
            seats.append(seat_match.group(1))
            continue
        street_match = _HH_STREET.match(line)
        if street_match:
            marker = street_match.group(1)
            seen_markers.add(marker)
            if marker == "HOLE CARDS":
                in_actions = True
            elif marker in _STREET_BY_MARKER:
                street = _STREET_BY_MARKER[marker]
                board = [card for bracket in re.findall(r"\[([^\]]*)\]", line)
                         for card in _split_cards(bracket)]
            else:
                in_actions = False
            continue
        dealt = _HH_DEALT.match(line)
        if dealt:
            all_holes[dealt.group(1)] = _split_cards(dealt.group(2))
            continue
        shows = _HH_SHOWS.match(line)
        if shows:
            shown[shows.group(1)] = _split_cards(shows.group(2))
            revealed_or_mucked.add(shows.group(1))
            continue
        mucks = _HH_MUCKS.match(line)
        if mucks:
            revealed_or_mucked.add(mucks.group(1))
            continue
        collected = _HH_COLLECTED.match(line)
        if collected:
            won[collected.group(1)] += scaled(collected.group(2))
            continue
        uncalled_match = _HH_UNCALLED.match(line)
        if uncalled_match:
            uncalled.append((uncalled_match.group(2),
                             scaled(uncalled_match.group(1))))
            continue
        ante = _HH_ANTE.match(line)
        if ante:
            antes.append((ante.group(1), scaled(ante.group(2))))
            continue
        posts = _HH_POSTS.match(line)
        if posts:
            blinds.append((posts.group(1), scaled(posts.group(2))))
            continue
        action_match = _HH_ACTION.match(line) if in_actions else None
        if action_match:
            seat, verb = action_match.group(1), action_match.group(2)
            kind = _VERB_TO_ACTION[verb]
            if kind == "raise":
                if action_match.group(4) is None:
                    raise HandParseError(f"hand {number}: raise has no 'to' amount: "
                                         f"{line[:60]!r}")
                amount = scaled(action_match.group(4))
            elif action_match.group(3):
                amount = scaled(action_match.group(3))
            else:
                amount = 0
            actions.append({"street": street, "seat": seat,
                            "action": kind, "amount": amount})

    if not seats:
        raise HandParseError(f"hand {number} lists no seats")
    missing = {"HOLE CARDS", "SUMMARY"} - seen_markers
    if missing:
        raise HandParseError(f"hand {number} is truncated (no {', '.join(sorted(missing))})")
    invested = _invested(actions, blinds, uncalled, antes)
    names = set(seats) | set(invested) | set(won)
    net = {name: won.get(name, 0) - invested.get(name, 0) for name in names}
    if sum(net.values()) != 0:
        raise HandParseError(f"hand {number}: chips do not conserve "
                             f"(nets sum to {sum(net.values())})")
    board = _checked_cards(board, number, "board")
    for cards in [*all_holes.values(), *shown.values()]:
        _checked_cards(cards, number, "hole cards")
    showdown = sorted(revealed_or_mucked)
    holes = _visible_holes({**all_holes, **shown}, set(shown), public_only)
    return Hand(
        number=number, seats=seats, big_blind=big_blind, actions=actions,
        board=board, showdown=showdown, won=dict(won), net=net,
        pot=sum(won.values()), holes=holes, source="pokerstars",
        integrity_warnings=_conservation_warnings(number, net, won, None))



# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def resolve_session_paths(session: Path) -> Tuple[Path, Path]:
    """Accept a session directory or a JSONL file; return (jsonl, summary)."""
    if session.is_dir():
        return session / SESSION_JSONL, session / SUMMARY_JSON
    return session, session.parent / SUMMARY_JSON


def load_session(session: Path, hh_path: Optional[Path], public_only: bool) -> LoadedSession:
    """Read JSONL and/or PokerStars inputs, tolerating partial logs."""
    warnings: List[str] = []
    jsonl_path, summary_path = resolve_session_paths(session)
    sources: Dict[str, Optional[str]] = {
        "session_jsonl": None, "summary_json": None, "pokerstars": None}

    summary: Dict[str, Any] = {}
    if summary_path.exists():
        sources["summary_json"] = str(summary_path)
        try:
            loaded = json.loads(summary_path.read_text(encoding="utf-8"))
            summary = loaded if isinstance(loaded, dict) else {}
        except json.JSONDecodeError:
            warnings.append("summary.json is not valid JSON; roles inferred from logs")
    else:
        warnings.append("no summary.json; roles inferred from decision records")
    summary_bb = summary.get("big_blind")
    table_big_blind = summary_bb if _is_int(summary_bb) and summary_bb > 0 else None

    hands: List[Hand] = []
    if jsonl_path.exists():
        sources["session_jsonl"] = str(jsonl_path)
        seen: Set[int] = set()
        with open(jsonl_path, "r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                if not raw_line.strip():
                    continue
                try:
                    record = json.loads(raw_line)
                except json.JSONDecodeError:
                    warnings.append(f"session.jsonl line {line_no}: invalid JSON skipped")
                    continue
                try:
                    hand = hand_from_jsonl_record(record, public_only, table_big_blind)
                except (HandParseError, TypeError, ValueError, KeyError,
                        AttributeError, ArithmeticError) as exc:
                    # A malformed field (e.g. "pot_total": null) skips only this hand.
                    warnings.append(f"session.jsonl line {line_no}: {exc}; skipped")
                    continue
                if hand.number in seen:
                    warnings.append(f"hand {hand.number} appears more than once; "
                                    "keeping the first copy")
                    continue
                seen.add(hand.number)
                hands.append(hand)
    else:
        warnings.append(f"no session.jsonl at {jsonl_path}; hand data may be missing")

    hh_hands: List[Hand] = []
    hh_text = ""
    if hh_path is not None:
        sources["pokerstars"] = str(hh_path)
        if not hh_path.exists():
            raise NoHandsError(f"PokerStars file not found: {hh_path}")
        hh_text = hh_path.read_text(encoding="utf-8")
        hh_hands = parse_pokerstars_hands(hh_text, public_only, warnings)
    if not hands and hh_hands:
        warnings.append("using PokerStars hands because session.jsonl had none")
        hands = hh_hands
    elif hh_hands and _pokerstars_amount_scale(hh_text) == 1:
        reconcile_hands(hands, hh_hands, warnings)

    if not hands:
        raise NoHandsError(f"no usable hands found under {session}")
    for hand in hands:
        warnings.extend(hand.integrity_warnings)
    hands.sort(key=lambda h: h.number)
    return LoadedSession(hands=hands, summary=summary, warnings=warnings,
                         sources=sources, hh_hands=hh_hands)


def reconcile_hands(jsonl_hands: Sequence[Hand], hh_hands: Sequence[Hand],
                    warnings: List[str]) -> None:
    """Cross-check the two sources; differences become warnings, never edits."""
    if len(jsonl_hands) != len(hh_hands):
        warnings.append(f"hand count differs: session.jsonl {len(jsonl_hands)} vs "
                        f"PokerStars {len(hh_hands)}")
    jsonl_totals: Dict[str, int] = defaultdict(int)
    hh_totals: Dict[str, int] = defaultdict(int)
    for hand in jsonl_hands:
        for seat, amount in hand.net.items():
            jsonl_totals[seat] += amount
    for hand in hh_hands:
        for seat, amount in hand.net.items():
            hh_totals[seat] += amount
    for seat in sorted(set(jsonl_totals) | set(hh_totals)):
        if jsonl_totals.get(seat, 0) != hh_totals.get(seat, 0):
            warnings.append(f"net chips for {seat} differ between sources: "
                            f"{jsonl_totals.get(seat, 0)} vs {hh_totals.get(seat, 0)}")
    # Live exports write hand_id = hand_number, so hands align by number.
    jsonl_by_number = {hand.number: hand for hand in jsonl_hands}
    for hh_hand in hh_hands:
        mate = jsonl_by_number.get(hh_hand.number)
        if mate is None:
            continue
        for seat in sorted(set(mate.net) | set(hh_hand.net)):
            ours, theirs = mate.net.get(seat, 0), hh_hand.net.get(seat, 0)
            if ours != theirs:
                warnings.append(f"hand {hh_hand.number}: net for {seat} differs: "
                                f"session.jsonl {ours} vs PokerStars {theirs}")


# ---------------------------------------------------------------------------
# Roles
# ---------------------------------------------------------------------------


@dataclass
class SeatRoles:
    inkling: List[str]
    humans: List[str]
    scripted: List[str]
    inferred: bool  # True when names/decisions were used instead of overrides
    warnings: List[str] = field(default_factory=list)


def _is_scripted_name(name: str) -> bool:
    return any(name == p or name.startswith(p + "_") for p in SCRIPTED_PERSONALITIES)


def resolve_roles(hands: Sequence[Hand], summary: Dict[str, Any],
                  inkling_override: Sequence[str] = (),
                  human_override: Sequence[str] = ()) -> SeatRoles:
    """Work out which seat is Inkling, which are humans, which are scripted.

    Override names that match no seat are reported in ``warnings`` rather than
    dropped silently, and a seat cannot be both Inkling and human.
    """
    seats: List[str] = []
    for hand in hands:
        for seat in hand.seats:
            if seat not in seats:
                seats.append(seat)
    decision_seats = {d["seat"] for h in hands for d in h.decisions if "seat" in d}
    inferred = not (inkling_override or human_override or summary)
    warnings: List[str] = []

    if inkling_override:
        unknown = [s for s in inkling_override if s not in seats]
        if unknown:
            warnings.append(f"--inkling-seat names no dealt seat: {', '.join(unknown)}")
        inkling = [s for s in seats if s in inkling_override]
    else:
        candidates = set(decision_seats)
        name = summary.get("inkling_name")
        if isinstance(name, str) and name in seats:
            candidates.add(name)
        inkling = [s for s in seats if s in candidates]

    if human_override:
        unknown = [s for s in human_override if s not in seats]
        if unknown:
            warnings.append(f"--human-seats names no dealt seat: {', '.join(unknown)}")
        humans = [s for s in seats if s in human_override and s not in inkling]
        overlap = [s for s in human_override if s in inkling]
        if overlap:
            warnings.append(f"seat(s) listed as both human and Inkling; "
                            f"treated as Inkling: {', '.join(overlap)}")
    elif isinstance(summary.get("humans"), dict):
        humans = [s for s in seats if s in summary["humans"] and s not in inkling]
    else:
        humans = [s for s in seats if s not in inkling
                  and not _is_scripted_name(s)]

    scripted = [s for s in seats if s not in inkling and s not in humans]
    return SeatRoles(inkling=inkling, humans=humans, scripted=scripted,
                     inferred=inferred, warnings=warnings)


# ---------------------------------------------------------------------------
# Per-hand facts and metrics
# ---------------------------------------------------------------------------


def _net_bb(hand: Hand, seat: str) -> float:
    return hand.net.get(seat, 0) / hand.big_blind


def hand_seat_facts(hand: Hand, seat: str) -> Dict[str, Any]:
    """Boolean and count facts one seat produced in one hand."""
    preflop = [a for a in hand.actions if a["street"] == "preflop"]
    seat_pre = [i for i, a in enumerate(preflop) if a["seat"] == seat]
    folded_pre = any(preflop[i]["action"] == "fold" for i in seat_pre)
    vpip = any(preflop[i]["action"] in ("call", "bet", "raise") for i in seat_pre)
    pfr = any(preflop[i]["action"] in ("bet", "raise") for i in seat_pre)
    limit = seat_pre[0] if seat_pre else len(preflop)
    threebet_opp = any(a["action"] == "raise" and a["seat"] != seat
                       for a in preflop[:limit])
    # A 3-bet is the seat's first preflop raise made after another seat raised,
    # and only when the seat had the opportunity (threebet implies threebet_opp).
    # Exactly one raise (by another seat) must precede the seat's first raise:
    # two or more earlier raises make it a 4-bet or later, not a 3-bet.
    threebet = False
    first_own_raise = next((i for i in seat_pre if preflop[i]["action"] == "raise"), None)
    if first_own_raise is not None:
        raises_before = [j for j in range(first_own_raise)
                         if preflop[j]["action"] == "raise"]
        threebet = (len(raises_before) == 1
                    and preflop[raises_before[0]]["seat"] != seat
                    and threebet_opp)
    # 4-bet: the seat's raise made with exactly two raises already on the board
    # (its own opening raise counts, so opener 4-bets and cold 4-bets both match).
    # Opportunity: the seat acts while exactly two raises stand, i.e. it can still
    # 4-bet.  A decision facing three or more raises (a 5-bet spot) is not one.
    # Raise counts only grow, so at most one raise and one opportunity per hand.
    raises_so_far = 0
    fourbet = fourbet_opp = False
    for act in preflop:
        if act["seat"] == seat:
            if raises_so_far == 2:
                fourbet_opp = True
            if act["action"] == "raise" and raises_so_far == 2:
                fourbet = True
        if act["action"] == "raise":
            raises_so_far += 1
    postflop = [a for a in hand.actions if a["street"] != "preflop" and a["seat"] == seat]
    saw_flop = (not folded_pre) and len(hand.board) >= 3
    return {
        "vpip": vpip, "pfr": pfr,
        "threebet": threebet, "threebet_opp": threebet_opp,
        "fourbet": fourbet, "fourbet_opp": fourbet_opp,
        "agg": sum(1 for a in postflop if a["action"] in ("bet", "raise")),
        "calls": sum(1 for a in postflop if a["action"] == "call"),
        "passive_other": sum(1 for a in postflop if a["action"] in ("check", "fold")),
        "saw_flop": saw_flop,
        "showdown": seat in hand.showdown,
        "won": hand.net.get(seat, 0) > 0,
        "net_bb": _net_bb(hand, seat),
    }


def _pct(numer: int, denom: int) -> Optional[float]:
    return round(100.0 * numer / denom, 2) if denom else None


def _nearest_rank(sorted_values: Sequence[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    rank = max(1, math.ceil(pct / 100.0 * len(sorted_values)))
    return sorted_values[rank - 1]


def bootstrap_bb_per_100_ci(values_bb: Sequence[float], resamples: int,
                            rng: random.Random) -> Tuple[Optional[float], Optional[float]]:
    """95% bootstrap CI for bb/100 across hands (None when too few hands)."""
    count = len(values_bb)
    if count < 2 or resamples <= 0:
        return None, None
    means = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(count):
            total += values_bb[rng.randrange(count)]
        means.append(100.0 * total / count)
    means.sort()
    return (round(_nearest_rank(means, 2.5), 2), round(_nearest_rank(means, 97.5), 2))


def seat_metrics(hands: Sequence[Hand], seat: str, bootstrap: int,
                 rng: random.Random) -> Dict[str, Any]:
    """Every per-seat poker metric the report needs."""
    dealt = [h for h in hands if seat in h.seats]
    facts = [hand_seat_facts(h, seat) for h in dealt]
    count = len(dealt)
    values = [f["net_bb"] for f in facts]
    net_chips = sum(h.net.get(seat, 0) for h in dealt)
    net_bb = sum(values)
    bb_100 = round(100.0 * net_bb / count, 2) if count else None
    ci_low, ci_high = bootstrap_bb_per_100_ci(values, bootstrap, rng)
    sd_facts = [f for f in facts if f["showdown"]]
    nsd_facts = [f for f in facts if not f["showdown"]]
    flop_seen = sum(1 for f in facts if f["saw_flop"])
    sd_after_flop = sum(1 for f in sd_facts if f["saw_flop"])
    sd_net = sum(f["net_bb"] for f in sd_facts)
    sd_bb_100 = round(100.0 * sd_net / count, 2) if count else None
    # Chip-unit totals in bb: the showdown share is rounded once and the
    # non-showdown share takes the residual, so the two always sum to the total.
    total_net_bb = round(net_bb, 2)
    sd_net_bb = round(sd_net, 2)
    nsd_net_bb = round(total_net_bb - sd_net_bb, 2)
    nsd_net = sum(f["net_bb"] for f in nsd_facts)
    agg = sum(f["agg"] for f in facts)
    calls = sum(f["calls"] for f in facts)
    passive_other = sum(f["passive_other"] for f in facts)
    threebet_n = sum(1 for f in facts if f["threebet"])
    threebet_opps = sum(1 for f in facts if f["threebet_opp"])
    fourbet_n = sum(1 for f in facts if f["fourbet"])
    fourbet_opps = sum(1 for f in facts if f["fourbet_opp"])
    return {
        "hands": count,
        "net_chips": net_chips,
        "net_bb": total_net_bb,
        "bb_per_100": bb_100,
        "bb_per_100_ci95": [ci_low, ci_high],
        "win_pct": _pct(sum(1 for f in facts if f["won"]), count),
        "vpip_pct": _pct(sum(1 for f in facts if f["vpip"]), count),
        "pfr_pct": _pct(sum(1 for f in facts if f["pfr"]), count),
        "threebet_pct": _pct(threebet_n, threebet_opps),
        "threebet_count": threebet_n,
        "threebet_opportunities": threebet_opps,
        "fourbet_pct": _pct(fourbet_n, fourbet_opps),
        "fourbet_count": fourbet_n,
        "fourbet_opportunities": fourbet_opps,
        "af": round(agg / calls, 2) if calls else None,
        "afq_pct": _pct(agg, agg + calls + passive_other),
        "postflop_aggressions": agg,
        "postflop_calls": calls,
        "postflop_checks_folds": passive_other,
        "saw_flop_hands": flop_seen,
        "showdowns": len(sd_facts),
        "wtsd_pct": _pct(sd_after_flop, flop_seen),
        # The non-showdown rate takes the rounding residual so the two published
        # rates sum exactly to bb_per_100 (rounding each side separately drifts).
        "showdown_bb_per_100": sd_bb_100,
        "non_showdown_bb_per_100": None if bb_100 is None else round(bb_100 - sd_bb_100, 2),
        "showdown_hands": len(sd_facts),
        "non_showdown_hands": len(nsd_facts),
        "showdown_net_bb": sd_net_bb,
        "non_showdown_net_bb": nsd_net_bb,
    }


def head_to_head(hands: Sequence[Hand], inkling: str, human: str) -> Dict[str, Any]:
    """Shared-hand comparison of Inkling against one human seat."""
    shared = [h for h in hands if inkling in h.seats and human in h.seats]
    count = len(shared)
    ink_bb = sum(_net_bb(h, inkling) for h in shared)
    hum_bb = sum(_net_bb(h, human) for h in shared)
    both_sd = [h for h in shared if inkling in h.showdown and human in h.showdown]
    ink_sd_edge = sum(1 for h in both_sd if h.net.get(inkling, 0) > h.net.get(human, 0))
    hum_sd_edge = sum(1 for h in both_sd if h.net.get(human, 0) > h.net.get(inkling, 0))
    return {
        "inkling": inkling,
        "human": human,
        "shared_hands": count,
        "inkling_net_bb": round(ink_bb, 2),
        "human_net_bb": round(hum_bb, 2),
        "inkling_minus_human_bb_per_100": round(100.0 * (ink_bb - hum_bb) / count, 2)
        if count else None,
        "both_showdown_hands": len(both_sd),
        "inkling_showdown_edge_hands": ink_sd_edge,
        "human_showdown_edge_hands": hum_sd_edge,
    }


# ---------------------------------------------------------------------------
# Inkling live diagnostics
# ---------------------------------------------------------------------------


def _decision_category(action: str) -> str:
    return DECISION_CATEGORY.get(action, action)


def _entropy_bits(counts: Dict[str, int]) -> float:
    total = sum(counts.values())
    if total == 0:
        return 0.0
    entropy = 0.0
    for count in counts.values():
        if count:
            p = count / total
            entropy -= p * math.log2(p)
    return round(entropy, 3)


def _is_timeout(reason: str) -> bool:
    lowered = reason.lower()
    return any(marker in lowered for marker in TIMEOUT_REASON_MARKERS)


def _is_illegal(reason: str) -> bool:
    lowered = reason.lower()
    return not _is_timeout(reason) and any(
        marker in lowered for marker in ILLEGAL_REASON_MARKERS)


def inkling_diagnostics(hands: Sequence[Hand], inkling_seats: Sequence[str]) -> Dict[str, Any]:
    """Latency, fallback/timeout/repair, action mix and entropy per Inkling seat."""
    out: Dict[str, Any] = {}
    for seat in inkling_seats:
        decisions = [d for h in hands for d in h.decisions if d.get("seat") == seat]
        if not decisions:
            out[seat] = {"available": False, "decisions": 0}
            continue
        total = len(decisions)
        timed = [d for d in decisions if d.get("latency_ms") is not None]
        latencies = sorted(float(d["latency_ms"]) for d in timed)
        fallbacks = [d for d in decisions if d.get("fallback")]
        timeouts = [d for d in fallbacks if _is_timeout(str(d.get("reason", "")))]
        illegal = [d for d in fallbacks if _is_illegal(str(d.get("reason", "")))]
        repaired = [d for d in decisions
                    if int(d.get("strategy_rejected", 0) or 0) > 0 or _is_illegal(
                        str(d.get("reason", "")))]
        mix: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        overall: Dict[str, int] = defaultdict(int)
        for d in decisions:
            street = str(d.get("street") or "unknown")
            category = _decision_category(str(d.get("action", "")))
            mix[street][category] += 1
            overall[category] += 1
        out[seat] = {
            "available": True,
            "decisions": total,
            "latency_samples": len(latencies),
            "latency_missing": total - len(latencies),
            # None (not 0) when no decision carried latency_ms, so reports say n/a.
            "latency_ms": None if not latencies else {
                "p50": round(_nearest_rank(latencies, 50), 1),
                "p95": round(_nearest_rank(latencies, 95), 1),
                "max": round(latencies[-1], 1),
                "mean": round(sum(latencies) / len(latencies), 1),
            },
            "fallbacks": len(fallbacks),
            "fallback_rate_pct": _pct(len(fallbacks), total),
            "timeouts": len(timeouts),
            "timeout_rate_pct": _pct(len(timeouts), total),
            "illegal_fallbacks": len(illegal),
            "repaired_decisions": len(repaired),
            "repair_rate_pct": _pct(len(repaired), total),
            "action_mix": {st: dict(sorted(counts.items()))
                           for st, counts in sorted(mix.items())},
            "action_entropy_bits": {st: _entropy_bits(counts)
                                    for st, counts in sorted(mix.items())},
            "overall_action_mix": dict(sorted(overall.items())),
            "overall_action_entropy_bits": _entropy_bits(overall),
        }
    return out


# ---------------------------------------------------------------------------
# Biggest pots, notable hands
# ---------------------------------------------------------------------------


def _hand_strength_category(hand: Hand, seat: str) -> Optional[int]:
    hole = hand.holes.get(seat)
    if not hole or len(hand.board) + len(hole) < 5:
        return None
    cards = [arena.parse_card(c) for c in [*hole, *hand.board]]
    category, _ = arena.evaluate_hand(cards)
    return category


def _pot_row(hand: Hand, bb_scale: int) -> Dict[str, Any]:
    winners = [{"seat": seat, "won_bb": round(amount / bb_scale, 2)}
               for seat, amount in sorted(hand.won.items()) if amount > 0]
    return {
        "hand": hand.number,
        "pot_bb": round(hand.pot / bb_scale, 2),
        "board": " ".join(hand.board),
        "showdown": list(hand.showdown),
        "winners": winners,
        "holes": {seat: list(cards) for seat, cards in sorted(hand.holes.items())},
    }


def biggest_pots(hands: Sequence[Hand], top: int) -> List[Dict[str, Any]]:
    ranked = sorted(hands, key=lambda h: (-h.pot, h.number))
    return [_pot_row(h, h.big_blind) for h in ranked[:top] if h.pot > 0]


def seat_biggest_swings(hands: Sequence[Hand], seats: Sequence[str],
                        top: int) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    """Per seat: largest winning and losing hands, ranked by net chips (in bb).

    Net is used for both sides: gross collected chips would count the seat's
    own investment as a win.
    """
    out: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for seat in seats:
        dealt = [h for h in hands if seat in h.seats]
        won_sorted = sorted((h for h in dealt if h.net.get(seat, 0) > 0),
                            key=lambda h: (-h.net.get(seat, 0), h.number))
        lost_sorted = sorted((h for h in dealt if h.net.get(seat, 0) < 0),
                             key=lambda h: (h.net.get(seat, 0), h.number))
        out[seat] = {
            "biggest_wins": [_swing_row(h, seat, h.net.get(seat, 0)) for h in won_sorted[:top]],
            "biggest_losses": [_swing_row(h, seat, h.net.get(seat, 0))
                               for h in lost_sorted[:top]],
        }
    return out


def _swing_row(hand: Hand, seat: str, net_chips: int) -> Dict[str, Any]:
    """One swing; ``amount_bb`` is signed net for the seat (wins +, losses -)."""
    return {"hand": hand.number, "amount_bb": round(net_chips / hand.big_blind, 2),
            "board": " ".join(hand.board),
            "showdown": seat in hand.showdown,
            "hole": list(hand.holes[seat]) if seat in hand.holes else None}


def notable_inkling_hands(hands: Sequence[Hand], inkling_seats: Sequence[str],
                          limit: int) -> List[Dict[str, Any]]:
    """Bluffs, hero calls, timeouts and repairs for Inkling, for post-match review."""
    rows: List[Dict[str, Any]] = []
    for hand in hands:
        for seat in inkling_seats:
            if seat not in hand.seats:
                continue
            labels: List[str] = []
            seat_decisions = [d for d in hand.decisions if d.get("seat") == seat]
            if any(d.get("fallback") and _is_timeout(str(d.get("reason", "")))
                   for d in seat_decisions):
                labels.append("timeout")
            elif any(d.get("fallback") for d in seat_decisions):
                labels.append("fallback")
            if any(int(d.get("strategy_rejected", 0) or 0) > 0 or _is_illegal(
                    str(d.get("reason", ""))) for d in seat_decisions):
                labels.append("repair")
            category = _hand_strength_category(hand, seat)
            weak = category is not None and category <= 1
            won = hand.won.get(seat, 0) > 0
            postflop_aggr = any(a["seat"] == seat and a["street"] != "preflop"
                                and a["action"] in ("bet", "raise") for a in hand.actions)
            if weak and postflop_aggr:
                labels.append("bluff_won" if won else "bluff_lost")
            if weak and _river_call_vs_bet(hand, seat):
                labels.append("hero_call_won" if won else "hero_call_lost")
            if labels:
                rows.append({
                    "hand": hand.number, "seat": seat, "labels": labels,
                    "net_bb": round(_net_bb(hand, seat), 2),
                    "pot_bb": round(hand.pot / hand.big_blind, 2),
                    "board": " ".join(hand.board),
                    "showdown": seat in hand.showdown,
                    "hole": list(hand.holes[seat]) if seat in hand.holes else None,
                    "fallback_decisions": sum(1 for d in seat_decisions
                                             if d.get("fallback")),
                })
    rows.sort(key=lambda r: (-abs(r["net_bb"]), r["hand"]))
    return rows[:limit]


def _river_call_vs_bet(hand: Hand, seat: str) -> bool:
    """True when ``seat`` called a river bet or raise from another seat."""
    last_aggressor: Optional[str] = None
    for act in hand.actions:
        if act["street"] != "river":
            continue
        if act["action"] in ("bet", "raise"):
            last_aggressor = act["seat"]
        elif act["action"] == "call" and act["seat"] == seat and last_aggressor not in (None, seat):
            return True
    return False


# ---------------------------------------------------------------------------
# Analysis assembly
# ---------------------------------------------------------------------------


def build_analysis(loaded: LoadedSession, roles: SeatRoles, *, public_only: bool,
                   bootstrap: int, top: int, notable_max: int, seed: int) -> Dict[str, Any]:
    hands = loaded.hands
    rng = random.Random(seed)
    seats: List[str] = []
    for hand in hands:
        for seat in hand.seats:
            if seat not in seats:
                seats.append(seat)
    metrics = {seat: seat_metrics(hands, seat, bootstrap, rng) for seat in seats}
    role_of = {seat: ("inkling" if seat in roles.inkling else
                      "human" if seat in roles.humans else "scripted")
               for seat in seats}
    h2h = [head_to_head(hands, ink, hum)
           for ink in roles.inkling for hum in roles.humans]
    big_blind = hands[0].big_blind
    blind_levels = sorted({h.big_blind for h in hands})
    if len(blind_levels) > 1:
        loaded.warnings.append(f"big blind varies across hands ({blind_levels}); "
                               "bb/100 normalises each hand by its own big blind")
    for seat, diag in inkling_diagnostics(hands, roles.inkling).items():
        if diag.get("latency_missing"):
            loaded.warnings.append(
                f"{seat}: {diag['latency_missing']} decision(s) had no latency_ms; "
                "excluded from latency percentiles")
    return {
        "schema": SCHEMA_VERSION,
        "generated": datetime.now(timezone.utc).isoformat(),
        "privacy": {
            "mode": "public-only" if public_only else "operator",
            "hole_cards_included": "shown cards only" if public_only
            else "all dealt cards",
            "strategy_distributions_included": not public_only,
        },
        "sources": loaded.sources,
        "warnings": list(loaded.warnings),
        "hands": len(hands),
        "big_blind_chips": big_blind,
        "stack_mode": loaded.summary.get("stack_mode"),
        "clock_timeouts": loaded.summary.get("clock_timeouts"),
        "roles": {"inkling": roles.inkling, "humans": roles.humans,
                  "scripted": roles.scripted, "inferred": roles.inferred},
        "seats": {seat: {"role": role_of[seat], **metrics[seat]} for seat in seats},
        "inkling_diagnostics": inkling_diagnostics(hands, roles.inkling),
        "head_to_head": h2h,
        "biggest_pots": biggest_pots(hands, top),
        "seat_swings": seat_biggest_swings(hands, seats, top),
        "notable_inkling_hands": notable_inkling_hands(hands, roles.inkling, notable_max),
    }


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------


def _fmt(value: Any, suffix: str = "") -> str:
    if value is None:
        return "n/a"
    return f"{value}{suffix}"


def _render_markdown(analysis: Dict[str, Any]) -> str:
    privacy = analysis["privacy"]
    lines: List[str] = [
        "# Live Table Match Report",
        "",
        f"- Generated: {analysis['generated']}",
        f"- Hands analysed: {analysis['hands']} "
        f"(big blind {analysis['big_blind_chips']} chips, "
        f"stack mode {analysis.get('stack_mode') or 'n/a'})",
        f"- Privacy: {privacy['mode']} (hole cards: {privacy['hole_cards_included']})",
        f"- Inkling seats: {', '.join(analysis['roles']['inkling']) or 'none'}",
        f"- Human seats: {', '.join(analysis['roles']['humans']) or 'none'}",
        f"- Scripted seats: {', '.join(analysis['roles']['scripted']) or 'none'}",
    ]
    if analysis.get("clock_timeouts") is not None:
        lines.append(f"- Human shot-clock timeouts: {analysis['clock_timeouts']}")
    if analysis["warnings"]:
        lines += ["", "## Data warnings", ""]
        lines += [f"- {warning}" for warning in analysis["warnings"]]

    lines += [
        "", "## Seat results", "",
        "| Seat | Role | Hands | Net (bb) | bb/100 | 95% CI | W% | VPIP | PFR | "
        "3-bet | 4-bet | AF | AFq | WTSD | Showdown bb/100 | Non-showdown bb/100 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for seat, row in analysis["seats"].items():
        ci = row["bb_per_100_ci95"]
        ci_txt = "n/a" if ci[0] is None else f"[{ci[0]}, {ci[1]}]"
        lines.append(
            f"| {seat} | {row['role']} | {row['hands']} | {row['net_bb']:+.1f} | "
            f"{_fmt(row['bb_per_100'])} | {ci_txt} | {_fmt(row['win_pct'], '%')} | "
            f"{_fmt(row['vpip_pct'], '%')} | {_fmt(row['pfr_pct'], '%')} | "
            f"{_fmt(row['threebet_pct'], '%')} | {_fmt(row['fourbet_pct'], '%')} | "
            f"{_fmt(row['af'])} | "
            f"{_fmt(row['afq_pct'], '%')} | "
            f"{_fmt(row['wtsd_pct'], '%')} | {_fmt(row['showdown_bb_per_100'])} | "
            f"{_fmt(row['non_showdown_bb_per_100'])} |")

    diagnostics = analysis["inkling_diagnostics"]
    lines += ["", "## Inkling live diagnostics", ""]
    if not diagnostics:
        lines.append("No Inkling seats in this session.")
    for seat, diag in diagnostics.items():
        lines.append(f"### {seat}")
        lines.append("")
        if not diag.get("available"):
            lines.append("No decision telemetry (PokerStars input or no Inkling "
                         "decisions logged).")
            lines.append("")
            continue
        lat = diag["latency_ms"]
        lat_txt = ("n/a (no latency_ms logged)" if lat is None else
                   f"p50 {lat['p50']} | p95 {lat['p95']} | max {lat['max']} | "
                   f"mean {lat['mean']}")
        lines += [
            f"- Decisions: {diag['decisions']}",
            f"- Latency (ms): {lat_txt}",
            f"- Timeouts: {diag['timeouts']} ({_fmt(diag['timeout_rate_pct'], '%')}) | "
            f"Fallbacks: {diag['fallbacks']} ({_fmt(diag['fallback_rate_pct'], '%')}) | "
            f"Illegal fallbacks: {diag['illegal_fallbacks']}",
            f"- Illegal-action repairs: {diag['repaired_decisions']} "
            f"({_fmt(diag['repair_rate_pct'], '%')})",
            f"- Action entropy (bits, all streets): {diag['overall_action_entropy_bits']}",
            "",
            "| Street | Actions (count) | Entropy (bits) |",
            "|---|---|---|",
        ]
        for street, counts in diag["action_mix"].items():
            mix_txt = ", ".join(f"{k} {v}" for k, v in counts.items())
            lines.append(f"| {street} | {mix_txt} | "
                         f"{diag['action_entropy_bits'][street]} |")
        lines.append("")

    lines += ["## Head-to-head (Inkling vs each human seat)", ""]
    if analysis["head_to_head"]:
        lines += [
            "Shared-hand comparison: both seats dealt in the same hand. Net is "
            "per hand, so it is not zero-sum across multi-way pots.", "",
            "| Inkling | Human | Shared hands | Inkling bb | Human bb | "
            "Inkling - human bb/100 | Both at showdown | Showdown edge (Ink / Human) |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for row in analysis["head_to_head"]:
            lines.append(
                f"| {row['inkling']} | {row['human']} | {row['shared_hands']} | "
                f"{row['inkling_net_bb']:+.1f} | {row['human_net_bb']:+.1f} | "
                f"{_fmt(row['inkling_minus_human_bb_per_100'])} | "
                f"{row['both_showdown_hands']} | "
                f"{row['inkling_showdown_edge_hands']} / "
                f"{row['human_showdown_edge_hands']} |")
    else:
        lines.append("Needs at least one Inkling seat and one human seat.")

    lines += ["", "## Biggest pots", ""]
    if analysis["biggest_pots"]:
        lines += ["| Hand | Pot (bb) | Board | Winners (bb) | Showdown |",
                  "|---|---|---|---|---|"]
        for pot in analysis["biggest_pots"]:
            winners = ", ".join(f"{w['seat']} +{w['won_bb']}" for w in pot["winners"])
            lines.append(f"| #{pot['hand']} | {pot['pot_bb']} | {pot['board'] or '-'} | "
                         f"{winners or '-'} | {', '.join(pot['showdown']) or '-'} |")
    else:
        lines.append("No pots recorded.")

    lines += ["", "## Largest swings per seat", ""]
    lines += ["| Seat | Biggest win (hand, bb) | Biggest loss (hand, bb) |",
              "|---|---|---|"]
    for seat, swings in analysis["seat_swings"].items():
        wins = swings["biggest_wins"]
        losses = swings["biggest_losses"]
        win_txt = f"#{wins[0]['hand']}, {wins[0]['amount_bb']:+}" if wins else "-"
        loss_txt = f"#{losses[0]['hand']}, {losses[0]['amount_bb']:+}" if losses else "-"
        lines.append(f"| {seat} | {win_txt} | {loss_txt} |")

    lines += ["", "## Notable Inkling hands", ""]
    if analysis["notable_inkling_hands"]:
        lines += ["| Hand | Seat | Labels | Net (bb) | Board | Showdown | Hole |",
                  "|---|---|---|---|---|---|---|"]
        for row in analysis["notable_inkling_hands"]:
            hole = " ".join(row["hole"]) if row["hole"] else "hidden"
            lines.append(
                f"| #{row['hand']} | {row['seat']} | {', '.join(row['labels'])} | "
                f"{row['net_bb']:+.1f} | {row['board'] or '-'} | "
                f"{'yes' if row['showdown'] else 'no'} | {hole} |")
    else:
        lines.append("No bluffs, hero calls, timeouts or repairs found.")

    lines += [
        "", "## Method notes", "",
        "- bb/100 uses each hand's own big blind; the 95% CI is a seeded bootstrap "
        "over hands.",
        "- Blueline (showdown) and redline (non-showdown) bb/100 add up to the total.",
        "- Chip conservation is checked per hand: nets sum to zero (no rake) and "
        "collected chips equal the pot. Violations appear under data warnings.",
        "- Bluff and hero-call labels need a known hole card. In public-only "
        "mode that is only a card shown at showdown.",
        "",
    ]
    return "\n".join(lines)


def write_outputs(out_dir: Path, analysis: Dict[str, Any]) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "analysis.json"
    md_path = out_dir / "report.md"
    json_path.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    md_path.write_text(_render_markdown(analysis), encoding="utf-8")
    return json_path, md_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0 (got {value})")
    return value


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze a live_table_arena session (single or multi-human).")
    parser.add_argument("session", type=Path,
                        help="session directory (with session.jsonl) or a JSONL file")
    parser.add_argument("--hh", type=Path, default=None,
                        help="optional PokerStars hand history to cross-check/use")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="output directory (default: <session>/analysis)")
    parser.add_argument("--public-only", action="store_true",
                        help="redact every hole card that was not shown at showdown")
    parser.add_argument("--inkling-seat", action="append", default=[],
                        help="force a seat to be Inkling (repeatable)")
    parser.add_argument("--human-seats", default="",
                        help="comma-separated human seat names (overrides summary)")
    parser.add_argument("--top", type=_non_negative_int, default=DEFAULT_TOP,
                        help="rows per top-N table (default 10)")
    parser.add_argument("--notable-max", type=_non_negative_int, default=DEFAULT_NOTABLE_MAX,
                        help="max notable Inkling hands (default 25)")
    parser.add_argument("--bootstrap", type=_non_negative_int, default=DEFAULT_BOOTSTRAP,
                        help="bootstrap resamples for bb/100 CI (default 2000)")
    parser.add_argument("--seed", type=int, default=0, help="bootstrap RNG seed")
    return parser


def analyze(session: Path, *, hh: Optional[Path] = None, public_only: bool = False,
            inkling_seats: Sequence[str] = (), human_seats: Sequence[str] = (),
            top: int = DEFAULT_TOP, notable_max: int = DEFAULT_NOTABLE_MAX,
            bootstrap: int = DEFAULT_BOOTSTRAP, seed: int = 0) -> Dict[str, Any]:
    loaded = load_session(session, hh, public_only)
    roles = resolve_roles(loaded.hands, loaded.summary, inkling_seats, human_seats)
    loaded.warnings.extend(roles.warnings)
    if not roles.inkling:
        loaded.warnings.append("no Inkling seat found; Inkling sections are empty")
    return build_analysis(loaded, roles, public_only=public_only, bootstrap=bootstrap,
                          top=top, notable_max=notable_max, seed=seed)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    session = args.session
    default_dir = "analysis_public" if args.public_only else "analysis"
    base = session if session.is_dir() else session.parent
    out_dir = args.out_dir or (base / default_dir)
    human_list = [s.strip() for s in args.human_seats.split(",") if s.strip()]
    try:
        analysis = analyze(session, hh=args.hh, public_only=args.public_only,
                           inkling_seats=args.inkling_seat, human_seats=human_list,
                           top=args.top, notable_max=args.notable_max,
                           bootstrap=args.bootstrap, seed=args.seed)
    except (NoHandsError, HandParseError, OSError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    json_path, md_path = write_outputs(out_dir, analysis)
    print(f"analysed {analysis['hands']} hands -> {json_path} and {md_path}")
    for warning in analysis["warnings"]:
        print(f"warning: {warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
