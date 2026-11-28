#!/usr/bin/env python3
"""Phase 3: live human-vs-Inkling elite-table arena (CLI + local web UI).

Goal #3 of the project is to sit our fine-tuned local Inkling model at a real
poker table against elite human players and measure how it matches up.  This
module is the live-play harness for exactly that:

* A complete, dependency-free (Python stdlib only) No-Limit Texas Hold'em
  engine supporting heads-up (HUNL) and 6-max play, with an exact 7-card hand
  evaluator (wheel straights included), split pots, and side pots for all-ins.
* Sliding-window HUD stats (VPIP / PFR / 3-bet / C-bet / WTSD / river
  fold-to-bet) tracked across hands and passed to Inkling as structured
  neuro-symbolic facts together with hand strength, pot odds and SPR.
* A live Inkling client that speaks the OpenAI-compatible
  ``/v1/chat/completions`` protocol **strictly against a localhost endpoint**
  (cost guard: zsh.00 / zero external API calls), with a hard per-decision
  time bank, legal-action validation/canonicalisation, and a safe fallback
  (check if legal else fold) on timeout or malformed output.
* Two local-only interfaces: an interactive CLI (``--ui cli``) and a browser
  web UI (``--ui web --port 8765``) bound to 127.0.0.1 only.
* Session logging: resumable JSONL hand log, PokerStars-compatible hand
  history export for external solver/GTO review, and ``summary.json`` +
  ``report.md`` post-match elite evaluation (bb/100, all-in EV luck-adjusted
  bb/100, decision latency, timeout/fallback rate, HUD comparison).

Safety rules baked in (see ``training_guard.py``):

* The Inkling endpoint must be 127.0.0.1 / localhost / ::1 — enforced at
  client construction and again on every request.  Remote endpoints raise
  immediately, so no external API spend can ever happen (zsh.00).
* The web UI binds strictly to 127.0.0.1; it is never exposed to the network.

CLI usage::

    python experiments/live_table_arena.py --ui cli \\
        --endpoint http://127.0.0.1:8000 \\
        --model thinkingmachines/Inkling-2-Mini:peft:65536:free
    python experiments/live_table_arena.py --ui web --port 8765 \\
        --seats human,inkling,tight,loose_passive,lag,calling_station
Stochastic play (opt-in; default stays deterministic at temperature 0)::
    python experiments/live_table_arena.py --temperature 0.5 --top-p 0.9 \\
        --mixed-strategy --seed 7
Human shot clock (default 30s, 0 disables) and operator PokerStars export::
    python experiments/live_table_arena.py --shot-clock-secs 30 \\
        --export-pokerstars results/live_arena/hands.txt
"""

from __future__ import annotations

import argparse
import hmac
import itertools
import json
import math
import random
import re
import secrets
import select
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import parse_qs, urlparse

# Make sibling imports work both as a script and as a plain module import.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from training_guard import require_local_endpoint  # noqa: E402
import pokerstars_export  # noqa: E402

__all__ = [
    "RANK_CHARS",
    "SUIT_CHARS",
    "CATEGORY_NAMES",
    "make_deck",
    "parse_card",
    "card_str",
    "cards_str",
    "evaluate_hand",
    "best_hand",
    "hand_category_name",
    "hand_label",
    "strength_percentile",
    "LegalActionError",
    "Seat",
    "DecisionRecord",
    "Table",
    "HUDTracker",
    "hud_row",
    "build_facts",
    "InklingStats",
    "InklingClient",
    "extract_json_object",
    "ScriptedOpponent",
    "make_scripted_opponent",
    "JSONLHandLogger",
    "hand_to_pokerstars",
    "hand_to_evaluator_record",
    "viewer_safe_record",
    "nearest_rank_percentile",
    "write_summary_and_report",
    "ArenaConfig",
    "Arena",
    "build_web_server",
    "parse_cli_action",
    "parse_shot_clock",
    "read_hero_line",
    "build_arg_parser",
    "config_from_args",
    "main",
]

# ---------------------------------------------------------------------------
# Cards & hand evaluation
# ---------------------------------------------------------------------------

RANK_CHARS = "23456789TJQKA"
SUIT_CHARS = "cdhs"
RANK_TO_VALUE = {c: i + 2 for i, c in enumerate(RANK_CHARS)}  # 2..14

CATEGORY_NAMES = [
    "high_card",
    "pair",
    "two_pair",
    "three_of_a_kind",
    "straight",
    "flush",
    "full_house",
    "four_of_a_kind",
    "straight_flush",
]


def make_deck() -> List[Tuple[int, int]]:
    """A fresh 52-card deck as (rank_value, suit_index) tuples.

    Suit index follows SUIT_CHARS order (0=clubs, 1=diamonds, 2=hearts, 3=spades).
    """
    return [(r, s) for r in range(2, 15) for s in range(4)]


def parse_card(text: str) -> Tuple[int, int]:
    """Parse a card string like ``As`` / ``Td`` into (rank_value, suit_index)."""
    if not isinstance(text, str) or len(text) != 2:
        raise ValueError(f"bad card {text!r}")
    rank, suit = text[0].upper(), text[1].lower()
    if rank not in RANK_TO_VALUE or suit not in SUIT_CHARS:
        raise ValueError(f"bad card {text!r}")
    return RANK_TO_VALUE[rank], SUIT_CHARS.index(suit)


def card_str(card: Tuple[int, int]) -> str:
    """Format a (rank_value, suit_index) card as e.g. ``As``."""
    rank, suit = card
    return f"{RANK_CHARS[rank - 2]}{SUIT_CHARS[suit]}"


def cards_str(cards: Sequence[Tuple[int, int]]) -> str:
    return " ".join(card_str(c) for c in cards)


def _eval_five(cards: Sequence[Tuple[int, int]]) -> Tuple[int, Tuple[int, ...]]:
    """Exactly five cards -> (category, tiebreak tuple), higher is better.

    Categories: 0 high card, 1 pair, 2 two pair, 3 trips, 4 straight,
    5 flush, 6 full house, 7 quads, 8 straight flush.  The tiebreak tuple
    compares lexicographically so kickers resolve correctly.
    """
    if len(cards) != 5:
        raise ValueError("five cards required")
    ranks = sorted((c[0] for c in cards), reverse=True)
    is_flush = len({c[1] for c in cards}) == 1
    counts: Dict[int, int] = defaultdict(int)
    for r in ranks:
        counts[r] += 1
    # Groups sorted by (count, rank) descending: e.g. full house [(3,a),(2,b)].
    groups = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
    uniq = sorted(counts.keys(), reverse=True)

    # Straight detection (including the wheel A-2-3-4-5, which plays as a
    # five-high straight).
    straight_high = 0
    if len(uniq) == 5:
        if uniq[0] - uniq[4] == 4:
            straight_high = uniq[0]
        elif uniq == [14, 5, 4, 3, 2]:  # wheel
            straight_high = 5

    if is_flush and straight_high:
        return 8, (straight_high,)
    if groups[0][1] == 4:
        quad = groups[0][0]
        kicker = next(r for r in ranks if r != quad)
        return 7, (quad, kicker)
    if groups[0][1] == 3 and len(groups) > 1 and groups[1][1] == 2:
        return 6, (groups[0][0], groups[1][0])
    if is_flush:
        return 5, tuple(ranks)
    if straight_high:
        return 4, (straight_high,)
    if groups[0][1] == 3:
        trip = groups[0][0]
        kickers = [r for r in ranks if r != trip]
        return 3, (trip, kickers[0], kickers[1])
    if len(groups) > 1 and groups[0][1] == 2 and groups[1][1] == 2:
        hi, lo = groups[0][0], groups[1][0]
        if hi < lo:  # same count: groups are rank-ordered already
            hi, lo = lo, hi
        kicker = next(r for r in ranks if r != hi and r != lo)
        return 2, (hi, lo, kicker)
    if groups[0][1] == 2:
        pair = groups[0][0]
        kickers = [r for r in ranks if r != pair]
        return 1, (pair, kickers[0], kickers[1], kickers[2])
    return 0, tuple(ranks)


def best_hand(
    cards: Sequence[Tuple[int, int]],
) -> Tuple[int, Tuple[int, ...], List[Tuple[int, int]]]:
    """Best 5-card hand out of 5-7 cards -> (category, tiebreak, best_five)."""
    if not 5 <= len(cards) <= 7:
        raise ValueError("need 5-7 cards")
    best: Optional[Tuple[int, Tuple[int, ...]]] = None
    best_five: List[Tuple[int, int]] = []
    for combo in itertools.combinations(cards, 5):
        value = _eval_five(combo)
        if best is None or value > best:
            best = value
            best_five = list(combo)
    assert best is not None
    return best[0], best[1], best_five


def evaluate_hand(cards: Sequence[Tuple[int, int]]) -> Tuple[int, Tuple[int, ...]]:
    """Evaluate 5-7 cards -> (category, tiebreak).  Equal hands compare equal."""
    cat, tb, _ = best_hand(cards)
    return cat, tb


def hand_category_name(category: int) -> str:
    return CATEGORY_NAMES[category]


def hand_label(cards: Sequence[Tuple[int, int]]) -> str:
    cat, tb, _ = best_hand(list(cards))
    return f"{CATEGORY_NAMES[cat]}:{','.join(str(x) for x in tb)}"


def strength_percentile(
    hole: Sequence[Tuple[int, int]],
    board: Sequence[Tuple[int, int]],
    trials: int = 200,
    rng: Optional[random.Random] = None,
) -> float:
    """Monte-Carlo equity of ``hole`` vs one uniform random opponent hand.

    Partial boards are supported (the remaining board is dealt at random).
    Deterministic when an ``rng`` is supplied.  This is a cheap heuristic
    signal for the neuro-symbolic facts and the scripted bots, not a solver.
    """
    rng = rng or random.Random(0)
    known = set(hole) | set(board)
    deck = [c for c in make_deck() if c not in known]
    need_board = 5 - len(board)
    wins = 0.0
    for _ in range(trials):
        rng.shuffle(deck)
        if need_board:
            run_board = list(board) + deck[:need_board]
            opp = deck[need_board:need_board + 2]
        else:
            run_board = list(board)
            opp = deck[:2]
        mine = evaluate_hand(list(hole) + run_board)
        theirs = evaluate_hand(list(opp) + run_board)
        if mine > theirs:
            wins += 1.0
        elif mine == theirs:
            wins += 0.5
    return wins / trials


# ---------------------------------------------------------------------------
# Betting engine
# ---------------------------------------------------------------------------

STREETS = ("preflop", "flop", "turn", "river")


class LegalActionError(ValueError):
    """Raised when an action is illegal in the current spot."""


@dataclass
class Seat:
    """One player at the table."""

    name: str
    kind: str = "human"  # human | inkling | scripted
    script: Optional[str] = None  # tight | loose_passive | lag | calling_station
    stack: int = 0
    hole: List[Tuple[int, int]] = field(default_factory=list)
    folded: bool = False
    all_in: bool = False
    bet_this_street: int = 0  # chips already in front this street
    total_contrib: int = 0  # chips committed this hand (all streets)
    has_acted_this_street: bool = False
    start_stack: int = 0  # stack before this hand's blinds (for net results)

    def reset_for_hand(self, stack: int) -> None:
        self.stack = stack
        self.start_stack = stack  # captured before any blind is posted
        self.hole = []
        self.folded = False
        self.all_in = False
        self.bet_this_street = 0
        self.total_contrib = 0
        self.has_acted_this_street = False

    @property
    def active(self) -> bool:
        return not self.folded and not self.all_in


@dataclass
class DecisionRecord:
    """One Inkling decision (or fallback), with telemetry."""

    seat: str
    street: str
    action: str
    amount: Optional[int]
    latency_ms: float
    fallback: bool = False
    reason: str = ""
    raw: str = ""
    # Mixed-strategy audit fields: the legal, renormalised proposal the action
    # was sampled from (None for single-action replies), how many proposed
    # entries were discarded as illegal/malformed, and whether the action came
    # from sampling a distribution.
    strategy: Optional[List[Dict[str, Any]]] = None
    strategy_rejected: int = 0
    sampled: bool = False


class Table:
    """A No-Limit Hold'em table (heads-up or up to 6-max).

    The engine keeps an event ``history`` per hand for logging/export, tracks
    per-hand stat events for the HUD tracker, and supports deterministic
    shuffling via a supplied ``random.Random``.
    """

    def __init__(
        self,
        seats: List[Seat],
        small_blind: int = 50,
        big_blind: int = 100,
        starting_stack: int = 10000,
        stack_mode: str = "reset",  # reset | cash
        rng: Optional[random.Random] = None,
        button: int = 0,
    ) -> None:
        if not 2 <= len(seats) <= 6:
            raise ValueError("table needs 2-6 seats")
        for seat in seats:
            if seat.stack <= 0:
                seat.stack = starting_stack
        self.seats = seats
        self.small_blind = small_blind
        self.big_blind = big_blind
        self.starting_stack = starting_stack
        self.stack_mode = stack_mode
        self.rng = rng or random.Random()
        self.button = button % len(seats)
        # Per-hand state:
        self.hand_number = 0
        self.deck: List[Tuple[int, int]] = []
        self.board: List[Tuple[int, int]] = []
        self.street: str = "idle"
        self.current_bet = 0
        self.last_raise_size = big_blind
        self.min_raise_to = big_blind * 2
        self.needs_action: set = set()
        self.capped: set = set()  # may only call/fold (short all-in rule)
        self.history: List[Dict[str, Any]] = []
        self.stat_events: Dict[int, set] = {}
        self.allin_locked = False
        self.pot_at_allin_lock = 0
        self.board_at_lock: List[Tuple[int, int]] = []
        self.showdown_results: List[Dict[str, Any]] = []
        # Seats whose hole cards are public: only seats contesting a showdown.
        self.revealed_seats: set = set()
        # Per-pot award ledger for the hand (feeds the PokerStars export).
        self.pot_awards: List[Dict[str, Any]] = []
        self.hand_over = False

    # -- helpers ------------------------------------------------------------

    def n(self) -> int:
        return len(self.seats)

    def seat_after(self, idx: int) -> int:
        return (idx + 1) % self.n()

    def active_seats(self) -> List[int]:
        return [i for i, s in enumerate(self.seats) if not s.folded]

    def can_act_seats(self) -> List[int]:
        return [i for i, s in enumerate(self.seats) if s.active]

    def pot_total(self) -> int:
        return sum(s.total_contrib for s in self.seats)

    def _idx_by_name(self, name: str) -> Optional[int]:
        for i, s in enumerate(self.seats):
            if s.name == name:
                return i
        return None

    def _order_from(self, start: int) -> List[int]:
        return [(start + k) % self.n() for k in range(self.n())]

    # -- hand lifecycle ------------------------------------------------------

    def start_hand(self) -> None:
        """Deal a new hand (blinds, hole cards) and set up preflop action."""
        self.hand_number += 1
        for seat in self.seats:
            stack = self.starting_stack if self.stack_mode == "reset" \
                else seat.stack
            if stack < self.big_blind:  # busted in cash mode -> rebuy
                stack = self.starting_stack
            seat.reset_for_hand(stack)
        self.deck = make_deck()
        self.rng.shuffle(self.deck)
        self.board = []
        self.street = "preflop"
        self.current_bet = 0
        self.last_raise_size = self.big_blind
        self.min_raise_to = self.big_blind * 2
        self.needs_action = set()
        self.capped = set()
        self.history = [{
            "type": "hand_start", "hand": self.hand_number,
            "button": self.seats[self.button].name,
        }]
        self.stat_events = {i: set() for i in range(self.n())}
        self.allin_locked = False
        self.pot_at_allin_lock = 0
        self.board_at_lock = []
        self.showdown_results = []
        self.revealed_seats = set()
        self.pot_awards = []
        self.hand_over = False

        for seat in self.seats:
            seat.hole = [self.deck.pop(), self.deck.pop()]

        # Blinds (heads-up: the button posts the small blind).
        if self.n() == 2:
            sb_seat, bb_seat = self.button, self.seat_after(self.button)
        else:
            sb_seat = self.seat_after(self.button)
            bb_seat = self.seat_after(sb_seat)
        self._post(sb_seat, self.small_blind)
        self._post(bb_seat, self.big_blind)
        self.current_bet = self.big_blind
        self.history.append({
            "type": "blinds",
            "sb": self.seats[sb_seat].name,
            "bb": self.seats[bb_seat].name,
            "sb_amount": self.seats[sb_seat].bet_this_street,
            "bb_amount": self.seats[bb_seat].bet_this_street,
        })
        # Preflop: everyone who can still act must act (an all-in blind
        # poster is excluded automatically).
        self.needs_action = set(self.can_act_seats())
        self._first_to_act = self.button if self.n() == 2 \
            else self.seat_after(bb_seat)

    def _post(self, seat_idx: int, amount: int) -> None:
        seat = self.seats[seat_idx]
        amount = min(amount, seat.stack)
        seat.stack -= amount
        seat.bet_this_street += amount
        seat.total_contrib += amount
        if seat.stack == 0:
            seat.all_in = True

    def _pay(self, seat_idx: int, chips: int) -> None:
        seat = self.seats[seat_idx]
        chips = max(0, min(chips, seat.stack))
        seat.stack -= chips
        seat.bet_this_street += chips
        seat.total_contrib += chips
        if seat.stack == 0:
            seat.all_in = True

    # -- legal actions --------------------------------------------------------

    def legal_actions(self, seat_idx: int) -> Dict[str, Any]:
        """Legal options for ``seat_idx`` right now.

        Returns a dict with fold/check booleans, the exact call amount (or
        ``call_allin`` when the stack cannot cover the call), and bet/raise
        ranges as ``(min_to, max_to)`` tuples in raise-to semantics (the
        amounts are the seat's *total* street commitment).  Raises
        :class:`LegalActionError` when it is not this seat's turn.
        """
        if seat_idx not in self.needs_action:
            raise LegalActionError(
                f"not {self.seats[seat_idx].name}'s turn to act")
        seat = self.seats[seat_idx]
        to_call = max(0, self.current_bet - seat.bet_this_street)
        max_put = seat.bet_this_street + seat.stack
        out: Dict[str, Any] = {
            "fold": to_call > 0,
            "check": to_call == 0,
            "call": to_call if to_call > 0 and seat.stack > to_call else None,
            "call_allin": min(to_call, seat.stack) if to_call > 0 else None,
            "bet": None,
            "raise": None,
            "allin": max_put,
        }
        others_active = any(
            s.active for i, s in enumerate(self.seats) if i != seat_idx)
        if seat.stack > 0 and others_active:
            if to_call == 0 and self.current_bet == 0:
                # Opening bet: minimum one big blind (or a short all-in).
                if seat.stack >= self.big_blind:
                    out["bet"] = (self.big_blind, max_put)
                else:
                    out["bet"] = (max_put, max_put)
            elif max_put > self.current_bet:
                # Big-blind option preflop, or a raise facing a bet.
                if max_put >= self.min_raise_to:
                    out["raise"] = (max(1, self.min_raise_to), max_put)
                else:
                    # Cannot afford a full min-raise: the only raise
                    # allowed is the all-in shove for everything left.
                    out["raise"] = (max_put, max_put)
        if seat_idx in self.capped:
            # Short all-in raise: already-acted players may only call/fold.
            out["raise"] = None
            out["bet"] = None
        if out["raise"] and out["raise"][0] > out["raise"][1]:
            out["raise"] = None
        return out

    def legal_action_strings(self, seat_idx: int) -> List[str]:
        la = self.legal_actions(seat_idx)
        options: List[str] = []
        if la["fold"]:
            options.append("fold")
        if la["check"]:
            options.append("check")
        if la["call"]:
            options.append(f"call {la['call']}")
        if la["call_allin"] and not la["call"]:
            options.append(f"call all-in {la['call_allin']}")
        if la["bet"]:
            options.append(f"bet {la['bet'][0]}-{la['bet'][1]}")
        if la["raise"]:
            options.append(f"raise to {la['raise'][0]}-{la['raise'][1]}")
        if la["allin"] > 0 and (la["bet"] or la["raise"] or la["call_allin"]):
            options.append(f"all-in {la['allin']}")
        return options

    # -- applying actions ------------------------------------------------------

    def apply_action(
        self,
        seat_idx: int,
        action: str,
        amount: Optional[int] = None,
    ) -> None:
        """Apply a validated action.  ``amount`` is bet-total / raise-to."""
        seat = self.seats[seat_idx]
        la = self.legal_actions(seat_idx)  # raises if not their turn
        action = action.strip().lower()
        to_call = max(0, self.current_bet - seat.bet_this_street)

        if action == "fold":
            if not la["fold"]:
                raise LegalActionError("cannot fold when checking is legal")
            seat.folded = True
            if self.street == "river" and to_call > 0:
                self.stat_events[seat_idx].add("river_fold")
            self.history.append({"type": "action", "street": self.street,
                                 "seat": seat.name, "action": "folds"})
            self.needs_action.discard(seat_idx)
        elif action == "check":
            if not la["check"]:
                raise LegalActionError("cannot check facing a bet")
            self.history.append({"type": "action", "street": self.street,
                                 "seat": seat.name, "action": "checks"})
            self.needs_action.discard(seat_idx)
        elif action in ("call", "call_allin"):
            if to_call <= 0:
                raise LegalActionError("nothing to call")
            pay = min(to_call, seat.stack)
            self._pay(seat_idx, pay)
            verb = "calls all-in" if seat.all_in else "calls"
            self.history.append({"type": "action", "street": self.street,
                                 "seat": seat.name, "action": verb,
                                 "amount": pay})
            if self.street == "preflop":
                self.stat_events[seat_idx].add("vpip")
            else:
                self.stat_events[seat_idx].add("call")  # AF denominator
            self.needs_action.discard(seat_idx)
        elif action in ("bet", "raise", "allin"):
            if action == "allin":
                amount = seat.bet_this_street + seat.stack
            if amount is None:
                raise LegalActionError(f"{action} requires an amount")
            amount = int(amount)
            if to_call == 0:
                if not la["bet"]:
                    raise LegalActionError("cannot open bet now")
                lo, hi = la["bet"]
                if amount < lo and amount < hi:
                    raise LegalActionError(f"bet {amount} below minimum {lo}")
                prev_bet = self.current_bet
                amount = min(amount, hi)
                self._pay(seat_idx, amount - seat.bet_this_street)
                self.history.append({"type": "action", "street": self.street,
                                     "seat": seat.name, "action": "bets",
                                     "amount": amount})
                self._after_aggression(seat_idx, amount, prev_bet)
            else:
                if not la["raise"]:
                    if la["call_allin"]:
                        self.apply_action(seat_idx, "call_allin")
                        return
                    raise LegalActionError("cannot raise now")
                lo, hi = la["raise"]
                if amount <= self.current_bet:
                    raise LegalActionError(
                        f"raise to {amount} must exceed {self.current_bet}")
                # A raise below the full min-raise is only legal as an
                # all-in shove for everything the seat has left.
                short = amount < self.min_raise_to
                if short and amount < hi:
                    raise LegalActionError(
                        f"raise to {amount} below minimum raise-to {lo}")
                prev_bet = self.current_bet
                amount = min(amount, hi)
                self._pay(seat_idx, amount - seat.bet_this_street)
                verb = "raises all-in to" if seat.all_in else "raises to"
                self.history.append({"type": "action", "street": self.street,
                                     "seat": seat.name, "action": verb,
                                     "amount": amount})
                if self.street == "preflop":
                    self.stat_events[seat_idx].add("vpip")
                self._after_aggression(seat_idx, amount, prev_bet,
                                       short=short)
        else:
            raise LegalActionError(f"unknown action {action!r}")

        seat.has_acted_this_street = True
        self._maybe_end_street()

    def _after_aggression(
        self,
        actor: int,
        amount: int,
        prev_bet: int,
        short: bool = False,
    ) -> None:
        """After a bet/raise: update the ladder and demand responses."""
        self.current_bet = max(self.current_bet, amount)
        increment = self.current_bet - prev_bet
        if not short and increment >= self.last_raise_size:
            self.last_raise_size = increment
            self.min_raise_to = self.current_bet + increment
        others = {i for i in self.can_act_seats() if i != actor}
        if short:
            # Incomplete all-in raise: players who already acted may only
            # call or fold; players yet to act get full options.
            self.capped |= {i for i in others
                            if self.seats[i].has_acted_this_street}
        else:
            self.capped = set()
        self.needs_action = set(others)

    def _maybe_end_street(self) -> None:
        if self.street not in STREETS:
            return
        if len(self.active_seats()) <= 1:
            self._finish_fold_win()
            return
        if not self.needs_action:
            self._close_street()

    def _close_street(self) -> None:
        for seat in self.seats:
            seat.bet_this_street = 0
            seat.has_acted_this_street = False
        self.capped = set()
        self.current_bet = 0
        self.last_raise_size = self.big_blind
        self.min_raise_to = self.big_blind * 2
        self.history.append({"type": "street_end", "street": self.street,
                             "pot": self.pot_total()})
        if self.street == "preflop":
            for i, seat in enumerate(self.seats):
                if not seat.folded:
                    self.stat_events[i].add("saw_flop")
        can_act = self.can_act_seats()
        if len(can_act) <= 1:
            self._allin_runout()
            return
        if self.street == "river":
            self._showdown()
            return
        next_street = STREETS[STREETS.index(self.street) + 1]
        self.street = next_street
        count = 3 if next_street == "flop" else 1
        self.board.extend(self.deck.pop() for _ in range(count))
        self.history.append({"type": "deal", "street": next_street,
                             "board": cards_str(self.board)})
        self.needs_action = set(can_act)
        self._first_to_act = self._first_postflop_actor()

    def _first_postflop_actor(self) -> int:
        for i in self._order_from(self.seat_after(self.button)):
            if i in self.needs_action:
                return i
        return -1

    def next_to_act(self) -> Optional[int]:
        """Seat index that must act next, or None when nobody must."""
        if self.hand_over or not self.needs_action:
            return None
        start = getattr(self, "_first_to_act", self.seat_after(self.button))
        for i in self._order_from(start):
            if i in self.needs_action:
                return i
        return None

    def turn(self) -> Optional[int]:
        return self.next_to_act()

    # -- endings ---------------------------------------------------------------

    def _return_uncalled(self) -> int:
        """Return any uncalled excess to the (unique) top non-folded bettor."""
        contribs = {i: s.total_contrib for i, s in enumerate(self.seats)
                    if s.total_contrib > 0}
        if not contribs:
            return 0
        nonfolded = {i: c for i, c in contribs.items()
                     if not self.seats[i].folded}
        if not nonfolded:
            return 0
        best = max(nonfolded.values())
        tops = [i for i, c in nonfolded.items() if c == best]
        if len(tops) != 1:
            return 0
        top = tops[0]
        others = [c for i, c in contribs.items() if i != top]
        excess = best - (max(others) if others else 0)
        if excess > 0:
            self.seats[top].total_contrib -= excess
            self.seats[top].stack += excess
            self.history.append({"type": "uncalled", "seat":
                                 self.seats[top].name, "amount": excess})
            return excess
        return 0

    def _finish_fold_win(self) -> None:
        actives = self.active_seats()
        winner = actives[0]
        self._return_uncalled()
        pot = self.pot_total()
        self.seats[winner].stack += pot
        self.history.append({"type": "fold_win",
                             "winner": self.seats[winner].name,
                             "amount": pot})
        self.showdown_results = [{"seat": self.seats[winner].name,
                                  "wins": pot, "hand": ""}]
        # A fold-win never reaches showdown: nobody's hole cards are revealed.
        if pot:
            self.pot_awards = [{"amount": pot, "eligible": [winner],
                                "winners": [winner], "shares": [pot]}]
        self.hand_over = True
        self.street = "complete"

    def _allin_runout(self) -> None:
        """Everyone (but at most one player) is all-in: deal the board out."""
        actives = self.active_seats()
        if len(actives) <= 1:
            self._finish_fold_win()
            return
        self.allin_locked = True
        self.pot_at_allin_lock = self.pot_total()
        self.board_at_lock = list(self.board)
        while len(self.board) < 5:
            count = 3 if not self.board else 1
            self.board.extend(self.deck.pop() for _ in range(count))
            self.history.append({"type": "deal", "street": "runout",
                                 "board": cards_str(self.board)})
        self.street = "complete"
        self._showdown()

    def _showdown(self) -> None:
        actives = self.active_seats()
        if len(actives) <= 1:
            self._finish_fold_win()
            return
        for i in actives:
            self.stat_events[i].add("wtsd")
        self._return_uncalled()
        pots = self._build_side_pots(actives)
        hands = {i: evaluate_hand(self.seats[i].hole + self.board)
                 for i in actives}
        self.revealed_seats = set(actives)
        results: List[Dict[str, Any]] = []
        for pot_amount, eligible in pots:
            if not eligible:
                continue
            best_val = max(hands[i] for i in eligible)
            winners = [i for i in eligible if hands[i] == best_val]
            share, extra = divmod(pot_amount, len(winners))
            # Odd chips go to the earliest position after the button.
            order = [i for i in self._order_from(self.seat_after(self.button))
                     if i in winners]
            pot_shares: List[int] = []
            for k, w in enumerate(order):
                amount = share + (1 if k < extra else 0)
                pot_shares.append(amount)
                if amount:
                    self.seats[w].stack += amount
                    results.append({
                        "seat": self.seats[w].name, "wins": amount,
                        "hand": hand_label(self.seats[w].hole + self.board),
                    })
            self.pot_awards.append({
                "amount": pot_amount,
                "eligible": sorted(eligible),
                "winners": order,
                "shares": pot_shares,
            })
        self.showdown_results = results
        self.history.append({"type": "showdown", "board": cards_str(self.board),
                             "results": results})
        self.hand_over = True
        self.street = "complete"

    def _build_side_pots(
        self,
        actives: Sequence[int],
    ) -> List[Tuple[int, List[int]]]:
        """Layer pots by contribution level -> [(pot_amount, eligible_seats)]."""
        contribs = [(i, s.total_contrib)
                    for i, s in enumerate(self.seats) if s.total_contrib > 0]
        levels = sorted({c for _, c in contribs})
        pots: List[Tuple[int, List[int]]] = []
        prev = 0
        for level in levels:
            layer = level - prev
            contributors = [i for i, c in contribs if c >= level]
            eligible = [i for i in contributors
                        if not self.seats[i].folded and i in actives]
            if layer > 0 and contributors:
                pots.append((layer * len(contributors), eligible))
            prev = level
        # A layer with no eligible winners (cannot normally happen) rolls
        # into the previous pot rather than vanishing.
        cleaned: List[Tuple[int, List[int]]] = []
        for amount, eligible in pots:
            if eligible or not cleaned:
                cleaned.append((amount, eligible))
            else:
                prev_amount, prev_eligible = cleaned[-1]
                cleaned[-1] = (prev_amount + amount, prev_eligible)
        return cleaned

    # -- per-hand HUD stat events ----------------------------------------------

    def finish_stat_events(self) -> None:
        """Derive HUD events that need whole-hand context (PFR, 3-bet, C-bet,
        river bet-faces)."""
        preflop_raises = [(k, h) for k, h in enumerate(self.history)
                          if h.get("street") == "preflop"
                          and "raises" in h.get("action", "")]
        # PFR: any preflop raise.
        for _k, h in preflop_raises:
            idx = self._idx_by_name(h["seat"])
            if idx is not None:
                self.stat_events[idx].add("pfr")
        # 3-bet: the second and later preflop raises.
        for _k, h in preflop_raises[1:]:
            idx = self._idx_by_name(h["seat"])
            if idx is not None:
                self.stat_events[idx].add("threebet")
        # 3-bet opportunities: a raise happened before the seat's first
        # preflop action.
        first_action_idx: Dict[str, int] = {}
        for k, h in enumerate(self.history):
            if h.get("street") == "preflop" and h.get("type") == "action" \
                    and h.get("seat") not in first_action_idx:
                first_action_idx[h["seat"]] = k
        for i, seat in enumerate(self.seats):
            fidx = first_action_idx.get(seat.name)
            faced = any(k < fidx and h["seat"] != seat.name
                        for k, h in preflop_raises) if fidx is not None \
                else bool(preflop_raises)
            if faced:
                self.stat_events[i].add("threebet_opp")
        # C-bet: the preflop aggressor's first flop action is a bet.
        agg = self._preflop_aggressor()
        if agg is not None and not self.seats[agg].folded:
            self.stat_events[agg].add("cbet_opp")
            for h in self.history:
                if h.get("street") == "flop" and h.get("type") == "action" \
                        and h.get("seat") == self.seats[agg].name:
                    if "bets" in h.get("action", ""):
                        self.stat_events[agg].add("cbet")
                    break
        # River bet-faces: everyone who called/raised/folded against a river
        # bet after it was opened.
        last_agg: Optional[int] = None
        for h in self.history:
            if h.get("street") != "river" or h.get("type") != "action":
                continue
            idx = self._idx_by_name(h.get("seat", ""))
            act = h.get("action", "")
            if "bets" in act or "raises" in act:
                if last_agg is not None and idx is not None and idx != last_agg:
                    self.stat_events[idx].add("river_face")
                last_agg = idx
            elif last_agg is not None and idx is not None \
                    and ("calls" in act or "folds" in act):
                self.stat_events[idx].add("river_face")
                if "folds" in act:
                    self.stat_events[idx].add("river_fold")

    def _preflop_aggressor(self) -> Optional[int]:
        agg_idx = None
        agg_amount = -1
        for h in self.history:
            if h.get("street") == "preflop" and "raises" in h.get("action", ""):
                amount = h.get("amount", 0)
                if amount >= agg_amount:
                    agg_idx = self._idx_by_name(h["seat"])
                    agg_amount = amount
        return agg_idx

    # -- serialization -----------------------------------------------------------

    def public_state(self, viewer: int) -> Dict[str, Any]:
        """JSON-safe table state as visible from seat ``viewer``."""
        turn = self.next_to_act()
        seats = []
        for i, s in enumerate(self.seats):
            # Only the viewer's own cards, or cards that reached showdown.
            # Folded/mucked hands stay hidden even after the hand is over.
            show = (i == viewer or i in self.revealed_seats)
            seats.append({
                "name": s.name, "kind": s.kind, "stack": s.stack,
                "folded": s.folded, "all_in": s.all_in,
                "bet_this_street": s.bet_this_street,
                "total_contrib": s.total_contrib,
                "hole": cards_str(s.hole) if show else "",
                "is_button": i == self.button,
            })
        return {
            "hand_number": self.hand_number,
            "street": self.street,
            "board": cards_str(self.board),
            "pot": self.pot_total(),
            "current_bet": self.current_bet,
            "button": self.seats[self.button].name,
            "to_act": self.seats[turn].name if turn is not None else None,
            "viewer": self.seats[viewer].name,
            "viewer_hole": cards_str(self.seats[viewer].hole),
            "seats": seats,
            "history": self.history,
            "legal": self.legal_action_strings(viewer) if turn == viewer else [],
        }


# ---------------------------------------------------------------------------
# HUD tracker (sliding-window stats across hands)
# ---------------------------------------------------------------------------

class HUDTracker:
    """Session HUD stats per seat, updated once per completed hand."""

    def __init__(self, window: int = 100) -> None:
        self.window = window
        self.rows: Dict[str, Dict[str, int]] = defaultdict(
            lambda: defaultdict(int))

    def update(self, seat_name: str, events: set) -> None:
        row = self.rows[seat_name]
        row["hands"] += 1
        if "vpip" in events:
            row["vpip"] += 1
        if "pfr" in events:
            row["pfr"] += 1
        if "threebet_opp" in events:
            row["threebet_opps"] += 1
        if "threebet" in events:
            row["threebet"] += 1
        if "cbet_opp" in events:
            row["cbet_opps"] += 1
        if "cbet" in events:
            row["cbet"] += 1
        if "saw_flop" in events:
            row["saw_flop"] += 1
        if "wtsd" in events:
            row["wtsd"] += 1
        if "river_face" in events:
            row["river_face"] += 1
        if "river_fold" in events:
            row["river_fold"] += 1
        if "bet" in events:
            row["postflop_agg"] += 1
        if "call" in events:
            row["postflop_calls"] += 1

    def stats(self, seat_name: str) -> Dict[str, Any]:
        row = self.rows[seat_name]
        hands = max(1, row["hands"])

        def pct(numer: int, denom: int) -> float:
            return round(100.0 * numer / denom, 1) if denom else 0.0

        agg = row["postflop_agg"]
        calls = row["postflop_calls"]
        af = round(agg / calls, 2) if calls else None
        return {
            "hands": row["hands"],
            "vpip": pct(row["vpip"], hands),
            "pfr": pct(row["pfr"], hands),
            "threebet": pct(row["threebet"], row["threebet_opps"]),
            "cbet": pct(row["cbet"], row["cbet_opps"]),
            "wtsd": pct(row["wtsd"], row["saw_flop"]),
            "river_fold_to_bet": pct(row["river_fold"], row["river_face"]),
            "af": af,
        }


def hud_row(stats: Dict[str, Any]) -> str:
    af = stats.get("af")
    af_txt = f"{af:.2f}" if isinstance(af, (int, float)) else "n/a"
    return (f"VPIP {stats['vpip']:.0f}% PFR {stats['pfr']:.0f}% "
            f"3BET {stats['threebet']:.0f}% CBET {stats['cbet']:.0f}% "
            f"WTSD {stats['wtsd']:.0f}% "
            f"RIVER-FOLD {stats['river_fold_to_bet']:.0f}% AF {af_txt}")


# ---------------------------------------------------------------------------
# Neuro-symbolic facts for Inkling
# ---------------------------------------------------------------------------

def build_facts(
    table: Table,
    seat_idx: int,
    hud: HUDTracker,
    rng: Optional[random.Random] = None,
) -> str:
    """Structured facts block describing the decision spot for Inkling."""
    seat = table.seats[seat_idx]
    bb = table.big_blind
    to_call = max(0, table.current_bet - seat.bet_this_street)
    pot = table.pot_total()
    pot_after_call = pot + to_call
    pot_odds_ratio = (pot_after_call / to_call) if to_call else 0.0
    equity = strength_percentile(seat.hole, table.board, rng=rng)
    spr = (seat.stack / pot) if pot else float("inf")
    if table.board:
        cat, _tb = evaluate_hand(seat.hole + table.board)
        hand_name = hand_category_name(cat)
    else:
        hand_name = "preflop"
    board_txt = cards_str(table.board) if table.board else "(none)"
    opponents = [s for i, s in enumerate(table.seats)
                 if i != seat_idx and not s.folded]
    villain_lines = []
    for opp in opponents[:2]:
        vs = hud.stats(opp.name)
        villain_lines.append(
            f"  {opp.name}: VPIP {vs['vpip']:.0f}% PFR {vs['pfr']:.0f}% "
            f"3BET {vs['threebet']:.0f}% AF {vs['af']}")
    legal = table.legal_action_strings(seat_idx)
    streets_left = {"preflop": 3, "flop": 2, "turn": 1, "river": 0}.get(
        table.street, 0)
    return (
        f"GAME: No-Limit Hold'em {table.small_blind}/{table.big_blind} | "
        f"HAND #{table.hand_number} | STREET: {table.street}\n"
        f"YOUR HAND: {cards_str(seat.hole)} | BOARD: {board_txt}\n"
        f"MADE HAND: {hand_name} | EQUITY(vs random): {equity:.2f}\n"
        f"POT: {pot} ({pot / bb:.1f}bb) | TO CALL: {to_call} "
        f"({to_call / bb:.1f}bb) | POT ODDS: {pot_odds_ratio:.1f}:1 "
        f"(call {to_call} to win {pot_after_call}) | "
        f"SPR: {spr:.1f}\n"
        f"YOUR STACK: {seat.stack} ({seat.stack / bb:.1f}bb) | "
        f"ACTIVE OPPONENTS: {len(opponents)} | STREETS LEFT: {streets_left}\n"
        f"HUD you: {hud_row(hud.stats(seat.name))}\n"
        f"HUD opponents:\n" + "\n".join(villain_lines) + "\n"
        f"LEGAL ACTIONS: {', '.join(legal)}\n"
        f"Decide your action. Reply with ONLY a JSON object like "
        f'{{"action": "call", "amount": 0, "rationale": "..."}}. '
        f"For bets/raises use the raise-to total amount in 'amount'; "
        f"use action 'fold', 'check', 'call', 'bet', 'raise' or 'allin'."
    )


# ---------------------------------------------------------------------------
# Inkling client (local endpoint only)
# ---------------------------------------------------------------------------

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)

# Appended to the facts block in --mixed-strategy mode.  The model may still
# answer with the single-action JSON; the strategy form is optional.
MIXED_STRATEGY_INSTRUCTION = (
    "\nOptional mixed strategy: if you are indifferent between lines or want to "
    "balance your play, you may instead reply with a distribution over LEGAL "
    'actions, e.g. {"strategy": [{"action": "check", "prob": 0.4}, '
    '{"action": "raise", "amount": 18, "prob": 0.6}]}. Each prob is your '
    "probability for that action and should sum to 1. Otherwise reply with the "
    "single-action JSON above."
)


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Extract a JSON object from a model reply (think-block/fence aware)."""
    if not text:
        return None
    cleaned = _THINK_RE.sub("", text).strip()
    candidates: List[str] = []
    fenced = _FENCE_RE.search(cleaned)
    if fenced:
        candidates.append(fenced.group(1))
    start = cleaned.rfind("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidates.append(cleaned[start:end + 1])
        first = cleaned.find("{")
        if first != -1 and first != start:
            candidates.append(cleaned[first:cleaned.rfind("}") + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(obj, dict):
            return obj
    return None


@dataclass
class InklingStats:
    decisions: int = 0
    timeouts: int = 0
    illegal: int = 0
    fallbacks: int = 0
    latencies_ms: List[float] = field(default_factory=list)

    def summary(self) -> Dict[str, Any]:
        lats = sorted(self.latencies_ms)
        return {
            "decisions": self.decisions,
            "timeouts": self.timeouts,
            "illegal": self.illegal,
            "fallbacks": self.fallbacks,
            "mean_latency_ms": round(sum(lats) / len(lats), 1) if lats else 0.0,
            "p50_latency_ms": round(nearest_rank_percentile(lats, 50), 1),
            "p95_latency_ms": round(nearest_rank_percentile(lats, 95), 1),
        }


def nearest_rank_percentile(sorted_values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile of an ascending sequence (0.0 when empty)."""
    if not sorted_values:
        return 0.0
    rank = math.ceil(pct / 100.0 * len(sorted_values))
    return float(sorted_values[min(len(sorted_values) - 1, max(0, rank - 1))])


class InklingClient:
    """OpenAI-compatible client pinned to a localhost endpoint.

    ``decide()`` builds the prompt from the table facts, requests a JSON
    action, validates/canonicalises it against the engine's legal actions and
    falls back to check-if-legal-else-fold on timeout/malformed/illegal
    output.  Every decision is recorded in :class:`InklingStats`.
    """

    def __init__(
        self,
        endpoint: str,
        model: str,
        reasoning_effort: str = "none",
        timeout: float = 15.0,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: Optional[float] = None,
        mixed_strategy: bool = False,
        sample_seed: Optional[int] = None,
    ) -> None:
        require_local_endpoint(endpoint)  # hard gate: localhost only
        if not model or not model.strip():
            raise RuntimeError("InklingClient: a model name is required.")
        self.endpoint = endpoint.rstrip("/")
        self.model = model.strip()
        if reasoning_effort not in ("none", "low", "medium", "high"):
            raise ValueError(f"bad reasoning_effort {reasoning_effort!r}")
        if not 0.0 <= float(temperature) <= 2.0:
            raise ValueError(f"temperature must be in [0, 2], got {temperature!r}")
        if top_p is not None and not 0.0 < float(top_p) <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {top_p!r}")
        self.reasoning_effort = reasoning_effort
        self.timeout = float(timeout)
        self.max_tokens = max_tokens
        self.temperature = float(temperature)
        self.top_p = None if top_p is None else float(top_p)
        self.mixed_strategy = bool(mixed_strategy)
        # Dedicated RNG for sampling mixed strategies, separate from the table
        # RNG so enabling stochastic play never changes the dealt cards.
        self.sample_rng = random.Random(sample_seed)
        self.stats = InklingStats()

    # -- transport -------------------------------------------------------------

    def _post_json(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        require_local_endpoint(self.endpoint)  # defense in depth
        request = urllib.request.Request(
            f"{self.endpoint}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def chat(self, system: str, user: str) -> Tuple[str, float]:
        """One chat completion -> (content, latency_ms)."""
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "reasoning_effort": self.reasoning_effort,
            "chat_template_kwargs": {"reasoning_effort": self.reasoning_effort},
        }
        if self.top_p is not None:
            payload["top_p"] = self.top_p
        started = time.monotonic()
        data = self._post_json("/v1/chat/completions", payload)
        latency_ms = (time.monotonic() - started) * 1000.0
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        return (message.get("content") or ""), latency_ms

    # -- decision logic -----------------------------------------------------------

    def decide(
        self,
        facts: str,
        legal: Dict[str, Any],
        seat_name: str = "Inkling",
        system_prompt: Optional[str] = None,
    ) -> DecisionRecord:
        """Ask Inkling for an action; never raises — always a legal decision."""
        legal = legal or {}
        system = system_prompt or (
            "You are Inkling, a strong No-Limit Hold'em player at an elite "
            "live table. Read the structured facts and choose the best legal "
            "action. Reply with ONLY a JSON object.")
        self.stats.decisions += 1
        started = time.monotonic()
        raw = ""
        latency_ms = 0.0
        user_text = facts + MIXED_STRATEGY_INSTRUCTION if self.mixed_strategy \
            else facts
        try:
            raw, latency_ms = self.chat(system, user_text)
            self.stats.latencies_ms.append(latency_ms)
            obj = extract_json_object(raw)
            if obj is None:
                raise LegalActionError("no JSON object in reply")
            rejected = 0
            if self.mixed_strategy:
                distribution, rejected = self._parse_strategy(obj, legal)
                if distribution is not None:
                    action, amount = self._sample_strategy(distribution)
                    return DecisionRecord(
                        seat=seat_name, street="", action=action,
                        amount=amount, latency_ms=latency_ms, fallback=False,
                        raw=raw, strategy=distribution,
                        strategy_rejected=rejected, sampled=True)
            # Single-action reply (or a mixed reply with no usable strategy).
            action = str(obj.get("action", "")).strip().lower()
            record = self._canonicalise(action, obj.get("amount"), legal)
            return DecisionRecord(
                seat=seat_name, street="", action=record[0],
                amount=record[1], latency_ms=latency_ms, fallback=False,
                raw=raw, strategy_rejected=rejected)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = f"endpoint error / timeout: {exc}"
        except Exception as exc:  # malformed / illegal / unexpected
            reason = str(exc)[:200]
        # Safe fallback: check if legal, else fold.
        self.stats.fallbacks += 1
        lowered = reason.lower()
        if "timed out" in lowered or "timeout" in lowered:
            self.stats.timeouts += 1
        if "illegal" in lowered or "below" in lowered \
                or "unknown action" in lowered or "no json" in lowered:
            self.stats.illegal += 1
        latency_ms = latency_ms or (time.monotonic() - started) * 1000.0
        self.stats.latencies_ms.append(latency_ms)
        if legal.get("check"):
            action, amount = "check", None
        else:
            action, amount = "fold", None
        return DecisionRecord(seat=seat_name, street="", action=action,
                              amount=amount, latency_ms=latency_ms,
                              fallback=True, reason=reason, raw=raw)

    def _parse_strategy(
        self,
        obj: Dict[str, Any],
        legal: Dict[str, Any],
    ) -> Tuple[Optional[List[Dict[str, Any]]], int]:
        """Filter a proposed mixed strategy to legal actions and renormalise.

        Each ``{"action", "amount", "prob"}`` entry is canonicalised exactly like
        a single action (so ``raise_to`` aliases work and out-of-range amounts
        clamp), entries that are illegal or have a bad probability are dropped
        and counted, and duplicate actions are merged.  Returns
        ``(distribution, rejected_count)``; ``distribution`` is ``None`` when the
        reply has no usable strategy, so the caller falls back to the
        single-action fields.
        """
        entries = obj.get("strategy")
        if not isinstance(entries, list):
            return None, 0
        weights: Dict[Tuple[str, Optional[int]], float] = {}
        rejected = 0
        for entry in entries:
            try:
                if not isinstance(entry, dict):
                    raise LegalActionError("strategy entry is not an object")
                prob = float(entry.get("prob"))
                if not math.isfinite(prob) or prob < 0.0:
                    raise LegalActionError(f"bad prob {entry.get('prob')!r}")
                action, amount = self._canonicalise(
                    str(entry.get("action", "")).strip().lower(),
                    entry.get("amount"), legal)
            except (LegalActionError, TypeError, ValueError):
                rejected += 1
                continue
            key = (action, amount)
            weights[key] = weights.get(key, 0.0) + prob
        total = sum(weights.values())
        if total <= 0.0:
            return None, rejected
        distribution = [
            {"action": action, "amount": amount, "prob": weight / total}
            for (action, amount), weight in weights.items() if weight > 0.0]
        return distribution, rejected

    def _sample_strategy(
        self, distribution: List[Dict[str, Any]],
    ) -> Tuple[str, Optional[int]]:
        """Draw one action from a renormalised distribution (seeded RNG)."""
        draw = self.sample_rng.random()
        cumulative = 0.0
        for entry in distribution:
            cumulative += entry["prob"]
            if draw < cumulative:
                return entry["action"], entry["amount"]
        # Floating-point shortfall: the last entry absorbs the remainder.
        return distribution[-1]["action"], distribution[-1]["amount"]

    def _canonicalise(
        self,
        action: str,
        amount: Any,
        legal: Dict[str, Any],
    ) -> Tuple[str, Optional[int]]:
        """Validate an action against the legal set; canonicalise amounts.

        Bet/raise amounts are clamped into the legal range; an all-in is
        mapped onto the largest legal raise/bet/call.  Anything that cannot
        be made legal raises, which the caller turns into the safe fallback.
        """
        action = (action or "").strip().lower()
        aliases = {"bet_to": "bet", "raise_to": "raise", "all-in": "allin",
                   "all_in": "allin"}
        action = aliases.get(action, action)
        amt: Optional[int] = None
        if amount is not None:
            try:
                amt = int(round(float(amount)))
            except (TypeError, ValueError):
                raise LegalActionError(f"illegal amount {amount!r}")
        if action == "fold" and legal.get("fold"):
            return "fold", None
        if action == "check" and legal.get("check"):
            return "check", None
        if action == "call":
            if legal.get("call"):
                return "call", legal["call"]
            if legal.get("call_allin"):
                return "call_allin", legal["call_allin"]
            if legal.get("check"):
                return "check", None  # calling 0 == checking
            raise LegalActionError("illegal call")
        if action in ("bet", "raise"):
            rng = legal.get(action)
            if not rng:
                alt = "raise" if action == "bet" else "bet"
                rng = legal.get(alt)
                if not rng:
                    raise LegalActionError(f"illegal {action}")
                action = alt
            lo, hi = rng
            amt = lo if amt is None else max(lo, min(hi, amt))
            return action, amt
        if action == "allin":
            if legal.get("raise"):
                return "raise", legal["raise"][1]
            if legal.get("bet"):
                return "bet", legal["bet"][1]
            if legal.get("call_allin"):
                return "call_allin", legal["call_allin"]
            raise LegalActionError("illegal allin")
        raise LegalActionError(f"illegal action {action!r}")


# ---------------------------------------------------------------------------
# Scripted opponents
# ---------------------------------------------------------------------------

PERSONALITIES = ("tight", "loose_passive", "lag", "calling_station")


class ScriptedOpponent:
    """Simple deterministic baseline opponents for filling seats.

    Personalities: ``tight`` (plays few hands, raises strong),
    ``loose_passive`` (calls a lot, rarely raises), ``lag`` (raises wide,
    aggressive), ``calling_station`` (calls nearly everything).
    """

    def __init__(self, personality: str,
                 rng: Optional[random.Random] = None) -> None:
        if personality not in PERSONALITIES:
            raise ValueError(f"unknown personality {personality!r}")
        self.personality = personality
        self.rng = rng or random.Random(0)

    def decide(self, table: Table, seat_idx: int) -> Tuple[str, Optional[int]]:
        seat = table.seats[seat_idx]
        legal = table.legal_actions(seat_idx)
        to_call = max(0, table.current_bet - seat.bet_this_street)
        pot = table.pot_total()
        bb = table.big_blind

        if table.street == "preflop":
            strength = self._preflop_strength(seat.hole)
        else:
            strength = strength_percentile(
                seat.hole, table.board, trials=150, rng=self.rng)

        if self.personality == "tight":
            play_at, raise_at, raise_prob = 0.62, 0.80, 0.9
        elif self.personality == "loose_passive":
            play_at, raise_at, raise_prob = 0.30, 0.85, 0.1
        elif self.personality == "lag":
            play_at, raise_at, raise_prob = 0.40, 0.58, 0.8
        else:  # calling_station
            play_at, raise_at, raise_prob = 0.25, 0.92, 0.05

        if to_call == 0:
            if strength >= raise_at and legal.get("bet") \
                    and self.rng.random() < raise_prob:
                lo, hi = legal["bet"]
                size = max(lo, min(hi, int(pot * 0.66) or bb))
                return "bet", size
            return "check", None
        # Facing a bet.
        if strength >= raise_at and legal.get("raise") \
                and self.rng.random() < raise_prob:
            lo, hi = legal["raise"]
            return "raise", max(lo, min(hi, table.current_bet * 3))
        cheap = to_call <= pot * 0.25
        if strength >= play_at or (cheap and self.personality in
                                   ("loose_passive", "calling_station")) \
                or (to_call <= bb and self.personality == "calling_station"):
            if legal.get("call"):
                return "call", legal["call"]
            if legal.get("call_allin"):
                return "call_allin", legal["call_allin"]
            return "check", None
        if legal.get("check"):
            return "check", None
        return "fold", None

    @staticmethod
    def _preflop_strength(hole: Sequence[Tuple[int, int]]) -> float:
        """Coarse 0..1 preflop hand strength (pairs > suited > offsuit)."""
        r1, r2 = hole[0][0], hole[1][0]
        suited = hole[0][1] == hole[1][1]
        hi, lo = max(r1, r2), min(r1, r2)
        gap = hi - lo
        if hi == lo:
            return min(1.0, 0.5 + hi / 28.0)  # AA ~1.0, 22 ~0.57
        score = 0.28 + hi * 0.035
        if suited:
            score += 0.06
        if gap == 1:
            score += 0.04
        elif gap == 2:
            score += 0.02
        elif gap > 4:
            score -= 0.05
        if hi == 14:
            score += 0.08
        return min(1.0, score)


def make_scripted_opponent(
    personality: str,
    rng: Optional[random.Random] = None,
) -> ScriptedOpponent:
    return ScriptedOpponent(personality, rng=rng)


# ---------------------------------------------------------------------------
# Session logging & exports
# ---------------------------------------------------------------------------

class JSONLHandLogger:
    """Append-only, resumable JSONL hand log."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "a", encoding="utf-8")

    def append(self, record: Dict[str, Any]) -> None:
        self._fh.write(json.dumps(record, sort_keys=True) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()

    def last_hand_number(self) -> int:
        """Scan the log for the last completed hand (resume support)."""
        last = 0
        if self.path.exists():
            with open(self.path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    num = rec.get("hand_number")
                    if isinstance(num, int):
                        last = max(last, num)
        return last


def hand_to_pokerstars(
    record: Dict[str, Any],
    big_blind: int,
    small_blind: int,
) -> str:
    """Render one hand record as a PokerStars-compatible hand history."""
    ts = record.get("timestamp", "2024/01/01 00:00:00 ET")
    dollars = lambda chips: f"${chips / 100:.2f}"  # noqa: E731
    lines = [
        f"PokerStars Hand #{record['hand_number']}: Hold'em No Limit "
        f"({dollars(small_blind)}/{dollars(big_blind)} USD) - {ts}",
        f"Table 'Arena {record['hand_number']}' 6-max Seat #"
        f"{record.get('button_seat', 0) + 1} is the button",
    ]
    for i, seat in enumerate(record.get("seats", [])):
        lines.append(f"Seat {i + 1}: {seat['name']} "
                     f"({dollars(seat['start_stack'])} in chips)")
    lines.append(f"{record.get('seats', [{}])[record.get('button_seat', 0)]['name']}"
                 f" posts small blind {dollars(record.get('sb_amount', 0))}")
    lines.append(f"{record.get('seats', [{}])[(record.get('button_seat', 0) + 1) % len(record.get('seats', [1]))]['name']}"
                 f" posts big blind {dollars(record.get('bb_amount', 0))}")
    hole_shown = False
    for event in record.get("actions", []):
        street = event.get("street")
        if street == "preflop" and not hole_shown:
            for seat in record.get("dealt", []):
                lines.append(f"Dealt to {seat['name']} [{seat['hole']}]")
            hole_shown = True
        act = event.get("action", "")
        name = event.get("seat", "")
        amt = event.get("amount")
        if act == "folds":
            lines.append(f"{name}: folds")
        elif act == "checks":
            lines.append(f"{name}: checks")
        elif act == "calls":
            lines.append(f"{name}: calls {dollars(amt or 0)}")
        elif act == "calls all-in":
            lines.append(f"{name}: calls {dollars(amt or 0)} and is all-in")
        elif act == "bets":
            lines.append(f"{name}: bets {dollars(amt or 0)}")
        elif act in ("raises to", "raises all-in to"):
            tail = " and is all-in" if act == "raises all-in to" else ""
            lines.append(f"{name}: raises {dollars(amt or 0)} to "
                         f"{dollars(amt or 0)}{tail}")
    for event in record.get("boards", []):
        lines.append(f"*** {event['street'].upper()} *** [{event['board']}]")
    for r in record.get("results", []):
        if r.get("hand"):
            lines.append(f"{r['seat']} shows ({r['hand']})")
    lines.append(f"Total pot {dollars(record.get('pot_total', 0))} | Rake $0.00")
    for r in record.get("results", []):
        lines.append(f"{r['seat']} won ({dollars(r['wins'])})")
    final_board = record.get("final_board", "")
    lines.append(f"Board [{final_board}]" if final_board else "Board []")
    lines.append("")
    return "\n".join(lines) + "\n"


def viewer_safe_record(record: Dict[str, Any], viewer_name: str) -> Dict[str, Any]:
    """Copy of a completed-hand record limited to what a seated human may see.

    Keeps the viewer's own hole cards and the cards of seats that reached
    showdown; drops every other dealt card, and the mixed-strategy audit
    fields (the policy distribution stays in the operator's hand log).
    """
    safe = dict(record)
    visible = {viewer_name, *record.get("showdown_seats", [])}
    safe["dealt"] = [d for d in record.get("dealt", [])
                     if d.get("name") in visible]
    safe["decisions"] = [
        {k: v for k, v in d.items()
         if k not in ("strategy", "strategy_rejected", "sampled")}
        for d in record.get("decisions", [])]
    # Operator-only: the raw pot ledger is not needed by the player-facing UI.
    safe.pop("pot_awards", None)
    return safe


_EVALUATOR_VERBS = {
    "folds": {"type": "fold"},
    "checks": {"type": "check"},
    "calls": {"type": "call"},
    "calls all-in": {"type": "call"},
}


def _card_code(card: Tuple[int, int]) -> int:
    """Encode (rank_value, suit_index) as the poker-lab integer 0..51."""
    rank, suit = card
    return (rank - 2) + 13 * suit


def hand_to_evaluator_record(
    record: Dict[str, Any],
    small_blind: int,
    big_blind: int,
) -> Dict[str, Any]:
    """Convert a live hand record into the poker-lab evaluator schema.

    The result is accepted by ``pokerstars_export.Exporter``.  Hole cards are
    passed explicitly (the live deck is not a seeded SplitMix64 replay), and
    ``hand_id`` replaces the seed in the PokerStars header.
    """
    names = [s["name"] for s in record["seats"]]
    index = {name: i for i, name in enumerate(names)}
    holes_by_name = {d["name"]: [_card_code(parse_card(c))
                                 for c in d["hole"].split()]
                     for d in record.get("dealt", [])}
    events: List[Dict[str, Any]] = []
    for entry in record.get("history", []):
        kind = entry.get("type")
        if kind == "blinds":
            events.append({"event": "blind", "seat": index[entry["sb"]],
                           "amount": entry["sb_amount"]})
            events.append({"event": "blind", "seat": index[entry["bb"]],
                           "amount": entry["bb_amount"]})
        elif kind == "action":
            verb = entry["action"]
            if verb in _EVALUATOR_VERBS:
                action = dict(_EVALUATOR_VERBS[verb])
            elif verb in ("bets", "raises to", "raises all-in to"):
                action = {"type": "raise_to", "amount": int(entry["amount"])}
            else:
                raise ValueError(f"unmapped live action {verb!r}")
            events.append({"event": "act", "seat": index[entry["seat"]],
                           "action": action})
        elif kind == "deal":
            cards = [_card_code(parse_card(c)) for c in entry["board"].split()]
            street = {3: "Flop", 4: "Turn", 5: "River"}[len(cards)]
            events.append({"event": "board", "street": street, "cards": cards})
        elif kind == "uncalled":
            events.append({"event": "refund", "seat": index[entry["seat"]],
                           "amount": entry["amount"]})
    for name in record.get("showdown_seats", []):
        events.append({"event": "reveal", "seat": index[name],
                       "cards": holes_by_name[name]})
    for pot in record.get("pot_awards", []):
        events.append({"event": "award", "amount": pot["amount"],
                       "eligible": pot["eligible"], "winners": pot["winners"],
                       "shares": pot["shares"]})
    return {
        "version": 1,
        "hand_id": record["hand_number"],
        "timestamp": record.get("timestamp", ""),
        "rules": {"small_blind": small_blind, "big_blind": big_blind},
        "button": record["button_seat"],
        "initial_stacks": [s["start_stack"] for s in record["seats"]],
        "holes": [holes_by_name[name] for name in names],
        "events": events,
    }


def write_summary_and_report(
    out_dir: str | Path,
    summary: Dict[str, Any],
) -> Tuple[Path, Path]:
    """Write ``summary.json`` and a human-readable ``report.md``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                            encoding="utf-8")
    fmt_name = str(summary.get("format", "No-Limit Hold'em"))
    hero = summary.get("hero", {})
    ink = summary.get("inkling", {})
    istats = ink.get("stats", {})
    lines = [
        "# Live Arena Elite Evaluation Report",
        "",
        f"- Generated: {summary.get('generated', '')}",
        f"- Format: {fmt_name} (seats: {summary.get('num_seats', 2)}), "
        f"blinds {summary.get('small_blind', 0)}/{summary.get('big_blind', 0)}",
        f"- Hands completed: {summary.get('hands', 0)}",
        f"- Stack mode: {summary.get('stack_mode', 'reset')}",
        "",
        "## Stack results",
        "",
        "| Player | Net (bb) | bb/100 | All-in EV (bb) | Luck-adj bb/100 |",
        "|---|---|---|---|---|",
    ]
    for name, row in (("hero", hero), ("Inkling", ink)):
        lines.append(
            f"| {name} | {row.get('net_bb', 0.0):+.1f} | "
            f"{row.get('bb_per_100', 0.0):+.2f} | "
            f"{row.get('allin_ev_bb', 0.0):+.1f} | "
            f"{row.get('luck_adj_bb_per_100', 0.0):+.2f} |")
    lines += [
        "",
        "## Inkling decision telemetry",
        "",
        f"- Decisions: {istats.get('decisions', 0)}",
        f"- Mean latency: {istats.get('mean_latency_ms', 0.0)} ms | "
        f"p50: {istats.get('p50_latency_ms', 0.0)} ms | "
        f"p95: {istats.get('p95_latency_ms', 0.0)} ms",
        f"- Timeouts: {istats.get('timeouts', 0)} | Illegal: "
        f"{istats.get('illegal', 0)} | Fallbacks: "
        f"{istats.get('fallbacks', 0)}",
        "",
        "## HUD comparison (session averages)",
        "",
        "| Player | VPIP | PFR | 3-bet | C-bet | WTSD | River fold-to-bet | AF |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for label, st in (("hero", summary.get("hero_hud", {})),
                      ("Inkling", summary.get("inkling_hud", {}))):
        af = st.get("af")
        af_txt = f"{af}" if af is not None else "n/a"
        lines.append(
            f"| {label} | {st.get('vpip', 0):.0f}% | {st.get('pfr', 0):.0f}% | "
            f"{st.get('threebet', 0):.0f}% | {st.get('cbet', 0):.0f}% | "
            f"{st.get('wtsd', 0):.0f}% | "
            f"{st.get('river_fold_to_bet', 0):.0f}% | {af_txt} |")
    lines += [
        "",
        "## Notes",
        "",
        "- bb/100 uses the big blind normalised over 100 hands.",
        "- All-in EV is computed at the moment betting locked (Monte-Carlo "
        "equity); luck-adjusted bb/100 replaces all-in outcomes by EV.",
        "- Hand histories are exported as PokerStars-compatible .txt for "
        "external solver / GTO review.",
        "",
    ]
    report_path = out / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return summary_path, report_path


# ---------------------------------------------------------------------------
# Arena: match orchestration
# ---------------------------------------------------------------------------

@dataclass
class ArenaConfig:
    seat_kinds: List[str] = field(default_factory=lambda: ["human", "inkling"])
    small_blind: int = 50
    big_blind: int = 100
    starting_stack: int = 10000
    stack_mode: str = "reset"
    seed: Optional[int] = None
    endpoint: str = "http://127.0.0.1:8000"
    model: str = "inkling"
    reasoning_effort: str = "none"
    decision_timeout: float = 15.0
    out_dir: str = "results/live_arena"
    hero_name: str = "hero"
    inkling_name: str = "Inkling"
    temperature: float = 0.0
    top_p: Optional[float] = None
    mixed_strategy: bool = False
    # Human action clock in seconds; 0 disables it.
    shot_clock_secs: float = 30.0
    # Bearer token for the human seat. None means no token check (library and
    # test use only); the CLI always supplies one.
    seat_token: Optional[str] = None


def _json_safe(obj: Any) -> Any:
    """Replace non-finite floats with None so JSON stays standards-compliant."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


class Arena:
    """Runs a live human-vs-Inkling match and records all telemetry."""

    def __init__(
        self,
        config: ArenaConfig,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        # Injectable monotonic clock so the shot clock is testable.
        self.clock = clock
        # Serialises web requests: the HTTP server is threaded, and every
        # state mutation or read goes through this lock.
        self.lock = threading.RLock()
        self.hero_token = config.seat_token or secrets.token_urlsafe(24)
        self._clock_key: Optional[Tuple[int, int]] = None
        self._clock_started: Optional[float] = None
        self.clock_timeouts = 0
        self.rng = random.Random(config.seed) if config.seed is not None \
            else random.Random()
        seats: List[Seat] = []
        for kind in config.seat_kinds:
            kind = kind.strip().lower()
            if kind == "human":
                seats.append(Seat(name=config.hero_name, kind="human"))
            elif kind == "inkling":
                seats.append(Seat(name=config.inkling_name, kind="inkling"))
            elif kind in PERSONALITIES:
                seats.append(Seat(name=kind, kind="scripted", script=kind))
            else:
                raise ValueError(f"unknown seat kind {kind!r}")
        if not any(s.kind == "inkling" for s in seats):
            raise ValueError("an inkling seat is required")
        if not any(s.kind == "human" for s in seats):
            raise ValueError("a human seat is required")
        self.table = Table(
            seats, small_blind=config.small_blind,
            big_blind=config.big_blind, starting_stack=config.starting_stack,
            stack_mode=config.stack_mode, rng=self.rng, button=0)
        self.hud = HUDTracker()
        self.client = InklingClient(
            config.endpoint, config.model,
            reasoning_effort=config.reasoning_effort,
            timeout=config.decision_timeout,
            temperature=config.temperature, top_p=config.top_p,
            mixed_strategy=config.mixed_strategy, sample_seed=config.seed)
        self.opponents: Dict[int, ScriptedOpponent] = {
            i: make_scripted_opponent(
                s.script, rng=random.Random((config.seed or 0) + i))
            for i, s in enumerate(seats) if s.kind == "scripted"}
        self.hero_idx = next(i for i, s in enumerate(seats) if s.kind == "human")
        self.inkling_idx = next(i for i, s in enumerate(seats)
                                if s.kind == "inkling")
        self.hands_played = 0
        self.hand_records: List[Dict[str, Any]] = []
        self.start_stacks: Dict[str, int] = {}
        self.allin_ev: Dict[str, float] = defaultdict(float)
        self.logger: Optional[JSONLHandLogger] = None
        self.current_record: Optional[Dict[str, Any]] = None

    # -- logging ---------------------------------------------------------------

    def open_log(self, path: str | Path) -> None:
        self.logger = JSONLHandLogger(path)

    # -- per-hand loop ------------------------------------------------------------

    def start_hand(self) -> None:
        self.table.start_hand()
        self.start_stacks = {s.name: s.start_stack for s in self.table.seats}
        self.current_record = {
            "hand_number": self.table.hand_number,
            "timestamp": datetime.now(timezone.utc).strftime(
                "%Y/%m/%d %H:%M:%S ET"),
            "button_seat": self.table.button,
            "seats": [{"name": s.name, "start_stack": s.start_stack}
                      for s in self.table.seats],
            "actions": [],
            "boards": [],
            "results": [],
            "dealt": [{"name": s.name, "hole": cards_str(s.hole)}
                      for s in self.table.seats],
        }

    def step(self) -> bool:
        """Advance one non-human decision; True when the hand is over."""
        table = self.table
        if table.hand_over:
            return True
        turn = table.next_to_act()
        if turn is None:
            return table.hand_over
        seat = table.seats[turn]
        if seat.kind == "human":
            return False  # wait for external input
        if seat.kind == "inkling":
            facts = build_facts(table, turn, self.hud, rng=self.rng)
            decision = self.client.decide(
                facts, table.legal_actions(turn), seat_name=seat.name)
            decision.street = table.street
            self._record_decision(decision)
            action, amount = decision.action, decision.amount
        else:
            action, amount = self.opponents[turn].decide(table, turn)
        # apply_action is the only writer of history action events.
        table.apply_action(turn, action, amount)
        self._capture_boards()
        if table.hand_over:
            self._finish_hand()
        return table.hand_over

    def _capture_boards(self) -> None:
        record = self.current_record
        if record is None:
            return
        streets = {e.get("street") for e in record["boards"]}
        if self.table.street in STREETS and self.table.board \
                and self.table.street not in streets:
            record["boards"].append({
                "street": self.table.street,
                "board": cards_str(self.table.board)})

    def apply_hero_action(self, action: str, amount: Optional[int] = None) -> None:
        """Apply the human's action at the hero's turn."""
        turn = self.table.next_to_act()
        if turn != self.hero_idx:
            raise LegalActionError("not the hero's turn")
        self.table.apply_action(turn, action, amount)
        self._capture_boards()
        if self.table.hand_over:
            self._finish_hand()
        self._sync_clock()

    def _record_decision(self, decision: DecisionRecord) -> None:
        record = self.current_record
        if record is not None:
            entry: Dict[str, Any] = {
                "seat": decision.seat, "street": decision.street,
                "action": decision.action, "amount": decision.amount,
                "latency_ms": round(decision.latency_ms, 1),
                "fallback": decision.fallback, "reason": decision.reason}
            # Audit-only: the proposed distribution lives in the hand log, never
            # in web_state()/telemetry shown to the human during live play.
            if decision.strategy is not None or decision.strategy_rejected:
                entry["strategy"] = decision.strategy
                entry["strategy_rejected"] = decision.strategy_rejected
                entry["sampled"] = decision.sampled
            record.setdefault("decisions", []).append(entry)

    def _finish_hand(self) -> None:
        table = self.table
        table.finish_stat_events()
        for i, seat in enumerate(table.seats):
            self.hud.update(seat.name, table.stat_events.get(i, set()))
        record = self.current_record or {}
        record["history"] = table.history
        record["actions"] = [h for h in table.history
                             if h.get("type") == "action"]
        for h in table.history:
            if h.get("type") == "blinds":
                record["sb_name"] = h["sb"]
                record["bb_name"] = h["bb"]
                record["sb_amount"] = h["sb_amount"]
                record["bb_amount"] = h["bb_amount"]
                break
        record["final_board"] = cards_str(table.board)
        record["results"] = table.showdown_results
        # Only seats that reached showdown have public hole cards.
        record["showdown_seats"] = sorted(
            table.seats[i].name for i in table.revealed_seats)
        record["pot_awards"] = [dict(p) for p in table.pot_awards]
        record["pot_total"] = table.pot_total()
        record["net"] = {
            s.name: s.stack - self.start_stacks.get(s.name, s.start_stack)
            for s in table.seats}
        record["stat_events"] = {
            s.name: sorted(table.stat_events.get(i, set()))
            for i, s in enumerate(table.seats)}
        self._compute_allin_ev(record)
        self.hand_records.append(record)
        self.hands_played += 1
        if self.logger is not None:
            self.logger.append(record)
        self.current_record = None

    def _compute_allin_ev(self, record: Dict[str, Any]) -> None:
        """Monte-Carlo EV at the all-in lock point, for luck adjustment."""
        table = self.table
        if not table.allin_locked:
            return
        actives = [i for i, s in enumerate(table.seats) if not s.folded]
        if len(actives) < 2:
            return
        pot = table.pot_at_allin_lock
        board_at_lock = table.board_at_lock
        rng = random.Random((self.config.seed or 0) + table.hand_number)
        equity = {i: 0.0 for i in actives}
        known: set = set()
        for i in actives:
            known |= set(table.seats[i].hole)
        known |= set(board_at_lock)
        deck = [c for c in make_deck() if c not in known]
        need = 5 - len(board_at_lock)
        trials = 300
        for _ in range(trials):
            rng.shuffle(deck)
            run = list(board_at_lock) + deck[:need]
            vals = {i: evaluate_hand(table.seats[i].hole + run)
                    for i in actives}
            best = max(vals.values())
            winners = [i for i, v in vals.items() if v == best]
            for i in winners:
                equity[i] += 1.0 / len(winners)
        for i in actives:
            self.allin_ev[table.seats[i].name] += pot * equity[i] / trials

    # -- session results -----------------------------------------------------------

    def session_summary(self) -> Dict[str, Any]:
        bb = self.config.big_blind
        hands = max(1, self.hands_played)

        def row(name: str) -> Dict[str, Any]:
            net = sum(r["net"].get(name, 0) for r in self.hand_records)
            net_bb = net / bb
            ev_bb = self.allin_ev.get(name, 0.0) / bb
            return {
                "net_chips": net,
                "net_bb": round(net_bb, 2),
                "bb_per_100": round(net_bb / hands * 100, 2),
                "allin_ev_bb": round(ev_bb, 2),
                "luck_adj_bb_per_100": round(ev_bb / hands * 100, 2),
            }

        hero = self.table.seats[self.hero_idx].name
        ink = self.table.seats[self.inkling_idx].name
        return _json_safe({
            "generated": datetime.now(timezone.utc).isoformat(),
            "format": "HUNL" if self.table.n() == 2 else "6-max",
            "num_seats": self.table.n(),
            "small_blind": self.config.small_blind,
            "big_blind": bb,
            "stack_mode": self.config.stack_mode,
            "hands": self.hands_played,
            "hero": row(hero),
            "inkling": dict(row(ink), stats=self.client.stats.summary()),
            "hero_hud": self.hud.stats(hero),
            "inkling_hud": self.hud.stats(ink),
            "seats": [s.name for s in self.table.seats],
        })

    def export_session(self, out_dir: Optional[str] = None) -> Dict[str, str]:
        out = Path(out_dir or self.config.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        summary = self.session_summary()
        summary_path, report_path = write_summary_and_report(out, summary)
        txt_path = out / "hand_history.txt"
        txt_path.write_text(
            "".join(hand_to_pokerstars(r, self.config.big_blind,
                                       self.config.small_blind)
                    for r in self.hand_records), encoding="utf-8")
        return {"summary": str(summary_path), "report": str(report_path),
                "hand_history": str(txt_path)}

    # -- interactive helpers -------------------------------------------------

    def play_until_human_or_end(self) -> None:
        """Drive scripted/inkling seats until the hero must act or hand ends."""
        try:
            guard = 0
            while not self.table.hand_over:
                if self.table.next_to_act() == self.hero_idx:
                    return
                changed = self.step()
                guard += 1
                if guard > 10000:
                    raise RuntimeError("arena step loop did not terminate")
                if changed:
                    return
        finally:
            self._sync_clock()

    def next_hand(self) -> None:
        self.table.button = self.table.seat_after(self.table.button)
        self.start_hand()
        self.play_until_human_or_end()

    # -- human shot clock ------------------------------------------------------

    def _sync_clock(self) -> None:
        """Start the hero's clock when a new hero decision point appears.

        Keyed on (hand, history length): reconnecting or re-polling never
        restarts the clock, but every new decision point gets a fresh one.
        """
        turn = None if self.table.hand_over else self.table.next_to_act()
        if turn != self.hero_idx:
            self._clock_key = None
            self._clock_started = None
            return
        key = (self.table.hand_number, len(self.table.history))
        if key != self._clock_key:
            self._clock_key = key
            self._clock_started = self.clock()

    def clock_remaining(self) -> Optional[float]:
        """Seconds left on the hero's shot clock, or None when not running."""
        self._sync_clock()
        if self.config.shot_clock_secs <= 0 or self._clock_started is None:
            return None
        elapsed = self.clock() - self._clock_started
        return max(0.0, self.config.shot_clock_secs - elapsed)

    def enforce_clock(self, force: bool = False) -> bool:
        """Auto-act for the hero once the shot clock has run out.

        The timeout action is check when legal, otherwise fold.  ``force``
        applies it even if the clock has not yet measured zero (used when the
        CLI's blocking read has already waited out the clock).  Returns True
        when an automatic action was applied.
        """
        remaining = self.clock_remaining()
        if remaining is None or (remaining > 0 and not force):
            return False
        legal = self.table.legal_actions(self.hero_idx)
        action = "check" if legal["check"] else "fold"
        self.clock_timeouts += 1
        if self.current_record is not None:
            self.current_record.setdefault("clock_timeouts", []).append({
                "seat": self.config.hero_name, "street": self.table.street,
                "action": action})
        self.apply_hero_action(action)
        if not self.table.hand_over:
            self.play_until_human_or_end()
        return True

    # -- web UI hooks ----------------------------------------------------------

    def web_state(self) -> Dict[str, Any]:
        with self.lock:
            self.enforce_clock()
            if self.table.street == "idle" or self.table.hand_over:
                self.next_hand()
            state = self.table.public_state(self.hero_idx)
            state["hud"] = {s.name: self.hud.stats(s.name)
                            for s in self.table.seats}
            remaining = self.clock_remaining()
            state["clock"] = {
                "shot_clock_secs": self.config.shot_clock_secs,
                "remaining_secs": None if remaining is None
                else round(remaining, 1),
            }
            stats = self.client.stats.summary()
            last = (self.current_record or {}).get("decisions", [])[-1:] \
                if self.current_record else []
            last_txt = ""
            if last:
                d = last[0]
                last_txt = (f"last Inkling decision: {d['action']} "
                            f"{d['amount'] or ''} in {d['latency_ms']}ms "
                            f"({'fallback: ' + d['reason'] if d['fallback'] else 'model'})")
            state["telemetry"] = (
                f"Inkling: {stats['decisions']} decisions · "
                f"mean {stats['mean_latency_ms']}ms · "
                f"p50 {stats['p50_latency_ms']}ms · "
                f"p95 {stats['p95_latency_ms']}ms · "
                f"timeouts {stats['timeouts']} · fallbacks {stats['fallbacks']} "
                f"{last_txt}")
            return _json_safe(state)

    def web_action(self, action: str, amount: Any) -> None:
        with self.lock:
            if self.enforce_clock():
                raise LegalActionError(
                    "shot clock expired: automatic action applied")
            if self.table.hand_over or self.table.street == "idle":
                raise LegalActionError("no hand in progress")
            turn = self.table.next_to_act()
            if turn != self.hero_idx:
                raise LegalActionError("not the hero's turn")
            amt: Optional[int]
            try:
                amt = int(amount) if amount is not None else None
            except (TypeError, ValueError):
                raise LegalActionError(f"illegal amount {amount!r}")
            self.apply_hero_action(action, amt)
            if not self.table.hand_over:
                self.play_until_human_or_end()

    def export_text(self, fmt: str, viewer_only: bool = False) -> str:
        """Render an export.  ``viewer_only`` is set for HTTP exports, which
        must not reveal cards or policy the seated human is not entitled to."""
        with self.lock:
            return self._export_text(fmt, viewer_only)

    def _export_text(self, fmt: str, viewer_only: bool) -> str:
        hero_name = self.config.hero_name
        if fmt == "jsonl":
            if self.logger is not None and self.logger.path.exists():
                lines = [line for line in
                         self.logger.path.read_text(encoding="utf-8").splitlines()
                         if line.strip()]
                if viewer_only:
                    lines = [json.dumps(viewer_safe_record(json.loads(line),
                                                           hero_name),
                                        sort_keys=True) for line in lines]
                return "".join(line + "\n" for line in lines)
            records = self.hand_records
            if viewer_only:
                records = [viewer_safe_record(r, hero_name) for r in records]
            return "".join(json.dumps(r, sort_keys=True) + "\n" for r in records)
        if fmt == "txt":
            records = self.hand_records
            if viewer_only:
                records = [viewer_safe_record(r, hero_name) for r in records]
            return "".join(
                hand_to_pokerstars(r, self.config.big_blind,
                                   self.config.small_blind)
                for r in records)
        if fmt == "summary":
            return json.dumps(self.session_summary(), indent=2, sort_keys=True)
        if fmt == "report":
            out = Path(self.config.out_dir)
            _summary_path, report_path = write_summary_and_report(
                out, self.session_summary())
            return report_path.read_text(encoding="utf-8")
        raise ValueError(f"unknown export format {fmt!r}")

    def export_pokerstars(self, path: str | Path) -> Path:
        """Write the full session (operator copy, all dealt cards) as a
        PokerStars hand history via the pokerstars_export pipeline."""
        with self.lock:
            names = [s.name for s in self.table.seats]
            records = [hand_to_evaluator_record(
                r, self.config.small_blind, self.config.big_blind)
                for r in self.hand_records]
            exporter = pokerstars_export.Exporter(
                hero=self.config.hero_name, hero_seat=self.hero_idx,
                table="Inkling Live Arena", seat_names=names)
            text = exporter.export(records)
            out = Path(path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="utf-8")
            return out


# ---------------------------------------------------------------------------
# Web UI (local-only, 127.0.0.1)
# ---------------------------------------------------------------------------

_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Inkling Live Arena</title>
<style>
 body{font-family:ui-monospace,Menlo,monospace;background:#101613;color:#d7e4d9;margin:0;padding:1.2em}
 h1{font-size:1.1em;color:#9fd6a8;margin:0 0 .4em}
 .table{border:1px solid #2f4436;border-radius:12px;padding:1em;max-width:900px;background:#15201a}
 .seat{display:inline-block;border:1px solid #375243;border-radius:8px;padding:.5em .8em;margin:.25em;min-width:180px;background:#1b2a21}
 .seat.active{border-color:#e4c46a;box-shadow:0 0 8px #e4c46a55}
 .seat.hero{border-color:#7fd08f}
 .cards{font-size:1.2em;letter-spacing:.15em;color:#f2d377}
 .board{font-size:1.5em;letter-spacing:.25em;color:#f2d377;margin:.6em 0}
 button{background:#25402f;color:#d7e4d9;border:1px solid #3d6a4c;border-radius:6px;padding:.45em .9em;margin:.2em;cursor:pointer;font-size:1em}
 button:hover{background:#33553f}
 input{background:#0d1310;color:#d7e4d9;border:1px solid #3d6a4c;border-radius:6px;padding:.35em;width:7em}
 .panel{margin-top:1em;font-size:.85em;color:#9fb8a5;white-space:pre-wrap}
 .lat{color:#8fd0ff}
</style></head><body>
<h1>Inkling Live Arena — elite table (local only)</h1>
<div class="table" id="table">loading…</div>
<div class="panel">
 <div><b>Action:</b> <span id="actions"></span>
   <input id="amount" placeholder="amount"> <button onclick="sendAmount()">Send amount</button></div>
 <div class="panel" id="hud"></div>
 <div class="panel lat" id="telemetry"></div>
 <div class="panel">
   <a data-export="jsonl" href="#">session JSONL</a> ·
   <a data-export="txt" href="#">PokerStars .txt</a> ·
   <a data-export="summary" href="#">summary.json</a> ·
   <a data-export="report" href="#">report.md</a>
 </div>
</div>
<script>
const TOKEN=decodeURIComponent(((location.hash||'').match(/token=([^&]+)/)||[])[1]||'');
let state=null;
document.querySelectorAll('a[data-export]').forEach(function(a){
 a.href='/api/export?format='+a.dataset.export+'&token='+encodeURIComponent(TOKEN);});
async function refresh(){
 const r=await fetch('/api/state',{headers:{'X-Seat-Token':TOKEN}});
 if(!r.ok){document.getElementById('table').textContent='seat token rejected: open the URL printed by the arena';return;}
 state=await r.json();render();}
function render(){
 const t=document.getElementById('table');
 let h='<div>Hand #'+state.hand_number+' · '+state.street+' · pot '+state.pot+
       ' · bet '+state.current_bet+' · button '+state.button+'</div>';
 h+='<div class="board">'+(state.board||'&nbsp;')+'</div>';
 if(state.clock&&state.clock.remaining_secs!=null){
  h+='<div>your shot clock: '+state.clock.remaining_secs+'s</div>';}
 for(const s of state.seats){
  h+='<div class="seat '+(s.name===state.to_act?'active':'')+
     (s.name===state.viewer?' hero':'')+'">';
  h+='<b>'+s.name+'</b>'+(s.is_button?' (BTN)':'')+(s.folded?' · folded':'')+
     (s.all_in?' · ALL-IN':'')+'<br>';
  h+='<span class="cards">'+(s.hole||'🂠🂠')+'</span><br>stack '+s.stack+
     ' · bet '+s.bet_this_street+'</div>';}
 t.innerHTML=h;
 const a=document.getElementById('actions');a.innerHTML='';
 (state.legal||[]).forEach(function(opt){
  const b=document.createElement('button');b.textContent=opt;
  b.onclick=function(){act(opt);};a.appendChild(b);});
 const hud=state.hud||{};let hs='';
 for(const k of Object.keys(hud)){const v=hud[k];
  hs+=k+': VPIP '+(v.vpip!=null?v.vpip:'-')+'% PFR '+(v.pfr!=null?v.pfr:'-')+
      '% WTSD '+(v.wtsd!=null?v.wtsd:'-')+'%\\n';}
 document.getElementById('hud').textContent=hs;
 document.getElementById('telemetry').textContent=state.telemetry||'';}
async function act(opt){
 let body={action:opt};
 if(opt.indexOf('all-in')===0){body={action:'allin'};}
 else{const m=opt.match(/^(bet|raise to|call) ([0-9]+)/);
  if(m){body={action:m[1].replace(' to',''),amount:parseInt(m[2],10)};}}
 await post(body);}
async function sendAmount(){
 const v=document.getElementById('amount').value;
 const sel=prompt('action (bet/raise/call)?');if(!sel)return;
 await post({action:sel.trim(),amount:parseInt(v,10)});}
async function post(body){
 const r=await fetch('/api/action',{method:'POST',
  headers:{'Content-Type':'application/json','X-Seat-Token':TOKEN},body:JSON.stringify(body)});
 if(!r.ok){const e=await r.json().catch(function(){return {};});
  alert(e.error||'error');}
 await refresh();}
refresh();setInterval(refresh,3000);
</script></body></html>
"""


def build_web_server(
    arena: Arena,
    port: int = 8765,
    seat_token: Optional[str] = None,
) -> ThreadingHTTPServer:
    """Build (not start) a localhost-only HTTP server exposing the arena.

    When ``seat_token`` is given, every data route requires it as the
    ``X-Seat-Token`` header or ``token`` query parameter (constant-time
    compare).  The CLI always passes the hero token.  The Host header must be
    a loopback name, which blocks DNS-rebinding pages from reaching the seat.
    """
    allowed_hosts: set = set()  # filled once the real bound port is known

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:  # silence default logging
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_error_json(self, code: int, message: str) -> None:
            self._send(code, json.dumps({"error": message}).encode("utf-8"),
                       "application/json")

        def _gate(self, parsed: Any, needs_token: bool) -> bool:
            """Enforce Host and (for data routes) seat-token checks."""
            if self.headers.get("Host", "") not in allowed_hosts:
                self._send_error_json(403, "host not allowed")
                return False
            if not needs_token or seat_token is None:
                return True
            supplied = self.headers.get("X-Seat-Token") or \
                (parse_qs(parsed.query).get("token") or [""])[0]
            if not hmac.compare_digest(supplied.encode("utf-8"),
                                       seat_token.encode("utf-8")):
                self._send_error_json(403, "invalid seat token")
                return False
            return True

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                if self._gate(parsed, needs_token=False):
                    self._send(200, _PAGE.encode("utf-8"),
                               "text/html; charset=utf-8")
            elif parsed.path == "/api/state":
                if not self._gate(parsed, needs_token=True):
                    return
                state = arena.web_state()
                self._send(200, json.dumps(state).encode("utf-8"),
                           "application/json")
            elif parsed.path == "/api/export":
                if not self._gate(parsed, needs_token=True):
                    return
                fmt = (parse_qs(parsed.query).get("format") or ["summary"])[0]
                try:
                    text = arena.export_text(fmt, viewer_only=True)
                except ValueError as exc:
                    self._send_error_json(400, str(exc))
                    return
                self._send(200, text.encode("utf-8"),
                           "text/plain; charset=utf-8")
            else:
                self._send_error_json(404, "not found")

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path != "/api/action":
                self._send_error_json(404, "not found")
                return
            if not self._gate(parsed, needs_token=True):
                return
            length = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                self._send_error_json(400, "bad json")
                return
            if not isinstance(body, dict):
                self._send_error_json(400, "body must be a JSON object")
                return
            try:
                arena.web_action(str(body.get("action", "")),
                                 body.get("amount"))
                state = arena.web_state()
                self._send(200, json.dumps(state).encode("utf-8"),
                           "application/json")
            except LegalActionError as exc:
                self._send_error_json(400, str(exc))

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    bound = server.server_address[1]  # port 0 picks a free port
    allowed_hosts.update({f"127.0.0.1:{bound}", f"localhost:{bound}"})
    return server


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_blinds(text: str) -> Tuple[int, int]:
    for sep in ("/", ",", "x"):
        if sep in text:
            a, b = text.split(sep, 1)
            return int(a), int(b)
    raise argparse.ArgumentTypeError(
        f"bad blinds {text!r} (expected e.g. 50/100)")


def parse_cli_action(
    raw: str,
    table: Optional[Table] = None,
    seat_idx: int = 0,
) -> Tuple[str, Optional[int]]:
    """Parse a CLI action string like ``call`` / ``raise 300`` / ``bet 150``."""
    parts = raw.strip().lower().split()
    if not parts:
        raise ValueError("empty action")
    word = parts[0]
    amount = int(parts[1]) if len(parts) > 1 else None
    if word in ("fold", "f"):
        return "fold", None
    if word in ("check", "x"):
        return "check", None
    if word in ("call", "c"):
        return "call", None
    if word in ("bet", "b"):
        return "bet", amount
    if word in ("raise", "r"):
        return "raise", amount
    if word in ("allin", "all-in", "a"):
        return "allin", None
    raise ValueError(f"unknown action {word!r}")


def parse_temperature(text: str) -> float:
    """Sampling temperature in [0, 2]; 0 keeps play deterministic."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"bad temperature {text!r}")
    if not 0.0 <= value <= 2.0:
        raise argparse.ArgumentTypeError("temperature must be in [0, 2]")
    return value


def parse_top_p(text: str) -> float:
    """Nucleus-sampling cutoff in (0, 1]."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"bad top-p {text!r}")
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError("top-p must be in (0, 1]")
    return value


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Live human-vs-Inkling elite table arena (local only).")
    parser.add_argument("--ui", choices=("cli", "web"), default="cli")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--seats", default="human,inkling",
                        help="comma list from: human, inkling, tight, "
                             "loose_passive, lag, calling_station (max 6)")
    parser.add_argument("--blinds", type=parse_blinds, default=(50, 100))
    parser.add_argument("--stack", type=int, default=10000)
    parser.add_argument("--mode", choices=("reset", "cash"), default="reset")
    parser.add_argument("--hands", type=int, default=0,
                        help="stop after N completed hands (0 = until quit)")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="inkling")
    parser.add_argument("--effort", default="none",
                        choices=("none", "low", "medium"))
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--seed", type=int, default=None,
                        help="seeds the deal and the mixed-strategy sampler")
    parser.add_argument("--temperature", type=parse_temperature, default=0.0,
                        help="Inkling sampling temperature in [0, 2]; 0 is "
                             "deterministic, ~0.3-0.7 for stochastic play")
    parser.add_argument("--top-p", dest="top_p", type=parse_top_p, default=None,
                        help="nucleus sampling cutoff in (0, 1]; unset = "
                             "endpoint default")
    parser.add_argument("--mixed-strategy", dest="mixed_strategy",
                        action="store_true",
                        help="ask Inkling for an optional probability "
                             "distribution over legal actions and sample it; "
                             "proposals are logged, never shown to humans")
    parser.add_argument("--shot-clock-secs", dest="shot_clock_secs",
                        type=parse_shot_clock, default=30.0,
                        help="human action clock in seconds; on expiry the "
                             "arena checks if legal, else folds. 0 disables")
    parser.add_argument("--export-pokerstars", dest="export_pokerstars",
                        default=None, metavar="PATH",
                        help="write the full session as a PokerStars hand "
                             "history on exit (operator copy)")
    parser.add_argument("--out", default="results/live_arena")
    return parser


def parse_shot_clock(text: str) -> float:
    """Human action clock in seconds; 0 disables it."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"bad shot clock {text!r}")
    if not math.isfinite(value) or value < 0.0:
        raise argparse.ArgumentTypeError("shot clock must be >= 0 seconds")
    return value


def config_from_args(args: argparse.Namespace) -> ArenaConfig:
    return ArenaConfig(
        seat_kinds=args.seats.split(","), small_blind=args.blinds[0],
        big_blind=args.blinds[1], starting_stack=args.stack,
        stack_mode=args.mode, seed=args.seed, endpoint=args.endpoint,
        model=args.model, reasoning_effort=args.effort,
        decision_timeout=args.timeout, out_dir=args.out,
        temperature=args.temperature, top_p=args.top_p,
        mixed_strategy=args.mixed_strategy,
        shot_clock_secs=args.shot_clock_secs)


def read_hero_line(arena: Arena, prompt: str) -> Optional[str]:
    """Read the hero's action line while the shot clock runs.

    Returns None when the clock expires before a line arrives.  With no clock
    running this is a plain ``input()``.
    """
    remaining = arena.clock_remaining()
    if remaining is None:
        return input(prompt)
    print(prompt, end="", flush=True)
    ready, _, _ = select.select([sys.stdin], [], [], remaining)
    if not ready:
        print()
        return None
    line = sys.stdin.readline()
    if line == "":
        raise EOFError
    return line.rstrip("\n")


def _finish_session(arena: Arena, args: argparse.Namespace) -> None:
    """Session-end exports: summary/report/hand history, plus PokerStars."""
    paths = arena.export_session()
    print("session exported:", paths)
    if args.export_pokerstars:
        out = arena.export_pokerstars(args.export_pokerstars)
        print("pokerstars hand history:", out)
    if arena.logger is not None:
        arena.logger.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    config = config_from_args(args)
    arena = Arena(config)
    arena.open_log(Path(config.out_dir) / "session.jsonl")

    if args.ui == "web":
        server = build_web_server(arena, port=args.port,
                                  seat_token=arena.hero_token)
        bound = server.server_address[1]
        print(f"Inkling Live Arena: http://127.0.0.1:{bound}/"
              f"#token={arena.hero_token}")
        print("  (local only; the token in the URL is the hero seat's login. "
              "Ctrl-C to stop)")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            _finish_session(arena, args)
            server.server_close()
        return 0

    # Interactive CLI mode.
    print(f"Live arena: {config.seat_kinds} | blinds "
          f"{config.small_blind}/{config.big_blind} | stack "
          f"{config.starting_stack} | mode {config.stack_mode} | "
          f"shot clock {config.shot_clock_secs:g}s")
    arena.next_hand()
    try:
        while True:
            arena.enforce_clock()
            table = arena.table
            if table.hand_over:
                for r in table.showdown_results:
                    print(f"  >> {r['seat']} wins {r['wins']} "
                          f"({r.get('hand', '')})")
                if args.hands and arena.hands_played >= args.hands:
                    break
                arena.next_hand()
                continue
            state = table.public_state(arena.hero_idx)
            print(f"\n--- Hand #{state['hand_number']} {state['street']} "
                  f"pot {state['pot']} board [{state['board']}] ---")
            for s in state["seats"]:
                cards = "---" if s["folded"] else (s["hole"] or "??")
                print(f"  {s['name']:<16} stack {s['stack']:>6} "
                      f"bet {s['bet_this_street']:>5} "
                      f"{'BTN ' if s['is_button'] else '    '}{cards}")
            turn = table.next_to_act()
            if turn != arena.hero_idx:
                arena.play_until_human_or_end()
                continue
            print("  legal:", ", ".join(state["legal"]))
            remaining = arena.clock_remaining()
            if remaining is not None:
                print(f"  shot clock: {remaining:.0f}s")
            raw = read_hero_line(arena, "your action> ")
            if raw is None:
                arena.enforce_clock(force=True)
                print("  !! shot clock expired: automatic action applied")
                continue
            raw = raw.strip()
            if raw in ("quit", "exit", "q"):
                break
            try:
                action, amount = parse_cli_action(raw)
                arena.apply_hero_action(action, amount)
            except (LegalActionError, ValueError) as exc:
                print(f"  !! {exc}")
    except EOFError:
        pass  # stdin closed: end the session cleanly
    _finish_session(arena, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
