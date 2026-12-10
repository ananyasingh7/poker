#!/usr/bin/env python3
# ABOUTME: 2-seat Heads-Up No-Limit Hold'em freezeout engine emitting canonical poker_action_v2 observations.
# ABOUTME: Supports 200bb stacks (no auto-top-up), pause/resume, post-hand AI <think> review, and full match replay.
"""Heads-Up No-Limit Texas Hold'em freezeout engine for human-vs-AI play and live spectating."""

from __future__ import annotations

import itertools
import random
import time
from dataclasses import dataclass, field
import sys
from pathlib import Path
from typing import Any

_EXP_DIR = str(Path(__file__).resolve().parent)
if _EXP_DIR not in sys.path:
    sys.path.insert(0, _EXP_DIR)
import canonical_schema as cs  # noqa: E402

RANKS = "23456789TJQKA"
SUITS = "cdhs"
RANK_VAL = {r: i + 2 for i, r in enumerate(RANKS)}
FULL_DECK = [f"{r}{s}" for r in RANKS for s in SUITS]
STREETS = ("preflop", "flop", "turn", "river")

SMALL_BLIND = 1
BIG_BLIND = 2
DEFAULT_STARTING_STACK = 400  # 200 bb at 1/2 blinds


def _eval_five(cards: list[str]) -> tuple[int, tuple[int, ...]]:
    """Return comparable ``(category, tiebreakers)`` for 5 cards (higher is better)."""
    vals = sorted((RANK_VAL[c[0]] for c in cards), reverse=True)
    suits = [c[1] for c in cards]
    is_flush = len(set(suits)) == 1
    uniq = sorted(set(vals), reverse=True)
    is_straight = False
    high_straight = 0
    if len(uniq) == 5:
        if uniq[0] - uniq[4] == 4:
            is_straight = True
            high_straight = uniq[0]
        elif uniq == [14, 5, 4, 3, 2]:
            is_straight = True
            high_straight = 5

    counts: dict[int, int] = {}
    for v in vals:
        counts[v] = counts.get(v, 0) + 1
    groups = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
    pattern = tuple(g[1] for g in groups)
    ordered = tuple(g[0] for g in groups)

    if is_straight and is_flush:
        return (8, (high_straight,))
    if pattern == (4, 1):
        return (7, ordered)
    if pattern == (3, 2):
        return (6, ordered)
    if is_flush:
        return (5, tuple(vals))
    if is_straight:
        return (4, (high_straight,))
    if pattern == (3, 1, 1):
        return (3, ordered)
    if pattern == (2, 2, 1):
        return (2, ordered)
    if pattern == (2, 1, 1, 1):
        return (1, ordered)
    return (0, tuple(vals))


HAND_NAMES = {
    8: "Straight Flush",
    7: "Four of a Kind",
    6: "Full House",
    5: "Flush",
    4: "Straight",
    3: "Three of a Kind",
    2: "Two Pair",
    1: "One Pair",
    0: "High Card",
}


def evaluate_seven(cards: list[str]) -> tuple[tuple[int, tuple[int, ...]], str]:
    """Return ``(best_rank_tuple, human_label)`` across all 5-card subsets."""
    best = max(_eval_five(list(comb)) for comb in itertools.combinations(cards, 5))
    return best, HAND_NAMES[best[0]]


@dataclass
class ThoughtRecord:
    """One AI decision record stored on a hand (hidden until hand finishes)."""

    street: str
    action: str
    amount: int | None
    thinking: str
    raw_text: str
    reasked: bool = False
    latency_ms: int = 0
    pot_before: int = 0
    board: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "street": self.street,
            "action": self.action,
            "amount": self.amount,
            "thinking": self.thinking,
            "raw_text": self.raw_text,
            "reasked": self.reasked,
            "latency_ms": self.latency_ms,
            "pot_before": self.pot_before,
            "board": list(self.board),
        }


@dataclass
class HandRecord:
    """Completed hand archive for post-hand and end-of-match review."""

    hand_number: int
    button: int  # 0 = human, 1 = AI
    starting_stacks: list[int]
    ending_stacks: list[int]
    human_hole: list[str]
    ai_hole: list[str]
    board: list[str]
    pot: int
    actions: list[dict[str, Any]]
    thoughts: list[ThoughtRecord]
    winner: int | None  # 0 = human, 1 = AI, None = split
    result_text: str
    net_human: int
    showdown: bool
    model_id: str
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hand_number": self.hand_number,
            "button": self.button,
            "starting_stacks": list(self.starting_stacks),
            "ending_stacks": list(self.ending_stacks),
            "human_hole": list(self.human_hole),
            "ai_hole": list(self.ai_hole),
            "board": list(self.board),
            "pot": self.pot,
            "actions": list(self.actions),
            "thoughts": [t.to_dict() for t in self.thoughts],
            "winner": self.winner,
            "result_text": self.result_text,
            "net_human": self.net_human,
            "showdown": self.showdown,
            "model_id": self.model_id,
            "timestamp": self.timestamp,
        }


class HeadsUpMatch:
    """2-seat Heads-Up No-Limit Hold'em freezeout match (Seat 0 = Human, Seat 1 = AI)."""

    def __init__(
        self,
        *,
        model_id: str = "grpo_v3",
        starting_stack: int = DEFAULT_STARTING_STACK,
        seed: int | None = None,
        player_name: str = "You",
    ) -> None:
        self.model_id = model_id
        self.starting_stack = int(starting_stack)
        self.seed = seed if seed is not None else random.SystemRandom().randrange(1, 2**31 - 1)
        self.rng = random.Random(self.seed)
        self.player_name = player_name

        # Match-level state (no auto-top-up!)
        self.stacks = [self.starting_stack, self.starting_stack]
        self.hand_number = 0
        self.button = 0  # alternates each hand; in HU, button == SB
        self.paused = False
        self.phase = "waiting"  # waiting | playing | hand_complete | match_over
        self.match_winner: int | None = None
        self.history: list[HandRecord] = []

        # Per-hand state
        self.deck: list[str] = []
        self.holes: list[list[str]] = [[], []]
        self.board: list[str] = []
        self.street_idx = 0
        self.pot = 0
        self.committed_street = [0, 0]
        self.committed_total = [0, 0]
        self.hand_start_stacks = [self.starting_stack, self.starting_stack]
        self.folded = [False, False]
        self.all_in = [False, False]
        self.acted_this_street = [False, False]
        self.current_bet = 0
        self.last_raise_size = BIG_BLIND
        self.to_act: int | None = None
        self.actions: list[dict[str, Any]] = []
        self.current_thoughts: list[ThoughtRecord] = []
        self.last_result_text = ""

        # Lightweight HUD stats for the AI (rolling human stats)
        self.human_vpip_hands = 0
        self.human_pfr_hands = 0
        self._human_vpip_this_hand = False
        self._human_pfr_this_hand = False

        self.start_next_hand()

    @property
    def street(self) -> str:
        return STREETS[self.street_idx]

    def toggle_pause(self, paused: bool | None = None) -> bool:
        self.paused = (not self.paused) if paused is None else bool(paused)
        return self.paused

    def restart(self, *, model_id: str | None = None, seed: int | None = None) -> None:
        """Reset stacks to 200 bb and begin a fresh freezeout match."""
        if model_id:
            self.model_id = model_id
        self.seed = seed if seed is not None else random.SystemRandom().randrange(1, 2**31 - 1)
        self.rng = random.Random(self.seed)
        self.stacks = [self.starting_stack, self.starting_stack]
        self.hand_number = 0
        self.button = 0
        self.paused = False
        self.phase = "waiting"
        self.match_winner = None
        self.history = []
        self.human_vpip_hands = 0
        self.human_pfr_hands = 0
        self.start_next_hand()

    def start_next_hand(self) -> None:
        """Deal the next hand unless someone is eliminated or match is paused."""
        if self.stacks[0] <= 0 or self.stacks[1] <= 0:
            self.phase = "match_over"
            self.match_winner = 0 if self.stacks[1] <= 0 else 1
            self.to_act = None
            return
        if self.hand_number > 0:
            self.button = 1 - self.button
        self.hand_number += 1
        self.phase = "playing"
        self.paused = False
        self.hand_start_stacks = list(self.stacks)
        self.deck = list(FULL_DECK)
        self.rng.shuffle(self.deck)
        self.holes = [[self.deck.pop(), self.deck.pop()], [self.deck.pop(), self.deck.pop()]]
        self.board = []
        self.street_idx = 0
        self.pot = 0
        self.committed_street = [0, 0]
        self.committed_total = [0, 0]
        self.folded = [False, False]
        self.all_in = [False, False]
        self.acted_this_street = [False, False]
        self.actions = []
        self.current_thoughts = []
        self.last_result_text = ""
        self._human_vpip_this_hand = False
        self._human_pfr_this_hand = False

        # Heads-up blinds: Button posts SB (1), other seat posts BB (2)
        sb = self.button
        bb = 1 - self.button
        sb_amt = self._post(sb, SMALL_BLIND)
        bb_amt = self._post(bb, BIG_BLIND)
        self.current_bet = max(sb_amt, bb_amt)
        self.last_raise_size = BIG_BLIND
        self.actions.append({"street": "preflop", "seat": sb, "action": "post_sb", "amount": sb_amt})
        self.actions.append({"street": "preflop", "seat": bb, "action": "post_bb", "amount": bb_amt})

        # If either player was forced all-in by blinds, run out board immediately
        if self.all_in[0] or self.all_in[1]:
            if self.committed_street[0] == self.committed_street[1] or (self.all_in[0] and self.all_in[1]):
                self._runout_showdown()
                return
            # Non-all-in player still decides whether to call the larger blind
            self.to_act = bb if self.all_in[sb] else sb
            if self.committed_street[self.to_act] >= self.current_bet:
                self._runout_showdown()
                return
        else:
            # Heads-up preflop: Button/SB acts first
            self.to_act = sb

    def _post(self, seat: int, amount: int) -> int:
        actual = min(self.stacks[seat], max(0, amount))
        self.stacks[seat] -= actual
        self.committed_street[seat] += actual
        self.committed_total[seat] += actual
        self.pot += actual
        if self.stacks[seat] == 0:
            self.all_in[seat] = True
        return actual

    def legal_actions(self, seat: int | None = None) -> dict[str, Any]:
        """Return canonical ``legal`` dict matching ``src/engine.rs``."""
        s = self.to_act if seat is None else seat
        if s is None or self.phase != "playing" or s != self.to_act:
            return {
                "fold": False,
                "check": False,
                "call": None,
                "min_raise_to": None,
                "max_raise_to": None,
                "short_all_in_to": None,
            }
        opp = 1 - s
        to_call = max(0, self.current_bet - self.committed_street[s])
        stack = self.stacks[s]
        can_fold = to_call > 0
        can_check = to_call == 0
        call_amt = min(to_call, stack) if to_call > 0 else None

        max_to = self.committed_street[s] + stack
        # Opponent must have chips left to call a raise
        if self.all_in[opp] or stack <= to_call:
            min_r, max_r, short_ai = None, None, None
        else:
            min_full_raise = (
                self.current_bet + self.last_raise_size
                if self.current_bet > 0
                else BIG_BLIND
            )
            if max_to >= min_full_raise:
                min_r, max_r, short_ai = min_full_raise, max_to, None
            else:
                min_r, max_r, short_ai = None, None, max_to

        return {
            "fold": can_fold,
            "check": can_check,
            "call": call_amt,
            "min_raise_to": min_r,
            "max_raise_to": max_r,
            "short_all_in_to": short_ai,
        }

    def apply_action(
        self,
        seat: int,
        action: str,
        amount: int | None = None,
        *,
        thought: ThoughtRecord | None = None,
    ) -> dict[str, Any]:
        """Validate and apply an action for ``seat`` (0 = human, 1 = AI)."""
        if self.phase != "playing":
            raise ValueError(f"Cannot act in phase {self.phase!r}")
        if self.paused:
            raise ValueError("Match is paused")
        if seat != self.to_act:
            raise ValueError(f"Not seat {seat}'s turn (to_act={self.to_act})")

        legal = self.legal_actions(seat)
        act = str(action).strip().lower()
        if act not in ("fold", "check", "call", "raise_to"):
            raise ValueError(f"Unknown action {action!r}")

        if thought is not None:
            self.current_thoughts.append(thought)

        if act == "fold":
            if not legal["fold"]:
                raise ValueError("Fold is not legal when nothing to call")
            self.folded[seat] = True
            self.actions.append({"street": self.street, "seat": seat, "action": "fold", "amount": None})
            self._finish_by_fold(winner=1 - seat)
            return self.actions[-1]

        if act == "check":
            if not legal["check"]:
                raise ValueError("Check is not legal when facing a bet")
            self.acted_this_street[seat] = True
            self.actions.append({"street": self.street, "seat": seat, "action": "check", "amount": None})
        elif act == "call":
            if legal["call"] is None:
                raise ValueError("Call is not legal")
            paid = self._post(seat, legal["call"])
            if seat == 0 and self.street == "preflop":
                self._human_vpip_this_hand = True
            self.acted_this_street[seat] = True
            self.actions.append({"street": self.street, "seat": seat, "action": "call", "amount": paid})
        else:
            # raise_to
            if amount is None or isinstance(amount, bool) or not isinstance(amount, int):
                raise ValueError("raise_to requires an integer amount")
            lo, hi, short_ai = legal["min_raise_to"], legal["max_raise_to"], legal["short_all_in_to"]
            if short_ai is not None and amount == short_ai:
                pass
            elif lo is not None and hi is not None and lo <= amount <= hi:
                pass
            else:
                raise ValueError(
                    f"Illegal raise_to={amount} (min={lo}, max={hi}, short_all_in={short_ai})"
                )
            delta = amount - self.committed_street[seat]
            prev_bet = self.current_bet
            self._post(seat, delta)
            new_bet = self.committed_street[seat]
            if new_bet > prev_bet:
                raise_inc = new_bet - prev_bet
                if raise_inc >= self.last_raise_size:
                    self.last_raise_size = raise_inc
                self.current_bet = new_bet
                self.acted_this_street[1 - seat] = False
            self.acted_this_street[seat] = True
            if seat == 0 and self.street == "preflop":
                self._human_vpip_this_hand = True
                self._human_pfr_this_hand = True
            self.actions.append({"street": self.street, "seat": seat, "action": "raise_to", "amount": new_bet})

        # Advance turn, street, or showdown
        opp = 1 - seat
        bets_matched = self.committed_street[0] == self.committed_street[1]
        if bets_matched and (self.all_in[0] or self.all_in[1]):
            self._runout_showdown()
        elif self.all_in[seat] and self.committed_street[seat] < self.committed_street[opp]:
            # Short all-in call: refund uncalled excess to opp and run out showdown
            excess = self.committed_street[opp] - self.committed_street[seat]
            self.stacks[opp] += excess
            self.committed_street[opp] -= excess
            self.committed_total[opp] -= excess
            self.pot -= excess
            self._runout_showdown()
        elif bets_matched and self.acted_this_street[0] and self.acted_this_street[1]:
            if self.street_idx == 3:
                self._finish_showdown()
            else:
                self._advance_street()
        else:
            self.to_act = opp

        return self.actions[-1]

    def _advance_street(self) -> None:
        self.street_idx += 1
        if self.street_idx == 1:
            self.board.extend([self.deck.pop(), self.deck.pop(), self.deck.pop()])
        else:
            self.board.append(self.deck.pop())
        self.committed_street = [0, 0]
        self.current_bet = 0
        self.last_raise_size = BIG_BLIND
        self.acted_this_street = [False, False]
        # Heads-up postflop: BB (non-button) acts first
        self.to_act = 1 - self.button

    def _runout_showdown(self) -> None:
        # Refund any uncalled bet difference first
        if self.committed_total[0] != self.committed_total[1]:
            hi_seat = 0 if self.committed_total[0] > self.committed_total[1] else 1
            diff = abs(self.committed_total[0] - self.committed_total[1])
            self.stacks[hi_seat] += diff
            self.committed_total[hi_seat] -= diff
            self.pot -= diff
        while len(self.board) < 5:
            self.board.append(self.deck.pop())
        self.street_idx = 3
        self._finish_showdown()

    def _finish_by_fold(self, winner: int) -> None:
        self.stacks[winner] += self.pot
        who = self.player_name if winner == 0 else f"AI ({self.model_id})"
        self._record_hand_end(
            winner=winner,
            result_text=f"{who} wins {self.pot} chips (opponent folded)",
            showdown=False,
        )

    def _finish_showdown(self) -> None:
        r0, name0 = evaluate_seven(self.holes[0] + self.board)
        r1, name1 = evaluate_seven(self.holes[1] + self.board)
        if r0 > r1:
            self.stacks[0] += self.pot
            winner: int | None = 0
            text = f"{self.player_name} wins {self.pot} chips with {name0} vs {name1}"
        elif r1 > r0:
            self.stacks[1] += self.pot
            winner = 1
            text = f"AI ({self.model_id}) wins {self.pot} chips with {name1} vs {name0}"
        else:
            half = self.pot // 2
            rem = self.pot - 2 * half
            self.stacks[0] += half + (rem if self.button == 1 else 0)
            self.stacks[1] += half + (rem if self.button == 0 else 0)
            winner = None
            text = f"Split pot ({self.pot} chips) — both {name0}"
        self._record_hand_end(winner=winner, result_text=text, showdown=True)

    def _record_hand_end(self, *, winner: int | None, result_text: str, showdown: bool) -> None:
        if self._human_vpip_this_hand:
            self.human_vpip_hands += 1
        if self._human_pfr_this_hand:
            self.human_pfr_hands += 1
        self.to_act = None
        self.last_result_text = result_text
        rec = HandRecord(
            hand_number=self.hand_number,
            button=self.button,
            starting_stacks=list(self.hand_start_stacks),
            ending_stacks=list(self.stacks),
            human_hole=list(self.holes[0]),
            ai_hole=list(self.holes[1]),
            board=list(self.board),
            pot=self.pot,
            actions=list(self.actions),
            thoughts=list(self.current_thoughts),
            winner=winner,
            result_text=result_text,
            net_human=self.stacks[0] - self.hand_start_stacks[0],
            showdown=showdown,
            model_id=self.model_id,
        )
        self.history.append(rec)
        if self.stacks[0] <= 0 or self.stacks[1] <= 0:
            self.phase = "match_over"
            self.match_winner = 0 if self.stacks[1] <= 0 else 1
        else:
            self.phase = "hand_complete"

    def build_ai_observation(self) -> dict[str, Any]:
        """Construct the exact canonical ``poker_action_v2`` PlayerView for Seat 1 (AI)."""
        legal = self.legal_actions(1)
        to_call = legal["call"] or 0
        pot_odds = round(to_call / (self.pot + to_call), 4) if to_call > 0 else 0.0
        eff_stack = min(self.stacks[0], self.stacks[1])
        spr = round(eff_stack / max(1, self.pot), 2)
        played = max(1, len(self.history))
        vpip = round(self.human_vpip_hands / played, 3) if self.history else None
        pfr = round(self.human_pfr_hands / played, 3) if self.history else None

        obs: dict[str, Any] = {
            "protocol": 2,
            "seat": 1,
            "button": self.button,
            "hand": self.hand_number,
            "street": self.street,
            "blinds": [SMALL_BLIND, BIG_BLIND],
            "pot": self.pot,
            "hole": list(self.holes[1]),
            "board": list(self.board),
            "players": [
                {
                    "seat": 0,
                    "stack": self.stacks[0],
                    "committed": self.committed_street[0],
                    "total_committed": self.committed_total[0],
                    "folded": self.folded[0],
                    "all_in": self.all_in[0],
                },
                {
                    "seat": 1,
                    "stack": self.stacks[1],
                    "committed": self.committed_street[1],
                    "total_committed": self.committed_total[1],
                    "folded": self.folded[1],
                    "all_in": self.all_in[1],
                },
            ],
            "history": list(self.actions),
            "legal": legal,
            "decision_aids": {
                "to_call": to_call,
                "pot_odds": pot_odds,
                "effective_stack": eff_stack,
                "spr": spr,
            },
            "hud_stats": [
                {
                    "seat": 0,
                    "hands_played": len(self.history),
                    "vpip": vpip,
                    "pfr": pfr,
                }
            ],
        }
        return obs

    def serialize_ai_prompt(self) -> str:
        return cs.serialize_observation(self.build_ai_observation())

    def to_client_state(self, *, role: str = "player") -> dict[str, Any]:
        """Serialize state safely for either ``player`` or ``spectator`` view.

        AI hole cards and ``<think>`` traces stay hidden during live play and
        unlock as soon as the hand finishes (``hand_complete`` or ``match_over``).
        """
        reveal_ai = self.phase in ("hand_complete", "match_over")
        human_net_bb = round((self.stacks[0] - self.starting_stack) / BIG_BLIND, 1)
        ai_net_bb = round((self.stacks[1] - self.starting_stack) / BIG_BLIND, 1)
        return {
            "role": role,
            "model_id": self.model_id,
            "player_name": self.player_name,
            "phase": self.phase,
            "paused": self.paused,
            "hand_number": self.hand_number,
            "button": self.button,
            "street": self.street,
            "pot": self.pot,
            "blinds": [SMALL_BLIND, BIG_BLIND],
            "starting_stack": self.starting_stack,
            "stacks": list(self.stacks),
            "committed_street": list(self.committed_street),
            "human_net_bb": human_net_bb,
            "ai_net_bb": ai_net_bb,
            "human_hole": list(self.holes[0]),
            "ai_hole": list(self.holes[1]) if reveal_ai else ["??", "??"],
            "board": list(self.board),
            "to_act": self.to_act,
            "legal": self.legal_actions(0) if (role == "player" and self.to_act == 0 and not self.paused) else None,
            "actions": list(self.actions),
            "current_thoughts": [t.to_dict() for t in self.current_thoughts] if reveal_ai else [],
            "current_thoughts_count": len(self.current_thoughts),
            "last_result_text": self.last_result_text,
            "match_winner": self.match_winner,
            "hands_completed": len(self.history),
            "history": [h.to_dict() for h in self.history],
        }
