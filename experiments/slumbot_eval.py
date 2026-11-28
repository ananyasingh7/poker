#!/usr/bin/env python3
"""Slumbot public-API HUNL evaluation harness (strict local model).

Phase 2D support for the Inkling poker project: benchmark a *local* Inkling
checkpoint against the free public Slumbot HUNL CFR API
(``https://slumbot.com/api/new_hand`` + ``https://slumbot.com/api/act``,
200 bb stacks (20,000 chips), 50/100 blinds) so we can measure ungameable
external mbb/hand performance at zero LLM cost.

Cost / safety contract (mirrors ``training_guard`` + ``pokerbench_eval``):

1. The LLM (hero) is served by a strictly *local* endpoint —
   ``http://127.0.0.1:PORT`` / ``localhost`` / ``::1`` only — validated via
   :func:`training_guard.require_local_endpoint` at construction and again
   before every request (defense in depth).
2. The opponent (Slumbot) is a *free* public API: its base URL must be
   strictly ``https://slumbot.com/api`` (https scheme, slumbot.com host,
   /api path). A ``localhost`` mock URL is accepted only for tests; any
   other hostname is refused.
3. Slumbot plays for free; the LLM endpoint is local, so a full run costs
   zsh.00 in LLM spend.

Slumbot action-string protocol (task spec)::

    k        check
    c        call
    f        fold
    b<N>     bet/raise to a total *street* contribution of N chips (the
             total the bettor has put into the *current* street)
    '/'      street separator (preflop / flop / turn / river)

One token per player action, alternating across players; on each street the
first token belongs to that street's first actor. Preflop the first actor is
the small blind (who starts with 50 posted vs. the big blind's 100, so the
SB may fold, call or raise but never check); postflop the *other* player
acts first. Blinds are implicit (as in Slumbot), never written as tokens.

Example: ``"b300/kc"`` — preflop the SB (first actor) bets 300 over the
blinds and the BB calls; on the flop the BB (now first actor) checks and the
SB checks back.

Metrics: mean mbb/hand (1 big blind = 100 chips; 1 mbb = 0.001 bb), bb/100,
and a percentile bootstrap 95% CI over per-hand results. Per-hand records
are appended to a JSONL file; re-invoking the runner skips hand seeds
already present, so an interrupted run can simply be re-run.

Reasoning traces: ``reasoning_effort=none`` models answer directly with a
JSON object (an ``action`` / ``move`` / ``bet`` key);
``reasoning_effort=low`` models may wrap the same object in a
``<​think>...<​/think>`` block, which is stripped and kept separately as a
reasoning trace. Mixed strategies may return action probabilities, which can
be sampled with a deterministic seeded RNG.

CLI usage::

    python experiments/slumbot_eval.py eval \\
        --endpoint http://127.0.0.1:8000 --model inkling-peft:free \\
        --out runs/slumbot/hands.jsonl --hands 100 --seed 0
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import re
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlparse

# Make sibling imports work both as a script and as a plain module import.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from training_guard import require_local_endpoint  # noqa: E402

__all__ = [
    "BB",
    "SB",
    "STACK",
    "STREET_NAMES",
    "SLUMBOT_HOST",
    "SLUMBOT_BASE",
    "require_slumbot_opponent",
    "SlumbotState",
    "parse_action_string",
    "format_action_string",
    "made_hand_facts",
    "legal_actions",
    "render_prompt",
    "LLMDecision",
    "LocalLLMClient",
    "parse_action",
    "sample_mixed_action",
    "evaluate_action_result",
    "mbb_from_payoff",
    "bb_per_100",
    "bootstrap_ci",
    "summarize_payoffs",
    "SlumbotSession",
    "cmd_eval",
    "build_parser",
    "main",
]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# 200 bb stacks of 100 chips; 50/100 blinds.
BB = 100
SB = 50
STACK = 20000  # 200 * BB

STREET_NAMES = ("preflop", "flop", "turn", "river")

# The free public Slumbot API. Strict https + host; anything else is refused
# (or must be the localhost mock used by tests).
SLUMBOT_HOST = "slumbot.com"
SLUMBOT_BASE = f"https://{SLUMBOT_HOST}/api"


def require_slumbot_opponent(base_url: str) -> str:
    """Validate the *opponent* base URL.

    Strictly ``https://slumbot.com/api...`` — the free public API. The only
    other accepted form is a localhost mock (``127.0.0.1`` / ``localhost`` /
    ``::1``) used by tests; any other hostname, or plain http against
    slumbot.com, is refused.
    """
    if not isinstance(base_url, str) or not base_url.strip():
        raise RuntimeError(
            "Slumbot guard: an opponent base URL is required. Refusing to "
            "proceed without an explicit endpoint."
        )
    try:
        parsed = urlparse(base_url.strip())
    except ValueError as exc:
        raise RuntimeError(
            f"Slumbot guard: opponent URL '{base_url}' could not be parsed "
            "as a URL."
        ) from exc
    scheme = (parsed.scheme or "").lower()
    hostname = (parsed.hostname or "").lower()
    path = (parsed.path or "").rstrip("/")
    if hostname in {SLUMBOT_HOST, f"api.{SLUMBOT_HOST}"}:
        if scheme != "https":
            raise RuntimeError(
                f"Slumbot guard: opponent URL '{base_url}' must use https."
            )
        if not path.startswith("/api"):
            raise RuntimeError(
                f"Slumbot guard: opponent URL '{base_url}' must point at "
                "the /api path."
            )
        return base_url.strip()
    if hostname in {"127.0.0.1", "localhost", "::1"}:
        if scheme not in {"http", "https"}:
            raise RuntimeError(
                f"Slumbot guard: local mock URL '{base_url}' must be http(s)."
            )
        return base_url.strip()
    raise RuntimeError(
        f"Slumbot guard: opponent URL '{base_url}' is neither the free "
        f"public https://{SLUMBOT_HOST}/api API nor a localhost test mock. "
        "Refusing to play a paid/unauthorized opponent."
    )


# ---------------------------------------------------------------------------
# Slumbot action-string state parser
# ---------------------------------------------------------------------------


@dataclass
class SlumbotState:
    """Parsed Slumbot hand state.

    ``contributions[s]`` is the per-player chips committed on street ``s``
    (players keyed as ``"hero"`` and ``"villain"``; the LLM is the hero,
    Slumbot the villain). ``street`` indexes :data:`STREET_NAMES`. The hand
    is ``complete`` once someone folds or the river betting closes.
    ``street_tokens[s]`` keeps the raw parsed tokens so
    :func:`format_action_string` can round-trip them exactly.
    """

    street: int = 0
    contributions: list[dict[str, int]] = field(
        default_factory=lambda: [{} for _ in STREET_NAMES]
    )
    street_tokens: dict[int, list[str]] = field(default_factory=dict)
    street_first_actor: dict[int, str] = field(default_factory=dict)
    min_raise_increment: dict[int, int] = field(
        default_factory=lambda: {s: BB for s in range(len(STREET_NAMES))}
    )
    hero_next: bool = True
    hero_acts_first_preflop: bool = True
    complete: bool = False
    folded_player: str | None = None

    # -- bookkeeping -------------------------------------------------------

    def other(self, player: str) -> str:
        return "villain" if player == "hero" else "hero"

    def total_pot(self) -> int:
        return sum(sum(street.values()) for street in self.contributions)

    def stack(self, player: str) -> int:
        spent = sum(street.get(player, 0) for street in self.contributions)
        return STACK - spent

    def last_bet(self, street: int | None = None) -> int:
        """Largest street contribution on the street (0 when no one has bet)."""
        street = self.street if street is None else street
        values = self.contributions[street].values()
        return max(values, default=0)

    def call_price(self, player: str) -> int:
        """Chips `player` must add to match the current outstanding bet."""
        to_call = self.last_bet() - self.contributions[self.street].get(player, 0)
        return max(0, min(to_call, self.stack(player)))

    def max_bet_to(self, player: str) -> int:
        """Total street contribution of an all-in by `player`."""
        return self.contributions[self.street].get(player, 0) + self.stack(player)

    def min_bet_size(self) -> int:
        """Minimum *new* bet (chips) on the current street: one big blind."""
        return BB

    def min_raise_to(self, player: str) -> int:
        """Minimum legal total street contribution for a raise by `player`."""
        outstanding = self.last_bet()
        return outstanding + self.min_raise_increment[self.street]

    def street_name(self) -> str:
        return STREET_NAMES[min(self.street, len(STREET_NAMES) - 1)]

    def pot_odds(self, player: str) -> float:
        price = self.call_price(player)
        if price <= 0:
            return float("inf")
        return (self.total_pot() + price) / price

    def spr(self, player: str) -> float:
        pot = self.total_pot()
        if pot <= 0:
            return float("inf")
        return self.stack(player) / pot

    def _advance_street(self) -> None:
        """Close the current street and open the next one."""
        if self.street >= len(STREET_NAMES) - 1:
            # River betting closed: showdown.
            self.complete = True
            self.street = len(STREET_NAMES)  # sentinel: hand over
            return
        previous_first = self.street_first_actor[self.street]
        self.street += 1
        # Postflop the *other* player acts first.
        next_first = self.other(previous_first) if self.street > 0 else previous_first
        self.street_first_actor[self.street] = next_first
        self.hero_next = next_first == "hero"

    # -- legality -----------------------------------------------------------

    def legal_actions_for(self, player: str) -> list[str]:
        """Protocol action strings `player` may legally take right now."""
        if self.complete or self.street >= len(STREET_NAMES):
            return []
        price = self.call_price(player)
        if price > 0:
            # Facing a bet (or the SB facing the BB): fold / call / raise.
            actions = ["f", "c"]
            min_to = self.min_raise_to(player)
            cap = self.max_bet_to(player)
            if min_to <= cap:
                actions.append(f"b{min_to}")
            if cap > self.last_bet():
                actions.append(f"b{cap}")  # all-in
            # De-duplicate while keeping order.
            return list(dict.fromkeys(actions))
        # Facing no bet: check or bet (min bet = one big blind).
        actions = ["k"]
        bet_to = self.contributions[self.street].get(player, 0) + self.min_bet_size()
        if bet_to <= self.max_bet_to(player):
            actions.append(f"b{bet_to}")
        return actions


def _split_streets(history: str) -> list[list[str]]:
    """Split an action string into per-street token lists."""
    streets: list[list[str]] = []
    for part in history.strip().split("/"):
        tokens = [t for t in part.strip().split() if t]
        if tokens:
            streets.append(tokens)
    return streets


def _append_token(state: SlumbotState, token: str) -> None:
    """Apply one protocol action token to the running state."""
    token = token.strip().lower()
    match = re.match(r"^(k|c|f|b(\d+))$", token)
    if not match:
        raise ValueError(f"Invalid Slumbot action token: {token!r}")
    if state.complete:
        raise ValueError(f"Action {token!r} applied to a complete hand")

    street = state.street
    player = "hero" if state.hero_next else "villain"
    contribs = state.contributions[street]

    kind = match.group(1)
    if kind == "f":
        state.street_tokens.setdefault(street, []).append(token)
        state.folded_player = player
        state.complete = True
        return
    if kind == "k":
        if state.call_price(player) > 0:
            raise ValueError(f"Check {token!r} while facing a bet")
        # The street closes only once *both* players have checked; the first
        # player's check must leave the second player still to act.
        already_acted = len(state.street_tokens.get(street, [])) > 0
        state.street_tokens.setdefault(street, []).append(token)
        state.hero_next = not state.hero_next
        if already_acted:
            state._advance_street()
        return
    if kind == "c":
        price = state.call_price(player)
        contribs[player] = contribs.get(player, 0) + price
        state.street_tokens.setdefault(street, []).append(token)
        state.hero_next = not state.hero_next
        state._advance_street()
        return
    # Bet / raise: b<N> sets the total street contribution to N.
    amount = int(match.group(2))
    current = contribs.get(player, 0)
    cap = state.max_bet_to(player)
    if amount <= state.last_bet() or amount < state.min_raise_to(player) or amount > cap:
        raise ValueError(
            f"Illegal bet {token!r} for {player} on street {street} "
            f"(legal range: min {max(state.min_raise_to(player), state.last_bet() + 1)}"
            f", all-in {cap})"
        )
    state.min_raise_increment[street] = amount - state.last_bet()
    contribs[player] = amount
    state.street_tokens.setdefault(street, []).append(token)
    state.hero_next = not state.hero_next


def parse_action_string(
    history: str, hero_acts_first_preflop: bool = True
) -> SlumbotState:
    """Parse a Slumbot action string into a :class:`SlumbotState`.

    ``history`` like ``"b300/kc"``: preflop the SB (first actor) bet 300 and
    the BB called; on the flop the BB (now first actor) checked and the SB
    checked back. One token per player action, alternating; the first token
    on each street belongs to that street's first actor.
    """
    state = SlumbotState()
    state.hero_acts_first_preflop = bool(hero_acts_first_preflop)
    preflop_first = "hero" if hero_acts_first_preflop else "villain"
    state.street_first_actor[0] = preflop_first
    state.hero_next = preflop_first == "hero"
    # Seed the implicit blinds: the preflop first actor posts the SB, the
    # other player the BB.
    state.contributions[0][preflop_first] = SB
    state.contributions[0][state.other(preflop_first)] = BB

    # Flatten so trailing actions after the hand ends are caught, not skipped.
    all_tokens = [t for street_tokens in _split_streets(history) for t in street_tokens]
    for index, token in enumerate(all_tokens):
        _append_token(state, token)
        if state.complete and index < len(all_tokens) - 1:
            raise ValueError(
                f"Action {all_tokens[index + 1]!r} after the hand was already "
                "complete (fold or river close)"
            )
    return state


def format_action_string(state: SlumbotState) -> str:
    """Round-trip a parsed state back to a whitespace-normalized string.

    Tokens are preserved exactly as parsed, so checks (which leave no
    contribution trace) round-trip faithfully.
    """
    return "/".join(
        " ".join(state.street_tokens[index]) for index in sorted(state.street_tokens)
    )


# ---------------------------------------------------------------------------
# Hand evaluation: made-hand facts and draws from hero hole cards + board
# ---------------------------------------------------------------------------

RANKS = "23456789TJQKA"
RANK_VALUE = {r: i + 2 for i, r in enumerate(RANKS)}

_CATEGORIES = {
    8: "straight flush",
    7: "four of a kind",
    6: "full house",
    5: "flush",
    4: "straight",
    3: "three of a kind",
    2: "two pair",
    1: "pair",
    0: "high card",
}


def parse_cards(text: str) -> list[str]:
    """Parse a card string like ``'Ac Kd 4c 5c'`` into normalized cards."""
    cards = [c.strip().upper() for c in text.replace(",", " ").split() if c.strip()]
    for card in cards:
        if len(card) != 2 or card[0] not in RANK_VALUE or card[1] not in "SHDC":
            raise ValueError(f"Invalid card: {card!r}")
    return cards


def _rank5(cards: Sequence[str]) -> tuple[int, ...]:
    """Rank one 5-card hand; higher tuples beat lower tuples."""
    values = sorted((RANK_VALUE[c[0]] for c in cards), reverse=True)
    is_flush = len({c[1] for c in cards}) == 1
    unique = sorted(set(values), reverse=True)
    is_straight = len(unique) == 5 and unique[0] - unique[4] == 4
    if not is_straight and values[0] == 14 and values[1] == 5:
        is_straight = True  # wheel A-2-3-4-5
        unique = [5, 4, 3, 2, 1]
    counts = sorted(
        {v: values.count(v) for v in unique}.items(), key=lambda kv: (-kv[1], -kv[0])
    )
    shape = tuple(count for _, count in counts)
    if is_straight and is_flush:
        return (8, *unique)
    if shape == (4, 1):
        return (7, counts[0][0], counts[1][0])
    if shape == (3, 2):
        return (6, counts[0][0], counts[1][0])
    if is_flush:
        return (5, *values)
    if is_straight:
        return (4, *unique)
    if shape == (3, 1, 1):
        return (3, counts[0][0], counts[1][0], counts[2][0])
    if shape == (2, 2, 1):
        return (2, counts[0][0], counts[1][0], counts[2][0])
    if shape == (2, 1, 1, 1):
        return (1, counts[0][0], counts[1][0], counts[2][0], counts[3][0])
    return (0, *values)


def best_seven_rank(cards: Sequence[str]) -> tuple[int, ...]:
    """Best 5-of-7 rank (also handles 5- or 6-card boards pre-flop... n/a)."""
    if len(cards) < 5:
        raise ValueError("Need at least 5 cards to rank a hand")
    return max(_rank5(combo) for combo in itertools.combinations(cards, 5))


def _category(rank: tuple[int, ...]) -> str:
    return _CATEGORIES[rank[0]]


def _is_five_straight(window: set[int]) -> bool:
    """True iff 5 distinct ranks form a straight (wheel included)."""
    if len(window) != 5:
        return False
    ordered = sorted(window)
    if ordered[-1] - ordered[0] == 4:
        return True
    return window == {14, 2, 3, 4, 5}


def _straight_extensions(ranks: set[int]) -> tuple[int, int]:
    """(oed_count, gutshot_count) for 4-card runs among `ranks`.

    A run {s..s+3} is an open-ender when a card on *either* end completes a
    straight; when only one end completes, it is a gutshot. Single-gap
    holdings (e.g. 6-7-9-T missing the 8) count as gutshots too.
    """
    oed = gut = 0
    for start in range(2, 12):
        run = set(range(start, start + 4))
        if run <= ranks:
            completions = 0
            for missing in (start - 1, start + 4):
                if 2 <= missing <= 14 and missing not in run:
                    if _is_five_straight(run | {missing}):
                        completions += 1
            # The wheel gives a 2-3-4-5 run a second out (the ace).
            if start == 2 and 14 not in run and _is_five_straight(run | {14}):
                completions += 1
            if completions >= 2:
                oed += 1
            elif completions == 1:
                gut += 1
        else:
            # Single-gap gutshot: some 5-window shares exactly 4 ranks and
            # the 4 shared ranks are *not* consecutive (that case is an
            # open-ender, already counted above).
            window = set(range(start, start + 5))
            missing = window - ranks
            present = sorted(window & ranks)
            if (
                len(missing) == 1
                and len(present) == 4
                and present[3] - present[0] != 3
            ):
                gut += 1
    return oed, gut


def made_hand_facts(hole_cards: str, board: str) -> dict[str, Any]:
    """Made-hand + draw facts from hero's two hole cards and the board."""
    hero = parse_cards(hole_cards)
    board_cards = parse_cards(board)
    if len(hero) != 2:
        raise ValueError(f"HUNL hero must hold exactly 2 cards, got {hero!r}")
    if len(board_cards) not in (0, 3, 4, 5):
        raise ValueError(
            f"Board must have 0, 3, 4, or 5 cards, got {board_cards!r}"
        )

    all_cards = hero + board_cards
    facts: dict[str, Any] = {
        "street": STREET_NAMES[0 if not board_cards else len(board_cards) - 2],
        "hero_cards": hero,
        "board_cards": board_cards,
    }
    made_category: int | None = None
    if len(board_cards) >= 3:
        best = best_seven_rank(all_cards)
        facts["made_hand"] = _category(best)
        facts["made_hand_category"] = best[0]
        made_category = best[0]
    else:
        facts["made_hand"] = "preflop"
        facts["made_hand_category"] = None

    suits: dict[str, int] = {}
    for card in all_cards:
        suits[card[1]] = suits.get(card[1], 0) + 1
    # A flush is already made (or better) when 5+ cards share a suit.
    facts["flush_draw"] = (
        max(suits.values()) == 4
        and (made_category is None or made_category < 5)
    )

    ranks = {RANK_VALUE[c[0]] for c in all_cards}
    facts["open_ended_straight_draw"] = False
    facts["gutshot_draw"] = False
    if len(board_cards) >= 3 and (made_category is None or made_category not in (4, 8)):
        oed, gut = _straight_extensions(ranks)
        facts["open_ended_straight_draw"] = oed > 0
        facts["gutshot_draw"] = gut > 0

    if board_cards:
        board_high = max(RANK_VALUE[c[0]] for c in board_cards)
        facts["overcards"] = sum(RANK_VALUE[c[0]] > board_high for c in hero)
        facts["pair_on_board"] = (
            len({RANK_VALUE[c[0]] for c in board_cards}) < len(board_cards)
        )
    else:
        facts["overcards"] = 0
        facts["pair_on_board"] = False
    return facts


# ---------------------------------------------------------------------------
# Legal actions + prompt rendering
# ---------------------------------------------------------------------------


def legal_actions(state: SlumbotState, player: str = "hero") -> list[str]:
    """Protocol action strings legal for `player` in `state`."""
    return state.legal_actions_for(player)


def render_prompt(state: SlumbotState, hole_cards: str, board: str) -> str:
    """Render the model-facing prompt for the current decision."""
    facts = made_hand_facts(hole_cards, board)
    pot = state.total_pot()
    price = state.call_price("hero")
    options = ", ".join(legal_actions(state))
    return (
        f"You are playing heads-up no-limit hold'em against Slumbot. "
        f"Blinds {SB}/{BB}, stacks {STACK} chips ({STACK // BB} big blinds).\n"
        f"Street: {state.street_name()}.\n"
        f"Hole cards: {hole_cards}\n"
        f"Board: {board if board else '(none)'}\n"
        f"Made hand: {facts['made_hand']}\n"
        f"Flush draw: {facts['flush_draw']}; "
        f"open-ended straight draw: {facts['open_ended_straight_draw']}; "
        f"gutshot: {facts['gutshot_draw']}; overcards: {facts['overcards']}; "
        f"paired board: {facts['pair_on_board']}.\n"
        f"Pot: {pot} chips. Call price: {price} chips. "
        f"Pot odds: {state.pot_odds('hero'):.2f}. "
        f"SPR: {state.spr('hero'):.2f}.\n"
        f"Legal actions: {options}.\n"
        'Reply with a JSON object: {"action": <legal action string>, '
        '"probabilities": {<legal action string>: <probability>}}. '
        "probabilities is optional; include it only for a mixed strategy."
    )


# ---------------------------------------------------------------------------
# Local LLM client (strictly local)
# ---------------------------------------------------------------------------

_JSON_ACTION_KEYS = ("action", "move", "bet", "raise_to")
_JSON_DECODER = json.JSONDecoder()
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.IGNORECASE | re.DOTALL)


@dataclass
class LLMDecision:
    """One parsed model decision."""

    action: str
    probabilities: dict[str, float] = field(default_factory=dict)
    reasoning: str = ""
    raw: str = ""


def parse_action(text: str, allowed: Sequence[str] | None = None) -> LLMDecision:
    """Extract a clean action (and optional probabilities) from a response.

    ``reasoning_effort=none`` answers are a JSON object with an ``action``
    key; ``reasoning_effort=low`` answers wrap the same object in a
    ``<​think>...</​think>`` block, which is stripped and kept as the trace.
    A bare action string (``"k"``, ``"b600"``) is also accepted. Raises
    :class:`ValueError` when no action — or no *legal* action — is found.
    """
    body = (text or "").replace("\u200b", "").replace("\ufeff", "")
    reasoning = ""
    think = _THINK_RE.search(body)
    if think:
        reasoning = think.group(1).strip()
        body = (_THINK_RE.sub("", body)).strip()

    decision: LLMDecision | None = None
    index = 0
    while True:
        brace = body.find("{", index)
        if brace == -1:
            break
        try:
            obj, end = _JSON_DECODER.raw_decode(body, brace)
        except ValueError:
            index = brace + 1
            continue
        index = max(end, brace + 1)
        if not isinstance(obj, dict):
            continue
        for key in _JSON_ACTION_KEYS:
            value = obj.get(key)
            if isinstance(value, str) and value.strip():
                probs_raw = obj.get("probabilities") or obj.get("probs") or {}
                probs: dict[str, float] = {}
                if isinstance(probs_raw, dict):
                    for name, weight in probs_raw.items():
                        try:
                            probs[str(name).strip().lower()] = float(weight)
                        except (TypeError, ValueError):
                            continue
                decision = LLMDecision(
                    action=str(value).strip().lower(),
                    probabilities=probs,
                    reasoning=reasoning,
                    raw=text or "",
                )
                break
        if decision:
            break
    if decision is None:
        stripped = body.strip().lower()
        if re.match(r"^(k|c|f|b\d+)$", stripped):
            decision = LLMDecision(
                action=stripped, probabilities={}, reasoning=reasoning, raw=text or ""
            )
    if decision is None:
        raise ValueError(f"No JSON action found in model response: {text[:200]!r}")
    if allowed and decision.action not in allowed:
        raise ValueError(
            f"Illegal model action {decision.action!r}; allowed: {list(allowed)}"
        )
    return decision


def sample_mixed_action(
    decision: LLMDecision, allowed: Sequence[str], rng: random.Random
) -> str:
    """Sample an action from ``decision.probabilities`` with a seeded RNG.

    Probabilities are renormalized over the *legal* actions only; missing
    weights count as zero. Falls back to the model's own action when the
    probabilities are absent or do not sum to anything positive.
    """
    if not decision.probabilities:
        return decision.action
    weights = [max(0.0, decision.probabilities.get(a, 0.0)) for a in allowed]
    total = sum(weights)
    if total <= 0.0:
        return decision.action
    roll = rng.random() * total
    cumulative = 0.0
    for action, weight in zip(allowed, weights):
        cumulative += weight
        if roll < cumulative:
            return action
    return allowed[-1]


class LocalLLMClient:
    """Chat-completions client for a *strictly local* OpenAI-compatible endpoint.

    The endpoint is validated with :func:`training_guard.require_local_endpoint`
    at construction and again before every request, so a misconfigured remote
    URL can never fire. Only ``reasoning_effort`` of ``none`` or ``low`` is
    supported; anything else is refused (they are not part of the benchmark
    contract and would burn local GPU tokens for nothing).
    """

    REASONING_EFFORTS = ("none", "low")

    def __init__(
        self,
        endpoint: str,
        model: str,
        timeout: float = 120.0,
        reasoning_effort: str = "none",
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        require_local_endpoint(self.endpoint)
        if not model or not model.strip():
            raise RuntimeError("LocalLLMClient: a model name is required.")
        self.model = model.strip()
        self.timeout = float(timeout)
        if reasoning_effort not in self.REASONING_EFFORTS:
            raise RuntimeError(
                f"LocalLLMClient: reasoning_effort must be one of "
                f"{list(self.REASONING_EFFORTS)}, got {reasoning_effort!r}."
            )
        self.reasoning_effort = reasoning_effort

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        require_local_endpoint(self.endpoint)  # defense in depth
        url = f"{self.endpoint}{path}"
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def chat(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 256,
        seed: int | None = None,
    ) -> tuple[str, int, int, float]:
        """One completion. Returns (content, prompt_tokens, completion_tokens, latency_ms)."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "reasoning_effort": self.reasoning_effort,
        }
        if seed is not None:
            payload["seed"] = int(seed)
        started = time.monotonic()
        data = self._post_json("/v1/chat/completions", payload)
        latency_ms = (time.monotonic() - started) * 1000.0
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        usage = data.get("usage") or {}
        return (
            content,
            int(usage.get("prompt_tokens", 0)),
            int(usage.get("completion_tokens", 0)),
            latency_ms,
        )

    def act(
        self,
        prompt: str,
        allowed: Sequence[str],
        rng: random.Random | None = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
        seed: int | None = None,
    ) -> LLMDecision:
        """Ask the model to act; optionally sample a mixed strategy."""
        content, *_ = self.chat(
            prompt, temperature=temperature, max_tokens=max_tokens, seed=seed
        )
        decision = parse_action(content, allowed=allowed)
        if rng is not None and decision.probabilities:
            action = sample_mixed_action(decision, allowed, rng)
            if action != decision.action:
                decision = LLMDecision(
                    action=action,
                    probabilities=decision.probabilities,
                    reasoning=decision.reasoning,
                    raw=decision.raw,
                )
        return decision


# ---------------------------------------------------------------------------
# Metrics: mbb/hand, bb/100, bootstrap CI
# ---------------------------------------------------------------------------


def mbb_from_payoff(payoff_chips: float) -> float:
    """Convert a chip payoff to milli-big-blinds (1 bb = :data:`BB` chips)."""
    return payoff_chips * 1000.0 / BB


def bb_per_100(mean_mbb: float) -> float:
    """bb/100 hands from a mean mbb/hand (1 bb = 1000 mbb)."""
    return mean_mbb * 100.0 / 1000.0


def bootstrap_ci(
    payoffs: Sequence[float],
    *,
    n_boot: int = 10_000,
    ci: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap 95% CI on the mean of per-hand payoffs (mbb)."""
    if not payoffs:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    values = [mbb_from_payoff(p) for p in payoffs]
    n = len(values)
    means: list[float] = []
    for _ in range(max(1, n_boot)):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    alpha = (1.0 - ci) / 2.0
    lower_index = max(0, int(math.floor(alpha * len(means))))
    upper_index = min(len(means) - 1, int(math.ceil((1.0 - alpha) * len(means))))
    return means[lower_index], means[upper_index]


def summarize_payoffs(payoffs: Sequence[float], *, seed: int = 0) -> dict[str, Any]:
    """Mean mbb/hand, bb/100 and bootstrap 95% CI over per-hand payoffs."""
    if not payoffs:
        return {
            "hands": 0,
            "mean_mbb": None,
            "bb_per_100": None,
            "ci95_low": None,
            "ci95_high": None,
        }
    values = [mbb_from_payoff(p) for p in payoffs]
    mean_mbb = sum(values) / len(values)
    low, high = bootstrap_ci(payoffs, seed=seed)
    return {
        "hands": len(values),
        "mean_mbb": mean_mbb,
        "bb_per_100": bb_per_100(mean_mbb),
        "ci95_low": low,
        "ci95_high": high,
    }


def evaluate_action_result(state: SlumbotState, decision: LLMDecision) -> dict[str, Any]:
    """Check the model action is legal for the parsed state (or record it)."""
    allowed = legal_actions(state)
    return {
        "street": state.street_name(),
        "allowed": allowed,
        "action": decision.action,
        "legal": decision.action in allowed,
        "mixed_probabilities": decision.probabilities or None,
    }


# ---------------------------------------------------------------------------
# Resumable session runner
# ---------------------------------------------------------------------------


def hand_id(final_state: SlumbotState, hand_seed: int) -> str:
    """Stable hand id: seed + a deterministic digest of the action string."""
    stable = sum(
        (i + 1) * sum(ord(c) for c in token)
        for tokens in final_state.street_tokens.values()
        for i, token in enumerate(tokens)
    )
    return f"h{hand_seed}-{stable % 10**8:08d}"


class SlumbotSession:
    """Resumable evaluation session against the free public Slumbot API.

    Hero (the local model) acts through :class:`LocalLLMClient`; the
    opponent is the public Slumbot CFR API — strictly
    ``https://slumbot.com/api`` (a localhost mock is accepted only in
    tests). Per-hand records are appended to a JSONL file; hand seeds
    already present in the file are skipped on re-run, so an interrupted
    session can simply be re-invoked.
    """

    MAX_DECISIONS_PER_HAND = 64  # loop safety cap

    def __init__(
        self,
        client: LocalLLMClient,
        opponent_base: str = SLUMBOT_BASE,
        out_path: str | Path | None = None,
        *,
        seed: int = 0,
        hero_acts_first_preflop: bool = True,
        temperature: float = 0.0,
        max_tokens: int = 256,
        mixed_sampling: bool = True,
        timeout: float = 30.0,
    ) -> None:
        self.client = client
        self.opponent_base = require_slumbot_opponent(opponent_base).rstrip("/")
        self.out_path = Path(out_path) if out_path else None
        self.seed = int(seed)
        self.hero_acts_first_preflop = bool(hero_acts_first_preflop)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.mixed_sampling = bool(mixed_sampling)
        self.timeout = float(timeout)
        self._rng = random.Random(self.seed)
        self._played_seeds: set[int] = set()
        if self.out_path and self.out_path.exists():
            self._played_seeds = self._load_seed_set()

    # -- opponent transport ------------------------------------------------

    def _opponent_post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.opponent_base}/{path.lstrip('/')}"
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    # -- resume ------------------------------------------------------------

    def _load_seed_set(self) -> set[int]:
        assert self.out_path is not None
        seeds: set[int] = set()
        with self.out_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record.get("seed") is not None:
                    seeds.add(int(record["seed"]))
        return seeds

    def _seed_done(self, hand_seed: int) -> bool:
        return hand_seed in self._played_seeds

    # -- persistence ---------------------------------------------------------

    def _record(self, record: dict[str, Any]) -> None:
        if not self.out_path:
            return
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        with self.out_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            handle.flush()

    # -- one hand -----------------------------------------------------------

    def play_hand(self, hand_seed: int) -> dict[str, Any]:
        """Play one full hand against Slumbot. Returns the per-hand record."""
        new_hand = self._opponent_post("new_hand", {"seed": hand_seed})
        if new_hand.get("error"):
            raise RuntimeError(
                f"Slumbot new_hand error: {new_hand.get('error')}"
                f"{': ' + new_hand['message'] if new_hand.get('message') else ''}"
            )
        hole_cards = new_hand.get("hole_cards", "")
        board_cards = new_hand.get("board_cards", "")
        actions: list[str] = list(new_hand.get("bot_actions") or [])
        winnings = new_hand.get("winnings", 0)

        steps: list[dict[str, Any]] = []
        final_state = parse_action_string(
            " ".join(actions), hero_acts_first_preflop=self.hero_acts_first_preflop
        )
        while not final_state.complete and len(steps) < self.MAX_DECISIONS_PER_HAND:
            if not final_state.hero_next:
                break  # waiting on Slumbot; its reply updates `actions`
            allowed = legal_actions(final_state)
            if not allowed:
                break
            prompt = render_prompt(final_state, hole_cards, board_cards)
            decision = self.client.act(
                prompt,
                allowed,
                rng=self._rng if self.mixed_sampling else None,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                seed=hand_seed,
            )
            steps.append(evaluate_action_result(final_state, decision))
            actions.append(decision.action)
            act_response = self._opponent_post(
                "act", {"action": decision.action, "seed": hand_seed}
            )
            if act_response.get("error"):
                raise RuntimeError(
                    f"Slumbot act error: {act_response.get('error')}"
                    f"{': ' + act_response['message'] if act_response.get('message') else ''}"
                )
            actions.extend(act_response.get("bot_actions") or [])
            board_cards = act_response.get("board_cards", board_cards)
            winnings = act_response.get("winnings", winnings)
            final_state = parse_action_string(
                " ".join(actions),
                hero_acts_first_preflop=self.hero_acts_first_preflop,
            )

        payoff = int(winnings or 0)
        return {
            "hand_id": hand_id(final_state, hand_seed),
            "seed": hand_seed,
            "hole_cards": hole_cards,
            "board": board_cards,
            "actions": " ".join(actions),
            "steps": steps,
            "payoff_chips": payoff,
            "payoff_mbb": mbb_from_payoff(payoff),
            "error": None,
        }

    def run(
        self,
        hands: int,
        *,
        resume: bool = True,
        sleep_seconds: float = 0.0,
    ) -> dict[str, Any]:
        """Play `hands` hands (skipping ones already recorded), then summarize."""
        payoffs: list[float] = []
        played = 0
        for index in range(int(hands)):
            hand_seed = self.seed + index
            if resume and self._seed_done(hand_seed):
                continue
            record = self.play_hand(hand_seed)
            self._record(record)
            self._played_seeds.add(hand_seed)
            payoffs.append(record["payoff_chips"])
            played += 1
            if sleep_seconds > 0:
                time.sleep(sleep_seconds)
        summary = summarize_payoffs(payoffs, seed=self.seed)
        summary["played"] = played
        summary["resume_skipped"] = int(hands) - played
        return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def cmd_eval(args: argparse.Namespace) -> int:
    client = LocalLLMClient(
        args.endpoint,
        args.model,
        timeout=args.timeout,
        reasoning_effort=args.reasoning_effort,
    )
    session = SlumbotSession(
        client,
        opponent_base=args.opponent_base or SLUMBOT_BASE,
        out_path=args.out,
        seed=args.seed,
        hero_acts_first_preflop=not args.villain_first,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        mixed_sampling=not args.no_mixed_sampling,
        timeout=args.slumbot_timeout,
    )
    summary = session.run(
        args.hands,
        resume=not args.no_resume,
        sleep_seconds=args.sleep_seconds,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.out:
        summary_path = Path(args.out).with_suffix(".summary.json")
        summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"Summary written to {summary_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Slumbot public-API HUNL evaluation (strict local model)."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    eval_parser = subparsers.add_parser("eval", help="Run the evaluation loop.")
    eval_parser.add_argument(
        "--endpoint",
        default="http://127.0.0.1:8000",
        help="Local OpenAI-compatible endpoint (127.0.0.1/localhost/::1 only).",
    )
    eval_parser.add_argument("--model", required=True, help="Local model name.")
    eval_parser.add_argument(
        "--reasoning-effort",
        choices=list(LocalLLMClient.REASONING_EFFORTS),
        default="none",
        help="none = direct JSON answer, low = <​think> block expected.",
    )
    eval_parser.add_argument(
        "--opponent-base",
        default=None,
        help="Slumbot base URL (default: the free public https://slumbot.com/api).",
    )
    eval_parser.add_argument("--out", default=None, help="JSONL output path (resumable).")
    eval_parser.add_argument("--hands", type=int, default=100, help="Number of hands.")
    eval_parser.add_argument("--seed", type=int, default=0, help="Base seed.")
    eval_parser.add_argument(
        "--villain-first",
        action="store_true",
        help="Villain (Slumbot) acts first preflop.",
    )
    eval_parser.add_argument("--temperature", type=float, default=0.0)
    eval_parser.add_argument("--max-tokens", type=int, default=256)
    eval_parser.add_argument(
        "--no-mixed-sampling",
        action="store_true",
        help="Disable mixed-strategy sampling (use the model's argmax action).",
    )
    eval_parser.add_argument(
        "--no-resume", action="store_true", help="Do not skip already-played hands."
    )
    eval_parser.add_argument(
        "--sleep-seconds", type=float, default=0.0, help="Delay between hands."
    )
    eval_parser.add_argument("--timeout", type=float, default=120.0, help="LLM timeout.")
    eval_parser.add_argument(
        "--slumbot-timeout", type=float, default=30.0, help="Slumbot timeout."
    )
    eval_parser.set_defaults(func=cmd_eval)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
