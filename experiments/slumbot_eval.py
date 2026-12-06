#!/usr/bin/env python3
"""Slumbot public-API HUNL evaluation harness (strict local model).

Phase 2D support for the Inkling poker project: benchmark a *local* Inkling
checkpoint against the free public Slumbot HUNL CFR API
(``https://slumbot.com/api/new_hand`` + ``https://slumbot.com/api/act``,
200 bb stacks (20,000 chips), 50/100 blinds) so we can measure ungameable
external mbb/hand performance at zero LLM cost.

Wire protocol (matches ericgjackson/slumbot2019 ``sample_api.py``):

- ``POST /api/new_hand`` with ``{}`` initially or ``{"token": token}`` to
  continue a session; ``POST /api/act`` with ``{"token": token,
  "incr": action_str}`` where ``incr`` is just the new action(s).
- Both responses carry: ``token`` (session token, persist it), ``action``
  (the *cumulative, unspaced* concatenated action string, e.g.
  ``''``, ``'b200'``, ``'b200c/kk/kb200'``), ``client_pos`` (per-hand int:
  1 = small blind, acts first preflop and second postflop; 0 = big blind,
  acts second preflop and first postflop), ``hole_cards`` (2-card list),
  ``board`` (0/3/4/5-card list), optional ``bot_hole_cards`` at showdown,
  and ``winnings`` (int) *only once the hand is over*. Errors arrive as
  ``error_msg`` (``error`` checked too for robustness).

Slumbot action-string protocol::

    k        check
    c        call
    f        fold
    b<N>     bet/raise to a total *street* contribution of N chips (the
             total the bettor has put into the *current* street)
    '/'      street separator (preflop / flop / turn / river)

Tokens are concatenated without spaces (``'b200c/kk/kk/kb200'``,
``'ck/'``, ``'b20000c///'``). One token per player action, alternating;
on each street the first token belongs to that street's first actor
(preflop: the small blind; postflop: the big blind). Blinds are implicit,
never written as tokens. A trailing ``'/'`` marks a street with no action
yet; empty streets also appear on all-in runouts (``'b20000c///'``).

Betting rules implemented exactly: preflop the big blind keeps the option
after a small-blind limp (``'ck/'``), a call only closes a street when the
other player has already acted this street, an all-in call ends all
betting (the hand runs out: ``complete``, no legal actions), and any
integer bet in ``[min_to, max_to]`` is legal (plus the short all-in
``b<max_to>``) — not just min-raise and all-in.

Cost / safety contract (mirrors ``training_guard`` + ``pokerbench_eval``):

1. The LLM (hero) is served by a strictly *local* endpoint —
   ``http://127.0.0.1:PORT`` / ``localhost`` / ``::1`` only — validated via
   :func:`training_guard.require_local_endpoint` at construction and again
   before every request (defense in depth). Requests use a no-proxy,
   no-redirect opener so they can never be bounced off localhost.
2. The opponent (Slumbot) is a *free* public API: its base URL must be
   strictly ``https://slumbot.com/api`` (https scheme, slumbot.com host,
   /api path). A ``localhost`` mock URL is accepted only for tests; any
   other hostname is refused.
3. Slumbot plays for free; the LLM endpoint is local, so a full run costs
   zsh.00 in LLM spend.

Metrics: mean mbb/hand (1 big blind = 100 chips; 1 mbb = 0.001 bb), bb/100,
and a percentile bootstrap 95% CI over per-hand results. Per-hand records
are appended to a JSONL file keyed by ``hand_index`` (0..hands-1); re-running
the runner replays every missing index and *includes* the already-recorded
hands' payoffs in the final summary, so an interrupted run can simply be
re-invoked and the metrics stay over the full range. Each hand's mixed-strategy
RNG is derived deterministically from ``(seed, hand_index)`` so fresh and
resumed runs sample identically.

Reasoning traces: ``reasoning_effort=none`` models answer directly with a
JSON object (an ``action`` / ``move`` key); ``reasoning_effort=low`` models
wrap the same object in ``<think>...</think>`` blocks — unclosed blocks are
rejected (never parsed) and the *last* JSON object after ``</think>`` wins.
``reasoning_content`` from llama-server (``--reasoning-format deepseek``) is
kept as part of the trace. ``chat_template_kwargs`` is sent to match the
local serving stack.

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
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence
from urllib.parse import urlparse

# Make sibling imports work both as a script and as a plain module import.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import canonical_schema as cs  # noqa: E402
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
    "is_legal_action",
    "bet_bounds",
    "bet_candidates",
    "legal_actions",
    "made_hand_facts",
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
    is ``complete`` once someone folds, the river betting closes, or an
    all-in ends all betting. ``street_tokens[s]`` keeps the raw parsed
    tokens so :func:`format_action_string` can round-trip them exactly.
    ``hero_client_pos`` mirrors the API's ``client_pos``: 1 = hero is the
    small blind (acts first preflop), 0 = hero is the big blind.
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
    hero_client_pos: int = 1
    complete: bool = False
    folded_player: str | None = None

    # -- bookkeeping -------------------------------------------------------

    def other(self, player: str) -> str:
        return "villain" if player == "hero" else "hero"

    def _first_actor(self, street: int) -> str:
        """Who acts first on `street` (client_pos 1 preflop, 0 postflop)."""
        sb_player = "hero" if self.hero_client_pos == 1 else "villain"
        return sb_player if street == 0 else self.other(sb_player)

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

    def street_name(self) -> str:
        return STREET_NAMES[min(self.street, len(STREET_NAMES) - 1)]

    def pot_odds(self, player: str) -> float:
        """Required equity to call, matching ``src/scaffold.rs``:
        ``price / (pot + price)`` — 0.0 when there is nothing to call."""
        price = self.call_price(player)
        if price <= 0:
            return 0.0
        return price / (self.total_pot() + price)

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
        self.street += 1
        first = self._first_actor(self.street)
        self.street_first_actor[self.street] = first
        self.hero_next = first == "hero"
        # An all-in call (or all-in bet already matched) leaves someone with
        # zero chips behind: no more betting is possible, the hand runs out.
        if self.stack("hero") == 0 or self.stack("villain") == 0:
            self.complete = True

    # -- exact bet legality -------------------------------------------------

    def bet_bounds(self, player: str) -> tuple[int, int]:
        """(min_to, max_to) total street contributions for a bet/raise.

        Facing a bet: ``min_to = last_bet + increment`` (the min-raise).
        Facing no bet: ``min_to = contribution + BB`` (minimum bet is one
        big blind). ``max_to`` is the all-in total.
        """
        contribution = self.contributions[self.street].get(player, 0)
        max_to = contribution + self.stack(player)
        if self.call_price(player) > 0:
            min_to = self.last_bet() + self.min_raise_increment[self.street]
        else:
            min_to = contribution + BB
        return min_to, max_to

    def is_legal_action(self, player: str, action: str) -> bool:
        """Exact NLHE legality for one protocol action string."""
        if self.complete or self.street >= len(STREET_NAMES):
            return False
        if action == "f":
            return self.call_price(player) > 0
        if action == "k":
            return self.call_price(player) == 0
        if action == "c":
            return self.call_price(player) > 0
        match = re.match(r"^b(\d+)$", action)
        if not match:
            return False
        amount = int(match.group(1))
        if amount > self.last_bet():
            min_to, max_to = self.bet_bounds(player)
            # Any size in [min_to, max_to], plus the short all-in b<max_to>.
            return amount <= max_to and (amount >= min_to or amount == max_to)
        return False

    def bet_candidates(self, player: str) -> list[int]:
        """Standard candidate bet/raise sizings (min, ~half pot, ~pot, all-in),
        clamped into the legal range and de-duplicated."""
        min_to, max_to = self.bet_bounds(player)
        price = self.call_price(player)
        pot = self.total_pot()
        contribution = self.contributions[self.street].get(player, 0)
        if price > 0:
            targets = [
                min_to,
                contribution + price + round((pot + price) / 2),
                contribution + price + pot + price,
                max_to,
            ]
        else:
            targets = [min_to, contribution + round(pot / 2), contribution + pot, max_to]
        candidates: list[int] = []
        for target in targets:
            clamped = min(int(target), max_to)
            if (
                clamped > self.last_bet()
                and (clamped >= min_to or clamped == max_to)
                and clamped not in candidates
            ):
                candidates.append(clamped)
        return candidates

    def legal_actions_for(self, player: str) -> list[str]:
        """Discrete actions plus standard candidate sizings for `player`."""
        if self.complete or self.street >= len(STREET_NAMES):
            return []
        base = ["f", "c"] if self.call_price(player) > 0 else ["k"]
        return base + [f"b{amount}" for amount in self.bet_candidates(player)]


def _split_streets(history: str) -> list[list[str]]:
    """Tokenize an (unspaced) Slumbot action string per street.

    Streets may be empty (trailing ``'/'`` or all-in runouts); whitespace
    between tokens is tolerated for convenience.
    """
    streets: list[list[str]] = []
    for part in history.strip().split("/"):
        tokens: list[str] = []
        index = 0
        while index < len(part):
            char = part[index]
            if char.isspace():
                index += 1
            elif char in "kcf":
                tokens.append(char)
                index += 1
            elif char == "b":
                match = re.match(r"b(\d+)", part[index:])
                if not match:
                    raise ValueError(f"Invalid bet token at {part[index:]!r}")
                tokens.append(match.group(0))
                index += len(match.group(0))
            else:
                raise ValueError(f"Invalid character {char!r} in action string")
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
    # Blinds are implicit (no tokens), so a non-empty token list for the
    # street means the *other* player has already acted this street.
    already_acted = len(state.street_tokens.get(street, [])) > 0

    kind = match.group(1)
    if kind == "f":
        state.street_tokens.setdefault(street, []).append(token)
        state.folded_player = player
        state.complete = True
        return
    if kind == "k":
        if state.call_price(player) > 0:
            raise ValueError(f"Check {token!r} while facing a bet")
        state.street_tokens.setdefault(street, []).append(token)
        state.hero_next = not state.hero_next
        if already_acted:
            # Both players checked: street closes.
            state._advance_street()
        return
    if kind == "c":
        price = state.call_price(player)
        if price <= 0:
            raise ValueError(
                f"Call {token!r} with nothing to call (use 'k' to check)"
            )
        contribs[player] = contribs.get(player, 0) + price
        state.street_tokens.setdefault(street, []).append(token)
        state.hero_next = not state.hero_next
        if already_acted:
            # E.g. preflop SB raise -> BB call; the bettor has acted.
            state._advance_street()
        # Preflop SB limp ('c' facing the blind) keeps the BB option open:
        # the street stays open until the big blind acts.
        return
    # Bet / raise: b<N> sets the total street contribution to N.
    if not state.is_legal_action(player, token):
        min_to, max_to = state.bet_bounds(player)
        raise ValueError(
            f"Illegal bet {token!r} for {player} on street {street} "
            f"(legal range: min {min_to}, all-in {max_to})"
        )
    amount = int(match.group(2))
    state.min_raise_increment[street] = amount - state.last_bet()
    contribs[player] = amount
    state.street_tokens.setdefault(street, []).append(token)
    state.hero_next = not state.hero_next


def parse_action_string(history: str, hero_client_pos: int = 1) -> SlumbotState:
    """Parse a (cumulative, unspaced) Slumbot action string.

    ``history`` like ``'b200c/kk/kb200'``: one token per player action,
    alternating; the first token on each street belongs to that street's
    first actor (preflop: the small blind — the ``client_pos == 1`` player;
    postflop: the big blind). Empty streets are allowed when the hand is
    already complete (all-in runout) or at the trailing edge.
    """
    if hero_client_pos not in (0, 1):
        raise ValueError(f"client_pos must be 0 or 1, got {hero_client_pos!r}")
    state = SlumbotState(hero_client_pos=int(hero_client_pos))
    preflop_first = state._first_actor(0)
    state.street_first_actor[0] = preflop_first
    state.hero_next = preflop_first == "hero"
    # Seed the implicit blinds: the preflop first actor posts the SB, the
    # other player the BB.
    state.contributions[0][preflop_first] = SB
    state.contributions[0][state.other(preflop_first)] = BB

    streets = _split_streets(history)
    if not any(streets):
        return state  # no actions yet: fresh hand with blinds posted
    for index, tokens in enumerate(streets):
        if not tokens:
            if state.complete or index == len(streets) - 1:
                continue
            raise ValueError(
                f"Empty street {index} in the middle of an active hand"
            )
        if state.complete:
            raise ValueError(
                f"Action {tokens[0]!r} after the hand was already complete "
                "(fold, river close, or all-in)"
            )
        if state.street != index:
            raise ValueError(
                f"Street mismatch: actions for street {index} but the hand "
                f"is on street {state.street}"
            )
        for token in tokens:
            _append_token(state, token)
    return state


def format_action_string(state: SlumbotState) -> str:
    """Emit the canonical unspaced Slumbot string with '/' street separators.

    Tokens are preserved exactly as parsed, so checks (which leave no
    contribution trace) round-trip faithfully. Streets up to the current
    one are emitted, including a trailing empty street. Note: an all-in
    runout's *empty* streets beyond the last betting street are dropped
    (``'b20000c///'`` formats as ``'b20000c/'``) — a purely cosmetic
    difference in the prompt's "Action so far" line, never a semantic
    one: the state machine is identical either way.
    """
    last = min(state.street, len(STREET_NAMES) - 1)
    return "/".join(
        "".join(state.street_tokens.get(index, [])) for index in range(last + 1)
    )


def is_legal_action(state: SlumbotState, player: str, action: str) -> bool:
    """Exact NLHE legality for `action` (protocol string) by `player`."""
    return state.is_legal_action(player, action)


def bet_bounds(state: SlumbotState, player: str) -> tuple[int, int]:
    """Legal (min_to, max_to) total street contribution for a bet/raise."""
    return state.bet_bounds(player)


def bet_candidates(state: SlumbotState, player: str) -> list[int]:
    """Standard candidate sizings (min, ~half pot, ~pot, all-in)."""
    return state.bet_candidates(player)


def legal_actions(state: SlumbotState, player: str = "hero") -> list[str]:
    """Discrete actions plus standard candidate sizings for `player`."""
    return state.legal_actions_for(player)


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
    """Best 5-of-7 rank (also handles 5- or 6-card inputs)."""
    if len(cards) < 5:
        raise ValueError("Need at least 5 cards to rank a hand")
    return max(_rank5(combo) for combo in itertools.combinations(cards, 5))


def _category(rank: tuple[int, ...]) -> str:
    return _CATEGORIES[rank[0]]


def _rank_mask(cards: Sequence[str]) -> int:
    """Bitmask: bit r set for rank r in 2..14 (the ace is bit 14)."""
    mask = 0
    for card in cards:
        mask |= 1 << RANK_VALUE[card[0]]
    return mask


def _has_straight(mask: int) -> bool:
    """True iff `mask` contains a 5-card straight; the ace plays low too
    (mirrors ``src/scaffold.rs::has_straight``)."""
    ranks = mask | (((mask >> 14) & 1) << 1)
    for low in range(1, 11):
        window = sum(1 << (low + offset) for offset in range(5))
        if ranks & window == window:
            return True
    return False


def made_hand_facts(hole_cards: str, board: str) -> dict[str, Any]:
    """Made-hand + draw facts from hero's two hole cards and the board.

    Draws are reported only on the flop and turn (nothing is left to draw
    to on the river) and, matching ``src/scaffold.rs``, the flush draw must
    use a hole card and ``straight_completing_ranks`` counts the ranks that
    complete a straight *using a hole card* (the ace plays both high and
    low). ``>= 2`` completing ranks is an open-ender, ``== 1`` a gutshot.
    """
    hero = parse_cards(hole_cards)
    board_cards = parse_cards(board)
    if len(hero) != 2:
        raise ValueError(f"HUNL hero must hold exactly 2 cards, got {hero!r}")
    if len(board_cards) not in (0, 3, 4, 5):
        raise ValueError(
            f"Board must have 0, 3, 4, or 5 cards, got {board_cards!r}"
        )
    all_cards = hero + board_cards
    if len(set(all_cards)) != len(all_cards):
        raise ValueError(f"Duplicate card across hole cards and board: {all_cards!r}")

    made_category: int | None = None
    facts: dict[str, Any] = {
        "street": STREET_NAMES[0 if not board_cards else len(board_cards) - 2],
        "hero_cards": hero,
        "board_cards": board_cards,
    }
    if board_cards:
        best = best_seven_rank(all_cards)
        facts["made_hand"] = _category(best)
        facts["made_hand_category"] = best[0]
        made_category = best[0]
    else:
        facts["made_hand"] = "preflop"
        facts["made_hand_category"] = None

    # Draws: flop and turn only; a made straight/flush is never a draw.
    is_draw_street = len(board_cards) in (3, 4) and (
        made_category is None or made_category not in (4, 5, 8)
    )
    facts["flush_draw"] = False
    facts["straight_completing_ranks"] = 0
    facts["open_ended_straight_draw"] = False
    facts["gutshot_draw"] = False
    if is_draw_street:
        suits: dict[str, int] = {}
        for card in all_cards:
            suits[card[1]] = suits.get(card[1], 0) + 1
        facts["flush_draw"] = any(
            count == 4 and any(c[1] == suit for c in hero)
            for suit, count in suits.items()
        )
        mine = _rank_mask(all_cards)
        table = _rank_mask(board_cards)
        if _has_straight(mine):
            facts["straight_completing_ranks"] = 0
        else:
            facts["straight_completing_ranks"] = sum(
                1
                for rank in range(2, 15)
                if _has_straight(mine | (1 << rank))
                and not _has_straight(table | (1 << rank))
            )
        facts["open_ended_straight_draw"] = facts["straight_completing_ranks"] >= 2
        facts["gutshot_draw"] = facts["straight_completing_ranks"] == 1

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


def render_prompt(state: SlumbotState, hole_cards: str, board: str) -> str:
    """Render the legacy text prompt (now including hero's explicit SB/BTN vs BB position)."""
    facts = made_hand_facts(hole_cards, board)
    pot = state.total_pot()
    price = state.call_price("hero")
    allowed = legal_actions(state)
    pos_label = "SB/BTN (acts 1st preflop, in position postflop)" if state.hero_client_pos == 1 else "BB (acts 2nd preflop, out of position postflop)"
    if price > 0:
        min_to, max_to = bet_bounds(state, "hero")
        sizing_line = (
            f"Bet/raise range: {min_to}-{max_to} (all-in b{max_to}); "
            f"standard sizings: {', '.join(allowed)}."
        )
    else:
        min_to, max_to = bet_bounds(state, "hero")
        sizing_line = (
            f"Bet range: {min_to}-{max_to} (all-in b{max_to}); "
            f"standard sizings: {', '.join(allowed)}."
        )
    return (
        f"You are playing heads-up no-limit hold'em against Slumbot. "
        f"Blinds {SB}/{BB}, stacks {STACK} chips ({STACK // BB} big blinds).\n"
        f"Your position: {pos_label}.\n"
        f"Street: {state.street_name()}.\n"
        f"Hole cards: {hole_cards}\n"
        f"Board: {board if board else '(none)'}\n"
        f"Action so far: {format_action_string(state) or '(none)'}\n"
        f"Made hand: {facts['made_hand']}\n"
        f"Flush draw: {facts['flush_draw']}; "
        f"straight-completing ranks: {facts['straight_completing_ranks']} "
        f"(open-ended: {facts['open_ended_straight_draw']}, "
        f"gutshot: {facts['gutshot_draw']}); "
        f"overcards: {facts['overcards']}; paired board: {facts['pair_on_board']}.\n"
        f"Pot: {pot} chips. Call price: {price} chips. "
        f"Required equity (pot odds): {state.pot_odds('hero'):.3f}. "
        f"SPR: {state.spr('hero'):.2f}.\n"
        f"Legal actions: {', '.join(allowed)}.\n"
        f"{sizing_line}\n"
        'Reply with a JSON object: {"action": <legal action string>, '
        '"probabilities": {<legal action string>: <probability>}}. '
        "probabilities is optional; include it only for a mixed strategy."
    )


# ---------------------------------------------------------------------------
# Local LLM client (strictly local, no proxies, no redirects)
# ---------------------------------------------------------------------------

_JSON_ACTION_KEYS = ("action", "move")
_JSON_DECODER = json.JSONDecoder()


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Block redirects: a 'redirect' surfaces as an HTTPError instead, so a
    compromised/broken local server can never bounce us off localhost."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D102
        return None


# No env proxies (ProxyHandler({})) and no redirects: requests stay strictly
# on the local endpoint they were validated against.
_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}), _NoRedirect
)


@dataclass
class LLMDecision:
    """One parsed model decision."""

    action: str
    probabilities: dict[str, float] = field(default_factory=dict)
    reasoning: str = ""
    raw: str = ""


def _normalize_slumbot_prob_key(key: str) -> str:
    k = key.strip().lower()
    if k in ("fold", "f"):
        return "f"
    if k in ("check", "k"):
        return "k"
    if k in ("call", "c"):
        return "c"
    m = re.fullmatch(r"(?:raise_to|bet|raise)[:\s]+(\d+)", k)
    if m:
        return f"b{int(m.group(1))}"
    return k


def _normalize_json_action_to_wire(raw_action: str, amount: Any) -> str:
    act = raw_action.strip().lower()
    if act in ("fold", "f"):
        return "f"
    if act in ("check", "k"):
        return "k"
    if act in ("call", "c"):
        return "c"
    if act in ("raise_to", "bet", "raise"):
        if isinstance(amount, (int, float)) and not isinstance(amount, bool) and int(amount) > 0:
            return f"b{int(amount)}"
        raise ValueError(f"{act} requires positive integer amount, got {amount!r}")
    m = re.fullmatch(r"(?:raise_to|bet|raise)[:\s]+(\d+)", act)
    if m:
        return f"b{int(m.group(1))}"
    return act


def parse_action(
    text: str, allowed: Sequence[str] | Callable[[str], bool] | None = None
) -> LLMDecision:
    """Extract a clean Slumbot wire action (from canonical or wire JSON) and optional probabilities."""
    # Strip zero-width spaces / BOMs that sneak into model output around
    # the think tags (written as escapes so they stay visible in source).
    body = (text or "").replace("\u200b", "").replace("\ufeff", "")
    reasoning = ""
    lowered = body.lower()
    if "<think>" in lowered:
        start = lowered.index("<think>")
        end = lowered.find("</think>", start)
        if end == -1:
            raise ValueError(
                "Unclosed <think> block in model response; refusing to "
                "parse JSON from truncated reasoning output."
            )
        reasoning = body[start + len("<think>"): end].strip()
        body = (body[:start] + body[end + len("</think>"):]).strip()

    predicate: Callable[[str], bool] | None = None
    if allowed is not None:
        if callable(allowed):
            predicate = allowed
        else:
            allowed_tuple = tuple(allowed)
            predicate = lambda a: a in allowed_tuple  # noqa: E731

    best: LLMDecision | None = None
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
                wire = _normalize_json_action_to_wire(value, obj.get("amount"))
                probs_raw = obj.get("probabilities") or obj.get("probs") or {}
                probs: dict[str, float] = {}
                if isinstance(probs_raw, dict):
                    for name, weight in probs_raw.items():
                        try:
                            probs[_normalize_slumbot_prob_key(str(name))] = float(weight)
                        except (TypeError, ValueError):
                            continue
                # The LAST JSON object with an action key wins.
                best = LLMDecision(
                    action=wire,
                    probabilities=probs,
                    reasoning=reasoning,
                    raw=text or "",
                )
                break
        continue
    if best is None:
        stripped = body.strip().lower()
        if re.match(r"^(k|c|f|b\d+)$", stripped):
            best = LLMDecision(
                action=stripped, probabilities={}, reasoning=reasoning, raw=text or ""
            )
    if best is None:
        raise ValueError(f"No JSON action found in model response: {text[:200]!r}")
    if predicate is not None:
        if not predicate(best.action):
            raise ValueError(
                f"Illegal model action {best.action!r} (rejected by the "
                "exact legality predicate)"
            )
        # Probability mass on illegal actions is dropped entirely.
        best.probabilities = {
            name: weight
            for name, weight in best.probabilities.items()
            if predicate(name)
        }
    return best


def sample_mixed_action(
    decision: LLMDecision,
    candidates: Sequence[str],
    rng: random.Random,
    allowed: Callable[[str], bool] | None = None,
) -> str:
    """Sample an action from ``decision.probabilities`` with a seeded RNG.

    Preserves deterministic ordering over ``candidates`` plus, when ``allowed``
    is supplied, any legal custom bet sizes present in ``decision.probabilities``.
    """
    if not decision.probabilities:
        return decision.action
    pool = list(candidates)
    if allowed is not None:
        for extra in sorted(decision.probabilities):
            if extra not in pool and allowed(extra):
                pool.append(extra)
    weights = [max(0.0, decision.probabilities.get(a, 0.0)) for a in pool]
    total = sum(weights)
    if total <= 0.0:
        return decision.action
    roll = rng.random() * total
    cumulative = 0.0
    for action, weight in zip(pool, weights):
        cumulative += weight
        if roll < cumulative:
            return action
    return pool[-1]


class LocalLLMClient:
    """Chat-completions client for a *strictly local* OpenAI-compatible endpoint.

    The endpoint is validated with :func:`training_guard.require_local_endpoint`
    at construction and again before every request, so a misconfigured remote
    URL can never fire. Requests go through a no-proxy, no-redirect opener.
    ``reasoning_effort`` is limited to ``none`` or ``low`` and is forwarded
    both top-level and via ``chat_template_kwargs`` to match the local
    llama-server serving stack.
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
        try:
            with _OPENER.open(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            # Includes refused redirects (see _NoRedirect).
            raise RuntimeError(
                f"Local LLM request to {url} failed: HTTP {exc.code} "
                f"(redirects and remote hosts are refused)"
            ) from exc

    def chat(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 256,
        seed: int | None = None,
        system_prompt: str | None = None,
        prefill: str | None = None,
        reasoning_effort_override: str | None = None,
    ) -> tuple[str, str, int, int, float]:
        """One completion.

        Returns (content, reasoning_content, prompt_tokens,
        completion_tokens, latency_ms). ``reasoning_content`` is the
        separate reasoning field llama-server emits with
        ``--reasoning-format deepseek`` (empty when absent).
        """
        effort = reasoning_effort_override or self.reasoning_effort
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        if prefill:
            messages.append({"role": "assistant", "content": prefill})
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "reasoning_effort": effort,
            "chat_template_kwargs": {
                "enable_thinking": effort != "none",
                "reasoning_effort": effort,
            },
        }
        if seed is not None:
            payload["seed"] = int(seed)
        started = time.monotonic()
        data = self._post_json("/v1/chat/completions", payload)
        latency_ms = (time.monotonic() - started) * 1000.0
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        if prefill and content and not content.lstrip().startswith(prefill):
            content = prefill + content
        reasoning_content = message.get("reasoning_content") or ""
        usage = data.get("usage") or {}
        return (
            content,
            reasoning_content,
            int(usage.get("prompt_tokens", 0)),
            int(usage.get("completion_tokens", 0)),
            latency_ms,
        )

    def act(
        self,
        prompt: str,
        allowed: Callable[[str], bool],
        candidates: Sequence[str],
        rng: random.Random | None = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
        seed: int | None = None,
        system_prompt: str | None = None,
        reask_truncated: bool = False,
    ) -> LLMDecision:
        """Ask the model to act; optionally sample a mixed strategy.

        ``allowed`` is the exact legality predicate; ``candidates`` are the
        standard discrete sizings used for mixed-strategy sampling.
        """
        content, reasoning_content, *_ = self.chat(
            prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
            system_prompt=system_prompt,
        )
        try:
            decision = parse_action(content, allowed=allowed)
        except ValueError as exc:
            is_truncation = "unclosed <think>" in str(exc).lower() or "no json action" in str(exc).lower()
            if not (reask_truncated and is_truncation):
                raise
            c2, r2, *_ = self.chat(
                prompt,
                temperature=0.0,
                max_tokens=256,
                seed=seed,
                system_prompt=system_prompt,
                prefill="{",
                reasoning_effort_override="none",
            )
            decision = parse_action(c2, allowed=allowed)
            reasoning_content = "\n".join(p for p in (reasoning_content, r2) if p)
        trace = "\n".join(part for part in (reasoning_content, decision.reasoning) if part)
        decision.reasoning = trace
        if rng is not None and decision.probabilities:
            action = sample_mixed_action(decision, candidates, rng, allowed=allowed)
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
    """Summarize one model decision against the parsed state (for JSONL)."""
    allowed = legal_actions(state)
    return {
        "street": state.street_name(),
        "action": decision.action,
        "legal": is_legal_action(state, "hero", decision.action),
        "allowed": allowed,
        "bet_range": list(bet_bounds(state, "hero")),
        "reasoning": decision.reasoning,
        "mixed_probabilities": decision.probabilities or None,
    }


# ---------------------------------------------------------------------------
# Resumable session runner (real Slumbot wire protocol)
# ---------------------------------------------------------------------------


class SlumbotSession:
    """Resumable evaluation session against the free public Slumbot API.

    Hero (the local model) acts through :class:`LocalLLMClient`; the
    opponent is the public Slumbot CFR API — strictly
    ``https://slumbot.com/api`` (a localhost mock is accepted only in
    tests). The wire protocol is the real one: ``{"token": ...}`` session
    tokens, ``{"token": ..., "incr": ...}`` actions, cumulative ``action``
    strings, ``client_pos`` per hand, ``hole_cards``/``board`` lists, and
    ``winnings`` only when the hand is over.

    Per-hand records are appended to a JSONL file keyed by ``hand_index``
    (0..hands-1). Re-running skips recorded indices but *includes* their
    payoffs in the summary, so metrics always cover the full requested
    range. Each hand's mixed-strategy RNG is derived deterministically from
    ``(seed, hand_index)`` so fresh and resumed runs sample identically.
    """

    MAX_DECISIONS_PER_HAND = 64  # loop safety cap (never silently exceeded)

    def __init__(
        self,
        client: LocalLLMClient,
        opponent_base: str = SLUMBOT_BASE,
        out_path: str | Path | None = None,
        *,
        seed: int = 0,
        temperature: float = 0.0,
        max_tokens: int = 256,
        mixed_sampling: bool = True,
        timeout: float = 30.0,
        canonical: bool = True,
        hud_window: int = cs.DEFAULT_HUD_WINDOW,
        fallback_on_error: bool = False,
    ) -> None:
        self.client = client
        self.opponent_base = require_slumbot_opponent(opponent_base).rstrip("/")
        self.out_path = Path(out_path) if out_path else None
        self.seed = int(seed)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.mixed_sampling = bool(mixed_sampling)
        self.timeout = float(timeout)
        self.canonical = bool(canonical)
        self.fallback_on_error = bool(fallback_on_error)
        self._hud = cs.HudTracker(hud_window)
        self._token: str | None = None
        self._recorded: dict[int, float] = {}
        if self.out_path and self.out_path.exists():
            self._recorded = self._load_recorded()

    # -- opponent transport ------------------------------------------------

    def _opponent_post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.opponent_base}/{path.lstrip('/')}"
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        # Same no-proxy/no-redirect opener as the LLM client: an unexpected
        # redirect or a transparent proxy can never rewrite the destination.
        with _OPENER.open(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    @staticmethod
    def _check_error(resp: dict[str, Any]) -> None:
        message = resp.get("error_msg") or resp.get("error")
        if message:
            extra = f": {resp['message']}" if resp.get("message") else ""
            raise RuntimeError(f"Slumbot API error: {message}{extra}")

    # -- resume ------------------------------------------------------------

    def _load_recorded(self) -> dict[int, float]:
        assert self.out_path is not None
        recorded: dict[int, float] = {}
        with self.out_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                index = record.get("hand_index")
                # Only *successful* records count as played: an errored hand
                # (payoff 0 + error set) must be replayed, never resumed as
                # a valid zero payoff.
                if (
                    index is not None
                    and record.get("payoff_chips") is not None
                    and not record.get("error")
                ):
                    recorded[int(index)] = float(record["payoff_chips"])
                    if record.get("hole_cards") and record.get("action") is not None:
                        try:
                            completed = cs.slumbot_to_canonical(
                                client_pos=int(record.get("client_pos", 1)),
                                action_str=str(record.get("action", "")),
                                hole_cards=record["hole_cards"],
                                board=record.get("board") or [],
                                complete=True,
                                villain_cards=record.get("bot_hole_cards"),
                            )
                            self._hud.observe(completed["view"])
                        except Exception:
                            pass
        return recorded

    # -- persistence ---------------------------------------------------------

    def _record(self, record: dict[str, Any]) -> None:
        if not self.out_path:
            return
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        with self.out_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            handle.flush()

    # -- one hand -----------------------------------------------------------

    def play_hand(self, hand_index: int) -> dict[str, Any]:
        """Play one full hand against Slumbot. Returns the per-hand record."""
        # Per-hand deterministic RNG: identical in fresh and resumed runs.
        rng = random.Random(f"slumbot:{self.seed}:{hand_index}".encode("utf-8"))

        new_hand = self._opponent_post(
            "new_hand", {} if self._token is None else {"token": self._token}
        )
        self._check_error(new_hand)
        token = new_hand.get("token") or self._token
        if token:
            self._token = token
        client_pos = int(new_hand.get("client_pos", 1))
        hole_cards = list(new_hand.get("hole_cards", []))
        board = list(new_hand.get("board", []))
        action = str(new_hand.get("action", "") or "")
        winnings = new_hand.get("winnings")

        steps: list[dict[str, Any]] = []
        decisions = 0
        fallback_count = 0
        bot_hole_cards: list[str] | None = None
        while winnings is None:
            state = parse_action_string(action, hero_client_pos=client_pos)
            if state.complete:
                # The hand is over but the API did not report winnings:
                # without a payoff the record would silently bias the mean.
                raise RuntimeError(
                    f"Slumbot protocol error: hand {hand_index} completed "
                    "(action='" + action + "') but no 'winnings' was reported"
                )
            if not state.hero_next:
                raise RuntimeError(
                    f"Slumbot protocol error: hand {hand_index} is waiting on "
                    "Slumbot but no bot action arrived in the response "
                    "(action='" + action + "')"
                )
            candidates = legal_actions(state)
            if not candidates:
                raise RuntimeError(
                    f"Slumbot protocol error: hand {hand_index} has no legal "
                    "actions for the hero (action='" + action + "')"
                )
            decisions += 1
            if decisions > self.MAX_DECISIONS_PER_HAND:
                raise RuntimeError(
                    f"Slumbot protocol error: hand {hand_index} exceeded "
                    f"{self.MAX_DECISIONS_PER_HAND} hero decisions without "
                    "terminating; refusing to loop forever"
                )
            if self.canonical:
                translated = cs.slumbot_to_canonical(
                    client_pos=client_pos,
                    action_str=action,
                    hole_cards=hole_cards,
                    board=board,
                    hud_tracker=self._hud,
                    include_aids=True,
                )
                prompt = cs.serialize_observation(translated["observation"])
                sys_prompt = cs.canonical_system_prompt(
                    has_memory=True,
                    has_aids=True,
                    allow_probabilities=self.mixed_sampling,
                )
            else:
                prompt = render_prompt(state, " ".join(hole_cards), " ".join(board))
                sys_prompt = None
            fallback_err: str | None = None
            try:
                decision = self.client.act(
                    prompt,
                    allowed=lambda a: is_legal_action(state, "hero", a),
                    candidates=candidates,
                    rng=rng if self.mixed_sampling else None,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    seed=self.seed,
                    system_prompt=sys_prompt,
                    reask_truncated=self.canonical,
                )
            except ValueError as exc:
                if not self.fallback_on_error:
                    raise
                fallback_count += 1
                fallback_err = str(exc)
                fb_wire = "k" if is_legal_action(state, "hero", "k") else "f"
                decision = LLMDecision(action=fb_wire, reasoning="", raw=f"fallback: {exc}")
            step_rec = evaluate_action_result(state, decision)
            if fallback_err is not None:
                step_rec["fallback_error"] = fallback_err
            steps.append(step_rec)
            act_response = self._opponent_post(
                "act", {"token": token, "incr": decision.action}
            )
            self._check_error(act_response)
            token = act_response.get("token") or token
            if token:
                self._token = token
            action = str(act_response.get("action", action) or action)
            board = list(act_response.get("board", board))
            if act_response.get("bot_hole_cards"):
                bot_hole_cards = list(act_response["bot_hole_cards"])
            winnings = act_response.get("winnings")

        try:
            completed = cs.slumbot_to_canonical(
                client_pos=client_pos,
                action_str=action,
                hole_cards=hole_cards,
                board=board,
                complete=True,
                villain_cards=bot_hole_cards,
            )
            self._hud.observe(completed["view"])
        except Exception:
            pass

        payoff = int(winnings)
        return {
            "hand_index": int(hand_index),
            "client_pos": client_pos,
            "position": "button_small_blind" if client_pos == 1 else "big_blind",
            "schema": cs.SCHEMA_VERSION if self.canonical else "legacy_slumbot",
            "hole_cards": hole_cards,
            "bot_hole_cards": bot_hole_cards,
            "board": board,
            "action": action,
            "steps": steps,
            "fallback_count": fallback_count,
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
        """Play hand indices 0..hands-1, then summarize over ALL of them.

        Recorded indices are skipped (no HTTP) but their payoffs are
        included in the summary, so a resumed run's metrics cover the full
        requested range rather than just the newly played hands.
        """
        payoffs: list[float] = []
        played = 0
        for hand_index in range(int(hands)):
            if resume and hand_index in self._recorded:
                payoffs.append(self._recorded[hand_index])
                continue
            record = self.play_hand(hand_index)
            self._record(record)
            self._recorded[hand_index] = record["payoff_chips"]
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
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        mixed_sampling=not args.no_mixed_sampling,
        timeout=args.slumbot_timeout,
        canonical=not args.legacy_prompt,
        fallback_on_error=True,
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
        help="none = direct JSON answer, low = <think> block expected.",
    )
    eval_parser.add_argument(
        "--opponent-base",
        default=None,
        help="Slumbot base URL (default: the free public https://slumbot.com/api).",
    )
    eval_parser.add_argument("--out", default=None, help="JSONL output path (resumable).")
    eval_parser.add_argument("--hands", type=int, default=100, help="Number of hands.")
    eval_parser.add_argument("--seed", type=int, default=0, help="Base seed.")
    eval_parser.add_argument("--temperature", type=float, default=0.0)
    eval_parser.add_argument("--max-tokens", type=int, default=2048)
    eval_parser.add_argument(
        "--legacy-prompt",
        action="store_true",
        help="Use legacy plain-text Slumbot prompt instead of canonical PlayerView+decision_aids+HUD.",
    )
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
