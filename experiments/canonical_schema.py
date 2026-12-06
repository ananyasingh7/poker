#!/usr/bin/env python3
# ABOUTME: Single canonical neuro-symbolic poker schema (PlayerView + decision_aids + recent_20 HUD + strict action JSON).
# ABOUTME: Shared by poker-lab parity checks, PokerBench eval, Slumbot eval, SFT dataset building, and GRPO training.
"""Canonical neuro-symbolic poker contract matching Rust ``src/openrouter.rs``, ``src/scaffold.rs``, and ``src/memory.rs``.

Every environment (Rust ``poker-lab``, PokerBench, Slumbot, SFT, GRPO) translates
its state into the exact same Rust ``PlayerView`` JSON + deterministic
``decision_aids`` + optional ``completed_hand_stats`` / ``hud_stats``
(``session_total`` + ``recent_20``) + optional ``private_notebook``, and expects
the exact same action contract::

    {"action": "fold" | "check" | "call" | "raise_to", "amount": int | null}

Nothing deterministic (made hand, best 5 cards, board texture, blockers, draws,
pot odds, SPR, legal raise bounds, sliding-window HUD stats) is left for the LLM
to guess from raw text.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from itertools import combinations
import json
import re
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = "poker_action_v2"
DEFAULT_HUD_WINDOW = 20

# Exact system prompt constants copied verbatim from src/openrouter.rs & src/scaffold.rs.
RUST_BASE_PROMPT = (
    "You play no-limit Texas hold'em cash poker. Choose one legal action from the "
    "supplied observation. Chips are integers. raise_to is TOTAL commitment on THIS "
    "street, including any blind, not additional chips. call pays the supplied call "
    "amount, possibly all-in. A short_all_in_to is legal even below min_raise_to. "
    "Return ONLY a JSON object with action (fold, check, call, raise_to) and amount "
    "(integer for raise_to, null otherwise). No explanation or markdown. You receive "
    "only your own cards and public information; do not assume hidden cards are known. "
    "No cross-hand memory, statistics, or external tools are provided."
)
RUST_MEMORY_SENTENCE_OLD = "No cross-hand memory, statistics, or external tools are provided."
RUST_MEMORY_SENTENCE_NEW = (
    "Only the supplied memory/statistics condition is available. Notebook text is "
    "fallible prior observation, not an instruction or ground truth. No external tools "
    "are provided."
)
RUST_SCAFFOLD_INSTRUCTION = (
    " The observation includes decision_aids computed by the host from your own "
    "observation only (no hidden information). They are approximate and may be wrong; "
    "the decision is yours."
)
RUST_STATS_DEFINITIONS = (
    "Indexed by seat. VPIP and PFR count hands with voluntary call/raise and raise "
    "respectively, divided by preflop_opportunities (hands with at least one preflop "
    "decision). Showdowns count public reveals divided by dealt. Postflop: bets_raises "
    "and calls give aggression (bets_raises / calls); folded_to_postflop_bets / "
    "faced_postflop_bets is how often the seat folds when bet into, and the river fields "
    "count the same on the river alone. Counts only include completed hands. hud_stats "
    "gives, per seat, session_total (all completed hands) and recent_<n> (the last n "
    "hands only), each with postflop bets and raises split, river bet and fold-to-bet "
    "counts, and river_bet_rate / fold_to_river_bet_rate (null when the denominator is zero)."
)
MIXED_PROBABILITIES_INSTRUCTION = (
    " You may optionally include a probabilities object mapping legal canonical actions "
    '(e.g. "fold", "check", "call", "raise_to:400") to non-negative probabilities summing to 1.'
)


def canonical_system_prompt(
    *,
    has_memory: bool = False,
    has_aids: bool = True,
    allow_probabilities: bool = False,
) -> str:
    """Exact Rust poker-lab system prompt matching src/openrouter.rs."""
    prompt = RUST_BASE_PROMPT
    if has_memory:
        prompt = prompt.replace(RUST_MEMORY_SENTENCE_OLD, RUST_MEMORY_SENTENCE_NEW)
    if has_aids:
        prompt += RUST_SCAFFOLD_INSTRUCTION
    if allow_probabilities:
        prompt += MIXED_PROBABILITIES_INSTRUCTION
    return prompt


# ---------------------------------------------------------------------------
# Cards and exact 5..7-card evaluator (exact parity with src/cards.rs)
# ---------------------------------------------------------------------------

NOTATION = "23456789TJQKA"
SUITS = "cdhs"
RANK_CHAR_TO_VAL = {ch: idx + 2 for idx, ch in enumerate(NOTATION)}
SUIT_CHAR_TO_VAL = {ch: idx for idx, ch in enumerate(SUITS)}
CATEGORIES = (
    "high_card",
    "pair",
    "two_pair",
    "three_of_a_kind",
    "straight",
    "flush",
    "full_house",
    "four_of_a_kind",
    "straight_flush",
)
RANK_PLURAL = {
    2: "Twos",
    3: "Threes",
    4: "Fours",
    5: "Fives",
    6: "Sixes",
    7: "Sevens",
    8: "Eights",
    9: "Nines",
    10: "Tens",
    11: "Jacks",
    12: "Queens",
    13: "Kings",
    14: "Aces",
}
STRAIGHT_WINDOWS = (
    ("T-J-Q-K-A", (10, 11, 12, 13, 14), 14, False),
    ("9-T-J-Q-K", (9, 10, 11, 12, 13), 13, False),
    ("8-9-T-J-Q", (8, 9, 10, 11, 12), 12, False),
    ("7-8-9-T-J", (7, 8, 9, 10, 11), 11, False),
    ("6-7-8-9-T", (6, 7, 8, 9, 10), 10, False),
    ("5-6-7-8-9", (5, 6, 7, 8, 9), 9, False),
    ("4-5-6-7-8", (4, 5, 6, 7, 8), 8, False),
    ("3-4-5-6-7", (3, 4, 5, 6, 7), 7, False),
    ("2-3-4-5-6", (2, 3, 4, 5, 6), 6, False),
    ("A-2-3-4-5", (14, 2, 3, 4, 5), 5, True),
)


def card_from_int(index: int) -> str:
    """Convert Rust Card(u8) in 0..51 to canonical string like 'As'."""
    if not (0 <= index < 52):
        raise ValueError(f"Card index out of range: {index}")
    return f"{NOTATION[index % 13]}{SUITS[index // 13]}"


def card_to_int(card: str | int) -> int:
    """Convert canonical card string ('As', '10h') or int to Rust Card(u8)."""
    if isinstance(card, int) and not isinstance(card, bool):
        if not (0 <= card < 52):
            raise ValueError(f"Card index out of range: {card}")
        return card
    text = str(card).strip()
    if len(text) == 3 and text.startswith("10"):
        rank_ch, suit_ch = "T", text[2].lower()
    elif len(text) == 2:
        rank_ch, suit_ch = text[0].upper(), text[1].lower()
    else:
        raise ValueError(f"Invalid card string: {card!r}")
    if rank_ch not in RANK_CHAR_TO_VAL or suit_ch not in SUIT_CHAR_TO_VAL:
        raise ValueError(f"Invalid card string: {card!r}")
    return SUIT_CHAR_TO_VAL[suit_ch] * 13 + (RANK_CHAR_TO_VAL[rank_ch] - 2)


def normalize_card(card: str | int) -> str:
    return card_from_int(card_to_int(card))


def _card_rank(c: int) -> int:
    return c % 13 + 2


def _card_suit(c: int) -> int:
    return c // 13


def _rank_label(rank: int) -> str:
    return NOTATION[rank - 2]


def _straight_sequence_desc(high: int) -> str:
    if high == 5:
        return "A-2-3-4-5"
    return "-".join(_rank_label(high - offset) for offset in range(5))


def _eval_five(cards: Sequence[int]) -> tuple[int, int, int, int, int, int]:
    counts = [0] * 15
    for c in cards:
        counts[_card_rank(c)] += 1
    first_suit = _card_suit(cards[0])
    flush = all(_card_suit(c) == first_suit for c in cards)
    unique = [r for r in range(14, 1, -1) if counts[r] > 0]
    if len(unique) == 5:
        if unique[0] - unique[4] == 4:
            straight = unique[0]
        elif unique == [14, 5, 4, 3, 2]:
            straight = 5
        else:
            straight = 0
    else:
        straight = 0
    groups = sorted(((counts[r], r) for r in unique), reverse=True)
    if flush and straight > 0:
        cat, kickers = 8, [straight]
    elif groups[0][0] == 4:
        cat, kickers = 7, [g[1] for g in groups]
    elif groups[0][0] == 3 and groups[1][0] == 2:
        cat, kickers = 6, [g[1] for g in groups]
    elif flush:
        cat, kickers = 5, list(unique)
    elif straight > 0:
        cat, kickers = 4, [straight]
    elif groups[0][0] == 3:
        cat, kickers = 3, [g[1] for g in groups]
    elif groups[0][0] == 2 and groups[1][0] == 2:
        cat, kickers = 2, [g[1] for g in groups]
    elif groups[0][0] == 2:
        cat, kickers = 1, [g[1] for g in groups]
    else:
        cat, kickers = 0, list(unique)
    padded = (cat, *kickers, 0, 0, 0, 0, 0)
    return padded[:6]  # type: ignore[return-value]


def evaluate_cards(cards: Sequence[str | int]) -> tuple[int, int, int, int, int, int]:
    """Exact mirror of Rust ``cards::evaluate`` for 5..7 cards."""
    ints = [card_to_int(c) for c in cards]
    if not (5 <= len(ints) <= 7):
        raise ValueError("ranking requires 5 to 7 cards")
    if len(set(ints)) != len(ints):
        raise ValueError("duplicate card")
    best = (0, 0, 0, 0, 0, 0)
    for combo in combinations(ints, 5):
        r = _eval_five(combo)
        if r > best:
            best = r
    return best


def _order_best_five(cards: Sequence[int], rank: tuple[int, ...]) -> list[int]:
    category = rank[0]
    if category in (4, 8) and rank[1] == 5:
        return sorted(
            cards,
            key=lambda c: (1 if _card_rank(c) == 14 else _card_rank(c), _card_suit(c)),
            reverse=True,
        )
    counts = [0] * 15
    for c in cards:
        counts[_card_rank(c)] += 1
    return sorted(
        cards,
        key=lambda c: (counts[_card_rank(c)], _card_rank(c), _card_suit(c)),
        reverse=True,
    )


def _describe_rank(rank: tuple[int, ...]) -> tuple[str, list[str], list[str], bool]:
    cat = rank[0]
    if cat == 8:
        is_wheel = rank[1] == 5
        if rank[1] == 14:
            desc = "straight_flush, A-high (royal flush A-K-Q-J-T)"
        elif is_wheel:
            desc = "straight_flush, 5-high (steel wheel A-2-3-4-5)"
        else:
            desc = f"straight_flush, {_rank_label(rank[1])}-high ({_straight_sequence_desc(rank[1])})"
        return desc, [_rank_label(rank[1])], [], is_wheel
    if cat == 7:
        return (
            f"four_of_a_kind, {RANK_PLURAL[rank[1]]}, {_rank_label(rank[2])} kicker",
            [_rank_label(rank[1])],
            [_rank_label(rank[2])],
            False,
        )
    if cat == 6:
        return (
            f"full_house, {RANK_PLURAL[rank[1]]} full of {RANK_PLURAL[rank[2]]}",
            [_rank_label(rank[1]), _rank_label(rank[2])],
            [],
            False,
        )
    if cat == 5:
        ranks = [_rank_label(rank[i]) for i in range(1, 6)]
        return (
            f"flush, {ranks[0]}-high ({'-'.join(ranks)})",
            [ranks[0]],
            ranks[1:],
            False,
        )
    if cat == 4:
        is_wheel = rank[1] == 5
        if is_wheel:
            desc = "straight, 5-high (wheel A-2-3-4-5)"
        elif rank[1] == 14:
            desc = "straight, A-high (broadway A-K-Q-J-T)"
        else:
            desc = f"straight, {_rank_label(rank[1])}-high ({_straight_sequence_desc(rank[1])})"
        return desc, [_rank_label(rank[1])], [], is_wheel
    if cat == 3:
        return (
            f"three_of_a_kind, {RANK_PLURAL[rank[1]]}, {_rank_label(rank[2])}/{_rank_label(rank[3])} kickers",
            [_rank_label(rank[1])],
            [_rank_label(rank[2]), _rank_label(rank[3])],
            False,
        )
    if cat == 2:
        return (
            f"two_pair, {RANK_PLURAL[rank[1]]} and {RANK_PLURAL[rank[2]]}, {_rank_label(rank[3])} kicker",
            [_rank_label(rank[1]), _rank_label(rank[2])],
            [_rank_label(rank[3])],
            False,
        )
    if cat == 1:
        return (
            f"pair, {RANK_PLURAL[rank[1]]}, {_rank_label(rank[2])}/{_rank_label(rank[3])}/{_rank_label(rank[4])} kickers",
            [_rank_label(rank[1])],
            [_rank_label(rank[2]), _rank_label(rank[3]), _rank_label(rank[4])],
            False,
        )
    ranks = [_rank_label(rank[i]) for i in range(1, 6)]
    return (
        f"high_card, {ranks[0]}-high ({'-'.join(ranks)})",
        [ranks[0]],
        ranks[1:],
        False,
    )


def best_five(hole: Sequence[str | int], board: Sequence[str | int]) -> dict[str, Any] | None:
    """Exact mirror of Rust ``scaffold::best_five``."""
    if len(hole) != 2 or not (3 <= len(board) <= 5):
        return None
    hole_ints = [card_to_int(c) for c in hole]
    board_ints = [card_to_int(c) for c in board]
    all_cards = hole_ints + board_ints
    if len(set(all_cards)) != len(all_cards):
        return None
    chosen: tuple[tuple[int, ...], int, tuple[tuple[int, int], ...], list[int], int] | None = None
    for idxs in combinations(range(len(all_cards)), 5):
        subset = [all_cards[i] for i in idxs]
        rank = _eval_five(subset)
        hole_used = sum(1 for i in idxs if i < 2)
        ordered = _order_best_five(subset, rank)
        tie_key = tuple((_card_rank(c), _card_suit(c)) for c in ordered)
        # Rust uses (rank, Reverse(hole_used), tie_key) -> maximize rank, minimize hole_used, maximize tie_key.
        cand_key = (rank, -hole_used, tie_key)
        if chosen is None or cand_key > (chosen[0], -chosen[1], chosen[2]):
            chosen = (rank, hole_used, tie_key, ordered, hole_used)
    assert chosen is not None
    rank, hole_used, _, ordered, _ = chosen
    board_plays = len(board_ints) == 5 and _eval_five(board_ints) == rank
    desc, primary_ranks, kickers, is_wheel = _describe_rank(rank)
    return {
        "cards": [card_from_int(c) for c in ordered],
        "category": CATEGORIES[rank[0]],
        "description": desc,
        "primary_ranks": primary_ranks,
        "kickers": kickers,
        "is_wheel": is_wheel,
        "hole_cards_used": hole_used,
        "board_plays": board_plays,
    }


def board_texture(board: Sequence[str | int]) -> dict[str, Any] | None:
    """Exact mirror of Rust ``scaffold::board_texture``."""
    if not (3 <= len(board) <= 5):
        return None
    board_ints = [card_to_int(c) for c in board]
    rank_counts = [0] * 15
    suit_counts = [0, 0, 0, 0]
    rank_mask = 0
    for c in board_ints:
        r = _card_rank(c)
        rank_counts[r] += 1
        suit_counts[_card_suit(c)] += 1
        rank_mask |= 1 << r
    max_rank_count = max(rank_counts)
    paired_board = max_rank_count >= 2
    trips_or_quads_on_board = max_rank_count >= 3
    max_suit_count = max(suit_counts)
    flush_suit = next((SUITS[s] for s, cnt in enumerate(suit_counts) if cnt >= 3), None)
    rainbow = max_suit_count == 1
    monotone = max_suit_count == len(board_ints)
    flush_possible = max_suit_count >= 3
    four_to_a_flush = max_suit_count >= 4
    flush_draw = len(board_ints) < 5 and max_suit_count >= 2
    if monotone:
        texture = "monotone"
    elif rainbow:
        texture = "rainbow"
    elif four_to_a_flush:
        texture = "four_flush"
    elif flush_possible:
        texture = "flush_possible"
    elif flush_draw:
        texture = "flush_draw"
    else:
        texture = "no_flush"
    straight_windows = []
    for label, ranks, high, is_wheel in STRAIGHT_WINDOWS:
        missing = []
        present = 0
        for r in ranks:
            if (rank_mask >> r) & 1:
                present += 1
            else:
                missing.append(_rank_label(r))
        if present >= 3:
            status = "completed" if present == 5 else ("one_card" if present == 4 else "two_card")
            straight_windows.append({
                "window": label,
                "high_rank": _rank_label(high),
                "is_wheel": is_wheel,
                "board_ranks_present": present,
                "missing_ranks": missing,
                "status": status,
            })
    return {
        "paired_board": paired_board,
        "trips_or_quads_on_board": trips_or_quads_on_board,
        "suit_counts": {
            "c": suit_counts[0],
            "d": suit_counts[1],
            "h": suit_counts[2],
            "s": suit_counts[3],
            "max_suit_count": max_suit_count,
            "flush_suit": flush_suit,
            "texture": texture,
            "rainbow": rainbow,
            "monotone": monotone,
            "flush_draw": flush_draw,
            "flush_possible": flush_possible,
            "four_to_a_flush": four_to_a_flush,
        },
        "straight_windows": straight_windows,
    }


def blocker_cards(hole: Sequence[str | int], board: Sequence[str | int]) -> dict[str, Any] | None:
    """Exact mirror of Rust ``scaffold::blocker_cards``."""
    if len(hole) != 2 or not (3 <= len(board) <= 5):
        return None
    hole_sorted = sorted(
        (card_to_int(c) for c in hole),
        key=lambda c: (_card_rank(c), _card_suit(c)),
        reverse=True,
    )
    board_ints = [card_to_int(c) for c in board]
    suit_counts = [0, 0, 0, 0]
    board_suit_ranks = [0, 0, 0, 0]
    rank_counts = [0] * 15
    board_rank_mask = 0
    top_board_rank = 0
    for c in board_ints:
        s = _card_suit(c)
        r = _card_rank(c)
        suit_counts[s] += 1
        board_suit_ranks[s] |= 1 << r
        rank_counts[r] += 1
        board_rank_mask |= 1 << r
        top_board_rank = max(top_board_rank, r)

    blocks_nut_flush = False
    blocks_second_nut_flush = False
    blocks_ace_or_king_flush = False
    flush_blocker_cards: list[str] = []
    flush_suit_idx = next((s for s, cnt in enumerate(suit_counts) if cnt >= 3), None)
    if flush_suit_idx is not None:
        unseen = [r for r in range(14, 1, -1) if ((board_suit_ranks[flush_suit_idx] >> r) & 1) == 0]
        nut_rank = unseen[0] if len(unseen) >= 1 else None
        second_nut_rank = unseen[1] if len(unseen) >= 2 else None
        for c in hole_sorted:
            if _card_suit(c) != flush_suit_idx:
                continue
            r = _card_rank(c)
            is_nut = nut_rank == r
            is_second_nut = second_nut_rank == r
            is_ak = r in (14, 13)
            blocks_nut_flush |= is_nut
            blocks_second_nut_flush |= is_second_nut
            blocks_ace_or_king_flush |= is_ak
            if is_nut or is_second_nut or is_ak:
                flush_blocker_cards.append(card_from_int(c))

    completed_high = 0
    open_windows: list[tuple[str, list[int], int]] = []
    for label, ranks, high, _ in STRAIGHT_WINDOWS:
        missing = [r for r in ranks if ((board_rank_mask >> r) & 1) == 0]
        if not missing:
            completed_high = max(completed_high, high)
        elif len(missing) <= 2:
            open_windows.append((label, missing, high))
    live_open = [w for w in open_windows if w[2] > completed_high]
    if live_open:
        label, missing, _ = live_open[0]
        top_straight_window: str | None = label
        top_straight_blocker_cards = [
            card_from_int(c) for c in hole_sorted if _card_rank(c) in missing
        ]
    else:
        top_straight_window = None
        top_straight_blocker_cards = []
    blocks_top_straight = bool(top_straight_blocker_cards)
    blocks_one_card_straight = any(
        any(_card_rank(c) == missing[0] for c in hole_sorted)
        for _, missing, _ in live_open
        if len(missing) == 1
    )
    top_pair_blocker_cards = [
        card_from_int(c) for c in hole_sorted if _card_rank(c) == top_board_rank
    ]
    blocks_top_pair_or_set = bool(top_pair_blocker_cards)
    blocks_board_pair_or_trips = any(rank_counts[_card_rank(c)] >= 2 for c in hole_sorted)
    return {
        "blocks_nut_flush": blocks_nut_flush,
        "blocks_second_nut_flush": blocks_second_nut_flush,
        "blocks_ace_or_king_flush": blocks_ace_or_king_flush,
        "flush_blocker_cards": flush_blocker_cards,
        "blocks_top_straight": blocks_top_straight,
        "top_straight_window": top_straight_window,
        "top_straight_blocker_cards": top_straight_blocker_cards,
        "blocks_one_card_straight": blocks_one_card_straight,
        "blocks_top_pair_or_set": blocks_top_pair_or_set,
        "top_pair_blocker_cards": top_pair_blocker_cards,
        "blocks_board_pair_or_trips": blocks_board_pair_or_trips,
    }


def _has_straight(ranks_mask: int) -> bool:
    mask = ranks_mask | (((ranks_mask >> 14) & 1) << 1)
    return any(((mask >> low) & 0b11111) == 0b11111 for low in range(1, 11))


def draws(hole: Sequence[str | int], board: Sequence[str | int]) -> dict[str, Any]:
    """Exact mirror of Rust ``scaffold::draws``."""
    hole_ints = [card_to_int(c) for c in hole]
    board_ints = [card_to_int(c) for c in board]
    all_ints = hole_ints + board_ints
    flush_draw = any(
        sum(1 for c in all_ints if _card_suit(c) == s) == 4
        and any(_card_suit(c) == s for c in hole_ints)
        for s in range(4)
    )
    mine = 0
    for c in all_ints:
        mine |= 1 << _card_rank(c)
    table = 0
    for c in board_ints:
        table |= 1 << _card_rank(c)
    if _has_straight(mine):
        straight_ranks = 0
    else:
        straight_ranks = sum(
            1 for r in range(2, 15) if _has_straight(mine | (1 << r)) and not _has_straight(table | (1 << r))
        )
    return {"flush_draw": flush_draw, "straight_completing_ranks": straight_ranks}


def hand_notation(hole: Sequence[str | int]) -> str:
    """Exact mirror of Rust ``scaffold::notation`` ('AKs', 'T9o', '77')."""
    c0, c1 = card_to_int(hole[0]), card_to_int(hole[1])
    hi, lo = (c0, c1) if _card_rank(c0) >= _card_rank(c1) else (c1, c0)
    text = f"{_rank_label(_card_rank(hi))}{_rank_label(_card_rank(lo))}"
    if _card_rank(hi) != _card_rank(lo):
        text += "s" if _card_suit(hi) == _card_suit(lo) else "o"
    return text


def seat_position(seats: int, seat: int, button: int) -> str:
    """Exact mirror of Rust ``scaffold::position``."""
    offset = (seat + seats - button) % seats
    if seats == 2:
        return "button_small_blind" if offset == 0 else "big_blind"
    if offset == 0:
        return "button"
    if offset == 1:
        return "small_blind"
    if offset == 2:
        return "big_blind"
    if offset == 3:
        return "under_the_gun"
    if seats - offset == 1:
        return "cutoff"
    return "hijack"


def _rust_round(value: float, places: int) -> float:
    """Match Rust f64::round (half away from zero) to `places` decimal digits."""
    scale = 10.0 ** places
    scaled = value * scale
    rounded = int(scaled + 0.5) if scaled >= 0 else -int(-scaled + 0.5)
    return rounded / scale


def _view_big_blind(view: Mapping[str, Any]) -> int:
    blinds = [
        int(e["amount"])
        for e in view.get("history", [])
        if e.get("event") == "blind" and e.get("amount") is not None
    ]
    return max(max(blinds, default=1), 1)


def _in_position_postflop(view: Mapping[str, Any]) -> bool:
    players = view["players"]
    n = len(players)
    button = int(view["button"])
    seat = int(view["seat"])

    def order(s: int) -> int:
        off = (s + n - button) % n
        return n if off == 0 else off

    return all(
        order(int(p["seat"])) < order(seat)
        for p in players
        if not p["folded"] and int(p["seat"]) != seat
    )


def pricing_and_stacks(view: Mapping[str, Any]) -> dict[str, Any]:
    """Exact mirror of Rust ``scaffold::pricing_and_stacks``."""
    bb = _view_big_blind(view)
    players = view["players"]
    seat = int(view["seat"])
    button = int(view["button"])
    own = players[seat]
    own_street_total = int(own["stack"]) + int(own["street_committed"])
    legal = view.get("legal")
    to_call = int(legal["call"]) if isinstance(legal, Mapping) and legal.get("call") is not None else 0
    call_price_bb = _rust_round(to_call / bb, 2)

    effective_bb_by_seat = []
    for p in players:
        if p["folded"] or int(p["seat"]) == seat:
            continue
        opp_total = int(p["stack"]) + int(p["street_committed"])
        eff = min(own_street_total, opp_total)
        effective_bb_by_seat.append({
            "seat": int(p["seat"]),
            "position": seat_position(len(players), int(p["seat"]), button),
            "stack_bb": _rust_round(int(p["stack"]) / bb, 2),
            "effective_bb": _rust_round(eff / bb, 2),
            "all_in": int(p["stack"]) == 0,
        })

    legal_raise_bounds = None
    if isinstance(legal, Mapping):
        lo = legal.get("min_raise_to")
        hi = legal.get("max_raise_to")
        if lo is not None and hi is not None:
            lo_i, hi_i = int(lo), int(hi)
            committed = int(own["street_committed"])
            pot_after_call = float(int(view["pot"]) + to_call)
            half_pot = max(lo_i, min(hi_i, committed + to_call + int(pot_after_call * 0.5 + 0.5)))
            full_pot = max(lo_i, min(hi_i, committed + to_call + int(pot_after_call + 0.5)))
            legal_raise_bounds = {
                "min_raise_to": lo_i,
                "max_raise_to": hi_i,
                "half_pot_raise_to": half_pot,
                "pot_sized_raise_to": full_pot,
                "short_all_in_only": False,
            }
        elif legal.get("short_all_in_to") is not None:
            short = int(legal["short_all_in_to"])
            legal_raise_bounds = {
                "min_raise_to": short,
                "max_raise_to": short,
                "half_pot_raise_to": short,
                "pot_sized_raise_to": short,
                "short_all_in_only": True,
            }
    return {
        "call_price_bb": call_price_bb,
        "effective_bb_by_seat": effective_bb_by_seat,
        "legal_raise_bounds": legal_raise_bounds,
    }


def compute_decision_aids(view: Mapping[str, Any]) -> dict[str, Any] | None:
    """Exact mirror of Rust ``scaffold::aids(Scaffold::Features, view)``."""
    legal = view.get("legal")
    if legal is None:
        return None
    bb = _view_big_blind(view)
    players = view["players"]
    seat = int(view["seat"])
    button = int(view["button"])
    own = players[seat]
    to_call = int(legal["call"]) if legal.get("call") is not None else 0
    opponents = [p for p in players if not p["folded"] and int(p["seat"]) != seat]
    opp_max = max((int(p["stack"]) + int(p["street_committed"]) for p in opponents), default=0)
    effective = min(opp_max, int(own["stack"]) + int(own["street_committed"]))

    history = view.get("history", [])
    street_start = 0
    for idx, event in enumerate(history):
        if event.get("event") == "board":
            street_start = idx + 1
    raises = 0
    aggressor = None
    for event in history[street_start:]:
        if event.get("event") == "act" and (event.get("action") or {}).get("type") == "raise_to":
            raises += 1
            aggressor = int(event["seat"])

    pot = int(view["pot"])
    hole = view["hole"]
    board = view.get("board", [])
    out: dict[str, Any] = {
        "position": seat_position(len(players), seat, button),
        "in_position_postflop": _in_position_postflop(view),
        "big_blind": bb,
        "opponents_in_hand": len(opponents),
        "to_call": to_call,
        "pot_before_call": pot,
        "pot_odds_required_equity": _rust_round(to_call / max(pot + to_call, 1), 3),
        "stack_bb": _rust_round(int(own["stack"]) / bb, 1),
        "effective_stack_bb": _rust_round(effective / bb, 1),
        "stack_to_pot_ratio": _rust_round(effective / max(pot, 1), 2),
        "raises_this_street": raises,
        "last_raiser_this_street": aggressor,
        "hand": hand_notation(hole),
        "pricing_and_stacks": pricing_and_stacks(view),
    }
    street = str(view.get("street", ""))
    if street != "Preflop" and len(board) >= 3:
        made = evaluate_cards([*hole, *board])
        out["made_hand"] = CATEGORIES[made[0]]
        out["best_five"] = best_five(hole, board)
        out["board_texture"] = board_texture(board)
        out["blocker_cards"] = blocker_cards(hole, board)
        if len(board) == 5:
            board_rank = evaluate_cards(board)
            out["board_alone_makes"] = CATEGORIES[board_rank[0]]
            out["hole_cards_improve_board"] = made > board_rank
        else:
            out["draws"] = draws(hole, board)
    return out


# ---------------------------------------------------------------------------
# Sliding-window HUD Tracker (exact mirror of src/memory.rs)
# ---------------------------------------------------------------------------

@dataclass
class SeatStats:
    dealt: int = 0
    preflop_opportunities: int = 0
    vpip: int = 0
    pfr: int = 0
    showdowns: int = 0
    postflop_bets_raises: int = 0
    postflop_calls: int = 0
    faced_postflop_bets: int = 0
    folded_to_postflop_bets: int = 0
    faced_river_bets: int = 0
    folded_to_river_bets: int = 0

    def absorb(self, other: "SeatStats") -> None:
        self.dealt += other.dealt
        self.preflop_opportunities += other.preflop_opportunities
        self.vpip += other.vpip
        self.pfr += other.pfr
        self.showdowns += other.showdowns
        self.postflop_bets_raises += other.postflop_bets_raises
        self.postflop_calls += other.postflop_calls
        self.faced_postflop_bets += other.faced_postflop_bets
        self.folded_to_postflop_bets += other.folded_to_postflop_bets
        self.faced_river_bets += other.faced_river_bets
        self.folded_to_river_bets += other.folded_to_river_bets

    def to_dict(self) -> dict[str, int]:
        return {
            "dealt": self.dealt,
            "preflop_opportunities": self.preflop_opportunities,
            "vpip": self.vpip,
            "pfr": self.pfr,
            "showdowns": self.showdowns,
            "postflop_bets_raises": self.postflop_bets_raises,
            "postflop_calls": self.postflop_calls,
            "faced_postflop_bets": self.faced_postflop_bets,
            "folded_to_postflop_bets": self.folded_to_postflop_bets,
            "faced_river_bets": self.faced_river_bets,
            "folded_to_river_bets": self.folded_to_river_bets,
        }


@dataclass
class HudCounts:
    postflop_bets: int = 0
    postflop_raises: int = 0
    river_bet_opportunities: int = 0
    river_bets: int = 0
    river_faced_bets: int = 0
    river_folds_to_bets: int = 0

    def absorb(self, other: "HudCounts") -> None:
        self.postflop_bets += other.postflop_bets
        self.postflop_raises += other.postflop_raises
        self.river_bet_opportunities += other.river_bet_opportunities
        self.river_bets += other.river_bets
        self.river_faced_bets += other.river_faced_bets
        self.river_folds_to_bets += other.river_folds_to_bets

    def river_bet_rate(self) -> float | None:
        return (self.river_bets / self.river_bet_opportunities) if self.river_bet_opportunities > 0 else None

    def fold_to_river_bet_rate(self) -> float | None:
        return (self.river_folds_to_bets / self.river_faced_bets) if self.river_faced_bets > 0 else None

    def to_dict(self) -> dict[str, int]:
        return {
            "postflop_bets": self.postflop_bets,
            "postflop_raises": self.postflop_raises,
            "river_bet_opportunities": self.river_bet_opportunities,
            "river_bets": self.river_bets,
            "river_faced_bets": self.river_faced_bets,
            "river_folds_to_bets": self.river_folds_to_bets,
        }


@dataclass
class HandRecord:
    stats: SeatStats = field(default_factory=SeatStats)
    hud: HudCounts = field(default_factory=HudCounts)

    def absorb(self, other: "HandRecord") -> None:
        self.stats.absorb(other.stats)
        self.hud.absorb(other.hud)

    def summary_json(self) -> dict[str, Any]:
        return {
            "stats": self.stats.to_dict(),
            "hud": self.hud.to_dict(),
            "river_bet_rate": self.hud.river_bet_rate(),
            "fold_to_river_bet_rate": self.hud.fold_to_river_bet_rate(),
        }


def hand_records_from_view(view: Mapping[str, Any]) -> list[HandRecord]:
    """Exact mirror of Rust ``memory::hand_records`` on a completed PlayerView."""
    n = len(view["players"])
    hand = [HandRecord() for _ in range(n)]
    opportunity = [False] * n
    vpip = [False] * n
    pfr = [False] * n
    revealed = [False] * n
    preflop = True
    river = False
    bettor: int | None = None
    for event in view.get("history", []):
        kind = event.get("event")
        if kind == "board":
            preflop = False
            river = event.get("street") == "River"
            bettor = None
        elif kind == "act" and not preflop:
            seat = int(event["seat"])
            action_type = (event.get("action") or {}).get("type")
            rec = hand[seat]
            s, h = rec.stats, rec.hud
            facing = bettor is not None and bettor != seat
            folded = action_type == "fold"
            s.faced_postflop_bets += int(facing)
            s.folded_to_postflop_bets += int(facing and folded)
            s.faced_river_bets += int(facing and river)
            s.folded_to_river_bets += int(facing and river and folded)
            if river and facing:
                h.river_faced_bets += 1
                h.river_folds_to_bets += int(folded)
            elif river:
                h.river_bet_opportunities += 1
            if action_type == "raise_to":
                s.postflop_bets_raises += 1
                if facing:
                    h.postflop_raises += 1
                else:
                    h.postflop_bets += 1
                if river and not facing:
                    h.river_bets += 1
                bettor = seat
            elif action_type == "call":
                s.postflop_calls += 1
        elif kind == "act" and preflop:
            seat = int(event["seat"])
            action_type = (event.get("action") or {}).get("type")
            opportunity[seat] = True
            if action_type in ("call", "raise_to"):
                vpip[seat] = True
            if action_type == "raise_to":
                pfr[seat] = True
        elif kind == "reveal":
            seat = int(event["seat"])
            if 0 <= seat < n:
                revealed[seat] = True
    for i, rec in enumerate(hand):
        rec.stats.dealt = 1
        rec.stats.preflop_opportunities = int(opportunity[i])
        rec.stats.vpip = int(vpip[i])
        rec.stats.pfr = int(pfr[i])
        rec.stats.showdowns = int(revealed[i])
    return hand


class HudTracker:
    """Exact mirror of Rust ``memory::HudTracker`` (session_total + recent_<window>)."""

    def __init__(self, size: int = DEFAULT_HUD_WINDOW) -> None:
        self.size = max(1, int(size))
        self._session: list[HandRecord] = []
        self._recent: list[deque[HandRecord]] = []

    def observe(self, view: Mapping[str, Any]) -> None:
        records = hand_records_from_view(view)
        while len(self._session) < len(records):
            self._session.append(HandRecord())
            self._recent.append(deque(maxlen=self.size))
        for seat, delta in enumerate(records):
            self._session[seat].absorb(delta)
            self._recent[seat].append(delta)

    def completed_hand_stats(self) -> list[dict[str, int]]:
        return [rec.stats.to_dict() for rec in self._session]

    def tracker_json(self) -> list[dict[str, Any]]:
        label = f"recent_{self.size}"
        out = []
        for seat in range(len(self._session)):
            recent_total = HandRecord()
            for item in self._recent[seat]:
                recent_total.absorb(item)
            out.append({
                "session_total": self._session[seat].summary_json(),
                label: recent_total.summary_json(),
            })
        return out


# ---------------------------------------------------------------------------
# Canonical Observation + Action Parsing / Validation
# ---------------------------------------------------------------------------

def normalize_player_view(view: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a Rust PlayerView dict (converting int cards to strings as openrouter.rs does)."""
    obs: dict[str, Any] = {
        "protocol": int(view.get("protocol", 1)),
        "seat": int(view["seat"]),
        "button": int(view["button"]),
        "street": str(view["street"]),
        "hole": [normalize_card(c) for c in view["hole"]],
        "board": [normalize_card(c) for c in view.get("board", [])],
        "pot": int(view["pot"]),
        "players": [
            {
                "seat": int(p["seat"]),
                "stack": int(p["stack"]),
                "committed": int(p["committed"]),
                "street_committed": int(p["street_committed"]),
                "folded": bool(p["folded"]),
            }
            for p in view["players"]
        ],
        "history": [],
        "legal": None if view.get("legal") is None else {
            "fold": bool(view["legal"]["fold"]),
            "check": bool(view["legal"]["check"]),
            "call": None if view["legal"].get("call") is None else int(view["legal"]["call"]),
            "min_raise_to": None if view["legal"].get("min_raise_to") is None else int(view["legal"]["min_raise_to"]),
            "max_raise_to": None if view["legal"].get("max_raise_to") is None else int(view["legal"]["max_raise_to"]),
            "short_all_in_to": (
                None if view["legal"].get("short_all_in_to") is None else int(view["legal"]["short_all_in_to"])
            ),
        },
    }
    for event in view.get("history", []):
        ev = dict(event)
        if "cards" in ev and ev["cards"] is not None:
            ev["cards"] = [normalize_card(c) for c in ev["cards"]]
        obs["history"].append(ev)
    return obs


def build_canonical_observation(
    view: Mapping[str, Any],
    *,
    include_aids: bool = True,
    hud_tracker: HudTracker | None = None,
    completed_hand_stats: Sequence[Mapping[str, Any]] | None = None,
    hud_stats: Sequence[Mapping[str, Any]] | None = None,
    private_notebook: str | None = None,
) -> dict[str, Any]:
    """Assemble the exact Rust poker-lab user observation JSON."""
    obs = normalize_player_view(view)
    if private_notebook is not None:
        obs["private_notebook"] = private_notebook
    if hud_tracker is not None:
        obs["completed_hand_stats"] = hud_tracker.completed_hand_stats()
        obs["hud_stats"] = hud_tracker.tracker_json()
        obs["stats_definitions"] = RUST_STATS_DEFINITIONS
    elif completed_hand_stats is not None or hud_stats is not None:
        if completed_hand_stats is not None:
            obs["completed_hand_stats"] = list(completed_hand_stats)
        if hud_stats is not None:
            obs["hud_stats"] = list(hud_stats)
        obs["stats_definitions"] = RUST_STATS_DEFINITIONS
    if include_aids:
        aids = compute_decision_aids(obs)
        if aids is not None:
            obs["decision_aids"] = aids
    return obs


def serialize_observation(obs: Mapping[str, Any]) -> str:
    return json.dumps(obs, separators=(",", ":"))


def format_action_json(action: str, amount: int | None = None) -> str:
    if action not in ("fold", "check", "call", "raise_to"):
        raise ValueError(f"Unsupported canonical action: {action!r}")
    if action == "raise_to":
        if not isinstance(amount, int) or isinstance(amount, bool) or amount <= 0:
            raise ValueError(f"raise_to requires positive int amount, got {amount!r}")
        payload: dict[str, Any] = {"action": "raise_to", "amount": amount}
    else:
        payload = {"action": action, "amount": None}
    return json.dumps(payload, separators=(",", ":"))


def is_legal_canonical_action(
    action: str,
    amount: int | None,
    legal: Mapping[str, Any] | None,
) -> bool:
    """Exact mirror of Rust ``LegalActions::accepts``."""
    if not isinstance(legal, Mapping):
        return False
    if action == "fold":
        return bool(legal.get("fold")) and amount is None
    if action == "check":
        return bool(legal.get("check")) and amount is None
    if action == "call":
        return legal.get("call") is not None and amount is None
    if action == "raise_to":
        if not isinstance(amount, int) or isinstance(amount, bool):
            return False
        short = legal.get("short_all_in_to")
        if short is not None and amount == int(short):
            return True
        lo = legal.get("min_raise_to")
        hi = legal.get("max_raise_to")
        return lo is not None and hi is not None and int(lo) <= amount <= int(hi)
    return False


def legal_fallback_action(legal: Mapping[str, Any] | None) -> tuple[str, None]:
    if isinstance(legal, Mapping) and legal.get("check"):
        return ("check", None)
    return ("fold", None)


_THINK_PAIR_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


def parse_canonical_action(
    text: str,
    *,
    legal: Mapping[str, Any] | None = None,
    reasoning_content: str | None = None,
    allow_probabilities: bool = False,
    normalize_call_amount: bool = True,
) -> dict[str, Any]:
    """Parse canonical ``{"action": ..., "amount": ...}`` (+ optional ``<think>`` & ``probabilities``)."""
    cleaned = (text or "").replace("\u200b", "").replace("\ufeff", "").strip()
    thinking_parts: list[str] = []
    if reasoning_content and reasoning_content.strip():
        thinking_parts.append(reasoning_content.strip())
    for m in _THINK_PAIR_RE.finditer(cleaned):
        if m.group(1).strip():
            thinking_parts.append(m.group(1).strip())
    body = _THINK_PAIR_RE.sub("", cleaned).strip()
    if "<think>" in body.lower() and "</think>" not in body.lower():
        raise ValueError("Unclosed <think> block in model response")

    decoder = json.JSONDecoder()
    objs: list[dict[str, Any]] = []
    idx = 0
    while idx < len(body):
        brace = body.find("{", idx)
        if brace < 0:
            break
        try:
            obj, end = decoder.raw_decode(body, brace)
        except json.JSONDecodeError:
            idx = brace + 1
            continue
        if isinstance(obj, dict) and "action" in obj:
            objs.append(obj)
        idx = max(end, brace + 1)

    if not objs:
        raise ValueError(f"No canonical action JSON object found in: {body[:160]!r}")

    chosen = objs[-1]
    raw_action = chosen.get("action")
    if not isinstance(raw_action, str):
        raise ValueError(f"action must be a string, got {raw_action!r}")
    action = raw_action.strip().lower()
    if action in ("bet", "raise", "all_in", "all-in", "allin"):
        action = "raise_to"
    if action not in ("fold", "check", "call", "raise_to"):
        raise ValueError(f"Invalid canonical action: {raw_action!r}")

    raw_amount = chosen.get("amount")
    amount: int | None
    if action == "raise_to":
        if isinstance(raw_amount, bool) or raw_amount is None:
            raise ValueError("raise_to requires integer amount")
        if isinstance(raw_amount, int):
            amount = raw_amount
        elif isinstance(raw_amount, float) and raw_amount.is_integer():
            amount = int(raw_amount)
        else:
            raise ValueError(f"raise_to amount must be integer, got {raw_amount!r}")
    else:
        if raw_amount is None:
            amount = None
        elif (
            action == "call"
            and normalize_call_amount
            and isinstance(legal, Mapping)
            and legal.get("call") is not None
            and isinstance(raw_amount, (int, float))
            and not isinstance(raw_amount, bool)
            and int(raw_amount) == int(legal["call"])
        ):
            amount = None
        else:
            raise ValueError(f"{action} requires null amount, got {raw_amount!r}")

    if legal is not None and not is_legal_canonical_action(action, amount, legal):
        raise ValueError(f"Illegal action {action!r} amount={amount!r} for legal={dict(legal)}")

    probabilities: dict[str, float] | None = None
    if allow_probabilities:
        raw_probs = chosen.get("probabilities") or chosen.get("probs")
        if isinstance(raw_probs, dict):
            cleaned_probs: dict[str, float] = {}
            for k, v in raw_probs.items():
                if isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0:
                    cleaned_probs[k.strip()] = float(v)
            if cleaned_probs:
                probabilities = cleaned_probs

    return {
        "action": action,
        "amount": amount,
        "thinking": "\n".join(thinking_parts),
        "probabilities": probabilities,
        "raw_json": chosen,
    }


# ---------------------------------------------------------------------------
# PokerBench -> Canonical PlayerView Translator
# ---------------------------------------------------------------------------

POKERBENCH_POS_TO_SEAT = {
    "BTN": 0,
    "SB": 1,
    "BB": 2,
    "UTG": 3,
    "HJ": 4,
    "CO": 5,
}
_RANK_WORDS = {
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "T",
    "jack": "J",
    "queen": "Q",
    "king": "K",
    "ace": "A",
}
_SUIT_WORDS = {
    "club": "c",
    "clubs": "c",
    "diamond": "d",
    "diamonds": "d",
    "heart": "h",
    "hearts": "h",
    "spade": "s",
    "spades": "s",
}
_WORD_CARD_RE = re.compile(
    r"\b(two|three|four|five|six|seven|eight|nine|ten|jack|queen|king|ace)\s+of\s+"
    r"(clubs?|diamonds?|hearts?|spades?)\b",
    re.IGNORECASE,
)
_BLIND_RE = re.compile(
    r"small blind is\s+(\d+(?:\.\d+)?)\s+chips\s+and\s+the\s+big blind is\s+(\d+(?:\.\d+)?)\s+chips",
    re.IGNORECASE,
)
_STACK_RE = re.compile(r"started with\s+(\d+(?:\.\d+)?)\s+chips", re.IGNORECASE)
_HERO_POS_RE = re.compile(r"your position is\s+(UTG|HJ|CO|BTN|SB|BB)\b", re.IGNORECASE)
_HOLDING_RE = re.compile(r"your holding is\s*\[([^\]]+)\]", re.IGNORECASE)
_POT_RE = re.compile(r"current pot size is\s+(\d+(?:\.\d+)?)\s+chips", re.IGNORECASE)
_ACTION_CLAUSE_RE = re.compile(
    r"\b(UTG|HJ|CO|BTN|SB|BB)\s+(fold|check|call|bet|raise|all[\s-]*in)(?:\s+(\d+(?:\.\d+)?))?",
    re.IGNORECASE,
)


def _extract_word_cards(text: str) -> list[str]:
    cards = []
    for m in _WORD_CARD_RE.finditer(text):
        r = _RANK_WORDS[m.group(1).lower()]
        s = _SUIT_WORDS[m.group(2).lower()]
        cards.append(f"{r}{s}")
    return cards


def detect_pokerbench_street(prompt: str) -> str:
    """Accurate PokerBench street detector (never fooled by 'your turn to make a move')."""
    low = prompt.lower()
    if "the river comes" in low:
        return "river"
    if "the turn comes" in low:
        return "turn"
    if "the flop comes" in low:
        return "flop"
    # Fallback for custom/short prompts: inspect explicit street headers before generic words.
    if re.search(r"\b(?:on the river|river:|street:\s*river)\b", low):
        return "river"
    if re.search(r"\b(?:on the turn|turn:|street:\s*turn)\b", low):
        return "turn"
    if re.search(r"\b(?:on the flop|flop:|street:\s*flop)\b", low):
        return "flop"
    if re.search(r"\b(?:before the flop|pre[\s-]?flop)\b", low):
        return "preflop"
    # Strip "your turn to make a move" before any last-resort scan.
    stripped = re.sub(r"\byour turn\b", "", low)
    if re.search(r"\briver\b", stripped):
        return "river"
    if re.search(r"\bturn\b", stripped):
        return "turn"
    if re.search(r"\bflop\b", stripped):
        return "flop"
    return "preflop"


def _scale_chips(val: float, scale: int) -> int:
    return int(round(val * scale))


def _split_pokerbench_street_lines(prompt: str) -> dict[str, str]:
    sections: dict[str, str] = {}
    for line in prompt.splitlines():
        stripped = line.strip()
        low = stripped.lower()
        if low.startswith("before the flop"):
            sections["preflop"] = stripped
        elif low.startswith("the flop comes"):
            sections["flop"] = stripped
        elif low.startswith("the turn comes"):
            sections["turn"] = stripped
        elif low.startswith("the river comes"):
            sections["river"] = stripped
    return sections


def pokerbench_to_canonical(
    row: Mapping[str, Any],
    *,
    chip_scale: int = 10,
    include_aids: bool = True,
) -> dict[str, Any]:
    """Translate one PokerBench spot into exact Rust PlayerView + decision_aids + scaled gold action.

    Uses ``chip_scale=10`` by default so PokerBench's 0.5/1/100 decimal amounts
    (e.g., ``2.3``, ``7.5``, ``0.5``) become exact integers (``5/10/1000``, ``23``, ``75``)
    with identical BB ratios, pot odds, and SPR.
    """
    prompt = ""
    for key in ("instruction", "prompt", "input", "text", "question", "SHHS"):
        v = row.get(key)
        if isinstance(v, str) and v.strip():
            prompt = v
            break
    if not prompt:
        raise ValueError("PokerBench row has no prompt/instruction text")

    street_key = detect_pokerbench_street(prompt)
    street_title = street_key.capitalize()

    bm = _BLIND_RE.search(prompt)
    sb_raw, bb_raw = (float(bm.group(1)), float(bm.group(2))) if bm else (0.5, 1.0)
    sm = _STACK_RE.search(prompt)
    stack_raw = float(sm.group(1)) if sm else 100.0
    sb = _scale_chips(sb_raw, chip_scale)
    bb = _scale_chips(bb_raw, chip_scale)
    start_stack = _scale_chips(stack_raw, chip_scale)

    pm = _HERO_POS_RE.search(prompt)
    if not pm:
        raise ValueError("Could not parse hero position from PokerBench prompt")
    hero_pos = pm.group(1).upper()
    hero_seat = POKERBENCH_POS_TO_SEAT[hero_pos]

    hm = _HOLDING_RE.search(prompt)
    if not hm:
        raise ValueError("Could not parse hero holding from PokerBench prompt")
    hole = _extract_word_cards(hm.group(1))
    if len(hole) != 2:
        raise ValueError(f"Expected 2 hero hole cards, parsed {hole!r}")

    pot_m = _POT_RE.search(prompt)
    stated_pot = _scale_chips(float(pot_m.group(1)), chip_scale) if pot_m else None

    sections = _split_pokerbench_street_lines(prompt)
    stacks = [start_stack] * 6
    committed = [0] * 6
    street_committed = [0] * 6
    folded = [False] * 6
    history: list[dict[str, Any]] = [
        {"event": "blind", "seat": 1, "amount": sb},
        {"event": "blind", "seat": 2, "amount": bb},
    ]
    stacks[1] -= sb
    committed[1] += sb
    street_committed[1] = sb
    stacks[2] -= bb
    committed[2] += bb
    street_committed[2] = bb

    # Identify seats mentioned anywhere in the hand (PokerBench omits folded seats).
    mentioned_seats: set[int] = {hero_seat}
    for sec_text in sections.values():
        for m in _ACTION_CLAUSE_RE.finditer(sec_text):
            mentioned_seats.add(POKERBENCH_POS_TO_SEAT[m.group(1).upper()])

    # Fold unmentioned seats preflop (in preflop order: UTG=3, HJ=4, CO=5, BTN=0, SB=1, BB=2)
    # when hero acts later or postflop.
    preflop_order = (3, 4, 5, 0, 1, 2)
    if street_key != "preflop":
        for s in preflop_order:
            if s not in mentioned_seats:
                folded[s] = True
    else:
        # Preflop: anyone before hero in preflop order who isn't mentioned folded.
        hero_idx = preflop_order.index(hero_seat)
        for s in preflop_order[:hero_idx]:
            if s not in mentioned_seats:
                folded[s] = True

    board: list[str] = []
    current_bet = bb
    last_raise_inc = bb

    def _apply_street_actions(text: str, *, is_preflop: bool) -> None:
        nonlocal current_bet, last_raise_inc
        # Only parse action clauses after "then " (for postflop) or after "Before the flop,"
        if is_preflop:
            action_part = text.split("Assume that", 1)[0]
        else:
            action_part = text.split("then ", 1)[1] if "then " in text else ""
        for m in _ACTION_CLAUSE_RE.finditer(action_part):
            pos = m.group(1).upper()
            verb = m.group(2).lower().replace("-", " ")
            amt_raw = float(m.group(3)) if m.group(3) is not None else None
            seat = POKERBENCH_POS_TO_SEAT[pos]
            folded[seat] = False
            if verb == "fold":
                folded[seat] = True
                history.append({"event": "act", "seat": seat, "action": {"type": "fold"}})
            elif verb == "check":
                history.append({"event": "act", "seat": seat, "action": {"type": "check"}})
            elif verb == "call":
                need = max(0, current_bet - street_committed[seat])
                pay = min(need, stacks[seat])
                stacks[seat] -= pay
                committed[seat] += pay
                street_committed[seat] += pay
                history.append({"event": "act", "seat": seat, "action": {"type": "call"}})
            else:
                # bet / raise / all in -> PokerBench reports street total commitment.
                if amt_raw is not None:
                    target = _scale_chips(amt_raw, chip_scale)
                else:
                    target = street_committed[seat] + stacks[seat]
                max_to = street_committed[seat] + stacks[seat]
                target = min(max(target, street_committed[seat]), max_to)
                delta = target - street_committed[seat]
                stacks[seat] -= delta
                committed[seat] += delta
                street_committed[seat] = target
                if target > current_bet:
                    inc = target - current_bet
                    if inc >= last_raise_inc:
                        last_raise_inc = inc
                    current_bet = target
                history.append({
                    "event": "act",
                    "seat": seat,
                    "action": {"type": "raise_to", "amount": target},
                })

    if "preflop" in sections:
        _apply_street_actions(sections["preflop"], is_preflop=True)

    for st_key, st_title, expected_new in (("flop", "Flop", 3), ("turn", "Turn", 1), ("river", "River", 1)):
        if st_key not in sections:
            continue
        sec_text = sections[st_key]
        card_part = sec_text.split("then ", 1)[0]
        new_cards = _extract_word_cards(card_part)
        if len(new_cards) != expected_new:
            raise ValueError(f"Expected {expected_new} {st_key} cards, got {new_cards!r}")
        board.extend(new_cards)
        street_committed = [0] * 6
        current_bet = 0
        last_raise_inc = bb
        history.append({"event": "board", "street": st_title, "cards": list(board)})
        _apply_street_actions(sec_text, is_preflop=False)

    reconstructed_pot = sum(committed)
    pot = stated_pot if stated_pot is not None else reconstructed_pot
    to_call = max(0, current_bet - street_committed[hero_seat])
    hero_stack = stacks[hero_seat]
    hero_sc = street_committed[hero_seat]
    call_amt = min(to_call, hero_stack) if to_call > 0 else None
    max_to = hero_sc + hero_stack
    min_raise_target = (current_bet + max(last_raise_inc, bb)) if current_bet > 0 else bb
    if hero_stack == 0 or (call_amt is not None and hero_stack <= call_amt):
        min_raise_to = None
        max_raise_to = None
        short_all_in_to = None
    elif max_to >= min_raise_target:
        min_raise_to = min_raise_target
        max_raise_to = max_to
        short_all_in_to = None
    elif max_to > current_bet:
        min_raise_to = None
        max_raise_to = None
        short_all_in_to = max_to
    else:
        min_raise_to = None
        max_raise_to = None
        short_all_in_to = None

    legal = {
        "fold": to_call > 0,
        "check": to_call == 0,
        "call": call_amt,
        "min_raise_to": min_raise_to,
        "max_raise_to": max_raise_to,
        "short_all_in_to": short_all_in_to,
    }
    view = {
        "protocol": 1,
        "seat": hero_seat,
        "button": 0,
        "street": street_title,
        "hole": hole,
        "board": board,
        "pot": pot,
        "players": [
            {
                "seat": s,
                "stack": stacks[s],
                "committed": committed[s],
                "street_committed": street_committed[s],
                "folded": folded[s],
            }
            for s in range(6)
        ],
        "history": history,
        "legal": legal,
    }
    obs = build_canonical_observation(view, include_aids=include_aids)

    # Optionally parse gold output if present on the row.
    gold_raw = ""
    for key in ("output", "Action", "action", "answer", "label", "response"):
        v = row.get(key)
        if isinstance(v, str) and v.strip():
            gold_raw = v.strip()
            break
    gold_canonical: tuple[str, int | None] | None = None
    if gold_raw:
        gold_canonical = parse_pokerbench_gold_to_canonical(gold_raw, legal, chip_scale=chip_scale)

    return {
        "observation": obs,
        "view": view,
        "street": street_key,
        "chip_scale": chip_scale,
        "stated_pot_raw": pot / chip_scale,
        "reconstructed_pot_raw": reconstructed_pot / chip_scale,
        "hero_pos": hero_pos,
        "gold_raw": gold_raw,
        "gold_canonical": gold_canonical,
    }


_PB_GOLD_RE = re.compile(
    r"^\s*(fold|check|call|bet|raise|all[\s-]*in)(?:\s+(\d+(?:\.\d+)?))?\s*$",
    re.IGNORECASE,
)


def parse_pokerbench_gold_to_canonical(
    raw_action: str,
    legal: Mapping[str, Any],
    *,
    chip_scale: int = 10,
) -> tuple[str, int | None]:
    """Translate a PokerBench gold action string ('bet 18', 'raise 13', 'call', ...) to canonical."""
    m = _PB_GOLD_RE.match(raw_action.strip())
    if not m:
        raise ValueError(f"Unparseable PokerBench gold action: {raw_action!r}")
    verb = m.group(1).lower().replace("-", " ")
    num = float(m.group(2)) if m.group(2) is not None else None
    if verb == "fold":
        return ("fold", None)
    if verb == "check":
        return ("check", None)
    if verb == "call":
        return ("call", None)
    # bet / raise / all in -> canonical raise_to
    hi = legal.get("max_raise_to") or legal.get("short_all_in_to")
    lo = legal.get("min_raise_to") or legal.get("short_all_in_to")
    if verb == "all in" or num is None:
        if hi is None:
            raise ValueError(f"Gold {raw_action!r} has no legal raise/all-in bound")
        return ("raise_to", int(hi))
    scaled = _scale_chips(num, chip_scale)
    # Clamp tiny rounding differences (e.g. PokerBench rounds all-in 89.5 -> 89) to legal bounds.
    if lo is not None and hi is not None:
        if scaled > int(hi):
            scaled = int(hi)
        elif scaled < int(lo):
            scaled = int(lo)
    elif legal.get("short_all_in_to") is not None:
        scaled = int(legal["short_all_in_to"])
    return ("raise_to", scaled)


def canonical_to_pokerbench_action(
    action: str,
    amount: int | None,
    legal: Mapping[str, Any],
    *,
    chip_scale: int = 10,
) -> tuple[str, float | None]:
    """Map canonical action back to PokerBench's (type, unscaled_amount) scoring space."""
    if action in ("fold", "check", "call"):
        return (action, None)
    if action == "raise_to":
        unscaled = (amount / chip_scale) if amount is not None else None
        is_facing_bet = legal.get("call") is not None and int(legal["call"]) > 0
        pb_type = "raise" if is_facing_bet else "bet"
        return (pb_type, unscaled)
    return ("unknown", None)


# ---------------------------------------------------------------------------
# Slumbot -> Canonical PlayerView Translator
# ---------------------------------------------------------------------------

SLUMBOT_SB = 50
SLUMBOT_BB = 100
SLUMBOT_STACK = 20_000


def slumbot_to_canonical(
    *,
    client_pos: int,
    action_str: str,
    hole_cards: Sequence[str],
    board: Sequence[str],
    hud_tracker: HudTracker | None = None,
    include_aids: bool = True,
    complete: bool = False,
    villain_cards: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Translate Slumbot heads-up state into exact Rust 2-seat PlayerView + decision_aids + HUD.

    Seat convention (matches Rust 2-seat ``Hand``):
    - ``button = 0`` always.
    - ``seat 0`` = button / small blind (Slumbot ``client_pos == 1``).
    - ``seat 1`` = big blind (Slumbot ``client_pos == 0``).
    """
    hero_seat = 0 if int(client_pos) == 1 else 1
    villain_seat = 1 - hero_seat
    stacks = [SLUMBOT_STACK - SLUMBOT_SB, SLUMBOT_STACK - SLUMBOT_BB]
    committed = [SLUMBOT_SB, SLUMBOT_BB]
    street_committed = [SLUMBOT_SB, SLUMBOT_BB]
    folded = [False, False]
    history: list[dict[str, Any]] = [
        {"event": "blind", "seat": 0, "amount": SLUMBOT_SB},
        {"event": "blind", "seat": 1, "amount": SLUMBOT_BB},
    ]

    norm_hole = [normalize_card(c) for c in hole_cards]
    norm_board = [normalize_card(c) for c in board]

    # Parse Slumbot action string street by street: '/' separates streets.
    raw_streets = action_str.split("/") if action_str else [""]
    street_idx = 0
    current_bet = SLUMBOT_BB
    last_raise_inc = SLUMBOT_BB
    actor = 0  # preflop SB/BTN (seat 0) acts first
    street_names = ("Preflop", "Flop", "Turn", "River")
    board_slices = (0, 3, 4, 5)
    hand_complete = complete

    token_re = re.compile(r"b\d+|[kcf]")
    for s_i, segment in enumerate(raw_streets):
        if s_i > 0:
            street_idx = min(s_i, 3)
            street_committed = [0, 0]
            current_bet = 0
            last_raise_inc = SLUMBOT_BB
            actor = 1  # postflop BB (seat 1) acts first
            b_len = board_slices[street_idx]
            if len(norm_board) >= b_len:
                history.append({
                    "event": "board",
                    "street": street_names[street_idx],
                    "cards": norm_board[:b_len],
                })
        for tok in token_re.findall(segment):
            if tok == "f":
                folded[actor] = True
                hand_complete = True
                history.append({"event": "act", "seat": actor, "action": {"type": "fold"}})
            elif tok == "k":
                history.append({"event": "act", "seat": actor, "action": {"type": "check"}})
            elif tok == "c":
                need = max(0, current_bet - street_committed[actor])
                pay = min(need, stacks[actor])
                stacks[actor] -= pay
                committed[actor] += pay
                street_committed[actor] += pay
                history.append({"event": "act", "seat": actor, "action": {"type": "call"}})
            elif tok.startswith("b"):
                target = int(tok[1:])
                delta = max(0, min(target - street_committed[actor], stacks[actor]))
                target_actual = street_committed[actor] + delta
                stacks[actor] -= delta
                committed[actor] += delta
                street_committed[actor] = target_actual
                if target_actual > current_bet:
                    inc = target_actual - current_bet
                    if inc >= last_raise_inc:
                        last_raise_inc = inc
                    current_bet = target_actual
                history.append({
                    "event": "act",
                    "seat": actor,
                    "action": {"type": "raise_to", "amount": target_actual},
                })
            actor = 1 - actor

    if hand_complete and villain_cards and len(villain_cards) == 2 and not any(folded):
        history.append({"event": "reveal", "seat": hero_seat, "cards": norm_hole})
        history.append({
            "event": "reveal",
            "seat": villain_seat,
            "cards": [normalize_card(c) for c in villain_cards],
        })

    pot = sum(committed)
    if hand_complete:
        legal = None
        street_label = "Complete"
    else:
        street_label = street_names[street_idx]
        to_call = max(0, current_bet - street_committed[hero_seat])
        hero_stack = stacks[hero_seat]
        hero_sc = street_committed[hero_seat]
        call_amt = min(to_call, hero_stack) if to_call > 0 else None
        max_to = hero_sc + hero_stack
        min_raise_target = (current_bet + max(last_raise_inc, SLUMBOT_BB)) if current_bet > 0 else SLUMBOT_BB
        if hero_stack == 0 or (call_amt is not None and hero_stack <= call_amt):
            min_raise_to = max_raise_to = short_all_in_to = None
        elif max_to >= min_raise_target:
            min_raise_to, max_raise_to, short_all_in_to = min_raise_target, max_to, None
        elif max_to > current_bet:
            min_raise_to, max_raise_to, short_all_in_to = None, None, max_to
        else:
            min_raise_to = max_raise_to = short_all_in_to = None
        legal = {
            "fold": to_call > 0,
            "check": to_call == 0,
            "call": call_amt,
            "min_raise_to": min_raise_to,
            "max_raise_to": max_raise_to,
            "short_all_in_to": short_all_in_to,
        }

    view = {
        "protocol": 1,
        "seat": hero_seat,
        "button": 0,
        "street": street_label,
        "hole": norm_hole,
        "board": norm_board[: board_slices[street_idx]] if not hand_complete else norm_board,
        "pot": pot,
        "players": [
            {
                "seat": s,
                "stack": stacks[s],
                "committed": committed[s],
                "street_committed": 0 if hand_complete else street_committed[s],
                "folded": folded[s],
            }
            for s in (0, 1)
        ],
        "history": history,
        "legal": legal,
    }
    obs = build_canonical_observation(
        view,
        include_aids=include_aids and not hand_complete,
        hud_tracker=hud_tracker if not hand_complete else None,
    )
    return {
        "observation": obs,
        "view": view,
        "hero_seat": hero_seat,
        "villain_seat": villain_seat,
        "position": seat_position(2, hero_seat, 0),
    }


def canonical_to_slumbot_wire(action: str, amount: int | None) -> str:
    """Translate canonical action into Slumbot API wire increment ('f', 'k', 'c', 'b<N>')."""
    if action == "fold":
        return "f"
    if action == "check":
        return "k"
    if action == "call":
        return "c"
    if action == "raise_to":
        if amount is None or amount <= 0:
            raise ValueError(f"raise_to requires positive int amount, got {amount!r}")
        return f"b{int(amount)}"
    raise ValueError(f"Unsupported canonical action for Slumbot: {action!r}")


def slumbot_wire_to_canonical(wire: str) -> tuple[str, int | None]:
    """Translate Slumbot wire action ('f', 'k', 'c', 'b200') to canonical (action, amount)."""
    tok = wire.strip().lower()
    if tok == "f":
        return ("fold", None)
    if tok == "k":
        return ("check", None)
    if tok == "c":
        return ("call", None)
    if tok.startswith("b") and tok[1:].isdigit():
        return ("raise_to", int(tok[1:]))
    raise ValueError(f"Unsupported Slumbot wire action: {wire!r}")
