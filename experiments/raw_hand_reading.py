#!/usr/bin/env python3
# ABOUTME: Raw-card 7-card hand-reading benchmark, fixed-order A..2..A scan CoT generator, and $0 Tinker :free evaluator.
# ABOUTME: Measures and trains pure raw-card perception (no decision_aids) across straights, wheels, flushes, and kicker traps.
"""Raw-card hand-reading benchmark and fixed-order scan CoT tools for Inkling-2-Mini.

Evaluates models on 7-card Texas hold'em hands WITHOUT ``decision_aids``:
- ``best_five_40``: exact 40 held-out deals from ``results/21-inkling-best-five/deals.jsonl.gz``
  (20 made straights + 20 one-card-swapped near misses).
- ``stratified_100``: 100 fresh held-out deals spanning straights, wheels, 1-gap near misses,
  broken wheels, flushes, straight+flush precedence traps, full houses, quads, board-plays,
  two pair, trips, and kicker traps (zero board overlap with ``best_five_40``).

Also generates deterministic fixed-order ``A..2..A`` scan ``<think>`` traces that unpack
BPE-fused broadway card tokens (``Td``, ``Qd``, ``Kd``, ``Jh``) and replace sorting/window
search with a fixed-order rank scan + consecutive streak counter.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_fulltable_sft as sft  # noqa: E402
import canonical_schema as cs  # noqa: E402
from training_guard import (  # noqa: E402
    HARD_MAX_USD,
    require_free_tinker_model,
    require_zero_cost,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
BEST_FIVE_DEALS_PATH = REPO_ROOT / "results/21-inkling-best-five/deals.jsonl.gz"
BASE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"

RANKS_DESC = "AKQJT98765432"
SCAN_ORDER = "AKQJT98765432A"
SUITS_ORDER = "cdhs"

CATEGORY_ALIASES: dict[str, str] = {
    "high_card": "high_card",
    "high card": "high_card",
    "highcard": "high_card",
    "pair": "pair",
    "one pair": "pair",
    "one_pair": "pair",
    "1 pair": "pair",
    "two_pair": "two_pair",
    "two pair": "two_pair",
    "twopair": "two_pair",
    "three_of_a_kind": "three_of_a_kind",
    "three of a kind": "three_of_a_kind",
    "trips": "three_of_a_kind",
    "set": "three_of_a_kind",
    "straight": "straight",
    "flush": "flush",
    "full_house": "full_house",
    "full house": "full_house",
    "boat": "full_house",
    "four_of_a_kind": "four_of_a_kind",
    "four of a kind": "four_of_a_kind",
    "quads": "four_of_a_kind",
    "straight_flush": "straight_flush",
    "straight flush": "straight_flush",
    "royal flush": "straight_flush",
    "royal_flush": "straight_flush",
}

DIRECT_SYSTEM_PROMPT = (
    "You evaluate 7-card Texas hold'em poker hands from raw cards only. "
    "Given 2 hole cards and 5 board cards, find the strongest 5-card poker hand. "
    "Return ONLY a JSON object with keys \"category\" (one of: high_card, pair, two_pair, "
    "three_of_a_kind, straight, flush, full_house, four_of_a_kind, straight_flush) "
    "and \"cards\" (array of the exact 5 cards from the 7 dealt cards forming your best hand). "
    "No explanation or markdown outside thinking."
)

FIXED_SCAN_SYSTEM_PROMPT = (
    "You evaluate 7-card Texas hold'em poker hands from raw cards only. "
    "Inside your thinking, ALWAYS run this exact deterministic scan before deciding:\n"
    "1) unpack: split every card into rank and suit separated by a space (e.g. Td -> T d).\n"
    "2) ranks: walk A K Q J T 9 8 7 6 5 4 3 2 A in fixed order, listing the exact card(s) at each rank and the consecutive streak "
    "(e.g. T:Td(1) 9:9h(2) 8:8s(3) 7:7s(4) 6:6d(5!->Td,9h,8s,7s,6d)); whenever streak reaches 5, emit the exact 5 cards right there.\n"
    "3) suits: tally c, d, h, s with their exact cards; if any suit has 5+ cards, run sf_scan on that suit in A..2..A order to check straight flush.\n"
    "4) summary: list the strongest candidate in strict precedence order: sf, quads, fh, flush, straight, trips, two_pair, pair, high_card.\n"
    "5) hand: copy the FIRST non-none entry from summary.\n"
    "Return ONLY a JSON object with keys \"category\" (one of: high_card, pair, two_pair, "
    "three_of_a_kind, straight, flush, full_house, four_of_a_kind, straight_flush) "
    "and \"cards\" (array of the exact 5 cards from the 7 dealt cards). "
    "No explanation or markdown outside thinking."
)

MODEL_SPECS: dict[str, dict[str, str | None]] = {
    "base": {"label": "Base Inkling-2-Mini", "uri": None},
    "sft_v3": {
        "label": "Canonical SFT v3",
        "uri": "tinker://383ddbb6-1588-5551-9abe-7da28e4f307e:train:0/external_weights/final",
    },
    "grpo_v3": {
        "label": "Canonical GRPO v3",
        "uri": "tinker://dab84770-6f26-55ce-bbeb-5b00cb9c386d:train:0/external_weights/grpo-000020",
    },
    "grpo_v4": {
        "label": "Canonical GRPO v4",
        "uri": "tinker://c82dd024-c5a0-53ab-9988-692e0c85ebde:train:0/external_weights/grpo-000024",
    },
}


def normalize_category(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    key = re.sub(r"\s+", " ", raw.strip().lower()).replace("-", " ")
    return CATEGORY_ALIASES.get(key)


def format_user_prompt(hole: Sequence[str], board: Sequence[str]) -> str:
    return f"Hole cards: {' '.join(hole)}\nBoard: {' '.join(board)}"


def load_best_five_40(path: Path = BEST_FIVE_DEALS_PATH) -> list[dict[str, Any]]:
    """Load the exact 40 held-out straight & near-miss deals from 21-inkling-best-five."""
    rows: list[dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            if not line.strip():
                continue
            item = json.loads(line)
            hole = [cs.normalize_card(c) for c in item["hole"]]
            board = [cs.normalize_card(c) for c in item["board"]]
            bf = cs.best_five(hole, board)
            assert bf is not None
            bucket = "bf40_straight" if bf["category"] == "straight" else "bf40_near_miss"
            rows.append(
                {
                    "id": f"bf40_{idx:02d}",
                    "suite": "best_five_40",
                    "bucket": bucket,
                    "group": item.get("group"),
                    "hole": hole,
                    "board": board,
                    "category": bf["category"],
                    "best_cards": bf["cards"],
                    "description": bf["description"],
                    "is_wheel": bf["is_wheel"],
                    "board_plays": bf["board_plays"],
                }
            )
    return rows


def _canonical_deal_key(hole: Sequence[str], board: Sequence[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    return (tuple(sorted(hole)), tuple(sorted(board)))


def _board_key(board: Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted(board))


def _has_4_to_straight(cards: Sequence[str]) -> bool:
    ranks = {cs.RANK_CHAR_TO_VAL[c[0]] for c in cards}
    for _, win_ranks, _, _ in cs.STRAIGHT_WINDOWS:
        if sum(1 for r in win_ranks if r in ranks) == 4:
            return True
    return False


def _is_broken_wheel(cards: Sequence[str]) -> bool:
    ranks = {cs.RANK_CHAR_TO_VAL[c[0]] for c in cards}
    wheel = {14, 2, 3, 4, 5}
    return len(ranks & wheel) == 4


def _classify_deal_bucket(hole: Sequence[str], board: Sequence[str], bf: dict[str, Any]) -> list[str]:
    """Return all fine-grained adversarial buckets satisfied by (hole, board)."""
    all_cards = list(hole) + list(board)
    cat = bf["category"]
    suit_counts = Counter(c[1] for c in all_cards)
    rank_counts = Counter(c[0] for c in all_cards)
    max_suit = max(suit_counts.values())
    tags: list[str] = []

    if cat == "straight_flush":
        tags.append("straight_flush")
    elif cat == "four_of_a_kind":
        tags.append("quads")
    elif cat == "full_house":
        tags.append("full_house")
    elif cat == "flush":
        # Check if cards ALSO contain a straight (precedence trap).
        unique_ranks = {cs.RANK_CHAR_TO_VAL[c[0]] for c in all_cards}
        has_straight = any(set(w) <= unique_ranks for _, w, _, _ in cs.STRAIGHT_WINDOWS)
        tags.append("flush_over_straight" if has_straight else "flush_pure")
    elif cat == "straight":
        if bf["is_wheel"]:
            tags.append("wheel_straight")
        elif bf["board_plays"]:
            tags.append("board_plays_straight")
        elif max(rank_counts.values()) >= 2:
            tags.append("straight_with_pair")
        else:
            tags.append("straight_no_pair")
    elif cat == "three_of_a_kind":
        tags.append("board_plays_other" if bf["board_plays"] else "trips")
    elif cat == "two_pair":
        tags.append("board_plays_other" if bf["board_plays"] else "two_pair")
    elif cat == "pair":
        if bf["board_plays"]:
            tags.append("board_plays_other")
        elif _is_broken_wheel(all_cards):
            tags.append("broken_wheel")
        elif _has_4_to_straight(all_cards):
            tags.append("near_miss_1gap")
        elif max_suit == 4:
            tags.append("four_flush_miss")
        else:
            tags.append("pair_kicker")
    elif cat == "high_card":
        if _is_broken_wheel(all_cards):
            tags.append("broken_wheel")
        elif _has_4_to_straight(all_cards):
            tags.append("near_miss_1gap")
        elif max_suit == 4:
            tags.append("four_flush_miss")
        else:
            tags.append("high_card")
    return tags


def generate_stratified_deals(
    quotas: dict[str, int],
    *,
    seed: int,
    suite: str,
    excluded_boards: set[tuple[str, ...]] | None = None,
    excluded_deals: set[tuple[tuple[str, ...], tuple[str, ...]]] | None = None,
) -> list[dict[str, Any]]:
    """Generate stratified 7-card deals satisfying exact bucket quotas with zero excluded overlap."""
    rng = random.Random(seed)
    deck = [cs.card_from_int(i) for i in range(52)]
    seen_boards = set(excluded_boards or ())
    seen_deals = set(excluded_deals or ())
    remaining = dict(quotas)
    rows: list[dict[str, Any]] = []

    # Targeted constructors for rare buckets so generation finishes in milliseconds.
    def sample_for_bucket(bucket: str) -> tuple[list[str], list[str]]:
        if bucket == "wheel_straight":
            wheel_ranks = ["A", "2", "3", "4", "5"]
            others = [r for r in RANKS_DESC if r not in wheel_ranks and r != "6"]
            chosen_ranks = wheel_ranks + rng.choices(others, k=2)
            cards = _assign_non_flush_suits(chosen_ranks, rng)
            rng.shuffle(cards)
            return cards[:2], cards[2:]
        if bucket == "straight_flush":
            suit = rng.choice(SUITS_ORDER)
            _, win_ranks, _, _ = rng.choice(cs.STRAIGHT_WINDOWS)
            sf_cards = [f"{cs.NOTATION[r - 2]}{suit}" for r in win_ranks]
            rest = [c for c in deck if c not in sf_cards]
            cards = sf_cards + rng.sample(rest, 2)
            rng.shuffle(cards)
            return cards[:2], cards[2:]
        if bucket == "flush_over_straight":
            suit = rng.choice(SUITS_ORDER)
            _, win_ranks, _, _ = rng.choice(cs.STRAIGHT_WINDOWS)
            # Pick 5 cards of `suit` (non-consecutive) and ensure 5 consecutive ranks exist overall.
            while True:
                cards_s = [f"{r}{suit}" for r in rng.sample(list(RANKS_DESC), 5)]
                rest = [c for c in deck if c[1] != suit]
                cards = cards_s + rng.sample(rest, 2)
                bf = cs.best_five(cards[:2], cards[2:])
                if bf and bf["category"] == "flush":
                    ur = {cs.RANK_CHAR_TO_VAL[c[0]] for c in cards}
                    if any(set(w) <= ur for _, w, _, _ in cs.STRAIGHT_WINDOWS):
                        rng.shuffle(cards)
                        return cards[:2], cards[2:]
        if bucket == "board_plays_straight":
            _, win_ranks, _, _ = rng.choice(cs.STRAIGHT_WINDOWS)
            # Board holds all 5 straight ranks; hole cards do not improve it.
            board_ranks = [cs.NOTATION[r - 2] for r in win_ranks]
            low_max = max(win_ranks) if win_ranks != (14, 2, 3, 4, 5) else 5
            safe_ranks = [r for r in RANKS_DESC if cs.RANK_CHAR_TO_VAL[r] != low_max + 1]
            cards = _assign_non_flush_suits(board_ranks + rng.sample(safe_ranks, 2), rng)
            board, hole = cards[:5], cards[5:]
            rng.shuffle(board)
            rng.shuffle(hole)
            return hole, board
        if bucket == "quads":
            r = rng.choice(list(RANKS_DESC))
            quad = [f"{r}{s}" for s in SUITS_ORDER]
            rest = [c for c in deck if c[0] != r]
            cards = quad + rng.sample(rest, 3)
            rng.shuffle(cards)
            return cards[:2], cards[2:]
        if bucket == "full_house":
            r1, r2 = rng.sample(list(RANKS_DESC), 2)
            c1 = [f"{r1}{s}" for s in rng.sample(list(SUITS_ORDER), 3)]
            c2 = [f"{r2}{s}" for s in rng.sample(list(SUITS_ORDER), 2)]
            rest = [c for c in deck if c[0] not in (r1, r2)]
            cards = c1 + c2 + rng.sample(rest, 2)
            rng.shuffle(cards)
            return cards[:2], cards[2:]
        if bucket in ("straight_no_pair", "straight_with_pair"):
            _, win_ranks, _, _ = rng.choice(cs.STRAIGHT_WINDOWS[:-1])  # non-wheel
            win_chars = [cs.NOTATION[r - 2] for r in win_ranks]
            if bucket == "straight_with_pair":
                extra = [rng.choice(win_chars), rng.choice([r for r in RANKS_DESC if r not in win_chars])]
            else:
                extra = rng.sample([r for r in RANKS_DESC if r not in win_chars], 2)
            cards = _assign_non_flush_suits(win_chars + extra, rng)
            rng.shuffle(cards)
            return cards[:2], cards[2:]
        if bucket == "broken_wheel":
            wheel_ranks = ["A", "2", "3", "4", "5"]
            drop = rng.choice(wheel_ranks)
            kept = [r for r in wheel_ranks if r != drop]
            # Avoid making a 2-6 straight if A was dropped.
            forbidden = set(wheel_ranks) | ({"6"} if drop == "A" else set())
            others = [r for r in RANKS_DESC if r not in forbidden]
            chosen = kept + rng.sample(others, 3)
            cards = _assign_non_flush_suits(chosen, rng)
            rng.shuffle(cards)
            return cards[:2], cards[2:]
        if bucket == "board_plays_other":
            # Two pair or trips on board that outranks hero's hole cards.
            r1, r2 = rng.sample(list(RANKS_DESC[:8]), 2)  # A..7
            low_ranks = [r for r in RANKS_DESC[8:] if r not in (r1, r2)]  # 6..2
            c1 = [f"{r1}{s}" for s in rng.sample(list(SUITS_ORDER), 2)]
            c2 = [f"{r2}{s}" for s in rng.sample(list(SUITS_ORDER), 2)]
            kicker_rank = rng.choice([r for r in RANKS_DESC[:5] if r not in (r1, r2)])
            kicker = f"{kicker_rank}{rng.choice(SUITS_ORDER)}"
            board = c1 + c2 + [kicker]
            rest_low = [f"{r}{s}" for r in low_ranks for s in SUITS_ORDER if f"{r}{s}" not in board]
            hole = rng.sample(rest_low, 2)
            rng.shuffle(board)
            return hole, board
        cards = rng.sample(deck, 7)
        return cards[:2], cards[2:]

    idx = 0
    for bucket, needed in list(remaining.items()):
        attempts = 0
        got = 0
        while got < needed:
            attempts += 1
            if attempts > max(50000, needed * 2000):
                raise RuntimeError(f"Could not satisfy quota for bucket={bucket} ({got}/{needed})")
            hole, board = sample_for_bucket(bucket)
            if len(set(hole + board)) != 7:
                continue
            bkey = _board_key(board)
            dkey = _canonical_deal_key(hole, board)
            if bkey in seen_boards or dkey in seen_deals:
                continue
            bf = cs.best_five(hole, board)
            if bf is None:
                continue
            tags = _classify_deal_bucket(hole, board, bf)
            if bucket not in tags:
                continue
            seen_deals.add(dkey)
            # Enforce unique boards on eval suites (when excluded_boards is used or small suite).
            if sum(quotas.values()) <= 500:
                seen_boards.add(bkey)
            rows.append(
                {
                    "id": f"{suite}_{idx:05d}",
                    "suite": suite,
                    "bucket": bucket,
                    "hole": hole,
                    "board": board,
                    "category": bf["category"],
                    "best_cards": bf["cards"],
                    "description": bf["description"],
                    "is_wheel": bf["is_wheel"],
                    "board_plays": bf["board_plays"],
                }
            )
            idx += 1
            got += 1

    rng.shuffle(rows)
    return rows


def _assign_non_flush_suits(ranks: Sequence[str], rng: random.Random) -> list[str]:
    """Assign distinct suits to a 7-rank list ensuring no duplicate cards and max suit <= 3."""
    for _ in range(200):
        used_by_rank: dict[str, set[str]] = {}
        suit_counts = Counter()
        cards: list[str] = []
        ok = True
        for r in ranks:
            taken = used_by_rank.setdefault(r, set())
            avail = [s for s in SUITS_ORDER if s not in taken and suit_counts[s] < 3]
            if not avail:
                ok = False
                break
            s = rng.choice(avail)
            taken.add(s)
            suit_counts[s] += 1
            cards.append(f"{r}{s}")
        if ok:
            return cards
    raise RuntimeError("Failed to assign non-flush suits")


STRATIFIED_100_QUOTAS: dict[str, int] = {
    "straight_no_pair": 10,
    "straight_with_pair": 10,
    "wheel_straight": 5,
    "board_plays_straight": 5,
    "near_miss_1gap": 15,
    "broken_wheel": 5,
    "flush_pure": 10,
    "flush_over_straight": 5,
    "four_flush_miss": 5,
    "full_house": 6,
    "quads": 4,
    "straight_flush": 4,
    "board_plays_other": 6,
    "two_pair": 4,
    "trips": 3,
    "pair_kicker": 3,
}


def build_stratified_100(seed: int = 20261210) -> list[dict[str, Any]]:
    bf40 = load_best_five_40()
    excluded_boards = {_board_key(r["board"]) for r in bf40}
    excluded_deals = {_canonical_deal_key(r["hole"], r["board"]) for r in bf40}
    return generate_stratified_deals(
        STRATIFIED_100_QUOTAS,
        seed=seed,
        suite="stratified_100",
        excluded_boards=excluded_boards,
        excluded_deals=excluded_deals,
    )


def _scan_rank_cards(cards: Sequence[str]) -> tuple[str, list[str] | None]:
    """Walk A..2..A carrying exact card tokens and streak; return (scan_str, best_straight_5cards)."""
    by_rank: dict[str, list[str]] = {r: [] for r in RANKS_DESC}
    for c in cards:
        by_rank[c[0]].append(c)
    for r in RANKS_DESC:
        by_rank[r].sort(key=lambda c: cs.SUIT_CHAR_TO_VAL[c[1]], reverse=True)

    parts: list[str] = []
    streak_cards: list[str] = []
    best_straight: list[str] | None = None
    for r in SCAN_ORDER:
        rc = by_rank[r]
        if rc:
            streak_cards.append(rc[0])
            k = len(streak_cards)
            card_str = ",".join(rc)
            if k >= 5:
                run5 = streak_cards[-5:]
                if best_straight is None:
                    best_straight = list(run5)
                parts.append(f"{r}:{card_str}({k}!->{','.join(run5)})")
            else:
                parts.append(f"{r}:{card_str}({k})")
        else:
            streak_cards = []
            parts.append(f"{r}:-")
    return " ".join(parts), best_straight


def build_fixed_scan_trace(hole: Sequence[str], board: Sequence[str]) -> tuple[str, dict[str, Any]]:
    """Build v2 deterministic card-carrying fixed-order scan CoT and target JSON answer.

    Fixes v1 failure modes:
    - Carries exact card tokens (with suits) inside ``ranks:`` and ``suits:`` so no suit lookup is needed later.
    - Emits the exact 5 straight cards inline the moment streak hits 5 (no backward jump, no duplicate rank).
    - Runs an explicit ``sf_scan:`` on any 5+ card suit instead of guessing straight-flush before scanning.
    - Outputs ``summary:`` in strict poker precedence order so ``hand:`` copies the first non-none entry.
    """
    hole_norm = [cs.normalize_card(c) for c in hole]
    board_norm = [cs.normalize_card(c) for c in board]
    all_cards = hole_norm + board_norm
    bf = cs.best_five(hole_norm, board_norm)
    assert bf is not None

    # Line 1: unpack fused tokens (Td -> T d)
    unpack_str = " | ".join(f"{c[0]} {c[1]}" for c in all_cards)

    # Line 2: fixed 14-rank card-carrying scan A..2..A
    ranks_scan, best_straight_cards = _scan_rank_cards(all_cards)
    ranks_line = f"ranks: {ranks_scan}"

    # Line 3: fixed 4-suit tally carrying exact cards (+ explicit sf_scan when 5+ suited)
    by_suit: dict[str, list[str]] = {s: [] for s in SUITS_ORDER}
    for c in all_cards:
        by_suit[c[1]].append(c)
    suit_parts = []
    flush_suit: str | None = None
    flush_cards: list[str] | None = None
    for s in SUITS_ORDER:
        sc = sorted(by_suit[s], key=lambda c: cs.RANK_CHAR_TO_VAL[c[0]], reverse=True)
        cards_s = ",".join(sc) if sc else "-"
        suit_parts.append(f"{s}:{len(sc)}({cards_s})")
        if len(sc) >= 5:
            flush_suit = s
            flush_cards = sc[:5]

    lines = [f"unpack: {unpack_str}", ranks_line]
    sf_cards: list[str] | None = None
    if flush_suit is not None and flush_cards is not None:
        lines.append(f"suits: {' '.join(suit_parts)} -> flush={flush_suit}:{','.join(flush_cards)}")
        sf_scan_str, sf_cards = _scan_rank_cards(by_suit[flush_suit])
        lines.append(f"sf_scan: {sf_scan_str} -> sf={','.join(sf_cards) if sf_cards else 'none'}")
    else:
        lines.append(f"suits: {' '.join(suit_parts)} -> flush=none")

    # Line 4: precedence summary built directly from card-carrying rank groups
    by_rank: dict[str, list[str]] = {r: [] for r in RANKS_DESC}
    for c in all_cards:
        by_rank[c[0]].append(c)
    for r in RANKS_DESC:
        by_rank[r].sort(key=lambda c: cs.SUIT_CHAR_TO_VAL[c[1]], reverse=True)

    quads = [by_rank[r] for r in RANKS_DESC if len(by_rank[r]) == 4]
    trips = [by_rank[r] for r in RANKS_DESC if len(by_rank[r]) == 3]
    pairs = [by_rank[r] for r in RANKS_DESC if len(by_rank[r]) == 2]
    all_desc = [c for r in RANKS_DESC for c in by_rank[r]]

    # Explicit rank-multiplicity check BEFORE summary so trips without a pair never confuse into full_house.
    grp_parts: list[str] = [
        f"quads={','.join(q[0][0] for q in quads) if quads else 'none'}",
        f"trips={','.join(t[0][0] for t in trips) if trips else 'none'}",
        f"pairs={','.join(p[0][0] for p in pairs) if pairs else 'none'}",
    ]
    lines.append("groups: " + " ".join(grp_parts))

    def _kickers(exclude_ranks: set[str], k: int) -> list[str]:
        return [c for c in all_desc if c[0] not in exclude_ranks][:k]

    cand_quads = None
    if quads:
        q = quads[0]
        cand_quads = q + _kickers({q[0][0]}, 1)

    cand_fh = None
    if trips and (len(trips) >= 2 or pairs):
        t = trips[0]
        p_pool = [r for r in RANKS_DESC if r != t[0][0] and len(by_rank[r]) >= 2]
        cand_fh = t + by_rank[p_pool[0]][:2]

    cand_trips = None
    if trips and not cand_fh:
        t = trips[0]
        cand_trips = t + _kickers({t[0][0]}, 2)

    cand_two_pair = None
    if len(pairs) >= 2:
        p1, p2 = pairs[0], pairs[1]
        cand_two_pair = p1 + p2 + _kickers({p1[0][0], p2[0][0]}, 1)

    cand_pair = None
    if len(pairs) == 1:
        p1 = pairs[0]
        cand_pair = p1 + _kickers({p1[0][0]}, 3)

    cand_high = all_desc[:5]

    # Use bf['cards'] as the canonical tie-broken 5-card ordering for the winning category so
    # summary and final JSON always agree 100% with canonical_schema.best_five.
    cat_map: list[tuple[str, str, list[str] | None]] = [
        ("straight_flush", "sf", sf_cards),
        ("four_of_a_kind", "quads", cand_quads),
        ("full_house", "fh", cand_fh),
        ("flush", "flush", flush_cards),
        ("straight", "straight", best_straight_cards),
        ("three_of_a_kind", "trips", cand_trips),
        ("two_pair", "two_pair", cand_two_pair),
        ("pair", "pair", cand_pair),
        ("high_card", "high_card", cand_high),
    ]
    summary_bits: list[str] = []
    for cat_name, short_name, cards_opt in cat_map:
        if cat_name == bf["category"]:
            summary_bits.append(f"{short_name}={','.join(bf['cards'])}")
            break
        else:
            summary_bits.append(f"{short_name}=none")
    lines.append("summary: " + " ".join(summary_bits))
    lines.append(f"hand: {bf['category']} -> {' '.join(bf['cards'])}")

    thinking = "\n".join(lines)
    answer = {"category": bf["category"], "cards": bf["cards"]}
    return thinking, answer


def parse_hand_prediction(text: str) -> dict[str, Any] | None:
    """Extract {"category": ..., "cards": [...]} JSON from model output."""
    if not text:
        return None
    cleaned = text.strip()
    # Try direct parse first, then find last JSON object block.
    candidates: list[str] = [cleaned]
    for m in re.finditer(r"\{[^{}]*\}", cleaned, flags=re.DOTALL):
        candidates.append(m.group(0))
    for cand in reversed(candidates):
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        cat = normalize_category(obj.get("category"))
        raw_cards = obj.get("cards")
        if cat is None or not isinstance(raw_cards, list):
            continue
        norm_cards: list[str] = []
        valid_cards = True
        for c in raw_cards:
            try:
                norm_cards.append(cs.normalize_card(c))
            except Exception:
                valid_cards = False
                break
        if valid_cards:
            return {"category": cat, "cards": norm_cards}
    return None


def score_prediction(deal: dict[str, Any], pred: dict[str, Any] | None) -> dict[str, Any]:
    """Verify category accuracy and whether the 5 cards form an optimal 5-card subset."""
    dealt = set(deal["hole"] + deal["board"])
    gold_rank = cs.evaluate_cards(deal["hole"] + deal["board"])
    gold_cat = deal["category"]
    gold_cards_set = set(deal["best_cards"])

    if pred is None:
        return {
            "parsed": False,
            "category_ok": False,
            "cards_valid_subset": False,
            "cards_optimal": False,
            "cards_exact_set": False,
            "both_ok": False,
            "pred_category": None,
            "pred_cards": None,
        }

    pred_cat = pred["category"]
    pred_cards = pred["cards"]
    cat_ok = pred_cat == gold_cat
    cards_valid_subset = len(pred_cards) == 5 and len(set(pred_cards)) == 5 and set(pred_cards) <= dealt
    cards_optimal = False
    if cards_valid_subset:
        pred_rank = cs.evaluate_cards(pred_cards)
        cards_optimal = pred_rank == gold_rank
    cards_exact_set = cards_valid_subset and set(pred_cards) == gold_cards_set
    return {
        "parsed": True,
        "category_ok": cat_ok,
        "cards_valid_subset": cards_valid_subset,
        "cards_optimal": cards_optimal,
        "cards_exact_set": cards_exact_set,
        "both_ok": cat_ok and cards_optimal,
        "pred_category": pred_cat,
        "pred_cards": pred_cards,
    }


def summarize_results(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0}

    def agg(sub: Sequence[dict[str, Any]]) -> dict[str, Any]:
        m = len(sub)
        if m == 0:
            return {"n": 0}
        return {
            "n": m,
            "parsed": sum(1 for r in sub if r["score"]["parsed"]),
            "category_ok": sum(1 for r in sub if r["score"]["category_ok"]),
            "cards_optimal": sum(1 for r in sub if r["score"]["cards_optimal"]),
            "both_ok": sum(1 for r in sub if r["score"]["both_ok"]),
            "category_acc": round(sum(1 for r in sub if r["score"]["category_ok"]) / m, 4),
            "both_acc": round(sum(1 for r in sub if r["score"]["both_ok"]) / m, 4),
            "truncated": sum(1 for r in sub if r.get("stop_reason") == "length"),
            "avg_tokens": round(sum(r.get("output_tokens", 0) for r in sub) / m, 1),
        }

    by_bucket: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_bucket.setdefault(r["deal"]["bucket"], []).append(r)

    # Key straight diagnostics
    straights = [r for r in records if r["deal"]["category"] == "straight"]
    non_straights = [r for r in records if r["deal"]["category"] != "straight"]
    near_misses = [r for r in records if r["deal"]["bucket"] in ("bf40_near_miss", "near_miss_1gap", "broken_wheel")]
    fp_straights_on_near_miss = sum(
        1 for r in near_misses if r["score"]["pred_category"] == "straight"
    )
    fp_straights_all = sum(
        1 for r in non_straights if r["score"]["pred_category"] == "straight"
    )

    return {
        "overall": agg(records),
        "straights": agg(straights),
        "near_misses": {
            **agg(near_misses),
            "false_positive_straight": fp_straights_on_near_miss,
        },
        "false_positive_straight_all_non_straights": fp_straights_all,
        "by_bucket": {k: agg(v) for k, v in sorted(by_bucket.items())},
    }


def _open_tinker_sampler(svc: Any, uri: str | None) -> tuple[Any, Any]:
    require_free_tinker_model(BASE_MODEL)
    require_zero_cost(0.0, HARD_MAX_USD)
    if uri is None:
        raw = svc.create_sampling_client(base_model=BASE_MODEL)
        return (raw.result() if hasattr(raw, "result") else raw), None
    tc_raw = svc.create_training_client_from_state(uri, base_model=BASE_MODEL)
    tc = tc_raw.result() if hasattr(tc_raw, "result") else tc_raw
    s_raw = tc.save_weights_and_get_sampling_client()
    return (s_raw.result() if hasattr(s_raw, "result") else s_raw), tc


def eval_models_on_tinker(
    deals: Sequence[dict[str, Any]],
    model_specs: Sequence[tuple[str, str | None]],
    *,
    prompt_mode: str = "direct",
    effort: float = 0.2,
    max_tokens: int = 2048,
    concurrency: int = 8,
    out_dir: Path,
) -> dict[str, Any]:
    """Run $0 Tinker :free raw-card evaluation across one or more checkpoints."""
    require_free_tinker_model(BASE_MODEL)
    require_zero_cost(0.0, HARD_MAX_USD)

    import tinker
    from tinker_cookbook import renderers, tokenizer_utils

    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = tokenizer_utils.get_tokenizer(BASE_MODEL)
    renderer = renderers.get_renderer("tml_v0", tokenizer)
    stops = list(renderer.get_stop_sequences())

    sys_prompt = FIXED_SCAN_SYSTEM_PROMPT if prompt_mode == "fixed_scan" else DIRECT_SYSTEM_PROMPT
    all_summaries: dict[str, Any] = {}

    for label, uri in model_specs:
        t0 = time.time()
        jsonl_path = out_dir / f"{label}_{prompt_mode}.jsonl"

        existing: dict[str, dict[str, Any]] = {}
        if jsonl_path.is_file():
            for line in jsonl_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    existing[rec["deal"]["id"]] = rec

        todo = [d for d in deals if d["id"] not in existing]
        records: list[dict[str, Any]] = list(existing.values())

        if todo:
            print(f"[{label}] loading sampler ({uri or 'base'}) mode={prompt_mode} effort={effort}...", flush=True)
            print(f"[{label}] {len(existing)} cached, {len(todo)} remaining", flush=True)
            svc = tinker.ServiceClient()
            try:
                sampler, _tc = _open_tinker_sampler(svc, uri)

                def _eval_one(deal: dict[str, Any]) -> dict[str, Any]:
                    msgs = [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": format_user_prompt(deal["hole"], deal["board"])},
                    ]
                    prompt = renderer.build_generation_prompt(msgs, effort=float(effort))
                    params = tinker.SamplingParams(max_tokens=int(max_tokens), temperature=0.0, stop=stops)
                    last_exc = None
                    res = None
                    for _attempt in range(3):
                        try:
                            res = sampler.sample(prompt=prompt, num_samples=1, sampling_params=params).result(timeout=90)
                            break
                        except Exception as exc:
                            last_exc = exc
                    if res is None:
                        raise RuntimeError(f"Tinker sample failed after 3 attempts: {last_exc}")
                    seq = res.sequences[0]
                    tokens = list(getattr(seq, "tokens", []) or [])
                    stop_reason = str(getattr(seq, "stop_reason", "stop"))
                    parsed_msg, _ = renderer.parse_response(tokens)
                    thinking, text = sft._extract_tinker_thinking_and_text(parsed_msg)
                    pred = parse_hand_prediction(text)
                    if pred is None and thinking:
                        pred = parse_hand_prediction(thinking)
                    sc = score_prediction(deal, pred)
                    return {
                        "model": label,
                        "prompt_mode": prompt_mode,
                        "effort": effort,
                        "deal": deal,
                        "thinking": thinking,
                        "text": text,
                        "stop_reason": stop_reason,
                        "output_tokens": len(tokens),
                        "score": sc,
                    }

                with jsonl_path.open("a", encoding="utf-8") as handle:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                        futs = [pool.submit(_eval_one, d) for d in todo]
                        for fut in concurrent.futures.as_completed(futs):
                            rec = fut.result()
                            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            handle.flush()
                            records.append(rec)
            finally:
                if hasattr(svc, "close"):
                    try:
                        c = svc.close("success")
                        if hasattr(c, "result"):
                            c.result()
                    except Exception:
                        pass
        else:
            print(f"[{label}] {len(existing)} cached, 0 remaining", flush=True)

        records.sort(key=lambda r: r["deal"]["id"])
        summary = summarize_results(records)
        summary["elapsed_sec"] = round(time.time() - t0, 1)
        all_summaries[f"{label}_{prompt_mode}"] = summary
        ov = summary["overall"]
        st = summary["straights"]
        nm = summary["near_misses"]
        print(
            f"[{label}/{prompt_mode}] overall both={ov['both_ok']}/{ov['n']} ({ov['both_acc']*100:.1f}%) "
            f"cat={ov['category_ok']}/{ov['n']} | straights both={st.get('both_ok',0)}/{st.get('n',0)} "
            f"| near_miss FP_straight={nm.get('false_positive_straight',0)}/{nm.get('n',0)} "
            f"| avg_tok={ov['avg_tokens']} ({summary['elapsed_sec']}s)",
            flush=True,
        )

    summary_path = out_dir / f"summary_{prompt_mode}.json"
    summary_path.write_text(json.dumps(all_summaries, indent=2) + "\n", encoding="utf-8")
    return all_summaries


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Raw-card 7-card hand-reading benchmark on Tinker :free.")
    parser.add_argument("--suite", choices=["best_five_40", "stratified_100", "both"], default="both")
    parser.add_argument("--models", default="base,sft_v3,grpo_v3,grpo_v4")
    parser.add_argument("--prompt-mode", choices=["direct", "fixed_scan"], default="direct")
    parser.add_argument("--effort", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    deals: list[dict[str, Any]] = []
    if args.suite in ("best_five_40", "both"):
        deals.extend(load_best_five_40())
    if args.suite in ("stratified_100", "both"):
        deals.extend(build_stratified_100())

    specs: list[tuple[str, str | None]] = []
    for item in [m.strip() for m in args.models.split(",") if m.strip()]:
        if "=" in item:
            lbl, uri = item.split("=", 1)
            specs.append((lbl.strip(), None if uri.strip().lower() == "base" else uri.strip()))
        elif item in MODEL_SPECS:
            specs.append((item, MODEL_SPECS[item]["uri"]))
        else:
            raise ValueError(f"Unknown model spec: {item!r}")

    eval_models_on_tinker(
        deals,
        specs,
        prompt_mode=args.prompt_mode,
        effort=args.effort,
        max_tokens=args.max_tokens,
        concurrency=args.concurrency,
        out_dir=args.out_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
