"""ABOUTME: Builds offline river drill rows with made straights, missed draws and lower-pair losses.
ABOUTME: Labels come from a 7-card rule; deals reserved for evaluation are never emitted.

Run: python3 -B experiments/inkling_straights_drill.py --out PATH [--count-scale 1.0]
Output rows use the same {"messages": [...]} schema as prepare_inkling_tune.py expects.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

from inkling_overnight import RULES, best_action, canonical, payoff
from inkling_sleep_study import CARD_READ
from prepare_inkling_tune import deal_key, held_out_deal_keys

RANKS = "23456789TJQKA"
SUITS = "cdhs"
OPPONENT_HAND = "exactly one pair of the board's highest rank"
SEED = 1700001
HIGH_CARD, PAIR, TWO_PAIR, TRIPS, STRAIGHT = range(5)
# Deal counts at --count-scale 1.0: 1,200 deals, 2,400 rows (one pricing and one read per deal).
KIND_COUNTS = {"straight_no_match": 200, "straight_paired": 200, "pair_loss": 400, "draw_miss": 400}


class KickerTie(ValueError):
    """Hero and Seat 1 hold the same pair rank, so the result depends on kickers."""


def ranks_of(cards):
    return [RANKS.index(card[0]) + 2 for card in cards]


def straight_values(ranks):
    values = set(ranks)
    if 14 in values:
        values.add(1)
    return values


def has_straight(ranks):
    values = straight_values(ranks)
    return any(set(range(low, low + 5)) <= values for low in range(1, 11))


def category(cards):
    """Best 7-card category for a deal with no flush, full house or quads by construction."""
    if max(Counter(card[1] for card in cards).values()) >= 5:
        raise ValueError("Flushes are outside this drill")
    ranks = ranks_of(cards)
    shape = sorted(Counter(ranks).values(), reverse=True)
    if shape[0] >= 4 or (shape[0] == 3 and shape[1] >= 2):
        raise ValueError("Full houses and quads are outside this drill")
    if has_straight(ranks):
        return STRAIGHT
    if shape[0] == 3:
        return TRIPS
    if shape[0] == 2 and len(shape) > 1 and shape[1] == 2:
        return TWO_PAIR
    if shape[0] == 2:
        return PAIR
    return HIGH_CARD


def pair_rank(cards):
    return max(rank for rank, count in Counter(ranks_of(cards)).items() if count == 2)


def hero_beats_seat1(cards, high):
    """Seat 1 holds exactly one pair of the board's top rank `high`, so hero wins with a straight,
    trips, two pair, or a pair above `high`. A pair equal to `high` needs kickers and is refused."""
    found = category(cards)
    if found == HIGH_CARD:
        return False
    if found != PAIR:
        return True
    pair = pair_rank(cards)
    if pair == high:
        raise KickerTie("Top-pair ties need kickers")
    return pair > high


def has_straight_draw(cards, hole):
    """Four distinct ranks inside one five-rank window, with at least one hole card in it."""
    values = straight_values(ranks_of(cards))
    hole_values = straight_values(ranks_of(hole))
    return any(
        len(values & window) >= 4 and window & hole_values
        for window in (set(range(low, low + 5)) for low in range(1, 11))
    )


def sample_board(rng):
    """Unpaired five-rank board with a top rank of 7 to A, no straight, and at most two per suit."""
    while True:
        high = rng.randint(7, 14)
        ranks = sorted([high, *rng.sample(range(2, high), 4)], reverse=True)
        if has_straight(ranks):
            continue
        pool = rng.sample(SUITS, 4)
        suits = pool + [rng.choice(pool)]
        rng.shuffle(suits)
        return [RANKS[rank - 2] + suit for rank, suit in zip(ranks, suits)], high


def accepts(kind, board, hole, high):
    matches = sum(rank in set(ranks_of(board)) for rank in ranks_of(hole))
    cards = board + hole
    if kind == "straight_no_match":
        return matches == 0 and category(cards) == STRAIGHT
    if kind == "straight_paired":
        return matches >= 1 and category(cards) == STRAIGHT
    if kind == "pair_loss":
        return matches == 1 and category(cards) == PAIR and pair_rank(cards) < high
    if kind == "draw_miss":
        return matches == 0 and category(cards) == HIGH_CARD and has_straight_draw(cards, hole)
    raise ValueError(f"Unknown kind {kind}")


def sample_deal(rng, kind):
    """Return (board, hole, high) for one accepted deal of this kind."""
    while True:
        board, high = sample_board(rng)
        pool = [rank + suit for rank in RANKS for suit in SUITS if rank + suit not in board]
        hole = rng.sample(pool, 2)
        if accepts(kind, board, hole, high):
            return board, hole, high


def message_row(system, view, answer):
    return {"messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": canonical(view)},
        {"role": "assistant", "content": canonical(answer)},
    ]}


def deal_rows(rng, board, hole, win):
    """One pricing row (cards_only format, no answer in the prompt) and one hand-read row."""
    while True:
        pot = rng.randint(120, 1800) / 10
        bet = round(pot * rng.uniform(0.3, 1.0), 1)
        percent = rng.randint(50, 950) / 10
        gap = payoff("bet", percent / 100, win, pot, bet) - payoff("check", percent / 100, win, pot, bet)
        if abs(gap) > 1e-9:
            break
    view = {"board": board, "hole": hole, "pot_bb": pot, "bet_bb": bet,
            "estimated_opponent_fold_percent": percent}
    target = best_action(percent / 100, win, pot, bet)
    read = {"board": board, "hole": hole, "opponent_hand": OPPONENT_HAND}
    return [
        message_row(RULES, view, {"action": target}),
        message_row(CARD_READ, read, {"action": "win" if win else "lose"}),
    ]


def generate(counts, seed=SEED, reserved=frozenset()):
    rng = random.Random(seed)
    seen, rows, stats = set(), [], Counter()
    for kind, count in counts.items():
        made = 0
        while made < count:
            board, hole, high = sample_deal(rng, kind)
            key = deal_key({"board": board, "hole": hole})
            if key in reserved:
                stats["excluded_reserved_deal"] += 1
                continue
            if key in seen:
                stats["duplicate_deal"] += 1
                continue
            seen.add(key)
            made += 1
            win = hero_beats_seat1(board + hole, high)
            rows.extend(deal_rows(rng, board, hole, win))
            stats[f"{kind}/{'win' if win else 'lose'}"] += 1
    rng.shuffle(rows)
    return rows, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    counts = {kind: max(1, round(count * args.count_scale)) for kind, count in KIND_COUNTS.items()}
    rows, stats = generate(counts, args.seed, reserved=held_out_deal_keys())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(canonical(row) + "\n" for row in rows))
    print(json.dumps({"rows": len(rows), "deals": sum(counts.values()), "stats": dict(sorted(stats.items()))},
                     indent=2))


if __name__ == "__main__":
    main()
