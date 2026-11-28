# ABOUTME: Independently verifies the offline straights drill JSONL with a fresh 7-card evaluator.
# ABOUTME: Reads only local files, makes no API or Tinker calls, and prints one JSON report.
"""Usage: python3 -I verify_straights_drill.py DRILL.jsonl REPO_ROOT"""

from collections import Counter
from itertools import combinations
import gzip
import json
from pathlib import Path
import sys

RANKS = "23456789TJQKA"
CATEGORY_NAMES = [
    "high_card", "pair", "two_pair", "trips", "straight", "flush",
    "full_house", "quads", "straight_flush",
]
STEP140_TRAIN = "results/14-inkling-finetuning/train.jsonl.gz"
HELD_OUT_SOURCES = {
    "phase0_best_five": ("results/21-inkling-best-five/deals.jsonl.gz", None),
    "phase0_session004_hand": ("results/20-inkling-hand-reading/dev.jsonl.gz", "hand"),
    "release_challenge_288": ("results/15-inkling-audit/size-challenge.jsonl.gz", None),
}
# Informational only: not part of the requested held-out set.
EXTRA_OVERLAP_SOURCES = {
    "session004_dev_combined": ("results/20-inkling-hand-reading/dev.jsonl.gz", "combined"),
}
# Ledger values quoted in docs/step140-straights-data-audit.md section 5 (Session 001 billing).
LEDGER_TRAINING_TOKENS = 1230597
LEDGER_BILLING_USD = 0.9229


def parse_card(card):
    return RANKS.index(card[0]) + 2, card[1]


def score_five(cards):
    """Return (category, tiebreak key) for exactly five cards using standard poker rules."""
    parsed = [parse_card(card) for card in cards]
    ranks = [rank for rank, _ in parsed]
    counts = Counter(ranks)
    groups = sorted(counts.items(), key=lambda item: (item[1], item[0]), reverse=True)
    distinct = sorted(counts, reverse=True)
    straight_top = 0
    if len(distinct) == 5:
        if distinct[0] - distinct[4] == 4:
            straight_top = distinct[0]
        elif distinct == [14, 5, 4, 3, 2]:
            straight_top = 5
    flush = len({suit for _, suit in parsed}) == 1
    shape = [count for _, count in groups]
    if straight_top and flush:
        category = 8
    elif shape == [4, 1]:
        category = 7
    elif shape == [3, 2]:
        category = 6
    elif flush:
        category = 5
    elif straight_top:
        category = 4
    elif shape == [3, 1, 1]:
        category = 3
    elif shape == [2, 2, 1]:
        category = 2
    elif shape == [2, 1, 1, 1]:
        category = 1
    else:
        category = 0
    return category, (straight_top, [rank for rank, _ in groups])


def best_category(seven_cards):
    """Best 5-of-7 category, checked over all 21 subsets."""
    subsets = [list(combo) for combo in combinations(seven_cards, 5)]
    if len(subsets) != 21:
        raise ValueError("Expected 21 five-card subsets")
    return max(score_five(subset) for subset in subsets)[0]


def hero_wins_against_top_pair(seven_cards, board_cards):
    """Seat 1 holds exactly one pair of the board's top rank H. Return (win, category)."""
    category = best_category(seven_cards)
    top_board = max(parse_card(card)[0] for card in board_cards)
    if category == 0:
        return False, category
    if category == 1:
        pair_rank = next(rank for rank, count in Counter(parse_card(c)[0] for c in seven_cards).items() if count == 2)
        if pair_rank == top_board:
            raise ValueError("Pair ties the top board rank; kickers would decide it")
        return pair_rank > top_board, category
    return True, category


def straight_draw(seven_cards, hole_cards):
    """Four distinct ranks in one five-rank window, with at least one hole card in that window."""
    ranks = {parse_card(card)[0] for card in seven_cards}
    if 14 in ranks:
        ranks = ranks | {1}
    hole_ranks = {parse_card(card)[0] for card in hole_cards}
    if 14 in hole_ranks:
        hole_ranks = hole_ranks | {1}
    for low in range(1, 11):
        window = set(range(low, low + 5))
        if len(ranks & window) >= 4 and window & hole_ranks:
            return True
    return False


def bet_is_best(fold_probability, pot, bet, wins):
    """Bet iff EV(bet) > 0 with EV = f*P + (1-f)*(win ? P+B : -B), relative to checking."""
    ev = fold_probability * pot + (1 - fold_probability) * ((pot + bet) if wins else -bet)
    if abs(ev) < 1e-9:
        raise ValueError("Tie in bet/check EV")
    return "bet" if ev > 0 else "check"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def read_jsonl_gz(path, kind=None):
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if kind is not None and row.get("kind") != kind:
                continue
            rows.append(row)
    return rows


def view_of(row):
    return row if "board" in row else json.loads(row["messages"][1]["content"])


def deal_key(view):
    return frozenset(view["board"] + view["hole"])


def unpaired_top_rank_feasibility():
    """Which top ranks admit an unpaired, straight-free five-rank board with no flush needed."""
    feasible = []
    for top in range(2, 15):
        found = False
        for others in combinations(range(2, top), 4):
            ranks = sorted(set(others) | {top}, reverse=True)
            if len(ranks) != 5:
                continue
            distinct = set(ranks)
            if 14 in distinct:
                distinct = distinct | {1}
            if any(set(range(low, low + 5)) <= distinct for low in range(1, 11)):
                continue
            found = True
            break
        if found:
            feasible.append(RANKS[top - 2])
    return feasible


def main():
    drill_path = Path(sys.argv[1])
    root = Path(sys.argv[2])
    lines = drill_path.read_text().splitlines()
    rows = [json.loads(line) for line in lines]

    # Expected system strings come from the Step 140 training file, not from the generator.
    train_rows = read_jsonl_gz(root / STEP140_TRAIN)
    step140_systems = {}
    step140_user_keys = {}
    step140_number_types = Counter()
    step140_deals = set()
    for row in train_rows:
        system = row["messages"][0]["content"]
        view = json.loads(row["messages"][1]["content"])
        if "opponent_hand" in view:
            kind = "hand_read"
        elif "your_hand" in view:
            kind = "table"
        elif "if_called" in view:
            kind = "plain"
        else:
            kind = "cards_only"
        step140_systems.setdefault(kind, set()).add(system)
        step140_user_keys.setdefault(kind, Counter())[tuple(sorted(view))] += 1
        if kind in ("cards_only", "table"):
            step140_number_types[("pot_bb", type(view["pot_bb"]).__name__)] += 1
            step140_deals.add(deal_key(view))

    allowed_systems = {system for kind in ("cards_only", "hand_read") for system in step140_systems[kind]}
    allowed_systems |= step140_systems.get("table", set())

    # Held-out deal sets, loaded independently of the generator's helper.
    held_out = {}
    for name, (relative, kind) in HELD_OUT_SOURCES.items():
        held_out[name] = {deal_key(view_of(row)) for row in read_jsonl_gz(root / relative, kind)
                          if "board" in row or "messages" in row}
    extra = {name: {deal_key(view_of(row)) for row in read_jsonl_gz(root / relative, kind)}
             for name, (relative, kind) in EXTRA_OVERLAP_SOURCES.items()}
    held_out_counts = {name: len(keys) for name, keys in held_out.items()}
    all_held_out = set().union(*held_out.values())

    # Group rows into deals.
    deals = {}
    schema_failures = Counter()
    kinds_seen = Counter()
    number_types = Counter()
    for raw_line, row in zip(lines, rows):
        if set(row) != {"messages"}:
            schema_failures["extra_or_missing_top_level_keys"] += 1
        messages = row["messages"]
        if [message["role"] for message in messages] != ["system", "user", "assistant"]:
            schema_failures["bad_roles"] += 1
            continue
        if messages[0]["content"] not in allowed_systems:
            schema_failures["system_prompt_not_in_step140"] += 1
        if canonical(row) != raw_line:
            schema_failures["not_canonical_json_line"] += 1
        view = json.loads(messages[1]["content"])
        answer = json.loads(messages[2]["content"])
        if canonical(view) != messages[1]["content"] or canonical(answer) != messages[2]["content"]:
            schema_failures["not_canonical_message_json"] += 1
        if "opponent_hand" in view:
            kind = "hand_read"
            if set(view) != {"board", "hole", "opponent_hand"}:
                schema_failures["hand_read_user_keys"] += 1
            if set(answer) != {"action"} or answer["action"] not in ("win", "lose"):
                schema_failures["hand_read_answer"] += 1
            if view["opponent_hand"] != "exactly one pair of the board's highest rank":
                schema_failures["hand_read_opponent_text"] += 1
        else:
            kind = "cards_only"
            if set(view) != {"bet_bb", "board", "estimated_opponent_fold_percent", "hole", "pot_bb"}:
                schema_failures["cards_only_user_keys"] += 1
            if set(answer) != {"action"} or answer["action"] not in ("bet", "check"):
                schema_failures["cards_only_answer"] += 1
            number_types[("pot_bb", type(view["pot_bb"]).__name__)] += 1
            if type(view["pot_bb"]) is not int:
                schema_failures["pot_bb_not_integer"] += 1
            number_types[("bet_bb", type(view["bet_bb"]).__name__)] += 1
        kinds_seen[kind] += 1
        key = deal_key(view)
        if len(key) != 7:
            schema_failures["deal_not_seven_distinct_cards"] += 1
        deals.setdefault(key, {})
        if kind in deals[key]:
            schema_failures["duplicate_kind_for_deal"] += 1
        deals[key][kind] = (view, answer)

    # Recompute category, label and action from the cards alone.
    category_counts = Counter()
    draw_counts = Counter()
    label_mismatches = Counter()
    top_rank_counts = Counter()
    match_counts = Counter()
    win_counts = Counter()
    action_counts = Counter()
    paired_straights = Counter()
    deal_rows_incomplete = 0
    for key, pair in deals.items():
        if set(pair) != {"cards_only", "hand_read"}:
            deal_rows_incomplete += 1
            continue
        hand_view, hand_answer = pair["hand_read"]
        price_view, price_answer = pair["cards_only"]
        if set(hand_view["board"]) != set(price_view["board"]) or set(hand_view["hole"]) != set(price_view["hole"]):
            label_mismatches["pair_views_disagree_on_cards"] += 1
        board, hole = hand_view["board"], hand_view["hole"]
        seven = board + hole
        if len(set(seven)) != 7:
            label_mismatches["duplicate_card"] += 1
        top_rank = max(parse_card(card)[0] for card in board)
        top_rank_counts[RANKS[top_rank - 2]] += 1
        matches = sum(parse_card(card)[0] in {parse_card(b)[0] for b in board} for card in hole)
        match_counts[matches] += 1
        wins, category = hero_wins_against_top_pair(seven, board)
        category_name = CATEGORY_NAMES[category]
        category_counts[category_name] += 1
        if category_name == "high_card" and straight_draw(seven, hole):
            draw_counts["high_card_with_straight_draw"] += 1
        if category_name == "straight":
            paired_straights["hole_board_match_0" if matches == 0 else "hole_board_match_ge1"] += 1
        expected_hand_label = "win" if wins else "lose"
        if hand_answer["action"] != expected_hand_label:
            label_mismatches["hand_read_label"] += 1
        win_counts[(category_name, expected_hand_label)] += 1
        expected_action = bet_is_best(price_view["estimated_opponent_fold_percent"] / 100,
                                      price_view["pot_bb"], price_view["bet_bb"], wins)
        if price_answer["action"] != expected_action:
            label_mismatches["pricing_action"] += 1
        action_counts[(expected_hand_label, price_answer["action"])] += 1

    unique_top = len(top_rank_counts)
    report = {
        "rows": len(rows),
        "deals_grouped": len(deals),
        "deals_with_both_rows": len(deals) - deal_rows_incomplete,
        "row_kinds": dict(kinds_seen),
        "category_counts": dict(category_counts),
        "straight_draw_misses": draw_counts["high_card_with_straight_draw"],
        "straight_hole_board_matches": dict(paired_straights),
        "hole_board_match_counts": dict(sorted(match_counts.items())),
        "hand_read_category_label_counts": {f"{c}/{l}": n for (c, l), n in sorted(win_counts.items())},
        "pricing_action_by_hand_result": {f"{w}/{a}": n for (w, a), n in sorted(action_counts.items())},
        "label_mismatches_vs_independent_evaluator": dict(label_mismatches),
        "top_board_rank_counts": dict(sorted(top_rank_counts.items(), key=lambda item: RANKS.index(item[0]))),
        "distinct_top_board_ranks": unique_top,
        "top_board_ranks_feasible_for_unpaired_straight_free_board": unpaired_top_rank_feasibility(),
        "schema_failures": dict(schema_failures),
        "step140_system_prompt_count": {k: len(v) for k, v in step140_systems.items()},
        "step140_number_types": {f"{k[0]}:{k[1]}": n for k, n in step140_number_types.items()},
        "generated_number_types": {f"{k[0]}:{k[1]}": n for k, n in number_types.items()},
        "held_out_deal_counts": held_out_counts,
        "held_out_union": len(all_held_out),
        "overlap_with_held_out_union": len(set(deals) & all_held_out),
        "overlap_with_each_held_out_set": {name: len(set(deals) & keys) for name, keys in held_out.items()},
        "informational_overlap": {
            "session004_dev_combined_deals": len(extra["session004_dev_combined"]),
            "with_generated": len(set(deals) & extra["session004_dev_combined"]),
            "step140_train_deals": len(step140_deals),
            "with_generated_step140_train": len(set(deals) & step140_deals),
        },
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
