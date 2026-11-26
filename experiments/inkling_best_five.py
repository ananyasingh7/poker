"""Local matched straight and near-miss experiment, run from the project root."""

import argparse
import gzip
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from evaluate_inkling_session002 import local_server
from inkling_fresh_diagnosis import ARMS, save
from inkling_hand_reading import OUT as HAND, REVISION, RUN as HAND_RUN, SESSION003
from inkling_overnight import RULES, canonical, interval, loss
from inkling_session003 import REFERENCES
from inkling_split_audit import boards
from inkling_transfer_audit import complete, decide

OUT = Path("results/21-inkling-best-five")
CACHE = Path("runs/inkling-best-five")
MODELS = {"step140": ARMS["step140"], "204002": HAND_RUN / "204002/final.gguf"}
RANKS = "23456789TJQKA"
WINDOWS = ["A2345"] + [RANKS[start : start + 5] for start in range(9)]
CATEGORIES = [
    "high card",
    "one pair",
    "two pair",
    "three of a kind",
    "straight",
    "flush",
    "full house",
    "four of a kind",
    "straight flush",
]
READ = "Choose your best five-card Texas hold'em hand from the seven shown. List the five exact cards in any order and name the category."


def best_five(cards):
    """Exact for the drill's seven distinct ranks with no possible flush."""
    by_rank = {card[0]: card for card in cards}
    if len(by_rank) != 7 or max(Counter(card[1] for card in cards).values()) >= 5:
        raise ValueError("Deal is outside the diagnostic")
    for window in reversed(WINDOWS):
        if set(window) <= by_rank.keys():
            return "straight", [by_rank[rank] for rank in window]
    return "high card", sorted(
        cards, key=lambda card: RANKS.index(card[0]), reverse=True
    )[:5]


def prepare():
    excluded = set()
    for path in (
        *REFERENCES,
        SESSION003 / "dev.jsonl.gz",
        SESSION003 / "train.jsonl.gz",
        REVISION / "train.jsonl.gz",
        HAND / "dev.jsonl.gz",
        HAND / "train.jsonl.gz",
    ):
        excluded.update(boards(path))
    rng = random.Random(215000)
    rows = []
    for board_id in range(20):
        window = WINDOWS[board_id % 10]
        while True:
            ranks = list(window) + rng.sample([r for r in RANKS if r not in window], 2)
            rng.shuffle(ranks)
            cards = [r + rng.choice("cdhs") for r in ranks]
            board, hole = cards[:5], cards[5:]
            key = tuple(sorted(board))
            if (
                key in excluded
                or max(Counter(c[1] for c in cards).values()) >= 5
                or max(Counter(c[1] for c in board).values()) > 3
            ):
                continue
            _, best = best_five(cards)
            if {c[0] for c in best} != set(window):
                continue
            index = rng.randrange(2)
            changed = hole.copy()
            changed[index] = (
                rng.choice([r for r in RANKS if r not in ranks]) + hole[index][1]
            )
            if best_five(board + changed)[0] == "high card":
                break
        excluded.add(key)
        pot = rng.randrange(200, 1500) / 10
        rate = rng.randrange(200, 660) / 10
        fair = pot * rate / (100 - rate)
        for hand in (hole, changed):
            category, best = best_five(board + hand)
            rows.append(
                dict(
                    group=board_id,
                    board=board,
                    hole=hand,
                    category=category,
                    best=best,
                    pot_bb=pot,
                    fold_percent=rate,
                    bets=[round(0.7 * fair, 2), round(1.3 * fair, 2)],
                )
            )
    rng.shuffle(rows)
    save("deals", rows, OUT)


def play(row):
    board, hole = row["board"], row["hole"]
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["cards", "category"],
        "properties": {
            "cards": {
                "type": "array",
                "minItems": 5,
                "maxItems": 5,
                "items": {"type": "string", "enum": board + hole},
            },
            "category": {"type": "string", "enum": CATEGORIES},
        },
    }
    choice = complete(
        {"system": READ, "view": {"board": board, "hole": hole}}, 1, schema, 128
    )
    if choice["finish_reason"] != "stop":
        raise ValueError("Incomplete best-five reply")
    read = json.loads(choice["message"]["content"])
    actions = []
    for bet in row["bets"]:
        view = dict(
            board=board,
            hole=hole,
            bet_bb=bet,
            pot_bb=row["pot_bb"],
            estimated_opponent_fold_percent=row["fold_percent"],
        )
        pair = {}
        for mode, obs in [
            ("direct", view),
            ("assisted", dict(**view, your_prior_hand_assessment=read)),
        ]:
            pair[mode] = decide({"kind": "combined", "system": RULES, "view": obs}, 1)[
                "answer"
            ]
            if pair[mode] not in ("bet", "check"):
                raise ValueError("Missing action")
        actions.append(pair)
    return {"read": read, "actions": actions}


def load(name):
    with gzip.open(OUT / f"{name}.jsonl.gz", "rt") as stream:
        return list(map(json.loads, stream))


def run(name, adapter, rows):
    folder = CACHE / name
    folder.mkdir(parents=True, exist_ok=True)
    journal = folder / "answers.jsonl"
    with adapter.open("rb") as reader:
        model_hash = hashlib.file_digest(reader, "sha256").hexdigest()
    identity = hashlib.sha256(
        (
            model_hash + canonical(rows) + READ + RULES + Path(__file__).read_text()
        ).encode()
    ).hexdigest()
    records = (
        list(map(json.loads, journal.read_text().splitlines()))
        if journal.exists()
        else []
    )
    if len(records) > len(rows) or any(
        r["id"] != identity or r["index"] != i for i, r in enumerate(records)
    ):
        raise ValueError("Journal differs from frozen replay")
    if len(records) < len(rows):
        with local_server(folder, adapter), journal.open("a") as stream:
            for i in range(len(records), len(rows)):
                entry = dict(id=identity, index=i, reply=play(rows[i]))
                stream.write(canonical(entry) + "\n")
                stream.flush()
                records.append(entry)
    save(
        name,
        [
            dict(**row, **entry["reply"])
            for row, entry in zip(rows, records, strict=True)
        ],
        OUT,
    )


def score(rows):
    grouped = defaultdict(lambda: defaultdict(list))
    counts = Counter()
    for row in rows:
        made = row["category"] == "straight"
        read = row["read"]
        exact = sorted(read["cards"]) == sorted(row["best"])
        counts[row["category"] + "_exact_five"] += exact
        counts[row["category"] + "_called_straight"] += read["category"] == "straight"
        counts[row["category"] + "_fully_correct"] += (
            exact and read["category"] == row["category"]
        )
        for index, (bet, pair) in enumerate(
            zip(row["bets"], row["actions"], strict=True)
        ):
            for mode, action in pair.items():
                counts[mode + "_missed_winners"] += made and action == "check"
                counts[mode + "_bad_bluffs"] += (
                    not made and index == 1 and action == "bet"
                )
                counts[mode + "_missed_good_bluffs"] += (
                    not made and index == 0 and action == "check"
                )
                grouped[row["group"]][mode].append(
                    loss(action, row["fold_percent"] / 100, made, row["pot_bb"], bet)
                )
    if len(grouped) != 20 or any(
        len(g[m]) != 4 for g in grouped.values() for m in ("direct", "assisted")
    ):
        raise ValueError("Incomplete matched boards")
    costs = {
        mode: mean(mean(g[mode]) for g in grouped.values())
        for mode in ("direct", "assisted")
    }
    savings = interval(
        [mean(g["direct"]) - mean(g["assisted"]) for g in grouped.values()]
    )
    return {
        "counts": dict(counts),
        "mean_loss_bb": costs,
        "paired_savings_bb": savings,
        "passes": savings["interval_95"][0] > 0
        and counts["straight_fully_correct"] >= 10
        and counts["high card_called_straight"] < 20,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "run", "rescore"])
    mode = parser.parse_args().mode
    if mode == "prepare":
        prepare()
    else:
        deals = load("deals")
        scores = {}
        for name, adapter in MODELS.items():
            if mode == "run":
                run(name, adapter, deals)
            answers = load(name)
            if [
                {key: r[key] for key in q} for q, r in zip(deals, answers, strict=True)
            ] != deals:
                raise ValueError("Mismatched question file")
            scores[name] = score(answers)
        (OUT / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
