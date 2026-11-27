"""Verified-hand diagnostic, targeted training and independent development comparison."""

import argparse
import gzip
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from inkling_best_five import load as prior_deals
from inkling_fresh_diagnosis import ARMS, evaluate, save
from inkling_hand_reading import OUT as HAND, REVISION, SESSION003
from inkling_overnight import best_action, canonical, interval, loss, payoff
from inkling_session002 import CARD_READ, PARENT, record
from inkling_session003 import REFERENCES, group_rows
from inkling_split_audit import views
from prepare_inkling_tune import hand_wins

OUT = Path("results/22-inkling-session-005")
RUN = Path("runs/inkling-tuning/005-verified")
SEEDS = (225001, 225002, 225003)
MODES = ("step140", "always_bet", "always_check", "price_only")


def read(name):
    with gzip.open(OUT / f"{name}.jsonl.gz", "rt") as stream:
        return list(map(json.loads, stream))


def report(name, data):
    (OUT / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")


def view(row):
    return json.loads(row["messages"][1]["content"])


def prepare():
    used = set()
    rates = {26.4, 41.2, 53.1, 62.4, 17, 21, 27, 30, 32, 37, 44, 49, 54, 59, 67}
    for path in (
        *REFERENCES,
        SESSION003 / "train.jsonl.gz",
        SESSION003 / "dev.jsonl.gz",
        REVISION / "train.jsonl.gz",
        HAND / "train.jsonl.gz",
        HAND / "dev.jsonl.gz",
    ):
        for obs in views(path):
            if "board" in obs:
                used.add(tuple(sorted(obs["board"])))
            rates.add(
                obs.get("fold_percent", obs.get("estimated_opponent_fold_percent"))
            )
    for row in prior_deals("deals"):
        used.add(tuple(sorted(row["board"])))
        rates.add(row["fold_percent"])
    rng = random.Random(225000)
    prices = rng.sample(
        [n / 100 for n in range(1200, 7401) if n / 100 not in rates], 224
    )
    for name, start, end in [
        ("diagnostic", 0, 32),
        ("dev", 32, 64),
        ("source", 64, 224),
    ]:
        rows = [
            r
            for group in range(start, end)
            for r in group_rows(rng, group, prices[group], used)
            if name == "source" or r["kind"] == "combined"
        ]
        rng.shuffle(rows)
        save(name, rows, OUT)


def verified(rows):
    result = []
    for row in rows:
        obs = view(row)
        obs["verified_showdown_result"] = (
            "You win against the specified opponent if called."
            if hand_wins(obs)
            else "You lose against the specified opponent if called."
        )
        result.append(
            dict(
                row,
                messages=[
                    row["messages"][0],
                    {"role": "user", "content": canonical(obs)},
                ],
            )
        )
    return result


def measure(questions, answers=None, rule=None):
    if answers is not None and len(questions) != len(answers):
        raise ValueError("Incomplete answers")
    grouped = defaultdict(list)
    errors = Counter()
    for i, row in enumerate(questions):
        obs = view(row)
        wins = hand_wins(obs)
        odds = obs["estimated_opponent_fold_percent"] / 100
        pot, bet = obs["pot_bb"], obs["bet_bb"]
        if answers is not None:
            response = answers[i]
            if any(response[k] != v for k, v in row.items()):
                raise ValueError("Mismatched questions")
            action = response["answer"]
        elif rule == "price_only":
            action = best_action(odds, False, pot, bet)
        elif rule in ("always_bet", "always_check"):
            action = rule.split("_")[1]
        else:
            raise ValueError("Missing reference policy")
        if action not in ("bet", "check") or row["target"] != best_action(
            odds, wins, pot, bet
        ):
            raise ValueError("Invalid answer or label")
        grouped[row["group"]].append(loss(action, odds, wins, pot, bet))
        if row["target"] != action:
            errors[
                "missed_winner"
                if wins
                else "bad_bluff"
                if action == "bet"
                else "missed_bluff"
            ] += 1
    if len(grouped) != 32 or any(len(v) != 4 for v in grouped.values()):
        raise ValueError("Incomplete groups")
    costs = {k: mean(v) for k, v in grouped.items()}
    return {"loss": mean(costs.values()), "per_board": costs, "errors": dict(errors)}


def savings(before, after):
    a, b = before["per_board"], after["per_board"]
    if a.keys() != b.keys():
        raise ValueError("Unmatched boards")
    return interval([a[key] - b[key] for key in sorted(a)])


def answers(name, rows, adapter=None):
    return evaluate(name, adapter, rows, RUN, OUT) if adapter else read(name)


def diagnose(live):
    rows = read("diagnostic")
    adapter = ARMS["step140"] if live else None
    result = {}
    for name, questions in [("direct", rows), ("verified", verified(rows))]:
        result[name] = measure(
            questions, answers("diagnostic-" + name, questions, adapter)
        )
    change = savings(result["direct"], result["verified"])
    branch = "hand" if change["interval_95"][0] > 0 else "pricing"
    if branch == "pricing" and result["verified"]["loss"] == 0:
        raise ValueError("No residual pricing loss to target")
    report("diagnosis", dict(**result, savings=change, branch=branch))
    return branch


def category(obs):
    cards = obs["board"] + obs["hole"]
    ranks = Counter("23456789TJQKA".index(c[0]) + 2 for c in cards)
    values = set(ranks)
    if 14 in values:
        values.add(1)

    def straight(sequence):
        return any(set(range(n, n + 5)) <= sequence for n in range(1, 11))

    for suit in "cdhs":
        suited = {("23456789TJQKA".index(c[0]) + 2) for c in cards if c[1] == suit}
        if len(suited) >= 5:
            if 14 in suited:
                suited.add(1)
            return "straight flush" if straight(suited) else "flush"
    if straight(values):
        return "straight"
    if max(ranks.values()) == 3:
        return "three of a kind"
    pairs = sum(n == 2 for n in ranks.values())
    return ("high card", "one pair", "two pair")[pairs]


def training(branch):
    rows = []
    for row in read("source"):
        messages = row["messages"]
        obs = view(row)
        targets = []
        if row["kind"] == "combined":
            targets.append((messages, {"action": row["target"]}))
        elif branch == "hand" and row["kind"] == "hand":
            targets.append((messages, {"action": row["target"]}))
            targets.append(
                (
                    [
                        {
                            "role": "system",
                            "content": "Identify the best five-card hand category from your seven cards. Return JSON with category.",
                        },
                        messages[1],
                    ],
                    {"category": category(obs)},
                )
            )
        elif branch == "pricing" and row["kind"] == "price":
            params = (
                obs["fold_percent"] / 100,
                obs["if_called"] == "you win",
                obs["pot_bb"],
                obs["bet_bb"],
            )
            delta = round(payoff("bet", *params) - payoff("check", *params), 2)
            targets.append(
                (
                    [
                        {
                            "role": "system",
                            "content": "Compute the expected extra big blinds from betting instead of checking. Return JSON with advantage_bb rounded to two decimals and the better action.",
                        },
                        messages[1],
                    ],
                    {"advantage_bb": delta, "action": row["target"]},
                )
            )
        for prompt, target in targets:
            rows.append(
                {
                    "messages": prompt
                    + [{"role": "assistant", "content": canonical(target)}]
                }
            )
    if len(rows) != 1280:
        raise ValueError("Unexpected dataset size")
    random.Random(225005).shuffle(rows)
    save("train", rows, OUT)
    digest = hashlib.sha256(
        gzip.decompress((OUT / "train.jsonl.gz").read_bytes())
    ).hexdigest()
    report(
        "manifest",
        {
            "parent": PARENT,
            "branch": branch,
            "shuffle_seeds": SEEDS,
            "train_examples": len(rows),
            "train_sha256": digest,
        },
    )


def compare(live, wait):
    from evaluate_inkling_session002 import export, final_checkpoint

    rows = read("dev")
    refs = {rule: measure(rows, rule=rule) for rule in MODES[1:]}
    refs["step140"] = measure(rows, read("step140"))
    scores = {}
    for seed in SEEDS:
        path = RUN / str(seed)
        adapter = export(path, final_checkpoint(path, wait)) if live else None
        result = measure(rows, answers(str(seed), rows, adapter))
        result["savings"] = {name: savings(ref, result) for name, ref in refs.items()}
        scores[seed] = result
    rep = sorted(SEEDS, key=lambda s: (scores[s]["loss"], s))[1]
    passed = all(v["interval_95"][0] > 0 for v in scores[rep]["savings"].values())
    report(
        "results",
        {
            "references": refs,
            "copies": scores,
            "representative": rep,
            "advance": passed,
        },
    )


def read_control(live):
    """Explain the selected copy's behavior after the betting comparison is locked."""
    selection = json.loads((OUT / "results.json").read_text())
    seed = str(selection["representative"])
    questions = {}
    for row in read("dev"):
        obs = view(row)
        key = row["group"], tuple(obs["hole"])
        hand = {
            "hole": obs["hole"],
            "board": obs["board"],
            "opponent_hand": "exactly one pair of the board's highest rank",
        }
        questions[key] = record(
            row["group"], "hand", hand, CARD_READ, "win" if hand_wins(obs) else "lose"
        )
    rows = [questions[key] for key in sorted(questions)]
    if len(rows) != 64:
        raise ValueError("Incomplete card control")
    counts = {}
    for name, adapter in [
        ("step140", ARMS["step140"]),
        (seed, RUN / seed / "final.gguf"),
    ]:
        outputs = answers(name + "-cards", rows, adapter if live else None)
        for row, output in zip(rows, outputs, strict=True):
            if any(output[k] != v for k, v in row.items()) or output["answer"] not in (
                "win",
                "lose",
            ):
                raise ValueError("Invalid card control")
        counts[name] = {
            target: sum(
                r["answer"] == target and r["target"] == target for r in outputs
            )
            for target in ("win", "lose")
        }
    report("card-control", counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=[
            "prepare",
            "diagnose",
            "baseline",
            "train",
            "score",
            "rescore",
            "cards",
        ],
    )
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare()
    elif args.mode == "diagnose":
        training(diagnose(True))
    elif args.mode == "baseline":
        rows = read("dev")
        measure(rows, answers("step140", rows, ARMS["step140"]))
    elif args.mode == "train":
        from train_inkling_session002 import main as render
        from train_inkling_free import train

        training(diagnose(False))
        render(False, out=OUT, run=RUN, seeds=SEEDS, session="005", price_per_million=0)
        train(OUT, RUN, OUT, "005", seeds=SEEDS, external_final_only=True)
    elif args.mode == "cards":
        read_control(True)
    else:
        if args.mode == "rescore":
            diagnose(False)
        compare(args.mode == "score", args.wait)
        if args.mode == "rescore" and (OUT / "card-control.json").exists():
            read_control(False)
