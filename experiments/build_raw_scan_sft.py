#!/usr/bin/env python3
# ABOUTME: Synthetic adversarial 7-card hand-reading SFT dataset builder using the fixed-order A..2..A scan CoT.
# ABOUTME: Enforces zero overlap with held-out boards and renders native tml_v0 <think> tokens for train_inkling_cot_free.py.
"""Build tokenized fixed-order scan CoT datasets for raw-card 7-card hand reading.

Each example trains Inkling-2-Mini to execute a deterministic 5-line micro-algorithm
inside native ``<|content_thinking|>`` (``effort=0.2``):
1. ``unpack:`` split BPE-fused broadway tokens (``Td -> T d``) into clean rank/suit tokens
2. ``suits:`` 4-suit tally + flush / straight-flush check
3. ``ranks:`` fixed-order ``A K Q J T 9 8 7 6 5 4 3 2 A`` presence + consecutive streak scan
4. ``groups:`` quads / trips / pairs + straight summary
5. ``hand:`` precedence resolution -> exact category and optimal 5 cards

By default, 70% of examples use ``DIRECT_SYSTEM_PROMPT`` (teaching the model to run the
scan automatically without special prompting) and 30% use ``FIXED_SCAN_SYSTEM_PROMPT``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

import canonical_schema as cs  # noqa: E402
import raw_hand_reading as rhr  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_BUCKET_WEIGHTS: dict[str, float] = {
    "straight_no_pair": 0.13,
    "straight_with_pair": 0.13,
    "wheel_straight": 0.07,
    "board_plays_straight": 0.05,
    "near_miss_1gap": 0.13,
    "broken_wheel": 0.05,
    "flush_pure": 0.07,
    "flush_over_straight": 0.06,
    "four_flush_miss": 0.05,
    "full_house": 0.06,
    "quads": 0.02,
    "straight_flush": 0.02,
    "board_plays_other": 0.04,
    "two_pair": 0.04,
    "trips": 0.06,
    "pair_kicker": 0.02,
}


def collect_held_out_exclusions() -> tuple[set[tuple[str, ...]], set[tuple[tuple[str, ...], tuple[str, ...]]]]:
    """Collect all held-out boards and deals that must NEVER enter training."""
    boards: set[tuple[str, ...]] = set()
    deals: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()

    for row in rhr.load_best_five_40() + rhr.build_stratified_100():
        boards.add(tuple(sorted(row["board"])))
        deals.add((tuple(sorted(row["hole"])), tuple(sorted(row["board"]))))

    # Also exclude historical held-out diagnostic boards if present.
    extra_paths = [
        REPO_ROOT / "results/20-inkling-hand-reading/dev.jsonl.gz",
        REPO_ROOT / "results/22-inkling-session-005/dev.jsonl.gz",
        REPO_ROOT / "results/22-inkling-session-005/diagnosis-deals.jsonl.gz",
    ]
    for p in extra_paths:
        if not p.is_file():
            continue
        opener = gzip.open if p.suffix == ".gz" else open
        with opener(p, "rt", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except Exception:
                    continue
                raw_board = item.get("board")
                if isinstance(raw_board, list) and len(raw_board) == 5:
                    try:
                        b = tuple(sorted(cs.normalize_card(c) for c in raw_board))
                        boards.add(b)
                    except Exception:
                        pass
    return boards, deals


def _make_counterfactual_near_miss(
    hole: Sequence[str],
    board: Sequence[str],
    rng: random.Random,
) -> list[str] | None:
    """Try swapping one hole card on a straight deal to create a 1-card-swapped non-straight."""
    deck = [cs.card_from_int(i) for i in range(52)]
    used = set(hole) | set(board)
    pool = [c for c in deck if c not in used]
    rng.shuffle(pool)
    idx = rng.randrange(2)
    for repl in pool[:25]:
        cand_hole = list(hole)
        cand_hole[idx] = repl
        bf = cs.best_five(cand_hole, board)
        if bf is not None and bf["category"] in ("high_card", "pair"):
            return cand_hole
    return None


def generate_training_records(
    count: int,
    *,
    seed: int = 20261211,
    direct_prompt_ratio: float = 0.70,
    counterfactual_pair_ratio: float = 0.25,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate stratified + counterfactual raw-card training examples with zero held-out overlap."""
    excluded_boards, excluded_deals = collect_held_out_exclusions()
    rng = random.Random(seed)

    # Reserve a fraction for exact 1-card-swap counterfactual pairs (straight + near-miss on same board).
    cf_pairs = int(round((count * counterfactual_pair_ratio) / 2.0))
    base_count = max(0, count - 2 * cf_pairs)

    quotas: dict[str, int] = {}
    assigned = 0
    keys = list(DEFAULT_BUCKET_WEIGHTS.keys())
    for k in keys[:-1]:
        q = int(round(base_count * DEFAULT_BUCKET_WEIGHTS[k]))
        quotas[k] = q
        assigned += q
    quotas[keys[-1]] = max(0, base_count - assigned)

    base_deals = rhr.generate_stratified_deals(
        quotas,
        seed=seed,
        suite="raw_scan_train",
        excluded_boards=excluded_boards,
        excluded_deals=excluded_deals,
    )

    seen_deals = set(excluded_deals)
    for d in base_deals:
        seen_deals.add((tuple(sorted(d["hole"])), tuple(sorted(d["board"]))))

    # Generate matched counterfactual pairs (straight + 1-card-swapped non-straight on same board).
    cf_straights = rhr.generate_stratified_deals(
        {
            "straight_no_pair": max(1, cf_pairs // 2),
            "straight_with_pair": max(0, cf_pairs - cf_pairs // 2 - cf_pairs // 5),
            "wheel_straight": cf_pairs // 5,
        },
        seed=seed + 101,
        suite="raw_scan_cf",
        excluded_boards=excluded_boards,
        excluded_deals=seen_deals,
    )
    cf_deals: list[dict[str, Any]] = []
    for d in cf_straights:
        if len(cf_deals) >= 2 * cf_pairs:
            break
        alt_hole = _make_counterfactual_near_miss(d["hole"], d["board"], rng)
        if alt_hole is None:
            continue
        dkey_alt = (tuple(sorted(alt_hole)), tuple(sorted(d["board"])))
        if dkey_alt in seen_deals:
            continue
        bf_alt = cs.best_five(alt_hole, d["board"])
        if bf_alt is None:
            continue
        seen_deals.add(dkey_alt)
        d["bucket"] = f"cf_{d['bucket']}"
        cf_deals.append(d)
        cf_deals.append(
            {
                "id": f"{d['id']}_neg",
                "suite": "raw_scan_cf",
                "bucket": f"cf_neg_{bf_alt['category']}",
                "hole": alt_hole,
                "board": list(d["board"]),
                "category": bf_alt["category"],
                "best_cards": bf_alt["cards"],
                "description": bf_alt["description"],
                "is_wheel": bf_alt["is_wheel"],
                "board_plays": bf_alt["board_plays"],
            }
        )

    all_deals = base_deals + cf_deals
    rng.shuffle(all_deals)

    # Hard verification: zero board overlap with held-out suites.
    train_boards = {tuple(sorted(d["board"])) for d in all_deals}
    overlap = train_boards & excluded_boards
    if overlap:
        raise RuntimeError(f"DATA LEAKAGE DETECTED: {len(overlap)} overlapping boards!")

    records: list[dict[str, Any]] = []
    bucket_counts: Counter[str] = Counter()
    cat_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()

    for deal in all_deals:
        # Randomize presentation order of hole and board cards to prevent positional shortcuts.
        hole_disp = list(deal["hole"])
        board_disp = list(deal["board"])
        rng.shuffle(hole_disp)
        rng.shuffle(board_disp)

        thinking, answer = rhr.build_fixed_scan_trace(hole_disp, board_disp)
        use_direct = rng.random() < direct_prompt_ratio
        prompt_mode = "direct" if use_direct else "fixed_scan"
        sys_prompt = rhr.DIRECT_SYSTEM_PROMPT if use_direct else rhr.FIXED_SCAN_SYSTEM_PROMPT
        user_text = rhr.format_user_prompt(hole_disp, board_disp)
        answer_text = json.dumps(answer, separators=(", ", ": "))

        bucket_counts[deal["bucket"]] += 1
        cat_counts[answer["category"]] += 1
        mode_counts[prompt_mode] += 1

        records.append(
            {
                "id": deal["id"],
                "bucket": deal["bucket"],
                "prompt_mode": prompt_mode,
                "category": answer["category"],
                "hole": hole_disp,
                "board": board_disp,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_text},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": thinking},
                            {"type": "text", "text": answer_text},
                        ],
                    },
                ],
                "weight": 1.0,
            }
        )

    stats = {
        "total_examples": len(records),
        "excluded_held_out_boards": len(excluded_boards),
        "held_out_board_overlap": 0,
        "seed": seed,
        "direct_prompt_ratio": direct_prompt_ratio,
        "counterfactual_pair_ratio": counterfactual_pair_ratio,
        "by_prompt_mode": dict(mode_counts),
        "by_category": dict(sorted(cat_counts.items())),
        "by_bucket": dict(sorted(bucket_counts.items())),
    }
    return records, stats


def tokenize_records_tml_v0(
    records: Sequence[dict[str, Any]],
    *,
    effort: float = 0.2,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Render records into native tml_v0 token sequences + loss_mask for train_inkling_cot_free.py."""
    from tinker_cookbook import renderers, tokenizer_utils

    tokenizer = tokenizer_utils.get_tokenizer(rhr.BASE_MODEL)
    renderer = renderers.get_renderer("tml_v0", tokenizer)

    tokenized: list[dict[str, Any]] = []
    lengths: list[int] = []
    for rec in records:
        mi, w = renderer.build_supervised_example(rec["messages"], effort=float(effort))
        tokens = list(mi.to_ints())
        mask = [float(x) for x in (w.tolist() if hasattr(w, "tolist") else list(w))]
        lengths.append(len(tokens))
        user_msg = rec["messages"][1]["content"]
        tokenized.append(
            {
                "id": rec["id"],
                "source": "raw_scan_sft",
                "bucket": rec["bucket"],
                "prompt_mode": rec["prompt_mode"],
                "category": rec["category"],
                "prompt_sha256": hashlib.sha256(user_msg.encode("utf-8")).hexdigest(),
                "tokens": tokens,
                "loss_mask": mask,
                "weight": float(rec.get("weight", 1.0)),
            }
        )

    lengths_sorted = sorted(lengths)
    tok_stats = {
        "effort": effort,
        "count": len(tokenized),
        "min_tokens": lengths_sorted[0] if lengths_sorted else 0,
        "p50_tokens": lengths_sorted[len(lengths_sorted) // 2] if lengths_sorted else 0,
        "p95_tokens": lengths_sorted[int(0.95 * (len(lengths_sorted) - 1))] if lengths_sorted else 0,
        "max_tokens": lengths_sorted[-1] if lengths_sorted else 0,
        "total_tokens": sum(lengths),
    }
    return tokenized, tok_stats


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build fixed-order A..2..A scan SFT dataset.")
    parser.add_argument("--count", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--effort", type=float, default=0.2)
    parser.add_argument("--direct-ratio", type=float, default=0.70)
    parser.add_argument("--cf-ratio", type=float, default=0.25)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tokenize", action="store_true")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    records, stats = generate_training_records(
        args.count,
        seed=args.seed,
        direct_prompt_ratio=args.direct_ratio,
        counterfactual_pair_ratio=args.cf_ratio,
    )

    raw_path = args.out_dir / "raw_scan_sft.jsonl"
    with raw_path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    stats["raw_sha256"] = hashlib.sha256(raw_path.read_bytes()).hexdigest()

    if args.tokenize:
        tok_rows, tok_stats = tokenize_records_tml_v0(records, effort=args.effort)
        tok_path = args.out_dir / "raw_scan_sft.tokens.jsonl"
        with tok_path.open("w", encoding="utf-8") as handle:
            for row in tok_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        stats["tokenization"] = tok_stats
        stats["tokens_sha256"] = hashlib.sha256(tok_path.read_bytes()).hexdigest()

    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
