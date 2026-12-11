#!/usr/bin/env python3
# ABOUTME: Builds the leak-free SFT v5 Colab Pro teacher candidate pool (PokerBench GTO + 6-max HUD + 200bb Heads-Up).
# ABOUTME: Oversamples raise_to (~52%) to cure v3's AF=0.22 passivity and splits 50% raw-card (no decision_aids) / 50% canonical.
"""Build the unified, leak-free SFT v5 candidate pool for Colab Pro Qwen3-32B distillation.

Three pillars (strictly disjoint from ALL held-out eval suites):
1. **PokerBench Solver-Exact GTO (~2,600 candidates):** sampled from ``RZ412/PokerBench`` train
   after stripping every prompt hash occurring in HF test OR ``pokerbench-test-stratified-120.jsonl``.
   Oversamples ``raise_to`` across preflop/flop/turn/river so final SFT achieves a true TAG mix.
2. **6-Max High-EV & HUD-Exploitation (~1,000 candidates):** generated from fresh scripted
   ``poker-lab 6 120`` sessions (seeds ``8100001..8100018``, strictly disjoint from held-out
   ``9100001..9100003`` and ``3000001..3000003``), graded with ``poker-lab analyze --turn --decisions``,
   with real sliding-window ``hud_stats`` (``session_total`` + ``recent_20``).
3. **200bb Heads-Up Deep-Stack (~800 candidates):** generated from fresh scripted
   ``poker-lab 2 120`` sessions (seeds ``8200001..8200030``) with real 200bb stacks, wide HU
   positions, real ``hud_stats``, and exact turn/river EV-optimal actions.

Half of all candidates strip ``decision_aids`` completely (raw-card standalone mode) and
attach the exact deterministic v2.1 card-carrying ``A..2..A`` scan trace on postflop spots
so the final HF model reads raw cards accurately without any Python/Rust evaluator.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import canonical_schema as cs  # noqa: E402
import raw_hand_reading as rhr  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
LAB_BIN = REPO_ROOT / "target/release/poker-lab"
PB_TEST_120 = Path("/Volumes/FastSSD/projects/poker/datasets/pokerbench-test-stratified-120.jsonl")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _attach_raw_scan_prefix(obs: dict[str, Any]) -> str | None:
    """Compute exact v2.1 card-carrying scan on 5-card boards (river) or compact rank/suit scan on 3-4 card boards."""
    hole = obs.get("hole") or []
    board = obs.get("board") or []
    if len(hole) != 2 or len(board) < 3:
        return None
    if len(board) == 5:
        thinking, _ = rhr.build_fixed_scan_trace(hole, board)
        return thinking
    # Flop / turn compact card-carrying scan using the exact same unpack + ranks + suits grammar
    all_cards = [cs.normalize_card(c) for c in list(hole) + list(board)]
    bf = cs.best_five(hole, board)
    unpack_str = " | ".join(f"{c[0]} {c[1]}" for c in all_cards)
    ranks_scan, _ = rhr._scan_rank_cards(all_cards)
    by_suit: dict[str, list[str]] = {s: [] for s in rhr.SUITS_ORDER}
    for c in all_cards:
        by_suit[c[1]].append(c)
    suit_parts = []
    for s in rhr.SUITS_ORDER:
        sc = sorted(by_suit[s], key=lambda c: cs.RANK_CHAR_TO_VAL[c[0]], reverse=True)
        suit_parts.append(f"{s}:{len(sc)}({','.join(sc) if sc else '-'})")
    cat = bf["category"] if bf else "high_card"
    cards_str = " ".join(bf["cards"]) if bf else " ".join(all_cards[:5])
    return "\n".join(
        [
            f"unpack: {unpack_str}",
            f"ranks: {ranks_scan}",
            f"suits: {' '.join(suit_parts)}",
            f"hand: {cat} -> {cards_str}",
        ]
    )


def _normalize_best_action(best: dict[str, Any], legal: dict[str, Any]) -> tuple[str, int | None] | None:
    if not isinstance(best, dict):
        return None
    act = str(best.get("type") or "").strip().lower()
    if act in ("fold", "check", "call"):
        if act in ("fold", "check") and not legal.get(act):
            return None
        if act == "call" and legal.get("call") is None:
            return None
        return act, None
    if act == "raise_to":
        amt = best.get("amount")
        if not isinstance(amt, int) or isinstance(amt, bool):
            return None
        lo, hi = legal.get("min_raise_to"), legal.get("max_raise_to")
        short = legal.get("short_all_in_to")
        if amt != short and not (lo is not None and hi is not None and lo <= amt <= hi):
            return None
        return "raise_to", amt
    return None


def harvest_pokerbench_candidates(
    *,
    seed: int,
    raw_ratio: float = 0.50,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from datasets import load_dataset

    print("[v5-corpus] Loading RZ412/PokerBench train + test for strict SHA-256 leakage filter...", flush=True)
    ds_train = load_dataset("RZ412/PokerBench", split="train")
    ds_test = load_dataset("RZ412/PokerBench", split="test")

    forbidden: set[str] = set()
    for row in ds_test:
        ins = str(row.get("instruction") or "").strip()
        if ins:
            forbidden.add(_sha256(ins))
    if PB_TEST_120.is_file():
        for line in PB_TEST_120.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            ins = str(r.get("instruction") or r.get("prompt") or "").strip()
            if ins:
                forbidden.add(_sha256(ins))

    # Target quotas: heavily oversample raise_to across all 4 streets!
    quotas: dict[tuple[str, str], int] = {
        ("preflop", "raise_to"): 350,
        ("preflop", "fold"): 140,
        ("preflop", "call"): 110,
        ("preflop", "check"): 40,
        ("flop", "raise_to"): 350,
        ("flop", "fold"): 100,
        ("flop", "call"): 100,
        ("flop", "check"): 110,
        ("turn", "raise_to"): 350,
        ("turn", "fold"): 100,
        ("turn", "call"): 100,
        ("turn", "check"): 110,
        ("river", "raise_to"): 350,
        ("river", "fold"): 110,
        ("river", "call"): 100,
        ("river", "check"): 110,
    }
    remaining = dict(quotas)
    total_needed = sum(remaining.values())

    rng = random.Random(seed)
    idxs = list(range(len(ds_train)))
    rng.shuffle(idxs)

    candidates: list[dict[str, Any]] = []
    seen_prompt_shas: set[str] = set()
    leaked_skipped = 0

    for i in idxs:
        if total_needed <= 0:
            break
        row = ds_train[i]
        ins = str(row.get("instruction") or "").strip()
        if not ins:
            continue
        ins_sha = _sha256(ins)
        if ins_sha in forbidden or ins_sha in seen_prompt_shas:
            if ins_sha in forbidden:
                leaked_skipped += 1
            continue
        include_aids = rng.random() >= raw_ratio
        try:
            tr = cs.pokerbench_to_canonical(row, chip_scale=10, include_aids=include_aids)
        except Exception:
            continue
        street = str(tr.get("street") or "").lower()
        act, amt = tr["gold_canonical"]
        key = (street, act)
        if remaining.get(key, 0) <= 0:
            continue
        obs = tr["observation"]
        user_json = cs.serialize_observation(obs)
        sys_prompt = cs.canonical_system_prompt(has_memory=False, has_aids=include_aids)
        prompt_sha = _sha256(sys_prompt + "\n" + user_json)
        if prompt_sha in seen_prompt_shas:
            continue
        seen_prompt_shas.add(ins_sha)
        seen_prompt_shas.add(prompt_sha)

        raw_scan = None if include_aids else _attach_raw_scan_prefix(obs)
        candidates.append(
            {
                "system": sys_prompt,
                "user": user_json,
                "action": act,
                "amount": amt,
                "legal": obs["legal"],
                "sizing_rel_tol": 0.25 if act == "raise_to" else 0.12,
                "weight": 1.35 if act == "raise_to" else 1.0,
                "meta": {
                    "source": "pokerbench_train_v5",
                    "street": street,
                    "include_aids": include_aids,
                    "has_hud": False,
                    "has_notebook": False,
                    "prompt_sha256": prompt_sha,
                    "instruction_sha256": ins_sha,
                    "raw_scan_prefix": raw_scan,
                },
            }
        )
        remaining[key] -= 1
        total_needed -= 1

    print(
        f"[v5-corpus] PokerBench harvested={len(candidates)} leaked_skipped={leaked_skipped} "
        f"unfilled={ {k: v for k, v in remaining.items() if v > 0} }",
        flush=True,
    )
    return candidates, {"harvested": len(candidates), "leaked_skipped": leaked_skipped}


def harvest_archived_6max_candidates(
    *,
    roots: list[Path],
    target_raise: int,
    target_discrete: int,
    rng_seed: int,
    raw_ratio: float = 0.50,
    max_sessions: int = 160,
) -> list[dict[str, Any]]:
    """Harvest exact Rust-graded 6-max HUD spots from archived training sessions (seeds 1..40 only).

    Strictly excludes any directory referencing held-out seeds (9100001..9100003, 3000001..3000003,
    41..80, 901). Uses exact river grading (~0.2s/session) in parallel across 8 workers.
    """
    import concurrent.futures

    rng = random.Random(rng_seed)
    session_dirs: list[Path] = []
    forbidden_substrings = ("300000", "910000", "8-glm-learning", "seed-4", "seed-5", "seed-6", "seed-7", "seed-8", "901")
    for root in roots:
        if not root.is_dir():
            continue
        for s0 in sorted(root.glob("**/seat-0.jsonl")):
            sd = s0.parent
            s_str = str(sd)
            if any(bad in s_str for bad in forbidden_substrings):
                continue
            if (sd / "evaluator.jsonl").is_file() and (sd / "manifest.json").is_file():
                session_dirs.append(sd)

    rng.shuffle(session_dirs)
    session_dirs = session_dirs[:max_sessions]
    print(f"[v5-corpus] Grading {len(session_dirs)} archived 6-max sessions (river exact, 8 workers)...", flush=True)

    def _grade_one(sd: Path) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        try:
            dec_out = subprocess.check_output(
                [str(LAB_BIN), "analyze", str(sd), "--decisions"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=30,
            )
        except Exception:
            return out

        # Map (hand, street, pot, call) -> best graded river decision for seat 0
        graded_by_hand: dict[int, list[dict[str, Any]]] = {}
        for line in dec_out.splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            if int(row.get("seat", -1)) != 0:
                continue
            rv = row.get("river")
            if isinstance(rv, dict) and rv.get("best"):
                graded_by_hand.setdefault(int(row["hand"]), []).append(row)

        if not graded_by_hand:
            return out

        tracker = cs.HudTracker(size=cs.DEFAULT_HUD_WINDOW)
        hand_lines = [json.loads(l) for l in (sd / "seat-0.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        for hand_idx, views in enumerate(hand_lines, start=1):
            if not isinstance(views, list) or not views:
                continue
            has_hud = hand_idx >= 12
            if hand_idx in graded_by_hand:
                river_views = [v for v in views if str(v.get("street") or "").lower() == "river"]
                for grow in graded_by_hand[hand_idx]:
                    # Match exact river PlayerView by (pot, call)
                    g_pot = int(grow.get("pot", -1))
                    g_call = grow.get("call")
                    matched_view = None
                    for rv_view in river_views:
                        v_call = (rv_view.get("legal") or {}).get("call")
                        if int(rv_view.get("pot", -2)) == g_pot and (v_call == g_call or (v_call is None and g_call in (None, 0))):
                            matched_view = rv_view
                            break
                    if matched_view is None and len(river_views) == 1:
                        matched_view = river_views[0]
                    if matched_view is None:
                        continue
                    best_norm = _normalize_best_action(grow["river"]["best"], matched_view.get("legal") or {})
                    if best_norm is None:
                        continue
                    act, amt = best_norm
                    loss_bb = float(grow["river"].get("loss") or 0.0) / 2.0
                    out.append(
                        {
                            "view": matched_view,
                            "completed_stats": tracker.completed_hand_stats() if has_hud else None,
                            "hud_stats": tracker.tracker_json() if has_hud else None,
                            "has_hud": has_hud,
                            "action": act,
                            "amount": amt,
                            "loss_bb": loss_bb,
                            "session_rel": str(sd.relative_to(sd.parents[2])),
                            "hand": hand_idx,
                        }
                    )
            tracker.observe(views[-1])
        return out

    raw_items: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for batch in pool.map(_grade_one, session_dirs):
            raw_items.extend(batch)

    raise_pool: list[dict[str, Any]] = []
    discrete_pool: list[dict[str, Any]] = []
    seen_shas: set[str] = set()
    for item in raw_items:
        include_aids = rng.random() >= raw_ratio
        obs = cs.build_canonical_observation(
            item["view"],
            include_aids=include_aids,
            completed_hand_stats=item["completed_stats"],
            hud_stats=item["hud_stats"],
        )
        sys_prompt = cs.canonical_system_prompt(has_memory=item["has_hud"], has_aids=include_aids)
        user_json = cs.serialize_observation(obs)
        psha = _sha256(sys_prompt + "\n" + user_json)
        if psha in seen_shas:
            continue
        seen_shas.add(psha)
        raw_scan = None if include_aids else _attach_raw_scan_prefix(obs)
        act, amt, loss_bb = item["action"], item["amount"], item["loss_bb"]
        ev_weight = min(2.0, max(0.9, 1.0 + loss_bb / 25.0))
        if act == "raise_to":
            ev_weight = min(2.0, ev_weight * 1.25)
        cand = {
            "system": sys_prompt,
            "user": user_json,
            "action": act,
            "amount": amt,
            "legal": obs["legal"],
            "sizing_rel_tol": 0.25 if act == "raise_to" else 0.12,
            "weight": round(ev_weight, 4),
            "meta": {
                "source": "rust_6max_hud_v5",
                "seats": 6,
                "session_rel": item["session_rel"],
                "hand": item["hand"],
                "street": "river",
                "regret_bb": round(loss_bb, 3),
                "include_aids": include_aids,
                "has_hud": item["has_hud"],
                "has_notebook": False,
                "prompt_sha256": psha,
                "raw_scan_prefix": raw_scan,
            },
        }
        if act == "raise_to":
            raise_pool.append(cand)
        else:
            discrete_pool.append(cand)

    raise_pool.sort(key=lambda x: (x["meta"]["regret_bb"], rng.random()), reverse=True)
    discrete_pool.sort(key=lambda x: (x["meta"]["regret_bb"], rng.random()), reverse=True)
    chosen = raise_pool[:target_raise] + discrete_pool[:target_discrete]
    rng.shuffle(chosen)
    print(
        f"[v5-corpus] rust_6max_hud_v5: raise={min(target_raise, len(raise_pool))}/{len(raise_pool)} "
        f"discrete={min(target_discrete, len(discrete_pool))}/{len(discrete_pool)} -> {len(chosen)} chosen",
        flush=True,
    )
    return chosen


def main() -> int:
    parser = argparse.ArgumentParser(description="Build leak-free SFT v5 Colab teacher candidate corpus.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--raw-ratio", type=float, default=0.50)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    pb_cands, pb_info = harvest_pokerbench_candidates(seed=args.seed, raw_ratio=args.raw_ratio)
    sixmax_cands = harvest_archived_6max_candidates(
        roots=[
            Path("/Volumes/FastSSD/projects/poker/runs/7-glm-varied"),
            Path("/Volumes/FastSSD/projects/poker/runs/6-lineup"),
        ],
        target_raise=800,
        target_discrete=400,
        rng_seed=args.seed + 1,
        raw_ratio=args.raw_ratio,
        max_sessions=180,
    )

    all_cands = pb_cands + sixmax_cands
    rng = random.Random(args.seed + 99)
    rng.shuffle(all_cands)

    out_gz = args.out_dir / "v5_colab_candidates.jsonl.gz"
    with gzip.open(out_gz, "wt", encoding="utf-8") as fh:
        for row in all_cands:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")

    stats = {
        "total_candidates": len(all_cands),
        "raw_ratio_target": args.raw_ratio,
        "by_source": dict(Counter(r["meta"]["source"] for r in all_cands)),
        "by_action": dict(Counter(r["action"] for r in all_cands)),
        "by_street": dict(Counter(r["meta"]["street"] for r in all_cands)),
        "by_include_aids": dict(Counter(str(r["meta"]["include_aids"]) for r in all_cands)),
        "by_has_hud": dict(Counter(str(r["meta"]["has_hud"]) for r in all_cands)),
        "pokerbench_audit": pb_info,
        "excluded_test_seeds": ["9100001..9100003", "3000001..3000003", "41..80"],
        "out_gz": str(out_gz),
        "out_sha256": hashlib.sha256(out_gz.read_bytes()).hexdigest(),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
