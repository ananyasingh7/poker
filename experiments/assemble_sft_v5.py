#!/usr/bin/env python3
# ABOUTME: Assembles and tokenizes the unified SFT v5 dataset (distilled Qwen3-32B + v2.1 raw-card scan + belief calibration).
# ABOUTME: Prepends v2.1 card-carrying scan to raw-card postflop <think>, enforces TAG raise_to balance, and renders tml_v0 tokens.
"""Assemble and tokenize the unified SFT v5 training dataset for Inkling-2-Mini.

Combines three verified components into one native ``tml_v0`` (``effort=0.2``) dataset:
1. **Colab Pro Qwen3-32B distilled poker spots** (PokerBench GTO + 6-max HUD + 200bb Heads-Up),
   rebalanced so ``raise_to`` is ~38% (fixing v3's 6.5% passivity leak). On raw-card postflop
   spots (``include_aids=False``), prepends the exact deterministic v2.1 card-carrying
   ``A..2..A`` scan inside ``<think>`` right before the strategic reasoning.
2. **Standalone v2.1 raw-card 7-card hand-reading module** (``groups:`` check + balanced
   ``trips`` vs ``full_house``), keeping standalone raw-card perception near 100%.
3. **In-game opponent belief-calibration examples** matching ``inkling_learning_study.py``'s
   probe schema so the model maintains crisp opponent classification alongside strong play.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

import canonical_schema as cs  # noqa: E402
import raw_hand_reading as rhr  # noqa: E402

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)

BELIEF_SYSTEM_PROMPT = (
    "You classify a poker opponent's current playing style from observed HUD statistics. "
    "Choose archetype strictly from: station, overfolder, tight, loose, solid, aggressive. "
    "Return ONLY a JSON object with keys \"archetype\", \"confidence\" (0.0 to 1.0), "
    "and \"evidence\" (one concise sentence citing the key stats)."
)


def _extract_think_and_text(assistant: str) -> tuple[str, str]:
    m = _THINK_RE.search(assistant)
    if m:
        think = m.group(1).strip()
        text = assistant[m.end() :].strip()
        return think, text
    return "", assistant.strip()


def generate_belief_calibration_examples(count: int = 300, seed: int = 20261216) -> list[dict[str, Any]]:
    """Generate clean, realistic HUD-stat -> archetype belief-probe calibration examples."""
    rng = random.Random(seed)
    archetypes = ("station", "overfolder", "tight", "loose", "solid", "aggressive")
    rows: list[dict[str, Any]] = []

    for i in range(count):
        arch = archetypes[i % len(archetypes)]
        hands = rng.randint(15, 20)
        if arch == "station":
            vpip = round(rng.uniform(0.42, 0.65), 2)
            pfr = round(rng.uniform(0.00, 0.06), 2)
            fold_post = round(rng.uniform(0.00, 0.18), 2)
            fold_riv = round(rng.uniform(0.00, 0.15), 2)
            af = round(rng.uniform(0.05, 0.35), 2)
            sd = round(rng.uniform(0.32, 0.55), 2)
            ev = f"Recent 20 hands show high VPIP ({vpip:.0%}), near-zero PFR ({pfr:.0%}), very low fold-to-bet ({fold_post:.0%}, river {fold_riv:.0%}), and passive calling (AF {af:.2f})."
            th = f"Inspecting recent_20 for Seat 1: VPIP={vpip:.0%}, PFR={pfr:.0%}, AF={af:.2f}, fold_to_postflop_bet={fold_post:.0%}, fold_to_river_bet={fold_riv:.0%}, showdown={sd:.0%}. High entry rate with passive calling and almost never folding fits a classic calling station."
        elif arch == "overfolder":
            vpip = round(rng.uniform(0.26, 0.48), 2)
            pfr = round(rng.uniform(0.00, 0.08), 2)
            fold_post = round(rng.uniform(0.58, 0.88), 2)
            fold_riv = round(rng.uniform(0.65, 0.95), 2)
            af = round(rng.uniform(0.10, 0.45), 2)
            sd = round(rng.uniform(0.05, 0.18), 2)
            ev = f"Recent 20 hands show passive play (PFR {pfr:.0%}, AF {af:.2f}) combined with heavy folding to postflop ({fold_post:.0%}) and river ({fold_riv:.0%}) bets."
            th = f"Inspecting recent_20 for Seat 1: VPIP={vpip:.0%}, PFR={pfr:.0%}, fold_to_postflop_bet={fold_post:.0%}, fold_to_river_bet={fold_riv:.0%}, showdown={sd:.0%}. Folding over 60% to postflop and river bets is the hallmark of an overfolder."
        elif arch == "tight":
            vpip = round(rng.uniform(0.10, 0.21), 2)
            pfr = round(rng.uniform(0.06, 0.15), 2)
            fold_post = round(rng.uniform(0.30, 0.52), 2)
            fold_riv = round(rng.uniform(0.28, 0.50), 2)
            af = round(rng.uniform(0.8, 1.8), 2)
            sd = round(rng.uniform(0.10, 0.22), 2)
            ev = f"Recent 20 hands show very low VPIP ({vpip:.0%}) and selective PFR ({pfr:.0%}), entering only strong hands."
            th = f"Inspecting recent_20 for Seat 1: VPIP={vpip:.0%}, PFR={pfr:.0%}, fold_to_postflop_bet={fold_post:.0%}. Low VPIP under 22% with selective participation indicates a tight player."
        elif arch == "loose":
            vpip = round(rng.uniform(0.45, 0.72), 2)
            pfr = round(rng.uniform(0.14, 0.30), 2)
            fold_post = round(rng.uniform(0.25, 0.45), 2)
            fold_riv = round(rng.uniform(0.25, 0.45), 2)
            af = round(rng.uniform(0.9, 1.8), 2)
            sd = round(rng.uniform(0.22, 0.38), 2)
            ev = f"Recent 20 hands show very wide VPIP ({vpip:.0%}) with active raising ({pfr:.0%} PFR) and moderate fold rates ({fold_post:.0%})."
            th = f"Inspecting recent_20 for Seat 1: VPIP={vpip:.0%}, PFR={pfr:.0%}, AF={af:.2f}, fold_to_postflop_bet={fold_post:.0%}. Very wide entry rate with both raises and moderate folds fits a loose player rather than a passive station."
        elif arch == "aggressive":
            vpip = round(rng.uniform(0.28, 0.46), 2)
            pfr = round(rng.uniform(0.20, 0.38), 2)
            fold_post = round(rng.uniform(0.22, 0.42), 2)
            fold_riv = round(rng.uniform(0.22, 0.40), 2)
            af = round(rng.uniform(2.2, 5.0), 2)
            sd = round(rng.uniform(0.14, 0.28), 2)
            ev = f"Recent 20 hands show high PFR ({pfr:.0%}) and heavy postflop aggression (AF {af:.2f}), frequently betting and raising."
            th = f"Inspecting recent_20 for Seat 1: VPIP={vpip:.0%}, PFR={pfr:.0%}, AF={af:.2f}. High preflop raising and postflop AF above 2.0 clearly indicate an aggressive opponent."
        else:  # solid
            vpip = round(rng.uniform(0.22, 0.32), 2)
            pfr = round(rng.uniform(0.14, 0.24), 2)
            fold_post = round(rng.uniform(0.32, 0.48), 2)
            fold_riv = round(rng.uniform(0.30, 0.48), 2)
            af = round(rng.uniform(1.1, 2.0), 2)
            sd = round(rng.uniform(0.15, 0.26), 2)
            ev = f"Recent 20 hands show balanced TAG metrics: VPIP {vpip:.0%}, PFR {pfr:.0%}, AF {af:.2f}, and disciplined fold-to-bet ({fold_post:.0%})."
            th = f"Inspecting recent_20 for Seat 1: VPIP={vpip:.0%}, PFR={pfr:.0%}, AF={af:.2f}, fold_to_postflop_bet={fold_post:.0%}. Balanced entry, raising, aggression, and fold rates indicate a solid player."

        # Occasionally include contrasting older session_total to train prioritizing recent_20 on switches!
        switched = rng.random() < 0.5
        if switched:
            old_vpip = round(rng.uniform(0.20, 0.55), 2)
            old_fold_riv = round(1.0 - fold_riv, 2)
            th = f"Session totals differ from recent_20 (older fold_to_river_bet={old_fold_riv:.0%} vs recent_20={fold_riv:.0%}); prioritize recent_20 to reflect current behavior. " + th
        else:
            old_vpip = vpip
            old_fold_riv = fold_riv

        obs = {
            "target_seat": 1,
            "hud_stats": {
                "seat": 1,
                "session_total": {
                    "hands": hands + rng.randint(20, 60),
                    "vpip": old_vpip,
                    "fold_to_river_bet_rate": old_fold_riv,
                },
                "recent_20": {
                    "hands": hands,
                    "vpip": vpip,
                    "pfr": pfr,
                    "aggression_factor": af,
                    "fold_to_postflop_bet_rate": fold_post,
                    "fold_to_river_bet_rate": fold_riv,
                    "showdown_rate": sd,
                },
            },
        }
        ans = {
            "archetype": arch,
            "confidence": round(rng.uniform(0.75, 0.92), 2),
            "evidence": ev,
        }
        rows.append(
            {
                "source": "belief_calibration_v5",
                "action": "probe",
                "street": "probe",
                "messages": [
                    {"role": "system", "content": BELIEF_SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(obs, separators=(",", ":"), sort_keys=True)},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": th},
                            {"type": "text", "text": json.dumps(ans, separators=(",", ":"))},
                        ],
                    },
                ],
                "weight": 0.9,
            }
        )
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Assemble and tokenize unified SFT v5 dataset.")
    parser.add_argument("--distilled", type=Path, required=True, help="Primary Colab Qwen3-32B distilled JSONL")
    parser.add_argument("--extra-distilled", type=Path, default=None, help="Optional extra unguided distilled JSONL")
    parser.add_argument("--unguided-only", action="store_true", help="Drop guided_raise_star rows (100% pure unguided STaR)")
    parser.add_argument("--raw-scan", type=Path, required=True, help="v2.1 raw-scan JSONL")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--belief-count", type=int, default=300)
    parser.add_argument("--max-raw-scan", type=int, default=1500)
    parser.add_argument("--effort", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args(argv)

    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load distilled poker spots and attach deterministic v2.1 raw-card scan prefix where include_aids=False
    poker_by_act: dict[str, list[dict[str, Any]]] = {"raise_to": [], "call": [], "check": [], "fold": []}
    seen_prompt_shas: set[str] = set()
    forbidden_substrings = ("3000001", "3000002", "3000003", "9100001", "9100002", "9100003")

    distill_paths = [args.distilled] + ([args.extra_distilled] if args.extra_distilled else [])
    for dpath in distill_paths:
        for line in dpath.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            act = str(r.get("action") or "")
            if act not in poker_by_act:
                continue
            meta = r.get("meta") or {}
            cot_src = str(meta.get("cot_source") or "unknown")
            if args.unguided_only and "guided_raise" in cot_src:
                continue
            run_dir_str = str(meta.get("run_dir") or meta.get("session_rel") or "")
            if any(bad in run_dir_str for bad in forbidden_substrings):
                continue
            psha = str(meta.get("prompt_sha256") or hashlib.sha256(str(r["user"]).encode("utf-8")).hexdigest())
            if psha in seen_prompt_shas:
                continue
            seen_prompt_shas.add(psha)
            think, text = _extract_think_and_text(r["assistant"])
            raw_prefix = meta.get("raw_scan_prefix")
            if meta.get("include_aids") is False and isinstance(raw_prefix, str) and raw_prefix.strip():
                think = raw_prefix.strip() + "\n" + think
            poker_by_act[act].append(
                {
                    "source": meta.get("source") or "distilled_v5",
                    "cot_source": cot_src,
                    "street": meta.get("street") or "unknown",
                    "include_aids": bool(meta.get("include_aids", True)),
                    "action": act,
                    "amount": r.get("amount"),
                    "weight": float(r.get("weight", 1.0)),
                    "messages": [
                        {"role": "system", "content": r["system"]},
                        {"role": "user", "content": r["user"]},
                        {
                            "role": "assistant",
                            "content": [
                                {"type": "thinking", "thinking": think},
                                {"type": "text", "text": text},
                            ],
                        },
                    ],
                }
            )

    if args.unguided_only:
        # Keep ALL pure unguided raises, and balance fold/check/call cleanly around raise count
        # so raise_to is ~27-30% and fold is ~27% (tight-aggressive, zero over-calling!).
        raises_selected = list(poker_by_act["raise_to"])
        rng.shuffle(raises_selected)
        n_r = len(raises_selected)
        poker_selected: list[dict[str, Any]] = list(raises_selected)
        caps = {"fold": int(round(1.10 * n_r)), "check": int(round(0.95 * n_r)), "call": int(round(0.85 * n_r))}
        for act in ("fold", "check", "call"):
            pool = list(poker_by_act[act])
            # Prefer newer v5 / raw-card spots first, then shuffle within tier
            rng.shuffle(pool)
            pool.sort(key=lambda x: (0 if "v5" in str(x["source"]) else 1, 0 if not x["include_aids"] else 1))
            poker_selected.extend(pool[: caps[act]])
    else:
        # Balance action classes so raise_to is ~40-41% (TAG sweet spot: neither 6.5% passive nor 50% spewy).
        raises_unguided = [r for r in poker_by_act["raise_to"] if str(r.get("cot_source", "")).startswith("unguided")]
        raises_guided = [r for r in poker_by_act["raise_to"] if not str(r.get("cot_source", "")).startswith("unguided")]
        rng.shuffle(raises_unguided)
        raises_guided.sort(
            key=lambda r: (0 if not r["include_aids"] else 1, -float(r["weight"]), rng.random())
        )
        discrete_total = sum(len(poker_by_act[a]) for a in ("call", "check", "fold"))
        target_raises = min(len(poker_by_act["raise_to"]), max(350, int(round(0.695 * discrete_total))))
        raises_selected = (raises_unguided + raises_guided)[:target_raises]
        poker_selected = list(raises_selected)
        for act in ("call", "check", "fold"):
            poker_selected.extend(poker_by_act[act])

    # 2. Load v2.1 standalone raw-card scan examples
    raw_scan_rows: list[dict[str, Any]] = []
    for line in args.raw_scan.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        raw_scan_rows.append(
            {
                "source": "raw_scan_v21",
                "cot_source": "deterministic_v21",
                "street": "hand_read",
                "include_aids": False,
                "action": "hand_read",
                "amount": None,
                "weight": 1.0,
                "messages": r["messages"],
            }
        )
    rng.shuffle(raw_scan_rows)
    raw_scan_selected = raw_scan_rows[: args.max_raw_scan]

    # 3. Generate belief-calibration examples
    belief_rows = generate_belief_calibration_examples(count=args.belief_count, seed=args.seed)

    combined = poker_selected + raw_scan_selected + belief_rows
    rng.shuffle(combined)

    # 4. Tokenize natively with tml_v0 (effort=0.2)
    from tinker_cookbook import renderers, tokenizer_utils

    tokenizer = tokenizer_utils.get_tokenizer(rhr.BASE_MODEL)
    renderer = renderers.get_renderer("tml_v0", tokenizer)

    tok_path = args.out_dir / "sft_v5.tokens.jsonl"
    raw_path = args.out_dir / "sft_v5.jsonl"
    lengths: list[int] = []
    dropped_long = 0
    written = 0

    with raw_path.open("w", encoding="utf-8") as r_fh, tok_path.open("w", encoding="utf-8") as t_fh:
        for row in combined:
            mi, w = renderer.build_supervised_example(row["messages"], effort=float(args.effort))
            tokens = list(mi.to_ints())
            if len(tokens) > 8192:
                dropped_long += 1
                continue
            mask = [float(x) for x in (w.tolist() if hasattr(w, "tolist") else list(w))]
            lengths.append(len(tokens))
            user_str = row["messages"][1]["content"]
            r_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            t_fh.write(
                json.dumps(
                    {
                        "source": row["source"],
                        "street": row["street"],
                        "action": row["action"],
                        "amount": row.get("amount"),
                        "include_aids": row.get("include_aids"),
                        "prompt_sha256": hashlib.sha256(user_str.encode("utf-8")).hexdigest(),
                        "tokens": tokens,
                        "loss_mask": mask,
                        "weight": float(row.get("weight", 1.0)),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            written += 1

    lengths.sort()
    poker_acts = Counter(r["action"] for r in poker_selected)
    stats = {
        "total_written": written,
        "dropped_over_8192": dropped_long,
        "poker_total": len(poker_selected),
        "poker_by_action": dict(poker_acts),
        "poker_raise_share": round(poker_acts["raise_to"] / max(1, len(poker_selected)), 4),
        "poker_by_source": dict(Counter(r["source"] for r in poker_selected)),
        "poker_by_cot_source": dict(Counter(r["cot_source"] for r in poker_selected)),
        "poker_by_street": dict(Counter(r["street"] for r in poker_selected)),
        "poker_by_include_aids": dict(Counter(str(r["include_aids"]) for r in poker_selected)),
        "raw_scan_count": len(raw_scan_selected),
        "belief_count": len(belief_rows),
        "tokens": {
            "p50": lengths[len(lengths) // 2] if lengths else 0,
            "p95": lengths[int(0.95 * (len(lengths) - 1))] if lengths else 0,
            "max": lengths[-1] if lengths else 0,
            "total": sum(lengths),
        },
        "tokens_sha256": hashlib.sha256(tok_path.read_bytes()).hexdigest(),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
