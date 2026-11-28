# Straights drill: full local set (task t_862e61ab)

Zero-cost, local only. No API calls, no Tinker runs, no training. Summary numbers are in `summary.json`.

## Generate

```sh
python3 -B experiments/inkling_straights_drill.py --out data/straights-drill/straights_drill_full.jsonl
```

Defaults: `--count-scale 1.0`, `--seed 1700001`. The output is `data/straights-drill/straights_drill_full.jsonl` (2,400 rows, sha256 `8137a817…5840db`). It is untracked, and `*.jsonl` is gitignored.

## Counts

| Item | Count |
| --- | ---: |
| Deals | 1,200 |
| Rows (one `cards_only` pricing row and one `hand_read` row per deal) | 2,400 |
| Made straight, no hole/board match (win) | 200 |
| Made straight, one hole card pairs the board (win) | 200 |
| One pair below the top board rank, one match (lose) | 400 |
| Straight-draw miss, high card, no match (lose) | 400 |

Hand categories, from the independent evaluator: straight 400, pair 400, high card 400.

## Verification

`data/straights-drill/verify_straights_drill.py` (untracked) checks the output as follows:

- **Category and labels:** it scores all 21 five-card subsets of each 7-card hand, with the wheel included. It recomputes the win/lose label and the bet/check action from the cards alone. Mismatches: 0.
- **Held-out exclusion:** it loads the 40 best-five deals, the 64 session004 `hand` deals (the Phase 0 set of 104), and the 288-row release challenge (192 distinct deals, 296 in total). Overlap with generated deals: 0. Informational: 0 overlap with the 64 non-held-out `combined` dev deals and 0 with the 1,276 Step 140 training deals.
- **Board ranks:** the top rank runs over 7 through A. The doc's "2–A" target is not feasible, because a board topped by 6 is always a straight.
- **Schema:** keys, roles, canonical JSON, system prompts, user key sets and answer values all match Step 140. **One deviation:** `pot_bb` is a float (e.g. `138.3`) in every generated card row. Step 140 writes an integer. This was not fixed, because the generator is used as merged. A one-line rounding change in the generator would fix it, but the set would then need regenerating.

Verifier output: `data/straights-drill/verify_report.json` (untracked).

## Estimated Tinker cost (needs human approval, not run)

Estimates come from the Session 001 billing record: $0.75 per million tokens, calibrated on 1,230,597 tokens for the Step 140 run.

- **Per epoch, new 2,400 rows:** ≈ 378K tokens, **≈ $0.28**
- **Per epoch, full mix (7,039 Step 140 rows + 2,400 new = 9,439 rows):** ≈ 1.61M tokens, **≈ $1.21**

Both figures are above the 0.01-cent threshold. Training must run between 11:30 PM and 5:30 AM. Hosted evaluation is excluded.
