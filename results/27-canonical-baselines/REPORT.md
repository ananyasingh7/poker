# Canonical Neuro-Symbolic Baselines (Base Inkling-2-Mini-IQ4_NL)

Baseline evaluation of unmodified local `Inkling-2-Mini-IQ4_NL` (`reasoning_effort=low`, canonical `poker_action_v2` schema: Rust `PlayerView` + deterministic `decision_aids` + strict JSON action output, `0` errors, `0` fallbacks).

## 1. PokerBench Stratified Test Slice (`n=40`, 10 per street)

- Summary: `pokerbench-base-low-40.summary.json`
- Scored: `40 / 40`, errors: `0`
- Overall: **72.5% action-type accuracy**, **55.0% exact accuracy**, `10.39 bb` sizing MAE (`n=7`)

| Street | n | Action-Type Acc | Exact Acc |
|---|---:|---:|---:|
| Preflop | 10 | 100.0% | 80.0% |
| Flop | 10 | 70.0% | 50.0% |
| Turn | 10 | 80.0% | 70.0% |
| River | 10 | **40.0%** | **20.0%** |

## 2. Slumbot Heads-Up Baseline (`n=20` hands, `85` decisions)

- Summary: `slumbot-base-low-20.summary.json`
- Result: `-16,350` chips (`-817.5 bb/100`, 95% bootstrap CI `[-3177.5, +782.5] bb/100`), `0` fallbacks.
- High single-hand variance: Hand 16 (`JJ` calling a river 3-bet shove) accounted for `-20,000` chips; the other 19 hands netted `+3,650` chips.

## 3. Canonical Stage 2B STaR Rejection-Sampling Smoke Test

- Ran `build_fulltable_sft.py canonical-stage2b` against a clean 120-hand `tracker_plus_notes` session (`attempts=2`, local `Inkling-2-Mini-IQ4_NL` teacher).
- Filtered out `184` ungraded preflop/flop spots; on graded turn/river spots, accepted `3/12` (`25%`) real `<think>` traces matching the exact solver-optimal action, with real `recent_20` HUDs (`3/3`), non-oracle `private_notebook` (`2/3`), and EV-regret weights (`mean_weight = 1.634`).
