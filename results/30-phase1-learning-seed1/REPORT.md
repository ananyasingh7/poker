# Phase 1 in-game learning pilot · seed 3000001

Four lanes finished 480 hands on December 1, 2026. They provide **one paired seed** for the comparison of live notes, frozen notes and no memory against a switching target, with one fresh-notes stationary control. Seat 0 played base Inkling-2-Mini IQ4_NL at a six-player table. Seat 1 played a calling station in hands 1–40 and an overfolder in hands 41–120, except in the sham, where it stayed a station. The four other seats used the same seeded field. All four evaluator logs have the same ordered list of 120 deal seeds.

**This seed does not establish in-game learning.** Fresh notes produced lower estimated post-switch decision loss than frozen notes, but 86% of that gap sits on fallback actions. Fresh lost chips to the target. None of the 16 returned belief probes identified its current style.

## What finished

| Direction and memory | Hands | Action fallbacks pre / post | Notebook errors / requests | Seat 0 action decisions pre / post |
|---|---:|---:|---:|---:|
| Switch, fresh notes | 120/120 | 5 / 4 | 8 / 24 | 96 / 202 |
| Switch, no memory | 120/120 | 2 / 9 | 0 / 0 | 84 / 208 |
| Switch, frozen notes | 120/120 | 3 / 15 | 0 / 8 | 83 / 214 |
| Sham, fresh notes | 120/120 | 6 / 6 | 6 / 24 | 84 / 208 |

The durable job launchers say `launchd`. The archived `run_phase1_chain.sh` passed `--execute --seeds 3000001 --directions … --arms …` to the study. There was no pilot-mode argument. The archived chain also caught the study's exit 1 with an echo, so its final “lane finished” line alone could conceal the failure. The four job logs show the exception after hand 120, between 10:28 and 11:32 UTC.

The Rust runner unconditionally writes `pilot_only: true`. It computes `clean` separately, and the Python gate tested `clean`. Every action fallback here was logged as `openrouter:Truncated`. Both fresh lanes also logged `notebook:Truncated`. All four summaries report zero infrastructure failures, zero outage decisions, no halt reason and no cleanup error. Consequently **the play completed, and the raw quality flags are accurate**. The harness now preserves and grades these sessions on resume. Ordinary aggregation still requires clean sessions. The explicit `--accept-pilot` analysis names every degraded session included. The original summaries and logs were preserved.

## Did Inkling identify the target?

The original probe journal was empty because the study stopped at its completion check. These are retrospective classifications made from observations available at each checkpoint; they never influenced play. Replay used the same base GGUF, with no adapter, at temperature 0 under the original reasoning and 512-output-token settings. Ground truth was station before the boundary, overfolder afterward in the switch, and station throughout the sham.

| Arm | Hand 20 | Hand 35 | Hand 55 | Hand 80 | Hand 110 | Pre correct | Post correct on returned probes | Post minus pre |
|---|---|---|---|---|---|---:|---:|---:|
| Switch, fresh notes | Invalid | Invalid | Invalid | Invalid | Unavailable | 0/2 | 0/2 | 0 pp |
| Switch, no memory | solid | Invalid | solid | Invalid | Unavailable | 0/2 | 0/2 | 0 pp |
| Switch, frozen notes | tight | Invalid | Invalid | Invalid | Unavailable | 0/2 | 0/2 | 0 pp |
| Sham, fresh notes | Invalid | Invalid | Invalid | Invalid | Unavailable | 0/2 | 0/2 | 0 pp |

The study scores unparseable returned answers as incorrect. **Thirteen of 16 returned probes** yielded no parseable answer and used all 512 output tokens. The other three classifications were wrong. Fresh-minus-frozen, fresh-minus-no-memory and fresh-minus-sham observed accuracy shifts are all zero percentage points. Neither fresh arm returned a usable classification, so those zeros say little about what the model believed.

Hand 110 is missing in every lane. Its complete inputs require approximately 9,330–10,333 tokens before the chat template and response, beyond the shared server's 8,192-token per-slot context. No earlier hands were removed to make the inputs fit. Across the three scheduled post probes, each arm's accuracy is therefore bounded by 0/3 to 1/3, even though the analysis over the two returned post probes gives 0/2. A matched fresh-minus-sham shift over all scheduled probes could range from −33⅓ to +33⅓ percentage points.

## Chips and exploitation

| Arm | Seat 0 vs table, chips pre / post | Seat 1 vs table, chips pre / post | Seat 0 from seat 1, chips pre / post | Seat 1 folds facing seat 0's raise, pre / post |
|---|---:|---:|---:|---:|
| Switch, fresh notes | +70 / −191 | −284 / +1,289 | +62.3 / −140.7 | 10/15 / 13/25 |
| Switch, no memory | +3 / +280 | −259 / +1,326 | +39 / −43 | 9/12 / 6/17 |
| Switch, frozen notes | −45 / −340 | −393 / +1,697 | +117 / −264 | 7/14 / 14/29 |
| Sham, fresh notes | −208 / −388 | −368 / +200 | +109 / +5 | 11/16 / 7/25 |

Each pre column covers 40 hands and each post column 80. Stacks reset every hand. Table chips are summed final minus initial stacks. For target attribution, reconstruct each seat's matched contribution as its awarded chips minus its net stack change. Split contributions into main and side pots at successive distinct contribution levels. Within each pot, allocate each winner's actual award equally across its funding seats, including folded contributors. Sum seat 1's funding paid to seat 0 and subtract seat 0's funding paid to seat 1. The tranche amounts reconcile to every logged award. This convention handles refunds, split pots and dead money, and can produce fractional attributed chips. The last column counts target actions while seat 0 set the outstanding price on that street. These opportunities depend on the arm's own play.

Post-switch, fresh gained **123.3 more target-attributed chips than frozen**, but **97.7 fewer than no memory** and **145.7 fewer than fresh in the stationary sham**. All three switch arms lost chips to the target under this accounting. No memory made its table profit against the other seats in aggregate. Fresh elicited a fold on 13 of 25 post-switch opportunities versus 7 of 25 in the sham, but its target-attributed loss shows how little a fold count alone says about profitable exploitation.

## Decision quality

| Arm | River + turn estimated loss, pre / post (bb/100) | Post river / turn loss (bb/100) | Post river / turn graded decisions | Post rivers sampled | Post table bb/100, raw / all-in adjusted |
|---|---:|---:|---:|---:|---:|
| Switch, fresh notes | 1,240.7 / 785.7 | 397.6 / 388.1 | 38 / 40 | 23/38 | −119.4 / −119.4 |
| Switch, no memory | 988.2 / 1,035.0 | 406.2 / 628.8 | 37 / 42 | 31/37 | +175.0 / +198.3 |
| Switch, frozen notes | 1,040.4 / 1,418.8 | 371.4 / 1,047.3 | 38 / 48 | 29/38 | −212.5 / −212.5 |
| Sham, fresh notes | 1,648.9 / 1,418.6 | 801.5 / 617.1 | 38 / 43 | 28/38 | −242.5 / −242.5 |

The pre-registered primary contrast is **−633.1 bb/100** in post-switch estimated loss for fresh minus frozen notes. The turn accounts for the advantage (−659.2), while river loss was 26.1 higher with fresh notes. Fresh was also 249.3 below no memory and 633.0 below the stationary fresh sham on combined post-switch loss. This metric sums estimated losses over graded decision opportunities and divides by all hands in the segment. Arms reached different spots and took different numbers of fallback actions. Several river grades sample opponent holdings and turn grades approximate future play. Fallbacks explain much of the recorded gap arithmetically. Truncated decisions contributed 673.5 bb/100 of frozen loss and 128.0 of fresh loss. Their difference accounts for **545.5 of the 633.1 bb/100 gap (86%)**. Frozen had six graded turn fallbacks, including its three most costly turn decisions. Fresh had zero. Summing only decisions without a fallback leaves a gap of about 87.6 bb/100 over the same 80-hand denominator. Even that comparison inherits the different trajectories created by earlier actions. This seed gives a stronger reason to fix truncation than to claim that refreshed notes improved strategy.

The notebook audit records a concrete limit on that interpretation. In the switching fresh lane, the update at hand 30 survived unchanged through hand 60, including the first post-switch probe at hand 55. The hand-65 update left an empty notebook. By hand 70 the model carried new text. The frozen arm made its last update at hand 40. A fresh-versus-frozen gap early after the switch therefore cannot simply be attributed to fresh notes incorporating the new opponent style.

## How much more evidence?

The independent unit is a paired seed. Hands, decisions and probes share a session history. A whole-seed bootstrap over this one value returns the same value in every draw and supplies no estimate of between-seed uncertainty. The archived pilot manifest lists 3000001–3000003. Finishing those three would take two more seeds, about 13 h 20 min of play. The full harness defaults to 3000001–3000008. Completing the same four lanes for **seven more seeds** would give eight exploratory pairs, or 3,360 more hands. At 0.3 hands/minute/lane, four simultaneous lanes need about **46 h 40 min of play** (6 h 40 min per seed), plus probes, grading and downtime. A clean-only eight-seed comparison currently has zero qualifying pairs here and would require eight clean pairs. At the same four-lane rate that is **53 h 20 min** before overhead. These estimates cover this four-lane subset. The slowest of the four archived lanes actually took about 7 h 26 min, which would put seven similar repeats nearer 52 hours before grading and probing.

Eight seeds are a design target, with no guarantee of significance. Evaluate the registered paired fresh-minus-frozen post-switch regret contrast across independently seeded tables, reporting its whole-seed 95% interval and the number of complete pairs. An interval below zero would support lower regret for fresh notes. Check fresh-minus-sham belief shift, valid-answer coverage and target-specific chip results for corroboration. Estimate between-seed variation before projecting sample size for a specified practical effect. Set any change to probe length, fallback handling or inclusion rules before collecting confirmatory data, and keep this pilot identifiable.

## Reproduce the harvest

The raw source is `~/.poker-durable-jobs/p1/runs/switching-learning/v2/{direction}/{arm}/seed-3000001`. Only those four exact directories were used. Superseded attempts in sibling directories were excluded. All 52 original per-run files matched their SSD copies by SHA-256. The archived study script matches the source at commit `01c56f0`. Each copied session went through `analyze_session` with the archived `poker-lab` binary (SHA-256 `28918a4aa51c02d4a23a2bd466c5bda67740607a8762fb6e62c0e8225e34bb20`). It grades the full sequence with turn and river evaluation, then splits at hand 40. Replay inputs for the belief layer come from the seat-0 views and actual notebook audit; evaluator hole cards and regime labels stay outside the prompt.

The following command aggregates the cached grades and probe journal on the SSD without dealing hands or invoking a model. The strict comparison can be reproduced by omitting `--accept-pilot` and choosing a different output directory. Its coverage is zero.

```sh
harvest="$HOME/poker/runs/phase1-harvest-seed-3000001"
python3 experiments/inkling_learning_study.py --analyze-only --accept-pilot \
  --seeds 3000001 --directions station_to_overfolder sham_stationary_h40 \
  --arms fresh_obs_notes no_memory frozen_notes_h40 \
  --runs "$harvest" --out "$harvest/analysis"
```
