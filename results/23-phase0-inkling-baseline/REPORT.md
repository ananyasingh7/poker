# Phase 0 straights diagnostic (4 arms, local only)

Source: `experiments/inkling_phase0_diag.py straights` (merged in t_62790ae8). The run was executed by the orphaned harness of cancelled task t_580ef87c (pid 3013), which completed all 416 rows (104 frozen cases x 4 arms). Its journal and summary are copied here unchanged (`straights/`). Zero API spend: all inference was a local llama-server on 127.0.0.1.

Weights: base = Inkling-2-Mini-IQ4_NL; step140 = base + Step 140 adapter (sha256 47ab19d1..., matches `results/14-inkling-finetuning/sha256.json`). Reasoning: `none` = thinking off; `low` = `reasoning_effort=low`, thinking on.

## Per-arm results (104 cases; 36 straight cases)

| Arm | Valid JSON | Category correct (all) | Best-five correct | Fully correct | Straight category correct | Straight fully correct | Mean latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base_low | 104/104 | 99 | 97 | **94** | **34/36** | **29/36** | 14.2 s |
| base_none | 99/104 | 37 | 24 | 17 | 14/36 | 6/36 | 1.5 s |
| step140_low | 102/104 | 56 | 23 | 19 | 2/36 | 2/36 | 1.9 s |
| step140_none | 103/104 | 56 | 20 | 17 | 0/36 | 0/36 | 1.8 s |

Step 140 arms collapse to `high_card` on straights (step140_none predicted high_card 31 times overall; straights were never named). Example (step140_none): board/hole with 9d-Ts-Jd-Qh-Kh available, answered `high_card` for a hand containing a straight.

## Verdict

**The straights failure is not a reasoning-format problem. It is a weights/capability problem introduced by the Step 140 adapter.**

- Same launcher, same reasoning settings: base_low solves straights 29/36 and step140_low solves them 2/36. The format is held constant, so the gap is the weights.
- Turning thinking on rescues the base model (base_none 6/36 -> base_low 29/36), so base has the capability when it reasons. Step 140 does not benefit from thinking (2/36 with it, 0/36 without).
- Base without reasoning is also weak (6/36), so the straight-detection skill itself is shallow without reasoning; the adapter removed the part that worked.

## Caveats

- `reasoning_tokens` is reported as 0 by the server usage field for every arm, so reasoning content was not measured directly. Thinking is inferred from latency (~14 s base_low vs ~1.5 s non-thinking) and from the finish/answers. Raw reasoning was not retained in the journal.
- 36 straight cases per arm; differences (29 vs 2) are large relative to that size, but this is one seed/temperature 0 and one hand distribution (40 best-five deals + 64 Session 004 dev hands).
- Other categories were not the subject; overall numbers are shown for context only.

## Next step

Diagnose the adapter, not the prompt: check whether Step 140 training data contains straights or teaches a shortcut (the earlier audit found the board-rank shortcut in results/15-inkling-audit). A reasoning-format change will not fix this.
