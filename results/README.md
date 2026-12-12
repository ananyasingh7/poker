# Results data

Small, readable outputs of the runs in `runs/` (which is git-ignored and private). Regenerate with the commands below; interpretation is in [docs/results.md](../docs/results.md).

| File | Made by |
| --- | --- |
| `runs.csv` | `poker-lab catalog runs > results/runs.csv`: one row per run or batch (model, thinking, help, seeds, completion, requests, reported cost) |
| `1-pilots/ceiling-*.json`, `bench-subprocess-v1.json` | `poker-lab ceiling`, `poker-lab bench` |
| `2-thinking-off/*.txt`, `3-qwen/*.txt`, `4-table/*.txt` | `poker-lab analyze runs/<topic>/<run>` (`memory-budget-v1.txt` includes learning curves) |
| `5-thinking-low/comparison.{md,json}` | `poker-lab compare runs/5-thinking-low/thinking-low-* --seat 0 --turn --save ...` |
| `6-lineup/comparison.{md,json}` | `poker-lab compare` over `runs/6-lineup/` (fresh-* and lineup-* batches) `--seat 0 --turn --save ...` |
| `7-glm-varied/comparison.{md,json}` | `poker-lab compare runs/7-glm-varied/{none,facts,oracle,stats-sharp,stats-hint,facts-stats-sharp,notes-every5,both-every5,deepseek-anchor-none}-v1 --seat 0 --turn --save ...` |
| `8-glm-learning/notes-vs-oracle-v1.txt` | `poker-lab analyze runs/8-glm-learning/notes-vs-oracle-v1 --turn` (the pre-registered test, results §8) |
| `7-glm-varied/ceiling-{varied,fixed}-v1.json` | `poker-lab ceiling current 8 40 OUT [--varied] --check-seeds 21-40 --check-seat 0` |
| [9-local-pi/river-switch-v1.json](9-local-pi/river-switch-v1.json) | Two river-switch sessions, checkpoint notes, probe actions and scores, plus the exploratory excerpt test |
| [9-local-pi/river-switch-hands-v1.json](9-local-pi/river-switch-hands-v1.json) | The 32 synthetic river hands and all eight notebook updates, in play order |
| [9-local-pi/read-then-bet-v1.json](9-local-pi/read-then-bet-v1.json) | Four controlled histories, saved design, predictions, decisions, 96 observed bets and 32 notebook updates |
| [9-local-pi/read-then-bet-controls-v1.json](9-local-pi/read-then-bet-controls-v1.json) | Exploratory probability, payoff and reader-prompt controls |
| [10-inkling/suite-v1.json](10-inkling/suite-v1.json) | Inkling table checks, switch drills, notebooks, fixed observation histories and corrected numeric reader replay |
| [10-inkling/comparison-v1.json](10-inkling/comparison-v1.json) | Qwen/Inkling scores with probability-grammar and runtime caveats |
| [11-inkling-overnight/takeaways.md](11-inkling-overnight/takeaways.md), [summary.md](11-inkling-overnight/summary.md), [analysis.json](11-inkling-overnight/analysis.json) | Completed overnight briefing, full study and uncertainty estimates |
| [11-inkling-overnight/protocol.json](11-inkling-overnight/protocol.json), [registered-seeds.json](11-inkling-overnight/registered-seeds.json) | Plan and independent histories fixed before the main run |
| `11-inkling-overnight/{tape,checkpoint,controlled_probe}.json` | Observed responses, notebooks, estimates, choices and exact grades from 96 histories; comparison rows are not independent games |
| `11-inkling-overnight/{online_hand,online_note}.json` | Decisions and notes from the 24 paired own-choice games |
| `11-inkling-overnight/{count_diagnostic,bet_diagnostic,training-candidates}.json` | Skill questions, labels and training candidates; each record preserves its split |
| [11-inkling-overnight/audit-v1.json](11-inkling-overnight/audit-v1.json), [progress.json](11-inkling-overnight/progress.json) | Independent check of the reported totals and final completion status |
| [12-inkling-own-choice/takeaways.md](12-inkling-own-choice/takeaways.md), [summary.md](12-inkling-own-choice/summary.md), [analysis.json](12-inkling-own-choice/analysis.json), [extra-analysis.json](12-inkling-own-choice/extra-analysis.json) | Reviewed findings, automatic report, paired game comparisons, memory and exam results |
| `12-inkling-own-choice/{protocol,registered-seeds,extra-registration,source-manifest,completion,progress}.json` | Original plan, seed/split registration, executed source hashes and completion |
| `12-inkling-own-choice/hand.json.gz`, `baseline_game.json.gz` | Losslessly compressed decisions and code-only trajectories, with sizes and SHA-256 hashes in `data-manifest.json` |
| `12-inkling-own-choice/{note,episode,memory_hand,memory_note,memory_episode,exam,training-candidates}.json` | Notebooks, finished games, cross-session decisions and skill questions; only exam development groups enter training candidates |
| [12-inkling-own-choice/audit.json](12-inkling-own-choice/audit.json) | Independent grading and matching checks, failure accounting and the exam split caveat |
| [14-inkling-finetuning/](14-inkling-finetuning/), [15-inkling-audit/report.md](15-inkling-audit/report.md) | Session 001 river fine-tune (Step 140) and transfer/leakage audit |
| [16-inkling-session-002/report.md](16-inkling-session-002/report.md) – [22-inkling-session-005/report.md](22-inkling-session-005/report.md) | Sessions 002–005 zero-CoT river drills, best-five straight test (`0/20`), and verified showdown value (`+1.70 bb/decision`) |
| [24-switching-learning-v3/REPORT.md](24-switching-learning-v3/REPORT.md) | Single-seed (`3000001`) local GGUF `SwitchingBot` 5-arm pilot on Base Inkling |
| [26-phase2-cot-sft-v1/REPORT.md](26-phase2-cot-sft-v1/REPORT.md) – [29-canonical-v2/REPORT.md](29-canonical-v2/REPORT.md) | Phase 2 CoT SFT, canonical `poker_action_v2` baselines, `SFT v1`/`v2`, and `GRPO v1`/`v2` self-distillation ceiling |
| [30-canonical-v3/REPORT.md](30-canonical-v3/REPORT.md) | `Qwen3-32B` distilled `SFT v3` (`46.7%` PB120) and `GRPO v3` (`-55.8%` 6-max EV cost, `+257.7 bb/100` luck-adjusted) |
| [31-canonical-v4/REPORT.md](31-canonical-v4/REPORT.md) | Mixed PokerBench + 6-max `GRPO v4` (`45.8%` PB120, sweeps `3/3` 6-max seeds vs Base) |
| [32-raw-hand-reading-sft/REPORT.md](32-raw-hand-reading-sft/REPORT.md), [summary.json](32-raw-hand-reading-sft/summary.json) | Stage 1 raw-card hand-reading without `decision_aids`: `raw-scan-sft-v2` hits `137/140` (`97.9%`), `50/50` (`100%`) straights, `15/15` flushes, `0/40` near-miss FPs at `-42%` tokens |
| [33-switching-learning-tinker/REPORT.md](33-switching-learning-tinker/REPORT.md) | Step 2 + `v5` follow-up multi-seed (`3000001..3000003`) `SwitchingBot` learning study: `90` paired 120-hand sessions (`Base` vs `GRPO v3` vs `GRPO v5` on Tinker `:free`), stale-note penalty, `GRPO v3` passivity diagnosis (`AF = 0.22`), and `GRPO v5` 5× aggression & `100%` belief calibration fix (`AF = 1.09`, `+181.0 bb/100`) |
| [34-v5-eval/REPORT.md](34-v5-eval/REPORT.md), [release-gates/](34-v5-eval/release-gates/) | Canonical `v5` (`SFT v5.1` + `GRPO v5`, `LoRA r=32`, `$0` Tinker): all-time record 6-max EV (`597.67 bb/100`, `-66.5%`), `137/140 (97.9%)` / `50/50` raw-card straights, `-72.0 bb/100` 100-hand Slumbot HUNL (`0` err/fb), verified GGUF (`0.000757`), and staged HF release gates |

Full table histories and private model traces stay under `runs/`.

Export a completed local suite with `python3 -B experiments/export_local_suite.py SUITE_DIR SMOKE_DIR JOURNAL_DIR results/10-inkling`. The legacy five-point reader grammar can distort percentages; its outputs do not establish reader accuracy. The numeric replay allows ordinary percentages.

The overnight supervisor is `experiments/run_inkling_overnight.py RUN_DIR RESULT_DIR`. It keeps the Mac awake and resumes from the request cache after bounded retries. The final export includes observations, notes, reads, decisions, exact grades and separate training candidates. Raw replies and the recovery database stay in `runs/`. The report labels incomplete runs and does not claim a measured fine-tuning benefit.

The own-choice study uses `experiments/run_inkling_own_choice.py`; without `--execute` it only prints the plan. The original executed code and protocol are preserved by the source manifest. The protocol's status describes preparation; `progress.json` and `completion.json` record the finished run. The automatic `summary.md` is supplemented by the reviewed `takeaways.md` and independent audit. Uncompressed originals and raw requests remain under ignored `runs/`.

Read the published large datasets with Python's `json.load(gzip.open(path, 'rt'))`. Compression changes no records or split assignments. The exam split is imbalanced; its development and evaluation accuracies should not be treated as a clean generalization comparison. This study did not train a model.
