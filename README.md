# LLM Poker Lab

A controlled lab for measuring how language models play six-handed no-limit Texas hold'em, and above all **how they learn**: whether a model gets better at a table as it sees more hands, what kind of memory or training makes that happen, and what it costs.

**[Open the interactive hand-history notebook](docs/inkling-notebook.html)** to replay the overnight games, try training examples and compare the original and tuned Inkling. From a checkout, open the HTML file directly in your browser.

## Why

Language models can describe poker strategy fluently; whether that turns into winning play is an open question (see [related papers](docs/papers.md)). Poker is a good test because it needs probabilistic judgment, reading opponents, remembering what matters, and adapting, all under hidden information. The lab's goals:

1. **Understand how models learn** (the central question): within a session (notes, statistics, adapting to an opponent who adjusts), across sessions (persistent profiles), and through training (fine-tuning). Which of these turns experience into better play?
2. **Find what explains a model's results**, not just who wins: computation (facts, odds), opponent information (notes, statistics, accurate profiles), bet sizing, thinking, and the harness around the model.
3. **Measure decisions, not luck**: paired deals, all-in luck removal, and grades of each decision against the best available choice.
4. **Use opponents with known answers**: scripted bots whose exploits are written down, plus a tuned-bot ceiling, so a model's "read" can be checked.
5. **Report cost beside strength**, and keep everything replayable.

Details: [design](docs/design.md).

## What we know so far

**Inkling 2 Mini (`thinkingmachines/Inkling-2-Mini:peft:65536:free`) is the current workhorse model** across cloud Tinker `:free` (`$0.00`, `0%` Mac GPU) and local GGUF serving. See the current architecture & `v5` Hugging Face release plan in [docs/v5-hf-release-and-learning-architecture.md](docs/v5-hf-release-and-learning-architecture.md).

### December 2026 Breakthroughs (Canonical `v3`/`v4`, Raw-Card Perception, Multi-Seed In-Game Learning & `v5` Pipeline)

- **Canonical `SFT v3` / `GRPO v3` / `GRPO v4` broke the self-distillation ceiling (`$0.00` Tinker spend):** Distilling `Qwen3-32B-AWQ` solver-verified traces (`SFT v3`) led static PokerBench (`46.7%` `n=120` / `60.0%` `first40`, `-34.9%` 6-max EV cost). `GRPO v3` slashed 6-max EV cost by **`-55.8%`** (`789.72 bb/100`, `+257.7 bb/100` luck-adjusted vs Base). `GRPO v4` became our first RL model to beat Base on **both** held-out PokerBench (`45.8%` vs `44.2%`) and 3/3 6-max seeds (`+155.0 bb/100` winning session on seed `9100001`). [Canonical v3](results/30-canonical-v3/REPORT.md) · [Canonical v4](results/31-canonical-v4/REPORT.md)
- **Myth busted — Inkling-2-Mini hits `100.0%` (`50/50`) on raw-card straights and `100.0%` (`15/15`) on flushes with ZERO `decision_aids`:** The old `0/20` straight failure on Step 140 was caused by `reasoning_effort=none` plus Step 140's anti-straight training shortcut ([audit](docs/step140-straights-data-audit.md)). Enabling `<think>` (`effort=0.2`) alone lifted untuned Base to `19/20` (`95.0%` overall), while training exclusively with `decision_aids` caused `SFT v3` to regress (`90.7%`). Teaching a compact card-carrying fixed-order `A..2..A` scan (`raw-scan-sft-v2`, unpacking BPE-fused broadway tokens like `Td`/`Qd`/`Kd`/`Jh`) achieved **`137/140` (`97.9%`)** overall, **`40/40` (`100%`)** on `best_five_40`, **`50/50` (`100%`)** on all made straights, **`0/40` (`0%`)** near-miss false positives, and **`15/15` (`100%`)** on flushes on a normal direct prompt with **42% fewer tokens** than Base (`270.9` vs `468.3`). [Stage 1 report](results/32-raw-hand-reading-sft/REPORT.md)
- **Multi-seed proof of in-game learning (`60` paired 120-hand sessions, `7,200` hands, `Base` vs `GRPO v3` on Tinker `:free`):** Stale frozen notes (`frozen_notes_h40`) were the **worst arm on decision regret in all 4 model × switch conditions**. Active evidence beat stale notes by **`-272.7 bb/100` `[-507.9, -11.2]`** (`Base`, `sliding_tracker`) and **`-213.9 bb/100` `[-266.9, -160.9]`** (`Base`, `fresh_obs_notes`), and **`-279.3` / `-282.8 bb/100`** on `GRPO v3`; on `overfolder_to_station`, `GRPO v3` + `sliding_tracker` swept **`3/3` seeds** over `no_memory` by **`+214.5 bb/100` `[+169.1, +260.7]`** luck-adjusted (`+320.4` vs `+105.8`). However, style analysis uncovered **`GRPO v3`'s postflop passivity leak (`AF = 0.22`, `67.8%` river / `78.9%` turn `missed_bet + missed_raise`)**, traced to `SFT v3` dropping `91.4%` of `raise_to` candidates (`6.5%` `raise_to` share). [Step 2 report](results/33-switching-learning-tinker/REPORT.md)
- **Completed & Staged — Unified `v5` Hugging Face Release Candidate (`SFT v5.1` + `GRPO v5`, `LoRA r=32`, `$0.00` Tinker `:free`):** Warm-starting from `raw-scan-sft-v2` with `100%` pure unguided `Qwen/Qwen3-32B` (BF16) solver-verified poker traces (`25.6%` `raise_to`, `0%` test leakage) + `v2.1` raw-card replay + belief calibration (`SFT v5.1`, new River EV record `301.46 bb/100`), followed by 24 steps of mixed-reward RL (`GRPO v5`), set **new all-time lab records** across the board: **`597.67 bb/100`** 6-max combined EV cost (`-66.5%` vs Base, `-24.3%` vs `GRPO v3`), **`220.68 bb/100`** turn EV cost, **`-25.56 bb/100`** luck-adjusted (`+296.7` vs Base, `88.3%` valid CoT), **`137/140` (`97.9%`)** raw-card hand reading (`50/50` straights, `0/90` FPs with zero `decision_aids`), **5× aggression recovery** on `SwitchingBot` (`AF 0.22 → 1.09`, `+181.0 bb/100` luck-adj, **`1.00`** sham belief calibration, `0.02%` fallback rate), and **`-72.0 bb/100`** across 100 live hands vs 200bb **Slumbot** (`+745.5 bb/100` vs Base, `0` errors/fallbacks/illegals). PEFT + verified GGUF (`largest_relative_error = 0.000757`) staged locally for HF release. [v5 Report](results/34-v5-eval/REPORT.md) · [v5 Architecture](docs/v5-hf-release-and-learning-architecture.md)
- **Cloud-backed 200bb Heads-Up Arena:** Playable & spectatable live web UI (`experiments/headsup_server.py`, `experiments/headsup_web.html`) wired directly to Tinker `:free` checkpoints (defaulting to **`grpo_v5`**) with full `<think>` replay.

### Earlier November 2026 Studies (Historical Context)

- **November 22 own-choice study (`7.7h`, `$0` API fees):** Updating reads beat freezing them in both switch directions and both samples; recent counts plus a calculator performed best among the four main setups; cross-session notes and test bets had no clear overall benefit. [Plain-language findings](results/12-inkling-own-choice/takeaways.md) · [Full results](docs/results.md)
- **Sessions 001–005 (zero-CoT river adapter lineage, retired):** Step 140 improved pricing on river drills but failed raw straights (`0/20`) due to zero-CoT + missing straights in training; verified showdown hints saved `+1.70 bb/decision`. [Session 001 audit](results/15-inkling-audit/report.md) · [Best-five test](results/21-inkling-best-five/report.md) · [Session 005](results/22-inkling-session-005/report.md)
- **Earlier API results:** Facts, opponent profiles and sizing rules helped DeepSeek and GLM; GLM's apparent learning gain failed replication; Qwen's local pilot did not show adaptation. [Results archive](docs/results.md)

![The spectator table: DeepSeek playing six-handed with the session statistics panel open](docs/images/spectator-table.png)

## Quick start

The lab uses Rust. OpenRouter reads credentials from `OPENROUTER_API_KEY` or a git-ignored `.openrouter-api-key`.

```sh
cargo test                                                    # engine, protocol, analysis (no API calls)
cargo run -- 6 100 42 /tmp/poker-run                          # scripted six-seat session, no model
cargo run --release -- openrouter examples/1-pilots/pilot.json runs/my-pilot          # one model session
cargo run --release -- batch examples/6-lineup/deepseek-none.json runs/my-batch       # a parallel batch
cargo run --release -- analyze runs/my-batch --turn           # style, win rates, luck removal, grades
cargo run --release -- compare runs/a runs/b --seat 0 --turn  # arms of several runs side by side
cargo run --release -- catalog runs > results/runs.csv        # one row per run
cargo run --release -p poker-table                            # watch a model play (add --mock for free)
```

### Play with a local model

With Inkling loaded in `llama-server` on port 9932, run one six-hand orbit. The model writes notes after hands three and six.

```sh
cargo run --release -- openrouter examples/10-inkling/smoke-answer-only.json runs/my-inkling-smoke
```

The session CLI and batch pilot accept `local_port` and use the server's model alias. Local requests go directly to loopback without an API key. The lab sends temperature 0 for reproducibility. Token usage and request limits still apply. Each new session starts with empty notes. Qwen/Pi on port 9931 remains available through `examples/9-local-pi/smoke.json`.

Inkling's `local_json_prefill` option starts a JSON answer directly so reasoning does not consume the short answer limit. To repeat the small river pilots:

```sh
POKER_MODEL=inkling-2-mini POKER_MODEL_URL=http://127.0.0.1:9932/v1/chat/completions \
  POKER_TEMPLATE_KWARGS='{"reasoning_effort":"none"}' POKER_JSON_PREFILL=1 \
  POKER_KEEP_PRIOR_ON_NOTE_FAILURE=1 \
  python3 -B experiments/local_suite.py runs/inkling-local-suite-new
```

To repeat the overnight study in a new directory, or resume it using the same directory:

```sh
python3 -B experiments/run_inkling_overnight.py runs/my-inkling-overnight results/my-inkling-overnight
```

The supervisor keeps the Mac awake and saves each response for recovery. The report marks whether the study completed. Full command reference: [methods](docs/methods.md).

The own-choice study is **complete**. `python3 -B experiments/run_inkling_own_choice.py` only prints its offline plan. Inference requires `--execute`; repeating the study needs fresh output directories. [Results and data](results/README.md).

## Repository map

| Path | What |
| --- | --- |
| `src/` | The lab: engine, bots, model agent, worker supervision, batches, analysis, graders |
| `table/` | The spectator table (separate workspace crate) |
| `examples/<topic>/` | Every config that was run, grouped by topic |
| `runs/<topic>/` | Raw run data (git-ignored, about 3.5 GB; private: contains seeds and hidden cards) |
| `results/` | Small, readable outputs kept in git: run catalog, analyses, comparisons |
| `docs/` | [v5 architecture](docs/v5-hf-release-and-learning-architecture.md), [design](docs/design.md), [methods](docs/methods.md), [results](docs/results.md), [model input](docs/model-input.md), [table](docs/table.md), [papers](docs/papers.md), [live table runbook](docs/live-table-and-release-runbook.md) |
| `ROADMAP.md` | Current goals, completed milestones, active `v5` HF release pipeline |

Recent result directories (Dec 2026): `30-canonical-v3`, `31-canonical-v4`, `32-raw-hand-reading-sft`, `33-switching-learning-tinker`, `34-v5-eval`. Full index in [results/README.md](results/README.md). Earlier historical topics: `1-pilots` through `29-canonical-v2`.
