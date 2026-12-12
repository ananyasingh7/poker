# Roadmap

*Updated: 2026-12-12.* Full current architecture and experimental results: [v5 HF Release & Learning Architecture](docs/v5-hf-release-and-learning-architecture.md) · [v5 Release Gate Report](results/34-v5-eval/REPORT.md) · [Results Index](results/README.md).

## Current Goals

1. **Understand in-game learning:** Prove whether and how `Inkling-2-Mini` adapts across hands during a live poker session (recent HUD stats vs self-written notes vs stale notes vs no memory).
2. **Release a standalone Hugging Face poker model (`v5`):** Fine-tune `Inkling-2-Mini` to play tight-aggressive, leak-resistant poker from **raw cards** (no `decision_aids` crutch required) while adapting cleanly to opponent tendencies.
3. **Test live against elite human poker players:** Deploy the released `v5` checkpoint in our 200bb Heads-Up Arena (`experiments/headsup_server.py`) and evaluate both win rate and real-time adaptation.

## Completed Milestones (Nov–Dec 2026)

- [x] **Canonical `poker_action_v2` neuro-symbolic contract & Rust/Python parity** (`experiments/canonical_schema.py`, `src/scaffold.rs`).
- [x] **Canonical `SFT v3` / `GRPO v3` / `GRPO v4` (`$0` Tinker `:free` + Colab Pro `Qwen3-32B`):** Cut 6-max EV cost by `-55.8%` (`GRPO v3`) and beat Base on both PokerBench (`45.8%`) and 3/3 6-max seeds (`GRPO v4`). [v3](results/30-canonical-v3/REPORT.md) · [v4](results/31-canonical-v4/REPORT.md)
- [x] **Cloud-backed 200bb Heads-Up Arena Web UI** (`experiments/headsup_server.py`, `experiments/headsup_web.html`, live spectating + `<think>` replay).
- [x] **Stage 1 — Raw-Card 7-Card Hand Reading Without `decision_aids`:** Built card-carrying fixed-order `A..2..A` scan (`raw-scan-sft-v2`) achieving **`50/50` (`100%`)** straights, **`15/15` (`100%`)** flushes, **`0/40`** near-miss false positives, and **`137/140` (`97.9%`)** overall on direct prompts at `-42%` tokens (`$0` Tinker). Patched `v2.1` (`groups:` + balanced `trips`). [Report](results/32-raw-hand-reading-sft/REPORT.md)
- [x] **Step 2 — Multi-Seed `SwitchingBot` In-Game Learning Study (`60` paired sessions, `Base` vs `GRPO v3` on Tinker `:free`):** Proved statistically significant in-game adaptation (`-273` to `-283 bb/100` vs stale frozen notes; `+214.5 bb/100` `3/3`-seed sweep from `sliding_tracker` on `GRPO v3`), and diagnosed `GRPO v3`'s `AF = 0.22` passivity leak (`6.5%` `raise_to` share in `SFT v3`). [Report](results/33-switching-learning-tinker/REPORT.md)

## Completed Milestone: Step 3 (`v5` Hugging Face Release Candidate)

- [x] Build leak-free 3,830-candidate `v5` distillation corpus (`57.4%` `raise_to`, 50% raw-card / 50% canonical, `0%` test overlap) + `v2.1` raw-card scan module (`1,836` examples).
- [x] **Colab Pro A100 BF16 `Qwen/Qwen3-32B` distillation** (`1,789` verified traces; VM terminated cleanly, `151.49 CU` remaining).
- [x] **Warm-started pure-unguided `SFT v5.1`** (`2,104` rows, `LoRA r=32`, `$0` Tinker): `96.4%` (`50/50` straights) raw-card + all-time River EV record (`301.46 bb/100`).
- [x] **Mixed-reward `GRPO v5`** (`24` steps from `SFT v5.1`, `$0` Tinker): **all-time lab record 6-max EV cost (`597.67 bb/100`, `-66.5%` vs Base)**, turn cost (`220.68 bb/100`), luck-adjusted (`-25.56 bb/100`, `+296.7` vs Base), `88.3%` valid CoT.
- [x] **Full Release Gate Audit** ([Report](results/34-v5-eval/REPORT.md)): Raw-Card 140 **`137/140 (97.9%)` / `50/50` straights**; 30-session `SwitchingBot` **`AF = 1.09`** (5× fix), **`+181.0 bb/100`** luck-adj, **`1.00`** belief calibration, `0.02%` fallback; live 100-hand **Slumbot 200bb HUNL** **`-72.0 bb/100`** (`+745.5` vs Base, `0` err/fb/illegal); PokerBench `n=120` `41.7%` exact / `51.7%` type (`0` errors, honest `-2.5%` trade-off vs Base `44.2%`).
- [x] **PEFT + verified GGUF (`289/289` checks, `0.000757` max rel err) staged locally** via `experiments/package_hf_release.py` and registered as default `grpo_v5` in `experiments/headsup_server.py`.
- [ ] **Next:** Confirm HF repo & publish weights (or optional PB120-boosted `v5.1` RL pass if desired) and run live 200bb Heads-Up matches against elite human poker players.

---

## Historical Archive (Nov 2026)

**Protocol update.** The historical exam is now a regression check. All 48 pricing cases occurred in training. Earlier Session 001/002 audit context is in [results/15-inkling-audit/report.md](results/15-inkling-audit/report.md).

## Earlier Research Plan (Nov 2026)

- **Current model:** Inkling 2 Mini IQ4_NL, running locally on port 9932. Qwen/Pi, GLM and DeepSeek remain historical comparisons.
- **Built:** a verified six-seat poker engine, scripted opponents, model players, notes and action counts, resumable experiments, decision grading and a spectator table.
- **Latest finding:** updating reads beat freezing them in own-choice games, in both switch directions and both samples. Recent counts plus a calculator performed best among the four main setups; that version uses code for both steps. These comparisons are descriptive.
- **Still open:** a calculator alone missed the predeclared success rule. Keeping notes across sessions and occasional test bets had no clear overall benefit. General learning at a six-seat table and fine-tuning gains remain unproven.

The latest run finished all sections in 7.7 hours: 32 main and 32 fresh-repeat games across six versions, 12 memory identities, 512 exam questions, scarce-evidence and gradual-change tests, and 400 seeds across five code-only policies. [Plain-language findings](results/12-inkling-own-choice/takeaways.md), [detailed report](results/12-inkling-own-choice/summary.md), [data index](results/README.md).

## Earlier assisted-player proposal

**Build an assisted Inkling player, then identify what still needs training.** No new run or training is scheduled.

Supply reliable hand facts, recent counts and calculated chip values, then let Inkling choose. Use the code-only counts-plus-calculator player as the reference. The full assisted combination still needs testing in sequential play.

The completed study compared these versions, plus two that froze their reads before the opponent changed:

| Version | What changes |
| --- | --- |
| Current setup | Inkling reads the opponent and chooses the bet |
| Calculator only | Keep Inkling's read; code chooses the bet with the higher expected payoff |
| Counts only | Supply a fold estimate from recent action counts; Inkling chooses the bet |
| Both | Supply the count-based estimate and let the calculator choose the bet |

Each version's bets determined which opponent responses it saw. The fresh repeat used the same fixed comparison, not a winner selected from the first sample.

Priorities:

1. **Reliable help first.** In the limited betting exam, supplied chip values eliminated errors. A rule alone did not reliably fix them.
2. **Memory that can change its mind.** Across-session notes had mixed results. Compare recent evidence against stale notes rather than assuming more memory helps.
3. **Small fine-tuning pilot later.** Target repeatable residual mistakes and use untouched evaluation groups. The exam split accidentally separated bluff-threshold margins as well as board ranks; balance fresh groups before training. Keep the completed study's original split unchanged.

## Learning track

1. **Within-session adaptation.** Controlled Inkling test passed; fresh reads also beat frozen reads in own-choice play, descriptively, in both directions and samples.
2. **Across-session memory.** Completed across 12 identities; no clear overall benefit. Stable and changing opponents differed, with only three identities per condition.
3. **Fine-tuning.** Train on decisions with justified labels, then compare the trained and original models on held-out data. Open.
4. **Full-table transfer.** Check whether gains survive harder opponents and six-seat play. River drills supply hand strength and use simple opponents; that help must be accounted for.

Earlier GLM learning hints failed replication. Qwen's local pilot did not show reliable adaptation. The old five-point percentage response format could distort reads; new tests use ordinary numeric percentages. [History and correction](docs/results.md)

## Other open work

- Human play through the spectator table.
- Broader local-model selection beyond the Session 001 spectator preset.
- Compare direct model calls with the Pi agent harness on the same deals.
- Real mixed-model tables, with separate settings for each model.
- Harder opponents, including opponents that adjust to the model's play.
- Better grading before the river; river grades are exact and turn grades approximate under the lab's opponent assumptions.
- Host-owned inference proxy and stronger isolation for third-party players.
- Engine reference histories, an independent evaluator comparison and a PokerStars-style export.
- More than six concurrent subprocess sessions, Linux coverage and hand-level recovery for full-table runs. The standalone overnight runner already saves each request.

## Decisions on record

- Rust powers the engine, lab CLI and spectator table. Python runs the standalone river experiments.
- Inkling is the current workhorse. Local tests use temperature 0, ordinary numeric percentages and the native JSON answer prefix. See each saved protocol for exact settings.
- Local API fees are $0; runtime, output limits and failures are still recorded. Paid runs need a stated budget and cap.
- Fresh test seeds and an independent comparison are required for new claims. Test hands and hidden grading answers never enter notebooks.
- The overnight data separates training candidates from evaluation histories. Fine-tuning must preserve that separation.
- API studies used low-effort thinking, structured profiles and varied bots where their configs specify them. Those settings remain part of the historical results.
- The spectator table uses the sharp sizing rule. River and turn graders consider both orders of an opponent's cards.
- Account privacy settings stay unchanged; models blocked by those settings remain out of scope.
