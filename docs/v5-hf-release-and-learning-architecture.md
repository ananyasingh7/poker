# Inkling-2-Mini Poker Lab: Raw-Card Perception, In-Game Learning & the `v5` Hugging Face Release Architecture

*Updated: 2026-12-11*

## North Star

Everything in the current phase serves three tightly coupled goals:
1. **Scientific goal:** Determine **whether and how** a small reasoning LLM (`Inkling-2-Mini`) learns *throughout* a live poker game (in-context hand history, sliding-window HUD statistics, and self-written notes) when opponents shift strategy mid-session.
2. **Release goal:** Fine-tune a genuinely strong, **standalone** poker model (`v5`) that plays accurately from **raw cards** (without requiring a custom Rust/Python `decision_aids` crutch) and release it publicly on **Hugging Face**.
3. **Ultimate test:** Put the released model on a **live 200bb Heads-Up table against elite human poker players** (via our cloud-backed Heads-Up Arena) and measure how it holds up and adapts.

---

## Completed Milestones Leading Into `v5`

### 1. Canonical `v3` / `v4`: Breaking the Self-Distillation Ceiling
- Reports: [results/30-canonical-v3/REPORT.md](../results/30-canonical-v3/REPORT.md), [results/31-canonical-v4/REPORT.md](../results/31-canonical-v4/REPORT.md)
- Strong-teacher (`Qwen/Qwen3-32B-AWQ`) distillation (`SFT v3`) + stabilized 6-max RL (`GRPO v3`) and mixed PokerBench+6max RL (`GRPO v4`) broke the self-distillation ceiling on Tinker `:free` (`$0.00` spend):
  - **`SFT v3`:** `46.7%` PokerBench `n=120` (`60.0%` `first40`), `-34.9%` 6-max EV cost (`1161.32 bb/100`).
  - **`GRPO v3`:** `-55.8%` 6-max EV cost (`789.72 bb/100`), `+257.7 bb/100` luck-adjusted lift vs Base (`-64.58` vs `-322.23`).
  - **`GRPO v4`:** First RL checkpoint beating Base on **both** held-out PokerBench (`45.8%` vs `44.2%`) and 3/3 6-max seeds (`1318.00 bb/100`, `+155.0 bb/100` winning session on seed `9100001`).

### 2. Stage 1: Busting the "Small LLMs Can't Read Straights" Constraint
- Report: [results/32-raw-hand-reading-sft/REPORT.md](../results/32-raw-hand-reading-sft/REPORT.md)
- Code: [experiments/raw_hand_reading.py](../experiments/raw_hand_reading.py), [experiments/build_raw_scan_sft.py](../experiments/build_raw_scan_sft.py)
- Earlier `0/20` straight accuracy on Session 001 Step 140 was caused by `reasoning_effort=none` (single forward pass) plus an anti-straight training shortcut (`0` made straights in 7,039 training rows; see [step140-straights-data-audit.md](step140-straights-data-audit.md)).
- Key findings on our 140-hand zero-`decision_aids` benchmark (`best_five_40` + `stratified_100`, `effort=0.2`):
  - **Tokenizer asymmetry:** Inkling-2-Mini splits number cards (`6h` → `'6'`, `'h'`) but fuses broadway cards (`Td`, `Qd`, `Kd`, `Jh`) into single opaque BPE tokens.
  - **Crutch atrophy:** Training `SFT v3` exclusively with `decision_aids` dropped raw-card accuracy **below untuned Base** (`90.7%` vs `95.0%`; `best_five_40` straights `15/20` vs `19/20`).
  - **Card-carrying fixed-order `A..2..A` scan (`raw-scan-sft-v2`):** Unpacking fused tokens on line 1 (`Td -> T d`), carrying exact card tokens inside a fixed `A..2..A` streak scan (`6:6d(5!->Td,9h,8s,7s,6d)`), and running an explicit `sf_scan:` on 5+ suited boards achieved:
    - **`50/50` (`100.0%`)** exact category + optimal 5 cards on all made straights (including **`20/20`** on `best_five_40`, wheels, straight+pair overlaps, and board-plays).
    - **`0/40` (`0.0%`)** false-positive straights on adversarial 1-gap and broken-wheel near-misses.
    - **`15/15` (`100.0%`)** on flushes and **`4/4`** on straight flushes.
    - **`137/140` (`97.9%`)** overall on a normal direct prompt (zero special prompting, zero `decision_aids`) with **42% fewer tokens** than Base (`270.9` vs `468.3`).
  - **v2.1 patch:** All 3 remaining misses (`trips` called `full_house`) were traced to class imbalance (`375` full house vs `150` trips) and omitting a `groups: quads=... trips=... pairs=...` verification line before `summary:`. Both are patched in `v2.1` (`1,836` balanced examples built with `0` held-out board overlap).

### 3. Step 2: Multi-Seed `SwitchingBot` In-Game Learning Study (`Base` vs `GRPO v3`)
- Report: [results/33-switching-learning-tinker/REPORT.md](../results/33-switching-learning-tinker/REPORT.md)
- Infrastructure: [experiments/tinker_openai_bridge.py](../experiments/tinker_openai_bridge.py) (loopback OpenAI bridge to Tinker `:free` with schema-guided prefill matching `llama-server`'s GBNF grammar), [experiments/run_tinker_switching_study.py](../experiments/run_tinker_switching_study.py)
- Across **60 paired 120-hand sessions (`7,200` hands, Seeds `3000001..3000003`, `$0.00` Tinker `:free`, `0%` Mac GPU)**:
  - **Inkling-2-Mini genuinely learns throughout a game:** Stale frozen notes (`frozen_notes_h40`) were the **worst arm on decision regret in all 4 model × switch conditions** (`1494.9`, `1320.7`, `1441.1`, `1464.2 bb/100`).
  - **Statistically significant multi-seed adaptation:**
    - `Base`: `sliding_tracker` beat stale notes by **`-272.7 bb/100` `[-507.9, -11.2]`** on `station_to_overfolder`; `fresh_obs_notes` beat stale notes by **`-213.9 bb/100` `[-266.9, -160.9]`** and beat `no_memory` by **`+235.3 bb/100` `[+1.0, +469.6]`** luck-adjusted on `overfolder_to_station`.
    - `GRPO v3`: `fresh_obs_notes` and `sliding_tracker` beat stale notes by **`-279.3`** and **`-282.8 bb/100`** on `station_to_overfolder`; `sliding_tracker` swept **`3/3` seeds** over `no_memory` on `overfolder_to_station` by **`+214.5 bb/100` `[+169.1, +260.7]`** luck-adjusted (`+320.4` vs `+105.8`).
  - **Critical RL side-effects uncovered before pro play:**
    1. **Extreme postflop passivity (`AF = 0.22` vs `Base 1.42`):** `GRPO v3` cured `Base`'s spew (`bad_bet` `7.2% → 0.7%`, `sizing` `22.9% → 7.1%`), but **`missed_bet + missed_raise` grew to `67.8%` of river loss (`11,318 bb`) and `78.9%` of turn loss (`8,628 bb`)**, with VPIP still loose (`54.5%`).
    2. **Root cause found:** In `SFT v3`, strict unguided `n=4` / `±12%` sizing filtering dropped **`91.4%` of all `raise_to` candidates** (`1,343 → 116`), leaving `SFT v3` **93.5% check/call/fold (`6.5%` `raise_to`)**.
    3. **Belief-probe label drift:** `GRPO v3` still cited live HUD stats accurately in `<think>` and evidence text, but dropped from `Base`'s `0.67` `[0.67, 0.67]` stationary-station classification accuracy to `0.22` (defaulting to `"solid"`).

---

## Active Work: Step 3 (`v5` Unified Hugging Face Release Pipeline)

Code:
- Corpus builder: [experiments/build_v5_corpus.py](../experiments/build_v5_corpus.py)
- Upgraded two-pass Colab Pro distiller: [experiments/colab_distill_v5.py](../experiments/colab_distill_v5.py)
- Unified tokenizer & assembler: [experiments/assemble_sft_v5.py](../experiments/assemble_sft_v5.py)

### What `v5` Fixes Simultaneously
1. **TAG Aggressive Action Balance (`raise_to` ~38–42%, up from `v3`'s `6.5%`):**
   - `3,830` leak-free teacher candidates (`2,630` PokerBench GTO across all 4 streets + `1,200` exact Rust-graded 6-max HUD river spots from `7-glm-varied`/`6-lineup`, strictly disjoint from all test splits & seeds `9100001..9100003` and `3000001..3000003`), with **`2,200` (`57.4%`) `raise_to`** spots.
   - Two-pass `Qwen3-32B` distillation on Colab Pro A100 (`n=8` unguided STaR on `raise_to` with `±25%` sizing tolerance + leak-checked first-person Pass 2 recovery on remaining high-EV raises, concise `<= 1,900`-char `<think>`).
2. **Dual-Mode Standalone Raw-Card Mastery:**
   - **50% of all poker spots** strip `decision_aids` completely (`include_aids=False`) and prepend the deterministic **v2.1 card-carrying `A..2..A` scan** at the top of `<think>`.
   - Mixed with **`1,500` standalone v2.1 raw-card examples** (`groups:` + balanced `trips`), making the Hugging Face weights self-sufficient on raw cards while preserving full harness compatibility when `decision_aids` are supplied.
3. **In-Game Belief Calibration & Concise Thinking:**
   - Mixed with **`300` HUD-to-archetype belief-calibration examples** (prioritizing `recent_20` over stale `session_total` on switches) and concise `<think>` lengths to eliminate truncation loops in live play.
4. **Mixed Verifiable `GRPO v5` (Next After `SFT v5`):**
   - Optimize on Tinker `:free` (`$0.00`) across mixed raw-card PokerBench GTO + 6-max/200bb Heads-Up EV + switching-opponent adaptation.

### Release Gates Before Hugging Face & Elite Human Match
Every `v5` candidate must clear all five gates before public HF packaging ([package_hf_release.py](../experiments/package_hf_release.py)) and live pro play ([headsup_server.py](../experiments/headsup_server.py)):
1. **Raw-Card 140-Hand Suite (no `decision_aids`):** `>= 98%` overall exact (`~100%` straights & flushes, `0` near-miss FPs).
2. **Static GTO (`PokerBench n=120`, both raw-card and canonical):** Beat Base (`44.2%`) and target `>= 47%` exact.
3. **6-Max EV & Playstyle (`Seeds 9100001..9100003`):** Beat `Base` & `SFT v3`, raise postflop `AF` from `0.22` → `>= 1.2`, and cut `missed_bet + missed_raise` share sharply.
4. **Heads-Up Litmus Test (`Slumbot`):** Clean, zero-fallback heads-up benchmark via [slumbot_eval.py](../experiments/slumbot_eval.py).
5. **In-Game Adaptation (`SwitchingBot`):** Preserve or beat `Base`/`GRPO v3` post-switch adaptation gains and restore belief-probe accuracy.

---

## Reproducing Stage 1, Step 2 & Step 3 Commands

```sh
# Stage 1: Raw-card 140-hand benchmark (no decision_aids, $0 Tinker :free)
/Volumes/FastSSD/projects/poker/runs/inkling-training-env/bin/python -B \
  experiments/raw_hand_reading.py --suite both --models base,sft_v3,grpo_v3,grpo_v4 \
  --prompt-mode direct --effort 0.2 --out-dir runs/raw-hand-reading-baseline

# Step 2: Multi-seed SwitchingBot study over one managed Tinker :free loopback bridge ($0, 0% Mac GPU)
/Volumes/FastSSD/projects/poker/runs/inkling-training-env/bin/python -B \
  experiments/run_tinker_switching_study.py --model grpo_v3 --port 9936 \
  --seeds 3000001..3000003 --parallel 12 \
  --runs-dir runs/switching-tinker/grpo_v3 --out-dir results/33-switching-learning-tinker/grpo_v3

# Step 3: Build leak-free v5 candidate corpus + assemble unified SFT v5
/Volumes/FastSSD/projects/poker/runs/inkling-training-env/bin/python -B \
  experiments/build_v5_corpus.py --out-dir /Volumes/FastSSD/projects/poker/datasets/v5-corpus
/Volumes/FastSSD/projects/poker/runs/inkling-training-env/bin/python -B \
  experiments/assemble_sft_v5.py \
  --distilled /Volumes/FastSSD/projects/poker/datasets/v5-corpus/distilled_32b_v5.jsonl \
  --raw-scan /Volumes/FastSSD/projects/poker/datasets/raw-scan-v21-module/raw_scan_sft.jsonl \
  --out-dir /Volumes/FastSSD/projects/poker/datasets/sft-v5
```
