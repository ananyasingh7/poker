# Inkling-2-Mini Poker Lab: Raw-Card Perception, In-Game Learning & the `v5` Hugging Face Release Architecture

*Updated: 2026-12-12*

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

## Completed Step 3: `v5` Unified Hugging Face Release Candidate (`SFT v5.1` + `GRPO v5`)

Full results & gate audit: [results/34-v5-eval/REPORT.md](../results/34-v5-eval/REPORT.md)

Code:
- Corpus builder: [experiments/build_v5_corpus.py](../experiments/build_v5_corpus.py)
- Colab Pro BF16 `Qwen/Qwen3-32B` distiller: [experiments/colab_distill_v5.py](../experiments/colab_distill_v5.py)
- Unified tokenizer & assembler (`--unguided-only`): [experiments/assemble_sft_v5.py](../experiments/assemble_sft_v5.py)
- Mixed-reward GRPO trainer (`--lora-rank 32`): [experiments/train_inkling_grpo_free.py](../experiments/train_inkling_grpo_free.py)
- Managed Slumbot HUNL runner: [experiments/run_tinker_slumbot.py](../experiments/run_tinker_slumbot.py)

### What Worked (and What We Learned From Ablations)
1. **Warm-start (`raw-scan-sft-v2`) + pure unguided STaR (`SFT v5.1`) > cold-start + guided raises (`SFT v5`):** Cold-starting `SFT v5` with guided raises at `lr=2e-5` dropped raw-card reading to `46.4%` and over-called on PB120 (`35.0%`). Warm-starting **`SFT v5.1`** (`LoRA r=32`, `lr=1e-5`, `263` steps) on `1,354` **100% pure unguided** `Qwen3-32B` spots (`25.6%` `raise_to`, `398` raw-card / `956` canonical) + `600` `v2.1` raw-card replay + `150` belief-calibration rows preserved `135/140` (`96.4%`, `50/50` straights) and immediately broke the lab River EV record (`301.46 bb/100`).
2. **Mixed-reward `GRPO v5` (`24` steps, `group=4`, `kl=0.08`, `lr=5e-6`, `target_max_tokens=1800`):** Improved *every single benchmark* over `SFT v5.1` simultaneously — zero forgetting of raw-card scanning, stronger PokerBench, and new all-time 6-max records.

### Final `GRPO v5` Release Gate Results
1. **Raw-Card 140 (zero `decision_aids`) — PASS:** **`137/140` (`97.9%`)**, **`50/50` (`100%`)** straights, **`0/90` (`0%`)** false-positive straights, **`15/15`** flushes, `284.6` avg tokens (`-39%` vs Base).
2. **Held-Out 3-Seed 6-Max (`9100001..9100003`, `120` paired hands) — PASS (ALL-TIME LAB RECORD):** **`597.67 bb/100`** combined EV cost (`-66.5%` vs Base, `-24.3%` vs `GRPO v3`), **`220.68 bb/100`** turn EV cost, **`-25.56 bb/100`** luck-adjusted (`+296.7` vs Base, `+313.31` on Seed `9100002`), **`88.3%`** valid CoT.
3. **`SwitchingBot` 30-Session Learning & Style Audit (`3,600` hands) — PASS:** Cured `GRPO v3`'s passivity (**`AF` `0.22 → 1.09`**, **`PFR` `17.1% → 26.9%`**, `VPIP` `54.5% → 49.7%`), cut combined EV cost to **`955.0 bb/100`**, won **`+181.0 bb/100`** luck-adjusted (`+200.2` raw) across 20 graded sessions (`0.02%` action fallback rate), and restored **`1.00 [1.00, 1.00]`** belief calibration on `sham_stationary / sliding_tracker`. *(Use `sliding_tracker` over `notebook_profiles_v1` in live play to avoid thinking-off note JSON drift.)*
4. **Live 200bb Slumbot HUNL (`100` hands) — PASS:** **`-72.0 bb/100`** (`-720.0 mbb/hand`, 95% CI `[-2185, +460]`), **`+745.5 bb/100`** vs Base (`-817.5`), **`0` errors / `0` fallbacks / `0` illegal actions** across `223` decisions.
5. **Static PokerBench `n=120` — HONEST TRADE-OFF:** **`41.7%` exact / `51.7%` type** (`0` errors, `+2.5%` over `SFT v5.1`, `+7.5%` type over `GRPO v3`, `2.5` pts below Base `44.2%`).
6. **Packaging & Live Deployment:** PEFT + verified GGUF (`289/289` checks, `largest_relative_error = 0.000757`) staged locally in `/Volumes/FastSSD/projects/poker/runs/hf-release-v5/` via [package_hf_release.py](../experiments/package_hf_release.py) and registered as default `grpo_v5` in [headsup_server.py](../experiments/headsup_server.py).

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
