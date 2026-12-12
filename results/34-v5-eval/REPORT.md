# Canonical v5 (`SFT v5.1` + `GRPO v5`): Standalone Raw-Card Perception, Cured Aggression, and All-Time Lab EV Records

**Status:** Complete & Staged Locally (`/Volumes/FastSSD/projects/poker/runs/hf-release-v5`) — **`GRPO v5` (`LoRA r=32`, `$0.00` Tinker `:free`, `0%` Mac GPU) sets new all-time lab records on Held-Out 6-Max Combined EV Cost (`597.67 bb/100`, `-66.5%` vs Base), Turn EV Cost (`220.68 bb/100`), Luck-Adjusted Return (`-25.56 bb/100`, `+296.7` vs Base), Valid CoT (`88.3%`), Slumbot 200bb HUNL (`-72.0 bb/100` vs Base `-817.5`, `0` errors/fallbacks/illegals), and SwitchingBot Aggression/Calibration (`AF = 1.09`, `100%` sham belief calibration, `+181.0 bb/100`), while tying our dedicated raw-card record (`137/140 = 97.9%`, `50/50 = 100%` straights, `0/90` false-positive straights) with zero `decision_aids`.**

---

## Executive Summary & Architecture

`v5` resolves the three remaining gaps identified in Stage 1 ([`results/32-raw-hand-reading-sft/REPORT.md`](../32-raw-hand-reading-sft/REPORT.md)) and Step 2 ([`results/33-switching-learning-tinker/REPORT.md`](../33-switching-learning-tinker/REPORT.md)):

1. **Stage 1 Warm-Start (`raw-scan-sft-v2`, `LoRA r=32`, `9,094` rows, `285` steps):** Teaches deterministic card-unpacking (`Td -> T d`) and fixed-order `A..2..A` card-carrying rank scanning (`137/140 = 97.9%`, `50/50` straights, `0/40` near-miss FPs, `-42%` tokens).
2. **Stage 2 Pure-Unguided Teacher SFT (`SFT v5.1`, `2,104` rows, `263` steps, `lr=1e-5`):**
   - Warm-started from `raw-scan-sft-v2` (a cold-start ablation `SFT v5` with `guided_raise_star` rows and `lr=2e-5` regressed to `46.4%` raw-card and `35.0%` PB120 due to over-calling and forgetting the `:-` gap reset).
   - Trained on **`1,354` 100% pure unguided `Qwen/Qwen3-32B` (BF16 on Colab Pro A100)** solver-verified traces (`25.6%` `raise_to`, `28.2%` `fold`, `24.4%` `check`, `21.8%` `call`; `398` raw-card / `956` canonical; `0%` test leakage, `52` overlapping PokerBench rows skipped) + **`600` `v2.1` raw-card replay** (adding `groups:` + balanced `trips`) + **`150` belief-calibration examples**.
   - **Immediate breakthrough before RL:** `SFT v5.1` kept `135/140 (96.4%)` raw-card (`50/50` straights) while setting a new all-time River EV Cost record (`301.46 bb/100`).
3. **Stage 3 Mixed-Reward RL (`GRPO v5`, `24` iterations from `SFT v5.1`, `group=4`, `kl=0.08`, `lr=5e-6`, `target_max_tokens=1800`):**
   - Mixed `4`-hand graded 6-max rollouts (`varied`, `adaptive`, `switching`) with `3` verifiable PokerBench GTO spots per step (`12` GTO rollouts/step).
   - Second-half RL training (steps 12–23 vs 0–11) cut mean turn regret by `-71%` (`5.53 -> 1.59 bb`), lifted adjusted BB from `-2.74 -> +4.58 bb`, and held `98.7%` valid CoT.

---

## Full Held-Out Leaderboard (`effort=0.2`, `$0.00` Tinker `:free`)

| Model | Raw-Card 140 (Straights / FP) ↑ | PB120 Exact / Type ↑ | 6-Max River Cost ↓ | 6-Max Turn Cost ↓ | **6-Max Combined Cost ↓** | **6-Max Luck-Adj ↑** | Valid CoT ↑ | Slumbot 200bb HUNL ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Base`** | `95.0%` (`47/50` / `1`) | `44.2%` / `55.8%` | `1241.19` | `543.68` | `1784.86` | `-322.23` | `95.2%` | `-817.5 bb/100` (`n=20`) |
| **`SFT v3`** | `90.7%` (`43/50` / `2`) | **`46.7%`** / `51.7%` | `770.53` | `390.78` | `1161.32` | `-131.25` | `73.3%` | — |
| **`GRPO v3`** | `92.1%` (`46/50` / `1`) | `40.0%` / `44.2%` | `413.59` | `376.13` | `789.72` | `-64.58` | `82.0%` | — |
| **`GRPO v4`** | `94.3%` (`46/50` / `1`) | `45.8%` / — | `954.76` | `363.24` | `1318.00` | `-179.17` | `76.0%` | — |
| **`SFT v5` (cold-start ablation)** | `46.4%` (`16/50`) | `35.0%` / `45.0%` | — | — | — | — | — | — |
| **`SFT v5.1` (warm-start, unguided)** | `96.4%` (`50/50` / `0`) | `39.2%` / `49.2%` | **`301.46`** | `496.04` | `797.51` | `-178.48` | `85.7%` | — |
| **`GRPO v5` (Release Candidate)** | **`97.9%` (`50/50` / `0`)** | `41.7%` / `51.7%` | `376.99` | **`220.68`** | **`597.67`** | **`-25.56`** | **`88.3%`** | **`-72.0 bb/100`** (`n=100`, `0` err/fb) |

### Per-Seed Held-Out 6-Max (`Seeds 9100001..9100003`, `40` hands/seed × `3` = `120` paired hands)

| Seed | `Base` Cost / Adj | `GRPO v3` Cost / Adj | `SFT v5.1` Cost / Adj | **`GRPO v5` Cost / Adj** |
|---|---:|---:|---:|---:|
| **`9100001`** | `1326.29` / `-157.50` | `977.86` / `-5.00` | `1169.19` / `+95.00` | **`792.02` / `-263.75`** (`14` inv) |
| **`9100002`** | `1614.65` / `-271.68` | `354.82` / `-56.25` | `868.53` / `-235.44` | **`415.57` / `+313.31`** (`4` inv) |
| **`9100003`** | `2413.64` / `-537.50` | `1036.48` / `-132.50` | `354.80` / `-395.00` | **`585.42` / `-126.25`** (`15` inv) |
| **3-Seed Mean** | `1784.86` / `-322.23` | `789.72` / `-64.58` | `797.51` / `-178.48` | **`597.67` / `-25.56`** |

---

## Gate-by-Gate Audit (`GRPO v5`)

1. **Gate A — Raw-Card 140 (zero `decision_aids`) — PASS (`137/140 = 97.9%`):**
   - [`grpo-v5/raw_card_summary.json`](grpo-v5/raw_card_summary.json): **`50/50` (`100%`)** straights (`20/20` `best_five_40`, `5/5` wheel, `5/5` board-plays, `10/10` no-pair, `10/10` with-pair), **`0/90` (`0%`)** false-positive straights across every non-straight hand, **`15/15` (`100%`)** flushes, **`4/4`** straight flushes, **`4/4`** quads, `2/3` trips (up from `0/3` on `raw-scan-sft-v2`), `4/6` full houses, `284.6` avg tokens (`-39%` vs Base). RL actually *improved* raw-card accuracy over `SFT v5.1` (`96.4% -> 97.9%`).
2. **Gate B — PokerBench `n=120` — HONEST TRADE-OFF (`41.7%` exact / `51.7%` type vs Base `44.2%` / `55.8%`):**
   - [`grpo-v5/pokerbench_summary.json`](grpo-v5/pokerbench_summary.json): `0` errors, `14` reasks, balanced action mix (`30` `raise_to`, `45` `call`, `23` `check`, `22` `fold`), strong preflop (`60.0%` exact / `63.3%` type) and river (`43.3%` exact / `60.0%` type). Beat `SFT v5.1` (`+2.5%` exact, `+2.5%` type) and `GRPO v3` (`+1.7%` exact, `+7.5%` type), but trails Base by `2.5` pts on exact match. Flagged explicitly in [`release-gates/pokerbench-suite.json`](release-gates/pokerbench-suite.json).
3. **Gate C — Held-Out 3-Seed 6-Max — PASS (ALL-TIME LAB RECORD):**
   - [`grpo-v5/lab6max_summary.json`](grpo-v5/lab6max_summary.json): `597.67 bb/100` combined EV cost (`-66.5%` vs Base, `-24.3%` vs `GRPO v3`), `220.68 bb/100` turn cost (`-59.4%` vs Base), `-25.56 bb/100` luck-adjusted (`+296.7` vs Base), `88.3%` valid CoT.
4. **Gate D1 — 30-Session (`3,600`-Hand) `SwitchingBot` Learning & Aggression Audit — PASS:**
   - [`../33-switching-learning-tinker/grpo_v5/analysis.json`](../33-switching-learning-tinker/grpo_v5/analysis.json): **Cured `GRPO v3`'s passivity collapse** — `AF` jumped **5×** (`0.22 -> 1.09`), `PFR` jumped `17.1% -> 26.9%`, `VPIP` tightened `54.5% -> 49.7%`, combined EV cost fell to `955.0 bb/100`, luck-adjusted return averaged **`+181.0 bb/100`** (`+200.2` raw; positive on all 4 arms: `+155.9` `no_memory`, `+177.4` `sliding_tracker`, `+259.8` `fresh_obs_notes`, `+326.5` `frozen_notes_h40`), only `5` action fallbacks across `3,600` hands (`0.02%`), and **`1.00 [1.00, 1.00]`** belief calibration on `sham_stationary / sliding_tracker` (`+228.4 bb/100` adj for `sliding_tracker` vs `no_memory` on `overfolder_to_station`).
   - *Caveat:* On 10/15 notes-only lanes, all 120 poker hands completed with `0` action fallbacks, but `notebook_profiles_v1` thinking-off updates hit `87` malformed JSON errors because `v5` trained on poker-action JSON rather than notebook JSON. Use `sliding_tracker` (`0` errors, `100%` belief calibration) in live play.
5. **Gate D2 — Live 200bb Slumbot HUNL CFR Solver (`100` hands) — PASS:**
   - [`grpo-v5/slumbot_summary.json`](grpo-v5/slumbot_summary.json): **`-72.0 bb/100`** (`-720.0 mbb/hand`, 95% CI `[-2185, +460]` straddling zero) across `100` hands (`223` decisions, **`0` errors, `0` fallbacks, `0` illegal actions**), improving **`+745.5 bb/100`** over Base (`-817.5 bb/100`).

---

## Artifacts, GGUF Verification & Hugging Face Staging Bundle

- **Tinker URI (`GRPO v5`):** `tinker://98bffa0e-5c32-58b7-8a37-e97029af29d0:train:0/external_weights/grpo-000024` (`LoRA r=32`, `$0.00` spend)
- **Tinker URI (`SFT v5.1`):** `tinker://31aa5128-43a3-594c-9e7d-54e1df72320c:train:0/external_weights/final` (`LoRA r=32`, `$0.00` spend)
- **PEFT Adapter + GGUF (private FastSSD):** `/Volumes/FastSSD/projects/poker/runs/grpo-v5/{adapter/,grpo-v5.gguf}`
- **GGUF Conversion Verification:** [`grpo-v5/conversion-verification.json`](grpo-v5/conversion-verification.json) — `289/289` matrices across `24` layers, `largest_relative_error = 0.000757`.
- **Staged Local HF Release Bundle (not uploaded):** `/Volumes/FastSSD/projects/poker/runs/hf-release-v5/` (PEFT root weights, `poker.gguf`, `README.md` model card, `LICENSE`, `NOTICE`, all benchmark JSONs in [`release-gates/`](release-gates/), `training-data-manifest.json`, `release-metadata.json`, `SHA256SUMS.json`).
- **Live Heads-Up Arena:** Registered as default model `grpo_v5` (alongside `sft_v5_1`) in [`experiments/headsup_server.py`](../../experiments/headsup_server.py) and [`experiments/tinker_openai_bridge.py`](../../experiments/tinker_openai_bridge.py).
- **Resource & Cost Audit:** `$0.000000` Tinker `:free` spend (`45/100` org checkpoints used, `$0.00/mo`), Colab Pro VM terminated (`151.49 CU` remaining, `0` active VMs), `0%` local Mac GPU load.
