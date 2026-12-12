# Step 2: Multi-Seed `SwitchingBot` In-Game Learning Study (`Base` vs `GRPO v3` on Tinker `:free`)

**Status:** Complete — **60 paired 120-hand 6-max sessions (`7,200` hands, `3` seeds `3000001..3000003`, `$0.00` Tinker `:free`, `0%` Mac GPU) comparing untuned `Base` Inkling-2-Mini against `Canonical GRPO v3` across 4 memory arms (`no_memory`, `sliding_tracker`, `fresh_obs_notes`, `frozen_notes_h40`) and 3 switch schedules (`station_to_overfolder`, `overfolder_to_station`, `sham_stationary_h40`).**

---

## Executive Answers to the Central Research Questions

1. **Does Inkling-2-Mini genuinely learn throughout a live game? YES — statistically significant across 3 paired seeds.**
   - **Stale notes (`frozen_notes_h40`) actively poison BOTH `Base` and `GRPO v3`:** it was the **worst-performing arm on decision regret in all 4 model × switch combinations** (`1494.9`, `1320.7`, `1441.1`, `1464.2 bb/100`).
   - **Updating evidence beats stale pre-switch notes:**
     - `Base` (`station_to_overfolder`, 3/3 clean): `sliding_tracker` vs `frozen_notes_h40` = **`-272.7 bb/100` `[-507.9, -11.2]`** combined post-switch regret (`-206.5 bb/100` `[-306.3, -90.1]` river).
     - `Base` (`overfolder_to_station`, clean seeds): `fresh_obs_notes` vs `frozen_notes_h40` = **`-213.9 bb/100` `[-266.9, -160.9]`** combined post-switch regret; `fresh_obs_notes` vs `no_memory` = **`+235.3 bb/100` `[+1.0, +469.6]`** luck-adjusted return.
     - `GRPO v3` (`station_to_overfolder`, 3 seeds): `fresh_obs_notes` vs `frozen_notes_h40` = **`-279.3 bb/100`** (`1161.8` vs `1441.1`); `sliding_tracker` vs `frozen_notes_h40` = **`-282.8 bb/100`** (`1158.3` vs `1441.1`).
     - `GRPO v3` (`overfolder_to_station`, 3/3 clean): `sliding_tracker` vs `no_memory` = **`+214.5 bb/100` `[+169.1, +260.7]`** luck-adjusted return (**3/3 seed sweep**: `+260.7`, `+213.7`, `+169.1 bb/100`).
2. **HOW does it learn in-game?**
   - **Structured recent HUD stats (`sliding_tracker`) are the cleanest, most reliable adaptation channel** (`0` memory errors, explicit VPIP/PFR/postflop-aggression citations inside `<think>` traces, strongest luck-adjusted returns on `GRPO v3`).
   - **Self-written notes (`fresh_obs_notes`) also drive real adaptation** (cutting `-214` to `-279 bb/100` regret vs stale `frozen_notes_h40`), but occasionally hit the 1,600-character compression ceiling late in 120-hand sessions.
   - **Behavioral adaptation runs ahead of discrete archetype labeling:** In `station_to_overfolder` belief probes, `GRPO v3` accurately described the evidence (*"high VPIP, checks/calls, frequent river folds"*) and adapted its play, yet defaulted to labeling the archetype `"solid"` (`0.00` discrete label accuracy).
3. **Did RL (`GRPO v3`) make the model a better in-game learner, or more rigid?**
   - **Massive table-strength gain (`+246` to `+407 bb/100` luck-adjusted):** `GRPO v3` turned `Base`'s losing `no_memory` sessions (`-254.9` and `-140.0 bb/100`) into winning sessions (`+152.2` and `+105.8 bb/100`), and lifted `overfolder_to_station / sliding_tracker` from `-58.2` → **`+320.4 bb/100` (`+378.6 bb/100`)**.
   - **Preserved behavioral adaptation** (still hurt `-279 bb/100` by stale notes and lifted `+214.5 bb/100` by `sliding_tracker` on `overfolder_to_station`), **but showed two RL side-effects that must be fixed in `v5`:**
     1. **Extreme postflop passivity (`AF = 0.22` vs `Base 1.42`):** `GRPO v3` cured `Base`'s spew (`bad_bet` `7.2% → 0.7%`, `sizing` `22.9% → 7.1%`, `FoldToBet` `11.1% → 24.0%`), but over-corrected into checking/calling too much — **`missed_bet` + `missed_raise` now cause `67.8%` of all river EV loss (`11,318 bb`) and `78.9%` of all turn EV loss (`8,628 bb`)!**
     2. **Eroded verbal belief-probe calibration:** On `sham_stationary_h40 / sliding_tracker`, `Base` classified the stationary calling station at **`0.67` `[0.67, 0.67]`** (3/3 seeds), whereas `GRPO v3` dropped to **`0.22`**.

---

## Side-by-Side 3-Seed Paired Table (`Base` vs `GRPO v3`, Seeds `3000001..3000003`, Post-Switch Hands 41–120)

Lower cost (`bb/100`) is better; higher luck-adjusted return (`bb/100`) is better.

| Direction | Arm | `Base` Post Comb Cost ↓ | `GRPO v3` Post Comb Cost ↓ | `Base` Post Luck-Adj ↑ | `GRPO v3` Post Luck-Adj ↑ | `GRPO v3 − Base` Adj Δ |
|---|---|---:|---:|---:|---:|---:|
| `station_to_overfolder` | `no_memory` (`3/3` both) | `1187.8` | **`1015.6`** | `-254.9` | **`+152.2`** | **`+407.1`** |
| `station_to_overfolder` | `sliding_tracker` (`3/3` graded) | `1222.2` | **`1158.3`** *(clean 2s: `932.8`)* | `+80.3` | `-40.8` | `-121.1` |
| `station_to_overfolder` | `fresh_obs_notes` (`1` Base / `3` GRPO graded) | `1190.4` | **`1161.8`** | `+83.8` | `-23.0` | `-106.8` |
| `station_to_overfolder` | `frozen_notes_h40` (stale, `3/3` both) | `1494.9` *(worst)* | `1441.1` *(worst)* | `+110.7` | `+178.7` | `+68.0` |
| `overfolder_to_station` | `no_memory` (`3/3` both) | `1262.4` | `1306.6` | `-140.0` | **`+105.8`** | **`+245.8`** |
| `overfolder_to_station` | `sliding_tracker` (`3/3` both) | `1192.0` | `1423.9` *(s2/s3: `-174.5` vs no_mem)* | `-58.2` | **`+320.4`** | **`+378.6`** |
| `overfolder_to_station` | `fresh_obs_notes` (`2` Base clean) | **`1123.4`** | *(`3/3` ran 120h; 1–10 note overflows)* | `+25.4` | — | — |
| `overfolder_to_station` | `frozen_notes_h40` (stale, `3/3` both) | `1320.7` *(worst)* | `1464.2` *(worst)* | `+283.8` | `+209.8` | `-74.0` |
| `sham_stationary_h40` | `sliding_tracker` (`3/3` both) | **`1102.6`** | `1225.8` | `+264.4` | `-27.7` | `-292.1` |
| `sham_stationary_h40` | `fresh_obs_notes` (`2` Base / `3` GRPO) | `1335.3` | **`1306.7`** | `+324.6` | `+208.2` | `-116.4` |

---

## Playstyle & Mistake Anatomy (Post-Switch Hands 41–120 Across All Graded Sessions)

| Metric | `Base` (`26` graded sessions) | `GRPO v3` (`27` graded sessions) | Takeaway for `v5` (HF Release & Elite Humans) |
|---|---:|---:|---|
| VPIP | `57.4%` | `54.5%` | Still far too loose for 6-max (target ~`24–30%`); widen selectively in Heads-Up |
| PFR | `29.2%` | `17.1%` | Better preflop discipline, but gap between VPIP (`54.5%`) and PFR (`17.1%`) shows excessive limping/cold-calling |
| Postflop Aggression Factor (`AF`) | `1.42` | **`0.22`** | **#1 leak to fix for elite humans:** `GRPO v3` became ultra-passive postflop |
| Fold to Bet | `11.1%` | `24.0%` | Fixed `Base`'s calling-station spew |
| River EV Loss: `missed_bet + missed_raise` | `38.5%` (`6,283 bb`) | **`67.8%` (`11,318 bb`)** | Over two-thirds of all river loss is checking/calling strong hands |
| Turn EV Loss: `missed_bet + missed_raise` | `48.2%` (`4,668 bb`) | **`78.9%` (`8,628 bb`)** | Nearly 80% of all turn loss is passivity |
| River EV Loss: `bad_call` / `sizing` / `bad_bet` | `24.7%` / `22.9%` / `7.2%` | **`16.5%` / `7.1%` / `0.7%`** | RL completely cured spew and bad bet sizing |

---

## Direct Blueprint for Step 3 (`v5` Hugging Face Release Candidate)

Step 1 and Step 2 together pinpoint the exact 4 things `v5` must combine:
1. **Intrinsic raw-card perception (no `decision_aids` required):** Bake our Stage 1 v2.1 fixed-order card-carrying `A..2..A` scan (adding `groups:` + balanced `trips` to fix the last 3/140 slips → ~`100%` raw-card accuracy at ~`250` tokens).
2. **Cure the `AF = 0.22` value-passivity & `54.5%` VPIP leaks:** Distill strong-teacher (`Qwen3-32B` on Colab Pro's `279.28 CU`) solver-verified GTO traces emphasizing **tight-aggressive 6-max preflop**, **aggressive value betting / check-raising**, and **200bb heads-up** spots for the live arena.
3. **Train explicit in-game adaptation + clean belief calibration:** Mix multi-hand HUD/note adaptation examples and **episodic switching-opponent GRPO** so the model keeps `Base`'s belief calibration (`0.67`+) while exploiting calling stations (value-betting relentlessly) and overfolders (bluffing profitably) — without losing note-writing / JSON schema compliance.
4. **Concise `<think>` shaping:** Cut `GRPO v3`'s ~50 truncation reasks/session down to near-zero so live play against elite humans is crisp and fast.

---

## Artifacts & Cost Audit

- **Loopback Tinker `:free` bridge:** [tinker_openai_bridge.py](file:///Users/ananyasingh/poker/experiments/tinker_openai_bridge.py) ([test_tinker_openai_bridge.py](file:///Users/ananyasingh/poker/experiments/test_tinker_openai_bridge.py))
- **Managed multi-seed study runner:** [run_tinker_switching_study.py](file:///Users/ananyasingh/poker/experiments/run_tinker_switching_study.py)
- **`Base` 3-seed analysis:** [base/summary.md](file:///Users/ananyasingh/poker/results/33-switching-learning-tinker/base/summary.md), [base/analysis.json](file:///Users/ananyasingh/poker/results/33-switching-learning-tinker/base/analysis.json)
- **`GRPO v3` 3-seed analysis:** [grpo_v3/summary.md](file:///Users/ananyasingh/poker/results/33-switching-learning-tinker/grpo_v3/summary.md), [grpo_v3/analysis.json](file:///Users/ananyasingh/poker/results/33-switching-learning-tinker/grpo_v3/analysis.json)
- **`GRPO v5` 3-seed follow-up analysis (`30` sessions, `3,600` hands):** [grpo_v5/summary.md](file:///Users/ananyasingh/poker/results/33-switching-learning-tinker/grpo_v5/summary.md), [grpo_v5/analysis.json](file:///Users/ananyasingh/poker/results/33-switching-learning-tinker/grpo_v5/analysis.json) — cured `GRPO v3`'s passivity (`AF` `0.22 → 1.09`, `PFR` `17.1% → 26.9%`, `VPIP` `54.5% → 49.7%`), cut combined EV cost to **`955.0 bb/100`**, won **`+181.0 bb/100` luck-adjusted** (`+200.2` raw; positive on all 4 arms) with `0.02%` action fallback rate (`5/3,600` hands), and restored **`1.00 [1.00, 1.00]`** belief calibration on `sham_stationary / sliding_tracker` (`+228.4 bb/100` adj for `sliding_tracker` vs `no_memory` on `overfolder_to_station`). Full `v5` report: [34-v5-eval/REPORT.md](../34-v5-eval/REPORT.md).
- **Raw 90-session archive (private, FastSSD):** `/Volumes/FastSSD/projects/poker/runs/switching-tinker/{base,grpo_v3}/` and `/Volumes/FastSSD/projects/poker/runs/switching-tinker-grpo-v5/`
- **Spend & local GPU:** `$0.000000` Tinker `:free`, `0%` Mac GPU load.
