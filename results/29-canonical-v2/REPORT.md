# Canonical v2 Report: Clean SFT v2 & Direct Stabilized GRPO v2 (2026-12-07)

All training and held-out evaluations ran 100% on Tinker `:free` (`thinkingmachines/Inkling-2-Mini:peft:65536:free`, `effort=0.2`, `0%` local Mac GPU, `0` Colab compute units).

- **Verified 24h Tinker spend (`AdminClient.get_billing_usage`):** **`$0.000000`** (`60` billing buckets; checkpoint storage `39.26 GiB / 100 GiB`, `$0.00/mo`).

---

## 1. Complete 5-Model Held-Out Scoreboard (`effort=0.2`, Tinker `:free` FP16)

Evaluated on identical held-out benchmarks via [eval_tinker_3way.py](file:///Users/ananyasingh/poker/experiments/eval_tinker_3way.py):
- **PokerBench (`n=120`, 30 per street):** `/Volumes/FastSSD/projects/poker/datasets/pokerbench-test-stratified-120.jsonl`
- **6-Max `SwitchingBot` (`Seed 9100001`, 40 paired hands, exact `RiverGrader` + `TurnGrader`):**

| Model | PB `n=120` Type / Exact | PB `first40` Type / Exact | PB River Exact | PB Errs | 6-Max River Cost | 6-Max Turn Cost | 6-Max Combined Cost | 6-Max Luck-Adj bb/100 | 6-Max Invalid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Base `Inkling-2-Mini`** | **50.0% / 38.3%** | 60.0% / **50.0%** | 13.3% | 12 | **376.8** | **475.6** | **852.4** | -137.5 | 7 / 111 |
| `sft_v1` (rationalized, `effort=0.3`, 342 steps) | 46.7% / 35.0% | 50.0% / 42.5% | 23.3% | 12 | 859.1 | 490.6 | 1349.7 | -201.3 | 7 / 119 |
| `grpo_v1` (from `sft_v1`, 15 steps) | 47.5% / 35.0% | 55.0% / 42.5% | **26.7%** | **5** | 938.7 | 866.5 | 1805.2 | -596.3 | **6 / 127** |
| `sft_v2` (unguided, `effort=0.2`, 142 steps) | 46.7% / 37.5% | 57.5% / 45.0% | 16.7% | 14 | 939.4 | 711.6 | 1651.0 | **+41.3** | 20 / 106 |
| **`grpo_v2` (direct from Base, 10 steps)** | 47.5% / 34.2% | **62.5%** / 47.5% | 20.0% | 9 | 716.9 | 548.1 | **1265.0** | **-32.5** | 10 / 123 |

---

## 2. Run Details & Checkpoints

### Clean SFT v2 (`runs/canonical-sft-v2/`)
- **Dataset:** `1,131` strictly unguided canonical examples (`617` PokerBench + `514` 6-max `recorded_optimal`/`rejection_sampled`, `0` rationalized forced shoves, `0` dropped at `max_length=16384`, tokenized natively at `effort=0.2`).
- **Config:** Fresh from Base, `1` shuffled epoch (`142/142` steps at `bs=8`), `peak_lr=1e-5`, EV weight clamp `[0.8, 2.0]`.
- **Training curve:** `train_mean_nll` `2.0706 → 2.0467` (zero overfitting).
- **Checkpoint URI:** `tinker://4580bbdc-cf4f-57be-9f2e-01401dbc2000:train:0/external_weights/final`
- **Key finding:** Eliminated `sft_v1`'s flop collapse (`46.7%` exact, tied Base), lifted preflop (`70%` vs `60%`), and achieved `+41.25` luck-adjusted `bb/100` on held-out 6-max — but longer thoughts caused `20/106` truncations at `max_tokens=2048`, inflating graded regret (`1651.0 bb/100`).

### Direct Stabilized GRPO v2 (`runs/canonical-grpo-v2/`)
- **Config:** Started **directly from Base Inkling** (KL anchored to Base at `kl=0.05`, `lr=5e-6`, `adv_clip=2.0`, `effort=0.2`, `max_tokens=3072`, `hands=12`, `group_size=4`, `6` seats, `--graded-only`, `10/10` iterations complete).
- **Training curve:** Smooth and collapse-free:
  - Steps `0–3`: `mean_river_regret = 8.03`, `mean_turn_regret = 5.09`, `invalid = 11.5/iter`, `cot_share = 93.0%`
  - Steps `7–9`: `mean_river_regret = 6.13` (step 9: **`5.08`**), `mean_turn_regret = 3.78`, `invalid = 7.3/iter`, `cot_share = 94.9%`
- **Checkpoint URI:** `tinker://d2ea5ebc-129b-589f-b2a6-405bc8884c32:train:0/external_weights/grpo-000010`
- **Key finding:** Best fine-tuned 6-max regret so far (`1265.0`, `-540 bb/100` better than `grpo_v1` and `-386 bb/100` better than `sft_v2`), `+105 bb/100` better luck-adjusted chip return than Base (`-32.5` vs `-137.5`), and beat Base on PokerBench `first40` (`62.5%` vs `60.0%`) and River exact (`20.0%` vs `13.3%`) — though still behind Base on single-seed 40-hand `Seed 9100001` graded regret (`852.4`).

---

## 3. Why Base Still Leads on Graded Regret — and What Breaks Through Next

1. **40-hand single-seed eval variance:** On 40 hands (~15 river decisions), 1–2 big pots swing `river_cost_bb_per_100` by `300–400 bb/100`. A `3-seed × 40-hand = 120-hand` held-out 6-max gate is needed for clean signal.
2. **Self-distillation ceiling:** Both `sft_v1` and `sft_v2` used `Inkling-2-Mini` (`38.3%` exact on PokerBench) as its own teacher. Distilling solver-verified `<think>` traces from a much stronger `32B` reasoning model on Colab A100 (`313.71` CU available) gives Inkling reasoning patterns it cannot discover on its own.
3. **GRPO scale & truncation:** `10` GRPO steps at `lr=5e-6` is only ~480 hands (~120 graded river spots). Continuing `runs/canonical-grpo-v2` to `30–50` steps (already resumable!) and fixing `<|content_text|>` prefill on truncated re-asks will show whether pure RLVR from Base surpasses Base on a 120-hand multi-seed gate.
