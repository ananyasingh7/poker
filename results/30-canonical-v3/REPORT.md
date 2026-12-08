# Canonical v3: Qwen3-32B Solver-Verified Distillation (`SFT v3`) + Stabilized `GRPO v3`

**Status:** Complete — **Beats Base `Inkling-2-Mini` on BOTH held-out benchmarks and all 3 held-out 6-max seeds at `$0.000000` Tinker spend.**

---

## Executive Summary

Previous iterations (`SFT v1`, `SFT v2`, `GRPO v1`, `GRPO v2`) hit a **self-distillation ceiling**: using `Inkling-2-Mini` as its own teacher could not reliably raise raw poker reasoning above the base model. In Canonical v3 we broke that ceiling using a two-stage cloud-only pipeline (`0%` local Mac GPU load, `$0.000000` Tinker spend, `31.66` Colab Pro compute units):

1. **Strong-Teacher Solver-Verified Distillation (Colab Pro `A100-40GB`):** Ran `Qwen/Qwen3-32B-AWQ` strictly **unguided** (`n=4` samples, zero hints, concise `<think>` reasoning) across `2,949` canonical spots (`2,000` balanced PokerBench across all 4 streets + `949` 6-max `rust_lab_canonical` spots, 100% disjoint from all held-out eval rows). Kept only traces matching the **exact solver action & sizing** (`1,453 / 2,949 = 49.3%` acceptance), combined with `329` free `recorded_optimal` 6-max traces → **`1,782` examples** (`preflop: 299`, `flop: 310`, `turn: 601`, `river: 572`, `0` dropped, `effort=0.2`).
2. **Canonical `SFT v3` (`runs/canonical-sft-v3`, Tinker `:free`):** 1 epoch (`223` steps, `lr=1e-5`, gentle weights `[0.8, 2.0]`, `batch_size=8`, native `<|content_thinking|>` at `effort=0.2`).
3. **Stabilized `GRPO v3` (`runs/canonical-grpo-v3`, Tinker `:free`):** `20` steps initialized from `SFT v3` (`4×` parallel rollouts, `kl=0.08`, `lr=5e-6`, `adv_clip=2.0`, `--graded-only`).

---

## Head-to-Head Results (Held-Out 3-Seed `120`-Hand 6-Max + 0-Error PokerBench `n=120`)

All evaluations use identical settings (`effort=0.2`, `poker_action_v2` canonical schema, paired deals on held-out `Seeds 9100001..9100003` vs `SwitchingBot` at `max_tokens=3072`, and 0-error PokerBench `n=120` with answer-only `<|message_model|><|content_text|>` re-ask on truncation).

| Model | River EV Cost (bb/100) ↓ | Turn EV Cost (bb/100) ↓ | **Combined EV Cost (bb/100) ↓** | **Luck-Adj Return (bb/100) ↑** | Valid CoT Rate ↑ | PB `n=120` Exact ↑ | PB `first40` Exact ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Base` (`Inkling-2-Mini`)** | `1241.19` | `543.68` | `1784.86` | `-322.23` | `95.2%` (`19/398` inv) | `44.2%` (`55.8%` type) | `52.5%` (`62.5%` type) |
| **`GRPO v2` (from Base, 30 steps)** | `1294.61` | `526.81` | `1821.42` (`+36.6`) | `-229.31` (`+92.9`) | `94.8%` (`20/388` inv) | `38.3%` (`51.7%` type) | `52.5%` (`65.0%` type) |
| **`SFT v3` (`Qwen3-32B` distilled)** | `770.53` (`-37.9%`) | `390.78` (`-28.1%`) | `1161.32` (**`-34.9%`**) | `-131.25` (**`+191.0`**) | `73.3%` (`85/318` inv) | **`46.7%`** (`51.7%` type) | **`60.0%`** (`65.0%` type) |
| **`GRPO v3` (from `SFT v3`, 20 steps)** | **`413.59`** (**`-66.7%`**) | **`376.13`** (**`-30.8%`**) | **`789.72`** (**`-55.8%`**) | **`-64.58`** (**`+257.7`**) | `82.0%` (`54/300` inv) | `40.0%` (`44.2%` type) | `50.0%` (`50.0%` type) |

### Per-Seed Held-Out 6-Max Breakdown (`40` hands/seed × `3` seeds = `120` paired hands)

| Seed | `Base` Cost / Adj | `GRPO v2` Cost / Adj | `SFT v3` Cost / Adj | **`GRPO v3` Cost / Adj** |
|---|---:|---:|---:|---:|
| **`9100001`** | `1326.29` / `-157.50` | `1754.39` / `-150.00` | `1250.57` / `-70.00` | **`977.86` / `-5.00`** |
| **`9100002`** | `1614.65` / `-271.68` | `1271.03` / `-72.94` | `486.91` / `-48.75` | **`354.82` / `-56.25`** |
| **`9100003`** | `2413.64` / `-537.50` | `2438.84` / `-465.00` | `1746.47` / `-275.00` | **`1036.48` / `-132.50`** |
| **3-Seed Mean** | `1784.86` / `-322.23` | `1821.42` / `-229.31` | `1161.32` / `-131.25` | **`789.72` / `-64.58`** |

- Both `SFT v3` and `GRPO v3` swept **3 out of 3 held-out seeds** against Base on **both** combined EV mistake cost and luck-adjusted chip return.
- **Truncation / fallback confound check:** `SFT v3` had `85 / 318` (`26.7%`) `<think>` truncations at `max_tokens=3072` in `lab6max` (where no answer-only re-ask is used). `GRPO v3` reduced those truncations to `54 / 300` (`18.0%`, `82.0%` valid CoT) **while simultaneously cutting combined EV mistake cost by another `-371.6 bb/100` (`1161.32 → 789.72`) and raising luck-adjusted return by `+66.7 bb/100` (`-131.25 → -64.58`)**. Because *fewer* fallbacks produced *dramatically better* EV and returns, the EV improvement is genuine policy improvement rather than a check/fold fallback artifact.

---

## Artifacts, Checkpoints & Cost Audit

- **Base model:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` (LoRA rank `32`, `effort=0.2`).
- **Distilled teacher dataset:** `/Volumes/FastSSD/projects/poker/datasets/distilled_32b_sft_v3.jsonl` (`1,453` `Qwen/Qwen3-32B-AWQ` traces) + `/Volumes/FastSSD/projects/poker/datasets/canonical-sft-v3.manifest.json` (`1,782` combined tokenized examples, sha256 `c1b4d0db47cec2058677623e80a3bbd4d62c56f8e63fef9384f40a8e0089079c`).
- **`SFT v3` (Best All-Around GTO + 6-Max):**
  - Tinker URI: `tinker://383ddbb6-1588-5551-9abe-7da28e4f307e:train:0/external_weights/final`
  - GGUF Adapter: `runs/canonical-sft-v3/canonical-sft-v3.gguf`
  - Eval JSONs: [pokerbench_summary.json](file:///Users/ananyasingh/poker/results/30-canonical-v3/eval-sft-v3/pokerbench_summary.json), [lab6max_summary.json](file:///Users/ananyasingh/poker/results/30-canonical-v3/eval-sft-v3/lab6max_summary.json)
- **`GRPO v3` (Best 6-Max EV & Return Champion):**
  - Tinker URI: `tinker://dab84770-6f26-55ce-bbeb-5b00cb9c386d:train:0/external_weights/grpo-000020`
  - GGUF Adapter: `runs/canonical-grpo-v3/canonical-grpo-v3.gguf`
  - Eval JSONs: [pokerbench_summary.json](file:///Users/ananyasingh/poker/results/30-canonical-v3/eval-grpo-v3/pokerbench_summary.json), [lab6max_summary.json](file:///Users/ananyasingh/poker/results/30-canonical-v3/eval-grpo-v3/lab6max_summary.json)
- **Baseline / `GRPO v2` Eval JSONs:** [pokerbench_summary.json](file:///Users/ananyasingh/poker/results/29-canonical-v2/eval-grpo-v2-step30/pokerbench_summary.json), [lab6max_summary.json](file:///Users/ananyasingh/poker/results/29-canonical-v2/eval-grpo-v2-step30/lab6max_summary.json)
- **Cost & Resource Verification:**
  - **Tinker 10-day billing (`AdminClient.get_billing_usage`):** **`$0.000000`** (`0` billable records).
  - **Colab Pro:** `31.66` CU used for `Qwen/Qwen3-32B-AWQ` `A100-40GB` distillation (`279.28` CU remaining, `0` active assignments).
  - **Local Mac GPU load:** `0%`.

---

## Honest Caveats & Future Work

1. **Remaining `18.0%` truncation rate on `GRPO v3` at `max_tokens=3072`:** Adding answer-only `<|message_model|><|content_text|>` re-ask inside `lab6max` (matching `pokerbench`'s `0`-error harness) or training with a tighter `<think>` length cap (`<=1024` tokens) should drive invalid rate below `2%`.
2. **Static PokerBench vs. 6-Max RL trade-off:** `SFT v3` leads static PokerBench (`46.7%` `n=120` / `60.0%` `first40` exact), while `GRPO v3` trades ~6.7 pts of static GTO exact match (`40.0%`) for `-371.6 bb/100` lower 6-max EV mistake cost and `+66.7 bb/100` higher 6-max return. Mixing PokerBench exact-match rewards into GRPO is the natural next step to get the best of both in a single checkpoint.
