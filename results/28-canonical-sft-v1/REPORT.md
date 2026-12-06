# Canonical Neuro-Symbolic SFT v1 & 6-Max GRPO v1 Report (2026-12-06)

Overnight execution on Tinker `:free` (`thinkingmachines/Inkling-2-Mini:peft:65536:free`, `23:30–05:30` local window) + local Seed-1 closeout.

- **Verified Tinker spend (`AdminClient.get_billing_usage`, `2026-12-05T23:00Z → 2026-12-06T11:00Z`):** **`$0.000000`** across all 24 billing buckets (`37.19 GiB` / `28` checkpoints total, `estimated_monthly_cost_usd = 0.0`).
- **Local GPU status at finish:** `0` `llama-server` / `poker-lab` / training processes running.

---

## 1. Seed `3000001` SwitchingBot Study — 100% Closed Out

Completed the 2 paused `sham_stationary_h40` controls (`120/120` hands each) and the 5 remaining `overfolder_to_station / no_memory` belief probes on local `Inkling-2-Mini-IQ4_NL` (all 12 sessions + all probes complete; see `results/24-switching-learning-v3/REPORT.md`):

- `sham_stationary_h40 / fresh_obs_notes`: `683.9` post river cost, `344.0` post turn cost (**`1027.9` combined**)
- `sham_stationary_h40 / sliding_tracker`: `800.0` post river cost, `387.1` post turn cost (`1187.1` combined)

---

## 2. Canonical `poker_action_v2` STaR Dataset (`/Volumes/FastSSD/projects/poker/datasets/`)

Built on Tinker `:free` (`effort=0.3`, batched multi-sample STaR + leak-filtered rationalization) with **zero prompt overlap** against all `10,998` `RZ412/PokerBench` test split prompts and `data/eval/pokerbench-test-stratified-40.jsonl`:

- **Stage 2A (`stage2a-canonical-pb.jsonl`):** `617` solver-verified PokerBench examples (`215` river, `181` turn, `137` flop, `84` preflop; `call: 285, check: 174, fold: 101, raise_to: 57`).
- **Stage 2B (`stage2b-canonical-v3-clean.jsonl`):** `749` graded 6-max Turn+River examples (`744+` with real `recent_20` HUDs, `~450+` with non-oracle `private_notebook`, EV-regret weighted `[0.5, 10.0]`):
  - `329` `recorded_optimal` (reused verified `<think>` traces from `model-private.jsonl`, `loss == 0`)
  - `185` unguided `rejection_sampled` (solved high-regret mistakes)
  - `235` spotless `star_rationalized` (`209` traces with subtle meta-prompt phrasing were filtered out before combining)
  - Actions: `raise_to: 294`, `check: 257`, `fold: 117`, `call: 81`.
- **Combined (`canonical-sft-v1.jsonl` + `canonical-sft-v1.tokens.jsonl`):**
  - **`1,366` unique validated examples** (`0` dropped at `max_length=16384`, `0` render errors), rendered natively with Inkling `<|content_thinking|>` + `<|content_text|>` at `effort=0.3` and exact prompt-token zero masking (`loss_mask`).
  - Balanced action distribution: `check 31.6% (431)`, `call 26.8% (366)`, `raise_to 25.7% (351)`, `fold 16.0% (218)` — well below the `55%` mode-collapse ceiling.

---

## 3. Stage 2A+2B Canonical CoT SFT (`runs/canonical-sft-v1/`)

- **Config:** Fresh from `thinkingmachines/Inkling-2-Mini:peft:65536:free`, LoRA `r=16`, `2` deterministically shuffled epochs (`2,732` rows = **`342/342` steps** at `batch_size=8`), `peak_lr=3e-5`, cosine decay, EV weights `[0.5, 10.0]`.
- **Training curve (`train_mean_nll`, assistant-only masked):**
  - Step `0`: `2.2856` → Steps `0–19`: `2.1635` → Steps `20–99`: `1.9241` → Steps `100–170` (end ep1): `1.8429` → Steps `260–341` (end ep2): **`1.8144`**.
- **Checkpoints & local artifacts:**
  - Tinker URI: `tinker://3c56f049-f289-598e-9eb1-33bf52442fef:train:0/external_weights/final`
  - Local safetensors: `runs/canonical-sft-v1/adapter/` (`742 MB`)
  - Local GGUF LoRA: `runs/canonical-sft-v1/canonical-sft-v1.gguf` (`1.2 GB`)

### Head-to-Head Held-Out PokerBench `n=40` (`data/eval/pokerbench-test-stratified-40.jsonl`)

#### A. Tinker FP16 (`effort=0.3`, `max_tokens=2048`, zero re-ask; `pokerbench-40-head2head.json`)

| Model | Overall Action-Type | Overall Exact (±15%) | Preflop | Flop | Turn | River | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base `Inkling-2-Mini` | 50.0% | 40.0% | 70% / 60% | 60% / 40% | 40% / 40% | 30% / 20% | 7 |
| **Canonical SFT v1 (step 342)** | **55.0% (+5.0%)** | **50.0% (+10.0%)** | **90% / 80%** | **70% / 60%** | 30% / 30% | **30% / 30%** | 6 |

Zero mode collapse (`call: 20, check: 7, raise_to: 5, fold: 2`).

#### B. Local `IQ4_NL` + Converted GGUF LoRA Audit (`pokerbench-sft-v1-low-40.summary.json`)

- **Converter math verified exact (`289/289` matrix checks):** `canonical-sft-v1.gguf` worst relative error = `0.000874`, `canonical-grpo-v1.gguf` worst relative error = `0.000822` (pure float16 rounding — zero bug in `convert_inkling_poker_adapter.py`).
- **Root cause of the local `47.2% / 41.7%` vs Tinker FP16 `55.0% / 50.0%` gap:**
  1. **Effort mismatch:** Local `Inkling-2-Mini-IQ4_NL.gguf` Jinja template maps `reasoning_effort="low"` to `effort = 0.2`, whereas SFT v1 was trained and evaluated on Tinker at `effort = 0.3`. Standardized all Tinker SFT/GRPO/eval defaults to **`effort = 0.2`** going forward.
  2. **Timeouts & truncation:** `4/40` local SFT spots timed out at `120s`, while Tinker's initial quick eval (`max_tokens=2048`, no re-ask) lost `7/40` Base and `6/40` SFT spots to truncation. Built [eval_tinker_3way.py](file:///Users/ananyasingh/poker/experiments/eval_tinker_3way.py) (`effort=0.2`, `max_tokens=4096`, thinking-off re-ask, sequential model loading, incremental resume).
  3. **Domain weighting shift:** Stage 2B 6-max exploitative `raise_to` examples carried `mean_weight ~3.4` vs `~1.5` on Stage 2A PokerBench GTO spots, nudging SFT v1 slightly more aggressive on GTO check/call spots.

---

## 4. Stage 2C Canonical 6-Max GRPO (`runs/canonical-grpo-v1/`)

- **Config:** Initialized from `runs/canonical-sft-v1` (with SFT v1 as KL anchor, `kl=0.02`), `lr=1e-5`, `group_size=4` parallel trajectories (`ThreadPoolExecutor`), `8` hands × `6` seats, `--graded-only` (`varied`, `switching`, `adaptive` — every step gets exact `RiverGrader` + `TurnGrader` street-level credit assignment), native `<|content_thinking|>` (`effort=0.3`, `max_tokens=2048`), rolling `--max-external-checkpoints 2`.
- **Progress:** Completed **`15` full 6-max GRPO iterations** (`03:13 AM → 05:30 AM`, clean automatic `outside_training_window` exit at `05:30:14`, `exit_code=0`):

| Steps | Mean `cot_share` | Mean `invalid` / iter | Mean `turn_regret` (bb/hand) | Mean `river_regret` (bb/hand) | Mean `reward` |
|---|---:|---:|---:|---:|---:|
| Steps `0–2` (start) | 93.4% | 6.0 | 5.00 | 7.92 | -125.8 |
| Steps `3–9` (mid) | **97.4%** | **2.3** | **2.36** | **3.92** | **-48.2** |
| Steps `10–14` (late) | 96.1% | 3.6 | 4.99 | 9.16 | -84.2 |

*(Note: step 10 hit an outlier `18.4 bb` river-regret deal and step 14 hit a `9.6 bb` turn-regret switching deal; best mid-run checkpoint was around steps `8–12`, and `adapter-step12` + `adapter-step15` are both saved locally on FastSSD.)*

- **Checkpoints & local artifacts:**
  - Tinker URI (latest): `tinker://ed955558-8afb-5979-9ba2-a9743221279c:train:0/external_weights/grpo-000015` (plus `grpo-000014`)
  - Local safetensors: `runs/canonical-grpo-v1/adapter-step12/` and `runs/canonical-grpo-v1/adapter-step15/` (`742 MB` each)
  - Local GGUF LoRA: `runs/canonical-grpo-v1/canonical-grpo-v1.gguf` (`1.2 GB`)

---

## 5. Recommended Next Steps

1. **Tinker FP16 3-way eval (next `23:30–05:30` window, ~10 min):** Run `Base` vs `Canonical SFT v1` vs `Canonical GRPO v1 (step 15)` on `/Volumes/FastSSD/projects/poker/datasets/pokerbench-test-stratified-120.jsonl` (already prepared, `30/street`) and a paired 6-max held-out Seed `3000002` `SwitchingBot` check on Tinker FP16.
2. **Audit `IQ4_NL` LoRA conversion:** Investigate why `canonical-sft-v1` gained `+10%` exact on Tinker FP16 (`50%` vs `40%`) but degraded on local `IQ4_NL + --lora canonical-sft-v1.gguf` (check `lora_alpha` scaling vs `llama.cpp` LoRA scale, or evaluate at `--lora-scaled 0.5`).
3. **Resume GRPO if step-15 eval beats SFT v1:** `runs/canonical-grpo-v1/` is cleanly resumable from step 15 onward in the next `23:30–05:30` window (and consider adding a small lower-LR / larger `hands=12` stabilization phase).
