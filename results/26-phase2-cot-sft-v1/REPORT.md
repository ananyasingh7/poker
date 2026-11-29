# Phase 2A/2B full-table CoT SFT — v1 report (t_e33ad5c0)

Status: **training complete (2026-11-29, 1,004/1,004 steps, exit 0). Final
external adapter downloaded and converted to local GGUF. Zero paid spend
verified via Tinker billing. Held-out evaluation NOT yet run.** The earlier
402 quota blocker (§4) did not recur on the 2026-11-28 23:30 launch; no
checkpoints were deleted. Run results in §5; prior-attempt history kept in
§§2–4 for audit.

## 1. Dataset (committed)

`data/phase2-sft/stage2a_2b_cot.jsonl` — 8,027 policy.v1 CoT examples,
SHA-256 `923cfc6585fd6239…` (full digest in
`data/phase2-sft/stage2a_2b_cot.manifest.json`).

| Component | Source | Examples | Streets | Build |
|---|---|---|---|---|
| Stage 2A | PokerBench train (RZ412/PokerBench), turn+river GTO | 4,324 | turn, river | `pokerbench_eval.py sample-train` (5,000 rows, seed 20261128) → `build_fulltable_sft.py stage2a` |
| Stage 2B | Verified Rust lab traces, 6-max full table, seat 0 hero | 3,703 | preflop, flop, turn, river | `build_fulltable_sft.py stage2b` on `7-glm-varied/{facts-stats-sharp,notes-every5}-v1` (40 sessions × 60 hands, seeds 21-40 batch) |

Combined stats (`stage2a_2b_cot.stats.json`): streets preflop 1,342 / flop 947
/ turn 2,602 / river 3,136; actions raise_to 2,688 / check 1,986 / fold 1,842
/ call 1,511 — max class share 33.5% (limit 55%, Session 003/005
mode-collapse guard). Cross-stage duplicates removed: 1,575. Rejections: 0.

Validation performed (all hard gates):

* every Stage 2A example is 100% CoT/action-consistent by construction
  (build aborts on mismatch);
* every merged example re-verified with `verify_example_consistency` +
  `validate_action_dict` in `build_stage2_combined.py`;
* zero prompt overlap with held-out files `inkling-sleep-v1/{dev,test,
  final-exam}.jsonl` and `inkling-bluff-practice-v1/{dev,test}.jsonl`;
* zero internal duplicates after cross-stage dedupe;
* action-class balance guard passed (33.5% max).
* PokerBench train↔test leakage: 237 duplicated prompts that exist in both
  splits were dropped from the train pool *before* sampling
  (`pokerbench-train-dedup.jsonl`), then `sample-train --test-input
  hf:RZ412/PokerBench` re-ran the guard on the sample itself (clean).

Stage 2B record verification: all 40 evaluator.jsonl files (2 arms × 20
sessions) pass `poker-lab replay` with zero failures before conversion.
The `8-glm-learning` batch was deliberately NOT used: its deals correspond
to reserved evaluation seeds 41-80.

Tokenization: `--tokenize` with the cookbook `tml_v0` renderer and the base
model tokenizer → `stage2a_2b_cot.tokens.jsonl`, 8,027 sequences, 0 dropped,
0 render errors, max sequence 773 tokens (p50 700). Trainer-ready.

## 2. Training run (`runs/phase2-cot-v1/`)

Trainer: `experiments/train_inkling_cot_free.py` (fresh-from-base, LoRA rank
16, batch 8, peak LR 5e-5, cosine decay). Guards active: explicitly-`:free`
model only, $0.0001 spend ceiling, 23:30-05:30 window with auto-checkpoint
exit.

* SDK 0.39.2 API fixes committed (8b40d5c): `create_lora_training_client` no
  longer takes `load_state_path` (resume uses
  `create_training_client_from_state`), and `optim_step` needs the
  `adam_params=` kwarg. All 30 trainer unit tests pass with the real SDK
  semantics mocked.
* Model `thinkingmachines/Inkling-2-Mini:peft:65536:free` confirmed present
  in `get_server_capabilities()`; credentials via `~/.tinker/credentials.json`
  (TINKER_API_KEY env var is not set; SDK auth is file-based).
* **Blocker (402 BillingError):** "Free checkpoint storage limit reached".
  Org usage: 65 checkpoints / 95.65 GiB (limit 100). Leftovers of Sessions
  001-005. `$0` remediation = delete ONLY intermediate checkpoints
  (`weights/000010..000200`, `sampler_weights/000XXX`), keeping every
  `/weights/final`, `/sampler_weights/final` and all six
  `/external_weights/final` adapters (step140 and all session finals).
  Message sent to chief requesting approval; deletion is irreversible so it
  is NOT executed without sign-off.

Dry-run verification of the trainer path (offline, zero spend): unit tests
`experiments/test_train_inkling_cot_free.py` — 30 tests OK, covering the
window guard, the zero-cost guard, the free-model guard, the 05:30
auto-checkpoint exit, resume-from-checkpoint and the rolling one-checkpoint
ledger.

## 3. Remaining steps after unblock

1. Delete intermediate checkpoints (on approval), relaunch trainer inside the
   window (`runs/phase2-cot-v1/`).
2. Download the final external-weights adapter, convert to local GGUF with
   `experiments/convert_inkling_poker_adapter.py` (gguf/numpy/safetensors env
   prepared at `runs/gguf-conv-env/`).
3. Append launch/metrics/conversion results to this report; commit only
   report/manifest/metadata (JSONLs and weights stay gitignored).

## 4. Window closure — 2026-11-28 04:06 EST (chief decision)

Chief's final decision for tonight: **do NOT delete any checkpoint
directories** — deletion is irreversible and requires the human's approval,
which had not been received. All 65 Tinker checkpoints (~95.65 GiB of the
100 GiB free tier) were left **untouched**; nothing was deleted or modified.

Launch attempt record (03:20 EST, inside the window): the fresh-from-base
run failed at training-client creation with
`tinker.BillingError: 402 — Free checkpoint storage limit reached`. No
optimization step ran, **no checkpoint was created by this task**, and no
spend occurred (`:free` tier; failure at client create). Traceback preserved
in `runs/phase2-cot-v1/train.log`; trainer config in
`runs/phase2-cot-v1/manifest.json` (8,027 examples, max_length 1024, LoRA
rank 16, peak LR 5e-5, batch 8, 1,004 steps, `max_server_checkpoints: 1`
rolling ledger).

Retry (2026-11-28 04:11 EST, inside the window, `:free` model, no
checkpoint deleted): same `tinker.BillingError: 402 — Free checkpoint storage
limit reached` at `create_lora_training_client`. Zero optimizer steps, zero
spend. Quota still full; the only unblock is the human-approved deletion
plan below or a paid-storage switch, which is out of scope for $0 spend.

Resume point for the next window (23:30-05:30 local only):

* **fresh-from-base** — there is no phase2-cot-v1 checkpoint to resume from;
  the trainer starts directly from
  `thinkingmachines/Inkling-2-Mini:peft:65536:free`.
* Dataset ready and unmodified:
  `data/phase2-sft/stage2a_2b_cot.tokens.jsonl` — 8,027 examples, SHA-256
  `65231d6f116dbb22…`, 0 dropped, max 773 tokens
  (full digest in `runs/phase2-cot-v1/manifest.json`).
* Relaunch command once storage is unblocked:
  `runs/inkling-training-env/bin/python experiments/train_inkling_cot_free.py
  --dataset data/phase2-sft/stage2a_2b_cot.tokens.jsonl --run-dir runs/phase2-cot-v1`
  — trainer guards re-assert the `:free` model, $0.0001 spend ceiling,
  23:30-05:30 window, and 05:30 auto-checkpoint exit.
* **Sole unblocker:** free-tier checkpoint quota (65 / 95.65 GiB of 100 GiB).
  The scoped deletion plan is ready for the moment the human approves:
  delete only ~31 intermediate checkpoints (~62 GiB freed → ~33.5 GiB used),
  keeping (1) all six `/external_weights/*`, (2) all `/weights/final` and
  `/sampler_weights/final`, (3) `e70a1d2c-a779-5de0-ad50-db4344636389:train:0`
  step 000140, (4) `57959888-21bc-5ef8-a671-de6640ebb806:train:0` step 000048,
  (5) `8aec7589-6bb2-5cb4-900f-162ae7dbbeb9:train:0` step 000010. Until then
  any relaunch hits the same 402.

## 5. Run results — 2026-11-28/29 window (t_5e2fd021)

Run: fresh-from-base, `thinkingmachines/Inkling-2-Mini:peft:65536:free`,
LoRA rank 16, peak LR 5e-5 (cosine to ~0), batch 8, 1,004 steps = one epoch
over 8,027 examples, max_length 1024. Dataset
`data/phase2-sft/stage2a_2b_cot.tokens.jsonl` (SHA-256 `65231d6f…`, verified
against the t_e33ad5c0 build). Run dir: `/Users/ananyasingh/poker/runs/phase2-cot-v1/`
(gitignored; contains `train.log`, `metrics.jsonl`, `checkpoints.jsonl`, `manifest.json`).

### Launch history

* 03:20 and 04:11 EST on 2026-11-28 (previous window): both failed with
  `402 Free checkpoint storage limit reached` at client creation. Zero steps.
* 23:30 EST 2026-11-28 (this window, probe #1, pid 55658): client created
  (quota cleared — no 402), one forward/backward + optimizer step ran, then
  crashed parsing the output logprobs (`TensorData` not iterable). No
  checkpoint was saved, no metrics written beyond the crash.
* Fixes committed on `swarm/t_5e2fd021`: `f4b6fa2` (tinker 0.39 `TensorData`
  constructor and `optim_step(adam_params=…)`), `afbad0b` (logprob
  `TensorData` → list). Trainer tests: 32/32 OK.
* 23:31 EST 2026-11-28 (pid 62802, the run reported here): completed all
  1,004 steps, `exit_code 0`, `stopped: complete`.

Probe #1's single optimizer step was on the same `:free` model and was
never checkpointed; its effect on the final adapter is nil (the final run
started from base). Its billing contribution is covered by the zero-spend check below.

### Training curve (train mean NLL, per-step, from `metrics.jsonl`)

Full per-step series: `results/26-phase2-cot-sft-v1/training_metrics.json`.

| Steps | Mean train NLL |
|---|---|
| 0 (first) | 4.243 |
| 0–9 | 2.921 |
| 10–49 | 0.902 |
| 50–199 | 0.062 |
| 200–499 | 0.040 |
| 500–799 | 0.071 |
| 800–1003 | 0.072 |
| min (single step) | 0.025 |
| last step (1003) | 0.085 (3-sequence batch) |

Learning rate decayed from 5.0e-5 to ~1.2e-10. Interpretation: NLL collapses
within the first ~50 steps, which is consistent with the model learning the
fixed policy.v1 output template quickly. Mid-run per-batch NLL is noisy (it
depends on batch composition: 0.03–0.08 band from step 50 onward), so the
later plateau is not a clean loss minimum. **Train loss only: no held-out
evaluation was run in this task**, so this shows the template and in-distribution
fit, NOT poker-play quality or generalization.

### Final checkpoint and artifacts

* Tinker external checkpoint URI (final):
  `tinker://5fda1db2-076b-5017-a045-6e45d54f9845:train:0/external_weights/final`
  (step 1004; saved 2026-11-29 03:33:07 EST; `checkpoints.jsonl`).
* Downloaded (signed URLs expire 2026-11-29 09:41 UTC; the files are kept locally):
  `/Users/ananyasingh/poker/runs/phase2-cot-v1/adapter/` —
  `adapter_config.json` (934 B), `adapter_model.safetensors` (742,290,290 B).
* Local GGUF (LoRA adapter, `general.type=adapter`, `adapter.type=lora`,
  alpha 32.0):
  `/Users/ananyasingh/poker/runs/phase2-cot-v1/poker-phase2-cot-v1.gguf`
  (1,271,805,248 B). Verified: 193 LoRA A/B pairs = 24 layers × 8 targets
  (6 attention + expert down + expert gate/up) + output head.
* Conversion base: `/Volumes/FastSSD/inkling-pi-test/models/Inkling-2-Mini-IQ4_NL.gguf`
  (architecture `inkling2_loop`, 704 tensors). The converter's
  `gguf-conv-env` was missing; rebuilt at `runs/gguf-conv-env` (gguf, numpy,
  safetensors, torch CPU). No local llama-server was started.

### Wall time

Trainer start 2026-11-28 23:31:05 EST → final external save 2026-11-29
03:33:07 EST ≈ **4 h 02 min** for 1,004 steps (≈ 14 s/step average).

### Zero-spend verification

* Trainer guards active: explicit `:free` model check (`require_free_tinker_model`),
  $0.0001 ceiling, 23:30–05:30 window (run completed 03:33, inside it).
* Tinker billing (`RestClient.get_billing_usage`, 2026-11-28 → 2026-11-30, 31
  hourly buckets): **total estimated_cost_usd = 0.0**, zero paid or costed
  entries. Buckets: 27 storage rows (`free: true`), 3 training rows and 1
  checkpoint row whose `free` field is null — their cost is reported as null/0,
  not explicitly flagged free.
* Checkpoint quota: the live cleanup dry-run stayed at 27 checkpoints with 0 delete
  candidates; **no checkpoint was deleted** by this task.

### What is NOT done / open items

1. Held-out evaluation of the adapter (poker-play quality). Not run here.
2. Confirm the converted GGUF loads and produces sane output under the local
   serving stack (llama-server was intentionally not started: task t_f798f93b owns it).
3. The converter (`convert_inkling_poker_adapter.py`) is hard-coded to a 24-layer
   `inkling2_loop` layout and the Session 001 naming; it worked for this adapter
   but should be generalized before reuse.
