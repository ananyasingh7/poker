# Live-table and HF release runbook

Operator steps for the three landed tools: the human-vs-Inkling live table
(`live_table_arena.py`), the PokerStars export and post-session analyzer, and the
release-gate evaluator and Hugging Face staging packager. Every flag below was
checked against the `--help` output of the script it belongs to. The end-to-end
glue test is `experiments/test_e2e_pipelines.py`.

## 0. Project constraints (read first)

| Rule | Enforced where | What you do |
|---|---|---|
| Zero spend above 0.01 cents ($0.0001) without human approval | `training_guard.require_zero_cost` (`HARD_MAX_USD`). The live arena and release scripts only talk to loopback. | Do not point any command at a paid or remote endpoint. Ask the human before any paid step. |
| Fine-tuning only 23:30 to 05:30 local time | `training_guard.in_training_window`, used by `train_inkling_cot_free.py` and `train_inkling_grpo_free.py` | Check first: `python3 experiments/training_guard.py --check-window` (exit 0 inside the window, 2 outside). |
| Tinker / Thinking Labs models must be `:free` | `training_guard.require_free_tinker_model`, used by the same two training scripts | Model names must end in `:free`. |
| Live-table and eval endpoints are loopback only | `training_guard.require_local_endpoint`, used by `live_table_arena.py` | Use `127.0.0.1` / `localhost` endpoints. |

Live play, evaluation, and packaging are not fine-tuning, so the window rule does
not gate them in code. The spend rule still applies to all of them.

## A. Release gates and Hugging Face packaging

The release package has three required gates and one advisory gate:

| Gate id | Phase | Harness | Required |
|---|---|---|---|
| `rust-6max-varied-switching` | 0 | `inkling_phase0_diag.py table-bench` results | yes |
| `pokerbench-suite` | 1 | `pokerbench_eval.py eval` JSONL | yes |
| `slumbot-hunl` | 2 | `slumbot_eval.py eval` JSONL | yes |
| `switching-adaptation` | 3 | `inkling_learning_study.py` analysis.json | advisory |

The phase numbers are this runbook's labels for the gates. The code only names
the gates.

### A1. Print the missing harness commands (prints only)

```sh
python3 -m experiments.eval_release_gates --mode plan \
  --work-dir results/release-work \
  --adapter-dir /path/to/peft-adapter \
  --base-gguf /path/to/inkling-2-mini-base.gguf
```

`plan` executes nothing. It prints the llama-server launches, the LoRA-to-GGUF
conversion, the harness runs, and the aggregate command. The only non-loopback
step it lists is the free public Slumbot API. Run each step only when you intend
to, and stop a server before the next step that reuses its port.

### A2. Aggregate the finished arms (local files only)

```sh
python3 -m experiments.eval_release_gates --mode aggregate \
  --out-dir results/release-scorecard \
  --rust-table-dir results/release-work/phase0/table-bench \
  --rust-base-arm base_low_facts_tracker \
  --rust-tuned-arm step140_low_facts_tracker \
  --pokerbench-base results/release-work/pokerbench-base.jsonl \
  --pokerbench-tuned results/release-work/pokerbench-tuned.jsonl \
  --expected-spots 500 \
  --slumbot-base results/release-work/slumbot-base.jsonl \
  --slumbot-tuned results/release-work/slumbot-tuned.jsonl \
  --slumbot-hands 100 \
  --switching-analysis results/release-work/learning/analysis.json \
  --switching-direction station_to_overfolder \
  --draws 10000 --seed 0
```

This writes `benchmarks/<gate>.json` for every gate plus `REPORT.md`. Exit code 0
(printed as `READY for HF staging (gate evidence)`) means all required gates are
ready with complete evidence. Exit code 2 means at least one required gate or
evidence check is not ready. Set `--expected-spots` and `--slumbot-hands` to your
run's real counts; the values above are examples. Use `--rust-luck-field` only when the per-seed results carry a
luck-adjusted field and you want to use it instead of `analyze.json`.

### A3. Check the gates without staging

```sh
python3 -m experiments.package_hf_release --check-gates \
  --benchmark-rust results/release-scorecard/benchmarks/rust-6max-varied-switching.json \
  --benchmark-pokerbench results/release-scorecard/benchmarks/pokerbench-suite.json \
  --benchmark-slumbot results/release-scorecard/benchmarks/slumbot-hunl.json \
  --benchmark-switching results/release-scorecard/benchmarks/switching-adaptation.json \
  --diagnostics results/release-work/diagnostics.json \
  --training-data-manifest results/release-work/training-data-manifest.json \
  --base-model-revision <40-char-base-commit> \
  --require-gates
```

Exit 0 means every required gate passed and the strict checks passed. Exit 2
means it is not ready.

### A4. Stage the bundle locally (never uploads)

```sh
python3 -m experiments.package_hf_release \
  --adapter /path/to/peft-adapter \
  --output results/hf-staging/Inkling-2-Mini-Poker \
  --gguf results/release-work/poker.gguf \
  --conversion-verification results/release-work/conversion-verification.json \
  --base-gguf-sha256 <sha256-of-base-gguf> \
  --base-model-revision <40-char-base-commit> \
  --benchmark-rust results/release-scorecard/benchmarks/rust-6max-varied-switching.json \
  --benchmark-pokerbench results/release-scorecard/benchmarks/pokerbench-suite.json \
  --benchmark-slumbot results/release-scorecard/benchmarks/slumbot-hunl.json \
  --benchmark-switching results/release-scorecard/benchmarks/switching-adaptation.json \
  --training-data-manifest results/release-work/training-data-manifest.json \
  --diagnostics results/release-work/diagnostics.json \
  --require-gates
```

- Always pass `--require-gates` for a promotion decision. Without it the packager
  stages and exits 0 even when a gate fails. It then marks the bundle `NOT RELEASE
  READY` in `release-metadata.json` and the README, so read those before anything else.
- Known gap: `--require-gates` strict checks cover the Rust six-seat delta, illegal
  actions and fallback rate, dataset provenance, and the base revision. They do not
  block on a failing PokerBench or Slumbot gate. Check `release_ready` in
  `release-metadata.json` yourself until that is fixed.
- `--allow-unverified-dry-run` stages a smoke-test bundle watermarked
  `DRAFT - NOT FOR UPLOAD`. Never upload a watermarked bundle.
- A blocked release (exit 2) leaves no output directory behind.
- Staging verifies `SHA256SUMS.json` against the bundle.

### A5. Hugging Face push: human sign-off required

Neither `package_hf_release.py` nor `eval_release_gates.py` has upload code. The
Hugging Face push is a manual step that needs human sign-off, your HF credentials,
and a zsh cost check. Before pushing:

1. The staged `release-metadata.json` shows `"release_ready": true`.
2. The bundle is not watermarked, and `SHA256SUMS.json` still verifies.
3. The human has approved the push in this session. Any step that could cost money
   stays blocked until then.

## B. Live table: human seats vs Inkling

### B1. Serve Inkling locally

```sh
scripts/serve-inkling-local.sh --port 9934                 # base Inkling
scripts/serve-inkling-local.sh --port 9935 --lora results/release-work/poker.gguf   # tuned
```

Defaults: reasoning off, effort none, no adapter, port 9934, context 8192. Pass
`--effort low` or `--reasoning on` to enable reasoning. Pass `--ctx-size` to change
context. The server binds loopback only.

### B2. Run the table (web UI)

```sh
python3 -m experiments.live_table_arena --ui web --port 8765 \
  --seats "human:Alice,inkling,human:Bob,tight,human:Carol,calling_station" \
  --blinds 50/100 --stack 10000 --mode cash --hands 0 \
  --endpoint http://127.0.0.1:9935 --model inkling --effort none \
  --temperature 0.3 --shot-clock-secs 30 \
  --export-pokerstars results/live/arena_hh.txt \
  --out results/live
```

- `--seats` takes up to 6 entries from `human[:Name]`, `inkling`, `tight`,
  `loose_passive`, `lag`, `calling_station`.
- `--hands 0` runs until quit. Use a positive number for a fixed-length session.
- `--mode cash` keeps stacks between hands. `reset` restores the starting stack
  each hand.
- `--shot-clock-secs 0` disables the human action clock.
- `--mixed-strategy` logs Inkling's proposed action distribution. Proposals are
  never shown to humans.
- `--ui cli` is the terminal interface. It reads human actions from stdin.
- Human seats connect to the web UI with their own tokens. Each human gets their
  own seat token.

Session output in `--out`:
- `session.jsonl`: the append-only hand log, one JSON object per completed hand.
- `summary.json`, `report.md`, `hand_history.txt`: written when the session exits.

### B3. PokerStars hand history

The arena writes its own operator copy with seat names when you pass
`--export-pokerstars` (as in B2). Use that file for the analyzer cross-check.

To export records by hand, `pokerstars_export.py` takes poker-lab evaluator-schema
records, not the arena's `session.jsonl`:

```sh
python3 -m experiments.pokerstars_export evaluator-records.jsonl \
  -o results/live/exported.txt --hero Alice --seat 0
```

Known gaps:
- Passing the arena's `session.jsonl` straight to this CLI fails with exit code 2.
  The arena converts records with `hand_to_evaluator_record` first.
- The CLI has no seat-name flag, so it writes `Player2`..`PlayerN`. The analyzer
  matches seats by name, so a CLI export produces disagreement warnings when used
  with `--hh`. Use the arena's `--export-pokerstars` for reconciled files.
- `--blinds 0.50/1.00` writes fractional dollars. The analyzer then skips the
  JSONL cross-check and warns about it. Leave `--blinds` unset when you need the
  cross-check.

### B4. Post-session matchup and leak report

Operator copy (all dealt cards are available to the analysis):

```sh
python3 -m experiments.analyze_live_session results/live \
  --hh results/live/arena_hh.txt \
  --human-seats Alice,Bob,Carol \
  --bootstrap 2000 --seed 0
```

Public-only copy (every hole card that was not shown at showdown is redacted):

```sh
python3 -m experiments.analyze_live_session results/live --public-only \
  --human-seats Alice,Bob,Carol --bootstrap 2000 --seed 0
```

- Default output: `<session>/analysis/` for the full run and
  `<session>/analysis_public/` for `--public-only`. Use `--out-dir` to change it.
- Each directory gets `analysis.json` and `report.md`.
- Force roles with `--inkling-seat NAME` (repeatable) and `--human-seats`.
  Without a `summary.json`, roles are inferred from the decision records.
- Use `--top`, `--notable-max`, `--bootstrap`, and `--seed` to tune the report.
- Exit code 2 means the input could not be parsed or contained no usable hands.

Share only the `--public-only` directory outside the operator team.

## C. Checklist before each session

1. Constraints: spend is zero, endpoints are loopback, and any fine-tuning is inside
   the window (`python3 experiments/training_guard.py --check-window`).
2. Serve the model you intend to test, and confirm the port.
3. Run the table; keep `--out` and `--export-pokerstars` on.
4. Run the analyzer in both modes; check the warnings it prints.
5. Keep the operator analysis private. Publish only the public-only one.

## D. Launching runs longer than about 5 minutes

Agent turns kill their children, including `run_in_background` and
`nohup setsid ... & disown`. Separately, `swarm.procs.reap` SIGTERMs (then SIGKILLs)
processes left under a task worktree when a run stalls, or when the task is merged
or cancelled. The match is the union of two checks in `left_behind`
(`~/swarm/server/swarm/procs.py`):

- argv: `root + "/"` occurs anywhere in the command, or the command ends with `root`
- cwd: `lsof -d cwd` path equals `root`, or starts with `root + "/"` (`_under`)

`root` is the resolved task worktree (`~/swarm-data/worktrees/<project>/<task>`).
A symlink does not hide the cwd: `lsof` reports the real vnode path. Live runs of
the submitting agent are spared; a launchd job reparented to pid 1 is not.
`launchctl submit` does not survive that. The job is KeepAlive, its argv contains
`<worktree>/runs/jobs/NAME/run.sh`, and launchd's default `AbandonProcessGroup`
is false, so the dying wrapper SIGTERMs its process group. llama-server treats
that second SIGTERM as "Received second interrupt, terminating immediately."

Any long local eval (llama-server plus `inkling_phase0_diag.py table-bench`, 15 to
100 minutes per cell) must go through `experiments/durable_job.sh`. It bootstraps a
one-shot LaunchAgent into `gui/$UID` (`AbandonProcessGroup` true, stdin `/dev/null`,
KeepAlive off, `RunAtLoad` true). Program path and working directory are
`~/.poker-durable-jobs/runtime/NAME/` (override with `POKER_JOB_RUNTIME_DIR`).
Fallback is a tmux session if bootstrap refuses.

```
experiments/durable_job.sh start NAME [--cwd DIR] -- CMD ARGS...
experiments/durable_job.sh status NAME   # running | done exit=0 | failed exit=N | stopped; exit 0/1, 3 = unknown
experiments/durable_job.sh logs NAME [-f]
experiments/durable_job.sh stop NAME
```

- Default `--cwd` is the primary git checkout (`git worktree list`, first entry),
  which is outside `swarm-data/worktrees`. An explicit `--cwd` under a task
  worktree is refused. `POKER_JOB_ALLOW_WORKTREE_CWD=1` overrides that refusal
  and accepts the reap. The command must not `cd` into the task worktree later;
  that cwd is still a match.
- Files that exist only on the task branch are not in the primary checkout. To
  run that code, pass `--cwd` to a checkout you created outside
  `swarm-data/worktrees`. Do not `git worktree add` from the job runner; that
  registers a worktree in the shared git dir.
- State, pid, exit code, and `job.log` live in `~/.poker-durable-jobs/jobs/NAME/`
  (override with `POKER_JOBS_DIR`). Both that directory and the runtime directory
  are refused when they sit under `swarm-data/worktrees`. When the script itself
  is inside a task worktree, `start` writes a plain-text pointer (not a symlink)
  at `runs/jobs/NAME/location`. The job does not open that file. Merge or cancel
  can delete the worktree without deleting the job state.
- Once `exit_code` is recorded, a detached process bootouts the exact label and
  the job is not run again. Bootout does not disable the label. A disabled
  override stays in the gui domain and blocks the next start; `start` enables
  that exact target before bootstrap.
- `start` is idempotent: a running NAME is not started twice, and a `llama-server`
  command is skipped if its port (default 9935) is already serving.
- `stop NAME` bootouts only `gui/$UID/com.poker.job.NAME`. A shorter name must not
  match a longer label (`selftest-pre` does not stop `selftest-pre-extra`).
- For a chain of cells, put them in one script and start that script as one job.
  End your turn after `start`; check `status NAME` at the start of your next turn
  and read `logs NAME`. Do not wait on it in-turn.
- Zero spend still applies: only loopback endpoints, no paid APIs.

### D.1 Known limitation: launchd cannot read /Volumes/FastSSD

macOS privacy (TCC) denies launchd-spawned jobs access to the external volume
(`Operation not permitted`; `llama-server` hangs at dyld open with 0 CPU). Use the
shared internal copy `~/poker-local-models/` (see its README.txt; rpath-patched
llama-server plus the gguf) for any durable job:
`experiments/serve_phase1_par4.sh` serves it with 4 continuous-batching slots
(`INKLING_PARALLEL=4`, ctx-size 32768 shared across slots), and
`experiments/run_phase1_chain.sh DIRECTION ARM [SEEDS]` runs one study lane against it.
GNU `screen` from an agent shell has TCC access but dies at session teardown. Request
timeouts must be generous (900 s) when lanes share one server.
Run study jobs from a copy outside any task worktree (see the Phase 1 report).

Never `pkill`, `killall`, or `kill` `llama-server` or anything matching `com.poker.job`.
Never `launchctl remove` or `launchctl bootout` a prefix of `com.poker.job`. Stop one
job with `durable_job.sh stop NAME` only. Do not signal a running `p1-*` job or the
shared llama-server from an agent turn; those runs are not children of your session
and a signal throws away the in-flight hands.

`durable_job.sh start` also refuses any command word that names (or resolves into) a
swarm task worktree, because the reaper matches live argv. Copy the program outside
`swarm-data/worktrees` (e.g. `~/.poker-durable-jobs/<name>/`) and pass that path.
