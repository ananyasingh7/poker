# Phase 1 SwitchingBot study: launch record and harvest instructions (t_6655384e)

Status when written (2026-11-29 ~18:25 EST): **runs in flight, no results yet.** This is an
infra + launch deliverable; analysis is a separate harvest task.

## What is running (do not restart; do not signal)

Durable launchd jobs (hardened runner, label `com.poker.job.NAME`), working dir
`~/.poker-durable-jobs/p1` (a copy of `experiments/`, `scripts/serve-inkling-local.sh` and
`target/debug/poker-lab` kept outside any task worktree):

| job | does |
| --- | --- |
| `p1-server` | local Inkling (reasoning low) with 4 continuous-batching slots on :9934, model from `~/poker-local-models/` |
| `p1-fresh` | station_to_overfolder, `fresh_obs_notes`, seed 3000001 |
| `p1-nomem` | station_to_overfolder, `no_memory`, seed 3000001 |
| `p1-frozen` | station_to_overfolder, `frozen_notes_h40`, seed 3000001 |
| `p1-sham` | sham_stationary_h40 (no switch), `fresh_obs_notes`, seed 3000001 |
| `p1-watch` | stops each lane once its seed-3000001 session is graded (`split.json` present) so seed 3000002 never starts |

Started 2026-11-29 16:36 EST. Rate ~0.3-0.4 hands/min/lane (4 concurrent): hands 25-29 of 120 at
18:10 EST. **Expected completion ~00:00-01:00 EST (2026-11-30)**, slowest lane (fresh notes) last.
Status: `experiments/durable_job.sh status p1-fresh` (also nomem, frozen, sham, server, watch);
logs `~/.poker-durable-jobs/jobs/p1-NAME/job.log`. Data:
`~/.poker-durable-jobs/p1/runs/switching-learning/v2/<direction>/<arm>/seed-3000001/`.
Complete = `summary.json` with `completed_hands==120`, `clean`, and `split.json` present.

## Harvest (after all four lanes show seed-3000001 `split.json`)

```
J=experiments/durable_job.sh
for n in watch fresh nomem frozen sham; do $J stop p1-$n; done   # watcher normally did this already
$J stop p1-server                                                 # frees the GPU for downstream evals
P=$HOME/.poker-durable-jobs/p1
mkdir -p runs && cp -R $P/runs/switching-learning runs/
python3 experiments/inkling_learning_study.py --analyze-only --seeds 3000001 \
    --arms no_memory frozen_notes_h40 fresh_obs_notes \
    --directions station_to_overfolder sham_stationary_h40 \
    --out results/27-switching-learning
```
Then write `results/27-switching-learning/report.md` and append to `results/runs.csv`.
Report must state: n=1 seed (bootstrap CIs are degenerate, treat as descriptive); the sham
lane ran only the fresh arm (no frozen/no_memory sham); list `*.failed-*` directories as infra
failures (120 s request timeouts with 4 lanes, then a mass kill at 15:34 EST and a relaunch
at 16:36 EST), not model behaviour; bb/100 by hand window pre/post switch (hand 40);
note excerpts from `seed-*/` notebook records for the mechanism.

## Infra facts learned (also in docs/live-table-and-release-runbook.md D.1)

- launchd jobs cannot read /Volumes/FastSSD (macOS TCC); use `~/poker-local-models/` (README there).
- 4 slots give ~2x aggregate throughput but ~16 tok/s/slot, so request timeouts are 900 s.
- The lab cannot resume a session; any kill restarts it from hand 1.
- Full v2 design (288 sessions) is ~580 h locally; this pilot is 4 sessions.
