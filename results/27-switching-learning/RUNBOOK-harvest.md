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

The watcher stops a lane only when `split.json` exists **and** `probes.jsonl` holds all five
belief probes (hands 20, 35, 55, 80, 110) for that direction/arm/seed, so the belief layer is
normally complete. Verify, and top up while the server is still up:

```
J=experiments/durable_job.sh
P=$HOME/.poker-durable-jobs/p1
for n in fresh nomem frozen sham watch; do $J status p1-$n; done        # expect done/stopped
python3 - <<'PY'   # probe rows per lane; each needs 5 (oracle is not probed)
import json, collections
c = collections.Counter()
for l in open("$HOME/.poker-durable-jobs/p1/runs/switching-learning/v2/probes.jsonl".replace("$HOME", __import__("os").path.expanduser("~"))):
    r = json.loads(l); c[(r["direction"], r["arm"], r["seed"])] += 1
print(dict(c))
PY
# If any finished lane has fewer than 5 rows and p1-server is still up, probe only (sessions are
# complete, so no hands are replayed; no --spawn-server):
(cd $P && python3 experiments/inkling_learning_study.py --execute --seeds 3000001 \
    --directions station_to_overfolder --arms no_memory frozen_notes_h40 fresh_obs_notes)
(cd $P && python3 experiments/inkling_learning_study.py --execute --seeds 3000001 \
    --directions sham_stationary_h40 --arms fresh_obs_notes)
$J stop p1-server                                   # only after probes are complete
rm -rf runs/switching-learning && mkdir -p runs/switching-learning \
    && cp -R $P/runs/switching-learning/v2 runs/switching-learning/v2   # do not nest a second tree
python3 experiments/inkling_learning_study.py --analyze-only --seeds 3000001 \
    --arms no_memory frozen_notes_h40 fresh_obs_notes \
    --directions station_to_overfolder sham_stationary_h40 \
    --out results/27-switching-learning
```
Then write `results/27-switching-learning/report.md` and append to `results/runs.csv`.
The report must include: n=1 seed (bootstrap CIs are descriptive only); the sham lane ran only
the fresh arm (no frozen/no_memory sham); `*.failed-*` directories listed as infra failures
(120 s request timeouts with 4 lanes, a mass kill at 15:34 EST, a relaunch at 16:36 EST), not
model behaviour; bb/100 by hand window pre/post the hand-40 switch; the **adaptation lag**
(hands after the switch until fresh notes' play/beliefs move toward the new regime); the **HUD
stats the model was shown** (from the decision requests and notebook text) and whether notes
cite them; the **action-frequency shift** (fold/call/raise rates vs seat 1) pre/post; the
**fresh_obs_notes minus frozen_notes_h40 post-switch gap** on bb/100 and river+turn regret
(live vs stale notes; n=1, descriptive CIs); and example note excerpts from the
`seed-3000001` notebook records showing the mechanism.

## Infra facts learned (also in docs/live-table-and-release-runbook.md D.1)

- launchd jobs cannot read /Volumes/FastSSD (macOS TCC); use `~/poker-local-models/` (README there).
- 4 slots give ~2x aggregate throughput but ~16 tok/s/slot, so request timeouts are 900 s.
- The lab cannot resume a session; any kill restarts it from hand 1.
- Full v2 design (288 sessions) is ~580 h locally; this pilot is 4 sessions.
