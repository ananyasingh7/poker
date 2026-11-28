# Poker project deep dive: verification and roadmap

Task t_1844b143. Verifies the Gemini-written audit `poker_project_deep_dive.md` (Nov 27 2026) against the repository on `swarm/t_1844b143` (based on `main`). Local reads, git history, and local Python only. No paid API, Tinker job, or training was run.

Status labels: **CONFIRMED** (repo evidence matches), **WRONG** (repo contradicts), **UNVERIFIABLE** (the repo cannot settle it; reason given), **STALE** (true when written, superseded by commits since).

---

## 0. Verdict summary

1. **The deep dive's core diagnosis is right, and the best new evidence supports it.** Session 001 Step 140 is a narrow river-drill adapter. No candidate from Sessions 002–005 beat both Step 140 and a trivial `always_bet` baseline on its own valid dev set. Sessions 003–005 lost to `always_bet` outright. The most decisive new result is `results/23-phase0-inkling-baseline/REPORT.md`, which the deep dive recommended but had not yet seen. With reasoning on, the **base** model solves straights 29/36 and Step 140 solves 2/36. So the adapter removed a capability the base model has. Training data that teaches zero-thinking one-token answers is the wrong target.
2. **Several factual claims are wrong or stale.** The commit count is 159 on `main`, not 367. The first commit is Nov 9, not Nov 11. Rust LOC is not 20,790 by any count I could reproduce. The `max_length=320` claim is wrong (config says 1024). The "Phase 0 not done" roadmap is stale: Phase 0, the Phase 1 SwitchingBot runner, the Phase 3 live arena, the Slumbot harness, the HF packager, and the 23:30–05:30 guarded free-tier trainer all landed on Nov 27–28.
3. **Goal 1 (does Inkling learn during a game, and how) is answered only for simplified river drills.** The "~75% answered" in the deep dive overstates it. The evidence is descriptive: fresh-versus-frozen reads and a calculator on the same read. Full six-seat learning has **not** been measured. The one pre-registered full-table learning hypothesis (GLM notes closing on the cheat sheet) failed replication (`docs/results.md` row 13). The Phase 1 switching study exists as code (`74bc5d5`) and has no results folder yet.
4. **Goal 2 (fine-tune into a better player and release it) has no validated improvement.** Step 140 is not shown to beat `always_bet`. Session 005's headline "+3.68 bb vs Step 140" is achieved by copy 225002, which is identical to `always_bet` (0.000 bb difference, 32 bad bluffs, 0 missed winners). Nothing has been released or promoted.
5. **Goal 3 (live table against elite humans) is not started in any measured sense.** The live arena (`59559cc`) and CLI/web table exist; no human session has been run and no Inkling full-table result beyond 8 hands exists.
6. **Spend.** Sessions 001 and 002 spent real money (est. $0.92 training, $1.14–1.42 ceiling for 001; $0.82 for 002). Sessions 003–005 ran on the free tier. The new full-table trainer (`69f04d3`) and `experiments/training_guard.py` refuse non-`:free` models and runs outside 23:30–05:30. Any paid step needs your approval (see §4).

---

## 1. Claim-by-claim verification

### 1a. Repository scale and history

| # | Deep-dive claim | Verdict | Evidence |
|---|---|---|---|
| 1 | "All 367 commits" | **WRONG** | `git rev-list --count main` = 159. Unique commits across all refs = 449 (`git rev-list --count --all`). Non-merge commits across all refs = 420. No window reproduces 367. |
| 2 | Commits span "Nov 11–26" | **WRONG** | First commit `f03b87e` is Nov 9 2026 (docs only). First code commit `2e792d8` is Nov 14. Nov 27–28 contain 65 of 159 commits on `main` (22 + 43). |
| 3 | "20,790 lines of Rust" | **WRONG / not reproducible** | `find . -name '*.rs'` (excluding `target/`) = 26,072 lines total; `src/` alone = 15,275. Neither matches 20,790. |
| 4 | "Compiles cleanly (`cargo test --no-run` in 17 s)" | **UNVERIFIABLE** | Not re-run in this task. |
| 5 | "104,316 full-table hand records across 1,793 files" | **UNVERIFIABLE** | Records live in gitignored `runs/` in the main checkout (`/Users/ananyasingh/poker/runs`, ~51,000 files, 16,412 `.jsonl`). I did not count hands. |
| 6 | "58,221 local Inkling requests" | **CONFIRMED** (sum) | Study 12 = 26,878 (`results/12-inkling-own-choice/takeaways.md:3`); Study 13 = 14,627 (`results/13-inkling-sleep/deep-dive.md:3`). Study 11 = 16,716 is not in any `results/11` file. Sum matches only if 11 = 16,716. |
| 7 | Phases/Eras (Era 1 Nov 11–14, Era 2 Nov 15–19, etc.) | **CONFIRMED** in substance | Daily commit counts in §2. Dates shifted as in row 2. |
| 8 | "Only ~8 completed full-table hands" | **CONFIRMED** | `docs/results.md:322` section 10: six hands with structured notes, two with journal notes. |
| 9 | `runs/table-1795465871` has empty `summary.json` | **CONFIRMED** | File is 0 bytes (`runs/table-1795465871/session-001/summary.json`, main checkout). |
| 10 | "Step 140 never benchmarked on a full 6-seat table" | **CONFIRMED** (with caveat) | Only base Inkling table runs exist (§10 of `docs/results.md`, Nov 20). No Step 140 table run exists in `results/` or `docs/`. |
| 11 | Runs `inkling-tuning/` uses 32 GB | **CONFIRMED** | `du -sh /Users/ananyasingh/poker/runs/inkling-tuning` = 32G. |

### 1b. Overnight studies (Era 3)

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 12 | Study 11 fresh-vs-frozen `+1.003 [0.729, 1.281]` | **CONFIRMED** | `results/11-inkling-overnight/takeaways.md:23`. |
| 13 | Calculator on same read saved `+0.903`, "88% of avoidable loss" | **CONFIRMED** (number); 88% is in `docs/results.md:29` | `results/11-inkling-overnight/takeaways.md:13`. |
| 14 | Study 11 = 6.63 h, 16,716 requests, 96 histories + 1,200 Qs + 24 pairs | **UNVERIFIABLE** | Not in `results/11`. |
| 15 | Study 12 `+1.189` and `+1.066` fresh-vs-frozen; cross-session `−0.021 [−1.029, +0.708]` | **CONFIRMED** | `results/12-inkling-own-choice/takeaways.md:7,10`. |
| 16 | Study 12: "bluffed 156/208 losing hands" | **UNVERIFIABLE** | No `156` or `208` bluff count in `results/12-inkling-own-choice/` markdown. Likely in an uncommitted file. |
| 17 | Study 12 = 7.71 h, 26,878 requests | **CONFIRMED** | `results/12-inkling-own-choice/takeaways.md:3` ("finished in 7.7 hours", "26,878 unique local requests"). |
| 18 | Study 13 = 3.73 h, 14,627 requests; abrupt `+1.066`, gradual `+0.068` | **CONFIRMED** | `results/13-inkling-sleep/deep-dive.md:3,38,41`. |
| 19 | Study 13 "built 7,039 river examples, 1,200 fold-count, 1,908 exam rows, 48 reserved seeds" | **UNVERIFIABLE** in the deep-dive form; 48 reserved seeds and 1,908 sealed exam are in `docs/results.md` and `docs/inkling-first-fine-tune.md` notes. |
| 20 | "Moved to Inkling 2 Mini (`IQ4_NL`) on `llama-server`" | **CONFIRMED** | `scripts/serve-inkling-001.sh:5–8`. |

### 1c. Pre-Inkling studies (Eras 1–2)

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 21 | DeepSeek unaided `+56 [+25, +88]` vs ceiling `+288` | **CONFIRMED** | `docs/results.md:13`, `:77`, `:53–59`. |
| 22 | Decision aids: `+120 [+37, +203]` DeepSeek, `+208 [+98, +317]` Qwen | **CONFIRMED** | `docs/results.md:91`, `:120`. |
| 23 | Thinking-low boosted DeepSeek by `+238 [+43, +434]` | **CONFIRMED** (same effect, stated from the other side) | `docs/results.md:9` (row 9): "thinking off −238 [−434, −43]". Thinking on vs off is +238. |
| 24 | Tracker −72 < notes −140 < cheat sheet −278 (river cost) | **CONFIRMED** | `docs/results.md:158–160`. |
| 25 | GLM `+393 [+112, +673]` original → replication `−72 [−396, +253]` | **CONFIRMED** | `docs/results.md:25` and `:266`. |
| 26 | Thinking off `−238` (DeepSeek) | **CONFIRMED** | `docs/results.md:205`. |

### 1d. Tinker sessions 001–005

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 27 | Six sessions, 16 adapters | **CONFIRMED** | Session 001 (1) + 002 (3) + 003 (3) + 003-rev (3) + 004 (3) + 005 (3) = 16. Folders `results/14`, `16`, `18`, `19`, `20`, `22`. |
| 28 | All sessions after 001 start from Step 140 `tinker://e70a1d2c-…/weights/000140` | **CONFIRMED** | `parent` field in `results/16`, `18`, `20`, `22` manifests. |
| 29 | Session 001: rank-16 LoRA, 1 epoch, batch 32, 7,008 consumed of 7,039, 219 steps | **CONFIRMED** | `results/14-inkling-finetuning/config.json` (`lora_rank: 16`, `num_epochs: 1`, `batch_size: 32`); `session-001.md` paragraph "What we taught". |
| 30 | Session 001 `max_length=320` | **WRONG** | `config.json` has `"max_length": 1024`; `docs/inkling-first-fine-tune.md:33` says `max_length=1024`. (The 320 number may come from another file; none found.) |
| 31 | Session 001 label mix 54.6% bet, 27.3% check, 9.1% win, 9.1% lose | **CONFIRMED** | Computed from `results/14-inkling-finetuning/train.jsonl.gz`, 7,039 rows: bet 3,840, check 1,920, lose 640, win 639. |
| 32 | Session 001 hosted dev loss `6.019 → 0.000 bb` | **CONFIRMED** | `session-001.md`, "Matched hosted results" table. Note: the dev set is the same 48 decisions as training (`session-001.md` protocol note). |
| 33 | Session 001 local `0.418` vs hosted `0.000`; table format `1.254` | **CONFIRMED** | `results/14-inkling-finetuning/local-comparison.json` (`mean_loss_bb` 1.2541 and 0.4180). |
| 34 | Session 001 "all 48 pricing cases leaked into training" and 30/31 fold rates map 1:1 | **CONFIRMED** | `session-001.md` ("All 48 pricing cases occurred in training"; "Of the 31 distinct fold percentages … 30 map to a single target action"). |
| 35 | Session 001 Step 140 matched the board-rank shortcut 8/8 | **CONFIRMED** | `results/15-inkling-audit/report.md:21`. |
| 36 | Session 001 cost ~$1.14–1.42 | **CONFIRMED** (as ceiling) | `session-001.md` "Run and cost record": training $0.9229 est; ceilings $1.1431 and $1.4235. |
| 37 | Session 002: 2,304 examples, 72 steps × 3, $0.82 | **CONFIRMED** | `results/16-inkling-session-002/report.md` ("$0.8167 total"); `manifest.json` `train_examples: 2304`. |
| 38 | Session 002: bluff pairs 3/16 → 5/16; loss 3.39 → 3.66 worse | **CONFIRMED** | `results/16-inkling-session-002/report.md` table (pairs-from-cards 3→5; loss 3.39 vs 3.66). |
| 39 | Session 002: missed winning bets caused 62–86% of loss | **CONFIRMED** | `results/17-inkling-fresh-diagnosis/report.md:3` (86%, 62%, 83%). |
| 40 | Session 003: 75% bet / 25% check on betting rows; collapse to `always_bet` (128/128) | **CONFIRMED** | `results/18-inkling-session-003/report.md` ("Run 1 and Run 3 exactly matched that policy"; four decisions per group, three are bets). |
| 41 | Session 003: 0/32 bluff pairs; loss 4.75 → 2.52 | **CONFIRMED** | `results/18-inkling-session-003/report.md` table. |
| 42 | Session 003-rev: bluff pairs 6/32 → 14/32; loss 4.75 → 9.87 | **CONFIRMED** | `results/19-inkling-session-003-revision/report.md` (183002 selected: 14/32, 9.869). |
| 43 | Session 003-rev: checked 17/64 winning hands; −7.35 vs always-bet | **CONFIRMED** | 47/64 taken (`report.md` table) → 17 missed; `−7.352` stated in report. |
| 44 | Session 004: reads 36/64 → 44/64; read-then-act loss 5.89 → 7.86 | **CONFIRMED** | `results/20-inkling-hand-reading/report.md` table. |
| 45 | Session 004: 100% hand-read-only training (win/lose), zero betting rehearsal | **CONFIRMED** | `report.md` ("Their only training answer was 'win' or 'lose'"). |
| 46 | Session 004: straights 1/16 → 1/16; "1 of 16 winning straights" | **CONFIRMED** | `report.md` ("step 140 recognized one … copies recognized two, one and one"). |
| 47 | Session 004: under/mid/bot_pair 25% → 88%, "100% of the gain" | **UNVERIFIABLE** | Per-category numbers are not in `results/20`. The same claim is cited in the deep dive to a per-category audit that is not committed. |
| 48 | Session 004 training category counts (straight 272 = 21.2%, etc.) | **UNVERIFIABLE** | Session 004 `train` file is not committed. `docs/step140-straights-data-audit.md` counts only the **Session 001** file and finds 0 straights there. The 272 figure is a different dataset and cannot be checked here. |
| 49 | Best-Five: 0/20 straights for both Step 140 and 204002; +0.00 bb | **CONFIRMED** | `results/21-inkling-best-five/report.md` table. |
| 50 | Session 005: 1,280 / 40 steps × 3; verified-read diagnostic `+1.70 bb` | **CONFIRMED** | `results/22-inkling-session-005/report.md` ("Savings were +1.70 with a 95% interval…"); `manifest.json` `train_examples: 1280`. |
| 51 | Session 005: 480 bet / 160 check (75/25) imbalance; copies 225002 & 225003 collapse to always_bet | **PARTLY CONFIRMED** | Collapse is **CONFIRMED** (225002 and 225003 have 0 missed winners, 32 bad bluffs, 2.353 loss = always-bet). The 480/160 split is **UNVERIFIABLE** (train file not committed). Cause is plausible: `experiments/inkling_session005.py:72–73` takes `group_rows` and `:197` gates `combined` rows with no rebalance. |
| 52 | Session 005 "17/32 → 27/32" loser reads | **CONFIRMED** | `report.md` ("17 winners and 27 losers right … up from 34"). |
| 53 | `category()` crashes or misclassifies on general boards | **CONFIRMED (latent)** | `experiments/inkling_session005.py:188` `("high card","one pair","two pair")[pairs]`. Three or more pairs → IndexError; quads falls to pairs=0 → "high card". Reachable only with paired boards, which the generator forbids. |
| 54 | Deep dive cites `inkling_session005.py#L197` and `#L188` | **CONFIRMED** (L188); **L197** gates `combined` rows, correct context. |
| 55 | Overnight `{` prefill | **CONFIRMED** at `experiments/inkling_overnight.py:192`, not L220 as cited. |

### 1e. Root causes and external claims

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 56 | Serving uses `--reasoning off` and `reasoning_effort: none` | **CONFIRMED** | `scripts/serve-inkling-001.sh:8`. |
| 57 | Zero-thinking targets, 5-token `{"action":"bet"}` | **CONFIRMED** | Session 001 `train.jsonl.gz` assistant content is `{"action":"check"}`-style with no reasoning. |
| 58 | "Thinking on rescues straights; zero-CoT Step 140 cannot compute them" | **CONFIRMED** (stronger than the deep dive states) | `results/23-phase0-inkling-baseline/REPORT.md` table: base_none 6/36 straights, base_low 29/36, step140_none 0/36, step140_low 2/36. Thinking changes the base result by +23 straights; the adapter removes the capability in both modes. |
| 59 | Step 140 training has 0 made straights and board-rank shortcut | **CONFIRMED** | `docs/step140-straights-data-audit.md` §1 and §2b. |
| 60 | Root Cause 2: deterministic facts in code (`scaffold.rs`) gave `+120`, `+208`, `+151` | **CONFIRMED** | `docs/results.md:91,120`; GLM `+151` line at `docs/results.md:232` (facts sheet). |
| 61 | Inkling 2 Mini = 26.4B total / ~3.4B active / 128 experts, 8 active, 3× looped layers 6–17 | **UNVERIFIABLE** in repo | No architecture doc in `docs/`. Needs the model card. |
| 62 | PokerSkill: GPT-5.5 and Opus 4.6 lost −5.7 to −8.0 bb/100 vs GTOWizard | **CONFIRMED** (units convert) | `docs/papers.md:14–16` gives −57 and −80 mbb/hand. 10 mbb = 1 bb/100, so −5.7 and −8.0 bb/100. The unscaffolded baseline is −132 to −204 mbb/hand, which the deep dive omits. |
| 63 | Tinker `tinker-cookbook` GRPO / `importance_sampling` / `Env` APIs | **UNVERIFIABLE** here | External library; not checked. |
| 64 | Phase 0 "not yet run" | **STALE** | `results/23-phase0-inkling-baseline/` exists (Phase 0 straights, 4 arms, 416 rows, local). |
| 65 | Phase 1 "Add SwitchingBot" | **STALE** | `16bb697` (SwitchingBot), `6f6f876` (Phase 1 six-seat runner), `74bc5d5` merge. Runner exists; **no results yet**. |
| 66 | Phase 2/3 tooling: HF packager, Slumbot harness, live arena, PokerStars exporter | **STALE** | `e01fe0a`, `8716709`, `59559cc`, `359d1ef`. All on Nov 27–28. |
| 67 | Phase 2A Tinker CoT SFT trainer with guard | **STALE** | `69f04d3`, `a44d239`. Guard: `experiments/training_guard.py:47–49` (23:30–05:30 window), `:76` (`:free` models only). |
| 68 | Phase 0 (4 arms) "Step 140 hurt full-table play" | **UNVERIFIABLE** | The Phase 0 run is a straights diagnostic, not the 6-seat varied-bot benchmark the deep dive specified. |

---

## 2. Timeline

### 2a. Commit growth on `main` (159 commits, Nov 9 – Nov 28)

| Phase | Dates | Commits on `main` | What landed |
|---|---|---:|---|
| 0. Seed docs | Nov 9 | 1 | Research and project documentation (`f03b87e`). |
| 1. Rust lab, thinking-off baselines | Nov 14–16 | 39 | Engine, supervisor, `PlayerView` referee, milestones 5–9, spectator table, thinking-off and thinking-low studies. |
| 2. Thinking on, graders, varied bots | Nov 18–19 | 26 | Range river and turn grading, HUD tracker, varied bots, learning curves, GLM replication docs. |
| 3. Local Inkling studies | Nov 20–22 | 4 | Local Qwen/Pi river pilot (Nov 20), Inkling overnight results and roadmap (Nov 21), own-choice study (Nov 22). |
| 4. Tinker SFT sessions 001–005 | Nov 23–26 | 24 | Session 001 (Nov 23), 002 (Nov 23–24), 003 & rev (Nov 24), 004 (Nov 24–25), 005 (Nov 26). |
| 5. Phase 0–3 tooling and audits | Nov 27–28 | 65 | Step 140 audit, Phase 0 straights diagnostic, Slumbot harness, HF packager, PokerStars exporter, Phase 3 arena, SwitchingBot, guarded free-tier CoT trainer, straights drill. |

Daily counts: Nov 9 (1), Nov 14 (13), Nov 15 (11), Nov 16 (15), Nov 18 (18), Nov 19 (8), Nov 20 (1), Nov 21 (1), Nov 22 (2), Nov 23 (6), Nov 24 (9), Nov 25 (2), Nov 26 (7), Nov 27 (22), Nov 28 (43). Sum = 159.

### 2b. Overnight runs (local Inkling, $0 API)

| Run | Hours | Requests | Headline (paired, bb/decision) | Notes |
|---|---:|---:|---|---|
| 11 Overnight | 6.63 | 16,716 (unverified) | Fresh vs frozen +1.003 [0.729, 1.281]; calculator on same read +0.903 | Predeclared. |
| 12 Own-choice | 7.71 | 26,878 | Fresh vs frozen +1.189 and +1.066; cross-session −0.021 [−1.029, +0.708] | Descriptive. |
| 13 Sleep | 3.73 | 14,627 | Abrupt switch +1.066; gradual +0.068 [0.014, 0.136] | Built the exam split and 48 reserved seeds. |
| 10 Local table (Nov 20) | — | 8 hands | Base Inkling, fresh vs frozen notes: no reliable adaptation | `docs/results.md:322–333`. |

### 2c. Tinker sessions 001–005

| Session | Parent | Data | Cost | Outcome that matters | Verdict |
|---|---|---|---|---|---|
| 001 river | base Inkling | 7,008 train / 219 steps; 48 dev decisions = train | ~$0.92 est (ceiling $1.14–1.42) | Hosted dev loss 6.019 → 0.000 bb; local 9.746 → 0.418 bb on 96 questions. Shortcut found (Audit 15). | Selected as "Step 140" but dev overlaps train. |
| 002 pricing | Step 140 | 2,304 × 3 | $0.82 | Loss 3.39 → 3.66 (run 1); bluff pairs 3/16 → 5/16; CI includes 0 | Rejected. |
| 003 value | Step 140 | 1,280 × 3 | free | Loss 4.75 → 2.52, equal to `always_bet`; 0/32 bluff pairs | Failed: mode collapse. |
| 003-rev | Step 140 | 1,280 × 3 | free | Balanced 50/50: bluff pairs 14/32, loss 9.87 vs always-bet 2.52 | Failed. |
| 004 hand reading | Step 140 | 1,280 × 3 (win/lose only) | free | Reads 36 → 44 of 64; read-then-act loss 5.89 → 7.86 | Failed; straights still 1/16. |
| Best-Five (inference only) | Step 140 / 204002 | 20 boards | $0 | 0/20 exact straights for both | No change. |
| 005 verified | Step 140 | 1,280 × 3 | free | Verified-hint diagnostic +1.70 bb (inference-time). Trained copy 225002 = always-bet. | Failed promotion. |

**Key fact:** no trained copy from Sessions 002–005 beat `always_bet` on its own valid development set.

---

## 3. Strengths, mistakes, and gaps

### 3a. What is strong

1. **Measurement discipline.** Pre-registration (GLM replication failed and was reported), paired seeds, whole-board bootstrap CIs, frozen protocols, SHA-256 manifests, and a sealed 1,908-row exam plus 48 reserved seeds. These are reproducible: the Session 002–005 reports show losses and the rules that rejected each candidate.
2. **Negative results are published honestly.** Sessions 003, 003-rev, 004, and 005 were all rejected in writing. The Session 001 shortcut was caught by an independent audit.
3. **Engine and referee.** Strict `PlayerView` isolation, process-isolated workers, and `scaffold.rs` facts. The facts-sheet effect (+120 / +208) is replicated across two models.
4. **Free-tier pipeline.** `convert_inkling_poker_adapter.py` converts Tinker LoRA to local GGUF; 289 numerical checks passed on every export.
5. **Guardrails added today.** `training_guard.py` blocks non-`:free` models and runs outside 23:30–05:30. The straights drill has an independent verifier with 0 label mismatches on 2,400 rows (`results/24-straights-drill/summary.json`).

### 3b. Mistakes

1. **Wrong training target.** Zero-thinking one-token answers on a 2-action toy drill (Session 001 onward). Phase 0 shows the base model is capable with reasoning, so the adapter is subtracting capability.
2. **Dataset shortcuts.** Board-rank shortcut and 48-of-48 leakage in Session 001; straights absent by construction (`docs/step140-straights-data-audit.md`).
3. **Dev sets that cannot reject a trivial policy.** Every dev set since Session 003 has 3 profitable bets and 1 check per board, so `always_bet` wins. Nobody reported `always_bet` on Session 001's dev set; `scorecard.json` has no always-bet row.
4. **Class-imbalance regression.** Session 003 was 75% bet; the 003-rev fix was reversed in Session 005 (per the deep dive; train file not committed to verify the exact counts).
5. **Stale parent.** Sessions 002–005 all branched from Step 140, which had already memorised the shortcut.
6. **Unweighted cross-entropy vs chip EV.** Clear in the reports (missed winners cause 62–86% of loss).
7. **Plan drift.** The roadmap (`ROADMAP.md`, "Next experiment") still points at the old Session 002 plan.
8. **Disk.** 32 GB of rejected adapters in `runs/inkling-tuning/`.

### 3c. Can we measure in-game learning, and does any session show a real improvement?

**Measuring in-game learning (goal 1).**
- The **only** in-game learning measurements are simplified river games (Studies 11–13). They are paired and descriptive, not a full-hand benchmark. Learning is measured as fresh-versus-frozen reads and calculator-versus-model, not as a change in play over a session.
- The **pre-registered** full-table learning test (GLM, `docs/results.md:266`) found no measurable improvement over a session on chips. "No arm … measurably improves over a session relative to no help" is the repo's own conclusion (`docs/results.md:264`).
- **Static SFT evals cannot answer this.** Sessions 001–005 evaluated frozen decisions on fixed boards. They measure weights, not learning during play. That is the gap the deep dive names, and it is real.
- **Needed instrument:** the Phase 1 SwitchingBot six-seat runner (`6f6f876`) is the right tool. It has not been run, and it needs a frozen-versus-fresh comparison on 120+ hands per seat, with pre-registered metrics. Its output is the first measurement that can answer "does Inkling learn during a game, and how" at the table.

**Did any session show a real improvement with a valid eval?**
- **Session 001 — yes against the original, no against the baseline.** Improvement is over the untuned base on the same 48-decision set. But that set is the training set, and `always_bet` was never scored on it. The release exam is unused. Treat as **not validated**.
- **Session 002 — no.** Loss worse; CI includes 0.
- **Session 003–004 — no.** Both lose to `always_bet` on their own dev set.
- **Session 005 — no.** The +3.68 vs Step 140 is achieved by collapsing to `always_bet` (identical to it, 0.000 bb difference). The verified-hint diagnostic (+1.70) shows that giving the model a correct hand category helps, but that is an inference-time fact, not a trained skill.
- **Phase 0 (not a session, but the best evidence yet):** base with reasoning solves straights 29/36; Step 140 solves 2/36. That is evidence Step 140 damaged a capability, so any future training must start from base with reasoning on.

---

## 4. Roadmap (phased, cost-gated)

**Gates that apply to every phase:**
- Paid API or Tinker spend above 0.01 cents: stop and ask for approval (I will not run it).
- Tinker fine-tuning: `:free` model only, 23:30–05:30 local (enforced by `experiments/training_guard.py`).
- Free local work (llama-server, Python on existing data, replays) is allowed at any time.

### Phase 0 — Re-baseline, $0, local (now)
Goal: a valid baseline before any training.
1. Base Inkling with `reasoning_effort: low` on the existing **6-seat varied-bot** benchmark (seeds 21–40), comparing `none`, `low`, and `low + facts + tracker`. Step 140 as a separate arm. This was the deep dive's Phase 0 and it is still open. The straights drill (`results/23`, `results/24`) does not replace it.
2. Add `always_bet` and `price_only` arms to every dev set. Those two are cheap, deterministic, and expose the current failure mode.
3. Latency budget: base `low` takes ~14 s per decision on the straights drill (`results/23`). Record latency per arm; the live target is <8 s.

### Phase 1 — Goal 1: measure in-game learning, $0, local
1. Run the Phase 1 SwitchingBot runner (`6f6f876`) with 120–200 hand sessions, `reasoning_effort: low`, arms `no_memory`, `frozen_notes`, `fresh_notes`, `tracker`, `oracle`.
2. Pre-register the three metrics the deep dive lists: belief accuracy after switch, river/turn regret after switch, luck-adjusted bb/100.
3. Report intervals. Do not claim learning until the pre-registered rule is met on fresh seeds.

### Phase 2 — Goal 2: fix the training target, free tier only
1. Retire the zero-CoT toy-river SFT loop. Do not run Session 006 on it.
2. Train on **full-table CoT** (the guarded trainer `train_inkling_cot_free.py`) from base, not from Step 140. Reasoning on, sizing with `scaffold` facts.
3. Balance action classes. Score `always_bet` and `price_only` on every dev set.
4. Promote only with a frozen exam on unseen seeds, paired against base `low` and `always_bet`.
5. **Needs your approval before:** any Tinker job that is not `:free`, any run over 0.01 cents, GRPO/RL (cost unknown until quoted), and the Hugging Face upload.

### Phase 3 — Goal 3: live table, free and local first
1. Run the Phase 3 arena (`59559cc`) locally: Inkling against the existing five-bot field, then against Slumbot (`8716709`) for a CFR-based benchmark. $0 local.
2. Mixed strategies (sampled actions) and a latency target before any human match.
3. **Needs your approval before:** any human-facing match, any paid solver or API, and any public release. Human matches will be stopped and you will be asked to approve the format and stakes.

---

## 5. Open items and what I did not run

- **Not run:** `cargo test`, Python tests, any Tinker job, any paid API, and the Phase 1 runner (no results exist yet).
- **Not verifiable from the repo:** the 367 commit figure, the 20,790 LOC figure, the 104,316 hands, the Session 004 and 005 training counts (train files not committed), the Inkling architecture (26.4B / 3.4B), and the GRPO API details.
- **Decision for you:** whether to re-open Sessions 001–002 spend records (they were paid; I cannot confirm approval from the repo).
- **Recommendation:** adopt the Phase 0 re-baseline and Phase 1 learning study before any further Tinker spend. They are free and resolve the largest open question.
