# Step 140 training data: straights coverage and board-rank shortcuts

Task t_e4e8e11b. Research only. Local files and local Python only: zero API calls, zero Tinker calls, no training. No code was changed.

**Scope.** "Step 140" here is the Session 001 river adapter (`results/14-inkling-finetuning/`, selected checkpoint 140 of 219). It is not Session 004 or 005. Its training file is `results/14-inkling-finetuning/train.jsonl.gz` (7,039 rows, sha256 `63c0778c…71e6`, matching `manifest.json`).

## Bottom line

1. **Straights are absent by construction, not just under-represented.** Across all 7,039 training rows there is 0 made straight, 0 five-card straight board, and 0 flush, full house, quads or straight flush. The generator rejects them explicitly.
2. **The only winning card signal is "both hole cards pair a board rank."** In every card-bearing row, hole-card/board rank matches are 0 or 2, never 1. Hero wins only with trips or two pair. A hand that makes a straight has 0 hole/board matches in 35 of 36 Phase 0 straight cases, and 0 matches in the training data means "lose." That is the most direct explanation for the `high_card` collapse.
3. **Leakage exists in two places.** The `table` format hands the model the answer in text (`your_hand`), and the `plain` format states the win/lose result (`if_called`). The `hand_read` label is a pure function of the match count, which is a shortcut rather than hand evaluation.
4. **The label rule itself is correct.** All 5,760 pricing rows agree with an expected-chips rule I recomputed (Section 4). The gaps are in coverage, not in the labels.
5. **Recommendation:** do not run Tinker yet. Fix the coverage gap first: add made straights, one-pair hands that lose to the top pair, and varied top board ranks, with held-out eval deals excluded. Building the data costs $0. Any training run is roughly $0.28 per epoch for the new rows, or about $1.24 to retrain the full mix. Both are above your 0.01-cent threshold, so they need your approval.

## 1. Straight coverage (question 1)

Hand categories were computed with a local 7-card evaluator (`/tmp/s140audit/evalhand.py`, not committed). It checks every 5-of-7 combination and verifies the categories against the label-generation logic.

Rows by format and the hero's best 7-card category:

| Format (rows) | high_card (draw / no draw) | pair (draw / no draw) | trips | two_pair | straight | flush | full house / quads / SF |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| cards_only (1,920) | 668 (532 / 136) | 612 (364 / 248) | 312 | 328 | **0** | **0** | 0 |
| table (1,920) | 668 (532 / 136) | 612 (364 / 248) | 312 | 328 | **0** | **0** | 0 |
| hand_read (1,279) | 334 (266 / 68) | 306 (182 / 124) | 311 | 328 | **0** | **0** | 0 |
| plain (1,920) | no cards | | | | | | |

- **Made straight (hero 5-of-7):** 0 rows. The 7-card sets never contain 5 consecutive ranks.
- **Five-card straight board:** 0 rows.
- **Straight draw** (4 ranks inside one 5-rank window, no made straight): 896 cards_only rows, 896 table rows and 448 hand_read rows. These are all losing hands in the training labels. The 448 hand_read rows are 35% of the 1,279 hand-read deals. The card formats reuse the same deals (see 1c).
- **Board diversity:** the top board rank is always 10 (T) or 11 (J) (1,013 / 907 cards_only rows; 671 / 608 hand_read rows), and boards are always five distinct ranks.
- **Effective sample size:** the 3,840 card-bearing rows in cards_only and table come from only 1,279 distinct (board, hole) deals. These sit on 131 distinct board rank-sets. Each deal appears about three times with different pot, bet and fold-rate values.

## 2. Does the label or prompt leak a board-rank shortcut? (question 2)

**2a. Generator causes (`experiments/inkling_overnight.py`).**
- L74: `high = high or rng.choice([10, 11])`. The top board card is always T or J.
- L69 (docstring) and L78: boards are "unpaired, no four-to-a-straight," and any board with four cards in a 5-window is rejected. Straight draws can only come from the hole cards.
- L82–87 (strong hands): the hole cards are a copy of one board rank, drawn from `board_ranks[1..4]`, which gives trips. Alternate strong hands (`experiments/inkling_sleep_study.py:36`) give two pair.
- L88–92 (air hands): the two hole ranks are distinct and not on the board. L90 rejects any hand with `straight(board+hole)`, so straights are removed on purpose.
- Flushes cannot happen: 5 board cards use at most 2 of any suit, and the hole cards add at most 2 more.
- `experiments/inkling_sleep_study.py:39–41` (alternate weak hands): the pocket pair is drawn from ranks 2–9 that are not on the board. So the losing pair is always below the top board card, and an equal or higher pair never occurs.

**2b. Hand-read label is a hole-board match count.**
- Matches are 0 (640 rows, all `lose`) or 2 (639 rows, all `win`). The count of 1 never occurs (`hand_read` in the counts from `/tmp/s140audit/analyze3.py`).
- This is a shortcut, not hand evaluation. "Do both hole ranks appear on the board" gives 100% accuracy on this file and is wrong for straights, flushes, and any single-pair hand that involves a board card.
- Board-only features do not predict the label. Boards are always unpaired, and the win rate is about 50% for both top-card values (T: 329 win / 342 lose; J: 310 / 298). So there is no pure board-only leak. The shortcut needs the hole cards.

**2c. Prompt leaks.**
- `table` format (1,920 rows): `experiments/inkling_sleep_study.py:50` and `variants()` lines 33–41 write the answer into the prompt (`your_hand`: "three of a kind; beats Seat 1", "two pair; beats Seat 1", "one pair below top pair; loses to Seat 1", "unpaired high card; loses to Seat 1"). Table-format scores therefore say nothing about card reading. `prepare_inkling_tune.py:62` checks this text against the label.
- `plain` format (1,920 rows): `if_called` states win/lose. These rows teach pricing only.
- `hand_read` format: the opponent is fixed as "exactly one pair of the board's highest rank" (1,279 rows, one fixed string).
- The `cards_only` prompt carries no hint. Its only shortcut is the match rule above.

**2d. Seeding.** `inkling_sleep_study.py:28–30` seeds each deal with `f'{pot}/{bet}/{strong}'`. The same pot, bet and win state always produce the same cards. This is why a deal is reused about three times.

## 3. Is `high_card` over-prediction explained by under-representation of straights? (question 3)

Partly, but the better explanation is absence plus a shortcut.

- **Absence:** 0 of 7,039 rows contain a straight. This is not under-representation. The model never saw a straight label, and the generator forbids them.
- **Shortcut:** the only "win" signal in training is a hole/board pair. A straight usually has no hole/board pair. In the Phase 0 frozen set (`experiments/inkling_phase0_diag.py:37–40` sources, 36 straight cases), **35 of 36 straights have 0 hole/board matches** (20 of 20 `best_five`, 15 of 16 `session004_dev`). The 1 remaining case has 1 match. Zero matches in training means `lose`, which maps to `high_card`. That matches the observed 31/36 `high_card` for `step140_none`.
- **Task format mismatch:** the Phase 0 prompt (`inkling_phase0_diag.py`, READ text near L46–51) asks for the best five cards and a named category. Step 140 was never trained on that output. The drill trained only `check/bet` and `win/lose`. So part of the Phase 0 failure is an out-of-distribution task.
- **Eval overlap:** the 104 Phase 0 deals have no exact overlap with the 1,279 training deals, and only 6 of 104 board rank-sets appear in training.
- **Limits:** the per-case predictions were not kept (the `straights/` folder has only summaries), so the 0-match → `high_card` link is an inference from the data and the summary counts, not a per-row trace. Phase 0 also reports `reasoning_tokens` as 0, so reasoning cannot be ruled in or out directly.

This also corrects the wording in `results/23-phase0-inkling-baseline/REPORT.md`. That report calls the failure a weights problem introduced by the adapter. The adapter did learn a shortcut, but the training data never contained straights to learn from. Base-low solving 29/36 shows the base model computes the hand when it reasons. Step 140 did not learn that computation.

## 4. Label correctness (verified)

- Pricing rows (plain, cards_only, table; 5,760 rows): the label matches an expected-chips rule (bet iff EV > 0, with fold probability f, pot P, bet B, win W: EV = f·P + (1−f)·(W ? P+B : −B)). Agreement is 100%.
- Hand-read rows (1,279): the label matches a 7-card evaluation where a hero with trips or two pair wins, and a hero with high card or a pocket pair below the top card loses. Agreement is 100%.
- Pair vs top board: all 306 hero pairs are below the top board rank. None are tied or above.
- `prepare_inkling_tune.py:38` contains straight logic (`hand_wins`), but the generator never produces a straight, so that branch is dead code for this file.

## 5. Recommendation

**Fix before any further Tinker run (data build, $0):**

1. **Add made straights.** Allow the hero's hole cards to complete a straight with the board. Label them `win` (they beat top pair) for hand-read and value bets. Include straights that use 0 hole/board matches, since that is the failure mode. Board top ranks should range over 2–A, not only T/J.
2. **Add one-pair hands with one board match.** Use lower-pair hands (`lose`). Exclude or explicitly label top-pair ties, since they need kickers.
3. **Add straight draws that miss.** Keep them as `lose`. These are the main bluff candidates in a river drill, so they should be trained, not just avoided.
4. **Vary top board ranks** (change the T/J-only choice at `inkling_overnight.py:74`). This removes the T/J-only distribution.
5. **Remove the answer from the table prompt**, or keep the table format as a separate ablation. Scores on that format are not card-reading evidence.
6. **Keep eval deals out of training.** Exclude the 104 Phase 0 deals and the 288-case release challenge from any generated set. `prepare_inkling_tune.py:82–86` already checks for reserved prompts, so extend that check to cover card deals.
7. **Keep the output schema.** Do not mix the Phase 0 category-naming task into the drill. Test it separately, or decide explicitly to add it as a new objective.

**Size and cost estimate.**
- Row size, measured from `train.jsonl`: cards_only about 688 chars, table about 740, hand_read about 362, plain about 472. Session 001's ledger gives 1,230,597 training tokens for 7,039 rows, or about 175 tokens per row. Its billing was $0.9229, or about $0.75 per million training tokens.
- Proposed additions: about 1,200 new deals (about 400 straight wins, 400 one-pair losses, 400 misses), each in cards_only and hand_read. That is about 2,400 rows, about 0.38M training tokens, or **about $0.28 per epoch**.
- Full retrain of the mix: 9,439 rows, about 1.65M tokens, or **about $1.24**, plus any hosted evaluation.
- Generating the data locally: **$0**.
- Both paid figures are above your 0.01-cent threshold, so they require your approval. Training must also run only in the 11:30 PM–5:30 AM window.

## 6. Method and reproduction

- Read-only analysis. The training file was decompressed to `/tmp/s140_train.jsonl` and never committed. Analysis scripts are in `/tmp/s140audit/` (`evalhand.py`, `analyze*.py`, `phase0_composition.py`). They are not in the repo. Say if you want them committed under `experiments/`.
- Source of truth for generation: `experiments/inkling_overnight.py` (`cards`, `straight`, `RULES`), `experiments/inkling_sleep_study.py` (`variants`, `prepare`), `experiments/prepare_inkling_tune.py` (`hand_wins`, `classify`, `prepare`), `experiments/inkling_bluff_practice.py` (plain pricing).
- The source dataset `runs/inkling-sleep-v1` is not in this worktree (`runs/` is absent), so the audit works from the shipped `train.jsonl.gz` and its checksum.
- I did not open the external deep-dive file in `~/.gemini/`, because it is outside this worktree.

## Related files

- `results/14-inkling-finetuning/train.jsonl.gz`, `manifest.json`, `config.json`, `session-001.md`
- `results/15-inkling-audit/report.md` (the earlier board-rank shortcut finding, line 21)
- `results/23-phase0-inkling-baseline/REPORT.md` and `straights/summary.json`
- `docs/inkling-research-review.md:55` (prior flag: "a model can pass a card-reading task using only whether its hole cards match ranks")
