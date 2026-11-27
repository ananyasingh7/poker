# Session 005 · From a verified card read to a betting decision

Step 140 played each diagnostic decision from cards alone and then with one extra fact: whether its hand beats the opponent at showdown. The fold chance, pot, price, cards and local model stayed the same. Both rounds used the same 32 boards, with a winner and a loser at two prices per board.

Giving the verified fact changed mean loss from 5.86 to 4.16 expected big blinds per decision. Savings were +1.70 with a 95% interval from +0.33 to +3.46. Lower loss means more chips retained under the supplied fold chance.

- Direct: 10 missed winning bets out of 64, 25 expensive bluffs out of 32 and 4 profitable bluffs skipped out of 32.
- Verified: 2 missed winning bets out of 64, 23 expensive bluffs out of 32 and 5 profitable bluffs skipped out of 32.

On one board Inkling held 10♣ Q♦ with 5♠ K♦ 4♦ 9♠ J♥ showing. Its nine-through-king straight beats the described pair of kings. It checked before seeing the verified comparison and bet after seeing it. At that price and fold chance, the change saved 57.34 expected big blinds. The hint changed 11 actions in all, helping on ten and hurting on one.

## What the three copies practiced

The verified fact saved chips under the predeclared rule. We chose hand recognition and tested whether it carried through to direct play. Each copy practiced 320 hand-category answers, 320 showdown comparisons and 640 direct betting decisions.

All three copies started at step 140, using the same 1,280 examples in a different order. Their local test used 32 additional boards. Each model received only the normal cards and betting observation. Those 32 boards are shared by the models, so the three runs are training replicates, not three independent tests.

| Policy on fresh boards | Expected big blinds forgone per decision | Missed winners / 64 | Bad bluffs / 32 | Missed good bluffs / 32 |
| --- | ---: | ---: | ---: | ---: |
| always bet | 2.353 | 0 | 32 | 0 |
| always check | 22.554 | 64 | 0 | 32 |
| price only | 12.453 | 32 | 0 | 0 |
| step140 | 6.037 | 12 | 24 | 3 |
| 225001 | 2.272 | 1 | 30 | 0 |
| 225002 | 2.353 | 0 | 32 | 0 |
| 225003 | 2.353 | 0 | 32 | 0 |

The price-only reference treats every hand as a bluff and bets only when the supplied fold rate makes that bluff profitable.

Copy 225002 ranked in the middle by loss. Its paired savings per decision on the 32 fresh boards were:

- Against always bet: +0.000 bb (95% interval +0.000 to +0.000).
- Against always check: +20.201 bb (95% interval +15.054 to +25.578).
- Against price only: +10.101 bb (95% interval +7.527 to +12.789).
- Against step140: +3.684 bb (95% interval +0.925 to +7.142).

## Did the model actually read hands better?

Asked separately who would win, step 140 got 17 of 32 winners and 17 of 32 losers right. Copy 225002 got 17 winners and 27 losers right. That is 44 correct reads out of 64, up from 34. Every extra correct answer was a losing hand. Yet this same copy bet on every expensive losing bluff when asked for an action. The two questions were separate calls, so this measures consistency across tasks and cannot reveal the model’s private reasoning. [Card control](card-control.json)

**Keep step 140.** The median copy failed the development comparison. The reserved exam and paired game seeds remain unused. No public release or human match follows from this result.

Reproduce the scores from the archived actions with `python3 -B experiments/inkling_session005.py rescore`. For a full run use `prepare`, `diagnose`, `baseline`, `train` and `score` in order with the local training environment. The diagnostic establishes behavior in this simplified river drill, where an opponent’s hand class and fold chance are supplied.

[Frozen protocol](protocol.md) · [Diagnostic scores](diagnosis.json) · [Fresh development scores](results.json) · [Training manifest](manifest.json)

All three copies used the verified free Tinker model and completed 40 updates. The local conversions each passed 289 checks. Portable weights and conversion records were backed up and hash-verified on FastSSD under `inkling-backups/session-005-verified`. [Weight identifiers and checksums](weights.json)
