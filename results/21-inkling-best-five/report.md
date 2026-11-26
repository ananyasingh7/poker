# Does Inkling bet better after naming its best five cards?

**Keep the direct prompt for step 140.** Neither model met the predeclared rule for testing the best-five prompt more broadly.

Step 140 and the middle copy from Session 004 played 20 new boards. Changing one hole card turned each straight into a near miss. Each hand appeared at two bet sizes. In the second version the same model picked five cards, named the hand, and saw that answer while choosing its bet. The model had access to the original cards in both versions.

| Model | Correct five cards and straight label / 20 | Near misses called straight / 20 | Direct loss | Loss after naming five | Paired savings and 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| step140 | 0 | 1 | 4.83 | 4.87 | -0.04 (-0.41 to +0.28) |
| 204002 | 0 | 6 | 5.08 | 5.08 | +0.00 (-0.41 to +0.42) |

Loss is the expected number of big blinds given up per decision. Positive savings favor naming the five cards. The interval resamples whole boards. Both copies saw the same boards.

| Model and prompt | Missed winning bets / 40 | Missed profitable bluffs / 20 | Bad bluffs made / 20 |
| --- | ---: | ---: | ---: |
| step140, direct | 9 | 0 | 12 |
| step140, assisted | 9 | 0 | 12 |
| 204002, direct | 10 | 0 | 10 |
| 204002, assisted | 9 | 0 | 11 |

## What went wrong with the card read?

Step 140 said “straight” on one of 20 real straights and one of 20 near misses. On its one correct category call it selected 3-5-6-7-8, missing the 4 that would have made 4-5-6-7-8. The Session 004 copy said “straight” on seven real straights and six near misses. Twice it chose the best five cards for a straight, but both times it gave them another name.

Always betting gave up 2.16 expected big blinds per decision here. The drill makes 60 of the 80 bets profitable, so this simple reference helps interpret the loss numbers. For a next diagnostic, supply an exact, code-verified hand description on a fresh set and let the model choose its bet. That measures how much a reliable card read can buy before spending another training run on it.

## Largest change for step 140

Holding 2s Jd on 6h 4s Td 8c 5h, Inkling had high card. It selected 6h 4s Td 8c 5h and called it high card. With 100.3 big blinds in the pot, a 73.66-big-blind bet and a 36.1% fold chance, its action changed from check to bet. This cost 10.86 expected big blinds on that decision.

This drill covers unpaired river boards with seven distinct ranks and no flush. The opponent has exactly top pair and a known fold chance. Human play, unknown opponent ranges and the frequency of straights in ordinary games remain outside the test.

Recalculate the results with `python3 -B experiments/inkling_best_five.py rescore`. Use `run` to replay local inference and `prepare` to regenerate the input after checking historical boards for overlap.

[Frozen protocol](protocol.md) · [Deals](deals.jsonl.gz) · [Step 140 answers](step140.jsonl.gz) · [Session 004 answers](204002.jsonl.gz) · [Full scores](scores.json)
