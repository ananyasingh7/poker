import unittest
from collections import Counter, defaultdict
from itertools import combinations

from inkling_best_five import RANKS, WINDOWS, load, score
from prepare_inkling_tune import hand_wins


class BestFiveTest(unittest.TestCase):
    def test_matched_deals_and_best_five(self):
        pairs = defaultdict(list)
        heights = Counter()
        for row in load("deals"):
            cards = row["board"] + row["hole"]
            made = row["category"] == "straight"
            self.assertEqual(hand_wins(row), made)
            combos = list(combinations(cards, 5))

            def strength(combo):
                values = sorted(RANKS.index(card[0]) + 2 for card in combo)
                if values == [2, 3, 4, 5, 14]:
                    return (1, 5)
                if values[-1] - values[0] == 4:
                    return (1, values[-1])
                return (0, *reversed(values))

            self.assertEqual(set(max(combos, key=strength)), set(row["best"]))
            if made:
                heights[strength(row["best"])[1]] += 1
            pairs[row["group"]].append(row)
        self.assertEqual(heights, {high: 2 for high in range(5, 15)})
        self.assertEqual(len(pairs), 20)
        for left, right in pairs.values():
            for key in ("board", "bets", "pot_bb", "fold_percent"):
                self.assertEqual(left[key], right[key])
            self.assertEqual(len(set(left["hole"]) & set(right["hole"])), 1)
            self.assertNotEqual(left["category"], right["category"])
            near = next(r for r in (left, right) if r["category"] == "high card")
            ranks = {c[0] for c in near["board"] + near["hole"]}
            self.assertEqual(max(len(set(w) & ranks) for w in WINDOWS), 4)

    def test_score_penalizes_duplicate_cards_and_bad_bluffs(self):
        answers = []
        for row in load("deals"):
            made = row["category"] == "straight"
            answers.append(
                dict(
                    **row,
                    read={"category": "straight", "cards": [row["hole"][0]] * 5},
                    actions=[
                        {"direct": "bet", "assisted": "bet"},
                        {"direct": "bet" if made else "check", "assisted": "bet"},
                    ],
                )
            )
        result = score(answers)
        self.assertEqual(result["mean_loss_bb"]["direct"], 0)
        self.assertEqual(result["counts"]["straight_fully_correct"], 0)
        self.assertEqual(result["counts"]["high card_called_straight"], 20)
        self.assertEqual(result["counts"]["assisted_bad_bluffs"], 20)
        self.assertFalse(result["passes"])
