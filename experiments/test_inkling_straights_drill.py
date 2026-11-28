"""ABOUTME: Tests straights drill labels against an independent brute-force 7-card evaluator.
ABOUTME: Also checks held-out deal exclusion in the generator and in prepare_inkling_tune."""
import itertools
import json
from collections import Counter
import random
import tempfile
import unittest
from pathlib import Path

import inkling_straights_drill as drill
from prepare_inkling_tune import classify, deal_key, held_out_deal_keys, reserved_deal_keys

RANKS = "23456789TJQKA"
OPPONENT_VIEW = {"opponent_hand": "exactly one pair of the board's highest rank"}


def rank5(five):
    """Independent five-card score: a tuple that orders like poker hand value."""
    values = sorted((RANKS.index(card[0]) + 2 for card in five), reverse=True)
    flush = len({card[1] for card in five}) == 1
    unique = sorted(set(values), reverse=True)
    straight_high = None
    if len(unique) == 5:
        if unique[0] - unique[4] == 4:
            straight_high = unique[0]
        elif unique == [14, 5, 4, 3, 2]:
            straight_high = 5
    groups = sorted(((count, rank) for rank, count in Counter(values).items()), reverse=True)
    shape = [count for count, _ in groups]
    ordered = [rank for _, rank in groups]
    if straight_high and flush:
        return (8, straight_high)
    if shape[0] == 4:
        return (7, *ordered)
    if shape == [3, 2]:
        return (6, *ordered)
    if flush:
        return (5, *values)
    if straight_high:
        return (4, straight_high)
    if shape[0] == 3:
        return (3, *ordered)
    if shape[:2] == [2, 2]:
        return (2, *ordered)
    if shape[0] == 2:
        return (1, *ordered)
    return (0, *values)


def best_of_seven(cards):
    return max(rank5(five) for five in itertools.combinations(cards, 5))


def independent_win(hero, board, high):
    """Seat 1 holds two cards of the board's top rank, using suits that are not on the board."""
    free = [suit for suit in "cdhs" if RANKS[high - 2] + suit not in board]
    opponent = board + [RANKS[high - 2] + free[0], RANKS[high - 2] + free[1]]
    mine, theirs = best_of_seven(hero), best_of_seven(opponent)
    if mine == theirs:
        raise AssertionError("tie reached the generator")
    return mine > theirs


def label_from_pipeline(board, hole):
    """Win flag as prepare_inkling_tune.classify reads it for a hand-read row."""
    fmt, win = classify(dict(board=board, hole=hole, **OPPONENT_VIEW))
    assert fmt == "hand_read"
    return win


def eval_view(row):
    return json.loads(row["messages"][1]["content"])


class IndependentEvaluatorTests(unittest.TestCase):
    def test_straight_using_zero_board_matches_wins(self):
        board, hole = ["Kc", "9d", "8h", "7s", "2c"], ["6h", "5d"]
        self.assertEqual(best_of_seven(board + hole)[0], 4)
        self.assertEqual(drill.category(board + hole), drill.STRAIGHT)
        self.assertTrue(drill.hero_beats_seat1(board + hole, 13))
        self.assertTrue(label_from_pipeline(board, hole))

    def test_straight_using_one_hole_card_wins(self):
        board, hole = ["9d", "8h", "7s", "5c", "2d"], ["6h", "Kc"]
        self.assertEqual(best_of_seven(board + hole)[0], 4)
        self.assertTrue(drill.hero_beats_seat1(board + hole, 9))
        self.assertTrue(independent_win(board + hole, board, 9))
        self.assertTrue(label_from_pipeline(board, hole))

    def test_missed_straight_draw_loses(self):
        board, hole = ["Kc", "9d", "8h", "3s", "2c"], ["7h", "6d"]
        self.assertEqual(best_of_seven(board + hole)[0], 0)
        self.assertTrue(drill.has_straight_draw(board + hole, hole))
        self.assertFalse(drill.hero_beats_seat1(board + hole, 13))
        self.assertFalse(label_from_pipeline(board, hole))

    def test_one_pair_below_top_loses(self):
        board, hole = ["Kc", "9d", "8h", "3s", "2c"], ["3h", "4d"]
        self.assertEqual(best_of_seven(board + hole)[0], 1)
        self.assertFalse(drill.hero_beats_seat1(board + hole, 13))
        self.assertFalse(independent_win(board + hole, board, 13))
        self.assertFalse(label_from_pipeline(board, hole))

    def test_top_pair_tie_is_refused(self):
        board, hole = ["Kc", "9d", "8h", "3s", "2c"], ["Kh", "5d"]
        with self.assertRaises(drill.KickerTie):
            drill.hero_beats_seat1(board + hole, 13)

    def test_generated_deals_match_independent_evaluator(self):
        rng = random.Random(7)
        for kind in drill.KIND_COUNTS:
            for _ in range(25):
                board, hole, high = drill.sample_deal(rng, kind)
                cards = board + hole
                expected = independent_win(cards, board, high)
                self.assertEqual(drill.hero_beats_seat1(cards, high), expected, (kind, cards))
                self.assertEqual(label_from_pipeline(board, hole), expected, (kind, cards))
                category = best_of_seven(cards)[0]
                if kind.startswith("straight"):
                    self.assertEqual(category, 4, (kind, cards))
                if kind == "pair_loss":
                    self.assertEqual(category, 1, (kind, cards))
                if kind == "draw_miss":
                    self.assertEqual(category, 0, (kind, cards))
                    self.assertTrue(drill.has_straight_draw(cards, hole), (kind, cards))

    def test_boards_cover_top_ranks_seven_to_ace(self):
        rng = random.Random(11)
        tops = {drill.sample_board(rng)[1] for _ in range(300)}
        self.assertEqual(tops, set(range(7, 15)))


class GeneratorTests(unittest.TestCase):
    def test_rows_keep_the_training_schema_and_avoid_the_table_answer(self):
        rows, stats = drill.generate({"straight_no_match": 4, "pair_loss": 4}, seed=3)
        self.assertEqual(len(rows), 16)
        self.assertEqual(stats["straight_no_match/win"], 4)
        self.assertEqual(stats["pair_loss/lose"], 4)
        for row in rows:
            self.assertEqual(list(row), ["messages"])
            self.assertEqual([m["role"] for m in row["messages"]], ["system", "user", "assistant"])
            self.assertNotIn("your_hand", row["messages"][1]["content"])

    def test_generator_skips_reserved_deals(self):
        first, _ = drill.generate({"draw_miss": 20, "pair_loss": 20}, seed=5)
        reserved = {deal_key(eval_view(row)) for row in first[:40:2]}
        rows, stats = drill.generate({"draw_miss": 20, "pair_loss": 20}, seed=5, reserved=reserved)
        self.assertGreater(stats["excluded_reserved_deal"], 0)
        self.assertFalse({deal_key(eval_view(row)) for row in rows} & reserved)

    def test_phase0_and_release_challenge_deals_are_reserved(self):
        keys = held_out_deal_keys()
        self.assertEqual(len(keys), HELD_OUT_DEAL_COUNT)
        rows, _ = drill.generate({"straight_paired": 30, "draw_miss": 30}, seed=9, reserved=keys)
        self.assertFalse({deal_key(eval_view(row)) for row in rows} & keys)


class PrepareHeldOutTests(unittest.TestCase):
    def test_reserved_deal_keys_include_dev_and_exam_deals(self):
        row = {"messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": json.dumps(dict(board=["Kc", "9d", "8h", "3s", "2c"], hole=["7h", "6d"]))},
            {"role": "assistant", "content": '{"action":"lose"}'},
        ]}
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp)
            for name in ("dev.jsonl", "final-exam.jsonl"):
                (dataset / name).write_text(json.dumps(row) + "\n")
            keys = reserved_deal_keys(dataset)
        self.assertIn(deal_key(dict(board=["Kc", "9d", "8h", "3s", "2c"], hole=["7h", "6d"])), keys)


# 104 Phase 0 deals, plus 192 unique deals behind the 288 release-challenge rows (no overlap).
HELD_OUT_DEAL_COUNT = 296

if __name__ == "__main__":
    unittest.main()
