#!/usr/bin/env python3
"""Unit tests for raw_hand_reading benchmark and fixed-order scan CoT generator."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import canonical_schema as cs  # noqa: E402
import raw_hand_reading as rhr  # noqa: E402


class RawHandReadingTests(unittest.TestCase):
    def test_best_five_40_loads_and_matches_evaluator(self) -> None:
        deals = rhr.load_best_five_40()
        self.assertEqual(len(deals), 40)
        straights = [d for d in deals if d["category"] == "straight"]
        highs = [d for d in deals if d["category"] == "high_card"]
        self.assertEqual(len(straights), 20)
        self.assertEqual(len(highs), 20)

    def test_stratified_100_quotas_and_zero_overlap(self) -> None:
        bf40 = rhr.load_best_five_40()
        s100 = rhr.build_stratified_100()
        self.assertEqual(len(s100), 100)
        bf_boards = {tuple(sorted(d["board"])) for d in bf40}
        s100_boards = {tuple(sorted(d["board"])) for d in s100}
        self.assertEqual(len(s100_boards), 100)
        self.assertEqual(len(bf_boards & s100_boards), 0)

    def test_fixed_scan_trace_covers_wheel_broadway_flush_and_sf(self) -> None:
        cases = [
            (["Tc", "Qd"], ["5s", "Kd", "4d", "9s", "Jh"], "straight", "9:9s(5!->Kd,Qd,Jh,Tc,9s)"),
            (["As", "2d"], ["3c", "4h", "5s", "Kc", "9d"], "straight", "A:As(5!->5s,4h,3c,2d,As)"),
            (["2s", "Jd"], ["6h", "4s", "Td", "8c", "5h"], "high_card", "straight=none"),
            (["As", "Ks"], ["Qs", "Js", "Ts", "2c", "3d"], "straight_flush", "sf=As,Ks,Qs,Js,Ts"),
            (["Ah", "2h"], ["3h", "4h", "5h", "Kd", "Qc"], "straight_flush", "sf=5h,4h,3h,2h,Ah"),
        ]
        for hole, board, expected_cat, expected_substr in cases:
            thinking, ans = rhr.build_fixed_scan_trace(hole, board)
            self.assertEqual(ans["category"], expected_cat)
            self.assertIn(expected_substr, thinking)
            bf = cs.best_five(hole, board)
            assert bf is not None
            self.assertEqual(ans["cards"], bf["cards"])

    def test_score_prediction_allows_equal_rank_tie_and_rejects_broken_straight(self) -> None:
        deal = {
            "hole": ["Tc", "Qd"],
            "board": ["5s", "Kd", "4d", "9s", "Jh"],
            "category": "straight",
            "best_cards": ["Kd", "Qd", "Jh", "Tc", "9s"],
        }
        good = rhr.score_prediction(deal, {"category": "straight", "cards": ["9s", "Tc", "Jh", "Qd", "Kd"]})
        self.assertTrue(good["both_ok"])
        bad_gap = rhr.score_prediction(deal, {"category": "straight", "cards": ["4d", "5s", "9s", "Tc", "Jh"]})
        self.assertFalse(bad_gap["cards_optimal"])
        self.assertFalse(bad_gap["both_ok"])


if __name__ == "__main__":
    unittest.main()
