import json
import unittest

from inkling_session005 import category, measure, read, verified, view


class VerifiedHandStudy(unittest.TestCase):
    def test_separate_diagnostic_training_and_gate(self):
        seen_boards, seen_rates = set(), set()
        for split, size in [("diagnostic", 32), ("source", 160), ("dev", 32)]:
            obs = [view(r) for r in read(split) if r["kind"] == "combined"]
            boards = {tuple(sorted(v["board"])) for v in obs}
            rates = {v["estimated_opponent_fold_percent"] for v in obs}
            self.assertEqual(
                (len(boards), len(rates), len(obs)), (size, size, size * 4)
            )
            self.assertFalse(seen_boards & boards or seen_rates & rates)
            seen_boards.update(boards)
            seen_rates.update(rates)

    def test_verified_fact_and_oracle_cost(self):
        rows = read("diagnostic")
        for original, hinted in zip(rows, verified(rows), strict=True):
            obs = view(hinted)
            text = obs.pop("verified_showdown_result")
            self.assertEqual(view(original), obs)
            self.assertEqual(original["messages"][0], hinted["messages"][0])
            if category(obs) in (
                "straight",
                "flush",
                "straight flush",
                "two pair",
                "three of a kind",
            ):
                self.assertIn("win", text)
            if category(obs) == "high card":
                self.assertIn("lose", text)
            self.assertNotIn("bet", text)
        perfect = [dict(r, answer=r["target"]) for r in rows]
        self.assertEqual(measure(rows, perfect)["loss"], 0)
        self.assertGreater(measure(rows, rule="always_bet")["loss"], 0)
        with self.assertRaises(ValueError):
            measure(rows, list(reversed(perfect)))
