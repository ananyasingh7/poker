#!/usr/bin/env python3
"""Unit tests for build_raw_scan_sft dataset generator."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_raw_scan_sft as brs  # noqa: E402
import canonical_schema as cs  # noqa: E402
import raw_hand_reading as rhr  # noqa: E402


class BuildRawScanSftTests(unittest.TestCase):
    def test_generates_verified_zero_overlap_records(self) -> None:
        records, stats = brs.generate_training_records(
            200, seed=42, direct_prompt_ratio=0.7, counterfactual_pair_ratio=0.3
        )
        self.assertGreaterEqual(len(records), 180)
        self.assertEqual(stats["held_out_board_overlap"], 0)
        self.assertIn("direct", stats["by_prompt_mode"])
        self.assertIn("fixed_scan", stats["by_prompt_mode"])
        self.assertIn("straight", stats["by_category"])

        # Every single answer must exactly match canonical_schema.best_five
        for rec in records:
            bf = cs.best_five(rec["hole"], rec["board"])
            assert bf is not None
            assistant_parts = rec["messages"][2]["content"]
            think = assistant_parts[0]["thinking"]
            ans = json.loads(assistant_parts[1]["text"])
            self.assertEqual(ans["category"], bf["category"])
            self.assertEqual(ans["cards"], bf["cards"])
            self.assertIn("unpack:", think)
            self.assertIn("ranks:", think)
            self.assertIn("suits:", think)

        # Double-check zero overlap with held-out suites
        held_boards = {
            tuple(sorted(r["board"]))
            for r in rhr.load_best_five_40() + rhr.build_stratified_100()
        }
        train_boards = {tuple(sorted(rec["board"])) for rec in records}
        self.assertEqual(len(held_boards & train_boards), 0)


if __name__ == "__main__":
    unittest.main()
