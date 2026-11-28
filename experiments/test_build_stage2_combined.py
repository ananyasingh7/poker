# ABOUTME: Unit tests for experiments/build_stage2_combined.py (merge + tokenize).
"""Unit tests for build_stage2_combined (merge, validators, tokenization)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_fulltable_sft import build_policy_v1_example, validate_prompt_leakage
from build_stage2_combined import (
    combined_stats,
    filter_token_rows,
    merge_examples,
    read_examples,
    tokenize_examples,
    write_dataset,
)
from build_fulltable_sft import (
    build_deterministic_facts,
    _cot_2a,
    parse_card,
    card_token,
)
import json
import tempfile


def make_example(action="check", amount=None, seed=1, street="river", source="pokerbench_gto", user_extra=None):
    hole = [parse_card("Ah") or (0, 0), parse_card("Kh") or (1, 0)]
    board = [
        parse_card(t) or (0, 0)
        for t in ("Ad", "Kd", "Qd", "2c", "3c")[: (4 if street == "turn" else 5 if street == "river" else 3)]
    ]
    facts = build_deterministic_facts(hole, board, 10, 0)
    hole_tokens = [card_token(r, s) for r, s in hole]
    board_tokens = [card_token(r, s) for r, s in board]
    think = _cot_2a(street, facts, hole_tokens, board_tokens, action, amount)
    game_state = {
        "street": street,
        "hero_cards": hole_tokens,
        "board": board_tokens,
        "pot": 10,
        "to_call": 0,
    }
    return build_policy_v1_example(
        game_state,
        facts,
        think,
        action,
        amount,
        meta={
            "source": source,
            "street": street,
            "prompt_sha256": f"{seed:064x}",
        },
    )


class TestMergeExamples(unittest.TestCase):
    def test_merge_dedupes_and_counts(self):
        examples = [
            make_example(seed=1),
            make_example(seed=1),  # duplicate prompt hash
            make_example(seed=2, action="fold", street="turn"),
        ]
        unique, rejected = merge_examples(examples)
        self.assertEqual(len(unique), 2)
        self.assertEqual(rejected.get("duplicates"), 1)

    def test_merge_rejects_inconsistent_cot(self):
        valid = [make_example(seed=3, action="check"), make_example(seed=31, action="fold")]
        example = make_example(seed=32, action="check")
        example["assistant"] = example["assistant"].replace('"check"', '"fold"')
        unique, rejected = merge_examples(valid + [example])
        self.assertEqual(len(unique), 2)
        self.assertEqual(sum(rejected.values()), 1)

    def test_merge_rejects_bad_action(self):
        valid = [make_example(seed=4, action="check"), make_example(seed=41, action="fold")]
        bad = make_example(seed=42, action="check")
        bad["action"] = "all_in"
        unique, rejected = merge_examples(valid + [bad])
        self.assertEqual(len(unique), 2)
        self.assertEqual(sum(rejected.values()), 1)

    def test_merge_empty_raises(self):
        with self.assertRaises(ValueError):
            merge_examples([])

    def test_merge_imbalance_guard(self):
        examples = [make_example(seed=i, action="check") for i in range(10)]
        with self.assertRaises(ValueError):
            merge_examples(examples, max_class_share=0.5)

    def test_merge_leakage_guard(self):
        example = make_example(seed=5)
        from build_fulltable_sft import prompt_hash

        excluded = {prompt_hash(example["user"])}
        with self.assertRaises(ValueError):
            merge_examples([example], exclude_hashes=excluded)


class TestCombinedStats(unittest.TestCase):
    def test_stats_by_source_street_action(self):
        examples = [
            make_example(seed=6, street="river", source="pokerbench_gto", action="check"),
            make_example(seed=7, street="flop", source="rust_lab", action="raise_to", amount=5),
        ]
        stats = combined_stats(examples, {"duplicates": 1})
        self.assertEqual(stats["total"], 2)
        self.assertEqual(stats["by_source"], {"pokerbench_gto": 1, "rust_lab": 1})
        self.assertEqual(stats["by_street"]["river"], 1)
        self.assertEqual(stats["by_street"]["flop"], 1)
        self.assertEqual(stats["by_action"]["raise_to"], 1)
        self.assertEqual(stats["rejected"], {"duplicates": 1})


class TestRoundTrip(unittest.TestCase):
    def test_read_examples_validates_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ex.jsonl"
            write_dataset([make_example(seed=8)], path)
            loaded = read_examples(path)
            self.assertEqual(len(loaded), 1)
            bad = Path(tmp) / "bad.jsonl"
            bad.write_text('{"system": "x"}\n')
            with self.assertRaises(ValueError):
                read_examples(bad)


class TestTokenize(unittest.TestCase):
    def test_tokenize_with_mock_renderer(self):
        def factory(_model):
            class FakeInput:
                def to_ints(self):
                    return [1, 2, 3]

            class FakeRenderer:
                def build_supervised_example(self, messages, **kwargs):
                    return FakeInput(), None

            return FakeRenderer(), None

        examples = [make_example(seed=9), make_example(seed=10, street="turn", action="call")]
        rows, dropped = tokenize_examples(examples, renderer_factory=factory)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["tokens"], [1, 2, 3])
        self.assertEqual(rows[0]["weight"], 1.0)
        self.assertEqual(dropped, {"over_max_length": 0, "render_error": 0})

    def test_filter_token_rows_drops_long(self):
        rows = [{"tokens": [1] * 5}, {"tokens": [1] * 100}]
        kept, dropped = filter_token_rows(rows, 50)
        self.assertEqual(len(kept), 1)
        self.assertEqual(dropped, 1)


if __name__ == "__main__":
    unittest.main()
