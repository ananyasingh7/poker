#!/usr/bin/env python3
"""Unit tests for pokerbench_eval.py.

All fixtures are inline and synthetic: no network access and no live local
server is required. The evaluation loop is exercised through a subclass that
fakes the HTTP transport.

Covers:
- prompt/action extraction and column priority (preflop SHHS + postflop prompt)
- street detection
- action canonicalization (single actions + solver mixed frequencies)
- reasoning-trace extraction (reasoning_effort=none and reasoning_effort=low)
- SHA-256 leakage guard between train and test splits
- stratified sampling (determinism, balance, quotas)
- manifest SHA-256
- scoring and metric aggregation (exact/type match, per-street, sizing MAE)
- local-only endpoint guard (remote endpoints are refused)
- resumable evaluation loop with a fake transport
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pokerbench_eval import (
    ActionLabel,
    LocalEvalRunner,
    allocate_quotas,
    canonicalize_action,
    detect_street,
    drop_overlap,
    enforce_no_overlap,
    evaluate_response,
    extract_action,
    extract_prompt,
    extract_reasoning_and_action,
    load_dataset_rows,
    normalize_row,
    parse_action_label,
    prompt_hash,
    score_prediction,
    sha256_file,
    stratified_sample,
    summarize_results,
    write_manifest,
)
from training_guard import require_local_endpoint


# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------

def preflop_row(prompt: str = "Pre-flop: Ah Kd, raised pot, action on you.", action: str = "Raise 3x") -> dict:
    return {"SHHS": prompt, "Action": action}


def postflop_row(prompt: str = "Flop: As Kh 7d. Pot 100. You hold Ah Kd.", action: str = "Bet 75") -> dict:
    return {"prompt": prompt, "output": action}


def mixed_dataset(n_per_class: int = 4) -> list[dict]:
    """Deterministic dataset touching all four streets and main action classes."""
    actions = ["Fold", "Check", "Call 100", "Bet 50", "Raise 2.5x", "All-in"]
    streets = ["Pre-flop", "Flop", "Turn", "River"]
    rows = []
    for i in range(n_per_class):
        for j, action in enumerate(actions):
            for k, street in enumerate(streets):
                rows.append(
                    postflop_row(
                        prompt=f"{street}: board {i}-{j}-{k}. Pot 100.",
                        action=action,
                    )
                )
    return rows


class FakeRunner(LocalEvalRunner):
    """LocalEvalRunner with a canned, local-endpoint-valid transport."""

    def __init__(self, responses: dict[str, str], model: str = "inkling:free") -> None:
        super().__init__("http://127.0.0.1:8000", model=model)
        self.responses = responses
        self.calls: list[dict] = []

    def _post_json(self, path: str, payload: dict) -> dict:
        # Mirror the real transport's defense-in-depth endpoint validation.
        require_local_endpoint(self.endpoint)
        self.calls.append(payload)
        prompt = payload["messages"][-1]["content"]
        content = self.responses.get(prompt, '{"action": "Check"}')
        return {
            "choices": [{"message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 42, "completion_tokens": 7},
        }


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

class TestExtraction(unittest.TestCase):
    def test_preflop_row_uses_shhs_and_action(self):
        row = preflop_row()
        self.assertIn("Ah Kd", extract_prompt(row))
        self.assertEqual(extract_action(row), "Raise 3x")

    def test_postflop_row_uses_prompt_and_output(self):
        row = postflop_row()
        self.assertIn("As Kh 7d", extract_prompt(row))
        self.assertEqual(extract_action(row), "Bet 75")

    def test_prompt_key_priority(self):
        row = {"prompt": "PROMPT", "instruction": "INSTRUCTION", "Action": "Fold"}
        self.assertEqual(extract_prompt(row), "PROMPT")
        row = {"instruction": "INSTRUCTION", "Action": "Fold"}
        self.assertEqual(extract_prompt(row), "INSTRUCTION")

    def test_action_key_priority(self):
        row = {"prompt": "P", "output": "OUT", "Action": "GOLD"}
        self.assertEqual(extract_action(row), "OUT")
        row = {"prompt": "P", "Action": "GOLD"}
        self.assertEqual(extract_action(row), "GOLD")

    def test_missing_prompt_raises(self):
        with self.assertRaises(ValueError):
            extract_prompt({"Action": "Fold"})

    def test_missing_action_raises(self):
        with self.assertRaises(ValueError):
            extract_action({"prompt": "P"})

    def test_detect_street_each_street(self):
        self.assertEqual(detect_street("Pre-Flop: Ah Kd"), "preflop")
        self.assertEqual(detect_street("preflop spot"), "preflop")
        self.assertEqual(detect_street("Flop: As Kh 7d"), "flop")
        self.assertEqual(detect_street("Turn: As Kh 7d 2c"), "turn")
        self.assertEqual(detect_street("River: As Kh 7d 2c 9h"), "river")

    def test_detect_street_unknown(self):
        self.assertEqual(detect_street("no street here"), "unknown")

    def test_detect_street_preflop_wins_over_flop_substring(self):
        self.assertEqual(detect_street("Pre-flop: hole cards"), "preflop")


class TestNormalizeRow(unittest.TestCase):
    def test_metadata_attached(self):
        row = normalize_row(postflop_row(action="Bet 75"))
        self.assertEqual(row["_street"], "flop")
        self.assertEqual(row["_action_class"], "bet")
        self.assertFalse(row["_is_mixed"])
        self.assertEqual(row["_primary_action_type"], "bet")
        self.assertEqual(row["_primary_amount"], 75.0)
        self.assertEqual(row["_raw_action"], "Bet 75")
        self.assertEqual(len(row["_prompt_sha256"]), 64)
        self.assertNotIn("_gold_label", row.get("prompt", {}))

    def test_mixed_row_flagged(self):
        row = normalize_row(postflop_row(action="Check 60%, Call 40%"))
        self.assertTrue(row["_is_mixed"])
        self.assertEqual(row["_action_class"], "mixed")
        self.assertEqual(row["_primary_action_type"], "check")

    def test_explicit_street_column_wins(self):
        row = normalize_row({"prompt": "Flop: x", "output": "Check", "street": "River"})
        self.assertEqual(row["_street"], "river")

    def test_prompt_hash_stable_across_whitespace(self):
        a = prompt_hash("Flop: As  Kh\n7d. Pot 100.")
        b = prompt_hash("Flop:  As Kh 7d.   Pot 100.")
        self.assertEqual(a, b)


# ---------------------------------------------------------------------------
# Action canonicalization
# ---------------------------------------------------------------------------

class TestActionCanonicalization(unittest.TestCase):
    def test_simple_actions(self):
        self.assertEqual(canonicalize_action("Fold").type, "fold")
        self.assertEqual(canonicalize_action("fold").amount, None)
        self.assertEqual(canonicalize_action("Check").type, "check")
        self.assertEqual(canonicalize_action("Call").type, "call")
        self.assertEqual(canonicalize_action("Call 1000").amount, 1000.0)
        self.assertEqual(canonicalize_action("Call 1000").type, "call")

    def test_sizing_actions(self):
        self.assertEqual(canonicalize_action("Bet 75").amount, 75.0)
        self.assertEqual(canonicalize_action("Bet 0.5").amount, 0.5)
        self.assertEqual(canonicalize_action("Raise 2.5x").type, "raise")
        self.assertEqual(canonicalize_action("Raise 2.5x").amount, 2.5)
        self.assertEqual(canonicalize_action("Bet 75%").amount, 75.0)

    def test_all_in_variants(self):
        for raw in ("All-in", "All in", "ALL-IN 25000"):
            action = canonicalize_action(raw)
            self.assertEqual(action.type, "all_in")
        self.assertEqual(canonicalize_action("All-in 25000").amount, 25000.0)

    def test_case_and_punctuation_insensitive(self):
        self.assertEqual(canonicalize_action("  fold. ").type, "fold")
        self.assertIsNone(canonicalize_action("  fold. ").amount)
        self.assertEqual(canonicalize_action("BET 75").amount, 75.0)

    def test_unknown_label_is_unknown_not_crash(self):
        self.assertEqual(canonicalize_action("teleport").type, "unknown")
        self.assertIsNone(canonicalize_action("").amount)

    def test_mixed_frequency_flagged(self):
        label = parse_action_label("Check 60%, Call 40%")
        self.assertIsInstance(label, ActionLabel)
        self.assertTrue(label.is_mixed)
        self.assertEqual(len(label.components), 2)
        self.assertEqual(label.primary.type, "check")
        self.assertEqual(label.action_class, "mixed")

    def test_mixed_frequency_primary_highest_weight(self):
        label = parse_action_label("Fold 30% / Call 70%")
        self.assertTrue(label.is_mixed)
        self.assertEqual(label.primary.type, "call")

    def test_mixed_without_percent_gets_equal_weights(self):
        label = parse_action_label("Check / Call")
        self.assertTrue(label.is_mixed)
        self.assertEqual(label.components[0][1], 1.0)
        self.assertEqual(label.components[1][1], 1.0)

    def test_single_action_is_not_mixed(self):
        label = parse_action_label("Bet 75")
        self.assertFalse(label.is_mixed)
        self.assertEqual(label.action_class, "bet")
        self.assertEqual(label.components, ())

    def test_amount_equality_in_scoring(self):
        gold = parse_action_label("Bet 75")
        same = parse_action_label("Bet 75.0")
        other = parse_action_label("Bet 80")
        no_size = parse_action_label("Bet")
        self.assertTrue(score_prediction(gold, same)["exact_match"])
        self.assertFalse(score_prediction(gold, other)["exact_match"])
        # Gold has sizing, prediction does not -> not exact, but type matches.
        scores = score_prediction(gold, no_size)
        self.assertFalse(scores["exact_match"])
        self.assertTrue(scores["action_type_match"])

    def test_unknown_type_never_matches(self):
        gold = parse_action_label("teleport")
        self.assertFalse(score_prediction(gold, parse_action_label("teleport"))["exact_match"])


# ---------------------------------------------------------------------------
# Reasoning-trace extraction
# ---------------------------------------------------------------------------

class TestReasoningExtraction(unittest.TestCase):
    def test_think_block_with_json_action(self):
        response = (
            "<think>The pot odds favor a call here.</think>"
            '{"action": "Call 100"}'
        )
        reasoning, action = extract_reasoning_and_action(response)
        self.assertEqual(reasoning, "The pot odds favor a call here.")
        self.assertEqual(action, "Call 100")

    def test_think_block_with_bare_action(self):
        response = "<think>Blind vs blind, fold weak hand.</think>Fold"
        reasoning, action = extract_reasoning_and_action(response)
        self.assertIn("fold weak hand", reasoning)
        self.assertEqual(action, "Fold")

    def test_reasoning_effort_none_plain_json(self):
        reasoning, action = extract_reasoning_and_action('{"action": "Bet 75"}')
        self.assertEqual(reasoning, "")
        self.assertEqual(action, "Bet 75")

    def test_reasoning_effort_none_bare_action(self):
        reasoning, action = extract_reasoning_and_action("Raise 2.5x")
        self.assertEqual(reasoning, "")
        self.assertEqual(action, "Raise 2.5x")

    def test_json_key_variants(self):
        for key in ("action", "output", "move", "answer"):
            _, action = extract_reasoning_and_action(f'{{"{key}": "Check"}}')
            self.assertEqual(action, "Check")

    def test_unclosed_think_block(self):
        response = "<think>still thinking forever"
        reasoning, action = extract_reasoning_and_action(response)
        self.assertIn("still thinking", reasoning)
        self.assertEqual(action, "")

    def test_json_array_noise_is_skipped(self):
        response = '{"note": "analysis", "action": "Bet 75"}'
        _, action = extract_reasoning_and_action(response)
        self.assertEqual(action, "Bet 75")

    def test_evaluate_response_end_to_end_low_effort(self):
        response = "<think>Value bet.</think>{\"action\": \"Bet 75\"}"
        result = evaluate_response(response, "Bet 75")
        self.assertTrue(result["exact_match"])
        self.assertTrue(result["action_type_match"])
        self.assertEqual(result["pred"]["primary"]["type"], "bet")
        self.assertEqual(result["pred"]["primary"]["amount"], 75.0)
        self.assertIn("Value bet", result["reasoning"])

    def test_evaluate_response_end_to_end_none_effort(self):
        result = evaluate_response("Fold", "Bet 75")
        self.assertFalse(result["exact_match"])
        self.assertFalse(result["action_type_match"])
        self.assertIsNone(result["sizing_abs_error"])
        self.assertEqual(result["pred"]["primary"]["type"], "fold")


# ---------------------------------------------------------------------------
# Leakage guard
# ---------------------------------------------------------------------------

class TestLeakageGuard(unittest.TestCase):
    def test_enforce_no_overlap_passes_disjoint(self):
        train = [normalize_row(preflop_row(prompt=f"Pre-flop hand {i}")) for i in range(5)]
        test = [normalize_row(preflop_row(prompt=f"Pre-flop unseen {i}")) for i in range(5)]
        enforce_no_overlap(train, test)  # must not raise

    def test_enforce_no_overlap_raises_on_overlap(self):
        train = [normalize_row(preflop_row(prompt="shared prompt"))]
        test = [normalize_row(preflop_row(prompt="shared prompt"))]
        with self.assertRaises(RuntimeError) as ctx:
            enforce_no_overlap(train, test)
        self.assertIn("1 train row", str(ctx.exception))

    def test_overlap_detected_across_whitespace_layout(self):
        train = [normalize_row({"prompt": "Flop: As Kh  7d", "output": "Check"})]
        test = [normalize_row({"prompt": "Flop: As Kh 7d", "output": "Check"})]
        with self.assertRaises(RuntimeError):
            enforce_no_overlap(train, test)

    def test_drop_overlap_splits(self):
        train = [
            normalize_row(preflop_row(prompt=f"hand {i}")) for i in range(4)
        ]
        test_hashes = {train[1]["_prompt_sha256"], "deadbeef"}
        kept, dropped = drop_overlap(train, test_hashes)
        self.assertEqual(len(kept), 3)
        self.assertEqual(len(dropped), 1)
        self.assertEqual(dropped[0]["_prompt_sha256"], train[1]["_prompt_sha256"])


# ---------------------------------------------------------------------------
# Stratified sampling
# ---------------------------------------------------------------------------

class TestStratifiedSampling(unittest.TestCase):
    def setUp(self):
        self.rows = [normalize_row(row) for row in mixed_dataset(n_per_class=4)]
        # 6 action classes x 4 streets x 4 = 96 rows over 24 strata,
        # each stratum holding exactly 4 rows.

    def test_deterministic_for_seed(self):
        a = stratified_sample(self.rows, total=20, seed=7)
        b = stratified_sample(self.rows, total=20, seed=7)
        self.assertEqual(
            [r["_prompt_sha256"] for r in a], [r["_prompt_sha256"] for r in b]
        )

    def test_seed_changes_selection(self):
        a = [r["_prompt_sha256"] for r in stratified_sample(self.rows, 40, seed=1)]
        b = [r["_prompt_sha256"] for r in stratified_sample(self.rows, 40, seed=2)]
        self.assertNotEqual(a, b)

    def test_total_respected(self):
        self.assertEqual(len(stratified_sample(self.rows, 33, seed=0)), 33)
        self.assertEqual(len(stratified_sample(self.rows, 200, seed=0)), 96)

    def test_spread_across_streets_and_classes(self):
        sampled = stratified_sample(self.rows, 48, seed=3)
        streets = {r["_street"] for r in sampled}
        classes = {r["_action_class"] for r in sampled}
        self.assertEqual(streets, {"preflop", "flop", "turn", "river"})
        self.assertEqual(
            classes, {"fold", "check", "call", "bet", "raise", "all_in"}
        )

    def test_balanced_across_strata(self):
        sampled = stratified_sample(self.rows, 48, seed=3)
        counts: dict[tuple, int] = {}
        for row in sampled:
            key = (row["_street"], row["_action_class"])
            counts[key] = counts.get(key, 0) + 1
        # 24 strata, 48 total -> every stratum gets exactly 2.
        self.assertEqual(set(counts.values()), {2})
        self.assertEqual(len(counts), 24)

    def test_quota_allocation_respects_capacity(self):
        quotas = allocate_quotas([1, 1, 1], 10)
        self.assertEqual(quotas, [1, 1, 1])
        quotas = allocate_quotas([5, 5], 7)
        self.assertEqual(sum(quotas), 7)
        self.assertTrue(max(quotas) - min(quotas) <= 1)
        self.assertEqual(allocate_quotas([], 10), [])
        self.assertEqual(allocate_quotas([3], 0), [0])

    def test_no_duplicate_rows(self):
        sampled = stratified_sample(self.rows, 80, seed=5)
        hashes = [r["_prompt_sha256"] for r in sampled]
        self.assertEqual(len(hashes), len(set(hashes)))


# ---------------------------------------------------------------------------
# Dataset loading + manifest
# ---------------------------------------------------------------------------

class TestLoadingAndManifest(unittest.TestCase):
    def test_load_jsonl_and_missing_hf_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.jsonl"
            path.write_text(
                json.dumps(preflop_row()) + "\n"
                + json.dumps(postflop_row()) + "\n"
                + "\n"  # blank lines are skipped
            )
            rows = load_dataset_rows(str(path))
            self.assertEqual(len(rows), 2)
            with mock.patch.dict(sys.modules, {"datasets": None}):
                with self.assertRaises(RuntimeError) as ctx:
                    load_dataset_rows("hf:RZ412/PokerBench")
                self.assertIn("datasets", str(ctx.exception))

    def test_manifest_sha256(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "sample.jsonl"
            data.write_text(json.dumps(preflop_row()) + "\n")
            manifest_path = Path(tmp) / "manifest.json"
            manifest = write_manifest(
                manifest_path, data, total=1, seed=0
            )
            self.assertEqual(manifest["sha256"], sha256_file(data))
            reloaded = json.loads(manifest_path.read_text())
            self.assertEqual(reloaded["sha256"], sha256_file(data))
            self.assertEqual(reloaded["total"], 1)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

class TestMetrics(unittest.TestCase):
    @staticmethod
    def _result(street, exact=True, type_ok=True, sizing=None, error=None,
                latency=10.0, prompt_tokens=10, completion_tokens=5):
        return {
            "index": 0,
            "prompt_sha256": "x",
            "street": street,
            "gold": {"raw": "Bet 75", "is_mixed": False,
                     "primary": {"type": "bet", "amount": 75.0}, "components": []},
            "pred": {"raw": "Bet 75", "is_mixed": False,
                     "primary": {"type": "bet", "amount": 75.0}, "components": []},
            "response_text": "Bet 75",
            "reasoning": "",
            "exact_match": exact,
            "action_type_match": type_ok,
            "sizing_abs_error": sizing,
            "latency_ms": latency,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "error": error,
        }

    def test_perfect_run(self):
        results = [self._result("flop") for _ in range(4)]
        summary = summarize_results(results)
        self.assertEqual(summary["exact_accuracy"], 1.0)
        self.assertEqual(summary["action_type_accuracy"], 1.0)
        self.assertEqual(summary["errors"], 0)
        self.assertIsNone(summary["sizing_mae"])

    def test_accuracy_and_error_rows(self):
        results = [
            self._result("flop", exact=True),
            self._result("flop", exact=False, type_ok=True),
            self._result("river", exact=False, type_ok=False),
            self._result("river", error="boom"),
        ]
        summary = summarize_results(results)
        self.assertEqual(summary["total"], 4)
        self.assertEqual(summary["scored"], 3)
        self.assertEqual(summary["errors"], 1)
        self.assertAlmostEqual(summary["exact_accuracy"], 1 / 3)
        self.assertAlmostEqual(summary["action_type_accuracy"], 2 / 3)

    def test_per_street_accuracy(self):
        results = [
            self._result("flop", exact=True),
            self._result("flop", exact=False),
            self._result("river", exact=True),
        ]
        summary = summarize_results(results)
        self.assertAlmostEqual(summary["per_street"]["flop"]["exact_accuracy"], 0.5)
        self.assertEqual(summary["per_street"]["flop"]["n"], 2)
        self.assertAlmostEqual(summary["per_street"]["river"]["exact_accuracy"], 1.0)

    def test_sizing_mae_on_bets_raises(self):
        results = [self._result("flop", sizing=5.0), self._result("flop", sizing=15.0)]
        summary = summarize_results(results)
        self.assertAlmostEqual(summary["sizing_mae"], 10.0)
        self.assertEqual(summary["sizing_n"], 2)

    def test_token_and_latency_totals(self):
        results = [
            self._result("flop", latency=10.0, prompt_tokens=100, completion_tokens=10),
            self._result("flop", latency=30.0, prompt_tokens=50, completion_tokens=20),
        ]
        summary = summarize_results(results)
        self.assertAlmostEqual(summary["mean_latency_ms"], 20.0)
        self.assertEqual(summary["total_prompt_tokens"], 150)
        self.assertEqual(summary["total_completion_tokens"], 30)


# ---------------------------------------------------------------------------
# Local-only endpoint guard
# ---------------------------------------------------------------------------

class TestLocalOnlyGuard(unittest.TestCase):
    def test_remote_endpoint_refused(self):
        for url in (
            "https://api.openai.com/v1",
            "http://api.openai.com/v1",
            "http://openrouter.ai/v1",
            "https://example.com",
            "http://0.0.0.0:8000",  # not in the local allowlist
        ):
            with self.assertRaises(RuntimeError, msg=url):
                LocalEvalRunner(url, model="m:free")

    def test_local_endpoints_accepted(self):
        for url in (
            "http://127.0.0.1:8000",
            "http://localhost:8000",
            "http://[::1]:8000",
        ):
            runner = LocalEvalRunner(url, model="m:free")
            self.assertEqual(runner.model, "m:free")

    def test_empty_model_refused(self):
        with self.assertRaises(RuntimeError):
            LocalEvalRunner("http://127.0.0.1:8000", model="  ")

    def test_require_local_endpoint_smoke(self):
        self.assertEqual(require_local_endpoint("http://localhost:1"), "localhost")
        with self.assertRaises(RuntimeError):
            require_local_endpoint("http://example.com")

    def test_fake_transport_also_validates_endpoint(self):
        runner = FakeRunner({})
        runner.endpoint = "http://evil.example.com"
        payload = {"messages": [{"role": "user", "content": "hi"}]}
        with self.assertRaises(RuntimeError):
            runner._post_json("/v1/chat/completions", payload)


# ---------------------------------------------------------------------------
# Resumable evaluation loop (fake transport, no server)
# ---------------------------------------------------------------------------

class TestEvalLoopResumable(unittest.TestCase):
    def _rows(self):
        return [
            normalize_row(postflop_row(prompt=f"Flop case {i}", action="Bet 75"))
            for i in range(4)
        ]

    def test_run_scores_rows_and_writes_jsonl(self):
        responses = {
            "Flop case 0": '<think>value bet.</think>{"action": "Bet 75"}',
            "Flop case 1": '{"action": "Bet 75"}',
            "Flop case 2": "Check",
            "Flop case 3": "Bet 80",
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "results.jsonl"
            runner = FakeRunner(responses)
            summary = runner.run(self._rows(), out)
            lines = [json.loads(line) for line in out.read_text().splitlines()]
            self.assertEqual(len(lines), 4)
            self.assertEqual(summary["total"], 4)
            # Rows 0 and 1 are exact; row 2 has the wrong type; row 3 has
            # the right type (bet) but wrong sizing (80 vs 75).
            self.assertAlmostEqual(summary["exact_accuracy"], 0.5)
            self.assertAlmostEqual(summary["action_type_accuracy"], 0.75)
            # Row 2 answered Check against gold Bet 75: type mismatch.
            self.assertEqual(lines[2]["pred"]["primary"]["type"], "check")
            self.assertFalse(lines[2]["action_type_match"])
            # Row 3 sizing error |80-75| feeds sizing MAE; the exact rows
            # contribute 0.0 each (row 2's Check has no sizing error).
            self.assertAlmostEqual(summary["sizing_mae"], 5.0 / 3.0)
            self.assertEqual(summary["sizing_n"], 3)
            # Every row's reasoning trace is captured when present.
            self.assertIn("value bet", lines[0]["reasoning"])
            self.assertEqual(lines[1]["reasoning"], "")
            # Token accounting from the fake usage payload.
            self.assertEqual(summary["total_prompt_tokens"], 168)
            self.assertEqual(summary["total_completion_tokens"], 28)

    def test_resume_skips_already_scored_prompts(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "results.jsonl"
            runner = FakeRunner({"Flop case 0": '{"action": "Bet 75"}'})
            runner.run(self._rows(), out, limit=1)
            first_pass = out.read_text().splitlines()
            self.assertEqual(len(first_pass), 1)
            # Re-run with the same output: only the remaining 3 rows execute,
            # while the summary covers all 4 persisted rows.
            summary = runner.run(self._rows(), out)
            lines = out.read_text().splitlines()
            self.assertEqual(len(lines), 4)
            self.assertEqual(summary["total"], 4)
            self.assertEqual(len(runner.calls), 4)

    def test_canonical_mode_translates_and_scores_pokerbench_spot(self):
        spot = {
            "instruction": (
                "The small blind is 0.5 chips and the big blind is 1 chips. Everyone started with 100 chips.\n"
                "In this hand, your position is HJ, and your holding is [King of Diamond and Jack of Spade].\n"
                "Before the flop, HJ raise 2.0 chips, and BB call. Assume that all other players that is not mentioned folded.\n"
                "The flop comes King Of Spade, Seven Of Heart, and Two Of Diamond, then BB check, and HJ check.\n"
                "The turn comes Jack Of Club, then BB check, HJ bet 3 chips, BB raise 10 chips, and HJ call.\n"
                "The river comes Seven Of Club, then BB check.\n\n"
                "Now it is your turn to make a move.\n"
                "To remind you, the current pot size is 24.0 chips, and your holding is [King of Diamond and Jack of Spade]."
            ),
            "output": "bet 18",
        }
        class ConstantFakeRunner(FakeRunner):
            def _post_json(self, path: str, payload: dict) -> dict:
                require_local_endpoint(self.endpoint)
                self.calls.append(payload)
                return {
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": '<think>Two pair K+J, value bet 180.</think>\n{"action":"raise_to","amount":180}',
                        }
                    }],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 12},
                }

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "canonical.jsonl"
            runner = ConstantFakeRunner({})
            summary = runner.run([spot], out, canonical=True, reasoning_effort="low")
            self.assertEqual(summary["total"], 1)
            self.assertEqual(summary["exact_accuracy"], 1.0)
            self.assertEqual(summary["action_type_accuracy"], 1.0)
            self.assertEqual(summary["sizing_mae"], 0.0)
            # Verify canonical Rust PlayerView + decision_aids was sent!
            sent = runner.calls[0]
            obs = json.loads(sent["messages"][-1]["content"])
            self.assertIn("decision_aids", obs)
            self.assertEqual(obs["decision_aids"]["made_hand"], "two_pair")
            self.assertEqual(obs["pot"], 240)
            self.assertEqual(len(runner.calls), 1)

    def test_error_row_recorded_and_loop_continues(self):
        class ExplodingRunner(FakeRunner):
            def _post_json(self, path, payload):
                prompt = payload["messages"][-1]["content"]
                if prompt == "Flop case 1":
                    raise ConnectionError("local server hiccup")
                return super()._post_json(path, payload)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "results.jsonl"
            summary = ExplodingRunner({}).run(self._rows(), out)
            lines = [json.loads(line) for line in out.read_text().splitlines()]
            self.assertEqual(len(lines), 4)
            self.assertEqual(summary["errors"], 1)
            self.assertIn("ConnectionError", lines[1]["error"])
            self.assertFalse(lines[1]["exact_match"])

    def test_no_resume_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "results.jsonl"
            runner = FakeRunner({"Flop case 0": '{"action": "Bet 75"}'})
            runner.run(self._rows(), out, limit=1)
            summary = runner.run(self._rows(), out, limit=1, resume=False)
            self.assertEqual(summary["total"], 1)
            self.assertEqual(len(out.read_text().splitlines()), 1)


# ---------------------------------------------------------------------------
# CLI wiring (parse-only; no network)
# ---------------------------------------------------------------------------

class TestCliParsing(unittest.TestCase):
    def test_sample_train_args_parse(self):
        from pokerbench_eval import build_parser

        parser = build_parser()
        args = parser.parse_args(
            ["sample-train", "--input", "train.jsonl", "--out", "out.jsonl",
             "--test-input", "test.jsonl", "--total", "10", "--seed", "1"]
        )
        self.assertEqual(args.total, 10)
        self.assertEqual(args.seed, 1)
        self.assertEqual(args.test_input, "test.jsonl")

    def test_eval_args_parse(self):
        from pokerbench_eval import build_parser

        parser = build_parser()
        args = parser.parse_args(
            ["eval", "--endpoint", "http://127.0.0.1:8000", "--model", "m:free",
             "--spots", "spots.jsonl", "--out", "results.jsonl", "--limit", "5"]
        )
        self.assertEqual(args.endpoint, "http://127.0.0.1:8000")
        self.assertEqual(args.limit, 5)


if __name__ == "__main__":
    unittest.main()
