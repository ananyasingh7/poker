# ABOUTME: Unit tests for eval_release_gates.py covering readers, paired bootstrap CIs, gate schemas, plan mode, and packager end-to-end checks.
"""Tests for eval_release_gates.py.

Covers:
- paired and unpaired bootstrap CI math (percentile indices, paired-only means,
  favorable sign for minimize, deterministic seeds)
- harness readers (Rust table-bench, PokerBench, Slumbot, learning-study analysis)
- every emitted gate JSON loads through package_hf_release.load_benchmark, with
  passing, failing, tied, partial, and pending cases
- strict six-seat prechecks, REPORT.md scorecard and verdict
- plan mode: prints commands, executes nothing (subprocess and socket patched to fail)
- zero-cost static check: the module imports no network, subprocess, or training library
- end-to-end: aggregate and package_hf_release.py --check-gates run as subprocesses
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import eval_release_gates as gates  # noqa: E402
import package_hf_release as release  # noqa: E402

MODULE_PATH = HERE / "eval_release_gates.py"
PACKAGER_PATH = HERE / "package_hf_release.py"
TEST_DRAWS = 200
SUBPROCESS_ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")


def write_jsonl(path: Path, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def write_json(path: Path, value) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    return path


def table_fixture(root: Path, arms: dict, luck_field: str | None = None,
                  fallbacks: int = 0, scaffold_config: dict | None = None) -> Path:
    """Write a table-bench folder. arms: {arm: {seed: (net_chips, hands)}}.

    Each seed row gets a run dir (for analyze.json) and a requested_hands count.
    scaffold_config, when given, is written as manifest.json table_config.
    """
    table_dir = root / "table-bench"
    rows = []
    for arm, per_seed in arms.items():
        for seed, (chips, hands) in per_seed.items():
            result = {"completed_hands": hands, "requested_hands": hands,
                      "net_chips": [chips, -chips], "outage": False,
                      "stats": {"requests": 4, "fallbacks": fallbacks, "halt_reason": None}}
            if luck_field:
                result[luck_field] = chips
            rows.append({"arm": arm, "index": seed, "seed": seed,
                         "run": f"{arm}/seed-{seed}/run", "result": result})
    write_jsonl(table_dir / "results.jsonl", rows)
    write_json(table_dir / "summary.json",
               {"expected_per_arm": max(len(v) for v in arms.values()) if arms else 0})
    if scaffold_config is not None:
        write_json(table_dir / "manifest.json", {"table_config": scaffold_config})
    return table_dir


def write_seed_analysis(table_dir: Path, arm: str, seed: int, adjusted, extra=None) -> Path:
    """poker-lab analyze output for one seed run: the model seat's adjusted bb/100."""
    style = [{"label": "model", "is_model": True, "seat_hands": 12,
              "adjusted_bb_per_100": adjusted}]
    if extra is not None:
        style = extra
    return write_json(table_dir / arm / f"seed-{seed}" / "run" / "analyze.json", {"style": style})


def pokerbench_fixture(path: Path, correct_flags) -> Path:
    rows = [{"index": index, "street": "river", "exact_match": bool(flag),
             "action_type_match": bool(flag), "error": None}
            for index, flag in enumerate(correct_flags)]
    return write_jsonl(path, rows)


def slumbot_fixture(path: Path, payoffs, deal_offset: int = 0) -> Path:
    rows = [{"hand_index": index, "hole_cards": [f"A{index + deal_offset}"],
             "board": [], "payoff_mbb": payoff, "error": None}
            for index, payoff in enumerate(payoffs)]
    return write_jsonl(path, rows)


def analysis_fixture(path: Path, mean=None, ci=None, n=8) -> Path:
    decision = {}
    if mean is not None:
        decision[gates.SWITCHING_CONTRAST_KEY] = {
            "n": n, "mean": mean, "ci95": ci, "draws": 10000}
    write_json(path, {"layers": {gates.SWITCHING_DIRECTION: {"decision": decision}}})
    return path


def ready_fixture(root: Path) -> dict:
    """A candidate that passes all three required gates and the advisory switch gate."""
    table = table_fixture(root / "rust", {
        gates.TABLE_BASE_ARM: {seed: (chips, 12) for seed, chips in
                               zip(range(21, 25), [0, 1, -1, 0])},
        gates.TABLE_TUNED_ARM: {seed: (chips, 12) for seed, chips in
                                zip(range(21, 25), [9, 10, 8, 9])},
    }, luck_field="luck_adjusted_bb_per_100")
    pokerbench_base = pokerbench_fixture(root / "pb-base.jsonl",
                                         [1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    pokerbench_tuned = pokerbench_fixture(root / "pb-tuned.jsonl",
                                          [1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0])
    slumbot_base = slumbot_fixture(root / "sl-base.jsonl", [-50, 20, -30, -10, 0, -40])
    slumbot_tuned = slumbot_fixture(root / "sl-tuned.jsonl", [10, 60, 0, 20, 30, -5])
    analysis = analysis_fixture(root / "analysis.json", mean=-2.0, ci=[-3.0, -1.0], n=8)
    return {
        "rust_table_dir": table,
        "pokerbench_base": pokerbench_base,
        "pokerbench_tuned": pokerbench_tuned,
        "slumbot_base": slumbot_base,
        "slumbot_tuned": slumbot_tuned,
        "switching_analysis": analysis,
    }


def aggregate_argv(out_dir: Path, paths: dict, draws: int = TEST_DRAWS, **extra) -> list[str]:
    argv = ["--mode", "aggregate", "--out-dir", str(out_dir), "--draws", str(draws)]
    mapping = {
        "rust_table_dir": "--rust-table-dir",
        "pokerbench_base": "--pokerbench-base",
        "pokerbench_tuned": "--pokerbench-tuned",
        "slumbot_base": "--slumbot-base",
        "slumbot_tuned": "--slumbot-tuned",
        "switching_analysis": "--switching-analysis",
    }
    for key, flag in mapping.items():
        if key in paths and paths[key] is not None:
            argv += [flag, str(paths[key])]
    for key, value in extra.items():
        argv += ["--" + key.replace("_", "-"), str(value)]
    return argv


def run_main(argv) -> tuple[int, str]:
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
        code = gates.main(argv)
    return code, stdout.getvalue()


class TempDirCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.mkdtemp(prefix="eval-release-gates-")
        self.root = Path(self._tmp)

    def tearDown(self):
        shutil.rmtree(self._tmp, ignore_errors=True)


class BootstrapMathTests(unittest.TestCase):
    def test_percentile_indices_match_protocol(self):
        self.assertEqual(gates.percentile_indices(10_000), (250, 9750))
        self.assertEqual(gates.percentile_indices(1), (0, 0))

    def test_constant_paired_differences_collapse_to_that_value(self):
        comparison = gates.compare_arms(
            gates.Arm({"a": 0.2, "b": 0.4}, 0, 2, [], None, None),
            gates.Arm({"a": 0.7, "b": 0.9}, 0, 2, [], None, None),
            "maximize", TEST_DRAWS, seed=0)
        self.assertEqual(comparison.method, "paired")
        self.assertEqual(comparison.pairs, 2)
        self.assertAlmostEqual(comparison.delta, 0.5)
        self.assertAlmostEqual(comparison.ci95[0], 0.5)
        self.assertAlmostEqual(comparison.ci95[1], 0.5)

    def test_paired_means_use_only_shared_keys(self):
        base = gates.Arm({"a": 1.0, "b": 3.0, "c": 100.0}, 0, 3, [], None, None)
        tuned = gates.Arm({"a": 2.0, "b": 5.0, "d": -100.0}, 0, 3, [], None, None)
        comparison = gates.compare_arms(base, tuned, "maximize", TEST_DRAWS, seed=0)
        self.assertEqual(comparison.pairs, 2)
        self.assertAlmostEqual(comparison.base_mean, 2.0)
        self.assertAlmostEqual(comparison.tuned_mean, 3.5)
        self.assertAlmostEqual(comparison.delta, 1.5)
        self.assertAlmostEqual(comparison.delta, comparison.tuned_mean - comparison.base_mean)

    def test_minimize_flips_favorable_sign(self):
        base = gates.Arm({"a": 0.5}, 0, 1, [], None, None)
        tuned = gates.Arm({"a": 0.2}, 0, 1, [], None, None)
        lower_is_better = gates.compare_arms(base, tuned, "minimize", TEST_DRAWS, seed=0)
        higher_is_better = gates.compare_arms(base, tuned, "maximize", TEST_DRAWS, seed=0)
        self.assertAlmostEqual(lower_is_better.delta, 0.3)
        self.assertAlmostEqual(higher_is_better.delta, -0.3)

    def test_unpaired_fallback_when_no_keys_match(self):
        base = gates.Arm({"x": 1.0, "y": 3.0}, 0, 2, [], None, None)
        tuned = gates.Arm({"p": 5.0, "q": 7.0}, 0, 2, [], None, None)
        comparison = gates.compare_arms(base, tuned, "maximize", TEST_DRAWS, seed=0)
        self.assertEqual(comparison.method, "unpaired")
        self.assertAlmostEqual(comparison.delta, 4.0)
        self.assertLessEqual(comparison.ci95[0], 4.0)
        self.assertGreaterEqual(comparison.ci95[1], 4.0)
        self.assertGreaterEqual(comparison.ci95[0], 1.0 - 1e-9)
        self.assertLessEqual(comparison.ci95[1], 7.0 + 1e-9)

    def test_symmetric_differences_bracket_zero(self):
        base = gates.Arm({"a": 0.0, "b": 0.0}, 0, 2, [], None, None)
        tuned = gates.Arm({"a": 1.0, "b": -1.0}, 0, 2, [], None, None)
        comparison = gates.compare_arms(base, tuned, "maximize", TEST_DRAWS, seed=0)
        self.assertLessEqual(comparison.ci95[0], 0.0)
        self.assertGreaterEqual(comparison.ci95[1], 0.0)

    def test_ci_is_deterministic_for_a_seed(self):
        values = {str(i): random.Random(i).random() for i in range(30)}
        base = gates.Arm(values, 0, 30, [], None, None)
        tuned = gates.Arm({k: v + 0.1 for k, v in values.items()}, 0, 30, [], None, None)
        first = gates.compare_arms(base, tuned, "maximize", TEST_DRAWS, seed=7)
        second = gates.compare_arms(base, tuned, "maximize", TEST_DRAWS, seed=7)
        self.assertEqual(first.ci95, second.ci95)
        self.assertAlmostEqual(first.ci95[0], 0.1)
        self.assertAlmostEqual(first.ci95[1], 0.1)

    def test_classify_status_states(self):
        full = gates.Arm({"a": 1.0, "b": 0.0}, 0, 2, [], None, None)
        short = gates.Arm({"a": 1.0}, 0, 1, [], None, None)
        errored = gates.Arm({"a": 1.0, "b": 0.0}, 1, 3, [], None, None)
        self.assertEqual(gates.classify_status(full, full, None)[0], "complete")
        self.assertEqual(gates.classify_status(full, short, None)[0], "partial")
        self.assertEqual(gates.classify_status(full, errored, None)[0], "partial")
        self.assertEqual(gates.classify_status(None, full, None)[0], "pending")
        self.assertEqual(gates.classify_status(full, None, None)[0], "pending")
        self.assertEqual(gates.classify_status(full, full, 5)[0], "partial")


class ReaderTests(TempDirCase):
    def test_table_bb_per_100_and_arm_filter(self):
        table = table_fixture(self.root, {
            "base_low_facts_tracker": {21: (4, 12)},
            "step140_low_facts_tracker": {21: (8, 12)},
        })
        arm = gates.load_table_arm(table, "step140_low_facts_tracker")
        # 8 chips over a 2-chip big blind is 4 bb; 4 bb / 12 hands * 100 = 33.33
        self.assertAlmostEqual(arm.values["21"], 100.0 / 3.0)
        self.assertEqual(arm.rows, 1)
        self.assertEqual(arm.fallback_rate, 0.0)

    def test_table_luck_field_is_used_when_given(self):
        table = table_fixture(self.root, {"step140_low_facts_tracker": {21: (4, 12)}},
                              luck_field="luck_adjusted_bb_per_100")
        arm = gates.load_table_arm(table, "step140_low_facts_tracker",
                                   luck_field="luck_adjusted_bb_per_100")
        self.assertAlmostEqual(arm.values["21"], 4.0)

    def test_pokerbench_counts_errors_and_scores_exact_match(self):
        path = self.root / "pb.jsonl"
        write_jsonl(path, [
            {"index": 0, "exact_match": True, "error": None},
            {"index": 1, "exact_match": False, "error": None},
            {"index": 2, "exact_match": False, "error": "TimeoutError: slow"},
        ])
        arm = gates.load_pokerbench_arm(path)
        self.assertEqual(arm.values, {"0": 1.0, "1": 0.0})
        self.assertEqual(arm.errors, 1)
        self.assertIsNone(arm.fallback_rate)  # errors are not fallbacks

    def test_slumbot_pairs_only_matching_deals(self):
        base = slumbot_fixture(self.root / "b.jsonl", [1.0, 2.0])
        tuned = slumbot_fixture(self.root / "t.jsonl", [3.0, 4.0], deal_offset=5)
        base_arm = gates.load_slumbot_arm(base)
        tuned_arm = gates.load_slumbot_arm(tuned)
        comparison = gates.compare_arms(base_arm, tuned_arm, "maximize", TEST_DRAWS, seed=0,
                                        deal_paired=True)
        self.assertEqual(comparison.method, "unpaired")
        same = gates.compare_arms(base_arm, gates.load_slumbot_arm(base), "maximize",
                                  TEST_DRAWS, seed=0, deal_paired=True)
        self.assertEqual(same.method, "paired")
        self.assertEqual(same.pairs, 2)

    def test_switching_contrast_absent_and_present(self):
        empty = analysis_fixture(self.root / "empty.json")
        self.assertIsNone(gates.load_switching_contrast(empty))
        filled = analysis_fixture(self.root / "filled.json", mean=-2.0, ci=[-3.0, -1.0], n=8)
        contrast = gates.load_switching_contrast(filled)
        self.assertEqual(contrast["mean"], -2.0)
        self.assertEqual(contrast["n"], 8)

    def test_invalid_json_names_the_line(self):
        path = self.root / "bad.jsonl"
        path.write_text('{"index": 0}\n{oops\n', encoding="utf-8")
        with self.assertRaises(gates.EvalInputError) as raised:
            gates.load_pokerbench_arm(path)
        self.assertIn(":2:", str(raised.exception))


class PackagerSchemaTests(TempDirCase):
    def assertLoads(self, path: Path, gate: str) -> dict:
        return release.load_benchmark(path, gate)

    def test_complete_pass_gates_load_and_pass(self):
        paths = ready_fixture(self.root)
        code, _ = run_main(aggregate_argv(self.root / "out", paths,
                                          **{"rust-luck-field": "luck_adjusted_bb_per_100"}))
        self.assertEqual(code, 0)
        for gate in release.ALL_GATE_IDS:
            loaded = self.assertLoads(self.root / "out" / "benchmarks" / f"{gate}.json", gate)
            self.assertEqual(loaded["status"], "complete", gate)
        parsed, errors = release.collect_benchmarks(
            {gate: self.root / "out" / "benchmarks" / f"{gate}.json"
             for gate in release.ALL_GATE_IDS})
        self.assertEqual(errors, {})
        reports = release.evaluate_gates(parsed, errors)
        self.assertTrue(all(report["passed"] for report in reports))

    def test_losing_gate_fails_the_packager(self):
        base = pokerbench_fixture(self.root / "pb-base.jsonl", [1, 1, 1, 0])
        losing = pokerbench_fixture(self.root / "pb-lose.jsonl", [1, 0, 0, 0])
        code, _ = run_main(aggregate_argv(self.root / "out", {
            "pokerbench_base": base, "pokerbench_tuned": losing}))
        self.assertEqual(code, 2)
        parsed, errors = release.collect_benchmarks(
            {"pokerbench-suite": self.root / "out" / "benchmarks" / "pokerbench-suite.json"})
        report = release.evaluate_gates(parsed, errors)
        pokerbench = [r for r in report if r["gate"] == "pokerbench-suite"][0]
        self.assertFalse(pokerbench["passed"])
        self.assertEqual(pokerbench["status"], "complete")
        self.assertIn("did not beat", pokerbench["reason"])

    def test_tie_reports_tie_reason(self):
        base = pokerbench_fixture(self.root / "pb-a.jsonl", [1, 0, 1, 0])
        tuned = pokerbench_fixture(self.root / "pb-b.jsonl", [1, 0, 1, 0])
        run_main(aggregate_argv(self.root / "out", {"pokerbench_base": base,
                                                    "pokerbench_tuned": tuned}))
        parsed, errors = release.collect_benchmarks(
            {"pokerbench-suite": self.root / "out" / "benchmarks" / "pokerbench-suite.json"})
        pokerbench = [r for r in release.evaluate_gates(parsed, errors)
                      if r["gate"] == "pokerbench-suite"][0]
        self.assertFalse(pokerbench["passed"])
        self.assertIn("ties base", pokerbench["reason"])

    def test_partial_run_loads_and_never_passes(self):
        base = pokerbench_fixture(self.root / "pb-base.jsonl", [1, 0, 0, 1])
        tuned = pokerbench_fixture(self.root / "pb-tuned.jsonl", [1, 1])
        run_main(aggregate_argv(self.root / "out", {"pokerbench_base": base,
                                                    "pokerbench_tuned": tuned}))
        loaded = self.assertLoads(self.root / "out" / "benchmarks" / "pokerbench-suite.json",
                                  "pokerbench-suite")
        self.assertEqual(loaded["status"], "partial")
        self.assertEqual(loaded["sample_size"]["tuned"], 2)
        self.assertEqual(loaded["sample_size"]["expected"], 4)

    def test_pending_gates_load_as_not_passed(self):
        code, _ = run_main(["--mode", "aggregate", "--out-dir", str(self.root / "out")])
        self.assertEqual(code, 2)
        for gate in release.ALL_GATE_IDS:
            loaded = self.assertLoads(self.root / "out" / "benchmarks" / f"{gate}.json", gate)
            self.assertEqual(loaded["status"], "pending")
            self.assertEqual(loaded["base"], {})
            self.assertEqual(loaded["tuned"], {})

    def test_switching_gate_is_advisory_and_minimize(self):
        analysis = analysis_fixture(self.root / "an.json", mean=-2.0, ci=[-3.0, -1.0], n=8)
        run_main(aggregate_argv(self.root / "out", {"switching_analysis": analysis}))
        loaded = self.assertLoads(self.root / "out" / "benchmarks" / "switching-adaptation.json",
                                  "switching-adaptation")
        self.assertEqual(loaded["direction"], "minimize")
        self.assertEqual(loaded["delta_ci95"], [1.0, 3.0])
        parsed, errors = release.collect_benchmarks(
            {"switching-adaptation": self.root / "out" / "benchmarks" / "switching-adaptation.json"})
        report = release.evaluate_gates(parsed, errors)[-1]
        self.assertTrue(report["advisory"])
        self.assertTrue(report["passed"])

    def test_positive_switching_contrast_fails(self):
        analysis = analysis_fixture(self.root / "an.json", mean=2.0, ci=[1.0, 3.0], n=8)
        run_main(aggregate_argv(self.root / "out", {"switching_analysis": analysis}))
        parsed, errors = release.collect_benchmarks(
            {"switching-adaptation": self.root / "out" / "benchmarks" / "switching-adaptation.json"})
        report = release.evaluate_gates(parsed, errors)[-1]
        self.assertFalse(report["passed"])

    def test_rust_without_luck_field_is_not_strict_luck_adjusted(self):
        table = table_fixture(self.root / "rust", {
            gates.TABLE_BASE_ARM: {21: (0, 12), 22: (2, 12)},
            gates.TABLE_TUNED_ARM: {21: (8, 12), 22: (10, 12)},
        })
        run_main(aggregate_argv(self.root / "out", {"rust_table_dir": table}))
        loaded = self.assertLoads(self.root / "out" / "benchmarks" / "rust-6max-varied-switching.json",
                                  "rust-6max-varied-switching")
        self.assertEqual(loaded["metric"], "bb_per_100")
        self.assertFalse(loaded["luck_adjusted"])
        parsed, errors = release.collect_benchmarks(
            {"rust-6max-varied-switching":
             self.root / "out" / "benchmarks" / "rust-6max-varied-switching.json"})
        checks = release.strict_prechecks(parsed, errors)
        six_seat = [c for c in checks if c["id"] == "six_seat_luck_adjusted_delta"][0]
        self.assertFalse(six_seat["passed"])
        self.assertIn("not documented as luck-adjusted", six_seat["reason"])

    def test_luck_adjusted_rust_passes_strict_check_when_ci_excludes_zero(self):
        paths = ready_fixture(self.root)
        run_main(aggregate_argv(self.root / "out", paths,
                                **{"rust-luck-field": "luck_adjusted_bb_per_100"}))
        parsed, errors = release.collect_benchmarks(
            {"rust-6max-varied-switching":
             self.root / "out" / "benchmarks" / "rust-6max-varied-switching.json"})
        checks = release.strict_prechecks(parsed, errors)
        six_seat = [c for c in checks if c["id"] == "six_seat_luck_adjusted_delta"][0]
        self.assertTrue(six_seat["passed"], six_seat["reason"])

    def test_diagnostics_fallback_rate_is_emitted_and_loads(self):
        table = table_fixture(self.root / "rust", {
            gates.TABLE_TUNED_ARM: {21: (8, 12)},
            gates.TABLE_BASE_ARM: {21: (0, 12)},
        })
        run_main(aggregate_argv(self.root / "out", {"rust_table_dir": table}))
        loaded = self.assertLoads(self.root / "out" / "benchmarks" / "rust-6max-varied-switching.json",
                                  "rust-6max-varied-switching")
        self.assertEqual(loaded["diagnostics"], {"fallback_rate": 0.0})


class ReportTests(TempDirCase):
    def test_report_lists_every_gate_and_marks_pending_not_ready(self):
        run_main(["--mode", "aggregate", "--out-dir", str(self.root / "out")])
        report = (self.root / "out" / "REPORT.md").read_text(encoding="utf-8")
        for gate in release.ALL_GATE_IDS:
            self.assertIn(gate, report)
        self.assertIn("NOT READY for HF staging", report)
        self.assertIn("PENDING", report)
        self.assertIn("--require-gates", report)

    def test_ready_candidate_reports_external_inputs_still_needed(self):
        paths = ready_fixture(self.root)
        code, stdout = run_main(aggregate_argv(self.root / "out", paths,
                                               **{"rust-luck-field": "luck_adjusted_bb_per_100"}))
        self.assertEqual(code, 0)
        self.assertIn("READY for HF staging", stdout)
        report = (self.root / "out" / "REPORT.md").read_text(encoding="utf-8")
        self.assertIn("Gate evidence passes", report)
        self.assertIn("External inputs still needed", report)
        self.assertIn("`base_model_revision`", report)
        self.assertIn("| PASS |", report)

    def test_scorecard_shows_partial_delta_and_ci(self):
        base = pokerbench_fixture(self.root / "pb-base.jsonl", [1, 0, 0, 1])
        tuned = pokerbench_fixture(self.root / "pb-tuned.jsonl", [1, 1, 1, 1])
        run_main(aggregate_argv(self.root / "out", {"pokerbench_base": base,
                                                    "pokerbench_tuned": tuned}))
        report = (self.root / "out" / "REPORT.md").read_text(encoding="utf-8")
        scorecard_rows = [line for line in report.splitlines() if "PokerBench" in line
                          and line.startswith("|")]
        self.assertEqual(len(scorecard_rows), 1, report)
        self.assertIn("+0.5", scorecard_rows[0])
        self.assertIn("0.5", scorecard_rows[0])

    def test_report_escapes_pipes_in_reasons(self):
        self.assertEqual(gates._cell("a|b"), "a\\|b")


class PlanModeTests(TempDirCase):
    def test_plan_prints_every_missing_arm_command_without_executing(self):
        work = self.root / "work"
        adapter = self.root / "adapter"
        argv = ["--mode", "plan", "--work-dir", str(work), "--adapter-dir", str(adapter),
                "--base-gguf", str(self.root / "base.gguf"), "--spots", "spots.jsonl",
                "--slumbot-hands", "50"]
        guards = [mock.patch.object(subprocess, name, side_effect=AssertionError(name))
                  for name in ("run", "Popen", "call", "check_call", "check_output")]
        guards.append(mock.patch("socket.socket", side_effect=AssertionError("socket")))
        for guard in guards:
            guard.start()
        try:
            code, stdout = run_main(argv)
        finally:
            for guard in guards:
                guard.stop()
        self.assertEqual(code, 0)
        self.assertIn("convert_inkling_poker_adapter.py", stdout)
        self.assertIn(f"{adapter} {self.root / 'base.gguf'}", stdout)
        self.assertIn("scripts/serve-inkling-local.sh --port 9934", stdout)
        self.assertIn("--lora", stdout)
        self.assertIn("pokerbench_eval.py eval --endpoint http://127.0.0.1:9934", stdout)
        self.assertIn("slumbot_eval.py eval", stdout)
        self.assertIn("--hands 50", stdout)
        self.assertIn("inkling_phase0_diag.py table-bench", stdout)
        self.assertIn("inkling_learning_study.py", stdout)
        self.assertIn("--mode aggregate", stdout)
        self.assertFalse(work.exists(), "plan mode must not create output")

    def test_plan_skips_arms_that_already_exist(self):
        work = self.root / "work"
        write_jsonl(work / "pokerbench-base.jsonl", [{"index": 0, "exact_match": True,
                                                      "error": None}])
        _, stdout = run_main(["--mode", "plan", "--work-dir", str(work),
                              "--poker-gguf", str(self.root / "poker.gguf")])
        self.assertNotIn("4a. PokerBench, base", stdout)
        self.assertIn("4b. PokerBench, tuned", stdout)

    def test_plan_without_adapter_dir_explains_conversion_needed(self):
        _, stdout = run_main(["--mode", "plan", "--work-dir", str(self.root / "w")])
        self.assertIn("no --adapter-dir", stdout)

    def test_aggregate_requires_out_dir(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = gates.main(["--mode", "aggregate"])
        self.assertEqual(code, 1)
        self.assertIn("--out-dir", stderr.getvalue())


class ZeroCostGuaranteeTests(unittest.TestCase):
    FORBIDDEN_IMPORTS = {"subprocess", "socket", "urllib", "http", "requests", "httpx",
                         "openai", "anthropic", "tinker", "aiohttp", "ssl"}

    def test_module_imports_no_network_or_training_library(self):
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertFalse(imported & self.FORBIDDEN_IMPORTS, imported & self.FORBIDDEN_IMPORTS)

    def test_aggregate_never_opens_a_socket(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = ready_fixture(root)
            with mock.patch("socket.socket", side_effect=AssertionError("network")):
                code, _ = run_main(aggregate_argv(root / "out", paths))
            self.assertIn(code, (0, 2))


class EndToEndPackagerTests(TempDirCase):
    def run_packager(self, benchmark_dir: Path, *, extra=()):
        argv = [sys.executable, "-B", str(PACKAGER_PATH), "--check-gates"]
        for gate, flag in (("rust-6max-varied-switching", "--benchmark-rust"),
                           ("pokerbench-suite", "--benchmark-pokerbench"),
                           ("slumbot-hunl", "--benchmark-slumbot"),
                           ("switching-adaptation", "--benchmark-switching")):
            argv += [flag, str(benchmark_dir / f"{gate}.json")]
        argv += list(extra)
        return subprocess.run(argv, capture_output=True, text=True, env=SUBPROCESS_ENV,
                              cwd=str(HERE.parent))

    def test_check_gates_passes_on_ready_candidate(self):
        paths = ready_fixture(self.root)
        out = self.root / "out"
        result = subprocess.run(
            [sys.executable, "-B", str(MODULE_PATH), "--mode", "aggregate", "--out-dir", str(out),
             "--draws", str(TEST_DRAWS), "--rust-luck-field", "luck_adjusted_bb_per_100",
             "--rust-table-dir", str(paths["rust_table_dir"]),
             "--pokerbench-base", str(paths["pokerbench_base"]),
             "--pokerbench-tuned", str(paths["pokerbench_tuned"]),
             "--slumbot-base", str(paths["slumbot_base"]),
             "--slumbot-tuned", str(paths["slumbot_tuned"]),
             "--switching-analysis", str(paths["switching_analysis"])],
            capture_output=True, text=True, env=SUBPROCESS_ENV)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        packaged = self.run_packager(out / "benchmarks")
        self.assertEqual(packaged.returncode, 0, packaged.stdout + packaged.stderr)
        self.assertIn("[PASS]", packaged.stdout)
        self.assertIn("All required release gates pass", packaged.stdout)

    def test_check_gates_exits_two_when_gates_are_pending(self):
        out = self.root / "out"
        result = subprocess.run(
            [sys.executable, "-B", str(MODULE_PATH), "--mode", "aggregate", "--out-dir", str(out)],
            capture_output=True, text=True, env=SUBPROCESS_ENV)
        self.assertEqual(result.returncode, 2)
        packaged = self.run_packager(out / "benchmarks")
        self.assertEqual(packaged.returncode, 2, packaged.stdout + packaged.stderr)
        self.assertIn("NOT RELEASE READY", packaged.stdout)

    def test_check_gates_rejects_an_emitted_file_with_wrong_gate_id(self):
        out = self.root / "out"
        run_main(["--mode", "aggregate", "--out-dir", str(out)])
        path = out / "benchmarks" / "slumbot-hunl.json"
        payload = json.loads(path.read_text())
        payload["benchmark"] = "pokerbench-suite"
        path.write_text(json.dumps(payload))
        packaged = self.run_packager(out / "benchmarks")
        self.assertEqual(packaged.returncode, 2)
        self.assertIn("declares benchmark id", packaged.stdout + packaged.stderr)


class SlumbotPairingTests(TempDirCase):
    """Fix 1: deal pairing keyed by hand index, prefix-compatible boards, no collapse."""

    def _arm(self, name, hands):
        path = self.root / f"{name}.jsonl"
        write_jsonl(path, [
            {"hand_index": index, "hole_cards": hole, "board": board, "payoff_mbb": payoff,
             "error": None}
            for index, (hole, board, payoff) in enumerate(hands)])
        return gates.load_slumbot_arm(path)

    def test_terminal_street_difference_stays_paired(self):
        base = self._arm("base", [(["Ah", "Kd"], [], -50.0), (["2c", "3c"], ["4h", "5h", "6h"], 20.0)])
        tuned = self._arm("tuned", [(["Ah", "Kd"], ["7s", "8s", "9s"], 10.0),
                                    (["2c", "3c"], ["4h", "5h", "6h"], 60.0)])
        comparison = gates.compare_arms(base, tuned, "maximize", TEST_DRAWS, 0, deal_paired=True)
        self.assertEqual(comparison.method, "paired")
        self.assertEqual(comparison.pairs, 2)
        self.assertAlmostEqual(comparison.delta, ((10.0 + 50.0) + (60.0 - 20.0)) / 2)

    def test_single_collision_never_collapses_to_one_hand(self):
        base = self._arm("base", [(["Ah", "Kd"], [], -10.0)] + [
            ([f"{n}c", "2d"], [], 1.0) for n in range(3, 103)])
        tuned = self._arm("tuned", [(["Ah", "Kd"], [], 5.0)] + [
            (["Qs", "Js"], [], 2.0) for _ in range(100)])
        comparison = gates.compare_arms(base, tuned, "maximize", TEST_DRAWS, 0, deal_paired=True)
        self.assertEqual(comparison.method, "unpaired")
        self.assertEqual(comparison.pairs, 0)
        self.assertAlmostEqual(comparison.base_mean, (-10.0 + 100.0) / 101)

    def test_incompatible_boards_fall_back_to_unpaired(self):
        base = self._arm("base", [(["Ah", "Kd"], ["2c", "3d", "4h"], 1.0)])
        tuned = self._arm("tuned", [(["Ah", "Kd"], ["2c", "3d", "5h"], 2.0)])
        comparison = gates.compare_arms(base, tuned, "maximize", TEST_DRAWS, 0, deal_paired=True)
        self.assertEqual(comparison.method, "unpaired")

    def test_full_unpaired_slumbot_arms_are_complete(self):
        base = self._arm("base", [([f"{n}c", "2d"], [], 1.0) for n in range(3, 7)])
        tuned = self._arm("tuned", [(["Qs", "Js"], [], 2.0) for _ in range(4)])
        status, _ = gates.classify_status(base, tuned, None, paired_by_design=False)
        self.assertEqual(status, "complete")


class PairedGateStatusTests(TempDirCase):
    """Fix 2: paired-by-design gates need the same keys on both sides."""

    def test_disjoint_keys_are_partial_for_paired_gates(self):
        base = gates.Arm({"21": 1.0, "22": 1.0}, 0, 2, [], 2, None)
        tuned = gates.Arm({"23": 1.0, "24": 1.0}, 0, 2, [], 2, None)
        self.assertEqual(gates.classify_status(base, tuned, 2, paired_by_design=True)[0],
                         "partial")

    def test_partial_overlap_is_partial_for_paired_gates(self):
        base = gates.Arm({"21": 1.0, "22": 1.0}, 0, 2, [], 2, None)
        tuned = gates.Arm({"22": 1.0, "23": 1.0}, 0, 2, [], 2, None)
        self.assertEqual(gates.classify_status(base, tuned, 2, paired_by_design=True)[0],
                         "partial")

    def test_full_shared_keys_are_complete_for_paired_gates(self):
        base = gates.Arm({"21": 1.0, "22": 0.0}, 0, 2, [], 2, None)
        tuned = gates.Arm({"21": 1.0, "22": 1.0}, 0, 2, [], 2, None)
        self.assertEqual(gates.classify_status(base, tuned, 2, paired_by_design=True)[0],
                         "complete")

    def test_resumed_error_that_later_succeeded_is_not_an_error(self):
        path = self.root / "pb.jsonl"
        write_jsonl(path, [
            {"index": 0, "exact_match": False, "error": "TimeoutError: slow"},
            {"index": 1, "exact_match": True, "error": None},
            {"index": 0, "exact_match": True, "error": None},
        ])
        arm = gates.load_pokerbench_arm(path)
        self.assertEqual(arm.errors, 0)
        self.assertEqual(arm.values, {"0": 1.0, "1": 1.0})

    def test_resumed_truncated_seed_that_later_completed_counts_once(self):
        table = self.root / "table-bench"
        write_jsonl(table / "results.jsonl", [
            {"arm": "a", "seed": 21, "run": "a/21/run", "result": {
                "completed_hands": 3, "requested_hands": 12, "net_chips": [1, -1]}},
            {"arm": "a", "seed": 21, "run": "a/21/run", "result": {
                "completed_hands": 12, "requested_hands": 12, "net_chips": [4, -4],
                "stats": {"requests": 2, "fallbacks": 0}}},
        ])
        write_json(table / "summary.json", {"expected_per_arm": 1})
        arm = gates.load_table_arm(table, "a", use_analysis=False)
        self.assertEqual(arm.errors, 0)
        self.assertEqual(len(arm.values), 1)

    def test_aggregate_disjoint_pokerbench_is_partial_and_not_ready(self):
        base = pokerbench_fixture(self.root / "b.jsonl", [1, 0, 0, 1])
        tuned_rows = [{"index": index + 10, "exact_match": True, "error": None}
                      for index in range(4)]
        tuned = write_jsonl(self.root / "t.jsonl", tuned_rows)
        code, _ = run_main(aggregate_argv(self.root / "out", {
            "pokerbench_base": base, "pokerbench_tuned": tuned}))
        self.assertEqual(code, 2)
        loaded = release.load_benchmark(self.root / "out" / "benchmarks" / "pokerbench-suite.json",
                                        "pokerbench-suite")
        self.assertEqual(loaded["status"], "partial")


class PlanModeFixTests(TempDirCase):
    """Fix 3: plan honors CLI flags, consistent learning paths, real completeness checks."""

    def _plan(self, *extra):
        work = self.root / "work"
        _, stdout = run_main(["--mode", "plan", "--work-dir", str(work), *extra])
        return stdout

    def test_plan_honors_cli_paths_and_skips_existing_arms(self):
        pb_base = pokerbench_fixture(self.root / "custom-pb-base.jsonl", [1, 0])
        pb_tuned = self.root / "missing-pb-tuned.jsonl"
        stdout = self._plan("--pokerbench-base", str(pb_base), "--pokerbench-tuned", str(pb_tuned),
                            "--expected-spots", "50", "--switching-direction", "tight_to_aggressive")
        self.assertNotIn("4a. PokerBench, base", stdout)
        self.assertIn(f"--spots <pokerbench-test-spots.jsonl> --out {pb_tuned} --limit 50", stdout)
        self.assertIn(f"--pokerbench-base {pb_base}", stdout)
        self.assertIn("--expected-spots 50", stdout)
        self.assertIn("--switching-direction tight_to_aggressive", stdout)

    def test_complete_rust_arms_skip_table_bench(self):
        table = table_fixture(self.root / "work" / "phase0", {
            gates.TABLE_BASE_ARM: {21: (0, 12), 22: (2, 12)},
            gates.TABLE_TUNED_ARM: {21: (8, 12), 22: (10, 12)},
        })
        stdout = self._plan("--rust-table-dir", str(table))
        self.assertNotIn("inkling_phase0_diag.py table-bench", stdout)

    def test_partial_rust_results_trigger_table_bench(self):
        table = table_fixture(self.root / "work" / "phase0", {
            gates.TABLE_BASE_ARM: {21: (0, 12), 22: (2, 12)},
        })
        stdout = self._plan("--rust-table-dir", str(table))
        self.assertIn("inkling_phase0_diag.py table-bench", stdout)

    def test_truncated_rust_seed_triggers_table_bench(self):
        table = table_fixture(self.root / "work" / "phase0", {
            gates.TABLE_BASE_ARM: {21: (0, 12), 22: (2, 12)},
            gates.TABLE_TUNED_ARM: {21: (8, 12), 22: (10, 12)},
        })
        rows = [json.loads(line) for line in (table / "results.jsonl").read_text().splitlines()]
        rows[0]["result"]["completed_hands"] = 5
        write_jsonl(table / "results.jsonl", rows)
        stdout = self._plan("--rust-table-dir", str(table))
        self.assertIn("inkling_phase0_diag.py table-bench", stdout)

    def test_learning_steps_share_one_runs_path_and_reasoning_server(self):
        stdout = self._plan()
        runs = str(self.root / "work" / "learning" / "runs")
        execute = [line for line in stdout.splitlines() if "--execute" in line]
        analyze = [line for line in stdout.splitlines() if "--analyze-only" in line]
        self.assertEqual(len(execute), 1)
        self.assertEqual(len(analyze), 1)
        self.assertIn(f"--runs {runs}", execute[0])
        self.assertIn(f"--runs {runs}", analyze[0])
        self.assertIn("--reasoning on --effort low", stdout)

    def test_existing_switching_analysis_skips_learning_study(self):
        analysis = analysis_fixture(self.root / "an.json", mean=-1.0, ci=[-2.0, 0.0], n=4)
        stdout = self._plan("--switching-analysis", str(analysis))
        self.assertNotIn("inkling_learning_study.py", stdout)

    def test_analyze_step_lists_seed_runs_without_output(self):
        table = table_fixture(self.root / "work" / "phase0", {
            gates.TABLE_BASE_ARM: {21: (0, 12)},
        })
        stdout = self._plan("--rust-table-dir", str(table))
        self.assertIn("target/debug/poker-lab analyze", stdout)
        self.assertIn("--json --no-grades", stdout)


class RustConditionTests(TempDirCase):
    """Fix 4: conditions come from the table config, not a hardcoded 'raw'."""

    def test_manifest_config_maps_to_package_conditions(self):
        table = table_fixture(self.root, {"raw_arm": {21: (0, 12)}}, scaffold_config={
            "raw_arm": {"scaffold": "none", "memory": "none"},
            "scaffolded_arm": {"scaffold": "features", "memory": "none"},
            "tracker_arm": {"scaffold": "features", "memory": "stats"},
        })
        self.assertEqual(gates.infer_table_condition(table, "raw_arm")[0], "raw")
        self.assertEqual(gates.infer_table_condition(table, "scaffolded_arm")[0], "scaffolded")
        self.assertEqual(gates.infer_table_condition(table, "tracker_arm")[0], "tracker_assisted")

    def test_unknown_memory_condition_is_rejected(self):
        table = table_fixture(self.root, {"a": {21: (0, 12)}}, scaffold_config={
            "a": {"scaffold": "none", "memory": "notes"}})
        with self.assertRaises(gates.EvalInputError):
            gates.infer_table_condition(table, "a")

    def test_name_fallback_and_override(self):
        self.assertEqual(gates.infer_table_condition(None, gates.TABLE_BASE_ARM)[0],
                         "tracker_assisted")
        self.assertEqual(gates.infer_table_condition(None, "base_none_unaided")[0], "raw")
        self.assertEqual(gates.infer_table_condition(None, gates.TABLE_BASE_ARM, "scaffolded")[0],
                         "scaffolded")

    def test_mismatched_arm_conditions_are_rejected(self):
        table = table_fixture(self.root, {"base_arm": {21: (0, 12)}, "tuned_arm": {21: (5, 12)}},
                              scaffold_config={"base_arm": {"scaffold": "none", "memory": "none"},
                                               "tuned_arm": {"scaffold": "features",
                                                             "memory": "stats"}})
        code, _ = run_main(["--mode", "aggregate", "--out-dir", str(self.root / "out"),
                            "--rust-table-dir", str(table), "--rust-base-arm", "base_arm",
                            "--rust-tuned-arm", "tuned_arm"])
        self.assertEqual(code, 1)

    def test_payload_conditions_match_the_packager_labels(self):
        paths = ready_fixture(self.root)
        run_main(aggregate_argv(self.root / "out", paths,
                                **{"rust-luck-field": "luck_adjusted_bb_per_100"}))
        bench = self.root / "out" / "benchmarks"
        parsed, errors = release.collect_benchmarks(
            {gate: bench / f"{gate}.json" for gate in release.ALL_GATE_IDS})
        reports = {r["gate"]: r for r in release.evaluate_gates(parsed, errors)}
        self.assertEqual(reports["rust-6max-varied-switching"]["primary_condition"],
                         "tracker_assisted")
        self.assertEqual(reports["pokerbench-suite"]["primary_condition"], "raw")
        self.assertEqual(reports["slumbot-hunl"]["primary_condition"], "raw")
        self.assertEqual(reports["switching-adaptation"]["primary_condition"], "scaffolded")


class LuckAdjustmentTests(TempDirCase):
    """Fix 4 continued: per-seed poker-lab adjusted bb/100 and truncation handling."""

    def test_adjusted_values_used_when_every_seed_has_them(self):
        table = table_fixture(self.root, {"a": {21: (0, 12), 22: (2, 12)}})
        write_seed_analysis(table, "a", 21, 3.5)
        write_seed_analysis(table, "a", 22, -1.0)
        arm = gates.load_table_arm(table, "a")
        self.assertTrue(arm.luck_adjusted)
        self.assertEqual(arm.values, {"21": 3.5, "22": -1.0})

    def test_one_missing_analysis_falls_back_to_raw_for_all_seeds(self):
        table = table_fixture(self.root, {"a": {21: (4, 12), 22: (2, 12)}})
        write_seed_analysis(table, "a", 21, 3.5)
        arm = gates.load_table_arm(table, "a")
        self.assertFalse(arm.luck_adjusted)
        self.assertAlmostEqual(arm.values["21"], 4 / 2 / 12 * 100)

    def test_mismatched_luck_basis_across_arms_uses_raw_for_both(self):
        table = table_fixture(self.root, {
            "base": {21: (4, 12)}, "tuned": {21: (8, 12)}})
        write_seed_analysis(table, "base", 21, 1.0)
        code, _ = run_main(["--mode", "aggregate", "--out-dir", str(self.root / "out"),
                            "--rust-table-dir", str(table), "--rust-base-arm", "base",
                            "--rust-tuned-arm", "tuned"])
        payload = json.loads((self.root / "out" / "benchmarks" /
                              "rust-6max-varied-switching.json").read_text())
        self.assertEqual(payload["metric"], "bb_per_100")
        self.assertFalse(payload["luck_adjusted"])
        self.assertIn(code, (0, 2))

    def test_truncated_outage_and_halted_seeds_are_errors(self):
        table = table_fixture(self.root, {"a": {21: (4, 12), 22: (4, 12), 23: (4, 12)}})
        rows = [json.loads(line) for line in (table / "results.jsonl").read_text().splitlines()]
        rows[0]["result"]["completed_hands"] = 7
        rows[1]["result"]["outage"] = True
        rows[2]["result"]["stats"]["halt_reason"] = "budget"
        write_jsonl(table / "results.jsonl", rows)
        arm = gates.load_table_arm(table, "a", use_analysis=False)
        self.assertEqual(arm.values, {})
        self.assertEqual(arm.errors, 3)

    def test_luck_field_override_counts_missing_fields_as_errors(self):
        table = table_fixture(self.root, {"a": {21: (4, 12), 22: (6, 12)}})
        rows = [json.loads(line) for line in (table / "results.jsonl").read_text().splitlines()]
        rows[0]["result"]["luck_adjusted_bb_per_100"] = 7.5
        write_jsonl(table / "results.jsonl", rows)
        arm = gates.load_table_arm(table, "a", luck_field="luck_adjusted_bb_per_100",
                                   use_analysis=False)
        self.assertEqual(arm.values, {"21": 7.5})
        self.assertEqual(arm.errors, 1)
        self.assertTrue(arm.luck_adjusted)


class RobustnessTests(TempDirCase):
    """Fix 5: JSON errors become EvalInputError; draws preserved; fallbacks block READY."""

    def test_corrupt_analysis_json_raises_eval_error(self):
        table = table_fixture(self.root, {"a": {21: (4, 12)}})
        path = table / "a" / "seed-21" / "run" / "analyze.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{oops")
        with self.assertRaises(gates.EvalInputError):
            gates.load_table_arm(table, "a")

    def test_corrupt_summary_json_raises_eval_error(self):
        table = table_fixture(self.root, {"a": {21: (4, 12)}})
        (table / "summary.json").write_text("{oops")
        with self.assertRaises(gates.EvalInputError):
            gates.load_table_arm(table, "a", use_analysis=False)

    def test_missing_net_chips_raises_eval_error(self):
        table = table_fixture(self.root, {"a": {21: (4, 12)}})
        rows = [json.loads(line) for line in (table / "results.jsonl").read_text().splitlines()]
        del rows[0]["result"]["net_chips"]
        write_jsonl(table / "results.jsonl", rows)
        with self.assertRaises(gates.EvalInputError):
            gates.load_table_arm(table, "a", use_analysis=False)

    def test_corrupt_switching_analysis_raises_eval_error(self):
        path = self.root / "an.json"
        path.write_text("[oops")
        with self.assertRaises(gates.EvalInputError):
            gates.load_switching_contrast(path)

    def test_switching_draws_come_from_the_study_not_the_cli(self):
        analysis = self.root / "an.json"
        write_json(analysis, {"layers": {gates.SWITCHING_DIRECTION: {"decision": {
            gates.SWITCHING_CONTRAST_KEY: {"n": 8, "mean": -2.0, "ci95": [-3.0, -1.0],
                                           "draws": 5000}}}}})
        payload = gates.build_switching_payload(
            gates.load_switching_contrast(analysis), draws=200)
        self.assertEqual(payload["provenance"]["bootstrap"]["draws"], 5000)

    def test_observed_fallbacks_block_ready(self):
        paths = ready_fixture(self.root)
        table = table_fixture(self.root / "fallback", {
            gates.TABLE_BASE_ARM: {21: (0, 12), 22: (2, 12)},
            gates.TABLE_TUNED_ARM: {21: (9, 12), 22: (10, 12)},
        }, luck_field="luck_adjusted_bb_per_100", fallbacks=1)
        paths["rust_table_dir"] = table
        code, stdout = run_main(aggregate_argv(self.root / "out", paths,
                                               **{"rust-luck-field": "luck_adjusted_bb_per_100"}))
        self.assertEqual(code, 2)
        self.assertIn("NOT READY for HF staging", stdout)
        report = (self.root / "out" / "REPORT.md").read_text(encoding="utf-8")
        self.assertIn("observed_fallback_rate", report)
        self.assertIn("tuned arm observed fallbacks", report)


class ErrorRateIsNotFallbackTests(TempDirCase):
    """Reviewer fix: errored rows are errors, never diagnostics.fallback_rate."""

    def test_pokerbench_errored_row_has_no_fallback_rate(self):
        path = self.root / "pb.jsonl"
        write_jsonl(path, [
            {"index": 0, "exact_match": True, "error": None},
            {"index": 1, "exact_match": False, "error": "TimeoutError: slow"},
        ])
        arm = gates.load_pokerbench_arm(path)
        self.assertEqual(arm.errors, 1)
        self.assertIsNone(arm.fallback_rate)

    def test_slumbot_errored_hand_has_no_fallback_rate(self):
        path = self.root / "sl.jsonl"
        write_jsonl(path, [
            {"hand_index": 0, "hole_cards": ["Ah", "Kd"], "board": [], "payoff_mbb": 10.0,
             "error": None},
            {"hand_index": 1, "hole_cards": ["2c", "3c"], "board": [], "payoff_mbb": None,
             "error": "protocol error"},
        ])
        arm = gates.load_slumbot_arm(path)
        self.assertEqual(arm.errors, 1)
        self.assertIsNone(arm.fallback_rate)

    def test_errored_pokerbench_tuned_does_not_add_diagnostics_or_block_ready(self):
        paths = ready_fixture(self.root)
        paths["pokerbench_tuned"] = write_jsonl(self.root / "pb-tuned-err.jsonl", [
            {"index": index, "exact_match": True, "error": None if index else "Timeout"}
            for index in range(20)])
        code, stdout = run_main(aggregate_argv(
            self.root / "out", paths, **{"rust-luck-field": "luck_adjusted_bb_per_100"}))
        payload = json.loads((self.root / "out" / "benchmarks" /
                              "pokerbench-suite.json").read_text())
        self.assertNotIn("diagnostics", payload)
        report = (self.root / "out" / "REPORT.md").read_text(encoding="utf-8")
        self.assertIn("| observed_fallback_rate | PASS |", report)
        self.assertNotIn("tuned arm observed fallbacks", report)
        self.assertEqual(code, 2)  # the errored row makes the gate partial, not fallback
        self.assertIn("NOT READY for HF staging", stdout)
        self.assertIn("partial", payload["status"])

    def test_errored_slumbot_tuned_does_not_block_on_fallback(self):
        paths = ready_fixture(self.root)
        paths["slumbot_tuned"] = write_jsonl(self.root / "sl-tuned-err.jsonl", [
            {"hand_index": index, "hole_cards": [f"A{index}"], "board": [],
             "payoff_mbb": 5.0 if index else None, "error": None if index else "boom"}
            for index in range(6)])
        run_main(aggregate_argv(self.root / "out", paths,
                                **{"rust-luck-field": "luck_adjusted_bb_per_100"}))
        payload = json.loads((self.root / "out" / "benchmarks" /
                              "slumbot-hunl.json").read_text())
        self.assertNotIn("diagnostics", payload)
        report = (self.root / "out" / "REPORT.md").read_text(encoding="utf-8")
        self.assertIn("| observed_fallback_rate | PASS |", report)

    def test_rust_fallbacks_still_block_ready(self):
        paths = ready_fixture(self.root)
        paths["rust_table_dir"] = table_fixture(self.root / "fb", {
            gates.TABLE_BASE_ARM: {21: (0, 12), 22: (2, 12)},
            gates.TABLE_TUNED_ARM: {21: (9, 12), 22: (10, 12)},
        }, luck_field="luck_adjusted_bb_per_100", fallbacks=1)
        code, _ = run_main(aggregate_argv(self.root / "out", paths,
                                          **{"rust-luck-field": "luck_adjusted_bb_per_100"}))
        self.assertEqual(code, 2)
        report = (self.root / "out" / "REPORT.md").read_text(encoding="utf-8")
        self.assertIn("rust-6max-varied-switching fallback_rate", report)


class CiWarningTests(TempDirCase):
    """Reviewer suggestion: a point estimate whose CI spans zero gets a warning."""

    def test_ci_spanning_zero_is_flagged_in_gate_notes(self):
        base = pokerbench_fixture(self.root / "b.jsonl", [1, 0, 1, 0])
        tuned = pokerbench_fixture(self.root / "t.jsonl", [1, 1, 0, 0])
        run_main(aggregate_argv(self.root / "out", {"pokerbench_base": base,
                                                    "pokerbench_tuned": tuned}))
        report = (self.root / "out" / "REPORT.md").read_text(encoding="utf-8")
        note = [line for line in report.splitlines() if "**pokerbench-suite**" in line][0]
        self.assertIn("WARNING", note)

    def test_clear_ci_has_no_warning(self):
        paths = ready_fixture(self.root)
        run_main(aggregate_argv(self.root / "out", paths,
                                **{"rust-luck-field": "luck_adjusted_bb_per_100"}))
        report = (self.root / "out" / "REPORT.md").read_text(encoding="utf-8")
        note = [line for line in report.splitlines() if "**slumbot-hunl**" in line][0]
        self.assertNotIn("WARNING", note)


if __name__ == "__main__":
    unittest.main()
