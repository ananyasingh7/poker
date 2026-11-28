#!/usr/bin/env python3
# ABOUTME: Unit tests for the dry-run-default Tinker checkpoint cleanup and its immutable protected keep-list.
# ABOUTME: Uses injected fake delete functions only; never imports the tinker SDK or calls a real delete API.
"""Run from the repo root with:
    PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest experiments.test_cleanup_tinker_checkpoints
"""
from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import experiments.cleanup_tinker_checkpoints as cleanup_module
from experiments.cleanup_tinker_checkpoints import (
    EXIT_FAILURE,
    EXIT_OK,
    EXIT_REFUSED,
    PROTECTED_KEEP_RULES,
    CheckpointRecord,
    Decision,
    ProtectedCheckpointError,
    classify,
    execute_deletions,
    load_records_from_json,
    main,
    plan_cleanup,
)

RUN_E70 = "e70a1d2c-a779-5de0-ad50-db4344636389:train:0"
RUN_5795 = "57959888-21bc-5ef8-a671-de6640ebb806:train:0"
RUN_8AEC = "8aec7589-6bb2-5cb4-900f-162ae7dbbeb9:train:0"
RUN_OTHER = "1234abcd-0000-5000-8000-000000000000:train:0"
GIB_BYTES = 2**30


def tinker_path(body: str) -> str:
    return f"tinker://{body}"


def record(body: str, size_bytes: int | None = 1000) -> CheckpointRecord:
    return CheckpointRecord(tinker_path=tinker_path(body), size_bytes=size_bytes)


class FakeDelete:
    """Records every path passed to it. Stands in for the real SDK delete call in every test."""

    def __init__(self, failing_paths: frozenset[str] = frozenset()) -> None:
        self.calls: list[str] = []
        self.failing_paths = failing_paths

    def __call__(self, tinker_path_to_delete: str) -> None:
        self.calls.append(tinker_path_to_delete)
        if tinker_path_to_delete in self.failing_paths:
            raise OSError("simulated delete failure")


def run_main(argv: list[str], fake_delete: FakeDelete | None = None, records: list[CheckpointRecord] | None = None):
    """Runs main() with injected fakes. Never reaches the live SDK factories."""
    stdout = io.StringIO()
    stderr = io.StringIO()
    fake = fake_delete if fake_delete is not None else FakeDelete()

    def fake_factory():
        return fake

    def fake_live_fetcher():
        return list(records or [])

    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        exit_code = main(argv, delete_fn_factory=fake_factory, live_fetcher=fake_live_fetcher)
    return exit_code, stdout.getvalue(), stderr.getvalue(), fake


class ProtectedPatternTests(unittest.TestCase):
    """Every protected pattern must classify as kept, and execute_deletions must never call delete for it."""

    PROTECTED_EXAMPLES = (
        # /external_weights/* in any run
        tinker_path(f"{RUN_OTHER}/external_weights/000007"),
        tinker_path(f"{RUN_E70}/external_weights/final"),
        tinker_path(f"{RUN_8AEC}/external_weights/000001"),
        "tinker://external/some-model-name/000003",
        # /weights/final and /sampler_weights/final in any run
        tinker_path(f"{RUN_E70}/weights/final"),
        tinker_path(f"{RUN_E70}/sampler_weights/final"),
        tinker_path(f"{RUN_OTHER}/weights/final"),
        tinker_path(f"{RUN_OTHER}/sampler_weights/final"),
        # exact e70a1d2c step 140 (weights and sampler)
        tinker_path(f"{RUN_E70}/weights/000140"),
        tinker_path(f"{RUN_E70}/sampler_weights/000140"),
        # 57959888 step 000048 (matched by *000048 suffix, any checkpoint type)
        tinker_path(f"{RUN_5795}/weights/000048"),
        tinker_path(f"{RUN_5795}/sampler_weights/000048"),
        # 8aec7589 step 000010
        tinker_path(f"{RUN_8AEC}/weights/000010"),
        tinker_path(f"{RUN_8AEC}/sampler_weights/000010"),
    )

    def test_every_protected_example_is_kept(self) -> None:
        for path in self.PROTECTED_EXAMPLES:
            with self.subTest(path=path):
                decision = classify(CheckpointRecord(tinker_path=path, size_bytes=5))
                self.assertFalse(decision.delete_candidate, decision.reason)
                self.assertTrue(decision.reason.startswith("protected") or decision.reason.endswith("(kept)"))

    def test_protected_examples_never_deleted_even_with_execute_and_confirm(self) -> None:
        records = [CheckpointRecord(tinker_path=path, size_bytes=5) for path in self.PROTECTED_EXAMPLES]
        plan = plan_cleanup(records)
        self.assertEqual(plan.candidates, ())
        fake = FakeDelete()
        result = execute_deletions(plan.candidates, fake)
        self.assertEqual(fake.calls, [])
        self.assertEqual(result.deleted, ())

    def test_protected_examples_survive_forced_candidate_flags(self) -> None:
        """Even a hand-built Decision marked as a candidate must abort before any delete for protected paths."""
        for path in self.PROTECTED_EXAMPLES:
            with self.subTest(path=path):
                forged = Decision(
                    record=CheckpointRecord(tinker_path=path, size_bytes=5),
                    delete_candidate=True,
                    reason="forged",
                )
                fake = FakeDelete()
                with self.assertRaises(ProtectedCheckpointError):
                    execute_deletions([forged], fake)
                self.assertEqual(fake.calls, [])

    def test_keep_rule_for_every_spec_pattern_exists(self) -> None:
        globs = {rule.glob for rule in PROTECTED_KEEP_RULES}
        required = {
            "*external_weights/*",
            "*/weights/final",
            "*/sampler_weights/final",
            f"{RUN_E70}/weights/000140",
            f"{RUN_E70}/sampler_weights/000140",
            f"{RUN_5795}/*000048",
            f"{RUN_8AEC}/*000010",
        }
        self.assertTrue(required.issubset(globs), required - globs)


class BypassRegressionTests(unittest.TestCase):
    """Protected checkpoints must stay protected under URL-normalisation and encoding tricks."""

    PROTECTED_BODIES = (
        f"{RUN_E70}/weights/000140",
        f"{RUN_E70}/sampler_weights/000140",
        f"{RUN_5795}/weights/000048",
        f"{RUN_5795}/sampler_weights/000048",
        f"{RUN_8AEC}/weights/000010",
        f"{RUN_8AEC}/sampler_weights/000010",
    )

    def variants(self, body: str) -> list[str]:
        return [
            tinker_path(body) + "\n",
            tinker_path(body) + "\r",
            tinker_path(body) + "\t",
            tinker_path(body).replace("-", "\t-", 1),
            tinker_path(body).replace("-", "\r-", 1),
            tinker_path(body).upper(),
            tinker_path(body.upper()),
            tinker_path(body).replace("000140", "٠٠٠٠٢٠")
            if "000140" in body
            else tinker_path(body),
        ]

    def test_trailing_newline_tab_cr_and_uppercase_variants_are_kept(self) -> None:
        for body in self.PROTECTED_BODIES:
            for path in self.variants(body):
                with self.subTest(path=repr(path)):
                    self.assertFalse(classify(CheckpointRecord(tinker_path=path, size_bytes=5)).delete_candidate)

    def test_forced_variants_abort_before_any_delete(self) -> None:
        for body in self.PROTECTED_BODIES:
            for path in self.variants(body):
                with self.subTest(path=repr(path)):
                    forged = Decision(CheckpointRecord(tinker_path=path, size_bytes=5), True, "forged")
                    fake = FakeDelete()
                    with self.assertRaises(ProtectedCheckpointError):
                        execute_deletions([forged], fake)
                    self.assertEqual(fake.calls, [])

    def test_non_ascii_digits_are_kept(self) -> None:
        path = tinker_path(f"{RUN_OTHER}/weights/٠٠٠٠٢٠")
        self.assertFalse(classify(CheckpointRecord(tinker_path=path, size_bytes=5)).delete_candidate)

    def test_ordinary_lowercase_intermediate_is_still_a_candidate(self) -> None:
        self.assertTrue(classify(record(f"{RUN_OTHER}/weights/000020")).delete_candidate)

    def test_abbreviated_flags_cannot_satisfy_the_gate(self) -> None:
        for argv in (
            ["--list-json", "x.json", "--exec", "--confirm-human-approval"],
            ["--list-json", "x.json", "--execute", "--confirm"],
            ["--list-json", "x.json", "--exec", "--conf"],
        ):
            with self.subTest(argv=argv):
                fake = FakeDelete()
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main(argv, delete_fn_factory=lambda: fake, live_fetcher=lambda: [])
                self.assertEqual(fake.calls, [])


class ExactAndScopedProtectionTests(unittest.TestCase):
    def test_exact_step_140_does_not_protect_neighbouring_steps(self) -> None:
        for body in (f"{RUN_E70}/weights/000120", f"{RUN_E70}/weights/000160", f"{RUN_E70}/sampler_weights/000200"):
            with self.subTest(body=body):
                self.assertTrue(classify(record(body)).delete_candidate)

    def test_step_140_lookalikes_are_not_protected_and_not_candidates(self) -> None:
        # A longer digit string is not the protected exact path; it is also not a strict intermediate name.
        decision = classify(record(f"{RUN_E70}/weights/0001400"))
        self.assertFalse(decision.delete_candidate)

    def test_suffix_rule_is_scoped_to_its_own_run(self) -> None:
        self.assertTrue(classify(record(f"{RUN_OTHER}/weights/000048")).delete_candidate)
        self.assertTrue(classify(record(f"{RUN_OTHER}/weights/000010")).delete_candidate)
        self.assertTrue(classify(record(f"{RUN_E70}/weights/000048")).delete_candidate)
        self.assertTrue(classify(record(f"{RUN_5795}/weights/000010")).delete_candidate)

    def test_intermediate_steps_in_other_runs_are_candidates(self) -> None:
        decision = classify(record(f"{RUN_OTHER}/sampler_weights/000020", size_bytes=2 * GIB_BYTES))
        self.assertTrue(decision.delete_candidate)
        self.assertEqual(decision.reason, "intermediate checkpoint")

    def test_final_weights_are_kept_in_any_run(self) -> None:
        self.assertFalse(classify(record(f"{RUN_OTHER}/weights/final")).delete_candidate)


class FailClosedClassificationTests(unittest.TestCase):
    def test_paths_without_tinker_scheme_are_kept(self) -> None:
        decision = classify(CheckpointRecord(tinker_path=f"{RUN_OTHER}/weights/000020", size_bytes=1))
        self.assertFalse(decision.delete_candidate)

    def test_traversal_style_and_malformed_paths_are_kept(self) -> None:
        for body in (
            f"{RUN_OTHER}/weights/000020/../final",
            f"{RUN_OTHER}/weights/000020/extra",
            f"{RUN_OTHER}/weights/00002",
            f"{RUN_OTHER}/other_dir/000020",
            "",
        ):
            with self.subTest(body=body):
                self.assertFalse(classify(record(body)).delete_candidate)

    def test_uncategorised_checkpoint_types_are_kept(self) -> None:
        self.assertFalse(classify(record(f"{RUN_OTHER}/custom/000020")).delete_candidate)


class ExecutionTests(unittest.TestCase):
    def test_execute_deletes_only_candidates(self) -> None:
        records = [
            record(f"{RUN_OTHER}/weights/000020"),
            record(f"{RUN_E70}/weights/000140"),
            record(f"{RUN_OTHER}/sampler_weights/000040"),
            record(f"{RUN_OTHER}/weights/final"),
        ]
        plan = plan_cleanup(records)
        fake = FakeDelete()
        result = execute_deletions(plan.candidates, fake)
        self.assertEqual(
            fake.calls,
            [tinker_path(f"{RUN_OTHER}/weights/000020"), tinker_path(f"{RUN_OTHER}/sampler_weights/000040")],
        )
        self.assertEqual(result.deleted, tuple(fake.calls))
        self.assertEqual(result.failed, ())

    def test_delete_failures_are_reported_and_do_not_stop_remaining_deletes(self) -> None:
        bad_path = tinker_path(f"{RUN_OTHER}/weights/000020")
        plan = plan_cleanup([record(f"{RUN_OTHER}/weights/000020"), record(f"{RUN_OTHER}/weights/000030")])
        fake = FakeDelete(failing_paths=frozenset({bad_path}))
        result = execute_deletions(plan.candidates, fake)
        self.assertEqual(len(fake.calls), 2)
        self.assertEqual(result.failed, ((bad_path, "simulated delete failure"),))
        self.assertEqual(result.deleted, (tinker_path(f"{RUN_OTHER}/weights/000030"),))


class MainCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.listing_path = Path(self.temp_dir.name) / "listing.json"
        listing = {
            "checkpoints": [
                {"tinker_path": tinker_path(f"{RUN_OTHER}/weights/000020"), "size_bytes": GIB_BYTES},
                {"tinker_path": tinker_path(f"{RUN_OTHER}/sampler_weights/000040"), "size_bytes": GIB_BYTES // 2},
                {"tinker_path": tinker_path(f"{RUN_E70}/weights/000140"), "size_bytes": GIB_BYTES},
                {"tinker_path": tinker_path(f"{RUN_OTHER}/weights/final"), "size_bytes": GIB_BYTES},
                {"tinker_path": tinker_path(f"{RUN_OTHER}/weights/000050"), "size_bytes": None},
            ]
        }
        self.listing_path.write_text(json.dumps(listing))

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_default_is_dry_run_and_never_calls_delete(self) -> None:
        exit_code, stdout, _, fake = run_main(["--list-json", str(self.listing_path)])
        self.assertEqual(exit_code, EXIT_OK)
        self.assertEqual(fake.calls, [])
        self.assertIn("DRY RUN", stdout)
        self.assertIn("exact checkpoint count: 5", stdout)
        self.assertIn("protected count: 2", stdout)
        self.assertIn("candidate delete count: 3", stdout)
        self.assertIn("GiB freed if executed: 1.500 GiB (1 candidate(s) with unknown size)", stdout)
        self.assertIn(tinker_path(f"{RUN_OTHER}/weights/000020"), stdout)
        self.assertNotIn(tinker_path(f"{RUN_E70}/weights/000140") + "  (", stdout)

    def test_execute_without_confirm_is_refused_and_deletes_nothing(self) -> None:
        exit_code, _, stderr, fake = run_main(["--list-json", str(self.listing_path), "--execute"])
        self.assertEqual(exit_code, EXIT_REFUSED)
        self.assertEqual(fake.calls, [])
        self.assertIn("REFUSED", stderr)

    def test_confirm_without_execute_is_still_dry_run(self) -> None:
        exit_code, stdout, _, fake = run_main(["--list-json", str(self.listing_path), "--confirm-human-approval"])
        self.assertEqual(exit_code, EXIT_OK)
        self.assertEqual(fake.calls, [])
        self.assertIn("DRY RUN", stdout)

    def test_execute_with_confirm_deletes_only_unprotected_candidates(self) -> None:
        exit_code, stdout, _, fake = run_main(
            ["--list-json", str(self.listing_path), "--execute", "--confirm-human-approval"]
        )
        self.assertEqual(exit_code, EXIT_OK)
        self.assertEqual(
            sorted(fake.calls),
            sorted(
                [
                    tinker_path(f"{RUN_OTHER}/weights/000020"),
                    tinker_path(f"{RUN_OTHER}/sampler_weights/000040"),
                    tinker_path(f"{RUN_OTHER}/weights/000050"),
                ]
            ),
        )
        for protected in (f"{RUN_E70}/weights/000140", f"{RUN_OTHER}/weights/final"):
            self.assertNotIn(tinker_path(protected), fake.calls)
        self.assertIn("Deleted 3 checkpoint(s); 0 failure(s).", stdout)

    def test_delete_failure_returns_failure_exit_code(self) -> None:
        failing = FakeDelete(failing_paths=frozenset({tinker_path(f"{RUN_OTHER}/weights/000020")}))
        exit_code, _, stderr, fake = run_main(
            ["--list-json", str(self.listing_path), "--execute", "--confirm-human-approval"], fake_delete=failing
        )
        self.assertEqual(exit_code, EXIT_FAILURE)
        self.assertEqual(len(fake.calls), 3)
        self.assertIn("FAILED", stderr)

    def test_malformed_listing_fails_without_deleting(self) -> None:
        bad = Path(self.temp_dir.name) / "bad.json"
        bad.write_text(json.dumps({"checkpoints": [{"size_bytes": 3}]}))
        exit_code, _, stderr, fake = run_main(
            ["--list-json", str(bad), "--execute", "--confirm-human-approval"]
        )
        self.assertEqual(exit_code, EXIT_FAILURE)
        self.assertEqual(fake.calls, [])
        self.assertIn("could not read listing", stderr)

    def test_list_json_and_live_are_mutually_exclusive(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["--list-json", str(self.listing_path), "--live"], delete_fn_factory=FakeDelete)

    def test_live_listing_is_read_only_and_saves_snapshot(self) -> None:
        save_path = Path(self.temp_dir.name) / "snapshot.json"
        live_records = [record(f"{RUN_OTHER}/weights/000020", size_bytes=7)]
        exit_code, stdout, _, fake = run_main(["--live", "--save-listing", str(save_path)], records=live_records)
        self.assertEqual(exit_code, EXIT_OK)
        self.assertEqual(fake.calls, [])
        self.assertIn("live Tinker listing (read-only)", stdout)
        saved = json.loads(save_path.read_text())
        self.assertEqual(saved["checkpoints"][0]["tinker_path"], tinker_path(f"{RUN_OTHER}/weights/000020"))

    def test_live_listing_with_both_flags_still_requires_gate_and_deletes_only_candidates(self) -> None:
        live_records = [
            record(f"{RUN_OTHER}/weights/000020", size_bytes=7),
            record(f"{RUN_E70}/weights/000140", size_bytes=7),
        ]
        exit_code, _, _, fake = run_main(["--live", "--execute", "--confirm-human-approval"], records=live_records)
        self.assertEqual(exit_code, EXIT_OK)
        self.assertEqual(fake.calls, [tinker_path(f"{RUN_OTHER}/weights/000020")])

    def test_injected_fakes_never_trigger_reexec_or_subprocess(self) -> None:
        """Injected fakes must stay in-process: no re-exec into the training env and no subprocess at all."""
        live_records = [record(f"{RUN_OTHER}/weights/000020", size_bytes=7)]
        with mock.patch.object(cleanup_module, "reexec_with_training_env_if_needed") as reexec, mock.patch(
            "subprocess.run", side_effect=AssertionError("subprocess.run must not be called")
        ):
            exit_code, _, _, fake = run_main(
                ["--live", "--execute", "--confirm-human-approval"], records=live_records
            )
        self.assertEqual(exit_code, EXIT_OK)
        reexec.assert_not_called()
        self.assertEqual(fake.calls, [tinker_path(f"{RUN_OTHER}/weights/000020")])

    def test_offline_execute_with_default_factories_reexecs_before_any_output(self) -> None:
        """System python cannot import tinker: --list-json --execute must delegate, not crash or print twice."""
        with mock.patch.object(cleanup_module, "reexec_with_training_env_if_needed", return_value=EXIT_FAILURE) as reexec:
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                exit_code = main(
                    ["--list-json", str(self.listing_path), "--execute", "--confirm-human-approval"]
                )
        self.assertEqual(exit_code, EXIT_FAILURE)
        reexec.assert_called_once()
        self.assertEqual(stdout.getvalue(), "")

    def test_offline_dry_run_with_default_factories_never_reexecs(self) -> None:
        with mock.patch.object(cleanup_module, "reexec_with_training_env_if_needed") as reexec:
            with contextlib.redirect_stdout(io.StringIO()):
                exit_code = main(["--list-json", str(self.listing_path)])
        self.assertEqual(exit_code, EXIT_OK)
        reexec.assert_not_called()

    def test_delete_client_factory_failure_reports_cleanly_and_deletes_nothing(self) -> None:
        def broken_factory():
            raise RuntimeError("no SDK here")

        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            exit_code = main(
                ["--list-json", str(self.listing_path), "--execute", "--confirm-human-approval"],
                delete_fn_factory=broken_factory,
            )
        self.assertEqual(exit_code, EXIT_FAILURE)
        self.assertIn("could not create delete client", stderr.getvalue())

    def test_no_source_argument_defaults_to_live_read_only_listing(self) -> None:
        live_records = [record(f"{RUN_OTHER}/weights/000020", size_bytes=7)]
        exit_code, stdout, _, fake = run_main([], records=live_records)
        self.assertEqual(exit_code, EXIT_OK)
        self.assertEqual(fake.calls, [])
        self.assertIn("live Tinker listing (read-only)", stdout)
        self.assertIn("DRY RUN", stdout)


class LoaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_accepts_bare_list(self) -> None:
        path = self.root / "bare.json"
        path.write_text(json.dumps([{"tinker_path": tinker_path(f"{RUN_OTHER}/weights/000020"), "size_bytes": 4}]))
        records = load_records_from_json(path)
        self.assertEqual(records, [CheckpointRecord(tinker_path(f"{RUN_OTHER}/weights/000020"), 4)])

    def test_rejects_non_integer_size(self) -> None:
        path = self.root / "bad_size.json"
        path.write_text(json.dumps([{"tinker_path": "tinker://x", "size_bytes": "big"}]))
        with self.assertRaises(ValueError):
            load_records_from_json(path)

    def test_rejects_bool_size(self) -> None:
        for bad_value in (True, False):
            with self.subTest(size_bytes=bad_value):
                path = self.root / "bool_size.json"
                path.write_text(json.dumps([{"tinker_path": "tinker://x", "size_bytes": bad_value}]))
                with self.assertRaises(ValueError):
                    load_records_from_json(path)

    def test_rejects_negative_size(self) -> None:
        path = self.root / "negative_size.json"
        path.write_text(json.dumps([{"tinker_path": "tinker://x", "size_bytes": -1}]))
        with self.assertRaises(ValueError):
            load_records_from_json(path)

    def test_accepts_null_and_zero_size(self) -> None:
        path = self.root / "null_zero.json"
        path.write_text(
            json.dumps(
                [
                    {"tinker_path": "tinker://x", "size_bytes": None},
                    {"tinker_path": "tinker://y", "size_bytes": 0},
                ]
            )
        )
        self.assertEqual(
            load_records_from_json(path),
            [CheckpointRecord("tinker://x", None), CheckpointRecord("tinker://y", 0)],
        )


class ImmutabilityTests(unittest.TestCase):
    def test_keep_rules_are_frozen(self) -> None:
        rule = PROTECTED_KEEP_RULES[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.glob = "*"  # type: ignore[misc]

    def test_keep_rules_are_a_tuple(self) -> None:
        self.assertIsInstance(PROTECTED_KEEP_RULES, tuple)

    def test_gib_freed_totals_known_sizes_only(self) -> None:
        plan = plan_cleanup(
            [
                record(f"{RUN_OTHER}/weights/000020", size_bytes=GIB_BYTES),
                record(f"{RUN_OTHER}/weights/000030", size_bytes=None),
                record(f"{RUN_E70}/weights/000140", size_bytes=10 * GIB_BYTES),
            ]
        )
        self.assertEqual(plan.candidate_bytes, GIB_BYTES)
        self.assertEqual(plan.candidates_with_unknown_size, 1)
        self.assertEqual(plan.protected_count, 1)


if __name__ == "__main__":
    unittest.main()
