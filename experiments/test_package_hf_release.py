#!/usr/bin/env python3
"""Unit tests for package_hf_release.py.

Covers:
- bundle assembly: staged files, canonical benchmark naming, metadata,
  NOTICE/LICENSE attribution, README banner, GGUF + verification pairing
- SHA-256 manifest: covers every staged file except itself, digests verify,
  tampering is detectable
- YAML frontmatter: parse of the generated card (and PyYAML when available)
- release gates: present/missing, complete vs partial/pending, strict
  beating of base for both directions, load errors, schema violations
- --check-gates CLI: exit 0 on full pass, exit 2 with a clear list of
  missing/failed gates otherwise
- fail-closed staging errors: bad adapter, unpaired GGUF/verification,
  missing benchmark files, dirty output directory
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import package_hf_release as pack

GATES = pack.GATE_IDS


def make_adapter(root, name="adapter", peft_type="LORA", config=None):
    """A synthetic PEFT adapter directory (presence-checked, not loaded)."""
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    payload = {
        "peft_type": peft_type,
        "r": 16,
        "lora_alpha": 32,
        "target_modules": ["q_proj", "v_proj"],
        "use_rslora": False,
        "use_dora": False,
    }
    if config is not None:
        payload.update(config)
    (folder / "adapter_config.json").write_text(json.dumps(payload))
    (folder / "adapter_model.safetensors").write_bytes(b"ADAPTER" * 64)
    return folder


def benchmark_payload(gate, status="complete", direction="minimize",
                      metric="mean_loss_bb", primary="raw", base=10.0,
                      tuned=5.0, extra=None):
    payload = {
        "benchmark": gate,
        "status": status,
        "metric": metric,
        "direction": direction,
        "primary_condition": primary,
        "base": {"raw": base, "scaffolded": base - 2, "tracker_assisted": base - 4},
        "tuned": {"raw": tuned, "scaffolded": tuned - 2, "tracker_assisted": tuned - 4},
        "samples": 512,
        "source": "synthetic-fixture",
    }
    if extra:
        payload.update(extra)
    return payload


def write_benchmark(root, gate, name=None, **kwargs):
    path = root / (name or f"{gate}.json")
    path.write_text(json.dumps(benchmark_payload(gate, **kwargs)))
    return path


def passing_benchmarks(root):
    """All three gates pass: rust/pokerbench minimize, slumbot maximize."""
    return {
        "rust-6max-varied-switching": write_benchmark(
            root, "rust-6max-varied-switching", base=12.0, tuned=9.5),
        "pokerbench-suite": write_benchmark(
            root, "pokerbench-suite", metric="decision_accuracy",
            direction="maximize", base=0.55, tuned=0.71),
        "slumbot-hunl": write_benchmark(
            root, "slumbot-hunl", metric="mbb_per_hand", direction="maximize",
            base=-50.0, tuned=-21.0),
    }


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="hf-release-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)


class TestSha256(Base):
    def test_known_digest(self):
        path = self.tmp / "known.txt"
        path.write_bytes(b"hello world\n")
        # sha256 of b"hello world\n"
        self.assertEqual(pack.sha256_file(path),
                         "a948904f2f0f479b8f8197694b30184b0d2ed1c1cd2a1ec0fb85d299a192a447")

    def test_streaming_matches_hashlib_on_large_file(self):
        path = self.tmp / "big.bin"
        payload = bytes(range(256)) * 8192  # 2 MiB, several read() blocks
        path.write_bytes(payload)
        import hashlib
        self.assertEqual(pack.sha256_file(path), hashlib.sha256(payload).hexdigest())


class TestParseFrontmatter(Base):
    def test_scalars_and_lists(self):
        text = "---\nlicense: apache-2.0\nbase_model: thinkingmachines/Inkling-2-Mini\ntags:\n- poker\n- lora\nlanguage:\n- en\n---\n# body"
        meta = pack.parse_frontmatter(text)
        self.assertEqual(meta["license"], "apache-2.0")
        self.assertEqual(meta["base_model"], "thinkingmachines/Inkling-2-Mini")
        self.assertEqual(meta["tags"], ["poker", "lora"])
        self.assertEqual(meta["language"], ["en"])

    def test_missing_open_marker_raises(self):
        with self.assertRaises(ValueError):
            pack.parse_frontmatter("# no frontmatter\n")

    def test_unclosed_frontmatter_raises(self):
        with self.assertRaises(ValueError):
            pack.parse_frontmatter("---\nlicense: apache-2.0\n# never closed")

    def test_garbage_line_raises(self):
        with self.assertRaises(ValueError):
            pack.parse_frontmatter("---\njust text\n---\n")

    def test_generated_card_frontmatter_is_valid_yaml_when_pyyaml_available(self):
        root = self.tmp
        adapter = make_adapter(root)
        out = root / "stage"
        summary = pack.assemble(
            adapter, out, benchmark_paths=passing_benchmarks(root))
        try:
            import yaml
        except ImportError:
            self.skipTest("PyYAML not installed")
        meta = yaml.safe_load(
            summary["readme"].split("\n---\n", 1)[0].removeprefix("---\n"))
        self.assertEqual(meta["license"], "apache-2.0")
        self.assertEqual(meta["base_model"], pack.BASE_MODEL_ID)


class TestGateEvaluation(Base):
    @staticmethod
    def _report(gates, gate_id):
        return next(g for g in gates if g["gate"] == gate_id)

    def setUp(self):
        super().setUp()
        self.root = self.tmp

    def test_all_passing(self):
        paths = passing_benchmarks(self.root)
        parsed, errors = pack.collect_benchmarks(paths)
        self.assertEqual(errors, {})
        gates = pack.evaluate_gates(parsed, errors)
        self.assertTrue(all(g["passed"] for g in gates))
        slumbot = next(g for g in gates if g["gate"] == "slumbot-hunl")
        self.assertEqual(slumbot["direction"], "maximize")
        self.assertAlmostEqual(slumbot["delta"], 29.0)

    def test_minimize_direction_requires_lower(self):
        parsed = {"pokerbench-suite": benchmark_payload(
            "pokerbench-suite", direction="minimize", base=5.0, tuned=4.0)}
        gates = pack.evaluate_gates(parsed, {})
        self.assertTrue(self._report(gates, "pokerbench-suite")["passed"])

    def test_missing_gate_reports_missing(self):
        paths = passing_benchmarks(self.root)
        del paths["slumbot-hunl"]
        parsed, errors = pack.collect_benchmarks(paths)
        gates = pack.evaluate_gates(parsed, errors)
        report = next(g for g in gates if g["gate"] == "slumbot-hunl")
        self.assertFalse(report["passed"])
        self.assertEqual(report["status"], "missing")
        self.assertIn("no benchmark file provided", report["reason"])

    def test_partial_status_fails(self):
        parsed = {"pokerbench-suite": benchmark_payload(
            "pokerbench-suite", status="partial")}
        report = self._report(pack.evaluate_gates(parsed, {}), "pokerbench-suite")
        self.assertFalse(report["passed"])
        self.assertIn("partial", report["reason"])
        self.assertIn("NOT", report["reason"])

    def test_pending_status_fails(self):
        parsed = {"pokerbench-suite": benchmark_payload(
            "pokerbench-suite", status="pending")}
        report = self._report(pack.evaluate_gates(parsed, {}), "pokerbench-suite")
        self.assertFalse(report["passed"])

    def test_worse_tuned_fails_with_comparison(self):
        parsed = {"pokerbench-suite": benchmark_payload(
            "pokerbench-suite", base=5.0, tuned=7.0)}
        report = self._report(pack.evaluate_gates(parsed, {}), "pokerbench-suite")
        self.assertFalse(report["passed"])
        self.assertIn("did not beat", report["reason"])
        self.assertIn("5", report["reason"])
        self.assertIn("7", report["reason"])

    def test_tie_is_not_a_pass(self):
        parsed = {"pokerbench-suite": benchmark_payload(
            "pokerbench-suite", base=5.0, tuned=5.0)}
        report = self._report(pack.evaluate_gates(parsed, {}), "pokerbench-suite")
        self.assertFalse(report["passed"])
        self.assertIn("ties", report["reason"])

    def test_maximize_requires_higher(self):
        parsed = {"pokerbench-suite": benchmark_payload(
            "pokerbench-suite", direction="maximize", base=5.0, tuned=4.0)}
        report = self._report(pack.evaluate_gates(parsed, {}), "pokerbench-suite")
        self.assertFalse(report["passed"])

    def test_load_error_becomes_failed_gate(self):
        bad = self.root / "bad.json"
        bad.write_text("{not json")
        parsed, errors = pack.collect_benchmarks({"slumbot-hunl": bad})
        self.assertEqual(parsed, {})
        report = self._report(pack.evaluate_gates(parsed, errors), "slumbot-hunl")
        self.assertFalse(report["passed"])
        self.assertIn("unreadable JSON", report["reason"])

    def test_benchmark_id_mismatch_rejected(self):
        wrong = write_benchmark(self.root, "pokerbench-suite",
                                name="slumbot-hunl.json")
        with self.assertRaises(pack.BenchmarkError) as ctx:
            pack.load_benchmark(wrong, "slumbot-hunl")
        self.assertIn("declares benchmark id", str(ctx.exception))

    def test_unknown_benchmark_id_rejected(self):
        payload = benchmark_payload("rust-6max-varied-switching")
        payload["benchmark"] = "mystery-bench"
        path = self.root / "mystery.json"
        path.write_text(json.dumps(payload))
        with self.assertRaises(pack.BenchmarkError):
            pack.load_benchmark(path, "rust-6max-varied-switching")

    def test_invalid_direction_rejected(self):
        payload = benchmark_payload("slumbot-hunl", direction="down")
        path = self.root / "d.json"
        path.write_text(json.dumps(payload))
        with self.assertRaises(pack.BenchmarkError):
            pack.load_benchmark(path, "slumbot-hunl")

    def test_missing_primary_condition_in_tuned_rejected(self):
        payload = benchmark_payload("slumbot-hunl")
        payload["tuned"] = {"scaffolded": 1.0}
        path = self.root / "p.json"
        path.write_text(json.dumps(payload))
        with self.assertRaises(pack.BenchmarkError) as ctx:
            pack.load_benchmark(path, "slumbot-hunl")
        self.assertIn("primary condition", str(ctx.exception))

    def test_nonfinite_and_boolean_values_rejected(self):
        for bad in (float("nan"), float("inf"), True, "9.0", None):
            payload = benchmark_payload("slumbot-hunl")
            payload["tuned"] = {"raw": bad}
            path = self.root / "n.json"
            path.write_text(json.dumps(payload))
            with self.assertRaises(pack.BenchmarkError):
                pack.load_benchmark(path, "slumbot-hunl")

    def test_custom_primary_condition_is_honoured(self):
        parsed = {"pokerbench-suite": benchmark_payload(
            "pokerbench-suite", primary="tracker_assisted",
            base=8.0, tuned=6.0)}
        report = self._report(pack.evaluate_gates(parsed, {}), "pokerbench-suite")
        self.assertTrue(report["passed"])
        self.assertEqual(report["primary_condition"], "tracker_assisted")


class TestBundleAssembly(Base):
    def stage(self, **overrides):
        root = self.tmp
        self.adapter = make_adapter(root)
        self.gguf = root / "poker.gguf"
        self.gguf.write_bytes(b"GGUF" * 256)
        self.verification = root / "conversion-verification.json"
        self.verification.write_text(json.dumps(
            {"checks": 289, "largest_relative_error": 0.0009, "layers": 24}))
        self.benchmarks = passing_benchmarks(root)
        manifest = root / "training-manifest.json"
        manifest.write_text(json.dumps({
            "dataset": "runs/inkling-sleep-v1",
            "train_examples": 900,
            "dev_examples": 100,
            "leakage_check": {"disjoint_from_benchmarks": True},
        }))
        kwargs = dict(
            gguf=self.gguf,
            verification=self.verification,
            benchmark_paths=self.benchmarks,
            training_manifest=manifest,
            base_gguf_sha256="47ab19d1" * 8,
            author="poker project",
        )
        kwargs.update(overrides)
        self.out = root / "stage"
        return pack.assemble(self.adapter, self.out, **kwargs)

    def expected_files(self, with_gguf=True):
        names = [
            "README.md", "LICENSE", "NOTICE", "SHA256SUMS.json",
            "release-metadata.json", "training-data-manifest.json",
            "adapter/adapter_config.json", "adapter/adapter_model.safetensors",
        ] + [f"benchmarks/{gate}.json" for gate in GATES]
        if with_gguf:
            names.extend(["poker.gguf", "conversion-verification.json"])
        return names

    def test_full_bundle_contains_every_artifact(self):
        summary = self.stage()
        for name in self.expected_files():
            self.assertTrue((self.out / name).is_file(), name)
        # Benchmark files are staged under canonical gate ids.
        for gate in GATES:
            data = json.loads((self.out / "benchmarks" / f"{gate}.json").read_text())
            self.assertEqual(data["benchmark"], gate)

    def test_release_ready_metadata(self):
        summary = self.stage()
        metadata = json.loads((self.out / "release-metadata.json").read_text())
        self.assertTrue(metadata["release_ready"])
        self.assertEqual(metadata["not_release_ready_reasons"], [])
        self.assertTrue(metadata["no_auto_upload"])
        self.assertEqual(metadata["base_model"], pack.BASE_MODEL_ID)
        self.assertEqual(metadata["adapter"]["r"], 16)
        self.assertTrue(metadata["conversion_verified"])
        datetime_text = metadata["generated_at"]
        self.assertRegex(datetime_text, r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+00:00$")

    def test_sha256_manifest_covers_every_file_except_itself(self):
        summary = self.stage()
        manifest = json.loads((self.out / "SHA256SUMS.json").read_text())
        staged = sorted(
            str(p.relative_to(self.out)) for p in self.out.rglob("*")
            if p.is_file() and p.name != "SHA256SUMS.json")
        self.assertEqual(sorted(manifest), staged)
        for name, digest in manifest.items():
            self.assertEqual(pack.sha256_file(self.out / name), digest)
        self.assertNotIn("SHA256SUMS.json", manifest)

    def test_sha256_manifest_detects_tampering(self):
        summary = self.stage()
        manifest_path = self.out / "SHA256SUMS.json"
        original = json.loads(manifest_path.read_text())
        (self.out / "benchmarks" / "slumbot-hunl.json").write_text("{}")
        recomputed = {
            str(p.relative_to(self.out)): pack.sha256_file(p)
            for p in self.out.rglob("*")
            if p.is_file() and p.name != "SHA256SUMS.json"}
        self.assertNotEqual(original["benchmarks/slumbot-hunl.json"],
                            recomputed["benchmarks/slumbot-hunl.json"])
        self.assertEqual(
            original["adapter/adapter_model.safetensors"],
            recomputed["adapter/adapter_model.safetensors"])

    def test_adapter_files_are_copied_byte_for_byte(self):
        summary = self.stage()
        self.assertEqual(
            (self.out / "adapter" / "adapter_model.safetensors").read_bytes(),
            (self.adapter / "adapter_model.safetensors").read_bytes())

    def test_attribution_files(self):
        summary = self.stage()
        notice = (self.out / "NOTICE").read_text()
        self.assertIn("Thinking Machines Lab", notice)
        self.assertIn("Inkling-2-Mini", notice)
        self.assertIn("Apache License", notice)
        self.assertIn(pack.BASE_MODEL_URL, notice)
        license_text = (self.out / "LICENSE").read_text()
        self.assertTrue(license_text.lstrip().startswith("Apache License"))
        self.assertIn("Version 2.0, January 2004", license_text)

    def test_readme_passing_banner_and_sections(self):
        summary = self.stage()
        readme = summary["readme"]
        self.assertIn("STATUS: RELEASE READY", readme)
        self.assertNotIn("NOT RELEASE READY", readme)
        meta = pack.parse_frontmatter(readme)
        self.assertEqual(meta["license"], "apache-2.0")
        self.assertEqual(meta["library_name"], "peft")
        self.assertIn("gguf", meta["tags"])
        for section in ("## Benchmark results", "## Release gates",
                        "## Training data provenance and zero-leakage guarantee",
                        "## Known limitations", "## Local inference",
                        "llama-server", "PeftModel.from_pretrained"):
            self.assertIn(section, readme)
        for condition in ("raw", "scaffolded", "tracker-assisted"):
            self.assertIn(condition, readme)
        self.assertIn("leakage_check.disjoint_from_benchmarks: True", readme)
        self.assertIn("47ab19d1" * 8, readme)

    def test_readme_not_release_ready_when_gate_missing(self):
        paths = passing_benchmarks(self.tmp)
        del paths["slumbot-hunl"]
        adapter = make_adapter(self.tmp)
        out = self.tmp / "partial-stage"
        summary = pack.assemble(adapter, out, benchmark_paths=paths)
        self.assertIn("STATUS: NOT RELEASE READY", summary["readme"])
        self.assertIn("Slumbot HUNL", summary["readme"])
        metadata = json.loads((out / "release-metadata.json").read_text())
        self.assertFalse(metadata["release_ready"])
        self.assertEqual(len(metadata["not_release_ready_reasons"]), 1)
        self.assertIn("slumbot-hunl", metadata["not_release_ready_reasons"][0])

    def test_adapter_only_bundle_without_gguf(self):
        paths = passing_benchmarks(self.tmp)
        adapter = make_adapter(self.tmp)
        out = self.tmp / "adapter-only"
        summary = pack.assemble(adapter, out, benchmark_paths=paths)
        for name in self.expected_files(with_gguf=False):
            if name == "training-data-manifest.json":
                continue  # no manifest passed in this scenario
            self.assertTrue((out / name).is_file(), name)
        metadata = json.loads((out / "release-metadata.json").read_text())
        self.assertIsNone(metadata["gguf"])
        self.assertFalse(metadata["conversion_verified"])
        self.assertIn("PeftModel", summary["readme"])

    def test_gguf_without_verification_rejected(self):
        paths = passing_benchmarks(self.tmp)
        adapter = make_adapter(self.tmp)
        with self.assertRaises(pack.ReleaseError) as ctx:
            pack.assemble(adapter, self.tmp / "out", gguf=self.tmp / "poker.gguf",
                          benchmark_paths=paths)
        self.assertIn("together", str(ctx.exception))

    def test_verification_without_gguf_rejected(self):
        paths = passing_benchmarks(self.tmp)
        adapter = make_adapter(self.tmp)
        verification = self.tmp / "conversion-verification.json"
        verification.write_text("{}")
        with self.assertRaises(pack.ReleaseError):
            pack.assemble(adapter, self.tmp / "out",
                          verification=verification, benchmark_paths=paths)

    def test_missing_safetensors_rejected(self):
        adapter = make_adapter(self.tmp)
        (adapter / "adapter_model.safetensors").unlink()
        with self.assertRaises(pack.ReleaseError) as ctx:
            pack.assemble(adapter, self.tmp / "out")
        self.assertIn("adapter_model.safetensors", str(ctx.exception))

    def test_empty_safetensors_rejected(self):
        adapter = make_adapter(self.tmp)
        (adapter / "adapter_model.safetensors").write_bytes(b"")
        with self.assertRaises(pack.ReleaseError):
            pack.assemble(adapter, self.tmp / "out")

    def test_non_lora_adapter_rejected(self):
        adapter = make_adapter(self.tmp, peft_type="PREFIX_TUNING")
        with self.assertRaises(pack.ReleaseError) as ctx:
            pack.assemble(adapter, self.tmp / "out")
        self.assertIn("LORA", str(ctx.exception))

    def test_adapter_config_missing_rank_rejected(self):
        adapter = make_adapter(self.tmp)
        (adapter / "adapter_config.json").write_text(
            json.dumps({"peft_type": "LORA", "lora_alpha": 32}))
        with self.assertRaises(pack.ReleaseError) as ctx:
            pack.assemble(adapter, self.tmp / "out")
        self.assertIn("'r'", str(ctx.exception))

    def test_unreadable_adapter_config_rejected(self):
        adapter = make_adapter(self.tmp)
        (adapter / "adapter_config.json").write_text("{oops")
        with self.assertRaises(pack.ReleaseError):
            pack.assemble(adapter, self.tmp / "out")

    def test_missing_benchmark_file_fails_closed(self):
        adapter = make_adapter(self.tmp)
        paths = passing_benchmarks(self.tmp)
        paths["slumbot-hunl"] = self.tmp / "nope" / "missing.json"
        with self.assertRaises(pack.ReleaseError) as ctx:
            pack.assemble(adapter, self.tmp / "out", benchmark_paths=paths)
        self.assertIn("slumbot-hunl", str(ctx.exception))

    def test_nonempty_output_directory_rejected(self):
        adapter = make_adapter(self.tmp)
        out = self.tmp / "occupied"
        out.mkdir()
        (out / "keep.txt").write_text("do not clobber")
        with self.assertRaises(pack.ReleaseError) as ctx:
            pack.assemble(adapter, out)
        self.assertIn("not empty", str(ctx.exception))

    def test_training_manifest_missing_rejected(self):
        adapter = make_adapter(self.tmp)
        with self.assertRaises(pack.ReleaseError) as ctx:
            pack.assemble(adapter, self.tmp / "out",
                          training_manifest=self.tmp / "absent.json")
        self.assertIn("manifest not found", str(ctx.exception))


class TestCheckGatesCli(Base):
    def check(self, *paths):
        argv = ["--check-gates"]
        for flag, path in paths:
            argv.extend([flag, str(path)])
        return pack.main(argv)

    def test_exit_zero_when_all_gates_pass(self):
        root = self.tmp / "inputs"
        root.mkdir()
        paths = passing_benchmarks(root)
        code = self.check(
            ("--benchmark-rust", paths["rust-6max-varied-switching"]),
            ("--benchmark-pokerbench", paths["pokerbench-suite"]),
            ("--benchmark-slumbot", paths["slumbot-hunl"]),
        )
        self.assertEqual(code, 0)

    def test_exit_two_when_gate_missing(self):
        root = self.tmp / "inputs"
        root.mkdir()
        paths = passing_benchmarks(root)
        code = self.check(
            ("--benchmark-rust", paths["rust-6max-varied-switching"]),
            ("--benchmark-pokerbench", paths["pokerbench-suite"]),
        )
        self.assertEqual(code, 2)

    def test_exit_two_lists_missing_and_failed_gates(self):
        import io
        from contextlib import redirect_stdout
        root = self.tmp / "inputs"
        root.mkdir()
        paths = passing_benchmarks(root)
        worse = write_benchmark(root, "pokerbench-suite",
                                name="worse.json", direction="maximize",
                                base=0.55, tuned=0.4)
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = self.check(
                ("--benchmark-rust", paths["rust-6max-varied-switching"]),
                ("--benchmark-slumbot", paths["slumbot-hunl"]),
            )
        self.assertEqual(code, 2)
        self.assertIn("PokerBench test suite", buf.getvalue())
        self.assertIn("missing", buf.getvalue())
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = self.check(
                ("--benchmark-rust", paths["rust-6max-varied-switching"]),
                ("--benchmark-pokerbench", worse),
                ("--benchmark-slumbot", paths["slumbot-hunl"]),
            )
        self.assertEqual(code, 2)
        self.assertIn("did not beat", buf.getvalue())

    def test_exit_two_with_no_benchmarks_at_all(self):
        self.assertEqual(self.check(), 2)

    def test_exit_two_on_unreadable_benchmark(self):
        bad = self.tmp / "bad.json"
        bad.write_text("{")
        self.assertEqual(self.check(("--benchmark-slumbot", bad)), 2)

    def test_assemble_cli_smoke(self):
        import io
        from contextlib import redirect_stdout
        root = self.tmp
        adapter = make_adapter(root)
        paths = passing_benchmarks(root)
        out = root / "cli-stage"
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = pack.main([
                "--adapter", str(adapter), "--output", str(out),
                *[str(x) for pair in (
                    ("--benchmark-rust", paths["rust-6max-varied-switching"]),
                    ("--benchmark-pokerbench", paths["pokerbench-suite"]),
                    ("--benchmark-slumbot", paths["slumbot-hunl"]),
                ) for x in pair],
            ])
        self.assertEqual(code, 0)
        self.assertIn("staged release bundle", buf.getvalue())
        self.assertTrue((out / "SHA256SUMS.json").is_file())

    def test_assemble_cli_bad_input_exit_one(self):
        adapter = make_adapter(self.tmp)
        (adapter / "adapter_model.safetensors").unlink()
        self.assertEqual(
            pack.main(["--adapter", str(adapter),
                       "--output", str(self.tmp / "out")]), 1)


if __name__ == "__main__":
    unittest.main()
