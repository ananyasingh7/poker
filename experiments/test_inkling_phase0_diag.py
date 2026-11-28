"""Offline tests for the local Phase 0 benchmark."""

from contextlib import contextmanager, redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import inkling_phase0_diag as diag


ANSWER = {"cards": ["As", "2d", "3h", "4c", "5s"], "category": "straight"}
WHEEL = diag.make_case("best_five", 0, ANSWER["cards"], ["9h", "Td"])


class ExtractionTests(unittest.TestCase):
    def test_plain_fenced_and_tagged_answers(self):
        output = json.dumps(ANSWER)
        for content in (
            output, f"\x60\x60\x60json\n{output}\n\x60\x60\x60",
            f'<think>Consider {{"category":"flush"}}.</think>\n{output}',
            f'Discard {{"category":"flush"}}.</think>\n{output}',
            f'First {{ "category": "high_card" }} then {output}',
        ):
            with self.subTest(content=content):
                self.assertEqual(diag.extract_final_json(content), ANSWER)

    def test_prefilled_content_can_include_or_omit_opening_brace(self):
        output = json.dumps(ANSWER)
        for content in (output, output[1:]):
            self.assertEqual(diag.extract_final_json(content, prefilled=True), ANSWER)
        self.assertIsNone(diag.extract_final_json(output[1:]))

    def test_no_valid_final_object(self):
        for content in (
            None, "", '<think>{"category":"straight"}', '{"category":"straight"',
            '<think>{"category":"straight"}</think>', '[{"category":"straight"}]',
            '<think>done</think><think>{"category":"straight"}',
        ):
            with self.subTest(content=content):
                self.assertIsNone(diag.extract_final_json(content))

    def test_nested_values_and_braces_inside_strings(self):
        value = {"nested": {"x": "}"}, "detail": "{"}
        self.assertEqual(diag.extract_final_json(json.dumps(value)), value)

    def test_response_scoring_uses_content_and_reports_usage(self):
        reply = {
            "choices": [{"finish_reason": "stop", "message": {
                "content": json.dumps(ANSWER),
                "reasoning_content": '{"category":"pair"}',
            }}],
            "usage": {
                "prompt_tokens": 123, "completion_tokens": 45, "total_tokens": 168,
                "completion_tokens_details": {"reasoning_tokens": 20},
            },
        }
        arm = diag.STRAIGHT_ARMS["base_low"]
        with patch.object(diag, "local_json", return_value=reply) as call:
            row = diag.straight_result(WHEEL, arm, 9934, 10, 100)
        self.assertTrue(row["fully_correct"])
        self.assertEqual(row["tokens"], {"prompt_tokens": 123, "completion_tokens": 45, "total_tokens": 168})
        self.assertEqual(row["reasoning_tokens"], 20)
        self.assertGreaterEqual(row["latency_ms"], 0)
        self.assertEqual(call.call_args.args[:3], (9934, "/v1/chat/completions", 10))

        reply["choices"][0]["finish_reason"] = "length"
        with patch.object(diag, "local_json", return_value=reply):
            row = diag.straight_result(WHEEL, arm, 9934, 10, 100)
        self.assertFalse(row["category_correct"])
        self.assertFalse(row["valid_answer"])
        self.assertEqual(row["finish_reason"], "length")


class LocalityTests(unittest.TestCase):
    def test_loopback_origins(self):
        for url, port in (
            ("http://127.0.0.1:9934", 9934), ("http://localhost:80/", 80),
            ("http://localhost", 80), ("http://127.0.0.1:65535", 65535),
        ):
            with self.subTest(url=url):
                self.assertEqual(diag.local_port(url), port)

    def test_rejects_remote_and_ambiguous_urls(self):
        for url in (
            "https://localhost:9934", "http://api.example.com", "http://localhost.example.com",
            "http://127.0.0.1@remote.example", "http://remote.example@localhost",
            "http://localhost:0", "http://localhost:65536", "http://localhost:bad",
            "http://localhost:", "http://localhost/v1", "http://localhost?",
            "http://localhost#remote", "http://127.1", "http://[::1]", "http://0.0.0.0",
            " http://localhost", "http://localhost\n", "http://localhost%2e",
            "//localhost", "http://127.0.0.2", "http://2130706433",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                diag.local_port(url)

    def test_remote_cli_rejected_before_work(self):
        args = diag.parser().parse_args(["table-bench", "--url", "http://remote.example"])
        with patch.object(diag, "file_identity") as identity, self.assertRaises(ValueError):
            diag.run(args)
        identity.assert_not_called()

    def test_http_disables_proxies_and_redirects(self):
        with patch.object(diag, "build_opener") as build:
            build.return_value.open.return_value.__enter__.return_value.read.return_value = b'{"ok": true}'
            self.assertEqual(diag.local_json(9934, "/health", 2), {"ok": True})
        proxy, redirect = build.call_args.args
        self.assertEqual(proxy.proxies, {})
        self.assertIsNone(redirect.redirect_request(None, None, 302, None, {}, "http://remote.example"))
        request = build.return_value.open.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:9934/health")


class ScoringTests(unittest.TestCase):
    def test_frozen_development_composition(self):
        cases = diag.frozen_cases()
        self.assertEqual(len(cases), 104)
        self.assertEqual(len({(r["source"], tuple(r["board"]), tuple(r["hole"])) for r in cases}), 104)
        self.assertEqual(
            diag.Counter(r["category"] for r in cases if r["source"] == "best_five"),
            {"straight": 20, "high_card": 20},
        )
        self.assertEqual(
            diag.Counter(r["category"] for r in cases if r["source"] == "session004_dev"),
            {"high_card": 16, "pair": 16, "two_pair": 12, "trips": 2, "straight": 16, "flush": 2},
        )

    def test_all_categories(self):
        examples = (
            "As Jd 8h 6c 2s", "As Ad 8h 6c 2s", "As Ad 8h 8c 2s",
            "As Ad Ah 6c 2s", "As 2d 3h 4c 5s", "As 2s 4s 6s 8s",
            "As Ad Ah 6c 6s", "As Ad Ah Ac 2s", "As 2s 3s 4s 5s",
        )
        for index, (category, cards) in enumerate(zip(diag.CATEGORIES, examples, strict=True)):
            with self.subTest(category=category):
                self.assertEqual(diag.rank_five(cards.split())[0], index)

    def test_best_five_requires_unique_dealt_cards_and_correct_kickers(self):
        case = diag.make_case("session004_dev", 2, ["Ad", "As", "Th", "7c", "2s"], ["Kd", "Kh"])
        options = [
            (["Ad", "As", "Kd", "Kh", "Th"], True),
            (["Ad", "As", "Kd", "Kh", "7c"], False),
            (["Ad", "As", "Kd", "Kd", "Th"], False),
            (["Ad", "As", "Kd", "Kh", "Qc"], False),
        ]
        for cards, exact in options:
            with self.subTest(cards=cards):
                score = diag.score_case(case, {"cards": cards, "category": "Two Pair"})
                self.assertTrue(score["category_correct"])
                self.assertEqual(score["fully_correct"], exact)

    def test_ties_in_card_selection_and_wheel_order(self):
        case = diag.make_case("best_five", 0, ["As", "2d", "3h", "4c", "5s"], ["5h", "6d"])
        alternate = {"cards": ["6d", "5h", "4c", "3h", "2d"], "category": "straight"}
        self.assertTrue(diag.score_case(case, alternate)["fully_correct"])
        self.assertFalse(diag.score_case(case, ANSWER)["best_five_correct"])

    def test_summary_counts_mistakes_and_absent_categories(self):
        row = dict(
            case=WHEEL, latency_ms=3, finish_reason="length",
            **diag.score_case(WHEEL, None),
        )
        summary = diag.straight_summary([row])
        combined = summary["by_category"]["combined"]
        self.assertEqual(combined["straight"]["total"], 1)
        self.assertEqual(combined["straight"]["category_accuracy"], 0)
        self.assertEqual(combined["straight"]["predicted_categories"], {"invalid": 1})
        self.assertIsNone(combined["flush"]["category_accuracy"])
        self.assertEqual(summary["by_category"]["session004_dev"]["straight"]["total"], 0)


class CommandTests(unittest.TestCase):
    def test_only_none_payload_prefills(self):
        for effort in ("none", "low", "medium"):
            arm = diag.Arm("base", effort)
            payload = diag.straight_payload(WHEEL, arm, 456)
            self.assertEqual(payload["chat_template_kwargs"], {
                "reasoning_effort": effort, "enable_thinking": effort != "none",
            })
            self.assertEqual(payload["max_tokens"], 456)
            self.assertEqual(payload["messages"][-1]["role"], "assistant" if effort == "none" else "user")
            if effort == "none":
                self.assertEqual(payload["messages"][-1]["content"], "{")
            self.assertEqual(set(json.loads(payload["messages"][1]["content"])), {"hole", "board"})

    def test_server_command_selects_arm_and_adapter(self):
        path = Path("a path/poker.gguf")
        base = diag.serve_command(9934, 8192, diag.Arm("base", "none"), path)
        self.assertEqual(base[1:], ["--port", "9934", "--ctx-size", "8192", "--reasoning", "off", "--effort", "none"])
        step = diag.serve_command(8080, 4096, diag.Arm("step140", "low"), path)
        self.assertEqual(step[1:], [
            "--port", "8080", "--ctx-size", "4096", "--reasoning", "on",
            "--effort", "low", "--lora", str(path),
        ])

    def test_shell_launcher_constructs_argv_with_env_and_cli_overrides(self):
        with TemporaryDirectory(dir=diag.ROOT) as directory:
            root = Path(directory)
            server, base, adapter = [root / name for name in ("fake server", "base.gguf", "step 140.gguf")]
            server.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n")
            server.chmod(0o700)
            base.touch()
            adapter.touch()
            env = {
                "PATH": os.defpath, "LLAMA_SERVER": str(server), "INKLING_BASE": str(base),
                "INKLING_EFFORT": "low", "INKLING_PORT": "9930",
            }
            result = subprocess.run(
                [diag.LAUNCHER, "--effort", "medium", "--port", "9931", "--ctx-size", "4096", "--lora", adapter],
                cwd=root, env=env, check=True, capture_output=True, text=True,
            )
            args = result.stdout.splitlines()
            self.assertIn("--jinja", args)
            args.remove("--jinja")
            argv = dict(zip(args[::2], args[1::2], strict=True))
            self.assertEqual(argv["-m"], str(base))
            self.assertEqual(argv["--host"], "127.0.0.1")
            self.assertEqual(argv["--port"], "9931")
            self.assertEqual(argv["--ctx-size"], "4096")
            self.assertEqual(argv["--lora"], str(adapter))
            self.assertEqual(argv["--reasoning"], "on")
            self.assertEqual(json.loads(argv["--chat-template-kwargs"]), {"reasoning_effort": "medium"})
            env.pop("INKLING_EFFORT")
            env.pop("INKLING_PORT")
            default = subprocess.run([diag.LAUNCHER], env=env, check=True, capture_output=True, text=True)
            args = default.stdout.splitlines()
            args.remove("--jinja")
            argv = dict(zip(args[::2], args[1::2], strict=True))
            self.assertEqual(argv["--port"], "9934")
            self.assertEqual(argv["--ctx-size"], "8192")
            self.assertEqual(argv["--reasoning"], "off")
            self.assertNotIn("--lora", argv)

    def test_rust_config_covers_recommended_matrix(self):
        for name, arm in diag.TABLE_ARMS.items():
            with self.subTest(arm=name):
                config = diag.table_config(arm, 24, "http://localhost:8100", 12, 2048, 60000)
                self.assertEqual(config["local_port"], 8100)
                self.assertEqual(config["seed"], 24)
                self.assertNotIn("reasoning_effort", config)
                self.assertEqual(config["reasoning_enabled"], "_low_" in name)
                self.assertEqual(config["local_json_prefill"], "_none_" in name)
                self.assertEqual(config["memory"], "stats" if "tracker" in name else "none")
                self.assertEqual(config["scaffold"], "features" if "facts" in name else "none")

        self.assertEqual(diag.table_command("poker-lab", "config.json", "a run"), [
            "poker-lab", "openrouter", "config.json", "a run",
        ])

    def test_seed_parsing_and_defaults(self):
        self.assertEqual(diag.seed_list("21..23, 39"), [21, 22, 23, 39])
        self.assertEqual(diag.parser().parse_args(["table-bench"]).seeds, list(range(21, 41)))
        for value in ("23..21", "21..23,22", "-1", "0..10000", "18446744073709551616"):
            with self.subTest(value=value), self.assertRaises(diag.argparse.ArgumentTypeError):
                diag.seed_list(value)


class ResumeTests(unittest.TestCase):
    def test_journal_recovers_partial_write_and_rejects_wrong_seed(self):
        entry = json.dumps({"arm": "base", "seed": 5, "index": 0}).encode() + b"\n"
        stream = io.BytesIO(entry + b'{"arm":"ba')
        self.assertEqual(list(diag.read_journal(stream, {"base"}, [5, 6])), [("base", 0)])
        self.assertEqual(stream.getvalue(), entry)
        with self.assertRaisesRegex(ValueError, "differs from manifest"):
            diag.read_journal(io.BytesIO(entry), {"base"}, [6])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            diag.read_journal(io.BytesIO(entry * 2), {"base"}, [5])

    def test_interrupted_run_replays_only_pending_cases_and_checks_design(self):
        @contextmanager
        def fake_server(*unused):
            yield

        def result(case, *unused):
            return dict(case=case, **diag.score_case(case, ANSWER), latency_ms=5, finish_reason="stop")

        second = dict(WHEEL, group=1)
        with TemporaryDirectory(dir=diag.ROOT) as directory:
            root = Path(directory)
            args = diag.parser().parse_args([
                "straights", "--arms", "base_none", "--out", str(root),
                "--base", str(root / "base"), "--server", str(root / "server"),
            ])
            args.base.touch()
            args.server.touch()
            with (
                patch.object(diag, "frozen_cases", return_value=[WHEEL, second]),
                patch.object(diag, "serving", fake_server),
                patch.object(diag, "straight_result", side_effect=[result(WHEEL), RuntimeError("interrupted")]),
                redirect_stdout(io.StringIO()),
                self.assertRaisesRegex(RuntimeError, "interrupted"),
            ):
                diag.run(args)

            summary = root / "straights/summary.json"
            self.assertEqual(json.loads(summary.read_text())["arms"]["base_none"]["completed"], 1)
            with (
                patch.object(diag, "frozen_cases", return_value=[WHEEL, second]),
                patch.object(diag, "serving", fake_server),
                patch.object(diag, "straight_result", side_effect=result) as run_case,
                redirect_stdout(io.StringIO()),
            ):
                diag.run(args)
                diag.run(args)
                run_case.assert_called_once()
                self.assertEqual(run_case.call_args.args[0], second)
                args.max_tokens += 1
                with self.assertRaisesRegex(ValueError, "differs from manifest"):
                    diag.run(args)
            self.assertEqual(json.loads(summary.read_text())["arms"]["base_none"]["completed"], 2)


if __name__ == "__main__":
    unittest.main()
