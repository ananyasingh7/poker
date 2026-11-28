#!/usr/bin/env python3
"""Unit tests for the hard operational guardrails in training_guard.py.

Covers:
- the 23:30-05:30 training window at every edge second
  (23:29:59, 23:30:00, 00:00:00, 03:00:00, 05:29:59, 05:30:00, 12:00:00)
- seconds_until_training_window arithmetic (incl. wrap-around)
- require_training_window raising / not raising
- require_local_endpoint rejecting remote hosts and accepting local ones
- require_free_tinker_model rejecting non-`:free` model names
- require_zero_cost ceiling behaviour
- CLI exit codes (0 inside, 2 outside)
"""

from __future__ import annotations

import sys
import unittest
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from training_guard import (
    HARD_MAX_USD,
    in_training_window,
    main,
    require_free_tinker_model,
    require_local_endpoint,
    require_training_window,
    require_zero_cost,
    seconds_until_training_window,
)


def _at(hour: int, minute: int, second: int = 0, microsecond: int = 0) -> datetime:
    """A fixed datetime on an arbitrary date (2026-02-09, a Monday)."""
    return datetime(2026, 2, 9, hour, minute, second, microsecond)


class TestTrainingWindowEdges(unittest.TestCase):
    """The window is [23:30, 05:30): inclusive start, exclusive end."""

    def test_23_29_59_is_outside(self):
        self.assertFalse(in_training_window(_at(23, 29, 59)))

    def test_23_30_00_is_inside(self):
        self.assertTrue(in_training_window(_at(23, 30, 0)))

    def test_23_30_01_is_inside(self):
        self.assertTrue(in_training_window(_at(23, 30, 1)))

    def test_midnight_is_inside(self):
        self.assertTrue(in_training_window(_at(0, 0, 0)))

    def test_03_00_is_inside(self):
        self.assertTrue(in_training_window(_at(3, 0, 0)))

    def test_05_29_59_is_inside(self):
        self.assertTrue(in_training_window(_at(5, 29, 59)))

    def test_05_30_00_is_outside(self):
        self.assertFalse(in_training_window(_at(5, 30, 0)))

    def test_noon_is_outside(self):
        self.assertFalse(in_training_window(_at(12, 0, 0)))

    def test_23_59_59_is_inside(self):
        self.assertTrue(in_training_window(_at(23, 59, 59)))

    def test_defaults_used_when_now_is_none(self):
        # No fixed assertion on pass/fail; just exercise the code path and
        # confirm the result is a bool.
        self.assertIsInstance(in_training_window(), bool)

    def test_same_day_window_no_wrap(self):
        # A non-wrapping window still works: 09:00-17:00.
        self.assertTrue(in_training_window(_at(9, 0), start=(9, 0), end=(17, 0)))
        self.assertFalse(in_training_window(_at(17, 0), start=(9, 0), end=(17, 0)))
        self.assertFalse(in_training_window(_at(8, 59, 59), start=(9, 0), end=(17, 0)))

    def test_equal_start_end_rejected(self):
        with self.assertRaises(ValueError):
            in_training_window(_at(12, 0), start=(5, 0), end=(5, 0))


class TestSecondsUntilTrainingWindow(unittest.TestCase):
    def test_zero_inside_window(self):
        for t in (_at(23, 30, 0), _at(0, 0, 0), _at(3, 0, 0), _at(5, 29, 59)):
            self.assertEqual(seconds_until_training_window(t), 0.0)

    def test_at_12_00_next_open_is_same_day_23_30(self):
        secs = seconds_until_training_window(_at(12, 0, 0))
        self.assertEqual(secs, (23 * 60 + 30 - 12 * 60) * 60.0)  # 11.5 hours

    def test_at_10_00_next_open_is_same_day_23_30(self):
        secs = seconds_until_training_window(_at(10, 0, 0))
        self.assertEqual(secs, (23 * 60 + 30 - 10 * 60) * 60.0)  # 13.5 hours

    def test_at_23_29_59_next_open_is_one_second_later(self):
        secs = seconds_until_training_window(_at(23, 29, 59))
        self.assertAlmostEqual(secs, 1.0)

    def test_at_06_00_next_open_is_same_day_23_30(self):
        secs = seconds_until_training_window(_at(6, 0, 0))
        self.assertEqual(secs, (23 * 60 + 30 - 6 * 60) * 60.0)  # 17.5 hours

    def test_exact_seconds_precision_with_microseconds(self):
        secs = seconds_until_training_window(_at(23, 29, 59, 500000))
        self.assertAlmostEqual(secs, 0.5)

    def test_result_is_float(self):
        self.assertIsInstance(seconds_until_training_window(_at(12, 0)), float)


class TestRequireTrainingWindow(unittest.TestCase):
    def test_inside_does_not_raise(self):
        for t in (_at(23, 30, 0), _at(0, 0, 0), _at(3, 0, 0), _at(5, 29, 59)):
            require_training_window(t)  # should not raise

    def test_outside_raises_with_wait_time(self):
        for t in (_at(23, 29, 59), _at(5, 30, 0), _at(12, 0, 0)):
            with self.assertRaises(RuntimeError) as ctx:
                require_training_window(t)
            msg = str(ctx.exception)
            self.assertIn("23:30", msg)
            self.assertIn("05:30", msg)
            self.assertIn("next window opens in", msg)

    def test_message_reports_exact_wait(self):
        with self.assertRaises(RuntimeError) as ctx:
            require_training_window(_at(23, 29, 58))
        self.assertIn("00h00m02s", str(ctx.exception))


class TestRequireLocalEndpoint(unittest.TestCase):
    def test_127_0_0_1_accepted(self):
        self.assertEqual(require_local_endpoint("http://127.0.0.1:8080/v1"), "127.0.0.1")

    def test_localhost_accepted(self):
        self.assertEqual(require_local_endpoint("http://localhost:11434/api/chat"), "localhost")

    def test_ipv6_loopback_accepted(self):
        self.assertEqual(require_local_endpoint("http://[::1]:8000"), "::1")

    def test_remote_hosts_rejected(self):
        for url in (
            "https://api.openai.com/v1/chat/completions",
            "https://openrouter.ai/api/v1",
            "https://api.tinker.ai",
            "http://example.com",
            "http://10.0.0.5:8080",
            "http://192.168.1.10:8000",
        ):
            with self.assertRaises(RuntimeError, msg=url):
                require_local_endpoint(url)

    def test_subtle_local_lookalikes_rejected(self):
        for url in (
            "http://localhost.evil.com",
            "http://127.0.0.1.example.com",
            "http://0.0.0.0:8080",  # not in the allow-list
        ):
            with self.assertRaises(RuntimeError, msg=url):
                require_local_endpoint(url)

    def test_empty_url_rejected(self):
        with self.assertRaises(RuntimeError):
            require_local_endpoint("")

    def test_schemeless_url_rejected_fail_closed(self):
        # "localhost:8080" parses with hostname=None ("localhost" becomes the
        # scheme), so the guard must fail closed and reject it.
        with self.assertRaises(RuntimeError):
            require_local_endpoint("localhost:8080")


class TestRequireFreeTinkerModel(unittest.TestCase):
    def test_free_suffix_accepted_and_returned(self):
        model = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
        self.assertEqual(require_free_tinker_model(model), model)

    def test_non_free_suffixes_rejected(self):
        for model in (
            "thinkingmachines/Inkling-2-Mini",
            "thinkingmachines/Inkling-2-Mini:peft:65536",
            "gpt-4o",
            "openai/gpt-4o-mini:paid",
            "thinkingmachines/Qwen3-8B:freebie",
        ):
            with self.assertRaises(RuntimeError, msg=model):
                require_free_tinker_model(model)

    def test_whitespace_padded_free_suffix_accepted(self):
        self.assertEqual(
            require_free_tinker_model("  thinkingmachines/Inkling-2-Mini:free  "),
            "  thinkingmachines/Inkling-2-Mini:free  ",
        )

    def test_empty_and_non_string_rejected(self):
        for bad in ("", "   ", None, 123):
            with self.assertRaises(RuntimeError, msg=repr(bad)):
                require_free_tinker_model(bad)


class TestRequireZeroCost(unittest.TestCase):
    def test_at_ceiling_passes(self):
        self.assertIsNone(require_zero_cost(0.0001))

    def test_below_ceiling_passes(self):
        self.assertIsNone(require_zero_cost(0.0))
        self.assertIsNone(require_zero_cost(0.000099))

    def test_above_ceiling_raises(self):
        with self.assertRaises(RuntimeError):
            require_zero_cost(0.0002)
        with self.assertRaises(RuntimeError):
            require_zero_cost(1.0)
        with self.assertRaises(RuntimeError):
            require_zero_cost(0.01)  # one cent, still above 0.01 cents

    def test_custom_ceiling(self):
        self.assertIsNone(require_zero_cost(0.05, max_usd=0.05))
        with self.assertRaises(RuntimeError):
            require_zero_cost(0.06, max_usd=0.05)

    def test_non_numeric_raises(self):
        with self.assertRaises(RuntimeError):
            require_zero_cost("not-a-number")

    def test_hard_max_constant_is_0_0001(self):
        self.assertEqual(HARD_MAX_USD, 0.0001)


class TestCli(unittest.TestCase):
    def test_cli_inside_window_exit_zero(self):
        import training_guard as tg
        original = tg.datetime

        class _FrozenDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return _at(2, 0, 0)

        try:
            tg.datetime = _FrozenDatetime
            self.assertEqual(main(["--check-window"]), 0)
        finally:
            tg.datetime = original

    def test_cli_outside_window_exit_two(self):
        import training_guard as tg
        original = tg.datetime

        class _FrozenDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return _at(12, 0, 0)

        try:
            tg.datetime = _FrozenDatetime
            self.assertEqual(main(["--check-window"]), 2)
        finally:
            tg.datetime = original

    def test_cli_no_flag_exit_one(self):
        self.assertEqual(main([]), 1)


if __name__ == "__main__":
    unittest.main()
