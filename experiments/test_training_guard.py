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
    seconds_left_in_training_window,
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


class TestSecondsLeftInTrainingWindow(unittest.TestCase):
    """seconds_left_in_training_window: 0.0 outside, exact countdown inside."""

    def test_zero_outside_window(self):
        for t in (_at(23, 29, 59), _at(5, 30, 0), _at(12, 0, 0)):
            self.assertEqual(seconds_left_in_training_window(t), 0.0)

    def test_at_02_00_three_and_a_half_hours_left(self):
        secs = seconds_left_in_training_window(_at(2, 0, 0))
        self.assertEqual(secs, (5 * 60 + 30 - 2 * 60) * 60.0)  # 12600 s

    def test_at_23_30_six_hours_left(self):
        secs = seconds_left_in_training_window(_at(23, 30, 0))
        self.assertEqual(secs, 6 * 3600.0)  # 21600 s until 05:30 next day

    def test_at_05_29_59_one_second_left(self):
        self.assertAlmostEqual(seconds_left_in_training_window(_at(5, 29, 59)), 1.0)

    def test_same_day_window_left(self):
        secs = seconds_left_in_training_window(
            _at(10, 0, 0), start=(9, 0), end=(17, 0)
        )
        self.assertEqual(secs, 7 * 3600.0)

    def test_result_is_float(self):
        self.assertIsInstance(seconds_left_in_training_window(_at(2, 0)), float)


class TestDstAwareElapsedSeconds(unittest.TestCase):
    """Elapsed (not wall-clock) seconds across DST transitions.

    Regression: US DST spring-forward on 2026-03-08 (02:00 -> 03:00) in
    America/New_York. From Sat 2026-03-07 18:00 EST with window 09:00-17:00,
    the next opening is Sun 09:00 EDT: 14 real hours = 50,400 s away, not
    54,000 wall-clock seconds.
    """

    def _ny(self):
        try:
            from zoneinfo import ZoneInfo
            return ZoneInfo("America/New_York")
        except Exception:  # pragma: no cover - tzdata missing
            self.skipTest("zoneinfo/ZoneInfo America/New_York unavailable")

    def test_spring_forward_shortens_wait(self):
        ny = self._ny()
        now = datetime(2026, 3, 7, 18, 0, 0, tzinfo=ny)  # EST (UTC-5)
        secs = seconds_until_training_window(now, start=(9, 0), end=(17, 0))
        self.assertEqual(secs, 50400.0)  # 14h elapsed, NOT 54000

    def test_inside_same_day_window_unchanged(self):
        ny = self._ny()
        now = datetime(2026, 3, 9, 10, 0, 0, tzinfo=ny)  # EDT (UTC-4)
        self.assertAlmostEqual(
            seconds_left_in_training_window(now, start=(9, 0), end=(17, 0)),
            7 * 3600.0,
        )

    def test_fall_back_lengthens_wait(self):
        ny = self._ny()
        # US fall-back 2026-11-01 (02:00 -> 01:00). From Sat 2026-10-31
        # 18:00 EDT with window 09:00-17:00, next opening Sun 09:00 EST is
        # 16 real hours = 57,600 s, not 54,000 wall-clock seconds.
        now = datetime(2026, 10, 31, 18, 0, 0, tzinfo=ny)
        secs = seconds_until_training_window(now, start=(9, 0), end=(17, 0))
        self.assertEqual(secs, 57600.0)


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

    def test_message_reports_supplied_window_bounds(self):
        # 18:00 is outside a 09:00-17:00 window.
        with self.assertRaises(RuntimeError) as ctx:
            require_training_window(_at(18, 0), start=(9, 0), end=(17, 0))
        msg = str(ctx.exception)
        self.assertIn("09:00", msg)
        self.assertIn("17:00", msg)

    def test_default_message_reports_default_bounds(self):
        with self.assertRaises(RuntimeError) as ctx:
            require_training_window(_at(12, 0))
        msg = str(ctx.exception)
        self.assertIn("23:30", msg)
        self.assertIn("05:30", msg)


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

    def test_malformed_url_raises_runtime_error(self):
        # urlparse("http://[::1") raises ValueError internally; the guard
        # must translate that into RuntimeError, not let it escape.
        for bad_url in ("http://[::1", "http://[::1:80", "http://["):
            with self.assertRaises(RuntimeError, msg=bad_url):
                require_local_endpoint(bad_url)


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

    def test_trailing_whitespace_free_suffix_rejected(self):
        # Literal suffix check: any trailing whitespace means the name does
        # not exactly end with ':free' and must be rejected (fail closed).
        for model in ("test:free ", "  model:free", "model:free\n"):
            with self.assertRaises(RuntimeError, msg=repr(model)):
                require_free_tinker_model(model)

    def test_exact_free_suffix_accepted(self):
        self.assertEqual(require_free_tinker_model("model:free"), "model:free")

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

    def test_nonfinite_estimate_raises(self):
        # NaN compares false under '>', so a NaN estimate must be rejected
        # explicitly rather than silently passing the ceiling check.
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(RuntimeError, msg=repr(bad)):
                require_zero_cost(bad)

    def test_nonfinite_ceiling_raises(self):
        # require_zero_cost(1.0, float("nan")) must NOT succeed.
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(RuntimeError, msg=repr(bad)):
                require_zero_cost(1.0, max_usd=bad)

    def test_both_nonfinite_raises(self):
        with self.assertRaises(RuntimeError):
            require_zero_cost(float("nan"), max_usd=float("nan"))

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

    def test_cli_inside_window_reports_correct_close_countdown(self):
        # Regression: at 02:00 the window closes in 3h30m, NOT 00h00m00s.
        import io
        from contextlib import redirect_stdout

        import training_guard as tg
        original = tg.datetime

        class _FrozenDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return _at(2, 0, 0)

        try:
            tg.datetime = _FrozenDatetime
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = main(["--check-window"])
            self.assertEqual(code, 0)
            self.assertIn("closes in 03h30m00s", buf.getvalue())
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
