#!/usr/bin/env python3
"""Hard operational guardrails for the poker project.

Two non-negotiable rules imposed by the human:

1. ZERO spend above 0.01 cents ($0.0001) without explicit human approval.
   Any paid API/model call must be fenced by :func:`require_zero_cost` and
   paid/hosted model names must be fenced by :func:`require_free_tinker_model`.

2. Fine-tuning sessions with Thinking Labs / Tinker / the local LLM may run
   ONLY between 11:30 PM and 5:30 AM local time (23:30 inclusive through
   05:30 exclusive). Enforced via :func:`in_training_window`,
   :func:`seconds_until_training_window` and :func:`require_training_window`.

This module is import-only (stdlib) and side-effect free, so it can be
imported at the top of any training / overnight script to guarantee the
guardrails execute before any spend or out-of-window run can start.

CLI usage::

    python experiments/training_guard.py --check-window
    # exit code 0  -> inside the training window, OK to fine-tune
    # exit code 2  -> outside the window, fine-tuning must wait
"""

from __future__ import annotations

import argparse
import math
import sys
from datetime import datetime, time, timedelta, timezone
from typing import Tuple
from urllib.parse import urlparse

__all__ = [
    "require_free_tinker_model",
    "require_local_endpoint",
    "require_zero_cost",
    "in_training_window",
    "seconds_until_training_window",
    "require_training_window",
]

# The hard ceiling from the human: 0.01 cents = $0.0001.
HARD_MAX_USD = 0.0001

# Default training window: 23:30 local through 05:30 local (exclusive).
DEFAULT_WINDOW_START = (23, 30)
DEFAULT_WINDOW_END = (5, 30)


# ---------------------------------------------------------------------------
# Cost guards
# ---------------------------------------------------------------------------

def require_free_tinker_model(model_name: str) -> str:
    """Validate that a Tinker/Thinking Labs model reference is explicitly free.

    A model is considered free only when its name *explicitly* ends with
    ``:free`` (e.g. ``thinkingmachines/Inkling-2-Mini:peft:65536:free``).
    Anything else is treated as potentially billable and is refused.

    Returns the validated model name, or raises :class:`RuntimeError`.
    """
    if not isinstance(model_name, str) or not model_name.strip():
        raise RuntimeError(
            "Cost guard: a Tinker/Thinking Labs model name is required. "
            "Refusing to proceed without an explicit model reference."
        )
    # Literal suffix check: no stripping on the suffix test, so "...:free "
    # (trailing space) is rejected too. Any surrounding whitespace makes the
    # name non-canonical and is likewise rejected — fail closed on anything
    # that is not exactly a ':free'-suffixed model reference.
    if not model_name.endswith(":free") or model_name != model_name.strip():
        raise RuntimeError(
            f"Cost guard: model '{model_name}' does not end with ':free'. "
            "Only explicitly-free Tinker models may be used without human "
            "approval (human rule zsh.0001: zero spend > $0.0001)."
        )
    return model_name


def require_local_endpoint(url: str) -> str:
    """Validate that a service URL points at the local machine only.

    Accepts hostnames ``127.0.0.1``, ``localhost``, or ``::1``. Any remote
    hostname (e.g. ``api.openai.com``, ``openrouter.ai``) is refused, since
    remote calls can incur spend and must never happen unattended.

    Returns the validated hostname, or raises :class:`RuntimeError`.
    """
    if not isinstance(url, str) or not url.strip():
        raise RuntimeError(
            "Cost guard: a service URL is required. "
            "Refusing to proceed without an explicit endpoint."
        )
    try:
        parsed = urlparse(url.strip())
    except ValueError as exc:
        # Malformed URLs (e.g. "http://[::1") must fail closed, not crash
        # with a raw ValueError from the parser.
        raise RuntimeError(
            f"Cost guard: endpoint '{url}' could not be parsed as a URL; "
            "refusing to proceed. Only local endpoints (127.0.0.1, "
            "localhost, ::1) are permitted without human approval."
        ) from exc
    hostname = (parsed.hostname or "").lower()
    if hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise RuntimeError(
            f"Cost guard: endpoint '{url}' is not a local endpoint "
            "(host must be 127.0.0.1, localhost, or ::1). Remote calls may "
            "incur spend and require explicit human approval (zsh.0001)."
        )
    return hostname


def require_zero_cost(estimated_usd: float, max_usd: float = HARD_MAX_USD) -> None:
    """Reject any run whose estimated cost exceeds the zero-spend ceiling.

    The default ceiling is $0.0001 (0.01 cents). Anything above it must be
    approved by the human before proceeding. Non-finite values (NaN, +-inf)
    are rejected outright: a NaN comparison is never greater-than, so a
    non-finite estimate or ceiling must never silently pass.
    """
    try:
        cost = float(estimated_usd)
        ceiling = float(max_usd)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"Cost guard: non-numeric cost estimate {estimated_usd!r}."
        ) from exc
    if not (math.isfinite(cost) and math.isfinite(ceiling)):
        raise RuntimeError(
            f"Cost guard: non-finite cost estimate or ceiling "
            f"(estimate={estimated_usd!r}, ceiling={max_usd!r}). "
            "Refusing to proceed without a finite, auditable estimate."
        )
    if cost > ceiling:
        raise RuntimeError(
            f"Cost guard: estimated spend ${cost:.6f} exceeds the "
            f"zero-spend ceiling ${ceiling:.6f} (0.01 cents). "
            "Explicit human approval is required before this run."
        )


# ---------------------------------------------------------------------------
# Training-window guard (23:30 -> 05:30, overnight wrap-around)
# ---------------------------------------------------------------------------

def _window_bounds(
    start: Tuple[int, int], end: Tuple[int, int]
) -> Tuple[time, time]:
    start_t = time(start[0], start[1])
    end_t = time(end[0], end[1])
    if start_t == end_t:
        raise ValueError("Training window start and end must not be equal.")
    return start_t, end_t


def in_training_window(
    now: datetime | None = None,
    start: Tuple[int, int] = DEFAULT_WINDOW_START,
    end: Tuple[int, int] = DEFAULT_WINDOW_END,
) -> bool:
    """Return True iff ``now`` is inside [start, end) with midnight wrap.

    The default window is 23:30 inclusive through 05:30 exclusive. Handles
    the overnight wrap-around correctly: 23:29:59 is outside, 23:30:00
    inside, 05:29:59 inside, 05:30:00 outside.
    """
    moment = now or datetime.now()
    start_t, end_t = _window_bounds(start, end)
    current = moment.time()

    if start_t < end_t:
        # Same-day window, e.g. 09:00 -> 17:00.
        return start_t <= current < end_t
    # Overnight window: wraps across midnight.
    return current >= start_t or current < end_t


def seconds_until_training_window(
    now: datetime | None = None,
    start: Tuple[int, int] = DEFAULT_WINDOW_START,
    end: Tuple[int, int] = DEFAULT_WINDOW_END,
) -> float:
    """Seconds until the next training window opens (0.0 if already inside).

    When outside the window, returns the exact number of seconds until the
    next ``start`` boundary. Handles wrap-around: at 12:00 the next start is
    23:30 the same day; at 10:00 the next start is also 23:30 the same day;
    only when ``now`` is past 23:30 does the next start roll to tomorrow.

    If ``now`` is timezone-aware (e.g. constructed with ``ZoneInfo``), the
    result is *elapsed* real time: DST transitions between ``now`` and the
    next opening are accounted for (a spring-forward hour shortens the
    wait, a fall-back hour lengthens it).
    """
    moment = now or datetime.now()
    if in_training_window(moment, start, end):
        return 0.0

    start_t, _ = _window_bounds(start, end)
    return _seconds_until_boundary(moment, start_t)


def _seconds_until_boundary(moment: datetime, target: time) -> float:
    """Elapsed seconds until the next wall-clock ``target`` after ``moment``.

    Works for naive and aware datetimes alike. For aware datetimes the
    subtraction is over absolute instants, so DST transitions are honored.
    """
    # Candidate: target time today (same date as ``moment``).
    candidate = moment.replace(
        hour=target.hour, minute=target.minute, second=0, microsecond=0
    )
    if candidate <= moment:
        # Today's target already passed -> the next occurrence is tomorrow.
        # timedelta arithmetic advances the wall clock and keeps the zone;
        # the offset for the new wall time is recomputed, so this stays
        # correct across DST transitions.
        candidate += timedelta(days=1)
    if moment.tzinfo is None:
        # Naive datetimes carry no offset information: wall-clock arithmetic
        # is the only meaningful measure.
        return (candidate - moment).total_seconds()
    # Aware datetimes: Python ignores a shared tzinfo object when subtracting
    # or comparing, so naive subtraction would yield wall-clock time and be
    # wrong across DST transitions. Convert both instants to UTC first, then
    # subtract: the result is true elapsed time (a spring-forward hour
    # shortens the wait, a fall-back hour lengthens it).
    utc = timezone.utc
    return (candidate.astimezone(utc) - moment.astimezone(utc)).total_seconds()


def seconds_left_in_training_window(
    now: datetime | None = None,
    start: Tuple[int, int] = DEFAULT_WINDOW_START,
    end: Tuple[int, int] = DEFAULT_WINDOW_END,
) -> float:
    """Seconds remaining until the training window closes (0.0 if outside).

    The window closes at the next ``end`` boundary strictly after ``now``;
    for the overnight window at 23:30 that is 05:30 the following morning.
    DST-aware for timezone-aware inputs, like
    :func:`seconds_until_training_window`.
    """
    moment = now or datetime.now()
    if not in_training_window(moment, start, end):
        return 0.0
    _, end_t = _window_bounds(start, end)
    return _seconds_until_boundary(moment, end_t)


def require_training_window(
    now: datetime | None = None,
    start: Tuple[int, int] = DEFAULT_WINDOW_START,
    end: Tuple[int, int] = DEFAULT_WINDOW_END,
) -> None:
    """Raise :class:`RuntimeError` unless we are inside the training window.

    The error message tells the operator exactly when the next window opens,
    so an overnight runner can sleep and retry.
    """
    moment = now or datetime.now()
    if in_training_window(moment, start, end):
        return
    wait = seconds_until_training_window(moment, start, end)
    hours, remainder = divmod(wait, 3600)
    minutes, seconds = divmod(remainder, 60)
    window_start = f"{start[0]:02d}:{start[1]:02d}"
    window_end = f"{end[0]:02d}:{end[1]:02d}"
    raise RuntimeError(
        "Training-window guard: fine-tuning sessions with Thinking Labs / "
        "Tinker / the local LLM may only run between "
        f"{window_start} and {window_end} local "
        f"time. Current local time is {moment.strftime('%Y-%m-%d %H:%M:%S')}; "
        f"next window opens in {int(hours):02d}h{int(minutes):02d}m"
        f"{int(seconds):02d}s."
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Check whether the current local time is inside the "
            "23:30-05:30 fine-tuning window."
        )
    )
    parser.add_argument(
        "--check-window",
        action="store_true",
        help="Exit 0 if inside the training window, 2 if outside.",
    )
    args = parser.parse_args(argv)

    if not args.check_window:
        parser.print_help()
        return 1

    now = datetime.now()
    window = "23:30-05:30"
    if in_training_window(now):
        wait = seconds_left_in_training_window(now)
        hours, remainder = divmod(wait, 3600)
        minutes, seconds = divmod(remainder, 60)
        print(
            f"INSIDE training window ({window} local). "
            f"Window closes in {int(hours):02d}h{int(minutes):02d}m"
            f"{int(seconds):02d}s. Fine-tuning permitted."
        )
        return 0
    wait = seconds_until_training_window(now)
    hours, remainder = divmod(wait, 3600)
    minutes, seconds = divmod(remainder, 60)
    print(
        f"OUTSIDE training window (23:30-05:30 local). "
        f"Next window opens in {int(hours):02d}h{int(minutes):02d}m"
        f"{int(seconds):02d}s. Fine-tuning NOT permitted now.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    sys.exit(main())
