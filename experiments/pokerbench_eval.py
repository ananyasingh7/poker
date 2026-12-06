#!/usr/bin/env python3
"""PokerBench (RZ412/PokerBench) dataset loader and local evaluation harness.

Phase 2 support for the Inkling poker project:

1. ``sample-train`` — build a balanced, multi-street Stage-2A SFT sample from
   the PokerBench *train* split (strictly train only), stratified across
   street (preflop/flop/turn/river) and action class, with a hard SHA-256
   prompt-deduplication guard against the test split.
2. ``eval`` — an apples-to-apples, resumable evaluation loop that scores an
   Inkling checkpoint served by a *local* OpenAI-compatible endpoint
   (localhost/127.0.0.1/::1 only, enforced via
   ``training_guard.require_local_endpoint``) on PokerBench test spots.

Metrics: exact action match, action-type match, per-street accuracy, sizing
MAE on bets/raises, request latency, and token counts.

All PokerBench labels are *single* solver actions; where a raw label carries
solver mixed frequencies (e.g. ``"Check 60%, Call 40%"``) the row is flagged
in metadata (``_is_mixed``) and only the highest-weight component is used as
the primary label for scoring, so the two cases are never silently conflated.

Reasoning traces are supported for both local serving modes: models run with
``reasoning_effort=low`` may emit ``<think>...</think>`` blocks (stripped and
kept separately as a reasoning trace), while ``reasoning_effort=none`` models
answer directly with JSON or a bare action string.

CLI usage::

    python experiments/pokerbench_eval.py sample-train \
        --input train.jsonl --test-input test.jsonl --total 4000 \
        --seed 0 --out sample_train.jsonl

    python experiments/pokerbench_eval.py eval \
        --endpoint http://127.0.0.1:8000 --model inkling-peft:free \
        --spots test.jsonl --out eval_results.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence
from urllib.parse import urlparse

# Make sibling imports work both as a script and as a plain module import.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import canonical_schema as cs  # noqa: E402
from training_guard import require_local_endpoint  # noqa: E402

__all__ = [
    "STREETS",
    "ACTION_TYPES",
    "PokerAction",
    "ActionLabel",
    "extract_prompt",
    "extract_action",
    "detect_street",
    "parse_action_label",
    "canonicalize_action",
    "prompt_hash",
    "extract_reasoning_and_action",
    "evaluate_response",
    "score_prediction",
    "load_rows",
    "load_dataset_rows",
    "normalize_row",
    "drop_overlap",
    "enforce_no_overlap",
    "allocate_quotas",
    "stratified_sample",
    "sha256_file",
    "write_manifest",
    "summarize_results",
    "LocalEvalRunner",
    "main",
]

STREETS = ("preflop", "flop", "turn", "river")
ACTION_TYPES = ("fold", "check", "call", "bet", "raise", "all_in")

# Column candidates, in priority order. PokerBench ships preflop rows keyed
# by "SHHS" (compressed hand history) and postflop rows by "prompt", with the
# gold solver label in "Action"; other keys cover common chat-format exports.
PROMPT_KEYS = ("prompt", "instruction", "input", "text", "question", "SHHS")
ACTION_KEYS = ("output", "Action", "action", "answer", "label", "response")


# ---------------------------------------------------------------------------
# Action canonicalization
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PokerAction:
    """A canonical single action: one of ACTION_TYPES plus optional sizing."""

    type: str
    amount: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "amount": self.amount}


@dataclass(frozen=True)
class ActionLabel:
    """A parsed PokerBench gold label or model prediction.

    ``is_mixed`` marks solver mixed-frequency labels (e.g. ``"Bet 60% /
    Call 40%"``); ``primary`` is always a single :class:`PokerAction` — the
    highest-weight component for mixed labels, the sole action otherwise —
    and is what scoring uses.
    """

    raw: str
    primary: PokerAction
    components: tuple[tuple[PokerAction, float], ...] = ()
    is_mixed: bool = False

    @property
    def action_class(self) -> str:
        """Stratification class: 'mixed' for frequency labels, else the type."""
        return "mixed" if self.is_mixed else self.primary.type

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw": self.raw,
            "is_mixed": self.is_mixed,
            "primary": self.primary.to_dict(),
            "components": [
                {"action": a.to_dict(), "weight": w} for a, w in self.components
            ],
        }


_ACTION_TOKEN_RE = re.compile(
    r"(fold|check|call|bet|raise|all[\s-]*in)", re.IGNORECASE
)
_NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_MIXED_SPLIT_RE = re.compile(r"\s*(?:/|,|\bor\b)\s*", re.IGNORECASE)
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.IGNORECASE | re.DOTALL)


def _parse_single_action(text: str) -> PokerAction:
    """Parse one single-action string into a :class:`PokerAction`."""
    cleaned = text.strip().rstrip(".").strip()
    if not cleaned:
        return PokerAction("unknown", None)
    match = _ACTION_TOKEN_RE.search(cleaned)
    if not match:
        return PokerAction("unknown", None)
    kind = match.group(1).lower().replace(" ", "_").replace("-", "_")
    kind = re.sub(r"_+", "_", kind)  # normalize all_in spellings
    tail = cleaned[match.end():]
    number = None
    num_match = _NUMBER_RE.search(tail)
    if num_match:
        number = float(num_match.group(0))
    if kind in ("fold", "check"):
        # Fold/check carry no meaningful sizing.
        return PokerAction(kind, None)
    return PokerAction(kind, number)


def parse_action_label(raw: Any) -> ActionLabel:
    """Parse a raw PokerBench action label into an :class:`ActionLabel`.

    Handles single actions (``"Fold"``, ``"Call 1000"``, ``"Bet 75"``,
    ``"Raise 2.5x"``, ``"All-in"``) and solver mixed-frequency labels
    (``"Check 60%, Call 40%"``). Unrecognized labels canonicalize to type
    ``unknown`` rather than crashing, so one bad row cannot kill a run.
    """
    if not isinstance(raw, str):
        raw = "" if raw is None else str(raw)
    text = raw.strip()
    matches = list(_ACTION_TOKEN_RE.finditer(text))

    if len(matches) >= 2:
        # Mixed frequency label: split into per-action segments.
        components: list[tuple[PokerAction, float]] = []
        for idx, match in enumerate(matches):
            start = match.start()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            segment = text[start:end]
            action = _parse_single_action(segment)
            # A weight is a number immediately followed by '%'. match.end()
            # indexes into the full text; rebase it onto the segment slice.
            tail = segment[match.end() - start:]
            weight = None
            for num_match in _NUMBER_RE.finditer(tail):
                after = tail[num_match.end():]
                if after.lstrip().startswith("%"):
                    weight = float(num_match.group(0))
                    break
            components.append((action, weight if weight is not None else 1.0))
        # Primary = highest weight; ties resolve to the first component.
        primary = max(components, key=lambda pair: pair[1])[0]
        return ActionLabel(
            raw=text,
            primary=primary,
            components=tuple(components),
            is_mixed=True,
        )

    return ActionLabel(raw=text, primary=_parse_single_action(text))


def canonicalize_action(raw: Any) -> PokerAction:
    """Canonicalize a raw action label to its single primary action."""
    return parse_action_label(raw).primary


# ---------------------------------------------------------------------------
# Row parsing
# ---------------------------------------------------------------------------

def _first_nonempty_str(row: dict[str, Any], keys: Sequence[str]) -> str | None:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
        if value is not None and not isinstance(value, str):
            text = str(value)
            if text.strip():
                return text
    return None


def extract_prompt(row: dict[str, Any]) -> str:
    """Extract the spot prompt/instruction text from a PokerBench row."""
    prompt = _first_nonempty_str(row, PROMPT_KEYS)
    if prompt is None:
        raise ValueError(
            f"No prompt field found in row (looked for {PROMPT_KEYS}); "
            f"available keys: {sorted(row)}"
        )
    return prompt


def extract_action(row: dict[str, Any]) -> str:
    """Extract the gold action label from a PokerBench row."""
    action = _first_nonempty_str(row, ACTION_KEYS)
    if action is None:
        raise ValueError(
            f"No action field found in row (looked for {ACTION_KEYS}); "
            f"available keys: {sorted(row)}"
        )
    return action


_STREET_RE = re.compile(r"\bpre[\s-]?flop\b", re.IGNORECASE)


def detect_street(text: str, default: str = "unknown") -> str:
    """Detect the betting street from spot text (immune to 'your turn to make a move')."""
    lowered = text.lower()
    if "the river comes" in lowered:
        return "river"
    if "the turn comes" in lowered:
        return "turn"
    if "the flop comes" in lowered:
        return "flop"
    if _STREET_RE.search(lowered) or "before the flop" in lowered:
        return "preflop"
    stripped = re.sub(r"\byour turn\b", "", lowered)
    if re.search(r"\briver\b", stripped):
        return "river"
    if re.search(r"\bturn\b", stripped):
        return "turn"
    if re.search(r"\bflop\b", stripped):
        return "flop"
    return default


def prompt_hash(prompt: str) -> str:
    """Stable SHA-256 of a prompt, insensitive to whitespace layout."""
    normalized = " ".join(prompt.split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    """Parse one raw PokerBench row and attach underscore-prefixed metadata.

    Metadata keys (never colliding with source columns): ``_street``,
    ``_action_class``, ``_is_mixed``, ``_primary_action_type``,
    ``_primary_amount``, ``_raw_action``, ``_prompt_sha256``. The row also
    keeps the canonical parsed gold label under ``_gold_label``.
    """
    prompt = extract_prompt(row)
    raw_action = extract_action(row)
    gold = parse_action_label(raw_action)
    street = None
    if isinstance(row.get("street"), str) and row["street"].strip().lower() in STREETS:
        street = row["street"].strip().lower()
    if street is None:
        street = detect_street(prompt, default="unknown")
    normalized = dict(row)
    normalized["_street"] = street
    normalized["_action_class"] = gold.action_class
    normalized["_is_mixed"] = gold.is_mixed
    normalized["_primary_action_type"] = gold.primary.type
    normalized["_primary_amount"] = gold.primary.amount
    normalized["_raw_action"] = raw_action
    normalized["_gold_label"] = gold.to_dict()
    normalized["_prompt_sha256"] = prompt_hash(prompt)
    return normalized


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_dataset_rows(source: str, split: str | None = None) -> list[dict[str, Any]]:
    """Load rows from a JSONL file or a HuggingFace dataset (``hf:<name>``).

    Local JSONL never touches the network. ``hf:...`` requires the optional
    ``datasets`` package and is refused with a clear error if it is missing.
    """
    if source.startswith("hf:"):
        try:
            from datasets import load_dataset  # type: ignore import-not-found
        except ImportError as exc:  # pragma: no cover - env dependent
            raise RuntimeError(
                f"HuggingFace source '{source}' requires the 'datasets' "
                "package; install it or use a local JSONL export instead."
            ) from exc
        name = source[len("hf:"):]
        dataset = load_dataset(name, split=split) if split else load_dataset(name)
        return [dict(row) for row in dataset]

    path = Path(source)
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path}:{line_number}: invalid JSONL line ({exc})"
                ) from exc
    return rows


# Alias: ``load_rows`` is the generic entry point used by both subcommands.
load_rows = load_dataset_rows


# ---------------------------------------------------------------------------
# Leakage guard (train/test prompt overlap via SHA-256)
# ---------------------------------------------------------------------------

def drop_overlap(
    rows: Iterable[dict[str, Any]], test_hashes: set[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split rows into (kept, dropped) against a set of test prompt hashes."""
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for row in rows:
        if row["_prompt_sha256"] in test_hashes:
            dropped.append(row)
        else:
            kept.append(row)
    return kept, dropped


def enforce_no_overlap(
    train_rows: Sequence[dict[str, Any]], test_rows: Sequence[dict[str, Any]]
) -> None:
    """Raise if any train prompt hashes also appear in the test split."""
    test_hashes = {row["_prompt_sha256"] for row in test_rows}
    overlaps = [row for row in train_rows if row["_prompt_sha256"] in test_hashes]
    if overlaps:
        examples = [row["_prompt_sha256"] for row in overlaps[:3]]
        raise RuntimeError(
            f"Leakage guard: {len(overlaps)} train row(s) share prompts with "
            f"the test split (example hashes: {examples}). Sampling from the "
            "train split must never include test prompts."
        )


# ---------------------------------------------------------------------------
# Stratified sampling
# ---------------------------------------------------------------------------

def allocate_quotas(sizes: Sequence[int], total: int) -> list[int]:
    """Allocate ``total`` samples near-evenly across strata, respecting size.

    Largest-remainder-free water-filling: every stratum gets an equal share
    until capacity binds; leftover is redistributed to strata with room.
    """
    k = len(sizes)
    if k == 0 or total <= 0:
        return [0] * k
    quotas = [0] * k
    remaining = total
    active = {i for i in range(k) if sizes[i] > 0}
    while remaining > 0 and active:
        share = remaining // len(active)
        progressed = False
        for i in sorted(active):
            if remaining == 0:
                break
            room = sizes[i] - quotas[i]
            give = min(share if share > 0 else 1, room)
            if give > 0:
                quotas[i] += give
                remaining -= give
                progressed = True
            if quotas[i] >= sizes[i]:
                active.discard(i)
        if not progressed:
            break
    return quotas


def stratified_sample(
    rows: Sequence[dict[str, Any]], total: int, seed: int = 0
) -> list[dict[str, Any]]:
    """Sample ``total`` rows balanced across (street, action-class) strata.

    Deterministic for a given (rows, total, seed). Strata are enumerated in
    sorted key order and sampling within each stratum uses ``random.Random(seed)``.
    """
    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        strata[(row["_street"], row["_action_class"])].append(row)
    keys = sorted(strata)
    sizes = [len(strata[key]) for key in keys]
    quotas = allocate_quotas(sizes, total)
    rng = random.Random(seed)
    sampled: list[dict[str, Any]] = []
    for key, quota in zip(keys, quotas):
        if quota <= 0:
            continue
        group = strata[key]
        sampled.extend(rng.sample(group, quota) if quota < len(group) else list(group))
    return sampled


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

def sha256_file(path: str | Path) -> str:
    """SHA-256 hex digest of a file's bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(manifest_path: str | Path, data_path: str | Path, **meta: Any) -> dict[str, Any]:
    """Write a JSON manifest with the data file's SHA-256 checksum."""
    manifest = {
        "file": str(data_path),
        "sha256": sha256_file(data_path),
        **meta,
    }
    Path(manifest_path).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


# ---------------------------------------------------------------------------
# Reasoning-trace extraction and response scoring
# ---------------------------------------------------------------------------

_JSON_DECODER = json.JSONDecoder()

_JSON_ACTION_KEYS = ("action", "output", "move", "answer", "action_text", "label")


def _iter_json_objects(text: str) -> Iterator[Any]:
    """Yield every top-level JSON object/array embedded in ``text``."""
    index = 0
    while True:
        brace = text.find("{", index)
        if brace == -1:
            return
        try:
            obj, end = _JSON_DECODER.raw_decode(text, brace)
        except ValueError:
            index = brace + 1
            continue
        yield obj
        index = max(end, brace + 1)


def extract_reasoning_and_action(response: str) -> tuple[str, str]:
    """Split a model response into (reasoning_trace, action_text).

    Supports:
    - ``reasoning_effort=low`` responses with ``<think>...</think>`` blocks
      (trace kept, block stripped from the action text);
    - unclosed ``<think>`` blocks (everything after the tag is treated as
      trace and the response is considered to have no action text);
    - ``reasoning_effort=none`` responses: a JSON object with an action key,
      or a bare action string.
    """
    text = response or ""
    reasoning = ""
    think = _THINK_RE.search(text)
    if think:
        reasoning = think.group(1).strip()
        body = (_THINK_RE.sub("", text)).strip()
    elif "<think>" in text.lower():
        # Unclosed think block: no parsable action outside it.
        start = text.lower().index("<think>")
        reasoning = text[start + len("<think>"):].strip()
        body = ""
    else:
        body = text.strip()

    action_text: str | None = None
    for obj in _iter_json_objects(body):
        if isinstance(obj, dict):
            for key in _JSON_ACTION_KEYS:
                value = obj.get(key)
                if isinstance(value, str) and value.strip():
                    amt = obj.get("amount")
                    if (
                        isinstance(amt, (int, float))
                        and not isinstance(amt, bool)
                        and not re.search(r"\d", value)
                    ):
                        amt_str = str(int(amt)) if float(amt).is_integer() else str(amt)
                        action_text = f"{value.strip()} {amt_str}"
                    else:
                        action_text = value
                    break
    if action_text is None:
        action_text = body
    return reasoning, action_text


def _amounts_equal(a: float | None, b: float | None) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-6)


def score_prediction(gold: ActionLabel, pred: ActionLabel) -> dict[str, Any]:
    """Score a prediction against a gold label.

    ``exact_match`` requires identical action type *and* sizing (when the
    gold carries sizing); ``action_type_match`` compares types only.
    ``sizing_abs_error`` is populated only for bet/raise (and all-in) pairs
    where both sides carry a numeric amount — the input to sizing MAE.
    """
    exact = (
        gold.primary.type == pred.primary.type
        and gold.primary.type != "unknown"
        and _amounts_equal(gold.primary.amount, pred.primary.amount)
    )
    type_match = (
        gold.primary.type == pred.primary.type and gold.primary.type != "unknown"
    )
    sizing_abs_error: float | None = None
    if (
        gold.primary.type in ("bet", "raise", "all_in")
        and gold.primary.type == pred.primary.type
        and gold.primary.amount is not None
        and pred.primary.amount is not None
    ):
        sizing_abs_error = abs(gold.primary.amount - pred.primary.amount)
    return {
        "exact_match": exact,
        "action_type_match": type_match,
        "sizing_abs_error": sizing_abs_error,
    }


def evaluate_response(response: str, gold_raw: str) -> dict[str, Any]:
    """End-to-end: extract reasoning + action from a response, score it."""
    reasoning, action_text = extract_reasoning_and_action(response)
    gold = parse_action_label(gold_raw)
    pred = parse_action_label(action_text)
    scores = score_prediction(gold, pred)
    return {
        "reasoning": reasoning,
        "action_text": action_text,
        "pred": pred.to_dict(),
        "gold": gold.to_dict(),
        **scores,
    }


# ---------------------------------------------------------------------------
# Local evaluation loop
# ---------------------------------------------------------------------------

class LocalEvalRunner:
    """Resumable evaluator against a *local* OpenAI-compatible endpoint.

    The endpoint is validated with
    :func:`training_guard.require_local_endpoint` at construction and again
    before every request, so a misconfigured remote URL can never fire.
    """

    def __init__(
        self,
        endpoint: str,
        model: str,
        timeout: float = 120.0,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        # Fail fast and again on every request (defense in depth).
        require_local_endpoint(self.endpoint)
        if not model or not model.strip():
            raise RuntimeError("LocalEvalRunner: a model name is required.")
        self.model = model.strip()
        self.timeout = float(timeout)

    # -- transport ---------------------------------------------------------

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        """POST a JSON payload to the local endpoint and return the response.

        Tests override this method to fake the server; no real HTTP happens
        in unit tests.
        """
        require_local_endpoint(self.endpoint)
        url = f"{self.endpoint}{path}"
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def chat(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 256,
        system_prompt: str | None = None,
        reasoning_effort: str | None = None,
        prefill: str | None = None,
    ) -> tuple[str, int, int, float]:
        """One chat completion. Returns (content, prompt_tokens, completion_tokens, latency_ms)."""
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        if prefill:
            messages.append({"role": "assistant", "content": prefill})
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if reasoning_effort is not None:
            enabled = reasoning_effort != "none"
            payload["reasoning_effort"] = reasoning_effort
            payload["chat_template_kwargs"] = {
                "enable_thinking": enabled,
                "reasoning_effort": reasoning_effort,
            }
        started = time.monotonic()
        data = self._post_json("/v1/chat/completions", payload)
        latency_ms = (time.monotonic() - started) * 1000.0
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        if prefill and content and not content.lstrip().startswith(prefill):
            content = prefill + content
        reasoning = message.get("reasoning_content") or ""
        if reasoning and "<think>" not in content.lower():
            content = f"<think>{reasoning}</think>\n{content}" if content else f"<think>{reasoning}</think>"
        usage = data.get("usage") or {}
        return (
            content,
            int(usage.get("prompt_tokens", 0)),
            int(usage.get("completion_tokens", 0)),
            latency_ms,
        )

    # -- evaluation loop ----------------------------------------------------

    def run(
        self,
        rows: Sequence[dict[str, Any]],
        out_path: str | Path,
        limit: int | None = None,
        resume: bool = True,
        temperature: float = 0.0,
        max_tokens: int = 256,
        system_prompt: str | None = None,
        canonical: bool = False,
        reasoning_effort: str | None = None,
        chip_scale: int = 10,
        reask_truncated: bool = True,
    ) -> dict[str, Any]:
        """Evaluate rows, appending JSONL results (resumable by prompt hash).

        Rows whose ``_prompt_sha256`` already appears in ``out_path`` are
        skipped, so an interrupted run can simply be re-invoked. When
        ``canonical=True``, each PokerBench row is translated into the
        canonical Rust ``PlayerView + decision_aids`` contract and scored
        via ``{"action": ..., "amount": ...}`` mapped back to PokerBench units.
        """
        out = Path(out_path)
        done: set[str] = set()
        results: list[dict[str, Any]] = []
        if resume and out.exists():
            with out.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if record.get("prompt_sha256"):
                        done.add(record["prompt_sha256"])
                        results.append(record)

        write_mode = "a" if (resume and out.exists()) else "w"
        processed = 0
        with out.open(write_mode, encoding="utf-8") as handle:
            for index, row in enumerate(rows):
                if limit is not None and processed >= limit:
                    break
                prompt = row.get("prompt") or extract_prompt(row)
                prompt_sha = row.get("_prompt_sha256") or prompt_hash(prompt)
                if prompt_sha in done:
                    continue
                gold_raw = row.get("_raw_action") or extract_action(row)
                street = row.get("_street") or detect_street(prompt)
                gold_label = parse_action_label(gold_raw)
                result: dict[str, Any] = {
                    "index": index,
                    "prompt_sha256": prompt_sha,
                    "street": street,
                    "schema": cs.SCHEMA_VERSION if canonical else "raw_pokerbench",
                    "gold": gold_label.to_dict(),
                }
                try:
                    if canonical:
                        translated = cs.pokerbench_to_canonical(row, chip_scale=chip_scale)
                        obs = translated["observation"]
                        result["street"] = translated["street"]
                        eff_sys = system_prompt or cs.canonical_system_prompt(
                            has_memory=False, has_aids=True
                        )
                        user_msg = cs.serialize_observation(obs)
                        content, prompt_tokens, completion_tokens, latency_ms = self.chat(
                            user_msg,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            system_prompt=eff_sys,
                            reasoning_effort=reasoning_effort,
                        )
                        try:
                            parsed = cs.parse_canonical_action(content, legal=obs["legal"])
                        except ValueError:
                            if not reask_truncated:
                                raise
                            c2, pt2, ct2, lat2 = self.chat(
                                user_msg,
                                temperature=0.0,
                                max_tokens=256,
                                system_prompt=eff_sys,
                                reasoning_effort="none",
                                prefill="{",
                            )
                            prompt_tokens += pt2
                            completion_tokens += ct2
                            latency_ms += lat2
                            content = c2
                            parsed = cs.parse_canonical_action(content, legal=obs["legal"])
                        pb_type, pb_amt = cs.canonical_to_pokerbench_action(
                            parsed["action"], parsed["amount"], obs["legal"], chip_scale=chip_scale
                        )
                        pred_label = ActionLabel(
                            raw=cs.format_action_json(parsed["action"], parsed["amount"]),
                            primary=PokerAction(type=pb_type, amount=pb_amt),
                            components=((PokerAction(type=pb_type, amount=pb_amt), 1.0),),
                            is_mixed=False,
                        )
                        scores = score_prediction(gold_label, pred_label)
                        result.update(
                            {
                                "pred": pred_label.to_dict(),
                                "canonical_pred": {
                                    "action": parsed["action"],
                                    "amount": parsed["amount"],
                                },
                                "response_text": content,
                                "reasoning": parsed["thinking"],
                                "exact_match": scores["exact_match"],
                                "action_type_match": scores["action_type_match"],
                                "sizing_abs_error": scores["sizing_abs_error"],
                                "latency_ms": latency_ms,
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "error": None,
                            }
                        )
                    else:
                        content, prompt_tokens, completion_tokens, latency_ms = self.chat(
                            prompt,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            system_prompt=system_prompt,
                            reasoning_effort=reasoning_effort,
                        )
                        evaluation = evaluate_response(content, gold_raw)
                        result.update(
                            {
                                "pred": evaluation["pred"],
                                "response_text": content,
                                "reasoning": evaluation["reasoning"],
                                "exact_match": evaluation["exact_match"],
                                "action_type_match": evaluation["action_type_match"],
                                "sizing_abs_error": evaluation["sizing_abs_error"],
                                "latency_ms": latency_ms,
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "error": None,
                            }
                        )
                except Exception as exc:  # noqa: BLE001 - record and continue
                    result.update(
                        {
                            "pred": None,
                            "response_text": None,
                            "reasoning": None,
                            "exact_match": False,
                            "action_type_match": False,
                            "sizing_abs_error": None,
                            "latency_ms": None,
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                handle.write(json.dumps(result, sort_keys=True) + "\n")
                handle.flush()
                results.append(result)
                processed += 1

        summary = summarize_results(results)
        return summary


def summarize_results(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-row eval results into a summary with per-street accuracy."""
    total = len(results)
    scored = [r for r in results if not r.get("error")]
    exact = [bool(r["exact_match"]) for r in scored]
    type_ok = [bool(r["action_type_match"]) for r in scored]
    per_street: dict[str, dict[str, Any]] = {}
    for street in sorted({r.get("street", "unknown") for r in scored}):
        rows = [r for r in scored if r.get("street") == street]
        per_street[street] = {
            "n": len(rows),
            "exact_accuracy": (
                sum(bool(r["exact_match"]) for r in rows) / len(rows) if rows else 0.0
            ),
            "action_type_accuracy": (
                sum(bool(r["action_type_match"]) for r in rows) / len(rows)
                if rows
                else 0.0
            ),
        }
    sizing_errors = [
        float(r["sizing_abs_error"])
        for r in scored
        if r.get("sizing_abs_error") is not None
    ]
    latencies = [
        float(r["latency_ms"]) for r in scored if r.get("latency_ms") is not None
    ]
    return {
        "total": total,
        "scored": len(scored),
        "errors": total - len(scored),
        "exact_accuracy": sum(exact) / len(scored) if scored else 0.0,
        "action_type_accuracy": sum(type_ok) / len(scored) if scored else 0.0,
        "per_street": per_street,
        "sizing_mae": (
            sum(sizing_errors) / len(sizing_errors) if sizing_errors else None
        ),
        "sizing_n": len(sizing_errors),
        "mean_latency_ms": sum(latencies) / len(latencies) if latencies else None,
        "total_prompt_tokens": sum(int(r.get("prompt_tokens", 0)) for r in scored),
        "total_completion_tokens": sum(
            int(r.get("completion_tokens", 0)) for r in scored
        ),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def cmd_sample_train(args: argparse.Namespace) -> int:
    rows = load_rows(args.input, split=args.split)
    if not rows:
        raise RuntimeError(f"No rows loaded from {args.input}.")
    normalized = [normalize_row(row) for row in rows]
    if args.test_input:
        test_rows = [normalize_row(row) for row in load_rows(args.test_input, split="test")]
        enforce_no_overlap(normalized, test_rows)
    sampled = stratified_sample(normalized, args.total, seed=args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for row in sampled:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    strata: dict[str, int] = defaultdict(int)
    for row in sampled:
        strata[f"{row['_street']}/{row['_action_class']}"] += 1
    write_manifest(
        args.manifest or str(out_path) + ".manifest.json",
        out_path,
        source=args.input,
        test_input=args.test_input,
        total=args.total,
        seed=args.seed,
        rows_written=len(sampled),
        strata=dict(sorted(strata.items())),
    )
    print(
        f"Wrote {len(sampled)} rows to {out_path} "
        f"across {len(strata)} (street, action-class) strata."
    )
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    rows = load_rows(args.spots, split=args.split)
    normalized = [normalize_row(row) for row in rows]
    runner = LocalEvalRunner(
        args.endpoint, args.model, timeout=args.timeout
    )
    summary = runner.run(
        normalized,
        args.out,
        limit=args.limit,
        resume=not args.no_resume,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        system_prompt=args.system_prompt,
        canonical=not args.raw_prompt,
        reasoning_effort=args.reasoning_effort,
    )
    summary_path = Path(args.out).with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Summary written to {summary_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PokerBench loader and local-only evaluation harness."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    sample = subparsers.add_parser(
        "sample-train",
        help="Stratified Stage-2A SFT sample from the PokerBench train split.",
    )
    sample.add_argument("--input", required=True, help="Train JSONL path or hf:<dataset>")
    sample.add_argument("--split", default=None, help="HF split (hf: sources only)")
    sample.add_argument(
        "--test-input", default=None,
        help="Test JSONL path for the SHA-256 leakage guard (recommended)",
    )
    sample.add_argument("--total", type=int, default=1000, help="Target sample size")
    sample.add_argument("--seed", type=int, default=0)
    sample.add_argument("--out", required=True, help="Output JSONL path")
    sample.add_argument("--manifest", default=None, help="Manifest JSON path")
    sample.set_defaults(func=cmd_sample_train)

    evaluate = subparsers.add_parser(
        "eval", help="Resumable local-endpoint evaluation on PokerBench spots."
    )
    evaluate.add_argument(
        "--endpoint", default="http://127.0.0.1:8000",
        help="Local OpenAI-compatible base URL (localhost only)",
    )
    evaluate.add_argument("--model", required=True, help="Model name served locally")
    evaluate.add_argument("--spots", required=True, help="Spots JSONL path or hf:<dataset>")
    evaluate.add_argument("--split", default=None, help="HF split (hf: sources only)")
    evaluate.add_argument("--out", required=True, help="Results JSONL path")
    evaluate.add_argument("--limit", type=int, default=None, help="Max new rows this run")
    evaluate.add_argument("--no-resume", action="store_true", help="Overwrite output")
    evaluate.add_argument("--temperature", type=float, default=0.0)
    evaluate.add_argument("--max-tokens", type=int, default=2048)
    evaluate.add_argument("--timeout", type=float, default=120.0)
    evaluate.add_argument("--system-prompt", default=None)
    evaluate.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium"),
        default="low",
        help="Reasoning effort passed to local llama-server (default: low)",
    )
    evaluate.add_argument(
        "--raw-prompt",
        action="store_true",
        help="Legacy raw PokerBench prose prompt instead of canonical PlayerView+decision_aids",
    )
    evaluate.set_defaults(func=cmd_eval)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
