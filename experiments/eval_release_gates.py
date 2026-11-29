# ABOUTME: Bridges the Inkling evaluation harnesses into release-gate benchmark JSON, a REPORT.md scorecard, and zero-cost local run plans.
"""Release-gate evaluator: harness outputs -> package_hf_release.py benchmark JSON.

Modes
  aggregate  Read already-completed base and tuned results from disk, compute
             paired bootstrap 95% CIs, write benchmarks/<gate>.json for every
             gate plus REPORT.md. Reads local files only.
  plan       Print the exact local commands (llama-server launches, the
             LoRA-to-GGUF conversion, harness runs, poker-lab analyze) that
             would produce missing arms. Prints only; nothing is executed.

Zero-cost guarantee: this module imports no network, HTTP, subprocess, or
training library. Every number comes from files already on disk. The static
test in test_eval_release_gates.py enforces that.

Gate mapping (package_hf_release.py is the schema source of truth):
  rust-6max-varied-switching  inkling_phase0_diag.py table-bench results.jsonl;
                              per-seed luck-adjusted bb/100 from poker-lab analyze
                              when every seed has it, else raw bb/100; paired on seed
  pokerbench-suite            pokerbench_eval.py eval JSONL; exact_accuracy per
                              spot, paired on spot index
  slumbot-hunl                slumbot_eval.py eval JSONL; mbb/hand per hand, paired
                              only when both arms hold the same hand indices with
                              compatible deals (independent server deals otherwise)
  switching-adaptation        inkling_learning_study.py analysis.json (advisory);
                              post-switch river+turn cost contrast, lower is better

Conditions follow package_hf_release.py: raw (no scaffold, no tracker),
scaffolded (decision aids attached), tracker_assisted (tracker stats in memory).

Favorable delta: positive means the tuned adapter beat base.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
import package_hf_release as release  # noqa: E402  (schema source of truth)

GENERATOR = "experiments/eval_release_gates.py"
RAW_CONDITION = "raw"
SCAFFOLDED_CONDITION = "scaffolded"
TRACKER_CONDITION = "tracker_assisted"
# pokerbench_eval.py and slumbot_eval.py run without scaffold or tracker.
POKERBENCH_CONDITION = RAW_CONDITION
SLUMBOT_CONDITION = RAW_CONDITION
# inkling_learning_study.py always runs the facts scaffold (PROTOCOL["scaffold"]).
SWITCHING_CONDITION = SCAFFOLDED_CONDITION
DEFAULT_DRAWS = 10_000
DEFAULT_BOOTSTRAP_SEED = 0
DEFAULT_BASE_PORT = 9934
DEFAULT_TUNED_PORT = 9935
DEFAULT_SLUMBOT_HANDS = 100  # slumbot_eval.py default
DEFAULT_BASE_MODEL_NAME = "inkling-2-mini-base"
DEFAULT_TUNED_MODEL_NAME = "inkling-2-mini-poker"
# poker-lab default blinds are 1/2 chips (src/runner.rs), so bb/100 uses BB=2.
TABLE_BIG_BLIND_CHIPS = 2
TABLE_BASE_ARM = "base_low_facts_tracker"
TABLE_TUNED_ARM = "step140_low_facts_tracker"
POKER_LAB_BINARY = "target/debug/poker-lab"
SWITCHING_DIRECTION = "station_to_overfolder"
SWITCHING_CONTRAST_KEY = "fresh_obs_notes_minus_frozen_notes_h40__post_river_turn_cost"
SERVE_SCRIPT = "scripts/serve-inkling-local.sh"
CONVERT_SCRIPT = "experiments/convert_inkling_poker_adapter.py"
# Checks whose inputs come from outside the benchmark files (--diagnostics,
# --training-data-manifest, --base-model-revision). They are reported, not blockers.
EXTERNAL_INPUT_CHECKS = frozenset({
    "illegal_actions", "fallback_rate", "diagnostics_targets",
    "dataset_provenance", "base_model_revision",
})
OBSERVED_FALLBACK_CHECK = "observed_fallback_rate"


class EvalInputError(ValueError):
    """A harness output is missing, unreadable, or has an unexpected shape."""


@dataclass(frozen=True)
class Arm:
    """Scored samples for one arm, keyed so base and tuned can be paired.

    deals maps key -> (hole_cards, board) for deal-based arms (Slumbot).
    luck_adjusted is True when values are luck-adjusted (Rust analyze output).
    """

    values: dict[str, float]
    errors: int
    rows: int
    sources: list[str]
    expected: int | None
    fallback_rate: float | None
    deals: dict[str, tuple] = field(default_factory=dict)
    luck_adjusted: bool = False


@dataclass(frozen=True)
class Comparison:
    """Base/tuned means plus the favorable delta and its 95% CI."""

    base_mean: float | None
    tuned_mean: float | None
    delta: float | None
    ci95: tuple[float, float] | None
    method: str
    pairs: int


# ---------------------------------------------------------------------------
# Readers: every harness output is parsed from disk, never regenerated.
# ---------------------------------------------------------------------------


def read_json(path):
    path = Path(path)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise EvalInputError(f"unreadable JSON {path}: {error}") from None


def read_jsonl(path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        raise EvalInputError(f"results file not found: {path}")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise EvalInputError(f"unreadable results file {path}: {error}") from None
    rows = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise EvalInputError(f"{path}:{number}: invalid JSON ({error})") from None
    return rows


def _required(record, key, source):
    if not isinstance(record, dict) or key not in record:
        raise EvalInputError(f"{source}: record is missing {key!r}")
    return record[key]


def latest_by_key(rows, key_of) -> dict[str, dict]:
    """Resumable JSONL is append-only: the last row for a key wins.

    A sample that errored, then succeeded on resume, is counted once, as its
    final outcome, instead of permanently inflating the error count.
    """
    latest = {}
    for row in rows:
        latest[str(key_of(row))] = row
    return latest


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def load_pokerbench_arm(path) -> Arm:
    """exact_match per spot from pokerbench_eval.py eval JSONL."""
    rows = read_jsonl(path)
    final = latest_by_key(rows, lambda row: _required(row, "index", path))
    values, errors = {}, 0
    for key, row in final.items():
        if row.get("error"):
            errors += 1
            continue
        values[key] = 1.0 if row.get("exact_match") else 0.0
    # Errored rows are counted in `errors` (partial status), not as a fallback:
    # a fallback is a Rust table-bench concept (stats.fallbacks / requests).
    return Arm(values, errors, len(final), [str(path)], None, None)


def load_slumbot_arm(path) -> Arm:
    """mbb per hand from slumbot_eval.py eval JSONL, keyed by hand index.

    The deal (hole cards and board as of hand end) is kept alongside each hand
    so pairing can verify the two arms really dealt the same cards.
    """
    rows = read_jsonl(path)
    final = latest_by_key(rows, lambda row: _required(row, "hand_index", path))
    values, deals, errors = {}, {}, 0
    for key, row in final.items():
        payoff = row.get("payoff_mbb")
        if row.get("error") or payoff is None:
            errors += 1
            continue
        values[key] = float(payoff)
        deals[key] = (list(row.get("hole_cards") or []), list(row.get("board") or []))
    # As for PokerBench: errored hands are counted in `errors` only.
    return Arm(values, errors, len(final), [str(path)], None, None, deals=deals)


def _seat_net_chips(result, source) -> int:
    try:
        return int(result["net_chips"][0])
    except (KeyError, IndexError, TypeError, ValueError):
        raise EvalInputError(f"{source}: result lacks net_chips[0]") from None


def _seed_is_truncated(result) -> bool:
    """Outage, halted, or short seeds are not full sessions and count as errors."""
    requested = result.get("requested_hands")
    completed = int(result.get("completed_hands") or 0)
    stats = result.get("stats") or {}
    return bool(result.get("outage") or stats.get("halt_reason") or completed <= 0
                or (requested is not None and completed < int(requested)))


def _model_adjusted_bb100(analysis_path):
    """adjusted_bb_per_100 of the model seat in one poker-lab analyze.json."""
    analysis = read_json(analysis_path)
    if not isinstance(analysis, dict):
        raise EvalInputError(f"{analysis_path}: analyze output must be an object")
    seats = analysis.get("style") or []
    seat = next((row for row in seats if isinstance(row, dict) and row.get("is_model")), None)
    if seat is None or seat.get("adjusted_bb_per_100") is None:
        return None
    return float(seat["adjusted_bb_per_100"])


def load_table_arm(table_dir, arm_name, luck_field=None, use_analysis=True) -> Arm:
    """Per-seed bb/100 for one arm of inkling_phase0_diag.py table-bench.

    Value priority: the caller's luck_field override; else the model seat's
    adjusted_bb_per_100 from <table>/<run>/analyze.json when EVERY scored seed
    has one; else raw bb/100 from net_chips (luck_adjusted=False).
    """
    table_dir = Path(table_dir)
    results_path = table_dir / "results.jsonl"
    summary_path = table_dir / "summary.json"
    arm_rows = [row for row in read_jsonl(results_path) if row.get("arm") == arm_name]
    latest = latest_by_key(arm_rows, lambda row: _required(row, "seed", results_path))
    sources = [str(results_path)]
    expected = None
    if summary_path.is_file():
        summary = read_json(summary_path)
        expected = summary.get("expected_per_arm") if isinstance(summary, dict) else None
        sources.append(str(summary_path))

    errors = requests = fallbacks = 0
    results, raw, adjusted, field_values = {}, {}, {}, {}
    for seed_key, row in latest.items():
        result = _required(row, "result", results_path)
        if not isinstance(result, dict):
            raise EvalInputError(f"{results_path}: result for seed {seed_key} is not an object")
        if _seed_is_truncated(result):
            errors += 1
            continue
        results[seed_key] = result
        stats = result.get("stats") or {}
        requests += int(stats.get("requests", 0))
        fallbacks += int(stats.get("fallbacks", 0))
        hands = int(result["completed_hands"])
        raw[seed_key] = _seat_net_chips(result, results_path) / TABLE_BIG_BLIND_CHIPS / hands * 100.0
        if luck_field and result.get(luck_field) is not None:
            field_values[seed_key] = float(result[luck_field])
        if use_analysis and row.get("run"):
            analysis_path = table_dir / row["run"] / "analyze.json"
            if analysis_path.is_file():
                value = _model_adjusted_bb100(analysis_path)
                if value is not None:
                    adjusted[seed_key] = value

    if luck_field:
        chosen = field_values
        luck = True
        errors += len(results) - len(field_values)
    elif use_analysis and results and all(key in adjusted for key in results):
        chosen = adjusted
        luck = True
    else:
        chosen = raw
        luck = False
    return Arm(chosen, errors, len(latest), sources, expected,
               _rate(fallbacks, requests), luck_adjusted=luck)


def table_arm_incomplete(table_dir, arm_name) -> bool:
    """True unless the arm has every expected seed scored with no truncation."""
    try:
        arm = load_table_arm(table_dir, arm_name, use_analysis=False)
    except EvalInputError:
        return True
    return (arm.expected is None or arm.errors > 0 or not arm.values
            or len(arm.values) < arm.expected)


def _condition_from_config(config: dict, arm_name: str) -> str:
    memory = config.get("memory") or "none"
    scaffold = config.get("scaffold") or "none"
    if memory == "stats":
        return TRACKER_CONDITION
    if memory != "none":
        raise EvalInputError(f"arm {arm_name!r}: unknown memory condition {memory!r}")
    if scaffold == "features":
        return SCAFFOLDED_CONDITION
    if scaffold != "none":
        raise EvalInputError(f"arm {arm_name!r}: unknown scaffold condition {scaffold!r}")
    return RAW_CONDITION


def infer_table_condition(table_dir, arm_name, override=None) -> tuple[str, str]:
    """(condition, source). Reads manifest.json table_config; name is the fallback."""
    if override:
        return override, "--rust-condition"
    manifest_path = Path(table_dir) / "manifest.json" if table_dir else None
    if manifest_path is not None and manifest_path.is_file():
        manifest = read_json(manifest_path)
        config = None
        if isinstance(manifest, dict):
            config = (manifest.get("table_config") or {}).get(arm_name)
        if isinstance(config, dict):
            return _condition_from_config(config, arm_name), "manifest.json table_config"
    fallback = TRACKER_CONDITION if "tracker" in arm_name else RAW_CONDITION
    return fallback, "arm name fallback"


def load_switching_contrast(analysis_path, direction=SWITCHING_DIRECTION):
    """Fresh-minus-frozen post-switch cost contrast from learning-study analysis.json."""
    analysis_path = Path(analysis_path)
    if not analysis_path.is_file():
        raise EvalInputError(f"learning-study analysis not found: {analysis_path}")
    analysis = read_json(analysis_path)
    if not isinstance(analysis, dict):
        raise EvalInputError(f"{analysis_path}: analysis must be an object")
    layers = analysis.get("layers") or {}
    entry = ((layers.get(direction) or {}).get("decision") or {}).get(SWITCHING_CONTRAST_KEY)
    if not entry or entry.get("mean") is None or not entry.get("ci95"):
        return None
    return {"mean": float(entry["mean"]), "ci95": entry["ci95"], "n": int(entry.get("n") or 0),
            "draws": entry.get("draws"), "source": str(analysis_path), "direction": direction}


# ---------------------------------------------------------------------------
# Paired bootstrap statistics
# ---------------------------------------------------------------------------


def percentile_indices(draws: int) -> tuple[int, int]:
    """Empirical 2.5% and 97.5% indices into sorted bootstrap statistics."""
    return int(0.025 * draws), min(draws - 1, int(0.975 * draws))


def percentile_ci(statistic: Callable[[random.Random], float], draws: int,
                  seed: int) -> tuple[float, float]:
    rng = random.Random(seed)
    stats = sorted(statistic(rng) for _ in range(draws))
    low_index, high_index = percentile_indices(draws)
    return stats[low_index], stats[high_index]


def resampled_mean(values: list[float], rng: random.Random) -> float:
    count = len(values)
    return sum(values[rng.randrange(count)] for _ in range(count)) / count


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _same_deal(first, second) -> bool:
    """Same hole cards, and prefix-compatible boards so earlier folds still pair."""
    if first is None or second is None:
        return False
    (hole_a, board_a), (hole_b, board_b) = first, second
    if hole_a != hole_b:
        return False
    shared_length = min(len(board_a), len(board_b))
    return board_a[:shared_length] == board_b[:shared_length]


def paired_keys(base: Arm, tuned: Arm, deal_paired: bool) -> list[str]:
    """Keys to pair on, or [] for the unpaired two-sample bootstrap.

    Shared-key pairing (seed, spot index) is used whenever keys overlap. Deal
    pairing (Slumbot) is stricter: both arms must hold exactly the same hand
    indices, and every hand must carry the same deal. A single accidental
    collision between independent server deals is therefore never a pair.
    """
    shared = sorted(set(base.values) & set(tuned.values))
    if not deal_paired:
        return shared
    if not shared or set(base.values) != set(tuned.values):
        return []
    if not all(_same_deal(base.deals.get(key), tuned.deals.get(key)) for key in shared):
        return []
    return shared


def compare_arms(base: Arm, tuned: Arm, direction: str, draws: int, seed: int,
                 deal_paired: bool = False) -> Comparison:
    """Favorable delta and 95% CI. Paired when paired_keys() returns keys."""
    sign = 1.0 if direction == "maximize" else -1.0
    keys = paired_keys(base, tuned, deal_paired)
    if keys:
        base_values = [base.values[key] for key in keys]
        tuned_values = [tuned.values[key] for key in keys]
        differences = [sign * (tuned_value - base_value)
                       for base_value, tuned_value in zip(base_values, tuned_values)]
        ci = percentile_ci(lambda rng: resampled_mean(differences, rng), draws, seed)
        return Comparison(_mean(base_values), _mean(tuned_values), _mean(differences),
                          ci, "paired", len(keys))
    if base.values and tuned.values:
        base_values = list(base.values.values())
        tuned_values = list(tuned.values.values())

        def favorable_difference(rng: random.Random) -> float:
            return sign * (resampled_mean(tuned_values, rng) - resampled_mean(base_values, rng))

        ci = percentile_ci(favorable_difference, draws, seed)
        base_mean, tuned_mean = _mean(base_values), _mean(tuned_values)
        return Comparison(base_mean, tuned_mean, sign * (tuned_mean - base_mean),
                          ci, "unpaired", 0)
    return Comparison(_arm_mean(base), _arm_mean(tuned), None, None, "none", 0)


def classify_status(base: Arm | None, tuned: Arm | None, expected: int | None,
                    paired_by_design: bool = False) -> tuple[str, str]:
    """complete / partial / pending, mirroring what the packager requires.

    paired_by_design gates (seed, spot index) are complete only when both arms
    scored the same target keys; disjoint or partially overlapping runs are partial.
    """
    if base is None or tuned is None:
        missing = "base" if base is None else "tuned"
        return "pending", f"no {missing} results provided"
    base_count, tuned_count = len(base.values), len(tuned.values)
    if not base_count or not tuned_count:
        return "pending", f"no scored rows (base {base_count}, tuned {tuned_count})"
    target = expected or base.expected or tuned.expected or max(base_count, tuned_count)
    if base.errors or tuned.errors:
        return "partial", (f"errored rows present (base {base.errors}, tuned {tuned.errors}); "
                           f"scored base {base_count}, tuned {tuned_count} of {target}")
    if base_count != target or tuned_count != target:
        return "partial", f"scored base {base_count}, tuned {tuned_count} of {target}"
    if paired_by_design:
        shared = len(set(base.values) & set(tuned.values))
        if shared != target:
            return "partial", (f"only {shared} of {target} keys are shared by both arms; "
                               f"a paired gate needs the same keys on both sides")
    return "complete", f"all {target} samples scored on both arms"


# ---------------------------------------------------------------------------
# Gate payloads (the benchmark JSON contract of package_hf_release.py)
# ---------------------------------------------------------------------------


def _score_map(value, condition):
    return {} if value is None else {condition: float(value)}


def build_benchmark_payload(gate, *, metric, direction, base, tuned, comparison, status,
                            reason, expected, luck_adjusted, condition, condition_source,
                            draws, seed) -> dict:
    """One gate's benchmark JSON. Fields follow package_hf_release.load_benchmark."""
    sources = (base.sources if base else []) + (tuned.sources if tuned else [])
    payload = {
        "benchmark": gate,
        "status": status,
        "metric": metric,
        "direction": direction,
        "primary_condition": condition,
        "base": _score_map(comparison.base_mean, condition),
        "tuned": _score_map(comparison.tuned_mean, condition),
        "delta_ci95": list(comparison.ci95) if comparison.ci95 else None,
        "pass_threshold": None,
        "luck_adjusted": bool(luck_adjusted),
        "sample_size": {
            "base": len(base.values) if base else 0,
            "tuned": len(tuned.values) if tuned else 0,
            "pairs": comparison.pairs,
            "expected": expected,
        },
        "source": sources[0] if sources else None,
        "provenance": {
            "generator": GENERATOR,
            "mode": "aggregate",
            "source_paths": sources,
            "pairing": comparison.method,
            "condition_source": condition_source,
            "bootstrap": {"draws": draws, "seed": seed, "interval": "percentile 95%"},
            "status_reason": reason,
        },
    }
    if tuned and tuned.fallback_rate is not None:
        payload["diagnostics"] = {"fallback_rate": tuned.fallback_rate}
    return payload


def build_switching_payload(contrast, draws) -> dict:
    """Advisory switching gate: the learning-study contrast encoded as a delta.

    base is fixed at 0 (the frozen-notes reference); tuned holds the contrast
    mean of fresh-minus-frozen cost. Cost is minimized, so a negative contrast
    is favorable and the CI flips sign into favorable-delta form. The bootstrap
    draws are those the learning study used (analysis.json), not the CLI value.
    """
    gate = release.SWITCHING_GATE_ID
    metric = "post_river_turn_cost_bb_per_100_fresh_minus_frozen"
    if contrast is None:
        return {
            "benchmark": gate, "status": "pending", "metric": metric,
            "direction": "minimize", "primary_condition": SWITCHING_CONDITION,
            "base": {}, "tuned": {}, "delta_ci95": None, "pass_threshold": None,
            "luck_adjusted": False,
            "sample_size": {"base": 0, "tuned": 0, "pairs": 0, "expected": None},
            "source": None,
            "provenance": {"generator": GENERATOR, "mode": "aggregate", "source_paths": [],
                           "pairing": "contrast", "condition_source": "learning-study protocol",
                           "status_reason": "no learning-study analysis"},
        }
    low, high = contrast["ci95"]
    study_draws = contrast["draws"] if contrast.get("draws") is not None else draws
    return {
        "benchmark": gate,
        "status": "complete",
        "metric": metric,
        "direction": "minimize",
        "primary_condition": SWITCHING_CONDITION,
        "base": {SWITCHING_CONDITION: 0.0},
        "tuned": {SWITCHING_CONDITION: float(contrast["mean"])},
        "delta_ci95": [-float(high), -float(low)],
        "pass_threshold": None,
        "luck_adjusted": False,
        "sample_size": {"base": contrast["n"], "tuned": contrast["n"],
                        "pairs": contrast["n"], "expected": contrast["n"]},
        "source": contrast["source"],
        "provenance": {
            "generator": GENERATOR, "mode": "aggregate",
            "source_paths": [contrast["source"]], "pairing": "contrast",
            "condition_source": "learning-study protocol",
            "direction_slice": contrast["direction"],
            "bootstrap": {"draws": study_draws, "interval": "learning-study percentile 95%"},
            "status_reason": "paired whole-seed contrast from learning-study analysis.json",
        },
    }


# ---------------------------------------------------------------------------
# Aggregate mode
# ---------------------------------------------------------------------------


def _arm_mean(arm: Arm | None):
    if arm is None or not arm.values:
        return None
    return _mean(list(arm.values.values()))


def _gate_from_arms(gate, *, metric, direction, base, tuned, expected, luck_adjusted,
                    condition, condition_source, draws, seed, paired_by_design=False,
                    deal_paired=False) -> dict:
    # Target sample count: explicit flag, then the harness's own expected count,
    # then the larger observed side. Shared by status classification and payload.
    counts = [len(arm.values) for arm in (base, tuned) if arm is not None]
    expected_value = (expected or (base.expected if base else None)
                      or (tuned.expected if tuned else None) or (max(counts) if counts else None))
    status, reason = classify_status(base, tuned, expected_value, paired_by_design)
    if base is not None and tuned is not None:
        comparison = compare_arms(base, tuned, direction, draws, seed, deal_paired)
    else:
        # One side missing: report whatever means exist, no delta or CI yet.
        comparison = Comparison(_arm_mean(base), _arm_mean(tuned), None, None, "none", 0)
    return build_benchmark_payload(
        gate, metric=metric, direction=direction, base=base, tuned=tuned,
        comparison=comparison, status=status, reason=reason, expected=expected_value,
        luck_adjusted=luck_adjusted, condition=condition, condition_source=condition_source,
        draws=draws, seed=seed,
    )


def _load_rust_pair(args) -> tuple[Arm | None, Arm | None]:
    """Both Rust arms on one value basis: all analysis-adjusted or all raw."""
    if not args.rust_table_dir:
        return None, None
    table = args.rust_table_dir
    base = load_table_arm(table, args.rust_base_arm, args.rust_luck_field, use_analysis=True)
    tuned = load_table_arm(table, args.rust_tuned_arm, args.rust_luck_field, use_analysis=True)
    if base.luck_adjusted != tuned.luck_adjusted:
        base = load_table_arm(table, args.rust_base_arm, args.rust_luck_field, use_analysis=False)
        tuned = load_table_arm(table, args.rust_tuned_arm, args.rust_luck_field, use_analysis=False)
    return base, tuned


def build_rust_payload(args, draws, seed) -> dict:
    base, tuned = _load_rust_pair(args)
    base_condition, base_source = infer_table_condition(
        args.rust_table_dir, args.rust_base_arm, args.rust_condition)
    tuned_condition, tuned_source = infer_table_condition(
        args.rust_table_dir, args.rust_tuned_arm, args.rust_condition)
    if base_condition != tuned_condition:
        raise EvalInputError(
            f"Rust base ({base_condition}) and tuned ({tuned_condition}) arms are in "
            f"different conditions; pair arms that differ only in the adapter")
    luck = bool(base and base.luck_adjusted) and bool(tuned and tuned.luck_adjusted)
    if base is None and tuned is None:
        luck = bool(args.rust_luck_field)
    metric = "luck_adjusted_bb_per_100" if luck else "bb_per_100"
    return _gate_from_arms(
        release.RUST_GATE_ID, metric=metric, direction="maximize", base=base, tuned=tuned,
        expected=None, luck_adjusted=luck, condition=tuned_condition,
        condition_source=f"base: {base_source}; tuned: {tuned_source}",
        draws=draws, seed=seed, paired_by_design=True,
    )


def build_payloads(args) -> dict[str, dict]:
    """Build the four gate payloads from the supplied harness outputs."""
    draws, seed = args.draws, args.seed
    payloads = {release.RUST_GATE_ID: build_rust_payload(args, draws, seed)}

    pokerbench_base = load_pokerbench_arm(args.pokerbench_base) if args.pokerbench_base else None
    pokerbench_tuned = load_pokerbench_arm(args.pokerbench_tuned) if args.pokerbench_tuned else None
    payloads["pokerbench-suite"] = _gate_from_arms(
        "pokerbench-suite", metric="exact_accuracy", direction="maximize",
        base=pokerbench_base, tuned=pokerbench_tuned, expected=args.expected_spots,
        luck_adjusted=False, condition=POKERBENCH_CONDITION,
        condition_source="pokerbench_eval.py (no scaffold, no tracker)",
        draws=draws, seed=seed, paired_by_design=True,
    )

    slumbot_base = load_slumbot_arm(args.slumbot_base) if args.slumbot_base else None
    slumbot_tuned = load_slumbot_arm(args.slumbot_tuned) if args.slumbot_tuned else None
    payloads["slumbot-hunl"] = _gate_from_arms(
        "slumbot-hunl", metric="mbb_per_hand", direction="maximize",
        base=slumbot_base, tuned=slumbot_tuned, expected=args.slumbot_hands,
        luck_adjusted=False, condition=SLUMBOT_CONDITION,
        condition_source="slumbot_eval.py (no scaffold, no tracker)",
        draws=draws, seed=seed, deal_paired=True,
    )

    contrast = (load_switching_contrast(args.switching_analysis, args.switching_direction)
                if args.switching_analysis else None)
    payloads[release.SWITCHING_GATE_ID] = build_switching_payload(contrast, draws)
    return payloads


def observed_fallback_check(payloads: dict[str, dict]) -> dict:
    """Blocks READY when a required gate's tuned arm observed any fallback.

    Mirrors --fallback-rate-max's default of 0.0: a fallback means the adapter
    was not really the one answering, so the release cannot be called ready.
    """
    observed = []
    for gate in (release.RUST_GATE_ID, "pokerbench-suite", "slumbot-hunl"):
        rate = (payloads.get(gate, {}).get("diagnostics") or {}).get("fallback_rate")
        if rate:
            observed.append(f"{gate} fallback_rate={rate:.4g}")
    if observed:
        return {"id": OBSERVED_FALLBACK_CHECK, "passed": False,
                "reason": "tuned arm observed fallbacks (" + "; ".join(observed)
                          + "); the gate requires zero fallbacks"}
    return {"id": OBSERVED_FALLBACK_CHECK, "passed": True,
            "reason": "no fallbacks observed on the required tuned arms"}


def write_benchmarks(payloads: dict[str, dict], out_dir: Path) -> dict[str, Path]:
    benchmark_dir = out_dir / "benchmarks"
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for gate, payload in payloads.items():
        path = benchmark_dir / f"{gate}.json"
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        paths[gate] = path
    return paths


def _fmt(value) -> str:
    return "n/a" if value is None else f"{value:.4g}"


def _cell(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _result_label(report: dict) -> str:
    if report["passed"]:
        return "PASS"
    if report["status"] in ("missing", "invalid", "pending"):
        return "PENDING"
    if report["status"] == "partial":
        return "PARTIAL"
    return "FAIL"


def _scorecard_values(payload: dict):
    """(base, tuned, favorable delta, CI text) read from a gate payload.

    Read from the payload, not the packager report: the packager leaves values
    empty for partial gates, and a scorecard should still show measured deltas.
    """
    condition = payload["primary_condition"]
    base = payload["base"].get(condition)
    tuned = payload["tuned"].get(condition)
    sign = -1.0 if payload["direction"] == "minimize" else 1.0
    delta = sign * (tuned - base) if base is not None and tuned is not None else None
    ci = payload.get("delta_ci95")
    ci_text = f"[{ci[0]:+.4g}, {ci[1]:+.4g}]" if ci else "n/a"
    return base, tuned, delta, ci_text


def render_report(gates: list[dict], payloads: dict[str, dict], checks: list[dict], args,
                  out_dir: Path) -> tuple[str, bool]:
    """Markdown scorecard and the staging verdict. Returns (text, ready)."""
    required = release.required_gates(gates)
    evidence_ok = all(report["passed"] for report in required)
    blockers = [check for check in checks
                if not check["passed"] and check["id"] not in EXTERNAL_INPUT_CHECKS]
    external_missing = [check for check in checks
                        if not check["passed"] and check["id"] in EXTERNAL_INPUT_CHECKS]
    ready = evidence_ok and not blockers

    lines = [
        "# Release-gate scorecard",
        "",
        f"Generated by `{GENERATOR}` (aggregate mode). Reads local files only; "
        f"no paid API, no training. Bootstrap: percentile 95% CI, "
        f"{args.draws} draws, seed {args.seed}. Favorable delta: positive means "
        f"the tuned adapter beats base.",
        "",
        "## Scorecard",
        "",
        "| Gate | Role | Condition | Status | Base | Tuned | Favorable delta | 95% CI | Result |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for report in gates:
        payload = payloads[report["gate"]]
        role = "advisory" if report["advisory"] else "required"
        base, tuned, delta, ci_text = _scorecard_values(payload)
        delta_text = "n/a" if delta is None else f"{delta:+.4g}"
        lines.append(
            f"| {_cell(report['name'])} | {role} | {payload['primary_condition']} | "
            f"{report['status']} | {_fmt(base)} | {_fmt(tuned)} | {delta_text} | "
            f"{ci_text} | **{_result_label(report)}** |"
        )
    lines += ["", "## Gate notes", ""]
    for report in gates:
        payload = payloads[report["gate"]]
        note = f"- **{report['gate']}**: {_cell(report['reason'])}"
        ci = payload.get("delta_ci95")
        if ci and ci[0] <= 0 <= ci[1]:
            note += (" WARNING: the 95% CI spans zero, so the point estimate is not "
                     "distinguishable from no effect.")
        lines.append(note)

    lines += ["", "## Strict promotion checks (`package_hf_release.py --require-gates`)", "",
              "| Check | Result | Reason |", "|---|---|---|"]
    for check in checks:
        if check["passed"]:
            result = "PASS"
        elif check["id"] in EXTERNAL_INPUT_CHECKS:
            result = "EXTERNAL INPUT"
        else:
            result = "FAIL"
        lines.append(f"| {check['id']} | {result} | {_cell(check['reason'])} |")

    lines += ["", "## Verdict", ""]
    if ready:
        lines.append("**Gate evidence passes.** Candidate is ready for HF staging once the "
                     "external inputs below are supplied.")
    else:
        lines.append("**NOT READY for HF staging.**")
    if not evidence_ok:
        failing = [report["name"] for report in required if not report["passed"]]
        lines.append(f"- Required gates not passing: {'; '.join(failing)}.")
    for check in blockers:
        lines.append(f"- Blocking check `{check['id']}`: {check['reason']}")
    if external_missing:
        lines.append("- External inputs still needed for `--require-gates`: "
                     + ", ".join(f"`{check['id']}`" for check in external_missing) + ".")

    benchmark_dir = out_dir / "benchmarks"
    lines += [
        "",
        "## Stage command",
        "",
        "```",
        "python3 experiments/package_hf_release.py --adapter <adapter_dir> --output <staging_dir> \\",
        f"  --benchmark-rust {benchmark_dir / (release.RUST_GATE_ID + '.json')} \\",
        f"  --benchmark-pokerbench {benchmark_dir / 'pokerbench-suite.json'} \\",
        f"  --benchmark-slumbot {benchmark_dir / 'slumbot-hunl.json'} \\",
        f"  --benchmark-switching {benchmark_dir / (release.SWITCHING_GATE_ID + '.json')} \\",
        "  --diagnostics <diagnostics.json> --training-data-manifest <manifest.json> \\",
        "  --base-model-revision <revision> --require-gates",
        "```",
        "",
    ]
    return "\n".join(lines), ready


def run_aggregate(args) -> tuple[int, Path]:
    out_dir = Path(args.out_dir)
    payloads = build_payloads(args)
    paths = write_benchmarks(payloads, out_dir)
    parsed, errors = release.collect_benchmarks(paths)
    if errors:
        raise EvalInputError("emitted benchmark JSON failed the packager schema: "
                             + "; ".join(errors.values()))
    gates = release.evaluate_gates(parsed, errors)
    checks = release.strict_prechecks(parsed, errors, diagnostics=None,
                                      training_manifest_data=None, base_revision=None)
    checks.append(observed_fallback_check(payloads))
    text, ready = render_report(gates, payloads, checks, args, out_dir)
    report_path = out_dir / "REPORT.md"
    report_path.write_text(text, encoding="utf-8")
    for gate in gates:
        print(f"[{_result_label(gate)}] {gate['name']}: {gate['reason']}")
    print(f"REPORT: {report_path}")
    print("READY for HF staging (gate evidence)" if ready else "NOT READY for HF staging")
    return (0 if ready else 2), report_path


# ---------------------------------------------------------------------------
# Plan mode: print commands only
# ---------------------------------------------------------------------------


def _is_missing(path) -> bool:
    return path is None or not Path(path).is_file()


def _analysis_pending_runs(table_dir: Path) -> list[Path]:
    """Seed run dirs named in results.jsonl that still lack poker-lab analyze output."""
    results = table_dir / "results.jsonl"
    if not results.is_file():
        return []
    pending, seen = [], set()
    for row in read_jsonl(results):
        run = row.get("run")
        if not run:
            continue
        run_dir = table_dir / run
        if run_dir in seen:
            continue
        seen.add(run_dir)
        if not (run_dir / "analyze.json").is_file():
            pending.append(run_dir)
    return pending


def build_plan(args) -> list[str]:
    """Commands that produce every missing arm. Nothing is executed here."""
    work = Path(args.work_dir)
    pokerbench_base = Path(args.pokerbench_base or work / "pokerbench-base.jsonl")
    pokerbench_tuned = Path(args.pokerbench_tuned or work / "pokerbench-tuned.jsonl")
    slumbot_base = Path(args.slumbot_base or work / "slumbot-base.jsonl")
    slumbot_tuned = Path(args.slumbot_tuned or work / "slumbot-tuned.jsonl")
    table_dir = Path(args.rust_table_dir or work / "phase0" / "table-bench")
    learning_out = work / "learning"
    learning_runs = learning_out / "runs"
    analysis = Path(args.switching_analysis or learning_out / "analysis.json")
    poker_gguf = Path(args.poker_gguf) if args.poker_gguf else work / "poker.gguf"
    base_gguf = args.base_gguf
    slumbot_hands = args.slumbot_hands or DEFAULT_SLUMBOT_HANDS
    out_dir = args.out_dir or str(work / "scorecard")
    base_arm, tuned_arm = args.rust_base_arm, args.rust_tuned_arm
    spot_limit = f" --limit {args.expected_spots}" if args.expected_spots else ""

    lines = [
        "# eval_release_gates plan: these commands are printed, not executed.",
        "# Zero cost: every command is a local loopback llama-server or a local script.",
        "# Slumbot calls the free public slumbot.com API (no LLM spend); it is the only",
        "# non-loopback step. Ports are reused between steps: stop a server before the",
        "# next step that binds the same port.",
        "",
    ]

    if _is_missing(poker_gguf):
        if args.adapter_dir:
            base_arg = base_gguf or "<inkling-2-mini-base.gguf>"
            lines += [
                "# 1. Convert the LoRA adapter to GGUF (needs local gguf, numpy, safetensors, torch)",
                f"python3 {CONVERT_SCRIPT} {args.adapter_dir} {base_arg} {poker_gguf}",
                "",
            ]
        else:
            lines += ["# 1. Missing poker.gguf and no --adapter-dir given; pass --adapter-dir "
                      "to print the LoRA-to-GGUF conversion.", ""]

    base_env = f"INKLING_BASE={base_gguf} " if base_gguf else ""
    if _is_missing(pokerbench_base) or _is_missing(slumbot_base):
        lines += ["# 2. Serve base Inkling on loopback (no LoRA, default reasoning off)",
                  f"{base_env}{SERVE_SCRIPT} --port {args.base_port}", ""]
    if _is_missing(pokerbench_tuned) or _is_missing(slumbot_tuned):
        lines += ["# 3. Serve tuned Inkling (adapter loaded) on loopback",
                  f"{base_env}{SERVE_SCRIPT} --port {args.tuned_port} --lora {poker_gguf}", ""]
    if _is_missing(pokerbench_base):
        lines += ["# 4a. PokerBench, base",
                  f"python3 experiments/pokerbench_eval.py eval --endpoint "
                  f"http://127.0.0.1:{args.base_port} --model {args.base_model_name} "
                  f"--spots {args.spots} --out {pokerbench_base}{spot_limit}", ""]
    if _is_missing(pokerbench_tuned):
        lines += ["# 4b. PokerBench, tuned",
                  f"python3 experiments/pokerbench_eval.py eval --endpoint "
                  f"http://127.0.0.1:{args.tuned_port} --model {args.tuned_model_name} "
                  f"--spots {args.spots} --out {pokerbench_tuned}{spot_limit}", ""]
    if _is_missing(slumbot_base):
        lines += ["# 5a. Slumbot HUNL, base",
                  f"python3 experiments/slumbot_eval.py eval --endpoint "
                  f"http://127.0.0.1:{args.base_port} --model {args.base_model_name} "
                  f"--hands {slumbot_hands} --out {slumbot_base}", ""]
    if _is_missing(slumbot_tuned):
        lines += ["# 5b. Slumbot HUNL, tuned",
                  f"python3 experiments/slumbot_eval.py eval --endpoint "
                  f"http://127.0.0.1:{args.tuned_port} --model {args.tuned_model_name} "
                  f"--hands {slumbot_hands} --out {slumbot_tuned}", ""]

    incomplete = [arm for arm in (base_arm, tuned_arm) if table_arm_incomplete(table_dir, arm)]
    if incomplete:
        lora_arg = f" --lora {poker_gguf}"
        base_arg = f" --base {base_gguf}" if base_gguf else ""
        lines += [
            f"# 6. Rust 6-max table-bench for the incomplete arms ({', '.join(incomplete)}).",
            "# It launches its own llama-server per arm on port 9934: stop the step 2 server",
            "# first. Completed seeds are skipped on resume.",
            "cargo build --locked --bin poker-lab",
            f"python3 experiments/inkling_phase0_diag.py table-bench --out {table_dir.parent}"
            f"{lora_arg}{base_arg} --arms {base_arm} {tuned_arm}",
            "",
        ]
    pending_runs = _analysis_pending_runs(table_dir)
    if pending_runs:
        lines += ["# 6b. Per-seed luck adjustment (local poker-lab analyze, no grades needed)"]
        lines += [f"{POKER_LAB_BINARY} analyze {run} --json --no-grades > {run / 'analyze.json'}"
                  for run in pending_runs]
        lines.append("")

    if _is_missing(analysis):
        lines += [
            "# 7. Switching study (advisory). Stop the step 3 server first, then serve the",
            "# tuned model with reasoning on at low effort, as the study protocol requires.",
            f"{base_env}{SERVE_SCRIPT} --port {args.tuned_port} --reasoning on --effort low "
            f"--lora {poker_gguf}",
            f"python3 experiments/inkling_learning_study.py --url "
            f"http://127.0.0.1:{args.tuned_port} --runs {learning_runs} --out {learning_out} "
            f"--execute",
            f"python3 experiments/inkling_learning_study.py --analyze-only --runs {learning_runs} "
            f"--out {learning_out}",
            "",
        ]

    aggregate = [f"python3 -B experiments/eval_release_gates.py --mode aggregate --out-dir {out_dir}",
                 f"--rust-table-dir {table_dir} --rust-base-arm {base_arm} "
                 f"--rust-tuned-arm {tuned_arm}"]
    if args.rust_condition:
        aggregate.append(f"--rust-condition {args.rust_condition}")
    aggregate += [f"--pokerbench-base {pokerbench_base} --pokerbench-tuned {pokerbench_tuned}"]
    if args.expected_spots:
        aggregate.append(f"--expected-spots {args.expected_spots}")
    aggregate += [f"--slumbot-base {slumbot_base} --slumbot-tuned {slumbot_tuned}",
                  f"--slumbot-hands {slumbot_hands}",
                  f"--switching-analysis {analysis} --switching-direction {args.switching_direction}"]
    lines += ["# 8. Aggregate once the arms exist (writes benchmarks/*.json and REPORT.md)",
              " ".join(aggregate)]
    return lines


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--mode", choices=("aggregate", "plan"), required=True)
    cli.add_argument("--out-dir", help="aggregate: where benchmarks/ and REPORT.md go")
    cli.add_argument("--draws", type=int, default=DEFAULT_DRAWS)
    cli.add_argument("--seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    rust = cli.add_argument_group("Rust 6-max table-bench")
    rust.add_argument("--rust-table-dir", help="inkling_phase0_diag.py table-bench folder")
    rust.add_argument("--rust-base-arm", default=TABLE_BASE_ARM)
    rust.add_argument("--rust-tuned-arm", default=TABLE_TUNED_ARM)
    rust.add_argument("--rust-condition", choices=release.CONDITIONS,
                      help="override the condition inferred from manifest.json")
    rust.add_argument("--rust-luck-field",
                      help="per-seed result field holding a luck-adjusted bb/100 (overrides analyze)")
    pokerbench = cli.add_argument_group("PokerBench")
    pokerbench.add_argument("--pokerbench-base")
    pokerbench.add_argument("--pokerbench-tuned")
    pokerbench.add_argument("--expected-spots", type=int, default=None)
    slumbot = cli.add_argument_group("Slumbot HUNL")
    slumbot.add_argument("--slumbot-base")
    slumbot.add_argument("--slumbot-tuned")
    slumbot.add_argument("--slumbot-hands", type=int, default=None)
    switching = cli.add_argument_group("switching study (advisory)")
    switching.add_argument("--switching-analysis")
    switching.add_argument("--switching-direction", default=SWITCHING_DIRECTION)
    plan = cli.add_argument_group("plan mode")
    plan.add_argument("--work-dir", default="runs/release-gates")
    plan.add_argument("--adapter-dir", help="PEFT LoRA folder to convert")
    plan.add_argument("--base-gguf", help="Inkling-2-Mini base GGUF")
    plan.add_argument("--poker-gguf", help="converted LoRA GGUF (default: <work-dir>/poker.gguf)")
    plan.add_argument("--spots", default="<pokerbench-test-spots.jsonl>")
    plan.add_argument("--base-port", type=int, default=DEFAULT_BASE_PORT)
    plan.add_argument("--tuned-port", type=int, default=DEFAULT_TUNED_PORT)
    plan.add_argument("--base-model-name", default=DEFAULT_BASE_MODEL_NAME)
    plan.add_argument("--tuned-model-name", default=DEFAULT_TUNED_MODEL_NAME)
    return cli


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    if args.draws < 1:
        print("error: --draws must be at least 1", file=sys.stderr)
        return 1
    try:
        if args.mode == "plan":
            print("\n".join(build_plan(args)))
            return 0
        if not args.out_dir:
            print("error: --out-dir is required in aggregate mode", file=sys.stderr)
            return 1
        exit_code, _ = run_aggregate(args)
    except EvalInputError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
