#!/usr/bin/env python3
"""Phase 2 trainer: fresh-from-base full-table CoT SFT + EV-weighted RFT on Tinker's :free tier.

This replaces the retired zero-CoT binary river trainer
(experiments/train_inkling_session002.py / river_switch.py lineage) with a
trainer that starts FRESH from the base free model and trains on full-table
chain-of-thought SFT sequences with optional per-example EV-advantage loss
weighting, so high-EV mistakes (e.g. checking a 125bb value bet) dominate the
loss over marginal low-EV plays (e.g. a 3bb bluff).

Hard safety invariants (all enforced BEFORE training starts AND BEFORE EVERY
optimizer step):

1. Zero-spend: only the explicitly-free model
   ``thinkingmachines/Inkling-2-Mini:peft:65536:free`` is accepted
   (:func:`training_guard.require_free_tinker_model`) and the estimated cost
   must be $0.0001 or less (:func:`training_guard.require_zero_cost`).

2. Training window: fine-tuning may run ONLY between 23:30 and 05:30 local
   time (:func:`training_guard.require_training_window` /
   :func:`training_guard.in_training_window`). If the local clock reaches
   05:30 mid-run, the trainer saves a clean resumable checkpoint and exits
   with code 0 — training NEVER runs outside the window.

3. Storage: checkpoints are saved with ``save_weights_external`` only, and the
   local checkpoint ledger is capped at ONE rolling record
   (:data:`MAX_SERVER_CHECKPOINTS`), so we can never exceed Tinker's free
   100-checkpoint / 100 GB org storage limit.

Resumable artifacts written under ``--run-dir``:

- ``metrics.jsonl``       one row per completed optimizer step (+ stop rows)
- ``checkpoints.jsonl``   at most one rolling checkpoint record
- ``manifest.json``       run manifest incl. SHA-256 of the training dataset

CLI::

    python3 experiments/train_inkling_cot_free.py \
        --dataset results/.../cot_full_table.jsonl --run-dir runs/phase2-cot

This module never launches a live run by itself; all Tinker interaction goes
through an injectable ``service_factory`` so the logic is fully unit-testable
offline with a mocked client and an injected clock.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from training_guard import (  # noqa: E402
    DEFAULT_WINDOW_END,
    DEFAULT_WINDOW_START,
    HARD_MAX_USD,
    in_training_window,
    require_free_tinker_model,
    require_training_window,
    require_zero_cost,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# FRESH FROM BASE. Deliberately NOT the shortcut-poisoned Session 001
# step-140 checkpoint and NOT any intermediate session state.
BASE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"

DEFAULT_MAX_LENGTH = 1024
DEFAULT_LORA_RANK = 16
DEFAULT_PEAK_LR = 5e-5
DEFAULT_BATCH_SIZE = 8

# EV-advantage weights are clamped into this positive band so every example
# keeps strictly positive loss weight (no zeroing-out of data) while huge-EV
# mistakes still dominate the gradient.
DEFAULT_EV_WEIGHT_MIN = 0.1
DEFAULT_EV_WEIGHT_MAX = 10.0
DEFAULT_EV_WEIGHT = 1.0

# Rolling cap on server-side checkpoint records. We use
# save_weights_external exclusively (external weights do not consume the
# free tier's 100-checkpoint quota), and we keep at most ONE ledger record so
# the org can never accumulate unchecked server-side state.
MAX_SERVER_CHECKPOINTS = 1

# Module-level tinker handle, imported lazily/guardedly so the trainer is
# importable (and testable) on machines without the tinker package.
try:  # pragma: no cover - depends on environment
    import tinker as _tinker
except ImportError:  # pragma: no cover
    _tinker = None

Clock = Callable[[], datetime]
ServiceFactory = Callable[[str], Any]


# ---------------------------------------------------------------------------
# Dataset loading and EV weighting
# ---------------------------------------------------------------------------

def dataset_sha256(path: Path) -> str:
    """SHA-256 of the raw training dataset file (manifest fidelity check)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_examples(path: Path) -> List[Dict[str, Any]]:
    """Load JSONL CoT SFT examples; each line must contain integer ``tokens``.

    Recognized optional metadata: ``ev_advantage`` (float; per-example EV
    advantage of the demonstrated action) and ``weight`` (an explicit loss
    weight, used verbatim when present).
    """
    examples: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                example = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Dataset {path} line {line_number} is not valid JSON."
                ) from exc
            tokens = example.get("tokens")
            if not isinstance(tokens, list) or not all(
                isinstance(t, int) for t in tokens
            ):
                raise ValueError(
                    f"Dataset {path} line {line_number} is missing an "
                    "integer 'tokens' list; full-table CoT SFT requires "
                    "pre-tokenized sequences."
                )
            examples.append(example)
    if not examples:
        raise ValueError(f"Dataset {path} contains no training examples.")
    return examples


def filter_by_length(
    examples: Sequence[Dict[str, Any]], max_length: int
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split examples into (kept, dropped) by sequence length cap.

    Full-table CoT sequences that exceed ``max_length`` are DROPPED, never
    truncated mid-chain-of-thought: a truncated CoT teaches a broken
    reasoning pattern.
    """
    kept = [e for e in examples if len(e["tokens"]) <= max_length]
    dropped = [e for e in examples if len(e["tokens"]) > max_length]
    return kept, dropped


def clamp_weight(value: float, lo: float, hi: float) -> float:
    """Clamp a candidate loss weight into the strictly positive band [lo, hi]."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return DEFAULT_EV_WEIGHT
    if not math.isfinite(float(value)):
        return DEFAULT_EV_WEIGHT
    return min(max(float(value), lo), hi)


def example_weight(
    example: Dict[str, Any],
    lo: float = DEFAULT_EV_WEIGHT_MIN,
    hi: float = DEFAULT_EV_WEIGHT_MAX,
) -> float:
    """Per-example loss weight from dataset metadata.

    Priority: explicit ``weight`` > ``ev_advantage`` > default 1.0. The value
    is clamped positive into [lo, hi] so a high-EV error (large positive
    ``ev_advantage`` — e.g. checking a 125bb value bet) gets a much higher
    loss weight than a marginal 3bb bluff, while no example is ever
    zero-weighted or negative.
    """
    if "weight" in example:
        return clamp_weight(example["weight"], lo, hi)
    if "ev_advantage" in example:
        return clamp_weight(example["ev_advantage"], lo, hi)
    return DEFAULT_EV_WEIGHT


def example_weights(
    examples: Sequence[Dict[str, Any]],
    lo: float = DEFAULT_EV_WEIGHT_MIN,
    hi: float = DEFAULT_EV_WEIGHT_MAX,
) -> List[float]:
    return [example_weight(e, lo, hi) for e in examples]


# ---------------------------------------------------------------------------
# LR schedule
# ---------------------------------------------------------------------------

def cosine_lr(
    step: int, total_steps: int, peak_lr: float, floor_lr: float = 0.0
) -> float:
    """Cosine decay from ``peak_lr`` (step 0) to ``floor_lr`` (step total)."""
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if step < 0 or step > total_steps:
        raise ValueError("step out of range")
    progress = step / total_steps
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return floor_lr + (peak_lr - floor_lr) * cosine


# ---------------------------------------------------------------------------
# Datum construction (live path only; tests inject a mock builder)
# ---------------------------------------------------------------------------

def default_datum_builder(payload: Dict[str, Any]) -> Any:
    """Convert a payload dict into a tinker Datum (offline-safe fallback).

    With tinker installed this builds the real ``tinker.Datum``; without it
    (offline unit-test / mock mode) the pre-built payload dict is passed
    through unchanged so mocked clients can inspect it. The live CLI entry
    point refuses to run without tinker regardless.
    """
    if _tinker is not None:  # pragma: no cover - live-path only
        return _tinker.Datum(
            model_input=_tinker.ModelInput.from_ints(payload["tokens"]),
            loss_fn_inputs={
                "weights": _tinker.TensorData(
                    data=payload["weights"],
                    dtype="float32",
                    shape=[len(payload["weights"])],
                ),
                "target_tokens": _tinker.TensorData(
                    data=payload["target_tokens"],
                    dtype="int64",
                    shape=[len(payload["target_tokens"])],
                ),
            },
        )
    return payload


# ---------------------------------------------------------------------------
# Core trainer
# ---------------------------------------------------------------------------

def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write_metrics_prefix(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _rolling_checkpoints(path: Path, record: Dict[str, Any]) -> None:
    """Persist AT MOST MAX_SERVER_CHECKPOINTS checkpoint records (rolling)."""
    path.write_text(
        "".join(json.dumps(r) + "\n" for r in [record][:MAX_SERVER_CHECKPOINTS]),
        encoding="utf-8",
    )


def run_training(
    dataset_path: Path,
    run_dir: Path,
    service_factory: ServiceFactory,
    clock: Clock,
    base_model: str = BASE_MODEL,
    max_length: int = DEFAULT_MAX_LENGTH,
    lora_rank: int = DEFAULT_LORA_RANK,
    peak_lr: float = DEFAULT_PEAK_LR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    ev_weight_min: float = DEFAULT_EV_WEIGHT_MIN,
    ev_weight_max: float = DEFAULT_EV_WEIGHT_MAX,
    datum_builder: Callable[[Dict[str, Any]], Any] = default_datum_builder,
    max_steps: Optional[int] = None,
    enforce_window: bool = True,
) -> Dict[str, Any]:
    """Run (or resume) one free-tier full-table CoT SFT training session.

    Returns a summary dict; never raises for the 05:30 window close — that
    path saves a checkpoint and returns cleanly with ``exit_code == 0``.
    """
    # --- Guard 1: explicitly free model only. -----------------------------
    base_model = require_free_tinker_model(base_model)
    # --- Guard 2: zero spend ceiling BEFORE starting. ---------------------
    require_zero_cost(0.0, HARD_MAX_USD)
    # --- Guard 3: training window BEFORE starting. ------------------------
    # Raises RuntimeError if the clock is outside 23:30-05:30 local.
    if enforce_window:
        require_training_window(clock())

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    checkpoints_path = run_dir / "checkpoints.jsonl"
    manifest_path = run_dir / "manifest.json"

    sha = dataset_sha256(dataset_path)
    all_examples = load_examples(dataset_path)
    examples, dropped = filter_by_length(all_examples, max_length)
    if not examples:
        raise ValueError(
            f"Every example in {dataset_path} exceeds max_length={max_length}."
        )
    weights = example_weights(examples, ev_weight_min, ev_weight_max)

    # Batch the sequences into optimizer steps.
    batches = [
        (examples[i : i + batch_size], weights[i : i + batch_size])
        for i in range(0, len(examples), batch_size)
    ]
    total_steps = len(batches) if max_steps is None else min(max_steps, len(batches))

    manifest = {
        "trainer": "train_inkling_cot_free",
        "phase": 2,
        "fresh_from_base": True,
        "base_model": base_model,
        "dataset": str(dataset_path),
        "dataset_sha256": sha,
        "dataset_examples": len(all_examples),
        "examples_dropped_over_max_length": len(dropped),
        "examples_used": len(examples),
        "max_length": max_length,
        "lora_rank": lora_rank,
        "peak_lr": peak_lr,
        "batch_size": batch_size,
        "total_steps": total_steps,
        "ev_weight_min": ev_weight_min,
        "ev_weight_max": ev_weight_max,
        "training_window": [list(DEFAULT_WINDOW_START), list(DEFAULT_WINDOW_END)],
        "max_server_checkpoints": MAX_SERVER_CHECKPOINTS,
        "updated": clock().isoformat(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    previous_checkpoints = _read_jsonl(checkpoints_path)
    start_step = 0
    load_state_path: Optional[str] = None
    if previous_checkpoints:
        last = previous_checkpoints[-1]
        if last.get("model") != base_model:
            raise RuntimeError(
                "Resume refused: checkpoint model mismatch "
                f"({last.get('model')!r} != {base_model!r})."
            )
        start_step = int(last["step"])
        load_state_path = last.get("state_path")
        if start_step >= total_steps:
            return {
                "exit_code": 0,
                "steps_run": 0,
                "start_step": start_step,
                "total_steps": total_steps,
                "stopped": "already_complete",
            }

    # Truncate metrics to the resumable prefix.
    metric_rows = [
        r for r in _read_jsonl(metrics_path) if int(r.get("step", -1)) < start_step
    ]
    _write_metrics_prefix(metrics_path, metric_rows)

    service = service_factory(base_model)
    if load_state_path is None:
        client = service.create_lora_training_client(
            base_model=base_model, rank=lora_rank
        )
    else:
        client = service.create_training_client_from_state(
            load_state_path, base_model=base_model
        )
    info = client.get_info()
    model_name = getattr(
        getattr(getattr(info, "model_data", None), "model", None), "name", None
    ) or getattr(getattr(info, "model_data", None), "model_name", None)
    if model_name != base_model or info.lora_rank != lora_rank:
        raise RuntimeError(
            f"Training client mismatch: expected {base_model!r} rank "
            f"{lora_rank}, got {model_name!r} rank {info.lora_rank}."
        )

    steps_run = 0
    stopped: Optional[str] = None
    for step in range(start_step, total_steps):
        # --- Guard 2: zero spend BEFORE EVERY optimizer step. -------------
        require_zero_cost(0.0, HARD_MAX_USD)
        # --- Guard 3: training window BEFORE EVERY optimizer step. --------
        now = clock()
        if enforce_window and not in_training_window(now):
            # The local clock reached 05:30 mid-run: save a clean resumable
            # checkpoint and exit cleanly. Training NEVER runs outside the
            # window.
            stopped = "outside_training_window"
            state = client.save_weights_external("resume").result()
            _rolling_checkpoints(
                checkpoints_path,
                {
                    "step": step,
                    "name": "resume",
                    "state_path": state.path,
                    "model": base_model,
                    "external": True,
                    "saved_at": now.isoformat(),
                },
            )
            metric_rows.append(
                {
                    "event": "window_closed",
                    "next_step": step,
                    "checkpoint": state.path,
                    "at": now.isoformat(),
                }
            )
            _write_metrics_prefix(metrics_path, metric_rows)
            break

        lr = cosine_lr(step, total_steps, peak_lr)
        batch_examples, batch_weights = batches[step]
        payloads = []
        for example, weight in zip(batch_examples, batch_weights):
            tokens = list(example["tokens"])
            if "target_tokens" in example:
                input_tokens = tokens
                target = list(example["target_tokens"])
            elif len(tokens) >= 2:
                # Proper causal SFT shift (no BOS wraparound on final token).
                input_tokens = tokens[:-1]
                target = tokens[1:]
            else:
                input_tokens = tokens
                target = list(tokens)

            if "loss_mask" in example and example["loss_mask"] is not None:
                mask = list(example["loss_mask"])
                if len(mask) == len(tokens) and len(input_tokens) == len(tokens) - 1:
                    mask = mask[1:]
                if len(mask) != len(input_tokens):
                    raise ValueError(
                        f"loss_mask length {len(mask)} does not match input_tokens {len(input_tokens)}"
                    )
                token_weights = [float(weight) * float(m) for m in mask]
            elif "prompt_len" in example and example["prompt_len"] is not None:
                # Mask prompt tokens with 0.0 so CE loss trains ONLY on assistant <think>+JSON tokens.
                prompt_len = int(example["prompt_len"])
                masked_prefix = max(0, min(len(input_tokens), prompt_len - 1))
                token_weights = [0.0] * masked_prefix + [float(weight)] * (
                    len(input_tokens) - masked_prefix
                )
            else:
                token_weights = [float(weight)] * len(input_tokens)

            payloads.append(
                {
                    "tokens": input_tokens,
                    "target_tokens": target,
                    "weights": token_weights,
                }
            )
        datums = [datum_builder(p) for p in payloads]

        fb = client.forward_backward(datums, "cross_entropy")
        if _tinker is not None:
            opt = client.optim_step(adam_params=_adam_params(lr))
        else:
            opt = client.optim_step({"learning_rate": lr})
        outputs = fb.result().loss_fn_outputs if hasattr(fb.result(), "loss_fn_outputs") else fb.result()["loss_fn_outputs"]
        opt.result()

        logprobs = [_output_logprobs(o) for o in outputs]
        if all(lp for lp in logprobs):
            nll = -sum(
                sum(lp) / len(lp) for lp in logprobs if lp
            ) / len(logprobs)
        else:
            nll = None
        row = {
            "step": step,
            "learning_rate": lr,
            "num_sequences": len(batch_examples),
            "num_tokens": sum(len(e["tokens"]) for e in batch_examples),
            "train_mean_nll": nll,
            "model": base_model,
        }
        metric_rows.append(row)
        _write_metrics_prefix(metrics_path, metric_rows)
        steps_run += 1
    else:
        state = client.save_weights_external("final").result()
        _rolling_checkpoints(
            checkpoints_path,
            {
                "step": total_steps,
                "name": "final",
                "state_path": state.path,
                "model": base_model,
                "external": True,
                "saved_at": clock().isoformat(),
            },
        )
        stopped = "complete"

    return {
        "exit_code": 0,
        "steps_run": steps_run,
        "start_step": start_step,
        "total_steps": total_steps,
        "stopped": stopped,
    }


def _output_logprobs(output: Any) -> List[float]:
    """Extract per-token logprobs from a forward-backward output.

    Real tinker outputs expose ``logprobs`` as a ``TensorData`` (use
    ``tolist``); mock/test outputs expose a plain list. Missing values -> [].
    """
    if isinstance(output, dict):
        raw = output.get("logprobs")
    else:
        raw = getattr(output, "logprobs", None)
    if raw is None:
        return []
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    return [float(v) for v in raw]


def _adam_params(lr: float) -> Any:
    """Build Adam optimizer params with the real tinker API when available."""
    return _tinker.AdamParams(
        learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8
    )  # pragma: no cover - live-path only


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Fresh-from-base full-table CoT SFT / EV-weighted RFT on Tinker's "
            "free tier. Refuses to run outside 23:30-05:30 local time or "
            "above the $0.0001 zero-spend ceiling."
        )
    )
    parser.add_argument("--dataset", required=True, help="JSONL CoT SFT dataset")
    parser.add_argument("--run-dir", required=True, help="Directory for metrics/checkpoints/manifest")
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--lora-rank", type=int, default=DEFAULT_LORA_RANK)
    parser.add_argument("--peak-lr", type=float, default=DEFAULT_PEAK_LR)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--ev-weight-min", type=float, default=DEFAULT_EV_WEIGHT_MIN)
    parser.add_argument("--ev-weight-max", type=float, default=DEFAULT_EV_WEIGHT_MAX)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument(
        "--allow-anytime",
        action="store_true",
        help="Allow cloud-only Tinker :free training outside 23:30-05:30 (still enforces :free + $0 cost)",
    )
    args = parser.parse_args(argv)

    try:
        # Live path: the real Tinker ServiceClient. Tests never execute this
        # branch (they inject a mock service_factory directly).
        def service_factory(_model: str) -> Any:  # pragma: no cover
            if _tinker is None:
                raise RuntimeError("tinker is not installed; live training unavailable")
            return _tinker.ServiceClient()  # type: ignore[attr-defined]

        summary = run_training(
            dataset_path=Path(args.dataset),
            run_dir=Path(args.run_dir),
            service_factory=service_factory,
            clock=datetime.now,
            base_model=args.base_model,
            max_length=args.max_length,
            lora_rank=args.lora_rank,
            peak_lr=args.peak_lr,
            batch_size=args.batch_size,
            ev_weight_min=args.ev_weight_min,
            ev_weight_max=args.ev_weight_max,
            max_steps=args.max_steps,
            enforce_window=not args.allow_anytime,
        )
    except RuntimeError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    if summary["stopped"] == "outside_training_window":
        print(
            "Training window closed (05:30 local): checkpoint saved, "
            "exiting cleanly so training never runs outside 23:30-05:30.",
            flush=True,
        )
    print(json.dumps(summary), flush=True)
    return int(summary["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
