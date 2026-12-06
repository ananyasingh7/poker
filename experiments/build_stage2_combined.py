#!/usr/bin/env python3
# ABOUTME: Merges Stage 2A/2B policy.v1 CoT SFT files into one validated combined dataset.
# ABOUTME: Optionally tokenizes with the base model's tml_v0 renderer into a Tinker-ready token JSONL.
"""Combine Stage 2A + Stage 2B full-table CoT SFT examples.

``experiments/build_fulltable_sft.py`` writes one policy.v1 file per stage.
This script merges those stage files into the single combined dataset the
Phase 2 trainer consumes (``data/phase2-sft/stage2a_2b_cot.jsonl``) and, with
``--tokenize``, a pre-tokenized JSONL for ``train_inkling_cot_free.py``.

Re-validation on the merged union (the per-stage builds already ran the same
checks, but cross-stage overlap and the combined action-class balance are only
visible here):

* every example passes ``verify_example_consistency`` (CoT final action equals
  the strict JSON action; a mismatch aborts the build) and
  ``validate_action_dict``;
* zero duplicate prompts across the union (``meta.prompt_sha256``);
* zero prompt overlap against held-out dev/test/exam files
  (``--exclude-prompts``, sharing the ``build_fulltable_sft`` collectors);
* no single action class may exceed ``--max-class-share`` (default 0.55),
  the Session 003/005 mode-collapse guard;
* a SHA-256 manifest plus combined statistics by street, action class and
  source.

Tokenization uses the Tinker cookbook's ``tml_v0`` renderer with the base
model's tokenizer (``--tokenizer-model``, default
``thinkingmachines/Inkling-2-Mini``), exactly the renderer of the Sessions
001-005 chat_sl recipe. Sequences beyond ``--max-length`` are dropped (never
truncated mid-CoT) and the dropped count is reported. Each token row carries
``tokens`` plus the trainer-recognized ``weight`` metadata (default 1.0), and
is linked to its policy.v1 row by ``prompt_sha256``.

CLI::

    python3 -B experiments/build_stage2_combined.py \\
        --stage2a data/phase2-sft/stage2a-cot.jsonl \\
        --stage2b data/phase2-sft/stage2b-*-cot.jsonl \\
        --out data/phase2-sft/stage2a_2b_cot.jsonl \\
        --tokens-out data/phase2-sft/stage2a_2b_cot.tokens.jsonl \\
        --manifest data/phase2-sft/stage2a_2b_cot.manifest.json \\
        --tokenize --max-length 2048
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_fulltable_sft import (  # noqa: E402
    DEFAULT_MAX_CLASS_SHARE,
    collect_exclude_hashes,
    prompt_hash,
    validate_action_dict,
    validate_class_imbalance,
    validate_prompt_leakage,
    verify_example_consistency,
    write_manifest,
)
from train_inkling_cot_free import BASE_MODEL  # noqa: E402
from train_inkling_cot_free import DEFAULT_MAX_LENGTH as DEFAULT_TOKEN_MAX_LENGTH  # noqa: E402

POLICY_SCHEMA = "policy.v1"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def read_examples(path: str | Path) -> List[Dict[str, Any]]:
    """Read a policy.v1 JSONL file produced by ``build_fulltable_sft``."""
    examples: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                example = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number} is not valid JSON.") from exc
            required = {"system", "user", "assistant", "action", "messages", "meta"}
            missing = required - example.keys()
            if missing:
                raise ValueError(
                    f"{path}:{line_number} is missing fields {sorted(missing)}"
                )
            examples.append(example)
    return examples


def merge_examples(
    examples: Sequence[Dict[str, Any]],
    exclude_hashes: set[str] | None = None,
    max_class_share: float = DEFAULT_MAX_CLASS_SHARE,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Re-validate every example and dedupe the union; returns (unique, rejected)."""
    rejected: Dict[str, int] = {}
    unique: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for index, example in enumerate(examples, start=1):
        reason: str | None = None
        if not isinstance(example.get("meta"), dict):
            reason = "meta is not an object"
        elif not isinstance(example["meta"].get("prompt_sha256"), str):
            reason = "missing meta.prompt_sha256"
        else:
            action = example.get("action")
            if action not in ("fold", "check", "call", "raise_to"):
                reason = f"unusable action {action!r}"
            elif not verify_example_consistency(
                example["assistant"], action, example.get("amount")
            ):
                reason = "CoT/action consistency verification failed"
            else:
                try:
                    validate_action_dict(action, example.get("amount"))
                except (ValueError, TypeError) as exc:
                    reason = str(exc)
        if reason:
            rejected[reason] = rejected.get(reason, 0) + 1
            continue
        digest = example["meta"]["prompt_sha256"]
        if digest in seen:
            rejected["duplicates"] = rejected.get("duplicates", 0) + 1
            continue
        seen.add(digest)
        unique.append(example)

    if not unique:
        raise ValueError("no examples produced; refusing to write an empty dataset")
    validate_class_imbalance(unique, max_class_share)
    validate_prompt_leakage(unique, exclude_hashes or set())
    return unique, rejected


def combined_stats(
    examples: Sequence[Dict[str, Any]], rejected: Dict[str, int]
) -> Dict[str, Any]:
    stats: Dict[str, Any] = {
        "total": len(examples),
        "by_street": {},
        "by_action": {},
        "by_source": {},
        "rejected": dict(rejected),
    }
    for example in examples:
        meta = example["meta"]
        street = meta.get("street") or "unknown"
        source = meta.get("source") or "unknown"
        stats["by_street"][street] = stats["by_street"].get(street, 0) + 1
        stats["by_action"][example["action"]] = (
            stats["by_action"].get(example["action"], 0) + 1
        )
        stats["by_source"][source] = stats["by_source"].get(source, 0) + 1
    return stats


def write_dataset(
    examples: Sequence[Dict[str, Any]], out_path: str | Path
) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, sort_keys=True) + "\n")


# ---------------------------------------------------------------------------
# Tokenization (Tinker tml_v0 renderer, same as Sessions 001-005)
# ---------------------------------------------------------------------------

def default_tokenizer_factory(
    tokenizer_model: str,
) -> Tuple[Any, Any]:
    """Return ``(renderer, tokenizer)`` for the base model, cookbook-style."""
    try:
        from tinker_cookbook import renderers, tokenizer_utils  # type: ignore
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            f"--tokenize requires the tinker_cookbook package; {exc}"
        ) from exc
    tokenizer = tokenizer_utils.get_tokenizer(tokenizer_model)
    try:
        renderer = renderers.get_renderer("tml_v0", tokenizer, model_name=tokenizer_model)
    except TypeError:
        renderer = renderers.get_renderer("tml_v0", tokenizer)
    return renderer, tokenizer


_THINK_SPLIT_RE = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.DOTALL)


def tokenize_examples(
    examples: Sequence[Dict[str, Any]],
    tokenizer_model: str = BASE_MODEL.split(":")[0],
    renderer_factory: Callable[[str], Tuple[Any, Any]] | None = None,
    weight_of: Callable[[Dict[str, Any]], float] | None = None,
    effort: float | None = None,
    native_thinking: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Render each policy.v1 / poker_action_v2 example into trainer-ready token rows.

    Preserves the renderer's exact assistant-only ``loss_mask`` and per-example EV
    ``weight``. When ``native_thinking=True``, splits assistant ``<think>...</think>``
    blocks into native Inkling ``[{"type":"thinking"}, {"type":"text"}]`` content parts
    so SFT matches Inkling-2-Mini's native ``<|content_thinking|>`` format.
    """
    if renderer_factory is None:
        renderer_factory = default_tokenizer_factory
    if weight_of is None:
        weight_of = lambda example: float(  # noqa: E731
            example.get("weight", example.get("ev_advantage", 1.0))
        )
    renderer, _tokenizer = renderer_factory(tokenizer_model)
    supports_effort = (
        effort is not None
        and "effort" in inspect.signature(renderer.build_supervised_example).parameters
    )
    rows: List[Dict[str, Any]] = []
    dropped: Dict[str, int] = {"over_max_length": 0, "render_error": 0}
    for example in examples:
        messages = [
            _as_renderer_message(message, native_thinking=native_thinking)
            for message in example["messages"]
        ]
        try:
            if supports_effort:
                model_input, mask = renderer.build_supervised_example(
                    messages, effort=float(effort)
                )
            else:
                model_input, mask = renderer.build_supervised_example(
                    messages,
                )
            tokens = list(model_input.to_ints())
            loss_mask = (
                [float(x) for x in mask.tolist()]
                if hasattr(mask, "tolist")
                else ([float(x) for x in mask] if mask is not None else None)
            )
        except Exception:  # noqa: BLE001 - renderer rejects malformed roles
            dropped["render_error"] += 1
            continue
        row_out: Dict[str, Any] = {
            "tokens": tokens,
            "weight": weight_of(example),
            "prompt_sha256": example["meta"]["prompt_sha256"],
            "action": example["action"],
            "amount": example.get("amount"),
            "source": example["meta"].get("source"),
            "street": example["meta"].get("street"),
        }
        if loss_mask is not None and len(loss_mask) == len(tokens):
            row_out["loss_mask"] = loss_mask
        rows.append(row_out)
    return rows, dropped


def _as_renderer_message(message: Any, *, native_thinking: bool = False) -> Any:
    role = message["role"]
    content = message["content"]
    if native_thinking and role == "assistant" and isinstance(content, str):
        m = _THINK_SPLIT_RE.match(content)
        if m:
            think_text = m.group(1).strip()
            answer_text = m.group(2).strip()
            if think_text and answer_text:
                return {
                    "role": role,
                    "content": [
                        {"type": "thinking", "thinking": think_text},
                        {"type": "text", "text": answer_text},
                    ],
                }
    return {"role": role, "content": content}


def filter_token_rows(
    rows: Sequence[Dict[str, Any]], max_length: int
) -> Tuple[List[Dict[str, Any]], int]:
    kept = [row for row in rows if len(row["tokens"]) <= max_length]
    return kept, len(rows) - len(kept)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Merge Stage 2A/2B policy.v1 CoT SFT files into the combined "
            "dataset plus SHA-256 manifest (optionally tokenized)."
        )
    )
    parser.add_argument(
        "--stage2a",
        nargs="*",
        default=[],
        help="Stage 2A policy.v1 JSONL files",
    )
    parser.add_argument(
        "--stage2b",
        nargs="*",
        default=[],
        help="Stage 2B policy.v1 JSONL files",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Combined policy.v1 JSONL output path",
    )
    parser.add_argument(
        "--manifest",
        required=True,
        help="Combined manifest JSON path (SHA-256 of the combined file)",
    )
    parser.add_argument(
        "--stats",
        default=None,
        help="Combined stats JSON path",
    )
    parser.add_argument(
        "--exclude-prompts",
        nargs="*",
        default=[],
        help="Held-out dev/test/exam files for the prompt-leakage guard",
    )
    parser.add_argument(
        "--max-class-share",
        type=float,
        default=DEFAULT_MAX_CLASS_SHARE,
        help="Maximum allowed share per action class (mode-collapse guard)",
    )
    parser.add_argument(
        "--tokenize",
        action="store_true",
        help="Also write a pre-tokenized JSONL for the Phase 2 trainer",
    )
    parser.add_argument(
        "--tokens-out",
        default=None,
        help="Tokenized JSONL output path (required with --tokenize)",
    )
    parser.add_argument(
        "--tokenizer-model",
        default=BASE_MODEL.split(":")[0],
        help="Model whose tokenizer renders the tml_v0 sequences",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=DEFAULT_TOKEN_MAX_LENGTH,
        help="Drop tokenized sequences longer than this (never truncate)",
    )
    parser.add_argument(
        "--effort",
        type=float,
        default=None,
        help="Optional TmlV0Renderer reasoning effort in [0.0, 1.0) (e.g. 0.3 for low)",
    )
    parser.add_argument(
        "--native-thinking",
        action="store_true",
        help="Render assistant <think>...</think> blocks as native Inkling <|content_thinking|> parts",
    )
    return parser


def main(argv: List[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    examples: List[Dict[str, Any]] = []
    for path in list(args.stage2a) + list(args.stage2b):
        examples.extend(read_examples(path))
    if not examples:
        raise ValueError("no input examples; refusing to write an empty dataset")

    exclude = (
        collect_exclude_hashes(args.exclude_prompts)
        if args.exclude_prompts
        else set()
    )
    unique, rejected = merge_examples(
        examples, exclude_hashes=exclude, max_class_share=args.max_class_share
    )
    write_dataset(unique, args.out)
    stats = combined_stats(unique, rejected)

    token_report: Dict[str, Any] | None = None
    if args.tokenize:
        if not args.tokens_out:
            raise ValueError("--tokens-out is required with --tokenize")
        rows, dropped = tokenize_examples(
            unique,
            tokenizer_model=args.tokenizer_model,
            effort=args.effort,
            native_thinking=args.native_thinking,
        )
        rows, over_length = filter_token_rows(rows, args.max_length)
        if not rows:
            raise ValueError(
                f"Every tokenized example exceeds max_length={args.max_length}."
            )
        dropped["over_max_length"] += over_length
        write_dataset(rows, args.tokens_out)
        token_report = {
            "tokens_out": str(args.tokens_out),
            "tokenizer_model": args.tokenizer_model,
            "renderer": "tml_v0",
            "rows": len(rows),
            "max_length": args.max_length,
            "dropped": dropped,
            "sha256": hashlib.sha256(
                Path(args.tokens_out).read_bytes()
            ).hexdigest(),
        }
        stats["tokenized"] = token_report

    out = Path(args.out)
    stats_path = Path(args.stats) if args.stats else Path(str(out) + ".stats.json")
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(
        json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    inputs = list(args.stage2a) + list(args.stage2b)
    manifest = write_manifest(
        args.manifest,
        out,
        schema=POLICY_SCHEMA,
        stage="combined",
        input=inputs,
        max_class_share=args.max_class_share,
        stats=stats,
        tokenized=token_report,
    )
    print(f"Wrote {len(unique)} combined examples to {out}")
    if token_report:
        print(
            f"Tokenized {token_report['rows']} sequences to {args.tokens_out} "
            f"(dropped {token_report['dropped']})"
        )
    print(f"Manifest written to {args.manifest} (sha256 {manifest['sha256'][:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
