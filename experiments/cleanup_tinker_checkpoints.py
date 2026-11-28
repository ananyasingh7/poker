#!/usr/bin/env python3
# ABOUTME: Dry-run-by-default cleanup of intermediate Tinker checkpoints, guarded by an immutable protected keep-list.
# ABOUTME: Deletes only with BOTH --execute and --confirm-human-approval; listing is read-only and never deletes.
"""Plan (and, only when explicitly approved, perform) deletion of intermediate Tinker checkpoints.

Safety model:
- Dry run is the default. Nothing is deleted unless --execute AND --confirm-human-approval are both passed.
- A protected keep-list (PROTECTED_KEEP_RULES) is checked before anything else. Protected paths are never
  candidates, and execute_deletions re-checks the keep-list before every single delete call.
- Only strictly-formatted intermediate paths (weights/NNNNNN or sampler_weights/NNNNNN) can become candidates.
  Anything unrecognized is kept (fail closed).
- Inputs: --list-json FILE (offline, no SDK) or --live (read-only paginated listing via the Tinker SDK).
"""
from __future__ import annotations

import argparse
import fnmatch
import importlib.util
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

TINKER_SCHEME = "tinker://"
BYTES_PER_GIB = 2**30
TRAINING_ENV_RELATIVE_PYTHON = Path("runs/inkling-training-env/bin/python")
REEXEC_GUARD_ENV_VAR = "CLEANUP_TINKER_CHECKPOINTS_REEXEC"
LIVE_PAGE_SIZE = 100
LIVE_MAX_PAGES = 500

EXIT_OK = 0
EXIT_FAILURE = 1
EXIT_REFUSED = 2

# \A and \Z (not ^ and $): '$' also matches before a trailing newline. Grammar is ASCII-only and lowercase.
INTERMEDIATE_PATH_PATTERN = re.compile(r"\A[a-z0-9._:-]+/(?:weights|sampler_weights)/[0-9]{6}\Z")


@dataclass(frozen=True)
class KeepRule:
    """A keep-list entry. `glob` is fnmatch-matched (case-sensitive) against the path with the tinker:// scheme removed."""

    description: str
    glob: str


# Immutable on purpose: a tuple of frozen dataclasses, not configurable from the CLI.
PROTECTED_KEEP_RULES: tuple[KeepRule, ...] = (
    KeepRule("external weights (any run)", "*external_weights/*"),
    KeepRule("external namespace (any name)", "external/*"),
    KeepRule("final training weights (any run)", "*/weights/final"),
    KeepRule("final sampler weights (any run)", "*/sampler_weights/final"),
    KeepRule(
        "protected checkpoint e70a1d2c weights/000140",
        "e70a1d2c-a779-5de0-ad50-db4344636389:train:0/weights/000140",
    ),
    KeepRule(
        "protected checkpoint e70a1d2c sampler_weights/000140",
        "e70a1d2c-a779-5de0-ad50-db4344636389:train:0/sampler_weights/000140",
    ),
    KeepRule(
        "protected checkpoint 57959888 step 000048 (any type)",
        "57959888-21bc-5ef8-a671-de6640ebb806:train:0/*000048",
    ),
    KeepRule(
        "protected checkpoint 8aec7589 step 000010 (any type)",
        "8aec7589-6bb2-5cb4-900f-162ae7dbbeb9:train:0/*000010",
    ),
)


@dataclass(frozen=True)
class CheckpointRecord:
    tinker_path: str
    size_bytes: int | None


@dataclass(frozen=True)
class Decision:
    record: CheckpointRecord
    delete_candidate: bool
    reason: str


@dataclass(frozen=True)
class CleanupPlan:
    decisions: tuple[Decision, ...]

    @property
    def candidates(self) -> tuple[Decision, ...]:
        return tuple(decision for decision in self.decisions if decision.delete_candidate)

    @property
    def protected_count(self) -> int:
        return sum(1 for decision in self.decisions if not decision.delete_candidate)

    @property
    def candidate_bytes(self) -> int:
        return sum(decision.record.size_bytes or 0 for decision in self.candidates)

    @property
    def candidates_with_unknown_size(self) -> int:
        return sum(1 for decision in self.candidates if decision.record.size_bytes is None)


@dataclass(frozen=True)
class ExecutionResult:
    deleted: tuple[str, ...]
    failed: tuple[tuple[str, str], ...]


class ProtectedCheckpointError(RuntimeError):
    """Raised when a path that the keep-list protects reaches the delete step. Aborts the whole run."""


DeleteFn = Callable[[str], None]


def find_keep_rule(body: str) -> KeepRule | None:
    """Case-insensitive so an uppercase UUID cannot slip past a lowercase keep rule."""
    lowered_body = body.lower()
    for rule in PROTECTED_KEEP_RULES:
        if fnmatch.fnmatchcase(lowered_body, rule.glob.lower()):
            return rule
    return None


def has_unsafe_characters(tinker_path: str) -> bool:
    """Whitespace, control characters, and non-ASCII are rejected: URL parsers strip some of them (e.g. \\t, \\n)."""
    return any(ch.isspace() or ord(ch) < 32 or ord(ch) >= 127 for ch in tinker_path)


def classify(record: CheckpointRecord) -> Decision:
    """Keep-list first; then candidates must match the strict intermediate format; everything else is kept."""
    if has_unsafe_characters(record.tinker_path):
        return Decision(record, False, "unrecognized path (kept)")
    if not record.tinker_path.startswith(TINKER_SCHEME):
        return Decision(record, False, "unrecognized path (kept)")
    body = record.tinker_path[len(TINKER_SCHEME):]
    protecting_rule = find_keep_rule(body)
    if protecting_rule is not None:
        return Decision(record, False, f"protected: {protecting_rule.description}")
    if INTERMEDIATE_PATH_PATTERN.match(body):
        return Decision(record, True, "intermediate checkpoint")
    return Decision(record, False, "not an intermediate checkpoint (kept)")


def plan_cleanup(records: Sequence[CheckpointRecord]) -> CleanupPlan:
    return CleanupPlan(decisions=tuple(classify(record) for record in records))


def execute_deletions(candidates: Sequence[Decision], delete_fn: DeleteFn) -> ExecutionResult:
    """Delete candidates one by one. Re-checks the keep-list before every delete; a protected path aborts the run."""
    deleted: list[str] = []
    failed: list[tuple[str, str]] = []
    for decision in candidates:
        tinker_path = decision.record.tinker_path
        if not classify(decision.record).delete_candidate:
            raise ProtectedCheckpointError(f"refusing to delete protected or unrecognized path: {tinker_path}")
        try:
            delete_fn(tinker_path)
        except Exception as error:  # Report every failure; never swallow silently.
            failed.append((tinker_path, str(error)))
        else:
            deleted.append(tinker_path)
    return ExecutionResult(deleted=tuple(deleted), failed=tuple(failed))


def load_records_from_json(json_path: Path) -> list[CheckpointRecord]:
    """Accepts a bare list or a {"checkpoints": [...]} object (the shape of a saved listing)."""
    data = json.loads(json_path.read_text())
    items = data.get("checkpoints") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError(f"{json_path}: expected a list of checkpoints")
    records: list[CheckpointRecord] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict) or not isinstance(item.get("tinker_path"), str):
            raise ValueError(f"{json_path}: entry {index} lacks a string 'tinker_path'")
        size_bytes = item.get("size_bytes")
        # bool is a subclass of int in Python, so exclude it explicitly.
        if size_bytes is not None and (
            isinstance(size_bytes, bool) or not isinstance(size_bytes, int) or size_bytes < 0
        ):
            raise ValueError(f"{json_path}: entry {index} has a non-integer or negative 'size_bytes'")
        records.append(CheckpointRecord(tinker_path=item["tinker_path"], size_bytes=size_bytes))
    return records


def training_env_python_candidates(repo_root: Path) -> list[Path]:
    """Worktrees lack the gitignored runs/ directory, so also look in the main checkout."""
    candidates = [repo_root / TRAINING_ENV_RELATIVE_PYTHON]
    common_dir = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "--path-format=absolute", "--git-common-dir"],
        capture_output=True,
        text=True,
        check=False,
    )
    if common_dir.returncode == 0 and common_dir.stdout.strip():
        candidates.append(Path(common_dir.stdout.strip()).parent / TRAINING_ENV_RELATIVE_PYTHON)
    return candidates


def fetch_live_records() -> list[CheckpointRecord]:
    """Read-only paginated listing of the user's checkpoints. Issues no delete calls."""
    import tinker  # Imported lazily: only the live path needs the SDK.

    rest_client = tinker.RestClient()
    records: list[CheckpointRecord] = []
    offset = 0
    for _ in range(LIVE_MAX_PAGES):
        page = rest_client.list_user_checkpoints(limit=LIVE_PAGE_SIZE, offset=offset).result()
        for checkpoint in page.checkpoints:
            records.append(CheckpointRecord(tinker_path=checkpoint.tinker_path, size_bytes=checkpoint.size_bytes))
        offset += len(page.checkpoints)
        total_count = page.cursor.total_count if page.cursor is not None else None
        if len(page.checkpoints) < LIVE_PAGE_SIZE or (total_count is not None and offset >= total_count):
            return records
    raise RuntimeError(f"live listing exceeded {LIVE_MAX_PAGES} pages; aborting without deleting anything")


def make_live_delete_fn() -> DeleteFn:
    import tinker  # Imported lazily; only reached when both approval flags are passed and candidates exist.

    rest_client = tinker.RestClient()

    def delete_checkpoint(tinker_path: str) -> None:
        rest_client.delete_checkpoint_from_tinker_path(tinker_path).result()

    return delete_checkpoint


def format_bytes_gib(size_bytes: int) -> str:
    return f"{size_bytes / BYTES_PER_GIB:.3f} GiB"


def format_report(plan: CleanupPlan, source_label: str, will_execute: bool) -> str:
    mode_line = "EXECUTE (deleting candidates)" if will_execute else "DRY RUN (nothing deleted)"
    lines = [
        f"Tinker checkpoint cleanup — {mode_line}",
        f"source: {source_label}",
        f"exact checkpoint count: {len(plan.decisions)}",
        f"protected count: {plan.protected_count}",
        f"candidate delete count: {len(plan.candidates)}",
        f"GiB freed if executed: {format_bytes_gib(plan.candidate_bytes)}"
        f" ({plan.candidates_with_unknown_size} candidate(s) with unknown size)",
    ]
    reason_counts: dict[str, int] = {}
    for decision in plan.decisions:
        if not decision.delete_candidate:
            reason_counts[decision.reason] = reason_counts.get(decision.reason, 0) + 1
    if reason_counts:
        lines.append("protected/kept breakdown:")
        lines.extend(f"  {count:>5}  {reason}" for reason, count in sorted(reason_counts.items()))
    lines.append("candidate delete list:")
    for decision in plan.candidates:
        size_text = "unknown size" if decision.record.size_bytes is None else f"{decision.record.size_bytes} bytes"
        lines.append(f"  {decision.record.tinker_path}  ({size_text})")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    # allow_abbrev=False: '--exec' or '--confirm' must not satisfy the two-flag destructive gate.
    parser = argparse.ArgumentParser(
        description="Plan cleanup of intermediate Tinker checkpoints. Dry run unless both approval flags are given.",
        allow_abbrev=False,
    )
    source_group = parser.add_mutually_exclusive_group(required=False)
    source_group.add_argument("--list-json", type=Path, metavar="FILE", help="offline listing JSON (no SDK, no network)")
    source_group.add_argument(
        "--live",
        action="store_true",
        help="read-only live listing via the Tinker SDK (the default when --list-json is omitted)",
    )
    parser.add_argument("--save-listing", type=Path, metavar="FILE", help="with --live: save the raw listing as JSON")
    parser.add_argument("--execute", action="store_true", help="request deletion (also needs --confirm-human-approval)")
    parser.add_argument(
        "--confirm-human-approval",
        action="store_true",
        help="explicit human approval; required together with --execute",
    )
    return parser


def reexec_with_training_env_if_needed(repo_root: Path, argv: Sequence[str]) -> int | None:
    """Return a process exit code if the work was delegated to the training env; None to continue in-process."""
    if importlib.util.find_spec("tinker") is not None or os.environ.get(REEXEC_GUARD_ENV_VAR):
        return None
    for python_path in training_env_python_candidates(repo_root):
        if python_path.exists():
            environment = dict(os.environ, **{REEXEC_GUARD_ENV_VAR: "1"})
            completed = subprocess.run(
                [str(python_path), "-B", str(Path(__file__).resolve()), *argv], env=environment, check=False
            )
            return completed.returncode
    print(
        "error: tinker SDK is not importable here and no runs/inkling-training-env python was found",
        file=sys.stderr,
    )
    return EXIT_FAILURE


def main(
    argv: Sequence[str] | None = None,
    *,
    delete_fn_factory: Callable[[], DeleteFn] = make_live_delete_fn,
    live_fetcher: Callable[[], list[CheckpointRecord]] = fetch_live_records,
) -> int:
    argv_list = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv_list)

    if args.execute and not args.confirm_human_approval:
        print(
            "REFUSED: --execute requires --confirm-human-approval. Nothing was deleted.",
            file=sys.stderr,
        )
        return EXIT_REFUSED

    will_execute = args.execute and args.confirm_human_approval
    use_live_listing = args.live or args.list_json is None

    # Re-exec only when both SDK-facing functions are the real defaults. Injected fakes must never be
    # dropped by a re-exec into the training env, so any injection keeps this run in-process.
    uses_default_sdk = live_fetcher is fetch_live_records and delete_fn_factory is make_live_delete_fn
    if uses_default_sdk and (use_live_listing or will_execute):
        repo_root = Path(__file__).resolve().parent.parent
        delegated_exit = reexec_with_training_env_if_needed(repo_root, argv_list)
        if delegated_exit is not None:
            return delegated_exit

    if use_live_listing:
        try:
            records = live_fetcher()
        except Exception as error:
            print(f"error: live listing failed; nothing was deleted: {error}", file=sys.stderr)
            return EXIT_FAILURE
        source_label = "live Tinker listing (read-only)"
        if args.save_listing is not None:
            snapshot = [{"tinker_path": r.tinker_path, "size_bytes": r.size_bytes} for r in records]
            try:
                args.save_listing.write_text(json.dumps({"checkpoints": snapshot}, indent=2) + "\n")
            except OSError as error:
                print(f"error: could not save listing; nothing was deleted: {error}", file=sys.stderr)
                return EXIT_FAILURE
    else:
        try:
            records = load_records_from_json(args.list_json)
        except (OSError, ValueError) as error:
            print(f"error: could not read listing: {error}", file=sys.stderr)
            return EXIT_FAILURE
        source_label = f"offline listing {args.list_json.name}"

    plan = plan_cleanup(records)
    print(format_report(plan, source_label, will_execute))

    if not will_execute:
        print("\nDRY RUN: nothing deleted. Re-run with --execute --confirm-human-approval to delete candidates.")
        return EXIT_OK
    if not plan.candidates:
        print("\nNo candidates to delete.")
        return EXIT_OK

    try:
        delete_fn = delete_fn_factory()
    except Exception as error:
        print(f"error: could not create delete client; nothing was deleted: {error}", file=sys.stderr)
        return EXIT_FAILURE

    try:
        result = execute_deletions(plan.candidates, delete_fn)
    except ProtectedCheckpointError as error:
        print(f"ABORTED: {error}", file=sys.stderr)
        return EXIT_FAILURE

    print(f"\nDeleted {len(result.deleted)} checkpoint(s); {len(result.failed)} failure(s).")
    for tinker_path, message in result.failed:
        print(f"  FAILED {tinker_path}: {message}", file=sys.stderr)
    return EXIT_FAILURE if result.failed else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
