#!/usr/bin/env python3
"""Assemble a Hugging Face release staging directory for Inkling-2-Mini-Poker.

This packager only stages a release locally. It never uploads anything, never
touches the network, and never spends money; a human reviews the staged bundle
and performs the upload by hand. All inputs are validated before anything is
written, so a rejected input never leaves a partial staging directory.

Inputs
------
- PEFT LoRA adapter directory containing adapter_config.json and
  adapter_model.safetensors (both are staged at the bundle root so the Hub's
  `library_name: peft` layout works without `subfolder=`).
- Optional converted GGUF LoRA (any source name, staged canonically as
  poker.gguf) plus its conversion-verification JSON (produced alongside
  experiments/convert_inkling_poker_adapter.py). The GGUF must start with the
  `GGUF` magic bytes; the verification JSON must carry positive integer
  `checks` and `layers` and a finite numeric `largest_relative_error` (see
  results/14-inkling-finetuning/conversion-verification.json).
- Base model id (default thinkingmachines/Inkling-2-Mini) and optional base
  GGUF SHA-256 (64 hex characters, normalized to lowercase).
- Benchmark result JSON files for the three release gates (any subset; missing
  gates mark the bundle NOT RELEASE READY):
    * rust-6max-varied-switching  Rust 6-max lab vs varied/switching bots
    * pokerbench-suite            PokerBench test suite
    * slumbot-hunl                Slumbot HUNL, mbb/hand

Benchmark JSON contract (one file per gate):
    {
      "benchmark": "slumbot-hunl",          # must match the gate id
      "status": "complete",                  # complete|partial|pending|failed
      "metric": "mbb_per_hand",
      "direction": "maximize",               # minimize|maximize
      "primary_condition": "raw",            # raw|scaffolded|tracker_assisted
      "base": {"raw": -50.0, ...},           # base Inkling-2-Mini scores
      "tuned": {"raw": -20.0, ...},          # adapter scores
      "samples": 20000,                      # optional provenance fields
      "source": "results/..."
    }
Condition naming follows the Rust lab: `raw` = scaffold none and no tracker,
`scaffolded` = decision aids attached, `tracker_assisted` = tracker stats in
memory. A gate passes only when status is complete and the tuned score
strictly beats the base score on the primary condition. For non-complete
statuses, `base` and `tuned` may be empty or hold only the conditions
measured so far; every reported number is still schema-validated.

Staged bundle layout:
    <output>/README.md                  model card (YAML frontmatter)
    <output>/LICENSE                    Apache-2.0 text
    <output>/NOTICE                     attribution incl. base-model notices
    <output>/adapter_config.json        PEFT adapter (staging root)
    <output>/adapter_model.safetensors
    <output>/poker.gguf                 optional GGUF LoRA (canonical name)
    <output>/conversion-verification.json
    <output>/benchmarks/<gate-id>.json
    <output>/training-data-manifest.json (optional)
    <output>/release-metadata.json
    <output>/SHA256SUMS.json            sha256 of every other staged file

Exit codes: 0 success / gates pass, 1 hard usage or staging error, 2 one or
more release gates missing, invalid, or failed (`--check-gates`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE_MODEL_ID = "thinkingmachines/Inkling-2-Mini"
BASE_MODEL_OWNER = "Thinking Machines Lab"
BASE_MODEL_URL = "https://huggingface.co/thinkingmachines/Inkling-2-Mini"
DEFAULT_MODEL_NAME = "Inkling-2-Mini-Poker"
LICENSE_ID = "apache-2.0"
GGUF_MAGIC = b"GGUF"
GGUF_STAGED_NAME = "poker.gguf"

GATE_IDS = ("rust-6max-varied-switching", "pokerbench-suite", "slumbot-hunl")
GATE_NAMES = {
    "rust-6max-varied-switching": "Rust 6-max lab: varied and switching bots",
    "pokerbench-suite": "PokerBench test suite",
    "slumbot-hunl": "Slumbot HUNL (mbb/hand)",
}
FLAG_GATES = {
    "--benchmark-rust": "rust-6max-varied-switching",
    "--benchmark-pokerbench": "pokerbench-suite",
    "--benchmark-slumbot": "slumbot-hunl",
}
STATUSES = ("complete", "partial", "pending", "failed")
CONDITIONS = ("raw", "scaffolded", "tracker_assisted")
CONDITION_LABELS = {
    "raw": "raw",
    "scaffolded": "scaffolded",
    "tracker_assisted": "tracker-assisted",
}


class ReleaseError(RuntimeError):
    """A hard problem that stops bundle assembly (exit 1)."""


class BenchmarkError(ReleaseError):
    """A benchmark file is missing, unreadable, or violates the schema."""


def sha256_file(path):
    """Stream a file through SHA-256 and return the lowercase hex digest."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_sha256_hex(value, label="SHA-256"):
    """Accept only 64-hex-character digests; return the normalized lowercase."""
    if not isinstance(value, str):
        raise ReleaseError(f"{label} must be a hex string, got {value!r}")
    normalized = value.strip().lower()
    if len(normalized) != 64 or any(
        character not in "0123456789abcdef" for character in normalized
    ):
        raise ReleaseError(
            f"{label} must be exactly 64 hex characters, got {value!r}"
        )
    return normalized


def _finite_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BenchmarkError(f"{label} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise BenchmarkError(f"{label} must be finite, got {value!r}")
    return float(value)


def _scores(data, key, gate, primary, require_primary):
    """Validate a base/tuned score map; return the normalized dict.

    With require_primary (complete runs) the map must be non-empty and carry
    the primary condition. Otherwise (partial/pending/failed runs) missing,
    empty, or partial maps are allowed, but every condition that is present
    must be a known condition with a finite number.
    """
    raw = data.get(key, {})
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise BenchmarkError(f"{gate}: {key!r} must be an object")
    checked = {}
    for condition, value in raw.items():
        if condition not in CONDITIONS:
            raise BenchmarkError(
                f"{gate}: unknown condition {condition!r} in {key!r} "
                f"(expected one of {', '.join(CONDITIONS)})"
            )
        checked[condition] = _finite_number(value, f"{gate}: {key}.{condition}")
    if require_primary:
        if not checked:
            raise BenchmarkError(
                f"{gate}: {key!r} must contain at least the primary condition "
                f"{primary!r} for a complete run"
            )
        if primary not in checked:
            raise BenchmarkError(
                f"{gate}: {key!r} is missing the primary condition "
                f"{primary!r}"
            )
    return checked


def load_benchmark(path, expected_gate):
    """Parse and validate one benchmark result file against the schema."""
    path = Path(path)
    if not path.is_file():
        raise BenchmarkError(f"{expected_gate}: benchmark file not found: {path}")
    try:
        data = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise BenchmarkError(f"{expected_gate}: unreadable JSON {path}: {error}")
    if not isinstance(data, dict):
        raise BenchmarkError(f"{expected_gate}: benchmark JSON must be an object")
    gate = data.get("benchmark")
    if gate != expected_gate:
        raise BenchmarkError(
            f"{expected_gate}: file declares benchmark id {gate!r}, "
            f"expected {expected_gate!r} ({path})"
        )
    status = data.get("status")
    if status not in STATUSES:
        raise BenchmarkError(
            f"{expected_gate}: status must be one of {', '.join(STATUSES)}, "
            f"got {status!r}"
        )
    direction = data.get("direction")
    if direction not in ("minimize", "maximize"):
        raise BenchmarkError(
            f"{expected_gate}: direction must be 'minimize' or 'maximize', "
            f"got {direction!r}"
        )
    metric = data.get("metric")
    if not isinstance(metric, str) or not metric.strip():
        raise BenchmarkError(f"{expected_gate}: metric must be a non-empty string")
    primary = data.get("primary_condition", "raw")
    if primary not in CONDITIONS:
        raise BenchmarkError(
            f"{expected_gate}: primary_condition must be one of "
            f"{', '.join(CONDITIONS)}, got {primary!r}"
        )
    complete = status == "complete"
    # Complete runs must report both sides on the primary condition; earlier
    # stages of a run may report nothing or any subset of conditions.
    data["base"] = _scores(data, "base", expected_gate, primary, complete)
    data["tuned"] = _scores(data, "tuned", expected_gate, primary, complete)
    return data


def collect_benchmarks(paths):
    """Load every provided benchmark path into {gate_id: data} plus errors."""
    parsed, errors = {}, {}
    for gate in GATE_IDS:
        path = paths.get(gate)
        if path is None:
            continue
        try:
            parsed[gate] = load_benchmark(path, gate)
        except BenchmarkError as error:
            errors[gate] = str(error)
    return parsed, errors


def evaluate_gates(parsed, errors):
    """Evaluate the three release gates; return one report dict per gate."""
    results = []
    for gate in GATE_IDS:
        report = {
            "gate": gate,
            "name": GATE_NAMES[gate],
            "present": False,
            "status": "missing",
            "passed": False,
            "reason": "",
            "metric": None,
            "direction": None,
            "primary_condition": None,
            "base_value": None,
            "tuned_value": None,
            "delta": None,
        }
        if gate in errors:
            report["status"] = "invalid"
            report["reason"] = errors[gate]
            results.append(report)
            continue
        if gate not in parsed:
            report["reason"] = (
                f"no benchmark file provided "
                f"(--benchmark flag for {gate} not given)"
            )
            results.append(report)
            continue
        data = parsed[gate]
        report["present"] = True
        report["status"] = data["status"]
        report["metric"] = data["metric"]
        report["direction"] = data["direction"]
        report["primary_condition"] = data["primary_condition"]
        base = data["base"]
        tuned = data["tuned"]
        if data["status"] != "complete":
            report["reason"] = (
                f"status is {data['status']!r}; a release "
                f"gate requires a completed run (partial/pending runs are NOT "
                f"release ready)"
            )
            results.append(report)
            continue
        primary = data["primary_condition"]
        base_value = base[primary]
        tuned_value = tuned[primary]
        report["base_value"] = base_value
        report["tuned_value"] = tuned_value
        better = tuned_value < base_value if data["direction"] == "minimize" else tuned_value > base_value
        report["delta"] = (base_value - tuned_value) if data["direction"] == "minimize" else (tuned_value - base_value)
        if better:
            report["passed"] = True
            report["reason"] = (
                f"adapter {report['delta']:+.4g} "
                f"{data['metric']} better than base Inkling on "
                f"{CONDITION_LABELS[primary]}"
            )
        elif tuned_value == base_value:
            report["reason"] = (
                f"tuned ties base "
                f"({tuned_value:.4g} {data['metric']}); a gate requires "
                f"strictly beating base Inkling"
            )
        else:
            report["reason"] = (
                f"tuned did not beat base Inkling "
                f"(base {base_value:.4g} vs tuned {tuned_value:.4g} "
                f"{data['metric']} on {CONDITION_LABELS[primary]})"
            )
        results.append(report)
    return results


def _fmt(value):
    if value is None:
        return "n/a"
    return f"{value:.4g}"


def _table(rows):
    header = "| Benchmark | Metric | Condition | Base Inkling | This adapter | Delta | Gate |"
    rule = "|---|---|---|---|---|---|---|"
    lines = [header, rule]
    lines.extend(rows)
    return "\n".join(lines)


def _benchmark_rows(gates, parsed):
    rows = []
    for report in gates:
        gate = report["gate"]
        name = GATE_NAMES[gate]
        if gate not in parsed:
            note = "not provided" if report["status"] == "missing" else "invalid benchmark file"
            rows.append(
                f"| {name} | n/a | n/a | n/a | n/a | n/a | "
                f"{report['status'].upper()} - {note} |"
            )
            continue
        data = parsed[gate]
        base = data["base"]
        tuned = data["tuned"]
        if report["passed"]:
            gate_mark = "PASS"
        elif data["status"] == "complete":
            gate_mark = "FAIL"
        else:
            gate_mark = f"FAIL ({data['status'].upper()})"
        metric_cell = f"{data['metric']} ({data['direction']})"
        any_row = False
        for condition in CONDITIONS:
            if condition not in base and condition not in tuned:
                continue
            any_row = True
            base_value = base.get(condition)
            tuned_value = tuned.get(condition)
            delta = None
            if base_value is not None and tuned_value is not None:
                if data["direction"] == "minimize":
                    delta = base_value - tuned_value
                else:
                    delta = tuned_value - base_value
            gate_column = gate_mark if condition == report["primary_condition"] else "n/a"
            rows.append(
                f"| {name} | {metric_cell} | {CONDITION_LABELS[condition]} "
                f"| {_fmt(base_value)} | {_fmt(tuned_value)} | {_fmt(delta)} "
                f"| {gate_column} |"
            )
        if not any_row:
            # A partial/pending run with no scores yet still appears, so the
            # table never silently drops a gate.
            rows.append(
                f"| {name} | {metric_cell} | n/a | n/a | n/a | n/a | {gate_mark} |"
            )
    return rows


def parse_frontmatter(text):
    """Parse the constrained YAML frontmatter this packager emits.

    Supports `key: value` scalar lines and `key:` followed by `- item` list
    lines, with values stripped of matching double quotes. This is a check on
    our own output, not a general YAML parser.
    """
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError("README does not start with a YAML frontmatter marker")
    try:
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    except StopIteration:
        raise ValueError("YAML frontmatter is never closed") from None
    meta, current_key = {}, None
    for line in lines[1:end]:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("- ") and current_key is not None:
            meta[current_key].append(stripped[2:].strip().strip('"'))
            continue
        if ":" not in stripped:
            raise ValueError(f"unparseable frontmatter line: {line!r}")
        key, _, value = stripped.partition(":")
        key, value = key.strip(), value.strip()
        if value:
            meta[key] = value.strip('"')
        else:
            meta[key] = []
        current_key = key
    return meta


def build_readme(model_name, base_model, author, gates, parsed, adapter_config,
                 base_gguf_sha256, training_manifest, verification, generated_at):
    """Render the Hugging Face model card with YAML frontmatter."""
    has_gguf = verification is not None
    release_ready = all(report["passed"] for report in gates)
    failing = [report for report in gates if not report["passed"]]
    tag_set = ["poker", "texas-holdem", "lora", "peft", "inkling"]
    if has_gguf:
        tag_set.append("gguf")
        tag_set.append("llama-cpp")
    frontmatter = [
        "---",
        f"license: {LICENSE_ID}",
        f"base_model: {base_model}",
        "library_name: peft",
        "tags:",
    ]
    frontmatter.extend(f"- {tag}" for tag in tag_set)
    frontmatter.extend(["language:", "- en", "---"])
    title = [
        f"# {model_name}",
        "",
        f"A rank-{adapter_config.get('r', '?')} LoRA poker adapter fine-tuned "
        f"from [{base_model}]({BASE_MODEL_URL}) by {BASE_MODEL_OWNER}.",
        "",
    ]
    if release_ready:
        title.append(
            "> **STATUS: RELEASE READY** - all three benchmark gates passed. "
            "Verify SHA256SUMS.json before uploading."
        )
    else:
        title.append(
            "> **STATUS: NOT RELEASE READY** - the following release gates are "
            "missing or failed: "
            + "; ".join(f"{report['name']} ({report['status']})" for report in failing)
            + ". Do not publish this bundle until every gate passes."
        )
    title.append("")
    title.append(
        "This bundle was assembled locally by experiments/package_hf_release.py; "
        "nothing was uploaded and no money was spent by the packager."
    )
    scores = [
        "",
        "## Benchmark results",
        "",
        "Scores are reported exactly as measured. **raw** = model alone "
        "(scaffold `none`, no tracker), **scaffolded** = with the lab's "
        "decision aids, **tracker-assisted** = with tracker statistics in "
        "memory. Loss-style metrics are `minimize` (lower is better); "
        "win-rate metrics such as Slumbot mbb/hand are `maximize` (higher is "
        "better). The Gate column grades the primary condition of each "
        "benchmark against base Inkling-2-Mini; non-complete runs are marked "
        "with their status and never pass.",
        "",
        _table(_benchmark_rows(gates, parsed)),
        "",
        "## Release gates",
        "",
    ]
    for report in gates:
        mark = "x" if report["passed"] else " "
        scores.append(f"- [{mark}] **{report['name']}** - {report['reason']}")
    scores.extend([
        "",
        "A release requires all three gates present, completed, and strictly "
        "beating base Inkling-2-Mini. Partial or pending runs never count as "
        "passing.",
    ])
    provenance = [
        "",
        "## Training data provenance and zero-leakage guarantee",
        "",
    ]
    if training_manifest is not None:
        provenance.append(
            f"The training corpus is documented in "
            f"`training-data-manifest.json` (bundled, sha256 recorded in "
            f"SHA256SUMS.json). Summary:"
        )
        for key, value in sorted(training_manifest.items()):
            if isinstance(value, (str, int, float, bool)):
                provenance.append(f"- {key}: {value}")
        provenance.append("")
        leakage = training_manifest.get("leakage_check")
        if isinstance(leakage, dict):
            for key, value in sorted(leakage.items()):
                provenance.append(f"- leakage_check.{key}: {value}")
        closing = (
            "Zero-leakage policy: the training corpus contains no evaluation "
            "hand from the Rust 6-max suite, the PokerBench test split, or "
            "the Slumbot HUNL matches. Benchmark deals are held out before "
            "training, and the bundled training-data manifest is the "
            "verification artifact for that claim."
        )
    else:
        closing = (
            "Zero-leakage policy: the training corpus must contain no "
            "evaluation hand from the Rust 6-max suite, the PokerBench test "
            "split, or the Slumbot HUNL matches. **No training-data manifest "
            "is bundled with this release**, so that claim is not yet "
            "verified here and must be documented before publication."
        )
    provenance.append(closing)
    limitations = [
        "",
        "## Known limitations",
        "",
        "- The adapter was trained on a narrow set of poker decision formats; "
        "drilled formats can score near-perfectly while unseen phrasings "
        "remain weak (see the raw-vs-scaffolded gap above).",
        "- Benchmark sample sizes are the ones recorded in each benchmark "
        "JSON; small suites carry wide uncertainty and the card makes no "
        "significance claim.",
        "- Scores marked partial/pending are provisional and never gate a "
        "release.",
        "- The GGUF LoRA is a text-only adapter for the base Inkling-2-Mini "
        "loop GGUF; it adds no tools, no solver, and no card-counting.",
        "- Live-table performance against elite human players is untested; "
        "the Slumbot gate is a proxy, not a guarantee.",
    ]
    usage = [
        "",
        "## Local inference",
        "",
    ]
    if has_gguf:
        usage.extend([
            "### llama.cpp (GGUF LoRA)",
            "",
            "Serve the base Inkling-2-Mini GGUF with the bundled adapter LoRA "
            "applied:",
            "",
            "```sh",
            "llama-server -m <base-inkling-gguf> --lora poker.gguf "
            "--host 127.0.0.1 --port 8080 \\",
            "  --jinja --reasoning off "
            "--chat-template-kwargs '{\"reasoning_effort\":\"none\"}'",
            "```",
            "",
            "The `--jinja`, `--reasoning off`, and `--chat-template-kwargs` "
            "flags follow `scripts/serve-inkling-001.sh`.",
        ])
        verification_cell = (
            f"`conversion-verification.json` documents the numeric check of "
            f"the GGUF LoRA against the safetensors adapter "
            f"({verification['checks']} checks, max relative error "
            f"{verification['largest_relative_error']:.3g}, "
            f"{verification['layers']} layers)."
        )
        usage.extend(["", verification_cell])
    else:
        usage.extend([
            "### llama.cpp (GGUF LoRA)",
            "",
            "**This release does not bundle a GGUF LoRA.** Convert the PEFT "
            "adapter yourself with "
            "`experiments/convert_inkling_poker_adapter.py`, then serve the "
            "base Inkling-2-Mini GGUF with the converted LoRA:",
            "",
            "```sh",
            "llama-server -m <base-inkling-gguf> --lora poker.gguf "
            "--host 127.0.0.1 --port 8080 \\",
            "  --jinja --reasoning off "
            "--chat-template-kwargs '{\"reasoning_effort\":\"none\"}'",
            "```",
        ])
    if base_gguf_sha256:
        usage.append(
            f"Verify the base GGUF first: its SHA-256 must be "
            f"`{base_gguf_sha256}`."
        )
    usage.extend([
        "",
        "### PEFT / transformers",
        "",
        "`adapter_config.json` and `adapter_model.safetensors` sit at the "
        "repository root, so PEFT loads them directly:",
        "",
        "```python",
        "from peft import PeftModel",
        "from transformers import AutoModelForCausalLM",
        "",
        "base = AutoModelForCausalLM.from_pretrained(",
        f'    "{base_model}", torch_dtype="auto")',
        'model = PeftModel.from_pretrained(base, ".")',
        "```",
        "",
        "The llama.cpp path above is the verified one when a GGUF LoRA is "
        "bundled (conversion-verification.json); the PEFT path additionally "
        "requires a transformers-compatible checkpoint of the base model.",
    ])
    license_section = [
        "",
        "## License and attribution",
        "",
        f"Released under the Apache License, Version 2.0 (see LICENSE). This "
        f"release retains the {BASE_MODEL_OWNER} base-model notices in "
        f"NOTICE: the base model {base_model} is {BASE_MODEL_OWNER}'s work "
        f"and remains subject to its own notice and license. The fine-tuned "
        f"adapter is the work of the poker project"
        + (f" ({author})" if author else "")
        + ".",
        "",
    ]
    footer = [
        f"_Model card generated {generated_at} by experiments/package_hf_release.py._",
        "",
    ]
    return "\n".join(
        frontmatter + title + scores + provenance + limitations + usage
        + license_section + footer
    )


NOTICE_TEXT = """Inkling-2-Mini-Poker
Copyright 2026 the poker project authors

This release contains a LoRA adapter fine-tuned from the base model
Inkling-2-Mini, Copyright {owner} ({url}).
The base model is distributed by {owner} under the Apache License,
Version 2.0, and this release retains all base-model notices required by
that license. The base model's model card, its notices, and its license
text remain the authoritative statements about the base model.

This repository adds only the fine-tuned adapter weights, converted LoRA
artifacts, benchmark documentation, and the bundled metadata; the base
model weights themselves are not redistributed here and must be obtained
from {url}.

Licensed under the Apache License, Version 2.0 (the "License"); you may
not use this file except in compliance with the License. You may obtain
a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""


def validate_adapter(adapter):
    """Check the PEFT adapter directory has the two required files."""
    adapter = Path(adapter)
    config_path = adapter / "adapter_config.json"
    weights = adapter / "adapter_model.safetensors"
    if not config_path.is_file():
        raise ReleaseError(f"adapter directory is missing adapter_config.json: {adapter}")
    if not weights.is_file() or weights.stat().st_size == 0:
        raise ReleaseError(f"adapter directory is missing adapter_model.safetensors: {adapter}")
    try:
        config = json.loads(config_path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ReleaseError(f"unreadable adapter_config.json: {error}") from None
    if not isinstance(config, dict):
        raise ReleaseError("adapter_config.json must be a JSON object")
    if config.get("peft_type") != "LORA":
        raise ReleaseError(
            f"adapter peft_type must be 'LORA', got {config.get('peft_type')!r}"
        )
    rank = config.get("r")
    if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
        raise ReleaseError(
            f"adapter_config.json 'r' must be a positive integer, got {rank!r}"
        )
    alpha = config.get("lora_alpha")
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(alpha)
        or alpha <= 0
    ):
        raise ReleaseError(
            f"adapter_config.json 'lora_alpha' must be a positive finite "
            f"number, got {alpha!r}"
        )
    return config


def validate_gguf_pair(gguf, verification):
    """Validate the GGUF LoRA and its conversion-verification JSON.

    Returns the parsed verification payload for the release metadata.
    """
    gguf = Path(gguf)
    verification = Path(verification)
    if not gguf.is_file():
        raise ReleaseError(f"GGUF LoRA not found: {gguf}")
    if gguf.stat().st_size <= len(GGUF_MAGIC):
        raise ReleaseError(f"GGUF LoRA is implausibly small: {gguf}")
    with open(gguf, "rb") as handle:
        if handle.read(len(GGUF_MAGIC)) != GGUF_MAGIC:
            raise ReleaseError(f"GGUF LoRA lacks the GGUF magic header: {gguf}")
    if not verification.is_file():
        raise ReleaseError(
            f"conversion verification file not found: {verification}"
        )
    try:
        data = json.loads(verification.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ReleaseError(f"unreadable conversion verification: {error}") from None
    if not isinstance(data, dict):
        raise ReleaseError("conversion verification must be a JSON object")
    for key in ("checks", "layers"):
        value = data.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ReleaseError(
                f"conversion verification {key!r} must be a positive integer, "
                f"got {value!r}"
            )
    error_value = data.get("largest_relative_error")
    if (
        isinstance(error_value, bool)
        or not isinstance(error_value, (int, float))
        or not math.isfinite(error_value)
        or error_value < 0
    ):
        raise ReleaseError(
            f"conversion verification 'largest_relative_error' must be a "
            f"finite non-negative number, got {error_value!r}"
        )
    return data


def assemble(adapter, output, gguf=None, verification=None, base_model=BASE_MODEL_ID,
             base_gguf_sha256=None, benchmark_paths=None, training_manifest=None,
             model_name=DEFAULT_MODEL_NAME, author=None):
    """Stage the release bundle into a fresh directory and return its summary.

    Every input is validated before the staging directory is created, so a
    rejected input never leaves a partial bundle on disk.
    """
    benchmark_paths = dict(benchmark_paths or {})
    unknown = set(benchmark_paths) - set(GATE_IDS)
    if unknown:
        raise ReleaseError(
            f"unknown benchmark gate ids: {sorted(unknown)} "
            f"(expected one of {', '.join(GATE_IDS)})"
        )
    adapter_config = validate_adapter(adapter)
    if (gguf is None) != (verification is None):
        raise ReleaseError(
            "a GGUF LoRA and its conversion-verification.json must be provided "
            "together (one without the other cannot be verified)"
        )
    verification_data = None
    if gguf is not None:
        verification_data = validate_gguf_pair(gguf, verification)
    if base_gguf_sha256 is not None:
        base_gguf_sha256 = validate_sha256_hex(
            base_gguf_sha256, label="base GGUF SHA-256")
    training = None
    if training_manifest is not None:
        training_manifest = Path(training_manifest)
        if not training_manifest.is_file():
            raise ReleaseError(f"training-data manifest not found: {training_manifest}")
        try:
            training = json.loads(training_manifest.read_text())
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ReleaseError(f"unreadable training-data manifest: {error}") from None
        if not isinstance(training, dict):
            raise ReleaseError("training-data manifest must be a JSON object")
        leakage = training.get("leakage_check")
        if isinstance(leakage, dict) and leakage.get("disjoint_from_benchmarks") is False:
            raise ReleaseError(
                "training-data manifest reports leakage_check."
                "disjoint_from_benchmarks=false; refusing to stage a release "
                "with known leakage"
            )
    parsed, errors = collect_benchmarks(benchmark_paths)
    if errors:
        raise ReleaseError("; ".join(sorted(errors.values())))
    gates = evaluate_gates(parsed, errors)
    output = Path(output)
    if output.exists():
        if not output.is_dir():
            raise ReleaseError(f"output path exists and is not a directory: {output}")
        if any(output.iterdir()):
            raise ReleaseError(f"output staging directory is not empty: {output}")
    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    output.mkdir(parents=True, exist_ok=True)
    adapter = Path(adapter)
    # Stage exactly the two PEFT files at the bundle root; extra files in the
    # adapter directory must never clobber generated files like README.md.
    shutil.copyfile(adapter / "adapter_config.json", output / "adapter_config.json")
    shutil.copyfile(
        adapter / "adapter_model.safetensors",
        output / "adapter_model.safetensors",
    )
    if gguf is not None:
        shutil.copyfile(gguf, output / GGUF_STAGED_NAME)
        shutil.copyfile(verification, output / "conversion-verification.json")
    (output / "benchmarks").mkdir()
    for gate, path in benchmark_paths.items():
        shutil.copyfile(path, output / "benchmarks" / f"{gate}.json")
    if training is not None:
        shutil.copyfile(training_manifest, output / "training-data-manifest.json")
    release_ready = all(report["passed"] for report in gates)
    metadata = {
        "model_name": model_name,
        "base_model": base_model,
        "base_model_owner": BASE_MODEL_OWNER,
        "license": LICENSE_ID,
        "base_gguf_sha256": base_gguf_sha256,
        "adapter": {
            "source": str(adapter),
            "peft_type": adapter_config.get("peft_type"),
            "r": adapter_config.get("r"),
            "lora_alpha": adapter_config.get("lora_alpha"),
        },
        "gguf": (
            {"source": str(gguf), "staged_as": GGUF_STAGED_NAME}
            if gguf is not None
            else None
        ),
        "conversion_verified": verification_data is not None,
        "conversion_verification": verification_data,
        "benchmarks": {
            report["gate"]: {
                "source": (
                    str(benchmark_paths[report["gate"]])
                    if report["gate"] in benchmark_paths
                    else None
                ),
                "status": report["status"],
                "gate_passed": report["passed"],
                "reason": report["reason"],
            }
            for report in gates
        },
        "release_ready": release_ready,
        "not_release_ready_reasons": [
            report["reason"] for report in gates if not report["passed"]
        ],
        "training_data_manifest": (
            str(training_manifest) if training is not None else None
        ),
        "generated_at": generated_at,
        "packager": "experiments/package_hf_release.py",
        "no_auto_upload": True,
    }
    readme = build_readme(
        model_name, base_model, author, gates, parsed, adapter_config,
        base_gguf_sha256, training, verification_data, generated_at,
    )
    (output / "README.md").write_text(readme)
    (output / "NOTICE").write_text(
        NOTICE_TEXT.format(owner=BASE_MODEL_OWNER, url=BASE_MODEL_URL)
    )
    (output / "LICENSE").write_text(APACHE_LICENSE_TEXT)
    (output / "release-metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    manifest = {}
    for staged in sorted(output.rglob("*")):
        if staged.is_file() and staged.name != "SHA256SUMS.json":
            manifest[str(staged.relative_to(output))] = sha256_file(staged)
    (output / "SHA256SUMS.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    return {"output": output, "metadata": metadata, "gates": gates,
            "readme": readme, "manifest": manifest}


APACHE_LICENSE_TEXT = """                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
   implied. See the License for the specific language governing
   permissions and limitations under the License.
"""


def benchmark_flags(args):
    """Map CLI benchmark flags to {gate_id: Path}."""
    return {
        gate: Path(getattr(args, attr))
        for attr, gate in (
            ("benchmark_rust", "rust-6max-varied-switching"),
            ("benchmark_pokerbench", "pokerbench-suite"),
            ("benchmark_slumbot", "slumbot-hunl"),
        )
        if getattr(args, attr) is not None
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Stage a Hugging Face release bundle for Inkling-2-Mini-Poker "
        "(local staging only; never uploads, never spends money)."
    )
    parser.add_argument("--adapter", type=Path,
                        help="PEFT LoRA adapter directory (adapter_config.json + "
                        "adapter_model.safetensors)")
    parser.add_argument("--output", type=Path, help="staging directory to create")
    parser.add_argument("--gguf", type=Path,
                        help="optional converted GGUF LoRA (staged as poker.gguf)")
    parser.add_argument("--conversion-verification", type=Path, dest="verification",
                        help="conversion-verification.json for --gguf (required with it)")
    parser.add_argument("--base-model", default=BASE_MODEL_ID)
    parser.add_argument("--base-gguf-sha256", default=None,
                        help="SHA-256 of the base Inkling GGUF, for provenance")
    parser.add_argument("--benchmark-rust", type=Path,
                        help="Rust 6-max varied/switching bots result JSON")
    parser.add_argument("--benchmark-pokerbench", type=Path,
                        help="PokerBench test suite result JSON")
    parser.add_argument("--benchmark-slumbot", type=Path,
                        help="Slumbot HUNL mbb/hand result JSON")
    parser.add_argument("--training-data-manifest", type=Path, default=None)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--author", default=None)
    parser.add_argument("--check-gates", action="store_true",
                        help="only evaluate the three release gates; exit 0 when all "
                        "are present and beat base Inkling, 2 otherwise")
    args = parser.parse_args(argv)
    paths = benchmark_flags(args)
    if args.check_gates:
        parsed, errors = collect_benchmarks(paths)
        gates = evaluate_gates(parsed, errors)
        for report in gates:
            mark = "PASS" if report["passed"] else "FAIL"
            print(f"[{mark}] {report['name']}: {report['reason']}")
        if all(report["passed"] for report in gates):
            print("All 3 release gates pass; release is ready to stage.")
            return 0
        print(
            "NOT RELEASE READY: "
            + "; ".join(
                f"{report['name']} ({report['status']})"
                for report in gates
                if not report["passed"]
            )
        )
        return 2
    if args.adapter is None or args.output is None:
        parser.error("--adapter and --output are required without --check-gates")
    try:
        summary = assemble(
            args.adapter, args.output, gguf=args.gguf, verification=args.verification,
            base_model=args.base_model, base_gguf_sha256=args.base_gguf_sha256,
            benchmark_paths=paths, training_manifest=args.training_data_manifest,
            model_name=args.model_name, author=args.author,
        )
    except ReleaseError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    metadata = summary["metadata"]
    print(f"staged release bundle in {summary['output']}")
    for report in summary["gates"]:
        mark = "PASS" if report["passed"] else "FAIL"
        print(f"[{mark}] {report['name']}: {report['reason']}")
    if metadata["release_ready"]:
        print("All 3 release gates pass; release is ready to stage.")
    else:
        print("NOT RELEASE READY: bundle staged with failing/missing gates.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
