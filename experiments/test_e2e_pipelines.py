# ABOUTME: End-to-end schema tests across live-table arena, PokerStars export, live analyzer, and HF release tooling.
# ABOUTME: Zero GPU, zero network (sockets refused), zero spend: every input is synthetic and generated in a tmpdir.
"""E2E glue tests for the Goal 2 (live table) and Goal 3 (HF release) tooling.

Live-table path: a scripted 6-max cash session (3 human seats, one Inkling
seat, two scripted bots) runs through ``live_table_arena.Arena``. The Inkling
seat is a deterministic fake decision function, and human seats follow a fixed
policy, so no model endpoint is contacted. The resulting ``session.jsonl`` feeds
the PokerStars exporter and ``analyze_live_session`` (full and ``--public-only``).

Release path: synthetic harness outputs (Phase 0 Rust table-bench, Phase 1
PokerBench, Phase 2 Slumbot, Phase 3 switching study, advisory) go through
``eval_release_gates`` and then ``package_hf_release`` into a tmpdir. Nothing
is uploaded.

Run: PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest experiments.test_e2e_pipelines
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import re
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyze_live_session as analyzer  # noqa: E402
import eval_release_gates as evaluator  # noqa: E402
import package_hf_release as packager  # noqa: E402
import pokerstars_export  # noqa: E402
from live_table_arena import (  # noqa: E402
    Arena,
    ArenaConfig,
    DecisionRecord,
    hand_to_evaluator_record,
)

SEAT_SPECS = ["human:Alice", "inkling", "human:Bob", "tight", "human:Carol",
              "calling_station"]
SESSION_HANDS = 12
SESSION_SEED = 11
BIG_BLIND = 100
SMALL_BLIND = 50
CAROL_SHORT_STACK = 2500  # short stack so her shoves create side pots


@contextlib.contextmanager
def no_network():
    """Refuse every outbound socket so the suite cannot reach an endpoint."""

    def refuse(*args, **kwargs):
        raise AssertionError("E2E pipeline tests must not open network sockets")

    with mock.patch.object(socket.socket, "connect", refuse), \
            mock.patch.object(socket, "create_connection", refuse):
        yield


def fake_inkling_decide(facts, legal, seat_name="Inkling", system_prompt=None):
    """Deterministic stand-in for InklingClient.decide: check, call, else fold."""
    legal = legal or {}
    if legal.get("check"):
        action, amount = "check", None
    elif legal.get("call"):
        action, amount = "call", legal["call"]
    elif legal.get("call_allin"):
        action, amount = "call_allin", legal["call_allin"]
    else:
        action, amount = "fold", None
    return DecisionRecord(seat=seat_name, street="", action=action, amount=amount,
                          latency_ms=1.0)


def _passive(legal):
    if legal.get("check"):
        return "check", None
    if legal.get("call"):
        return "call", legal["call"]
    if legal.get("call_allin"):
        return "call_allin", legal["call_allin"]
    return "fold", None


def scripted_human_action(arena, seat_idx, legal, hand_number):
    """Fixed human policies that cover BB option raises, folds, shoves, and calls."""
    name = arena.table.seats[seat_idx].name
    to_call = arena.table.current_bet - arena.table.seats[seat_idx].bet_this_street
    if name == "Alice":
        if hand_number % 3 == 0 and legal.get("bet"):
            return "bet", legal["bet"][0]
        if hand_number % 5 == 4 and legal.get("fold") and to_call > 0:
            return "fold", None
        return _passive(legal)
    if name == "Bob":
        # Big-blind option: check is free, so a raise is a real option here.
        if arena.table.street == "preflop" and to_call == 0 and legal.get("raise") \
                and hand_number % 2 == 0:
            return "raise", legal["raise"][0]
        return _passive(legal)
    if name == "Carol":
        # Short stack: shoves on odd hands, otherwise plays passively.
        if hand_number % 2 == 1:
            if legal.get("bet"):
                return "bet", legal["bet"][1]
            if legal.get("raise"):
                return "raise", legal["raise"][1]
        return _passive(legal)
    raise AssertionError(f"no human policy for seat {name!r}")


def play_scripted_session(arena: Arena, hands: int, max_steps: int = 20000) -> None:
    """Drive the arena until ``hands`` hands complete; humans act via policy."""
    arena.next_hand()
    steps = 0
    while arena.hands_played < hands:
        steps += 1
        if steps > max_steps:
            raise AssertionError(f"arena did not finish {hands} hands in {max_steps} steps")
        if arena.table.hand_over:
            arena.next_hand()
            continue
        turn = arena.table.next_to_act()
        if turn is None:
            raise AssertionError(
                f"stuck: street={arena.table.street} "
                f"needs_action={sorted(arena.table.needs_action)}")
        if turn in arena.human_indices:
            legal = arena.table.legal_actions(turn)
            action, amount = scripted_human_action(
                arena, turn, legal, arena.table.hand_number)
            arena.apply_human_action(turn, action, amount)
        else:
            arena.step()


def run_live_session(session_dir: Path) -> Arena:
    """Run the scripted 6-max session and write session.jsonl plus summary files."""
    config = ArenaConfig(
        seat_kinds=list(SEAT_SPECS), seed=SESSION_SEED,
        small_blind=SMALL_BLIND, big_blind=BIG_BLIND, starting_stack=10000,
        stack_mode="cash", decision_timeout=5.0, shot_clock_secs=0.0,
        out_dir=str(session_dir), endpoint="http://127.0.0.1:8000",
        model="inkling:free")
    arena = Arena(config)
    arena.client.decide = fake_inkling_decide
    carol = next(s for s in arena.table.seats if s.name == "Carol")
    carol.stack = CAROL_SHORT_STACK
    session_dir.mkdir(parents=True, exist_ok=True)
    arena.open_log(session_dir / "session.jsonl")
    try:
        play_scripted_session(arena, SESSION_HANDS)
    finally:
        if arena.logger is not None:
            arena.logger.close()
    arena.export_session(str(session_dir))
    return arena


def read_session_records(session_dir: Path) -> list[dict]:
    lines = (session_dir / "session.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


_CARD = re.compile(r"^[2-9TJQKA][cdhs]$")


def _two_card_lists(node) -> set[tuple[str, ...]]:
    """Every JSON list of exactly two card codes, anywhere in the document."""
    found: set[tuple[str, ...]] = set()
    if isinstance(node, dict):
        for value in node.values():
            found |= _two_card_lists(value)
    elif isinstance(node, list):
        if len(node) == 2 and all(isinstance(c, str) and _CARD.match(c) for c in node):
            found.add(tuple(node))
        for value in node:
            found |= _two_card_lists(value)
    return found


def run_cli(main_fn, argv) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main_fn(argv)
    return code, out.getvalue(), err.getvalue()


class LiveTableE2ETests(unittest.TestCase):
    """Arena session -> PokerStars export and analyzer (full and public-only)."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.session_dir = cls.root / "session"
        with no_network():
            cls.arena = run_live_session(cls.session_dir)
        cls.records = read_session_records(cls.session_dir)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_session_jsonl_has_every_hand_and_chips_conserve(self):
        self.assertEqual(len(self.records), SESSION_HANDS)
        self.assertEqual(sorted(r["hand_number"] for r in self.records),
                         list(range(1, SESSION_HANDS + 1)))
        for record in self.records:
            self.assertEqual(sum(record["net"].values()), 0,
                             f"hand {record['hand_number']} nets must sum to zero")
            won = sum(pot["amount"] for pot in record["pot_awards"])
            self.assertEqual(won, record["pot_total"],
                             f"hand {record['hand_number']} awards must equal pot")

    def test_session_covers_required_poker_situations(self):
        def actions(record):
            return [h for h in record["history"] if h.get("type") == "action"]

        bb_option_raise = any(
            h.get("seat") == "Bob" and h.get("street") == "preflop"
            and h.get("action", "").startswith("raises")
            for record in self.records for h in actions(record))
        fold = any(h.get("action") == "folds"
                   for record in self.records for h in actions(record))
        showdown = any(record["showdown_seats"] for record in self.records)
        # A true side pot has different eligible sets. Two entries with the same
        # eligibility (a split caused by folded dead money) do not count.
        side_pot = any(
            len({tuple(pot["eligible"]) for pot in record["pot_awards"]}) >= 2
            for record in self.records)
        all_in = any("all-in" in h.get("action", "")
                     for record in self.records for h in actions(record))
        self.assertTrue(bb_option_raise, "BB option raise never exercised")
        self.assertTrue(fold, "no fold exercised")
        self.assertTrue(showdown, "no showdown exercised")
        self.assertTrue(side_pot, "no side pot exercised")
        self.assertTrue(all_in, "no all-in exercised")

    def test_pokerstars_from_arena_export_parses_and_conserves(self):
        hh_path = self.root / "arena_operator.txt"
        self.arena.export_pokerstars(hh_path)
        hands = analyzer.parse_pokerstars_hands(hh_path.read_text(encoding="utf-8"),
                                                False, [])
        self.assertEqual(len(hands), SESSION_HANDS)
        for hand in hands:
            self.assertEqual(sum(hand.net.values()), 0)

    def test_pokerstars_export_cli_accepts_evaluator_records_from_same_session(self):
        # The exporter CLI reads the poker-lab evaluator schema, so the arena's
        # session records are converted with the same function the arena uses.
        evaluator_path = self.root / "evaluator.jsonl"
        with evaluator_path.open("w", encoding="utf-8") as handle:
            for record in self.records:
                handle.write(json.dumps(hand_to_evaluator_record(
                    record, SMALL_BLIND, BIG_BLIND)) + "\n")
        hh_path = self.root / "exported.txt"
        code, _, err = run_cli(pokerstars_export.main, [
            str(evaluator_path), "-o", str(hh_path), "--hero", "Alice",
            "--seat", "0", "--blinds", "0.50/1.00"])
        self.assertEqual(code, 0, err)
        text = hh_path.read_text(encoding="utf-8")
        self.assertEqual(text.count("PokerStars Hand #"), SESSION_HANDS)
        hands = analyzer.parse_pokerstars_hands(text, False, [])
        self.assertEqual(len(hands), SESSION_HANDS)
        for hand in hands:
            self.assertEqual(sum(hand.net.values()), 0)

    def test_pokerstars_export_cli_rejects_raw_session_jsonl(self):
        # Known schema mismatch, pinned on purpose: the exporter CLI does not
        # read arena session.jsonl. Use Arena.export_pokerstars or convert first.
        code, _, err = run_cli(pokerstars_export.main, [
            str(self.session_dir / "session.jsonl"), "-o", str(self.root / "raw.txt")])
        self.assertEqual(code, 2)
        self.assertIn("error", err)

    def test_analyzer_full_and_public_only_outputs(self):
        full_dir = self.root / "analysis_full"
        code, _, err = run_cli(analyzer.main, [
            str(self.session_dir), "--out-dir", str(full_dir), "--bootstrap", "100",
            "--seed", "3", "--human-seats", "Alice,Bob,Carol"])
        self.assertEqual(code, 0, err)
        full = json.loads((full_dir / "analysis.json").read_text(encoding="utf-8"))
        report_full = (full_dir / "report.md").read_text(encoding="utf-8")
        self.assertEqual(full["privacy"]["mode"], "operator")
        self.assertEqual(full["hands"], SESSION_HANDS)
        self.assertTrue(report_full.strip())

        # BB/100 accounting: every seat is dealt every hand, so bb/100 is
        # net_chips / (BB * hands) * 100 computed independently from the JSONL.
        for seat, metrics in full["seats"].items():
            net = sum(r["net"][seat] for r in self.records)
            expected = round(100.0 * net / (BIG_BLIND * SESSION_HANDS), 2)
            self.assertAlmostEqual(metrics["bb_per_100"], expected, places=2,
                                   msg=f"bb/100 accounting mismatch for {seat}")
        self.assertEqual(sum(m["net_chips"] for m in full["seats"].values()), 0)

        pub_dir = self.root / "analysis_public"
        code, _, err = run_cli(analyzer.main, [
            str(self.session_dir), "--public-only", "--out-dir", str(pub_dir),
            "--bootstrap", "100", "--seed", "3", "--human-seats", "Alice,Bob,Carol"])
        self.assertEqual(code, 0, err)
        public = json.loads((pub_dir / "analysis.json").read_text(encoding="utf-8"))
        public_report = (pub_dir / "report.md").read_text(encoding="utf-8")
        self.assertEqual(public["privacy"]["mode"], "public-only")
        self.assertTrue(public_report.strip())
        # Structural leak check: every two-card list in the public JSON must be a
        # showdown hole. Hidden holes never appear, so any leak is an extra entry.
        shown_holes, hidden_holes = set(), set()
        for record in self.records:
            showdown = set(record["showdown_seats"])
            for dealt in record["dealt"]:
                pair = tuple(dealt["hole"].split())
                (shown_holes if dealt["name"] in showdown else hidden_holes).add(pair)
        public_holes = _two_card_lists(public)
        self.assertTrue(public_holes, "showdown holes should be visible in public-only mode")
        self.assertLessEqual(public_holes, shown_holes)
        self.assertFalse(public_holes & (hidden_holes - shown_holes), "unshown hole leaked")
        for pair in hidden_holes - shown_holes:
            self.assertNotIn(" ".join(pair), public_report)
        # Same chip facts either way: public-only only redacts cards.
        for seat, metrics in full["seats"].items():
            self.assertEqual(public["seats"][seat]["net_chips"], metrics["net_chips"])

    def test_analyzer_cross_checks_arena_pokerstars_export(self):
        # The arena's operator export carries seat names, so the analyzer's
        # JSONL-vs-HH reconciliation (matched by name) must come back clean.
        hh_path = self.root / "arena_cross_check.txt"
        self.arena.export_pokerstars(hh_path)
        out_dir = self.root / "analysis_hh"
        code, _, err = run_cli(analyzer.main, [
            str(self.session_dir), "--hh", str(hh_path), "--out-dir", str(out_dir),
            "--bootstrap", "50", "--seed", "1"])
        self.assertEqual(code, 0, err)
        analysis = json.loads((out_dir / "analysis.json").read_text(encoding="utf-8"))
        self.assertEqual(analysis["hands"], SESSION_HANDS)
        self.assertTrue(analysis["sources"].get("pokerstars"))
        self.assertEqual(analysis["warnings"], [])

    def test_cli_export_without_seat_names_fails_jsonl_cross_check(self):
        # Known gap, pinned on purpose: the pokerstars_export CLI has no seat-name
        # option, so it writes Player2..PlayerN. The analyzer matches seats by name,
        # so the JSONL-vs-HH cross-check reports disagreements. Use the arena's
        # export_pokerstars (or a names-aware Exporter) for reconciled files.
        evaluator_path = self.root / "evaluator_for_hh.jsonl"
        with evaluator_path.open("w", encoding="utf-8") as handle:
            for record in self.records:
                handle.write(json.dumps(hand_to_evaluator_record(
                    record, SMALL_BLIND, BIG_BLIND)) + "\n")
        hh_path = self.root / "cli_no_names.txt"
        code, _, err = run_cli(pokerstars_export.main, [
            str(evaluator_path), "-o", str(hh_path), "--hero", "Alice", "--seat", "0"])
        self.assertEqual(code, 0, err)
        analysis = analyzer.analyze(self.session_dir, hh=hh_path, bootstrap=20, seed=1)
        self.assertTrue(any("differ between sources" in w for w in analysis["warnings"]))


# ---------------------------------------------------------------------------
# Release pipeline
# ---------------------------------------------------------------------------

RUST_HANDS = 40
RUST_SEEDS = 12
POKERBENCH_SPOTS = 40
SLUMBOT_HANDS = 30
SWITCHING_KEY = evaluator.SWITCHING_CONTRAST_KEY
RUST_BASE, RUST_TUNED = "base_low_facts_tracker", "step140_low_facts_tracker"
TABLE_BB_CHIPS = evaluator.TABLE_BIG_BLIND_CHIPS


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def write_synthetic_inputs(root: Path, passing: bool) -> dict:
    """Synthetic Phase 0-3 harness outputs in the schemas eval_release_gates reads.

    passing=True: tuned beats base on every gate. passing=False: tuned is worse
    on the Rust (Phase 0) and PokerBench (Phase 1) gates, and the switching
    contrast is positive (advisory).
    """
    sign = 1.0 if passing else -1.0
    table = root / "table-bench"
    # Both arms share one condition (raw), so the pair differs only by adapter.
    manifest = {"table_config": {
        RUST_BASE: {"memory": "none", "scaffold": "none"},
        RUST_TUNED: {"memory": "none", "scaffold": "none"}}}
    (table / "manifest.json").parent.mkdir(parents=True, exist_ok=True)
    (table / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (table / "summary.json").write_text(json.dumps(
        {"expected_per_arm": RUST_SEEDS}), encoding="utf-8")
    rust_rows = []
    for seed in range(RUST_SEEDS):
        wobble = (seed % 4) * 0.8  # shared per-seed luck, so pairs cancel it
        for arm in (RUST_BASE, RUST_TUNED):
            bb = 4.0 + wobble + (sign * 6.0 if arm == RUST_TUNED else 0.0)
            net = round(bb * RUST_HANDS * TABLE_BB_CHIPS / 100.0)
            rust_rows.append({"arm": arm, "seed": seed, "run": f"run-{arm}-{seed}", "result": {
                "net_chips": [net, -net], "completed_hands": RUST_HANDS,
                "requested_hands": RUST_HANDS,
                "stats": {"requests": 120, "fallbacks": 0},
                "luck_adjusted_bb_per_100": bb}})
    write_jsonl(table / "results.jsonl", rust_rows)

    pokerbench = root / "pokerbench-base.jsonl"
    pokerbench_tuned = root / "pokerbench-tuned.jsonl"
    base_rows, tuned_rows = [], []
    for index in range(POKERBENCH_SPOTS):
        base_rows.append({"index": index, "exact_match": index % 2 == 0})
        # Base is 50%; passing tuned is 90%, failing tuned is ~33%.
        tuned_match = index % 10 != 9 if passing else index % 3 == 0
        tuned_rows.append({"index": index, "exact_match": tuned_match})
    write_jsonl(pokerbench, base_rows)
    write_jsonl(pokerbench_tuned, tuned_rows)

    slumbot_base = root / "slumbot-base.jsonl"
    slumbot_tuned = root / "slumbot-tuned.jsonl"
    deal_rows = []
    for index in range(SLUMBOT_HANDS):
        deal_rows.append({"hole_cards": ["Ah", "Kd"] if index % 2 else ["7c", "2d"],
                          "board": ["Qs", "Jh", str(2 + index % 8) + "s"]})
    slumbot_base_rows, slumbot_tuned_rows = [], []
    for index, deal in enumerate(deal_rows):
        base_payoff = 1000.0 + 10.0 * (index % 5)
        slumbot_base_rows.append({"hand_index": index, "payoff_mbb": base_payoff, **deal})
        slumbot_tuned_rows.append({"hand_index": index,
                                   "payoff_mbb": base_payoff + sign * 400.0, **deal})
    write_jsonl(slumbot_base, slumbot_base_rows)
    write_jsonl(slumbot_tuned, slumbot_tuned_rows)

    analysis = root / "learning-analysis.json"
    contrast_mean = -6.0 if passing else 6.0
    analysis.write_text(json.dumps({"layers": {evaluator.SWITCHING_DIRECTION: {"decision": {
        SWITCHING_KEY: {"mean": contrast_mean, "ci95": [contrast_mean - 2.0, contrast_mean + 2.0],
                        "n": 30, "draws": 1000}}}}}), encoding="utf-8")
    return {"table": table, "pokerbench_base": pokerbench, "pokerbench_tuned": pokerbench_tuned,
            "slumbot_base": slumbot_base, "slumbot_tuned": slumbot_tuned,
            "switching": analysis}


def run_evaluator(inputs: dict, out_dir: Path) -> tuple[int, dict]:
    argv = [
        "--mode", "aggregate", "--out-dir", str(out_dir),
        "--rust-table-dir", str(inputs["table"]),
        "--rust-base-arm", RUST_BASE, "--rust-tuned-arm", RUST_TUNED,
        "--rust-luck-field", "luck_adjusted_bb_per_100",
        "--pokerbench-base", str(inputs["pokerbench_base"]),
        "--pokerbench-tuned", str(inputs["pokerbench_tuned"]),
        "--expected-spots", str(POKERBENCH_SPOTS),
        "--slumbot-base", str(inputs["slumbot_base"]),
        "--slumbot-tuned", str(inputs["slumbot_tuned"]),
        "--slumbot-hands", str(SLUMBOT_HANDS),
        "--switching-analysis", str(inputs["switching"]),
        "--draws", "400", "--seed", "0",
    ]
    code, _, err = run_cli(evaluator.main, argv)
    if code not in (0, 2):
        raise AssertionError(f"eval_release_gates failed ({code}): {err}")
    payloads = {
        gate: json.loads((out_dir / "benchmarks" / f"{gate}.json").read_text(encoding="utf-8"))
        for gate in packager.ALL_GATE_IDS}
    return code, payloads


def write_adapter_and_gguf(root: Path) -> dict:
    adapter = root / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "r": 16, "lora_alpha": 32,
        "target_modules": ["q_proj", "v_proj"]}), encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_bytes(b"synthetic-weights" * 64)
    gguf = root / "poker-lora.gguf"
    gguf.write_bytes(b"GGUF" + b"\x00" * 256)
    verification = root / "conversion-verification.json"
    verification.write_text(json.dumps({
        "checks": 4, "layers": 12, "largest_relative_error": 1.5e-4}), encoding="utf-8")
    training = root / "training-data-manifest.json"
    training.write_text(json.dumps({
        "dataset": "synthetic-e2e-fixture",
        "leakage_check": {"disjoint_from_benchmarks": True}}), encoding="utf-8")
    diagnostics = root / "diagnostics.json"
    diagnostics.write_text(json.dumps({
        "illegal_actions": 0, "fallback_rate": 0.0, "hands_observed": 500}), encoding="utf-8")
    return {"adapter": adapter, "gguf": gguf, "verification": verification,
            "training": training, "diagnostics": diagnostics}


def package_args(bundle: dict, benchmarks: dict, output: Path, *extra: str) -> list[str]:
    argv = [
        "--adapter", str(bundle["adapter"]), "--output", str(output),
        "--gguf", str(bundle["gguf"]), "--conversion-verification", str(bundle["verification"]),
        "--benchmark-rust", str(benchmarks[RUST_GATE]),
        "--benchmark-pokerbench", str(benchmarks[POKERBENCH_GATE]),
        "--benchmark-slumbot", str(benchmarks[SLUMBOT_GATE]),
        "--benchmark-switching", str(benchmarks[packager.SWITCHING_GATE_ID]),
        "--training-data-manifest", str(bundle["training"]),
        "--diagnostics", str(bundle["diagnostics"]),
        "--base-model-revision", "a" * 40,
        "--base-gguf-sha256", hashlib.sha256(b"base").hexdigest(),
        "--model-name", "Inkling-2-Mini-Poker-e2e",
        "--author", "E2E Fixture",
    ]
    return argv + list(extra)


RUST_GATE = packager.RUST_GATE_ID
POKERBENCH_GATE = "pokerbench-suite"
SLUMBOT_GATE = "slumbot-hunl"


def gate_paths(out_dir: Path) -> dict:
    benchmark_dir = out_dir / "benchmarks"
    return {gate: benchmark_dir / f"{gate}.json" for gate in packager.ALL_GATE_IDS}


class ReleaseE2ETests(unittest.TestCase):
    """eval_release_gates -> package_hf_release, local staging only."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_passing_gates_stage_a_consistent_bundle(self):
        inputs = write_synthetic_inputs(self.root / "in-pass", passing=True)
        eval_dir = self.root / "eval-pass"
        with no_network():
            code, payloads = run_evaluator(inputs, eval_dir)
            self.assertEqual(code, 0, "all required gates pass -> evaluator exits 0")
            for gate in (RUST_GATE, POKERBENCH_GATE, SLUMBOT_GATE):
                self.assertEqual(payloads[gate]["status"], "complete", gate)
                self.assertGreater(payloads[gate]["delta_ci95"][0], 0,
                                   f"{gate}: favorable CI must exclude zero")
            benchmarks = gate_paths(eval_dir)
            bundle = write_adapter_and_gguf(self.root / "fixtures")
            output = self.root / "staged-pass"
            code, out, err = run_cli(packager.main, package_args(
                bundle, benchmarks, output, "--require-gates"))
            self.assertEqual(code, 0, out + err)
        metadata = json.loads((output / "release-metadata.json").read_text(encoding="utf-8"))
        self.assertTrue(metadata["release_ready"])
        self.assertTrue(metadata["strict_gates"]["passed"])
        self.assertIsNone(metadata["watermark"])
        self.assertTrue(metadata["no_auto_upload"])
        # Gate verdicts in the staged metadata match the evaluator's payloads.
        for gate in (RUST_GATE, POKERBENCH_GATE, SLUMBOT_GATE):
            self.assertTrue(metadata["benchmarks"][gate]["gate_passed"], gate)
            self.assertEqual(metadata["benchmarks"][gate]["status"], "complete")
        readme = (output / "README.md").read_text(encoding="utf-8")
        self.assertIn("STATUS: RELEASE READY", readme)
        self.assertNotIn(packager.DRAFT_WATERMARK, readme)
        for gate in (RUST_GATE, POKERBENCH_GATE, SLUMBOT_GATE):
            self.assertIn(packager.GATE_NAMES[gate], readme)
        # Manifest covers every staged file with the bytes actually on disk.
        manifest = json.loads((output / "SHA256SUMS.json").read_text(encoding="utf-8"))
        staged = sorted(str(p.relative_to(output)) for p in output.rglob("*")
                        if p.is_file() and p.name != "SHA256SUMS.json")
        self.assertEqual(sorted(manifest), staged)
        for name, digest in manifest.items():
            self.assertEqual(packager.sha256_file(output / name), digest, name)
        self.assertTrue((output / "poker.gguf").is_file())
        self.assertTrue((output / "benchmarks" / f"{RUST_GATE}.json").is_file())

    def test_failing_rust_gate_fails_closed_under_require_gates(self):
        inputs = write_synthetic_inputs(self.root / "in-fail", passing=False)
        eval_dir = self.root / "eval-fail"
        with no_network():
            code, payloads = run_evaluator(inputs, eval_dir)
            self.assertEqual(code, 2, "a failing required gate must not be READY")
            self.assertEqual(payloads[RUST_GATE]["status"], "complete")
            self.assertLess(payloads[RUST_GATE]["delta_ci95"][1], 0)
            benchmarks = gate_paths(eval_dir)
            bundle = write_adapter_and_gguf(self.root / "fixtures")

            check_code, _, _ = run_cli(packager.main, [
                "--check-gates",
                "--benchmark-rust", str(benchmarks[RUST_GATE]),
                "--benchmark-pokerbench", str(benchmarks[POKERBENCH_GATE]),
                "--benchmark-slumbot", str(benchmarks[SLUMBOT_GATE]),
            ])
            self.assertEqual(check_code, 2)

            output = self.root / "staged-fail"
            code, out, err = run_cli(packager.main, package_args(
                bundle, benchmarks, output, "--require-gates"))
        self.assertEqual(code, 2, out + err)
        self.assertIn("NOT RELEASE READY", out)
        self.assertFalse(output.exists(), "fail-closed: nothing staged on a blocked release")

    def test_dry_run_is_watermarked_and_never_release_ready(self):
        inputs = write_synthetic_inputs(self.root / "in-dry", passing=False)
        eval_dir = self.root / "eval-dry"
        with no_network():
            run_evaluator(inputs, eval_dir)
            benchmarks = gate_paths(eval_dir)
            bundle = write_adapter_and_gguf(self.root / "fixtures")
            output = self.root / "staged-dry"
            code, out, err = run_cli(packager.main, package_args(
                bundle, benchmarks, output, "--require-gates",
                "--allow-unverified-dry-run"))
        self.assertEqual(code, 0, out + err)
        metadata = json.loads((output / "release-metadata.json").read_text(encoding="utf-8"))
        self.assertFalse(metadata["release_ready"])
        self.assertEqual(metadata["watermark"], packager.DRAFT_WATERMARK)
        readme = (output / "README.md").read_text(encoding="utf-8")
        self.assertIn(packager.DRAFT_WATERMARK, readme)
        self.assertNotIn("STATUS: RELEASE READY", readme)

    def test_default_packaging_without_gates_is_marked_not_ready(self):
        # Pinned current behavior: without --require-gates the packager stages
        # and exits 0 even when a gate fails. The metadata and README must say
        # NOT RELEASE READY. Use --require-gates for any real promotion decision.
        inputs = write_synthetic_inputs(self.root / "in-default", passing=False)
        eval_dir = self.root / "eval-default"
        with no_network():
            run_evaluator(inputs, eval_dir)
            benchmarks = gate_paths(eval_dir)
            bundle = write_adapter_and_gguf(self.root / "fixtures")
            output = self.root / "staged-default"
            code, _, _ = run_cli(packager.main, package_args(bundle, benchmarks, output))
        self.assertEqual(code, 0)
        metadata = json.loads((output / "release-metadata.json").read_text(encoding="utf-8"))
        self.assertFalse(metadata["release_ready"])
        self.assertIn("NOT RELEASE READY", (output / "README.md").read_text(encoding="utf-8"))

    def test_strict_mode_does_not_block_on_pokerbench_failure_known_gap(self):
        # Known gap, pinned on purpose: --require-gates strict prechecks only
        # cover the Rust delta, illegal actions, provenance, and revision. A
        # failing PokerBench gate still stages, marked not-ready in metadata.
        inputs = write_synthetic_inputs(self.root / "in-pb", passing=True)
        pokerbench_tuned = inputs["pokerbench_tuned"]
        write_jsonl(pokerbench_tuned, [
            {"index": i, "exact_match": i % 4 == 0} for i in range(POKERBENCH_SPOTS)])
        eval_dir = self.root / "eval-pb"
        with no_network():
            code, payloads = run_evaluator(inputs, eval_dir)
            self.assertEqual(code, 2)
            self.assertLess(payloads[POKERBENCH_GATE]["delta_ci95"][1], 0)
            benchmarks = gate_paths(eval_dir)
            bundle = write_adapter_and_gguf(self.root / "fixtures")
            output = self.root / "staged-pb"
            code, _, _ = run_cli(packager.main, package_args(
                bundle, benchmarks, output, "--require-gates"))
        self.assertEqual(code, 0)
        metadata = json.loads((output / "release-metadata.json").read_text(encoding="utf-8"))
        self.assertFalse(metadata["release_ready"])
        self.assertFalse(metadata["benchmarks"][POKERBENCH_GATE]["gate_passed"])


if __name__ == "__main__":
    unittest.main()
