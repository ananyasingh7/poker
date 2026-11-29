# ABOUTME: Unit and integration tests for the post-session live-table analyzer.
# ABOUTME: Covers single/multi-human sessions, partial logs, PokerStars input, metric accuracy and public-only redaction.
"""Offline tests for analyze_live_session.py.

Hand-built fixtures have hand-computed expected values, so the metric tests
check arithmetic rather than re-running the code under test.  Integration
tests drive the real arena (``live_table_arena.Arena``) with a stubbed Inkling
client, so no model endpoint is contacted and no spend can occur.
"""

import contextlib
import io
import json
import random
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyze_live_session as analyzer  # noqa: E402
import live_table_arena as arena_mod  # noqa: E402

BB = 100
SB = 50

# Exporter output for one heads-up all-in hand (pokerstars_export.Exporter).
POKERSTARS_SAMPLE = """PokerStars Hand #7191089600892374487: Hold'em No Limit ($1.00/$2.00 USD) - 2026/01/01 00:00:00 ET
Table 'T' 2-max Seat #1 is the button
Seat 1: Hero ($200.00 in chips)
Seat 2: Villain ($200.00 in chips)
Hero: posts small blind $1.00
Villain: posts big blind $2.00
*** HOLE CARDS ***
Dealt to Hero [8h 3d]
Hero: raises $198.00 to $200.00 and is all-in
Villain: calls $198.00 and is all-in
*** FLOP *** [3h 2c Th]
*** TURN *** [3h 2c Th] [Qd]
*** RIVER *** [3h 2c Th Qd] [7c]
*** SHOW DOWN ***
Hero: shows [8h 3d] (a pair of Threes)
Villain: shows [Td 3h] (two pair, Tens and Threes)
Villain collected $400.00 from pot
*** SUMMARY ***
Total pot $400.00 | Rake $0.00
Board [3h 2c Th Qd 7c]
Seat 1: Hero (button) (small blind) showed [8h 3d] and lost with a pair of Threes
Seat 2: Villain (big blind) showed [Td 3h] and won ($400.00) with two pair, Tens and Threes
"""

CARD_TOKEN = re.compile(r"\b[2-9TJQKA][cdhs]\b")


def make_hand(number, seats, blinds, actions, won, *, board=(), showdown=(),
              holes=None, decisions=None, bb=BB):
    """Build a normalised Hand; net is derived exactly as the loader does."""
    action_list = [dict(street=s, seat=seat, action=kind, amount=amount)
                   for (s, seat, kind, amount) in actions]
    blind_list = list(blinds)
    won_map = dict(won)
    uncalled = [(seat, amt) for (seat, amt) in won_map.pop("_uncalled", [])]
    invested = analyzer._invested(action_list, blind_list, uncalled)
    names = set(seats) | set(invested) | set(won_map)
    net = {name: won_map.get(name, 0) - invested.get(name, 0) for name in names}
    return analyzer.Hand(
        number=number, seats=list(seats), big_blind=bb, actions=action_list,
        board=list(board), showdown=list(showdown), won=won_map, net=net,
        pot=sum(won_map.values()), holes=dict(holes or {}),
        decisions=list(decisions or []), source="test")


def hh_fixture_hands():
    """Three heads-up hands with known outcomes for Hero and Villain."""
    # 1: Hero raises to 300, Villain folds.  Hero +1bb, Villain -1bb.
    h1 = make_hand(
        1, ["Hero", "Villain"], [("Hero", SB), ("Villain", BB)],
        [("preflop", "Hero", "raise", 300), ("preflop", "Villain", "fold", 0)],
        {"Hero": 400})
    # 2: Villain raises to 300, Hero 3-bets to 900, Villain folds.  Hero +3bb.
    h2 = make_hand(
        2, ["Hero", "Villain"], [("Hero", SB), ("Villain", BB)],
        [("preflop", "Villain", "raise", 300), ("preflop", "Hero", "raise", 900),
         ("preflop", "Villain", "fold", 0)],
        {"Hero": 600, "_uncalled": [("Hero", 600)]})
    # 3: Hero limps, Villain checks; flop bet 100 by Villain, Hero calls;
    # Hero wins the 400 pot at showdown.  Hero +2bb.
    h3 = make_hand(
        3, ["Hero", "Villain"], [("Hero", SB), ("Villain", BB)],
        [("preflop", "Hero", "call", 50), ("preflop", "Villain", "check", 0),
         ("flop", "Villain", "bet", 100), ("flop", "Hero", "call", 100)],
        {"Hero": 400}, board=["Ah", "Kd", "2c", "7s", "9h"],
        showdown=["Hero", "Villain"])
    return [h1, h2, h3]


class InvestedAndPokerStarsParsingTests(unittest.TestCase):
    def test_invested_handles_calls_bets_and_raise_to_totals(self):
        actions = [
            {"street": "preflop", "seat": "Hero", "action": "raise", "amount": 300},
            {"street": "preflop", "seat": "Villain", "action": "call", "amount": 200},
            {"street": "flop", "seat": "Villain", "action": "bet", "amount": 100},
            {"street": "flop", "seat": "Hero", "action": "raise", "amount": 400},
        ]
        blinds = [("Hero", SB), ("Villain", BB)]
        invested = analyzer._invested(actions, blinds, [])
        # Hero: SB 50, raise to 300 preflop, then raise to 400 on flop (+400).
        self.assertEqual(invested["Hero"], 50 + 250 + 400)
        # Villain: BB 100, call 200 more, then bet 100 on flop.
        self.assertEqual(invested["Villain"], 100 + 200 + 100)

    def test_uncalled_returns_reduce_invested(self):
        invested = analyzer._invested(
            [{"street": "preflop", "seat": "Hero", "action": "raise", "amount": 900}],
            [("Hero", SB), ("Villain", BB)], [("Hero", 600)])
        self.assertEqual(invested["Hero"], 900 - 600)

    def test_jsonl_record_normalises_single_human_hand(self):
        record = {
            "hand_number": 4, "bb_amount": BB, "sb_name": "hero", "sb_amount": SB,
            "bb_name": "Inkling",
            "seats": [{"name": "hero", "start_stack": 10000},
                      {"name": "Inkling", "start_stack": 10000}],
            "dealt": [{"name": "hero", "hole": "Ah Kh"},
                      {"name": "Inkling", "hole": "7c 2d"}],
            "history": [
                {"type": "action", "street": "preflop", "seat": "hero",
                 "action": "raises to", "amount": 300},
                {"type": "action", "street": "preflop", "seat": "Inkling",
                 "action": "folds"},
            ],
            "results": [{"seat": "hero", "wins": 400, "hand": ""}],
            "final_board": "",
            "showdown_seats": [],
            "pot_total": 400,
            "net": {"hero": 100, "Inkling": -100},
        }
        hand = analyzer.hand_from_jsonl_record(record, public_only=False)
        self.assertEqual(hand.number, 4)
        self.assertEqual(hand.net, {"hero": 100, "Inkling": -100})
        self.assertEqual(hand.holes, {"hero": ["Ah", "Kh"], "Inkling": ["7c", "2d"]})

    def test_jsonl_record_without_big_blind_is_rejected(self):
        with self.assertRaises(analyzer.HandParseError):
            analyzer.hand_from_jsonl_record(
                {"hand_number": 1, "seats": [{"name": "a"}], "dealt": []},
                public_only=False)

    def test_pokerstars_sample_parses_to_known_outcome(self):
        hands = analyzer.parse_pokerstars_hands(POKERSTARS_SAMPLE, public_only=False)
        self.assertEqual(len(hands), 1)
        hand = hands[0]
        self.assertEqual(hand.number, 7191089600892374487)
        # pokerstars_export prints chips as dollars, so $2.00 is a 2-chip big blind.
        self.assertEqual(hand.big_blind, 2)
        self.assertEqual(hand.seats, ["Hero", "Villain"])
        self.assertEqual(hand.won, {"Villain": 400})
        self.assertEqual(hand.net["Villain"], 200)
        self.assertEqual(hand.net["Hero"], -200)
        self.assertEqual(hand.board, ["3h", "2c", "Th", "Qd", "7c"])
        self.assertEqual(set(hand.showdown), {"Hero", "Villain"})

    def test_pokerstars_public_only_hides_unshown_hero_hole(self):
        text = POKERSTARS_SAMPLE.replace("Hero: shows [8h 3d]", "Hero: mucks hand")
        hands = analyzer.parse_pokerstars_hands(text, public_only=True)
        self.assertNotIn("Hero", hands[0].holes)
        self.assertIn("Villain", hands[0].holes)


class RolesTests(unittest.TestCase):
    def test_summary_roles_and_scripted_names(self):
        hand = make_hand(1, ["hero", "Inkling", "tight_1"],
                         [], [], {"hero": 0})
        summary = {"inkling_name": "Inkling", "humans": {"hero": {}}}
        roles = analyzer.resolve_roles([hand], summary)
        self.assertEqual(roles.inkling, ["Inkling"])
        self.assertEqual(roles.humans, ["hero"])
        self.assertEqual(roles.scripted, ["tight_1"])

    def test_multi_human_roles_come_from_summary(self):
        hand = make_hand(1, ["hero_1", "Inkling", "hero_2", "lag_1"], [], [], {})
        summary = {"inkling_name": "Inkling", "humans": {"hero_1": {}, "hero_2": {}}}
        roles = analyzer.resolve_roles([hand], summary)
        self.assertEqual(roles.humans, ["hero_1", "hero_2"])
        self.assertEqual(roles.scripted, ["lag_1"])

    def test_inkling_found_from_decisions_when_summary_missing(self):
        hand = make_hand(1, ["hero", "Bot"], [], [], {},
                         decisions=[{"seat": "Bot", "street": "preflop",
                                     "action": "call", "latency_ms": 5}])
        roles = analyzer.resolve_roles([hand], {})
        self.assertEqual(roles.inkling, ["Bot"])
        self.assertEqual(roles.humans, ["hero"])
        self.assertTrue(roles.inferred)

    def test_overrides_win_over_inference(self):
        hand = make_hand(1, ["hero", "Inkling", "other"], [], [], {})
        roles = analyzer.resolve_roles([hand], {}, inkling_override=["other"],
                                       human_override=["hero"])
        self.assertEqual(roles.inkling, ["other"])
        self.assertEqual(roles.humans, ["hero"])


class MetricAccuracyTests(unittest.TestCase):
    def setUp(self):
        self.hands = hh_fixture_hands()

    def test_hero_metrics_match_hand_arithmetic(self):
        metrics = analyzer.seat_metrics(self.hands, "Hero", 0, __import__("random").Random(0))
        self.assertEqual(metrics["hands"], 3)
        self.assertEqual(metrics["net_bb"], 6.0)  # +1bb, +3bb, +2bb
        self.assertEqual(metrics["bb_per_100"], 200.0)
        self.assertEqual(metrics["win_pct"], 100.0)
        self.assertAlmostEqual(metrics["vpip_pct"], 100.0)
        self.assertAlmostEqual(metrics["pfr_pct"], 66.67, places=2)
        self.assertEqual(metrics["threebet_count"], 1)
        self.assertEqual(metrics["threebet_opportunities"], 1)
        self.assertEqual(metrics["threebet_pct"], 100.0)
        self.assertEqual(metrics["af"], 0.0)  # one postflop call, no aggression
        self.assertEqual(metrics["saw_flop_hands"], 1)
        self.assertEqual(metrics["showdowns"], 1)
        self.assertEqual(metrics["wtsd_pct"], 100.0)

    def test_redline_and_blueline_sum_to_total(self):
        metrics = analyzer.seat_metrics(self.hands, "Hero", 0, __import__("random").Random(0))
        self.assertAlmostEqual(metrics["showdown_bb_per_100"], round(200 / 3, 2), places=2)
        self.assertAlmostEqual(metrics["non_showdown_bb_per_100"], round(400 / 3, 2), places=2)
        self.assertEqual(round(metrics["showdown_bb_per_100"] + metrics["non_showdown_bb_per_100"], 2),
                         metrics["bb_per_100"])

    def test_villain_metrics_and_undefined_af(self):
        metrics = analyzer.seat_metrics(self.hands, "Villain", 0, __import__("random").Random(0))
        self.assertEqual(metrics["bb_per_100"], -200.0)
        self.assertAlmostEqual(metrics["vpip_pct"], 33.33, places=2)
        self.assertAlmostEqual(metrics["pfr_pct"], 33.33, places=2)
        self.assertIsNone(metrics["af"])  # bet, never called postflop
        self.assertEqual(metrics["postflop_aggressions"], 1)
        # Folded to Hero's raise in hand 1: one 3-bet opportunity, none taken.
        self.assertEqual(metrics["threebet_opportunities"], 1)
        self.assertEqual(metrics["threebet_pct"], 0.0)

    def test_bootstrap_ci_brackets_estimate_and_is_seeded(self):
        values = [1.0, 3.0, 2.0, -1.0, 0.5, 4.0, -2.0, 2.5]
        first = analyzer.bootstrap_bb_per_100_ci(values, 500, __import__("random").Random(7))
        second = analyzer.bootstrap_bb_per_100_ci(values, 500, __import__("random").Random(7))
        self.assertEqual(first, second)
        estimate = 100.0 * sum(values) / len(values)
        self.assertLessEqual(first[0], estimate)
        self.assertGreaterEqual(first[1], estimate)

    def test_bootstrap_ci_is_none_for_single_hand(self):
        self.assertEqual(
            analyzer.bootstrap_bb_per_100_ci([1.0], 100, __import__("random").Random(0)),
            (None, None))

    def test_head_to_head_shared_hand_numbers(self):
        row = analyzer.head_to_head(self.hands, "Hero", "Villain")
        self.assertEqual(row["shared_hands"], 3)
        self.assertEqual(row["inkling_net_bb"], 6.0)
        self.assertEqual(row["human_net_bb"], -6.0)
        self.assertEqual(row["inkling_minus_human_bb_per_100"], 400.0)
        self.assertEqual(row["both_showdown_hands"], 1)


class InklingDiagnosticsTests(unittest.TestCase):
    def decision(self, action, street="preflop", **kwargs):
        base = {"seat": "Bot", "street": street, "action": action, "amount": None,
                "latency_ms": 10.0, "fallback": False, "reason": ""}
        base.update(kwargs)
        return base

    def test_latency_percentiles_and_fallback_classes(self):
        decisions = [
            self.decision("call", latency_ms=10.0),
            self.decision("call", latency_ms=20.0),
            self.decision("check", latency_ms=30.0),
            self.decision("fold", latency_ms=40.0, fallback=True,
                          reason="endpoint error / timeout: timed out"),
            self.decision("check", latency_ms=1000.0, fallback=True,
                          reason="bet 5 below minimum 10"),
            self.decision("call", latency_ms=50.0, strategy_rejected=2),
        ]
        hand = make_hand(1, ["hero", "Bot"], [], [], {}, decisions=decisions)
        diag = analyzer.inkling_diagnostics([hand], ["Bot"])["Bot"]
        self.assertEqual(diag["decisions"], 6)
        self.assertEqual(diag["latency_ms"]["p50"], 30.0)
        self.assertEqual(diag["latency_ms"]["p95"], 1000.0)
        self.assertEqual(diag["latency_ms"]["max"], 1000.0)
        self.assertEqual(diag["fallbacks"], 2)
        self.assertEqual(diag["timeouts"], 1)
        self.assertEqual(diag["illegal_fallbacks"], 1)
        self.assertEqual(diag["repaired_decisions"], 2)  # illegal fallback + rejected proposal
        self.assertAlmostEqual(diag["repair_rate_pct"], round(100 * 2 / 6, 2), places=2)

    def test_entropy_by_street_is_exact(self):
        decisions = [
            self.decision("call", street="flop"),
            self.decision("call", street="flop"),
            self.decision("raise", street="flop"),
            self.decision("fold", street="flop"),
            self.decision("check", street="turn"),
            self.decision("check", street="turn"),
        ]
        hand = make_hand(1, ["hero", "Bot"], [], [], {}, decisions=decisions)
        diag = analyzer.inkling_diagnostics([hand], ["Bot"])["Bot"]
        self.assertAlmostEqual(diag["action_entropy_bits"]["flop"], 1.5, places=3)
        self.assertEqual(diag["action_entropy_bits"]["turn"], 0.0)
        self.assertEqual(diag["action_mix"]["flop"], {"call": 2, "fold": 1, "raise": 1})

    def test_call_allin_counts_as_call(self):
        hand = make_hand(1, ["hero", "Bot"], [], [], {},
                         decisions=[self.decision("call_allin", street="river")])
        diag = analyzer.inkling_diagnostics([hand], ["Bot"])["Bot"]
        self.assertEqual(diag["action_mix"]["river"], {"call": 1})

    def test_seat_without_decisions_is_marked_unavailable(self):
        hand = make_hand(1, ["hero", "Bot"], [], [], {})
        diag = analyzer.inkling_diagnostics([hand], ["Bot"])
        self.assertEqual(diag, {"Bot": {"available": False, "decisions": 0}})


class NotableHandTests(unittest.TestCase):
    WEAK_HOLE = ["7c", "2d"]
    BOARD = ["Kh", "9s", "4d", "Jc", "3h"]

    def test_bluff_lost_on_river_is_labelled(self):
        hand = make_hand(
            1, ["hero", "Bot"], [("hero", SB), ("Bot", BB)],
            [("preflop", "hero", "call", 50), ("preflop", "Bot", "check", 0),
             ("flop", "Bot", "check", 0), ("flop", "hero", "check", 0),
             ("turn", "Bot", "check", 0), ("turn", "hero", "check", 0),
             ("river", "Bot", "bet", 200), ("river", "hero", "call", 0)],
            {"hero": 0}, board=self.BOARD, showdown=["Bot", "hero"],
            holes={"Bot": self.WEAK_HOLE})
        hand.won = {"hero": 0}
        hand.net = {"hero": -200, "Bot": 200}
        rows = analyzer.notable_inkling_hands([hand], ["Bot"], 10)
        self.assertEqual(rows[0]["labels"], ["bluff_lost"])

    def test_hero_call_label_needs_known_weak_hole(self):
        base_actions = [("river", "hero", "bet", 300), ("river", "Bot", "call", 300)]
        common = dict(board=self.BOARD, showdown=["Bot", "hero"])
        known = make_hand(1, ["hero", "Bot"], [], base_actions, {"Bot": 0, "hero": 600},
                          holes={"Bot": self.WEAK_HOLE}, **common)
        hidden = make_hand(2, ["hero", "Bot"], [], base_actions, {"Bot": 0, "hero": 600},
                           holes={}, **common)
        known_rows = analyzer.notable_inkling_hands([known], ["Bot"], 10)
        hidden_rows = analyzer.notable_inkling_hands([hidden], ["Bot"], 10)
        self.assertEqual(known_rows[0]["labels"], ["hero_call_lost"])
        self.assertEqual(hidden_rows, [])

    def test_timeout_hand_is_labelled_even_without_cards(self):
        decisions = [{"seat": "Bot", "street": "preflop", "action": "fold",
                      "amount": None, "latency_ms": 15000.0, "fallback": True,
                      "reason": "endpoint error / timeout: read timed out"}]
        hand = make_hand(1, ["hero", "Bot"], [], [], {}, decisions=decisions)
        rows = analyzer.notable_inkling_hands([hand], ["Bot"], 10)
        self.assertEqual(rows[0]["labels"], ["timeout"])
        self.assertIsNone(rows[0]["hole"])

    def test_biggest_pots_and_swings_are_ranked(self):
        hands = hh_fixture_hands()
        pots = analyzer.biggest_pots(hands, top=2)
        self.assertEqual([p["hand"] for p in pots], [2, 1])  # 600, then 400 tie by number
        swings = analyzer.seat_biggest_swings(hands, ["Hero"], top=5)["Hero"]
        self.assertEqual(swings["biggest_wins"][0]["hand"], 2)
        # Hand 2: Hero puts in 50 + 850 = 900, gets 600 back uncalled, so invests
        # 300 and collects 600.  Net +300 = 3bb (gross 600 would overstate it).
        self.assertEqual(swings["biggest_wins"][0]["amount_bb"], 3.0)
        self.assertEqual(swings["biggest_losses"], [])


class SessionLoadingTests(unittest.TestCase):
    def write_jsonl(self, directory, records, tail=""):
        path = Path(directory) / "session.jsonl"
        text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in records) + tail
        path.write_text(text, encoding="utf-8")
        return path

    def record(self, number, net_hero=100):
        return {
            "hand_number": number, "bb_amount": BB, "sb_name": "hero", "sb_amount": SB,
            "bb_name": "Bot",
            "seats": [{"name": "hero", "start_stack": 10000},
                      {"name": "Bot", "start_stack": 10000}],
            "dealt": [{"name": "hero", "hole": "Ah Kh"}, {"name": "Bot", "hole": "7c 2d"}],
            "history": [{"type": "action", "street": "preflop", "seat": "hero",
                         "action": "raises to", "amount": 300},
                        {"type": "action", "street": "preflop", "seat": "Bot",
                         "action": "folds"}],
            "results": [{"seat": "hero", "wins": 400, "hand": ""}],
            "final_board": "", "showdown_seats": [], "pot_total": 400,
            "net": {"hero": net_hero, "Bot": -net_hero},
        }

    def test_partial_last_line_and_bad_record_are_skipped_with_warnings(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.write_jsonl(tmp, [self.record(1), {"no": "hand"}],
                             tail='{"hand_number": 3, "seats"')
            loaded = analyzer.load_session(Path(tmp), None, public_only=False)
            self.assertEqual([h.number for h in loaded.hands], [1])
            joined = " | ".join(loaded.warnings)
            self.assertIn("invalid JSON", joined)
            self.assertIn("no integer hand_number", joined)
            self.assertIn("no summary.json", joined)

    def test_duplicate_hand_numbers_keep_first_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.write_jsonl(tmp, [self.record(1, 100), self.record(1, -100)])
            loaded = analyzer.load_session(Path(tmp), None, public_only=False)
            self.assertEqual(len(loaded.hands), 1)
            self.assertEqual(loaded.hands[0].net["hero"], 100)
            self.assertTrue(any("more than once" in w for w in loaded.warnings))

    def test_missing_session_raises_no_hands(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(analyzer.NoHandsError):
                analyzer.load_session(Path(tmp), None, public_only=False)

    def test_pokerstars_only_session_uses_hh_hands(self):
        with tempfile.TemporaryDirectory() as tmp:
            hh = Path(tmp) / "hands.txt"
            hh.write_text(POKERSTARS_SAMPLE, encoding="utf-8")
            loaded = analyzer.load_session(Path(tmp), hh, public_only=False)
            self.assertEqual(len(loaded.hands), 1)
            self.assertTrue(any("using PokerStars" in w for w in loaded.warnings))

    def test_reconciliation_flags_net_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.write_jsonl(tmp, [self.record(1, 100), self.record(2, 100)])
            hh = Path(tmp) / "hands.txt"
            hh.write_text(POKERSTARS_SAMPLE, encoding="utf-8")
            loaded = analyzer.load_session(Path(tmp), hh, public_only=False)
            self.assertTrue(any("hand count differs" in w for w in loaded.warnings))
            self.assertTrue(any("net chips for" in w for w in loaded.warnings))


def run_arena_session(out_dir, seat_kinds, hands=8, human_names=None):
    """Play ``hands`` hands on a real Arena table and export its session logs."""
    config = arena_mod.ArenaConfig(
        seat_kinds=seat_kinds, human_names=human_names, seed=11,
        small_blind=SB, big_blind=BB, starting_stack=10000, stack_mode="reset",
        out_dir=str(out_dir), shot_clock_secs=0)
    arena = arena_mod.Arena(config)
    counter = {"n": 0}

    def stub_decide(facts, legal, seat_name):
        counter["n"] += 1
        action = "check" if legal.get("check") else "call"
        if counter["n"] % 5 == 0:
            fallback_action = "check" if legal.get("check") else "fold"
            return arena_mod.DecisionRecord(
                seat=seat_name, street="", action=fallback_action, amount=None,
                latency_ms=15000.0, fallback=True,
                reason="endpoint error / timeout: timed out")
        return arena_mod.DecisionRecord(
            seat=seat_name, street="", action=action, amount=None,
            latency_ms=12.5 + counter["n"], fallback=False)

    arena.client.decide = stub_decide
    arena.open_log(Path(out_dir) / "session.jsonl")
    arena.start_hand()
    arena.play_until_human_or_end()
    for hand_index in range(hands):
        guard = 0
        while not arena.table.hand_over:
            guard += 1
            if guard > 200:
                raise RuntimeError("hand did not finish")
            turn = arena.table.next_to_act()
            if turn is None:
                break
            legal = arena.table.legal_actions(turn)
            if legal["check"]:
                arena.apply_hero_action("check", seat_idx=turn)
            elif legal.get("call") is not None:
                arena.apply_hero_action("call", seat_idx=turn)
            else:
                arena.apply_hero_action("call_allin", seat_idx=turn)
            arena.play_until_human_or_end()
        if hand_index < hands - 1:
            arena.next_hand()
    arena.export_session(str(out_dir))
    arena.logger.close()
    return arena


class ArenaSessionIntegrationTests(unittest.TestCase):
    """Real Arena play with a stubbed Inkling client (no endpoint, no spend)."""

    def test_single_human_session_is_analysed(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            run_arena_session(out, ["human", "inkling", "tight"], hands=8)
            analysis = analyzer.analyze(out)
            self.assertEqual(analysis["hands"], 8)
            self.assertEqual(analysis["roles"]["humans"], ["hero"])
            self.assertEqual(analysis["roles"]["inkling"], ["Inkling"])
            self.assertEqual(analysis["seats"]["hero"]["hands"], 8)
            self.assertEqual(analysis["seats"]["tight"]["role"], "scripted")
            diag = analysis["inkling_diagnostics"]["Inkling"]
            self.assertTrue(diag["available"])
            self.assertGreater(diag["decisions"], 0)
            self.assertGreaterEqual(diag["timeouts"], 1)
            self.assertTrue(any("timeout" in row["labels"]
                                for row in analysis["notable_inkling_hands"]))
            # Stack conservation: every hand's nets sum to zero at the table.
            total = sum(s["net_chips"] for s in analysis["seats"].values())
            self.assertEqual(total, 0)

    def test_multi_human_session_reports_every_head_to_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            run_arena_session(out, ["human", "inkling", "human", "lag"], hands=6)
            analysis = analyzer.analyze(out)
            self.assertEqual(sorted(analysis["roles"]["humans"]),
                             ["hero_1", "hero_2"])
            pairs = {(r["inkling"], r["human"]) for r in analysis["head_to_head"]}
            self.assertEqual(pairs, {("Inkling", "hero_1"), ("Inkling", "hero_2")})
            for row in analysis["head_to_head"]:
                self.assertEqual(row["shared_hands"], 6)

    def test_public_only_never_leaks_unshown_cards(self):
        """Every hole card in public output must belong to a seat that showed it.

        Cards are redealt each hand, so the check is per hand: a card hidden in
        hand N may legitimately appear as a board card in hand M.
        """
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            run_arena_session(out, ["human", "inkling", "human", "tight"], hands=10)
            shown_by_hand = {}
            dealt_by_hand = {}
            for line in (out / "session.jsonl").read_text().splitlines():
                record = json.loads(line)
                shown_by_hand[record["hand_number"]] = set(record.get("showdown_seats", []))
                dealt_by_hand[record["hand_number"]] = {
                    entry["name"]: entry["hole"].split() for entry in record["dealt"]}
            self.assertTrue(any(set(dealt_by_hand[h]) - shown_by_hand[h]
                                for h in dealt_by_hand),
                            "fixture must produce hidden hole cards")

            public = analyzer.analyze(out, public_only=True)
            emitted = []  # (hand, seat, cards) for every hole card the report prints
            for pot in public["biggest_pots"]:
                emitted += [(pot["hand"], seat, cards) for seat, cards in pot["holes"].items()]
            for seat, swings in public["seat_swings"].items():
                for row in swings["biggest_wins"] + swings["biggest_losses"]:
                    if row["hole"] is not None:
                        emitted.append((row["hand"], seat, row["hole"]))
            for row in public["notable_inkling_hands"]:
                if row["hole"] is not None:
                    emitted.append((row["hand"], row["seat"], row["hole"]))
            self.assertTrue(emitted, "public output should still show shown cards")
            for hand, seat, cards in emitted:
                self.assertIn(seat, shown_by_hand[hand],
                              f"hand {hand}: {seat} hole printed but never shown")
                self.assertEqual(cards, dealt_by_hand[hand][seat])
            public_text = json.dumps(public, sort_keys=True) + analyzer._render_markdown(public)
            self.assertEqual(public["privacy"]["mode"], "public-only")
            self.assertFalse(public["privacy"]["strategy_distributions_included"])
            self.assertIn("shown cards only", public_text)

    def test_public_only_drops_strategy_distributions(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            out.mkdir()
            record = {"hand_number": 1, "bb_amount": BB, "sb_name": "hero",
                      "sb_amount": SB, "bb_name": "Inkling", "seats": [
                          {"name": "hero"}, {"name": "Inkling"}],
                      "dealt": [{"name": "hero", "hole": "Ah Kh"}],
                      "history": [], "results": [], "final_board": "",
                      "showdown_seats": [], "pot_total": 0, "net": {},
                      "decisions": [{"seat": "Inkling", "street": "preflop",
                                     "action": "call", "amount": None,
                                     "latency_ms": 5.0, "fallback": False,
                                     "reason": "", "strategy": [{"action": "call",
                                                                  "p": 0.9}]}]}
            (out / "session.jsonl").write_text(json.dumps(record) + "\n")
            public_hand = analyzer.load_session(out, None, True).hands[0]
            self.assertNotIn("strategy", public_hand.decisions[0])
            operator_hand = analyzer.load_session(out, None, False).hands[0]
            self.assertIn("strategy", operator_hand.decisions[0])


class CliTests(unittest.TestCase):
    def test_cli_writes_json_and_markdown_and_public_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            run_arena_session(out, ["human", "inkling", "tight"], hands=3)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(analyzer.main([str(out)]), 0)
                self.assertEqual(analyzer.main([str(out), "--public-only"]), 0)
            operator = json.loads((out / "analysis" / "analysis.json").read_text())
            public = json.loads((out / "analysis_public" / "analysis.json").read_text())
            self.assertEqual(operator["privacy"]["mode"], "operator")
            self.assertEqual(public["privacy"]["mode"], "public-only")
            self.assertTrue((out / "analysis_public" / "report.md").exists())

    def test_cli_returns_two_for_session_without_hands(self):
        with tempfile.TemporaryDirectory() as tmp:
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(analyzer.main([tmp]), 2)
            self.assertIn("no usable hands", err.getvalue())


class ReviewFixTests(unittest.TestCase):
    """Regression tests for W%, 3-bet accounting and the consistency checks."""

    def test_win_pct_counts_positive_net_only(self):
        # Hero collects less than it invested (net -50): not a win.
        loss = make_hand(1, ["Hero", "Villain"], [("Hero", SB), ("Villain", BB)],
                         [("preflop", "Hero", "call", 50), ("preflop", "Villain", "check", 0)],
                         {"Hero": 50, "Villain": 100})
        # Split pot where Hero gets back exactly what it put in (net 0): not a win.
        split = make_hand(2, ["Hero", "Villain"], [("Hero", SB), ("Villain", BB)],
                          [("preflop", "Hero", "call", 50), ("preflop", "Villain", "check", 0)],
                          {"Hero": 100, "Villain": 100})
        self.assertEqual(loss.net["Hero"], -50)
        self.assertEqual(split.net["Hero"], 0)
        metrics = analyzer.seat_metrics([loss, split], "Hero", 0, random.Random(0))
        self.assertEqual(metrics["win_pct"], 0.0)
        win = make_hand(3, ["Hero", "Villain"], [("Hero", SB), ("Villain", BB)],
                        [("preflop", "Hero", "call", 50), ("preflop", "Villain", "check", 0)],
                        {"Hero": 200})
        metrics = analyzer.seat_metrics([loss, split, win], "Hero", 0, random.Random(0))
        self.assertAlmostEqual(metrics["win_pct"], 33.33, places=2)

    def test_opener_who_is_3bet_then_4bets_gets_no_3bet_credit(self):
        hand = make_hand(
            1, ["Opener", "Reraiser"], [("Opener", SB), ("Reraiser", BB)],
            [("preflop", "Opener", "raise", 300), ("preflop", "Reraiser", "raise", 900),
             ("preflop", "Opener", "raise", 2000), ("preflop", "Reraiser", "fold", 0)],
            {"Opener": 0})
        opener = analyzer.seat_metrics([hand], "Opener", 0, random.Random(0))
        self.assertEqual(opener["threebet_count"], 0)
        self.assertEqual(opener["threebet_opportunities"], 0)
        self.assertIsNone(opener["threebet_pct"])
        self.assertEqual(opener["pfr_pct"], 100.0)

    def test_taken_3bet_opportunity_is_counted_once(self):
        hand = make_hand(
            1, ["Opener", "Reraiser"], [("Opener", SB), ("Reraiser", BB)],
            [("preflop", "Opener", "raise", 300), ("preflop", "Reraiser", "raise", 900),
             ("preflop", "Opener", "call", 600)],
            {"Reraiser": 1})
        reraiser = analyzer.seat_metrics([hand], "Reraiser", 0, random.Random(0))
        self.assertEqual(reraiser["threebet_opportunities"], 1)
        self.assertEqual(reraiser["threebet_count"], 1)
        self.assertEqual(reraiser["threebet_pct"], 100.0)
        for seat in ("Opener", "Reraiser"):
            row = analyzer.seat_metrics([hand], seat, 0, random.Random(0))
            self.assertLessEqual(row["threebet_count"], row["threebet_opportunities"])

    def test_threebet_never_counted_without_opportunity(self):
        # Seat limps first, another seat raises, then the limper raises: the
        # limper's first action came before the raise, so it had no 3-bet opportunity.
        hand = make_hand(
            1, ["Limper", "Raiser"], [("Limper", SB), ("Raiser", BB)],
            [("preflop", "Limper", "call", 50), ("preflop", "Raiser", "raise", 300),
             ("preflop", "Limper", "raise", 900)],
            {"Limper": 0})
        row = analyzer.seat_metrics([hand], "Limper", 0, random.Random(0))
        self.assertEqual(row["threebet_count"], 0)
        self.assertEqual(row["threebet_opportunities"], 0)

    def test_call_then_4bet_is_not_a_3bet(self):
        # A opens, S cold-calls, B 3-bets, S 4-bets: S is a 4-bet, not a 3-bet.
        hand = make_hand(
            1, ["A", "S", "B"], [("A", SB), ("S", BB)],
            [("preflop", "A", "raise", 300), ("preflop", "S", "call", 200),
             ("preflop", "B", "raise", 900), ("preflop", "S", "raise", 2000)],
            {"S": 0})
        facts = analyzer.hand_seat_facts(hand, "S")
        self.assertFalse(facts["threebet"])
        self.assertTrue(facts["threebet_opp"])
        row = analyzer.seat_metrics([hand], "S", 0, random.Random(0))
        self.assertEqual(row["threebet_count"], 0)
        self.assertEqual(row["threebet_opportunities"], 1)
        # B made the actual 3-bet against A's open.
        self.assertTrue(analyzer.hand_seat_facts(hand, "B")["threebet"])

    def test_recorded_net_mismatch_raises_integrity_warning(self):
        record = {
            "hand_number": 9, "bb_amount": BB, "sb_name": "hero", "sb_amount": SB,
            "bb_name": "Bot", "seats": [{"name": "hero"}, {"name": "Bot"}],
            "dealt": [], "history": [
                {"type": "action", "street": "preflop", "seat": "hero",
                 "action": "raises to", "amount": 300},
                {"type": "action", "street": "preflop", "seat": "Bot", "action": "folds"}],
            "results": [{"seat": "hero", "wins": 400}], "final_board": "",
            "showdown_seats": [], "pot_total": 400,
            "net": {"hero": 50, "Bot": -50}}
        hand = analyzer.hand_from_jsonl_record(record, public_only=False)
        self.assertTrue(any("recorded net for hero" in w for w in hand.integrity_warnings))

    def test_missing_latency_is_reported_not_counted_as_zero(self):
        decisions = [
            {"seat": "Bot", "street": "preflop", "action": "call", "amount": None,
             "latency_ms": 100.0, "fallback": False, "reason": ""},
            {"seat": "Bot", "street": "preflop", "action": "call", "amount": None,
             "fallback": False, "reason": ""},
        ]
        hand = make_hand(1, ["hero", "Bot"], [], [], {}, decisions=decisions)
        diag = analyzer.inkling_diagnostics([hand], ["Bot"])["Bot"]
        self.assertEqual(diag["latency_missing"], 1)
        self.assertEqual(diag["latency_ms"]["p50"], 100.0)

    def test_notable_hand_row_counts_fallbacks_not_timeouts(self):
        decisions = [{"seat": "Bot", "street": "preflop", "action": "fold", "amount": None,
                      "latency_ms": 5.0, "fallback": True, "reason": "unknown action 'x'"}]
        hand = make_hand(1, ["hero", "Bot"], [], [], {}, decisions=decisions)
        rows = analyzer.notable_inkling_hands([hand], ["Bot"], 10)
        self.assertEqual(rows[0]["fallback_decisions"], 1)
        self.assertNotIn("timeout_decisions", rows[0])



def jsonl_hand(number, *, history, results, net, bb_posted=BB, decisions=None,
               pot_total=None):
    """A session.jsonl hand record with hero posting SB and Bot posting BB."""
    record = {
        "hand_number": number, "bb_amount": bb_posted, "sb_name": "hero",
        "sb_amount": SB, "bb_name": "Bot",
        "seats": [{"name": "hero", "start_stack": 10000},
                  {"name": "Bot", "start_stack": 10000}],
        "dealt": [{"name": "hero", "hole": "Ah Kh"}, {"name": "Bot", "hole": "7c 2d"}],
        "history": history, "results": results, "final_board": "",
        "showdown_seats": [],
        "pot_total": sum(r["wins"] for r in results) if pot_total is None else pot_total,
        "net": net,
    }
    if decisions is not None:
        record["decisions"] = decisions
    return record


class AuditRegressionTests(unittest.TestCase):
    """Regression tests for the correctness defects fixed in the t_7f67860b review."""

    def test_bb_option_bet_is_a_street_total_not_an_increment(self):
        # Hero completes the SB (to 100), Bot takes its option and bets to 200
        # total, Hero folds, and the 100 excess is returned uncalled.
        history = [
            {"type": "action", "street": "preflop", "seat": "hero", "action": "calls",
             "amount": 50},
            {"type": "action", "street": "preflop", "seat": "Bot", "action": "bets",
             "amount": 200},
            {"type": "action", "street": "preflop", "seat": "hero", "action": "folds"},
            {"type": "uncalled", "seat": "Bot", "amount": 100},
        ]
        record = jsonl_hand(1, history=history, results=[{"seat": "Bot", "wins": 200}],
                            net={"hero": -100, "Bot": 100})
        hand = analyzer.hand_from_jsonl_record(record, public_only=False)
        self.assertEqual(hand.integrity_warnings, [])
        self.assertEqual(hand.net, {"hero": -100, "Bot": 100})
        invested = analyzer._invested(
            [{"street": "preflop", "seat": "Bot", "action": "bet", "amount": 200}],
            [("hero", SB), ("Bot", BB)], [])
        self.assertEqual(invested["Bot"], 200)

    def test_short_stacked_big_blind_is_normalised_by_table_stake(self):
        history = [{"type": "action", "street": "preflop", "seat": "hero",
                    "action": "folds"}]
        record = jsonl_hand(1, history=history, bb_posted=6,
                            results=[{"seat": "Bot", "wins": SB + 6}],
                            net={"hero": -SB, "Bot": SB})
        with_table = analyzer.hand_from_jsonl_record(record, False, table_big_blind=BB)
        self.assertEqual(with_table.big_blind, BB)
        self.assertEqual(analyzer._net_bb(with_table, "hero"), -0.5)
        posted_only = analyzer.hand_from_jsonl_record(record, False)
        self.assertEqual(posted_only.big_blind, 6)  # fallback when no summary

    def test_session_summary_big_blind_reaches_every_hand(self):
        history = [{"type": "action", "street": "preflop", "seat": "hero",
                    "action": "folds"}]
        record = jsonl_hand(1, history=history, bb_posted=6,
                            results=[{"seat": "Bot", "wins": SB + 6}],
                            net={"hero": -SB, "Bot": SB})
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "session.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
            Path(tmp, "summary.json").write_text(json.dumps({"big_blind": BB}),
                                                 encoding="utf-8")
            loaded = analyzer.load_session(Path(tmp), None, public_only=False)
        self.assertEqual(loaded.hands[0].big_blind, BB)

    def test_conservation_violations_are_reported_and_clean_hands_are_not(self):
        history = [{"type": "action", "street": "preflop", "seat": "hero",
                    "action": "folds"}]
        bad = jsonl_hand(1, history=history, results=[{"seat": "Bot", "wins": SB + BB}],
                         net={"hero": 5, "Bot": -10}, pot_total=999)
        warnings = analyzer.hand_from_jsonl_record(bad, False).integrity_warnings
        self.assertTrue(any("nets sum to -5, expected 0" in w for w in warnings), warnings)
        self.assertTrue(any("pot_total is 999" in w for w in warnings), warnings)
        clean_hands = analyzer.parse_pokerstars_hands(POKERSTARS_SAMPLE, public_only=False)
        self.assertEqual(clean_hands[0].integrity_warnings, [])

    def test_missing_latency_everywhere_does_not_crash_and_reports_na(self):
        decisions = [{"seat": "Bot", "street": "preflop", "action": "call", "amount": None,
                      "fallback": False, "reason": ""}]
        history = [{"type": "action", "street": "preflop", "seat": "hero",
                    "action": "folds"}]
        record = jsonl_hand(1, history=history, results=[{"seat": "Bot", "wins": SB + BB}],
                            net={"hero": -SB, "Bot": SB}, decisions=decisions)
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "session.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
            analysis = analyzer.analyze(Path(tmp))
        self.assertIsNone(analysis["inkling_diagnostics"]["Bot"]["latency_ms"])
        self.assertIn("n/a (no latency_ms logged)",
                      analyzer._render_markdown(analysis))

    def test_biggest_losses_are_signed_and_ranked_by_net(self):
        hands = hh_fixture_hands()
        losses = analyzer.seat_biggest_swings(hands, ["Villain"], top=5)["Villain"]
        self.assertEqual(losses["biggest_losses"][0]["hand"], 2)
        self.assertEqual(losses["biggest_losses"][0]["amount_bb"], -3.0)
        self.assertEqual(losses["biggest_wins"], [])

    def test_afq_and_wtsd_use_postflop_actions_and_flop_denominators(self):
        hands = hh_fixture_hands()
        rng = random.Random(0)
        villain = analyzer.seat_metrics(hands, "Villain", bootstrap=0, rng=rng)
        hero = analyzer.seat_metrics(hands, "Hero", bootstrap=0, rng=rng)
        # Villain: one postflop bet, nothing else -> AFq 1/1; AF undefined.
        self.assertEqual(villain["afq_pct"], 100.0)
        self.assertIsNone(villain["af"])
        # Hero: one postflop call -> AFq 0/1, AF 0.
        self.assertEqual(hero["afq_pct"], 0.0)
        self.assertEqual(hero["af"], 0.0)
        self.assertEqual(hero["wtsd_pct"], 100.0)
        self.assertEqual(villain["wtsd_pct"], 100.0)

    def test_malformed_pokerstars_block_is_skipped_with_warning(self):
        text = POKERSTARS_SAMPLE + "\n\nthis is not a hand\n\n" + POKERSTARS_SAMPLE
        warnings: List[str] = []
        hands = analyzer.parse_pokerstars_hands(text, False, warnings)
        self.assertEqual(len(hands), 2)
        self.assertTrue(any("block 2" in w and "skipped" in w for w in warnings), warnings)
        with self.assertRaises(analyzer.HandParseError):
            analyzer.parse_pokerstars_hands(text, False)

    def test_unknown_override_names_are_reported_not_dropped(self):
        hand = make_hand(1, ["hero", "Bot"], [], [], {})
        roles = analyzer.resolve_roles([hand], {}, inkling_override=["Nobody"],
                                       human_override=["Bot"])
        self.assertEqual(roles.inkling, [])
        self.assertTrue(any("Nobody" in w for w in roles.warnings), roles.warnings)
        overlap = analyzer.resolve_roles([hand], {}, inkling_override=["Bot"],
                                         human_override=["Bot", "hero"])
        self.assertEqual(overlap.humans, ["hero"])  # a seat is never both
        self.assertTrue(any("both human and Inkling" in w for w in overlap.warnings))

    def test_private_decision_fields_never_reach_public_outputs(self):
        decisions = [{
            "seat": "Bot", "street": "preflop", "action": "call", "amount": None,
            "latency_ms": 12.0, "fallback": False, "reason": "",
            "strategy": [{"action": "SECRET-STRATEGY", "prob": 1.0}],
            "strategy_rejected": 1, "sampled": True,
            "raw": "SECRET-RAW-REPLY", "thought": "SECRET-THOUGHT",
        }]
        history = [{"type": "action", "street": "preflop", "seat": "hero",
                    "action": "folds"}]
        record = jsonl_hand(1, history=history, results=[{"seat": "Bot", "wins": SB + BB}],
                            net={"hero": -SB, "Bot": SB}, decisions=decisions)
        kept = analyzer.hand_from_jsonl_record(record, public_only=True).decisions[0]
        self.assertTrue(set(kept) <= set(analyzer.PUBLIC_DECISION_KEYS), kept)
        self.assertEqual(kept["strategy_rejected"], 1)
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "session.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
            analysis = analyzer.analyze(Path(tmp), public_only=True)
        combined = json.dumps(analysis) + analyzer._render_markdown(analysis)
        for secret in ("SECRET-STRATEGY", "SECRET-RAW-REPLY", "SECRET-THOUGHT"):
            self.assertNotIn(secret, combined)



CANONICAL_EXPORTER_RECORD = json.loads(
    """
    {"version": 1, "rules": {"small_blind": 1, "big_blind": 2}, "seed": 7191089600892374487,
     "button": 0, "initial_stacks": [200, 200],
     "decisions": [{"seat": 0, "proposed": {"Ok": {"type": "raise_to", "amount": 200}},
                    "applied": {"type": "raise_to", "amount": 200}, "error": null},
                   {"seat": 1, "proposed": {"Ok": {"type": "call"}},
                    "applied": {"type": "call"}, "error": null}],
     "events": [{"event": "blind", "seat": 0, "amount": 1},
                {"event": "blind", "seat": 1, "amount": 2},
                {"event": "act", "seat": 0, "action": {"type": "raise_to", "amount": 200}},
                {"event": "act", "seat": 1, "action": {"type": "call"}},
                {"event": "board", "street": "Flop", "cards": [27, 0, 34]},
                {"event": "board", "street": "Turn", "cards": [27, 0, 34, 23]},
                {"event": "board", "street": "River", "cards": [27, 0, 34, 23, 5]},
                {"event": "reveal", "seat": 0, "cards": [32, 14]},
                {"event": "reveal", "seat": 1, "cards": [21, 27]},
                {"event": "award", "amount": 400, "eligible": [0, 1], "winners": [1],
                 "shares": [400]}],
     "final_stacks": [0, 400]}
    """
)

# One hand with an ante each, a raise-to that excludes the ante, an uncalled
# return and a collected pot.  True nets: Hero +3, Villain -3 (chips).
ANTE_SAMPLE = """PokerStars Hand #555: Hold'em No Limit ($1.00/$2.00 USD) - 2026/01/01 00:00:00 ET
Table 'T' 2-max Seat #1 is the button
Seat 1: Hero ($100.00 in chips)
Seat 2: Villain ($100.00 in chips)
Hero: posts the ante $1.00
Villain: posts the ante $1.00
Hero: posts small blind $1.00
Villain: posts big blind $2.00
*** HOLE CARDS ***
Dealt to Hero [8h 3d]
Hero: raises $3.00 to $4.00
Villain: folds
Uncalled bet ($2.00) returned to Hero
Hero collected $6.00 from pot
*** SUMMARY ***
Total pot $6.00 | Rake $0.00
"""


class ChipUnitAndAccountingRegressionTests(unittest.TestCase):
    """Regressions for the chip unit, antes, 4-bets, rate rounding and bad records."""

    def test_canonical_exporter_output_parses_to_record_chip_nets(self):
        import pokerstars_export as pse
        text = pse.Exporter().export([CANONICAL_EXPORTER_RECORD])
        hand = analyzer.parse_pokerstars_hands(text, public_only=False)[0]
        # initial_stacks [200, 200] -> final_stacks [0, 400]: chip nets -200 / +200.
        self.assertEqual(hand.net, {"Hero": -200, "Player2": 200})
        self.assertEqual(hand.big_blind, 2)
        self.assertEqual(hand.integrity_warnings, [])

    def test_ante_is_invested_but_not_absorbed_by_raise_to(self):
        hand = analyzer.parse_pokerstars_hands(ANTE_SAMPLE, public_only=False)[0]
        self.assertEqual(hand.integrity_warnings, [])
        self.assertEqual(hand.net, {"Hero": 3, "Villain": -3})
        self.assertEqual(sum(hand.net.values()), 0)

    def test_live_arena_pokerstars_export_matches_session_chip_nets(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            arena = run_arena_session(out, ["human", "inkling", "tight"], hands=6)
            hh_path = arena.export_pokerstars(out / "hands.txt")
            loaded = analyzer.load_session(out, hh_path, public_only=False)
        mismatch = [w for w in loaded.warnings
                    if "net chips" in w or "net for" in w or "hand count" in w]
        self.assertEqual(mismatch, [], loaded.warnings)
        jsonl_by_number = {h.number: h.net for h in loaded.hands}
        self.assertEqual(len(loaded.hh_hands), len(loaded.hands))
        for hh_hand in loaded.hh_hands:
            self.assertEqual(hh_hand.net, jsonl_by_number[hh_hand.number],
                             f"hand {hh_hand.number}")
            self.assertEqual(hh_hand.big_blind, loaded.hands[0].big_blind)

    def test_opener_4bet_and_cold_4bet_are_counted_and_not_3bets(self):
        opener = make_hand(
            1, ["Hero", "Villain"], [],
            [("preflop", "Hero", "raise", 250), ("preflop", "Villain", "raise", 750),
             ("preflop", "Hero", "raise", 2000), ("preflop", "Villain", "fold", 0)],
            {})
        hero = analyzer.hand_seat_facts(opener, "Hero")
        self.assertTrue(hero["fourbet"] and hero["fourbet_opp"])
        self.assertFalse(hero["threebet"])
        villain = analyzer.hand_seat_facts(opener, "Villain")
        self.assertTrue(villain["threebet"] and villain["threebet_opp"])
        self.assertFalse(villain["fourbet"])
        # Villain 3-bet, then folded to Hero's 4-bet: no 4-bet chance was left.
        self.assertFalse(villain["fourbet_opp"])

        cold = make_hand(
            2, ["Hero", "Villain", "Bob"], [],
            [("preflop", "Hero", "raise", 250), ("preflop", "Villain", "raise", 750),
             ("preflop", "Bob", "raise", 2000), ("preflop", "Hero", "fold", 0),
             ("preflop", "Villain", "fold", 0)],
            {})
        bob = analyzer.hand_seat_facts(cold, "Bob")
        self.assertTrue(bob["fourbet"] and bob["fourbet_opp"])
        self.assertFalse(bob["threebet"])  # two raises stood: a 4-bet, not a 3-bet
        self.assertTrue(bob["threebet_opp"])  # a raise was already made before his first action

        metrics = analyzer.seat_metrics([opener, cold], "Bob", 0, random.Random(0))
        self.assertEqual((metrics["fourbet_count"], metrics["fourbet_opportunities"]), (1, 1))
        self.assertEqual(metrics["fourbet_pct"], 100.0)
        self.assertEqual(metrics["threebet_count"], 0)

    def test_redline_and_blueline_rates_sum_exactly_to_bb_per_100(self):
        hands = [
            make_hand(1, ["Hero", "Villain"], [], [], {"Hero": 1},
                      showdown=["Hero", "Villain"]),
            make_hand(2, ["Hero", "Villain"], [], [], {"Hero": 1}),
            make_hand(3, ["Hero", "Villain"], [], [], {}),
        ]
        metrics = analyzer.seat_metrics(hands, "Hero", 0, random.Random(0))
        self.assertEqual(metrics["bb_per_100"], 0.67)
        self.assertEqual(metrics["showdown_bb_per_100"], 0.33)
        self.assertEqual(metrics["non_showdown_bb_per_100"], 0.34)
        self.assertEqual(round(metrics["showdown_bb_per_100"]
                               + metrics["non_showdown_bb_per_100"], 2),
                         metrics["bb_per_100"])

    def test_malformed_numeric_fields_skip_only_that_record(self):
        history = [{"type": "action", "street": "preflop", "seat": "hero",
                    "action": "folds"}]
        good = jsonl_hand(1, history=history, results=[{"seat": "Bot", "wins": SB + BB}],
                          net={"hero": -SB, "Bot": SB})
        null_pot = jsonl_hand(2, history=history, results=[{"seat": "Bot", "wins": SB + BB}],
                              net={"hero": -SB, "Bot": SB})
        null_pot["pot_total"] = None
        bad_uncalled = jsonl_hand(
            3, history=history + [{"type": "uncalled", "seat": "Bot", "amount": "lots"}],
            results=[{"seat": "Bot", "wins": SB + BB}], net={"hero": -SB, "Bot": SB})
        with tempfile.TemporaryDirectory() as tmp:
            lines = [json.dumps(r) for r in (good, null_pot, bad_uncalled)]
            Path(tmp, "session.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
            loaded = analyzer.load_session(Path(tmp), None, public_only=False)
        self.assertEqual([h.number for h in loaded.hands], [1])
        self.assertTrue(any("line 2" in w and "skipped" in w for w in loaded.warnings))
        self.assertTrue(any("line 3" in w and "skipped" in w for w in loaded.warnings))


class MalformedInputRegressionTests(unittest.TestCase):
    """Bad lines and fields skip or ignore locally; they never abort the run."""

    def test_fifth_raise_spot_is_not_a_fourbet_opportunity(self):
        # Hero opens, Villain 3-bets, Hero 4-bets; Bob first acts facing three raises.
        hand = make_hand(
            1, ["Hero", "Villain", "Bob"], [],
            [("preflop", "Hero", "raise", 250), ("preflop", "Villain", "raise", 750),
             ("preflop", "Hero", "raise", 2000), ("preflop", "Bob", "fold", 0),
             ("preflop", "Villain", "fold", 0)],
            {})
        bob = analyzer.hand_seat_facts(hand, "Bob")
        self.assertFalse(bob["fourbet"])
        self.assertFalse(bob["fourbet_opp"])
        metrics = analyzer.seat_metrics([hand], "Bob", 0, random.Random(0))
        self.assertIsNone(metrics["fourbet_pct"])
        self.assertEqual(metrics["fourbet_opportunities"], 0)

    def test_raise_without_to_amount_skips_only_that_block(self):
        bad = POKERSTARS_SAMPLE.replace("Hero: raises $198.00 to $200.00 and is all-in",
                                        "Hero: raises $198.00 and is all-in")
        self.assertNotEqual(bad, POKERSTARS_SAMPLE)
        text = "\n\n".join([POKERSTARS_SAMPLE, bad, POKERSTARS_SAMPLE])
        warnings: List[str] = []
        hands = analyzer.parse_pokerstars_hands(text, False, warnings)
        self.assertEqual(len(hands), 2)
        self.assertTrue(any("block 2" in w and "skipped" in w for w in warnings), warnings)
        with self.assertRaises(analyzer.HandParseError):
            analyzer.parse_pokerstars_hands(text, False)

    def test_bad_decision_fields_are_ignored_and_never_raise(self):
        bad_decision = {"seat": "Bot", "street": "preflop", "action": "call", "amount": None,
                        "latency_ms": "slow", "strategy_rejected": "x",
                        "fallback": False, "reason": ""}
        good_decision = dict(bad_decision, latency_ms=10.0, strategy_rejected=0)
        history = [{"type": "action", "street": "preflop", "seat": "hero",
                    "action": "folds"}]
        first = jsonl_hand(1, history=history, results=[{"seat": "Bot", "wins": SB + BB}],
                           net={"hero": -SB, "Bot": SB}, decisions=[bad_decision])
        second = jsonl_hand(2, history=history, results=[{"seat": "Bot", "wins": SB + BB}],
                            net={"hero": -SB, "Bot": SB}, decisions=[good_decision])
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "session.jsonl").write_text(
                "\n".join(json.dumps(r) for r in (first, second)) + "\n", encoding="utf-8")
            analysis = analyzer.analyze(Path(tmp))
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                rc = analyzer.main([tmp, "--out-dir", str(Path(tmp) / "out")])
        self.assertEqual(analysis["hands"], 2)
        diag = analysis["inkling_diagnostics"]["Bot"]
        self.assertEqual(diag["decisions"], 2)
        self.assertEqual(diag["latency_missing"], 1)
        self.assertTrue(any("invalid latency_ms" in w for w in analysis["warnings"]))
        self.assertTrue(any("invalid strategy_rejected" in w
                            for w in analysis["warnings"]))
        self.assertEqual(rc, 0)


FRACTIONAL_CENTS_SAMPLE = """PokerStars Hand #77: Hold'em No Limit ($0.50/$1.00 USD) - 2026/01/01 00:00:00 ET
Table 'T' 2-max Seat #1 is the button
Seat 1: Hero ($50.00 in chips)
Seat 2: Villain ($100.00 in chips)
Hero: posts small blind $0.50
Villain: posts big blind $1.00
*** HOLE CARDS ***
Dealt to Hero [8h 3d]
Hero: raises $1.50 to $2.00
Villain: folds
Uncalled bet ($1.00) returned to Hero
Hero collected $2.00 from pot
*** SUMMARY ***
Total pot $2.00 | Rake $0.00
"""


class ReviewRoundFourRegressionTests(unittest.TestCase):
    """Regressions for the net split, PokerStars input, bad records and CLI polish."""

    # 1. Redline/blueline net_bb conservation -----------------------------------

    def test_showdown_and_non_showdown_net_bb_sum_exactly_to_total(self):
        hands = [
            make_hand(1, ["Hero", "Villain"], [], [], {"Hero": 425},
                      bb=200, showdown=["Hero", "Villain"]),
            make_hand(2, ["Hero", "Villain"], [], [], {"Hero": 425}, bb=200),
        ]
        metrics = analyzer.seat_metrics(hands, "Hero", 0, random.Random(0))
        self.assertEqual(metrics["net_bb"], 4.25)
        self.assertEqual(round(metrics["showdown_net_bb"] + metrics["non_showdown_net_bb"], 2),
                         metrics["net_bb"])

    def test_residual_split_holds_for_small_big_blind(self):
        hands = [
            make_hand(1, ["Hero", "Villain"], [], [], {"Hero": 1},
                      bb=3, showdown=["Hero", "Villain"]),
            make_hand(2, ["Hero", "Villain"], [], [], {"Hero": 1}, bb=3),
            make_hand(3, ["Hero", "Villain"], [], [], {}, bb=3),
        ]
        metrics = analyzer.seat_metrics(hands, "Hero", 0, random.Random(0))
        self.assertEqual(metrics["net_bb"], 0.67)
        self.assertEqual(round(metrics["showdown_net_bb"] + metrics["non_showdown_net_bb"], 2),
                         metrics["net_bb"])

    # 2. PokerStars input ------------------------------------------------------

    def test_zero_big_blind_block_is_rejected_not_crashing(self):
        text = POKERSTARS_SAMPLE.replace("($1.00/$2.00 USD)", "($0.00/$0.00 USD)")
        with self.assertRaises(analyzer.HandParseError):
            analyzer.parse_pokerstars_hands(text, False)
        warnings: List[str] = []
        hands = analyzer.parse_pokerstars_hands(text + "\n\n" + POKERSTARS_SAMPLE,
                                                False, warnings)
        self.assertEqual(len(hands), 1)
        self.assertTrue(any("skipped" in w for w in warnings), warnings)

    def test_fractional_cent_file_keeps_chips_conserved_in_cents(self):
        warnings: List[str] = []
        hand = analyzer.parse_pokerstars_hands(FRACTIONAL_CENTS_SAMPLE, False, warnings)[0]
        self.assertEqual(hand.big_blind, 100)  # $1.00 in cents
        self.assertEqual(hand.net, {"Hero": 100, "Villain": -100})
        self.assertEqual(sum(hand.net.values()), 0)
        self.assertTrue(any("fractional dollars" in w for w in warnings), warnings)

    def test_whole_dollar_file_keeps_one_chip_per_dollar(self):
        self.assertEqual(analyzer._pokerstars_amount_scale(POKERSTARS_SAMPLE), 1)
        self.assertEqual(analyzer._pokerstars_amount_scale(FRACTIONAL_CENTS_SAMPLE), 100)

    def test_truncated_blocks_are_rejected_and_skipped(self):
        no_summary = POKERSTARS_SAMPLE.split("*** SUMMARY ***")[0]
        no_holes = POKERSTARS_SAMPLE.replace("*** HOLE CARDS ***\n", "")
        for text in (no_summary, no_holes):
            with self.assertRaises(analyzer.HandParseError):
                analyzer.parse_pokerstars_hands(text, False)
            warnings: List[str] = []
            hands = analyzer.parse_pokerstars_hands(
                "\n\n".join([POKERSTARS_SAMPLE, text, POKERSTARS_SAMPLE]), False, warnings)
            self.assertEqual(len(hands), 2)
            self.assertTrue(any("truncated" in w for w in warnings), warnings)

    def test_invalid_card_in_pokerstars_block_is_skipped(self):
        bad = POKERSTARS_SAMPLE.replace("Dealt to Hero [8h 3d]", "Dealt to Hero [8h 3x]")
        warnings: List[str] = []
        hands = analyzer.parse_pokerstars_hands(
            "\n\n".join([POKERSTARS_SAMPLE, bad]), False, warnings)
        self.assertEqual(len(hands), 1)
        self.assertTrue(any("invalid card" in w for w in warnings), warnings)

    # 3. Malformed JSONL containers, bools, non-finite telemetry ---------------

    def test_malformed_jsonl_records_are_each_skipped_without_raising(self):
        history = [{"type": "action", "street": "preflop", "seat": "hero", "action": "folds"}]
        good = jsonl_hand(1, history=history, results=[{"seat": "Bot", "wins": SB + BB}],
                          net={"hero": -SB, "Bot": SB})
        base = dict(good)
        broken = [
            dict(base, hand_number=True),                       # bool collides with hand 1
            dict(base, hand_number=2, bb_amount=True),          # bool big blind
            dict(base, hand_number=3, net="junk"),              # non-dict net
            dict(base, hand_number=4, history=[None]),          # null history entry
            dict(base, hand_number=5, decisions=[None]),        # null decision
            dict(base, hand_number=6, pot_total=float("inf")),  # non-finite amount
            dict(base, hand_number=7, final_board="Ah Kd 2c 7s 9h Qc"),  # six cards
            dict(base, hand_number=8, final_board="Zz"),        # invalid card token
            dict(base, hand_number=9, history=[dict(history[0], seat=None,
                                                    action="folds")]),
        ]
        lines = [json.dumps(good)] + [json.dumps(r) for r in broken]
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "session.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
            loaded = analyzer.load_session(Path(tmp), None, public_only=False)
        self.assertEqual([h.number for h in loaded.hands], [1])
        self.assertEqual(len([w for w in loaded.warnings if "skipped" in w]), len(broken))

    def test_bad_telemetry_is_ignored_and_output_stays_strict_json(self):
        history = [{"type": "action", "street": "preflop", "seat": "hero", "action": "folds"}]
        def hand(number, decision):
            return jsonl_hand(number, history=history,
                              results=[{"seat": "Bot", "wins": SB + BB}],
                              net={"hero": -SB, "Bot": SB}, decisions=[decision])
        base = {"seat": "Bot", "street": "preflop", "action": "call", "amount": None,
                "fallback": False, "reason": ""}
        records = [
            hand(1, dict(base, latency_ms=float("nan"))),
            hand(2, dict(base, latency_ms=float("inf"))),
            hand(3, dict(base, latency_ms=-5.0)),
            hand(4, dict(base, latency_ms=12.5, strategy_rejected=True)),
            hand(5, dict(base, latency_ms=12.5, strategy_rejected=7)),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "session.jsonl").write_text(
                "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
            analysis = analyzer.analyze(Path(tmp))
            # Strict JSON: no NaN/Infinity literals may reach analysis.json.
            json.dumps(analysis, allow_nan=False)
        self.assertEqual(analysis["hands"], 5)
        diag = analysis["inkling_diagnostics"]["Bot"]
        self.assertEqual(diag["latency_samples"], 2)  # only hands 4 and 5 keep latency
        self.assertEqual(diag["latency_ms"]["max"], 12.5)
        self.assertTrue(any("invalid strategy_rejected" in w for w in analysis["warnings"]))

    # 4. Consistency and CLI polish --------------------------------------------

    def test_markdown_reports_fourbet_and_blueline_terms(self):
        hands = hh_fixture_hands()
        analysis = analyzer.build_analysis(
            analyzer.LoadedSession(hands=hands, summary={}, warnings=[],
                                   sources={}, hh_hands=[]),
            analyzer.SeatRoles(inkling=[], humans=["Hero"], scripted=["Villain"],
                               inferred=True),
            public_only=False, bootstrap=0, top=5, notable_max=5, seed=0)
        report = analyzer._render_markdown(analysis)
        self.assertIn("| 3-bet | 4-bet | AF | AFq |", report)
        self.assertIn("Blueline (showdown) and redline (non-showdown)", report)
        self.assertNotIn("Redline (showdown)", report)

    def test_negative_top_and_notable_max_are_usage_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "session.jsonl").write_text(json.dumps(jsonl_hand(
                1, history=[{"type": "action", "street": "preflop", "seat": "hero",
                             "action": "folds"}],
                results=[{"seat": "Bot", "wins": SB + BB}],
                net={"hero": -SB, "Bot": SB})) + "\n", encoding="utf-8")
            for flag in ("--top", "--notable-max", "--bootstrap"):
                with self.subTest(flag=flag), \
                        contextlib.redirect_stderr(io.StringIO()), \
                        self.assertRaises(SystemExit) as caught:
                    analyzer.main([tmp, flag, "-1"])
                self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
