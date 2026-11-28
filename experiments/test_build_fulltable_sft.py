# ABOUTME: Unit tests for build_fulltable_sft.py covering Stage 2A/2B conversion and every safety validator.
# ABOUTME: Uses inline synthetic fixtures plus one real poker-lab hand (seed and events copied from a recorded run); no network.
"""Unit tests for build_fulltable_sft.py.

All fixtures are inline: PokerBench-style rows, poker-lab hand records, and
one real hand (seed, stacks, events and decisions copied verbatim from a
recorded poker-lab run). No network access and no repository data files.

Run with: python3 -B -m unittest experiments/test_build_fulltable_sft.py
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
_SPEC = importlib.util.spec_from_file_location(
    "build_fulltable_sft", os.path.join(_HERE, "build_fulltable_sft.py")
)
module = importlib.util.module_from_spec(_SPEC)
sys.modules["build_fulltable_sft"] = module
_SPEC.loader.exec_module(module)

P = module.parse_card

# A real recorded hand: seed, stacks, button, events and decisions as logged.
# Hero holes reconstructed from the seed match the recorded Reveal events:
# seat 0 = 8s 9h (also the seat-0 PlayerView hole [45, 33]), seat 1 = 6s Ac,
# seat 2 = Jd 2d.
REAL_SEED = 7388119478187627856
REAL_EVENTS = [
    {"event": "blind", "seat": 1, "amount": 1},
    {"event": "blind", "seat": 2, "amount": 2},
    {"event": "act", "seat": 3, "action": {"type": "fold"}},
    {"event": "act", "seat": 4, "action": {"type": "fold"}},
    {"event": "act", "seat": 5, "action": {"type": "fold"}},
    {"event": "act", "seat": 0, "action": {"type": "fold"}},
    {"event": "act", "seat": 1, "action": {"type": "call"}},
    {"event": "act", "seat": 2, "action": {"type": "check"}},
    {"event": "board", "street": "Flop", "cards": [2, 19, 4]},
    {"event": "act", "seat": 1, "action": {"type": "check"}},
    {"event": "act", "seat": 2, "action": {"type": "check"}},
    {"event": "board", "street": "Turn", "cards": [2, 19, 4, 6]},
    {"event": "act", "seat": 1, "action": {"type": "check"}},
    {"event": "act", "seat": 2, "action": {"type": "check"}},
    {"event": "board", "street": "River", "cards": [2, 19, 4, 6, 47]},
    {"event": "act", "seat": 1, "action": {"type": "check"}},
    {"event": "act", "seat": 2, "action": {"type": "check"}},
    {"event": "reveal", "seat": 1, "cards": [43, 12]},
    {"event": "reveal", "seat": 2, "cards": [22, 13]},
    {"event": "award", "amount": 4, "eligible": [1, 2], "winners": [1], "shares": [4]},
]
REAL_DECISIONS = [
    {"seat": 3, "proposed": {"Ok": {"type": "fold"}}, "applied": {"type": "fold"}, "error": None},
    {"seat": 4, "proposed": {"Ok": {"type": "fold"}}, "applied": {"type": "fold"}, "error": None},
    {"seat": 5, "proposed": {"Ok": {"type": "fold"}}, "applied": {"type": "fold"}, "error": None},
    {
        "seat": 0,
        "proposed": {"Err": "openrouter:Truncated"},
        "applied": {"type": "fold"},
        "error": "openrouter:Truncated",
    },
    {"seat": 1, "proposed": {"Ok": {"type": "call"}}, "applied": {"type": "call"}, "error": None},
    {"seat": 2, "proposed": {"Ok": {"type": "check"}}, "applied": {"type": "check"}, "error": None},
    {"seat": 1, "proposed": {"Ok": {"type": "check"}}, "applied": {"type": "check"}, "error": None},
    {"seat": 2, "proposed": {"Ok": {"type": "check"}}, "applied": {"type": "check"}, "error": None},
    {"seat": 1, "proposed": {"Ok": {"type": "check"}}, "applied": {"type": "check"}, "error": None},
    {"seat": 2, "proposed": {"Ok": {"type": "check"}}, "applied": {"type": "check"}, "error": None},
    {"seat": 1, "proposed": {"Ok": {"type": "check"}}, "applied": {"type": "check"}, "error": None},
    {"seat": 2, "proposed": {"Ok": {"type": "check"}}, "applied": {"type": "check"}, "error": None},
]


def real_record(decisions=None) -> dict:
    """The real hand as an evaluator record (optionally with other decisions)."""
    return {
        "version": 1,
        "rules": {"small_blind": 1, "big_blind": 2},
        "seed": REAL_SEED,
        "button": 0,
        "initial_stacks": [200] * 6,
        "decisions": REAL_DECISIONS if decisions is None else decisions,
        "events": REAL_EVENTS,
    }


def tokens(cards) -> list[str]:
    return [module.card_token(r, s) for r, s in cards]


def mk_stage2a(prompt: str, action: str, **extra) -> dict:
    """A minimal PokerBench-style train row."""
    row = {"prompt": prompt, "Action": action}
    row.update(extra)
    return row


def mk_decision(seed: int = 7, street: str = "Flop", action=None, **extra) -> dict:
    """A minimal flattened lab decision row."""
    row = {
        "seed": seed,
        "street": street,
        "hero_cards": ["9c", "9d"],
        "board": ["2c", "3d", "9h"],
        "pot": 40,
        "to_call": 0,
        "action": action if action is not None else {"type": "raise_to", "amount": 120},
        "hud": {"window": 20, "vpip": 0.45, "pfr": 0.18},
        "observations": ["villain called two raises light earlier."],
    }
    row.update(extra)
    return row


def mk_example(action: str, n: int) -> dict:
    """A hand-built policy.v1 example with a unique prompt hash."""
    return {
        "system": "s",
        "user": json.dumps({"i": n}),
        "assistant": "Some concise reasoning.\n" + json.dumps({"action": action, "amount": None}),
        "action": action,
        "amount": None,
        "meta": {"source": "x", "street": "flop", "prompt_sha256": f"{n:064x}"},
    }


def seat1_trace_views() -> list[dict]:
    """Seat 1's PlayerView array for the real hand (4 decisions + final view)."""
    decision_points = [
        # (events prefix length, street, board, pot, call amount)
        (6, "Preflop", [], 3, 1),
        (9, "Flop", [2, 19, 4], 4, None),
        (12, "Turn", [2, 19, 4, 6], 4, None),
        (15, "River", [2, 19, 4, 6, 47], 4, None),
    ]
    views = []
    for prefix, street, board, pot, call in decision_points:
        views.append(
            {
                "protocol": 1,
                "seat": 1,
                "button": 0,
                "street": street,
                "hole": [43, 12],
                "board": board,
                "pot": pot,
                "players": [],
                "history": REAL_EVENTS[:prefix],
                "legal": {"fold": True, "check": call is None, "call": call,
                          "min_raise_to": 4, "max_raise_to": 200, "short_all_in_to": None},
            }
        )
    views.append(
        {
            "protocol": 1,
            "seat": 1,
            "button": 0,
            "street": "River",
            "hole": [43, 12],
            "board": [2, 19, 4, 6, 47],
            "pot": 4,
            "players": [],
            "history": REAL_EVENTS,
            "legal": None,
        }
    )
    return views


# ---------------------------------------------------------------------------
# Deterministic card and hand facts
# ---------------------------------------------------------------------------


class CardFactTests(unittest.TestCase):
    def test_parse_card_forms(self):
        self.assertEqual(module.parse_card("Ah"), (14, 2))
        self.assertEqual(module.parse_card("Td"), (10, 1))
        self.assertEqual(module.parse_card("10d"), (10, 1))
        self.assertEqual(module.parse_card(0), (2, 0))  # lab int form: 2c
        self.assertEqual(module.parse_card(51), (14, 3))  # As
        self.assertIsNone(module.parse_card("zz"))
        self.assertIsNone(module.parse_card(52))
        self.assertIsNone(module.parse_card(None))
        self.assertEqual(module.card_token(14, 2), "Ah")
        self.assertEqual(module.card_token(2, 0), "2c")

    def test_hand_category(self):
        cases = [
            (["Ah", "Kd", "2c", "3d", "9h"], "high_card"),
            (["Ah", "Ad", "Kc", "9h", "2d"], "pair"),
            (["Ah", "Ad", "Kd", "Kc", "9h"], "two_pair"),
            (["Ah", "Ad", "Kd", "Kc", "Kh"], "full_house"),
            (["Ah", "Kh", "2h", "3h", "9h"], "flush"),
            (["Ah", "2d", "3c", "4h", "5s"], "straight"),
            (["5h", "4h", "3h", "2h", "Ah"], "straight_flush"),
            (["Ah", "Ad", "Ac", "As", "Kd"], "quads"),
        ]
        for cards, expected in cases:
            parsed = [module.parse_card(c) for c in cards]
            self.assertEqual(module.hand_category(parsed)["category"], expected)
        self.assertIsNone(module.hand_category([module.parse_card("Ah")]))
        six = [module.parse_card(c) for c in ["Ah", "Ad", "2c", "3d", "4d", "9s"]]
        self.assertEqual(module.hand_category(six)["category"], "pair")

    def test_hand_category_rejects_duplicate_cards(self):
        # A repeated token must not hallucinate a pair (fix 4).
        duplicated = [module.parse_card(c) for c in ["Ah", "Ah", "Kd", "2c", "3d"]]
        self.assertIsNone(module.hand_category(duplicated))

    def test_draw_facts_open_ended_and_gutshot(self):
        oesd = module.draw_facts(
            [module.parse_card(c) for c in ["5h", "6d"]],
            [module.parse_card(c) for c in ["7c", "8s", "Kd"]],
        )
        self.assertEqual(oesd["straight_draw"], "open_ended")
        gutshot = module.draw_facts(
            [module.parse_card(c) for c in ["5h", "6d"]],
            [module.parse_card(c) for c in ["7c", "9s", "Kd"]],
        )
        self.assertEqual(gutshot["straight_draw"], "gutshot")

    def test_draw_facts_flush_needs_hero_card(self):
        hole = [module.parse_card(c) for c in ["Ah", "Kh"]]
        # Ah Kh + 2h 3h = four hearts, with hero's hearts: a flush draw.
        flop_draw = module.draw_facts(hole, [module.parse_card(c) for c in ["2h", "3h", "9c"]])
        self.assertTrue(flop_draw["flush_draw"])
        turn_draw = module.draw_facts(hole, [module.parse_card(c) for c in ["2h", "9h", "7d", "Tc"]])
        self.assertTrue(turn_draw["flush_draw"])
        # Four hearts on the board with no hearts in hero's hole is not hero's draw.
        board_hearts = module.draw_facts(
            [module.parse_card(c) for c in ["Ac", "Kd"]],
            [module.parse_card(c) for c in ["2h", "5h", "9h", "Jh"]],
        )
        self.assertFalse(board_hearts["flush_draw"])
        flush_board = module.draw_facts(
            [module.parse_card(c) for c in ["Ac", "Ad"]],
            [module.parse_card(c) for c in ["2h", "5h", "9h"]],
        )
        self.assertFalse(flush_board["flush_draw"])
        self.assertFalse(flush_board["backdoor_flush"])

    def test_backdoor_flush_needs_hole_card(self):
        hole = [module.parse_card(c) for c in ["Ah", "Kh"]]
        # Three hearts in total, two of them hero's: a backdoor flush draw.
        backdoor = module.draw_facts(hole, [module.parse_card(c) for c in ["2h", "9c", "7d"]])
        self.assertTrue(backdoor["backdoor_flush"])
        self.assertFalse(backdoor["flush_draw"])
        board_only = module.draw_facts(
            [module.parse_card(c) for c in ["Ac", "Kd"]],
            [module.parse_card(c) for c in ["5c", "6d", "7h"]],
        )
        self.assertFalse(board_only["backdoor_flush"])

    def test_made_straight_is_not_a_draw(self):
        made = module.draw_facts(
            [module.parse_card(c) for c in ["5h", "6d"]],
            [module.parse_card(c) for c in ["7c", "8s", "9h"]],
        )
        self.assertEqual(made["straight_draw"], "none")
        broadway = module.draw_facts(
            [module.parse_card(c) for c in ["Tc", "Jd"]],
            [module.parse_card(c) for c in ["Qh", "Kc", "Ad"]],
        )
        self.assertEqual(broadway["straight_draw"], "none")

    def test_board_only_straight_draw_not_attributed_to_hero(self):
        board_only = module.draw_facts(
            [module.parse_card(c) for c in ["Ac", "Kd"]],
            [module.parse_card(c) for c in ["5c", "6d", "7h"]],
        )
        self.assertEqual(board_only["straight_draw"], "none")

    def test_double_completing_ranks_are_open_ended(self):
        # 6 and 8 on 7, 9, K: a 5 or a T completes, eight outs.
        eight_outs = module.draw_facts(
            [module.parse_card(c) for c in ["6c", "8d"]],
            [module.parse_card(c) for c in ["7h", "9s", "Kc"]],
        )
        self.assertEqual(eight_outs["straight_draw"], "open_ended")

    def test_river_has_no_draw_facts(self):
        river = module.draw_facts(
            [module.parse_card(c) for c in ["Ah", "Kh"]],
            [module.parse_card(c) for c in ["2h", "3h", "9c", "Qd", "4s"]],
        )
        self.assertFalse(river["flush_draw"])
        self.assertEqual(river["straight_draw"], "none")

    def test_board_and_pot_odds_facts(self):
        board = [module.parse_card(c) for c in ["2c", "3d", "9h"]]
        facts = module.board_facts(board)
        self.assertFalse(facts["board_paired"])
        self.assertEqual(facts["board_suit_max"], 1)
        self.assertEqual(facts["board_n"], 3)
        odds = module.pot_odds_facts(100, 50)
        self.assertAlmostEqual(odds["pot_odds"], 0.3333, places=4)
        self.assertAlmostEqual(odds["breakeven_equity_pct"], 33.33, places=2)
        check = module.pot_odds_facts(100, 0)
        self.assertIsNone(check["pot_odds"])
        self.assertEqual(check["breakeven_equity_pct"], 0.0)
        self.assertEqual(module.pot_odds_facts(None, 50), {})

    def test_draws_listed_in_available_and_cited(self):
        facts = module.build_deterministic_facts(
            [module.parse_card(c) for c in ["Ah", "Kh"]],
            [module.parse_card(c) for c in ["2h", "9h", "7d"]],
            pot=100,
            to_call=50,
        )
        self.assertIn("draws", facts["available"])
        self.assertNotIn("draws", facts)  # draw fields are top-level, not the key


# ---------------------------------------------------------------------------
# Fix 1: Stage 2B real poker-lab schema and deal reconstruction
# ---------------------------------------------------------------------------


class RealSchemaTests(unittest.TestCase):
    def test_reconstructed_holes_match_recorded_hands(self):
        holes = module.reconstruct_holes(REAL_SEED, 6, 0)
        self.assertEqual(tokens(holes[0]), ["8s", "9h"])  # PlayerView hole [45, 33]
        self.assertEqual(tokens(holes[1]), ["6s", "Ac"])  # Reveal [43, 12]
        self.assertEqual(tokens(holes[2]), ["Jd", "2d"])  # Reveal [22, 13]

    def test_real_event_schema_flattens_hero_decisions(self):
        rows = module.flatten_hand_record(real_record(), hero_seat=1)
        self.assertEqual([r["street"] for r in rows], ["preflop", "flop", "turn", "river"])
        self.assertEqual([len(r["board"]) for r in rows], [0, 3, 4, 5])
        self.assertEqual([r["pot"] for r in rows], [3, 4, 4, 4])
        self.assertEqual([r["to_call"] for r in rows], [1, 0, 0, 0])
        self.assertEqual([r["action"]["type"] for r in rows], ["call", "check", "check", "check"])
        for row in rows:
            self.assertEqual(row["hero_cards"], ["6s", "Ac"])  # never [] during Act replay
        self.assertEqual(rows[0]["hero_seat"], 1)

    def test_cumulative_board_replaces_instead_of_duplicating(self):
        rows = module.flatten_hand_record(real_record(), hero_seat=1)
        self.assertEqual(rows[2]["board"], ["4c", "8d", "6c", "8c"])
        self.assertEqual(rows[3]["board"], ["4c", "8d", "6c", "8c", "Ts"])
        self.assertEqual(len(set(rows[3]["board"])), 5)

    def test_fallback_decision_with_error_is_not_trained(self):
        # Seat 0 folded only because its model reply was truncated (error set).
        self.assertEqual(module.flatten_hand_record(real_record(), hero_seat=0), [])
        clean = [dict(d, error=None) for d in REAL_DECISIONS]
        rows = module.flatten_hand_record(real_record(clean), hero_seat=0)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["action"], {"type": "fold"})

    def test_incremental_single_card_board_appends(self):
        record = {
            "seed": 123,
            "events": [
                {"event": "reveal", "seat": 0, "cards": ["Ah", "Ad"]},
                {"event": "board", "street": "Flop", "cards": ["2c", "3d", "9h"]},
                {"event": "act", "seat": 0, "action": {"type": "check"}},
                {"event": "board", "street": "Turn", "cards": ["Ks"]},
                {"event": "act", "seat": 0, "action": {"type": "check"}},
            ],
        }
        rows = module.flatten_hand_record(record, hero_seat=0)
        self.assertEqual([len(r["board"]) for r in rows], [3, 4])

    def test_call_capped_by_remaining_stack(self):
        record = {
            "seed": 77,
            "button": 0,
            "initial_stacks": [100, 100, 30],
            "events": [
                {"event": "blind", "seat": 1, "amount": 1},
                {"event": "blind", "seat": 2, "amount": 2},
                {"event": "act", "seat": 0, "action": {"type": "raise_to", "amount": 60}},
                {"event": "act", "seat": 1, "action": {"type": "fold"}},
                {"event": "act", "seat": 2, "action": {"type": "call"}},
            ],
        }
        rows = module.flatten_hand_record(record, hero_seat=2)
        self.assertEqual(rows[0]["to_call"], 28)  # 58 owed, only 28 chips left behind

    def test_hero_seat_resolution(self):
        record = real_record()
        self.assertEqual(module.resolve_hero_seat({}), 0)
        self.assertEqual(module.resolve_hero_seat({"model_seat": 3}), 3)
        self.assertEqual(module.resolve_hero_seat({"model_seat": 3}, 5), 5)
        self.assertEqual(module.resolve_hero_seat({}), 0)
        # Seat 0's only decision is a truncated-reply fallback: never trained on.
        self.assertEqual(module.flatten_hand_record(record), [])
        self.assertEqual(len(module.flatten_hand_record(record, hero_seat=1)), 4)
        record["model_seat"] = 1
        self.assertEqual(len(module.flatten_hand_record(record)), 4)

    def test_trace_views_pair_with_evaluator_seed(self):
        rows = module.flatten_trace_views(
            seat1_trace_views(), seed=REAL_SEED, decisions=REAL_DECISIONS
        )
        self.assertEqual([r["street"] for r in rows], ["preflop", "flop", "turn", "river"])
        self.assertEqual(rows[0]["to_call"], 1)
        self.assertEqual(rows[0]["hero_cards"], [43, 12])
        example, reason = module.convert_stage2b_row(rows[0])
        self.assertIsNone(reason)
        self.assertEqual(example["action"], "call")
        self.assertIsNone(example["amount"])

    def test_trace_views_respect_fallback_errors(self):
        decisions = [dict(d) for d in REAL_DECISIONS]
        decisions[4]["error"] = "openrouter:Truncated"  # seat 1's preflop call
        rows = module.flatten_trace_views(seat1_trace_views(), seed=REAL_SEED, decisions=decisions)
        self.assertEqual([r["street"] for r in rows], ["flop", "turn", "river"])

    def test_trace_without_seed_is_rejected_by_converter(self):
        rows = module.flatten_trace_views(seat1_trace_views(), seed=None)
        example, reason = module.convert_stage2b_row(rows[1])
        self.assertIsNone(example)
        self.assertIn("missing or invalid seed", reason)

    def test_trace_view_count_mismatch_fails_loudly(self):
        views = seat1_trace_views()
        del views[1]
        with self.assertRaises(ValueError):
            module.flatten_trace_views(views, seed=REAL_SEED)

    def test_hero_without_known_hole_is_rejected(self):
        example, reason = module.convert_stage2b_row(mk_decision(hero_cards=[]))
        self.assertIsNone(example)
        self.assertEqual(reason, "hero hole cards unknown")

    def test_legacy_externally_tagged_events_still_replay(self):
        record = {
            "version": 1,
            "seed": 123,
            "button": 0,
            "events": [
                {"Reveal": {"seat": 0, "cards": [51, 25]}},  # As Ad (int form)
                {"Blind": {"seat": 1, "amount": 10}},
                {"Blind": {"seat": 2, "amount": 20}},
                {"Act": {"seat": 0, "action": {"type": "raise_to", "amount": 60}}},
                {"Act": {"seat": 1, "action": {"type": "fold"}}},
                {"Board": {"street": "Flop", "cards": ["2c", "3d", "9h"]}},
                {"Act": {"seat": 0, "action": {"type": "call"}}},
                {"Board": {"street": "Turn", "cards": ["Ks"]}},
                {"Act": {"seat": 0, "action": {"type": "check"}}},
            ],
        }
        rows = module.flatten_hand_record(record)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["pot"], 30)
        self.assertEqual(rows[0]["to_call"], 20)
        self.assertEqual(rows[0]["hero_cards"], ["As", "Ad"])
        self.assertEqual(len(rows[2]["board"]), 4)


# ---------------------------------------------------------------------------
# Fix 2: strict policy.v1 action schema and chat messages
# ---------------------------------------------------------------------------


class ActionSchemaTests(unittest.TestCase):
    def test_action_schema(self):
        module.validate_action_dict("fold", None)
        module.validate_action_dict("check", None)
        module.validate_action_dict("call", None)
        module.validate_action_dict("raise_to", 100)
        module.validate_action_dict("raise_to", 0)
        with self.assertRaises(ValueError):
            module.validate_action_dict("fold", 10)
        with self.assertRaises(ValueError):
            module.validate_action_dict("check", 0)
        with self.assertRaises(ValueError):
            module.validate_action_dict("call", 120)  # poker-lab requires null
        with self.assertRaises(ValueError):
            module.validate_action_dict("raise_to", None)
        with self.assertRaises(ValueError):
            module.validate_action_dict("raise_to", -5)
        with self.assertRaises(ValueError):
            module.validate_action_dict("raise_to", True)
        with self.assertRaises(ValueError):
            module.validate_action_dict("all_in", 100)
        with self.assertRaises(ValueError):
            module.validate_action_dict("bet", 75)

    def test_call_with_source_amount_maps_to_null(self):
        self.assertEqual(module.map_action_to_policy(module.PokerAction("call", 100.0)), ("call", None))
        self.assertEqual(module.map_action_to_policy(module.PokerAction("check", None)), ("check", None))
        self.assertEqual(module.map_action_to_policy(module.PokerAction("bet", 75.0)), ("raise_to", 75))

    def test_non_integer_raise_is_not_rounded(self):
        self.assertIsNone(module.map_action_to_policy(module.PokerAction("raise", 2.5)))
        self.assertIsNone(module.map_action_to_policy(module.PokerAction("raise", None)))

    def test_system_prompt_states_null_rule(self):
        self.assertIn("amount must be null for fold, check and call", module.SYSTEM_PROMPT)

    def test_messages_chat_schema_on_every_example(self):
        example, reason = module.convert_stage2a_row(
            mk_stage2a("Flop. Hero holds Ah Kd and the board is 2c 3d 9h. Pot 100, to call 50.", "Bet 75")
        )
        self.assertIsNone(reason)
        roles = [m["role"] for m in example["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant"])
        self.assertEqual(example["messages"][1]["content"], example["user"])
        self.assertEqual(example["messages"][2]["content"], example["assistant"])
        self.assertEqual(example["messages"][0]["content"], module.SYSTEM_PROMPT)

    def test_consistency_verification(self):
        good = module.build_policy_v1_example(
            {"street": "flop"}, {"pot_odds": 0.33}, "calling needs equity.", "raise_to", 50
        )
        self.assertTrue(module.verify_example_consistency(good["assistant"], "raise_to", 50))
        self.assertFalse(module.verify_example_consistency(good["assistant"], "fold", None))
        self.assertFalse(module.verify_example_consistency(good["assistant"], "raise_to", 51))
        self.assertFalse(module.verify_example_consistency("I like this spot.", "fold", None))
        self.assertTrue(
            module.verify_example_consistency('{"action":"raise_to","amount":50}', "raise_to", 50)
        )
        call = module.build_policy_v1_example({"street": "flop"}, {}, "cheap.", "call", None)
        self.assertTrue(module.verify_example_consistency(call["assistant"], "call", None))


# ---------------------------------------------------------------------------
# Stage 2A conversion
# ---------------------------------------------------------------------------


class Stage2ATests(unittest.TestCase):
    FLOP_PROMPT = "Flop. Hero holds Ah Kd and the board is 2c 3d 9h. Pot 100, to call 50."

    def test_convert_basic_bet(self):
        example, reason = module.convert_stage2a_row(mk_stage2a(self.FLOP_PROMPT, "Bet 75"))
        self.assertIsNone(reason)
        self.assertEqual(example["action"], "raise_to")
        self.assertEqual(example["amount"], 75)
        self.assertEqual(example["meta"]["source"], "pokerbench_train")
        self.assertEqual(example["meta"]["street"], "flop")
        payload = json.loads(example["user"])
        self.assertEqual(payload["schema"], "policy.v1")
        self.assertEqual(payload["game_state"]["hero_cards"], ["Ah", "Kd"])
        self.assertEqual(payload["game_state"]["board"], ["2c", "3d", "9h"])
        facts = payload["facts"]
        self.assertEqual(facts["hand_category"], "high_card")
        self.assertAlmostEqual(facts["pot_odds"], 0.3333, places=4)
        self.assertIn("draws", facts["available"])
        self.assertIn("pot_odds", facts["available"])
        self.assertTrue(module.verify_example_consistency(example["assistant"], "raise_to", 75))

    def test_convert_preflop_fold(self):
        example, reason = module.convert_stage2a_row(
            mk_stage2a("Preflop. Hero holds Ah Kd on the button.", "Fold")
        )
        self.assertIsNone(reason)
        self.assertEqual(example["action"], "fold")
        self.assertIsNone(example["amount"])
        self.assertEqual(example["meta"]["street"], "preflop")

    def test_mixed_label_uses_primary(self):
        example, _ = module.convert_stage2a_row(mk_stage2a(self.FLOP_PROMPT, "Check 60%, Call 40%"))
        self.assertEqual(example["action"], "check")
        self.assertIsNone(example["amount"])

    def test_mixed_bet_frequency_is_not_a_size(self):
        example, reason = module.convert_stage2a_row(mk_stage2a(self.FLOP_PROMPT, "Bet 60% / Call 40%"))
        self.assertIsNone(example)
        self.assertIn("mixed", reason)

    def test_unknown_action_skipped(self):
        example, reason = module.convert_stage2a_row(mk_stage2a(self.FLOP_PROMPT, "Ship it"))
        self.assertIsNone(example)
        self.assertIn("unusable", reason)

    def test_unsized_raise_skipped(self):
        example, reason = module.convert_stage2a_row(mk_stage2a(self.FLOP_PROMPT, "Raise"))
        self.assertIsNone(example)
        self.assertIn("unusable", reason)

    def test_call_row_emits_null_amount(self):
        example, reason = module.convert_stage2a_row(mk_stage2a(self.FLOP_PROMPT, "Call 50"))
        self.assertIsNone(reason)
        self.assertEqual(example["action"], "call")
        self.assertIsNone(example["amount"])

    def test_spot_text_preserved_in_user_payload(self):
        prompt = (
            "Flop. Hero holds Ah Kd on the button, 100bb deep, UTG bet 33 pot.\n"
            "Board 2c 3d 9h. Pot 100, to call 50."
        )
        example, reason = module.convert_stage2a_row(mk_stage2a(prompt, "Call 50"))
        self.assertIsNone(reason)
        spot = json.loads(example["user"])["game_state"]["spot"]
        self.assertIn("on the button", spot)
        self.assertIn("100bb deep", spot)
        self.assertIn("UTG bet 33 pot", spot)
        self.assertNotIn("\n", spot)

    def test_card_forms_and_section_cues(self):
        hole, board = module.split_cards_from_text(
            "Flop: As Kh 7d. Pot 100. You hold Ah Kd."
        )
        self.assertEqual(tokens(hole), ["Ah", "Kd"])
        self.assertEqual(tokens(board), ["As", "Kh", "7d"])

    def test_english_card_names_parsed(self):
        hole, board = module.split_cards_from_text(
            "Flop: Ace of Spades, King of Hearts, Seven of Diamonds. Pot 100. "
            "You hold Ten of Hearts and Ace of Hearts."
        )
        self.assertEqual(tokens(hole), ["Th", "Ah"])
        self.assertEqual(tokens(board), ["As", "Kh", "7d"])

    def test_repeated_card_tokens_deduplicated(self):
        hole, board = module.split_cards_from_text("Hero holds Ah Kd on 2c 3d 9h Kd.")
        self.assertEqual(tokens(hole), ["Ah", "Kd"])
        self.assertEqual(tokens(board), ["2c", "3d", "9h"])

    def test_hole_and_board_never_overlap(self):
        hole, board = module.split_cards_from_text("Flop: Ah 2c 3d 9h. You hold Ah Kd.")
        self.assertFalse(set(hole) & set(board))
        example, reason = module.convert_stage2a_row(
            mk_stage2a("Flop: Ah 2c 3d 9h. You hold Ah Kd. Pot 10, to call 5.", "Call 5")
        )
        self.assertIsNone(example)
        self.assertEqual(reason, "hero hole cards not parsed")

    def test_board_size_must_match_street(self):
        example, reason = module.convert_stage2a_row(
            mk_stage2a("Turn spot. Hero holds Ah Kd on 2c 3d 9h. Pot 10, to call 5.", "Call 5")
        )
        self.assertIsNone(example)
        self.assertIn("does not match street turn", reason)

    def test_relative_percent_sizing_resolves_when_integral(self):
        example, reason = module.convert_stage2a_row(
            mk_stage2a("Flop. Hero holds Ah Kd on 2c 3d 9h. Pot 100, to call 0.", "Bet 75%")
        )
        self.assertIsNone(reason)
        self.assertEqual(example["amount"], 75)

    def test_relative_percent_sizing_skipped_when_not_integral(self):
        example, reason = module.convert_stage2a_row(
            mk_stage2a("Flop. Hero holds Ah Kd on 2c 3d 9h. Pot 150, to call 0.", "Bet 75%")
        )
        self.assertIsNone(example)
        self.assertIn("non-integer", reason)

    def test_relative_multiple_sizing_uses_amount_to_call(self):
        example, reason = module.convert_stage2a_row(
            mk_stage2a("Flop. Hero holds Ah Kd on 2c 3d 9h. Pot 100, to call 50.", "Raise 2.5x")
        )
        self.assertIsNone(reason)
        self.assertEqual(example["action"], "raise_to")
        self.assertEqual(example["amount"], 125)

    def test_relative_multiple_skipped_without_amount_to_call(self):
        example, reason = module.convert_stage2a_row(
            mk_stage2a("Flop. Hero holds Ah Kd on 2c 3d 9h. Pot 100, to call 33.", "Raise 2.5x")
        )
        self.assertIsNone(example)
        self.assertIn("non-integer", reason)
        example, reason = module.convert_stage2a_row(
            mk_stage2a("Flop. Hero holds Ah Kd on 2c 3d 9h. Pot 100.", "Raise 2.5x")
        )
        self.assertIsNone(example)
        self.assertIn("amount to call", reason)

    def test_relative_percent_without_pot_is_skipped(self):
        example, reason = module.convert_stage2a_row(
            mk_stage2a("Flop. Hero holds Ah Kd on 2c 3d 9h.", "Bet 75%")
        )
        self.assertIsNone(example)
        self.assertIn("pot", reason)

    def test_draw_facts_are_cited_in_cot(self):
        # Draw facts were previously computed but never cited (dead branch).
        flop, reason = module.convert_stage2a_row(
            mk_stage2a("Flop. Hero holds Ah Kh on 2h 9c 7d. Pot 100, to call 50.", "Call 50")
        )
        self.assertIsNone(reason)
        self.assertIn("Draws: flush_draw=False, straight_draw=none, backdoor_flush=True.", flop["assistant"])
        turn, reason = module.convert_stage2a_row(
            mk_stage2a("Turn. Hero holds Ah Kh on 2h 9h 7d Tc. Pot 100, to call 50.", "Call 50")
        )
        self.assertIsNone(reason)
        self.assertIn("flush_draw=True", turn["assistant"])

    def test_draws_cited_in_exploitative_cot(self):
        row = mk_decision(
            street="Turn",
            hero_cards=["Ah", "Kh"],
            board=["2h", "9h", "7d", "Tc"],
            action={"type": "call"},
            to_call=50,
            pot=100,
        )
        example, reason = module.convert_stage2b_row(row)
        self.assertIsNone(reason)
        self.assertIn("flush_draw=True", example["assistant"])


# ---------------------------------------------------------------------------
# Stage 2B conversion
# ---------------------------------------------------------------------------


class Stage2BTests(unittest.TestCase):
    def test_decision_row_conversion(self):
        example, reason = module.convert_stage2b_row(mk_decision())
        self.assertIsNone(reason)
        self.assertEqual(example["action"], "raise_to")
        self.assertEqual(example["amount"], 120)
        self.assertEqual(example["meta"]["seed"], 7)
        self.assertEqual(example["meta"]["street"], "flop")
        self.assertEqual(example["meta"]["source"], "rust_lab")
        payload = json.loads(example["user"])
        self.assertEqual(payload["hud"], {"window": 20, "vpip": 0.45, "pfr": 0.18})
        self.assertEqual(len(payload["observations"]), 1)
        self.assertEqual(payload["facts"]["hand_category"], "trips")
        self.assertTrue(module.verify_example_consistency(example["assistant"], "raise_to", 120))

    def test_hud_and_observations_sanitized(self):
        row = mk_decision(
            hud={"window": 20, "vpip": 0.45, "junk": "x", "pfr": "bad"},
            observations=["x" * 500, 42, "   ", "ok note"],
        )
        example, _ = module.convert_stage2b_row(row)
        payload = json.loads(example["user"])
        self.assertEqual(payload["hud"], {"window": 20, "vpip": 0.45})
        obs = payload["observations"]
        self.assertEqual(len(obs), 2)
        self.assertEqual(len(obs[0]), module.MAX_OBSERVATION_CHARS)
        self.assertEqual(obs[1], "ok note")

    def test_real_hand_decision_converts(self):
        rows = module.flatten_hand_record(real_record(), hero_seat=1)
        example, reason = module.convert_stage2b_row(rows[0])
        self.assertIsNone(reason)
        self.assertEqual(example["action"], "call")
        self.assertEqual(json.loads(example["user"])["game_state"]["hero_cards"], ["6s", "Ac"])

    def test_lab_call_without_amount(self):
        example, reason = module.convert_stage2b_row(mk_decision(action={"type": "call"}))
        self.assertIsNone(reason)
        self.assertEqual(example["action"], "call")
        self.assertIsNone(example["amount"])

    def test_lab_call_with_amount_is_normalized_to_null(self):
        example, reason = module.convert_stage2b_row(
            mk_decision(action={"type": "call", "amount": 40})
        )
        self.assertIsNone(reason)
        self.assertIsNone(example["amount"])

    def test_default_seed_blocklist(self):
        blocklist = module.DEFAULT_SEED_BLOCKLIST
        for seed in (41, 55, 80, 901):
            self.assertIn(seed, blocklist)
        for seed in (40, 81, 100, 7):
            self.assertNotIn(seed, blocklist)

    def test_seed_blocklist_rejection(self):
        blocked, reason = module.convert_stage2b_row(mk_decision(seed=42))
        self.assertIsNone(blocked)
        self.assertIn("blocklisted", reason)
        blocked, reason = module.convert_stage2b_row(mk_decision(seed=901))
        self.assertIsNone(blocked)
        self.assertIn("blocklisted", reason)
        blocked, reason = module.convert_stage2b_row(mk_decision(seed=None))
        self.assertIsNone(blocked)
        self.assertIn("missing or invalid seed", reason)
        blocked, reason = module.convert_stage2b_row(mk_decision(seed=7), extra_blocklist=[7])
        self.assertIsNone(blocked)
        self.assertIn("blocklisted", reason)
        kept, reason = module.convert_stage2b_row(mk_decision(seed=100))
        self.assertIsNotNone(kept)
        self.assertIsNone(reason)

    def test_seed_blocklist_guards_real_hand_records(self):
        record = real_record()
        record["seed"] = 42
        self.assertEqual(module.flatten_hand_record(record, hero_seat=1)[0]["seed"], 42)
        example, reason = module.convert_stage2b_row(
            module.flatten_hand_record(record, hero_seat=1)[0]
        )
        self.assertIsNone(example)
        self.assertIn("blocklisted", reason)

    def test_per_seat_hud_list_excludes_hero(self):
        seats = [
            {"seat": 0, "vpip": 0.9, "dealt": 40},
            {"seat": 1, "vpip": 0.22, "pfr": 0.18, "dealt": 40},
            {"seat": 2, "vpip": 0.31, "postflop_bets_raises": 5},
        ]
        clean = module.standardize_hud(seats, hero_seat=0)
        self.assertEqual(set(clean), {"seat_1", "seat_2"})
        self.assertEqual(clean["seat_1"], {"vpip": 0.22, "pfr": 0.18, "dealt": 40})
        self.assertEqual(clean["seat_2"]["postflop_bets_raises"], 5)

    def test_per_seat_hud_dict_keys(self):
        hud = {"seat_2": {"vpip": 0.31}, "Seat 4": {"vpip": 0.5}, "junk": {"vpip": 1}}
        clean = module.standardize_hud(hud, hero_seat=None)
        self.assertEqual(clean, {"seat_2": {"vpip": 0.31}, "seat_4": {"vpip": 0.5}})

    def test_flat_hud_keeps_tracker_counts(self):
        clean = module.standardize_hud(
            {"dealt": 40, "folded_to_river_bets": 3, "faced_river_bets": 4, "noise": 9}
        )
        self.assertEqual(clean, {"dealt": 40, "folded_to_river_bets": 3, "faced_river_bets": 4})

    def test_private_notebook_newline_string_split_into_lines(self):
        notes = module.sanitize_observations("Seat 1: called light twice\nSeat 2: folds to raises\n\n")
        self.assertEqual(notes, ["Seat 1: called light twice", "Seat 2: folds to raises"])

    def test_oracle_cheat_sheet_rejected(self):
        oracle = (
            "Opponent profiles supplied by the experimenter (accurate descriptions of fixed policies):\n"
            "Seat 1: Calling station. Never bets or raises."
        )
        self.assertEqual(module.sanitize_observations(oracle), [])
        row = mk_decision(observations=None, private_notebook=oracle)
        example, reason = module.convert_stage2b_row(row)
        self.assertIsNone(reason)
        self.assertNotIn("observations", json.loads(example["user"]))


# ---------------------------------------------------------------------------
# Validators: imbalance, leakage, dedupe
# ---------------------------------------------------------------------------


class ValidatorTests(unittest.TestCase):
    def test_class_imbalance_guard(self):
        examples = [mk_example("raise_to", i) for i in range(11)]
        examples += [mk_example("fold", 100 + i) for i in range(9)]
        module.validate_class_imbalance(examples, 0.55)  # 11/20 == 55% is allowed
        examples.append(mk_example("raise_to", 200))
        with self.assertRaises(ValueError):
            module.validate_class_imbalance(examples, 0.55)
        with self.assertRaises(ValueError):
            module.validate_class_imbalance([], 0.55)
        with self.assertRaises(ValueError):
            module.validate_class_imbalance(examples, 1.5)

    def test_prompt_leakage_guard_plain_prompts(self):
        leak_prompt = "Flop leak check. Hero holds Ah Kd on 2c 3d 9h. Pot 10, to call 5."
        other_prompt = "Turn spot. Hero holds Qs Qc on 2c 3d 9h Kd. Pot 20, to call 10."
        with tempfile.TemporaryDirectory() as tmp:
            held_out = Path(tmp) / "dev.jsonl"
            held_out.write_text(
                json.dumps({"prompt": leak_prompt, "Action": "Fold"}) + "\n", encoding="utf-8"
            )
            hashes = module.collect_exclude_hashes([held_out])
            self.assertEqual(len(hashes), 1)
            rows = [mk_stage2a(leak_prompt, "Fold"), mk_stage2a(other_prompt, "Call 10")]
            with self.assertRaises(ValueError):
                module.build_dataset("stage2a", rows, exclude_hashes=hashes)
            hash_file = Path(tmp) / "hashes.txt"
            hash_file.write_text(module.prompt_hash(leak_prompt) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                module.build_dataset(
                    "stage2a", rows, exclude_hashes=module.collect_exclude_hashes([hash_file])
                )
            rows_ok = [mk_stage2a(other_prompt, "Call 10"), mk_stage2a(other_prompt + " deep", "Fold")]
            examples, _ = module.build_dataset("stage2a", rows_ok, exclude_hashes=hashes)
            self.assertEqual(len(examples), 2)

    def test_prompt_leakage_from_messages_rows(self):
        leak_prompt = "Flop chat leak. Hero holds Ah Kd on 2c 3d 9h. Pot 10, to call 5."
        with tempfile.TemporaryDirectory() as tmp:
            held_out = Path(tmp) / "exam.jsonl"
            held_out.write_text(
                json.dumps(
                    {
                        "messages": [
                            {"role": "system", "content": "sys"},
                            {"role": "user", "content": leak_prompt},
                            {"role": "assistant", "content": "Fold"},
                        ]
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            hashes = module.collect_exclude_hashes([held_out])
            rows = [mk_stage2a(leak_prompt, "Call 5")]
            with self.assertRaises(ValueError) as ctx:
                module.build_dataset(
                    "stage2a", rows, max_class_share=1.0, exclude_hashes=hashes
                )
            self.assertIn("leakage", str(ctx.exception))

    def test_prompt_leakage_from_policy_v1_files(self):
        train_row = mk_stage2a("Flop policy leak. Hero holds Ah Kd on 2c 3d 9h. Pot 10, to call 5.", "Call 5")
        example, _ = module.convert_stage2a_row(train_row)
        with tempfile.TemporaryDirectory() as tmp:
            held_out = Path(tmp) / "dev_policy.jsonl"
            held_out.write_text(json.dumps(example) + "\n", encoding="utf-8")
            hashes = module.collect_exclude_hashes([held_out])
            self.assertIn(example["meta"]["prompt_sha256"], hashes)
            self.assertIn(module.prompt_hash(example["user"]), hashes)
            with self.assertRaises(ValueError) as ctx:
                module.build_dataset(
                    "stage2a", [train_row], max_class_share=1.0, exclude_hashes=hashes
                )
            self.assertIn("leakage", str(ctx.exception))

    def test_prompt_leakage_from_lab_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            held_out = Path(tmp) / "locked_exam.jsonl"
            held_out.write_text(json.dumps(real_record()) + "\n", encoding="utf-8")
            hashes = module.collect_exclude_hashes([held_out])
            train_rows = module.flatten_hand_record(real_record(), hero_seat=1)
            with self.assertRaises(ValueError) as ctx:
                module.build_dataset(
                    "stage2b", train_rows, max_class_share=1.0, exclude_hashes=hashes
                )
            self.assertIn("leakage", str(ctx.exception))
            # A different seed is a different spot and passes the guard.
            other = real_record()
            other["seed"] = 99
            clean_rows = module.flatten_hand_record(other, hero_seat=1)
            examples, _ = module.build_dataset("stage2b", clean_rows, exclude_hashes=hashes, max_class_share=1.0)
            self.assertEqual(len(examples), 4)

    def test_user_payload_hash_checked_in_validator(self):
        example = mk_example("raise_to", 1)
        example["user"] = "payload held out"
        example["meta"]["prompt_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            module.validate_prompt_leakage([example], {module.prompt_hash("payload held out")})

    def test_internal_duplicates_dropped(self):
        fold_row = mk_stage2a("Flop dup check A. Hero holds Ah Kd on 2c 3d 9h Kd.", "Fold")
        call_row = mk_stage2a("Turn dup check B. Hero holds Qs Qc on 2c 3d 9h Kd.", "Call 120")
        examples, stats = module.build_dataset("stage2a", [fold_row, dict(fold_row), call_row])
        self.assertEqual(len(examples), 2)
        self.assertEqual(stats["rejected"]["duplicates"], 1)


class SeedSpecTests(unittest.TestCase):
    def test_parse_seed_spec(self):
        seeds = module.parse_seed_spec("41-80, 901")
        self.assertEqual(seeds, set(range(41, 81)) | {901})
        self.assertEqual(module.parse_seed_spec("7"), {7})
        with self.assertRaises(ValueError):
            module.parse_seed_spec("80-41")
        with self.assertRaises(ValueError):
            module.parse_seed_spec("abc")

    def test_seed_blocklist_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            sealed = Path(tmp) / "sealed.txt"
            sealed.write_text("# sealed eval seeds\n2251000-2251003\n901\n", encoding="utf-8")
            self.assertEqual(
                module.load_seed_blocklist_file(sealed),
                {2251000, 2251001, 2251002, 2251003, 901},
            )


class IterRecordsTests(unittest.TestCase):
    def test_jsonl_and_gzip(self):
        with tempfile.TemporaryDirectory() as tmp:
            plain = Path(tmp) / "run.jsonl"
            rows = [mk_decision(seed=s) for s in (7, 8)]
            plain.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            self.assertEqual(list(module.iter_records(plain)), rows)
            gz = Path(tmp) / "run.jsonl.gz"
            gz.write_bytes(gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode()))
            self.assertEqual(list(module.iter_records(gz)), rows)
            session = Path(tmp) / "session.json"
            session.write_text(json.dumps({"hands": rows}), encoding="utf-8")
            self.assertEqual(list(module.iter_records(session)), rows)

    def test_single_trace_line_is_one_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "seat-1.jsonl"
            trace.write_text(json.dumps(seat1_trace_views()) + "\n", encoding="utf-8")
            records = list(module.iter_records(trace))
            self.assertEqual(len(records), 1)
            self.assertEqual(len(records[0]), 5)

    def test_expand_stage2b_rows(self):
        record = {
            "seed": 5,
            "events": [
                {"event": "reveal", "seat": 0, "cards": ["Ah", "Ad"]},
                {"event": "act", "seat": 0, "action": {"type": "check"}},
            ],
        }
        flattened = list(module.expand_stage2b_rows([record, mk_decision(seed=6)]))
        self.assertEqual(len(flattened), 2)
        self.assertEqual(flattened[0]["seed"], 5)
        self.assertEqual(flattened[1]["seed"], 6)


class EndToEndTests(unittest.TestCase):
    def test_run_build_stage2a_with_leak_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rows = [
                mk_stage2a("Flop one. Hero holds Ah Kd on 2c 3d 9h. Pot 100, to call 50.", "Bet 75"),
                mk_stage2a("Turn two. Hero holds Qs Qc on 2c 3d 9h Kd. Pot 200, to call 100.", "Call 100"),
            ]
            train = tmp_path / "train.jsonl"
            train.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            held_out = tmp_path / "exam.jsonl"
            held_out.write_text(
                json.dumps({"prompt": "River exam. Hero holds 2h 2d on 2c 3d 9h Kd 5s. Pot 50, to call 0.", "Action": "Check"})
                + "\n",
                encoding="utf-8",
            )
            out = tmp_path / "sft_2a.jsonl"
            stats = module.run_build(
                "stage2a", train, out, tmp_path / "manifest.json", exclude_prompts=[held_out]
            )
            self.assertEqual(stats["total"], 2)
            self.assertEqual(stats["by_source"], {"pokerbench_train": 2})
            lines = out.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)
            for line in lines:
                example = json.loads(line)
                self.assertIn(example["action"], module.ACTION_CLASSES)
                self.assertEqual(len(example["messages"]), 3)
            manifest = json.loads((tmp_path / "manifest.json").read_text())
            self.assertEqual(manifest["sha256"], module.sha256_file(out))
            self.assertEqual(stats["by_action"]["raise_to"], 1)
            self.assertEqual(stats["by_action"]["call"], 1)

    def test_run_build_stage2b_gz_with_sealed_blocklist(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rows = [
                mk_decision(seed=7, action={"type": "raise_to", "amount": 120}),
                mk_decision(seed=8, street="Turn", board=["2c", "3d", "9h", "Ks"], action={"type": "check"}),
                mk_decision(seed=42, action={"type": "fold"}),  # reserved seed
                mk_decision(seed=100, street="Preflop", board=[], action={"type": "call"}),
            ]
            gz = tmp_path / "lab.jsonl.gz"
            gz.write_bytes(gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode()))
            sealed = tmp_path / "sealed.txt"
            sealed.write_text("101\n", encoding="utf-8")
            out = tmp_path / "sft_2b.jsonl"
            stats = module.run_build(
                "stage2b",
                gz,
                out,
                tmp_path / "manifest.json",
                extra_seed_blocklist=module.load_seed_blocklist_file(sealed),
            )
            self.assertEqual(stats["total"], 3)
            self.assertEqual(stats["by_source"], {"rust_lab": 3})
            self.assertEqual(stats["by_action"], {"raise_to": 1, "check": 1, "call": 1})
            self.assertEqual(stats["rejected"]["seed 42 is blocklisted (reserved for evaluation)"], 1)
            manifest = json.loads((tmp_path / "manifest.json").read_text())
            self.assertEqual(manifest["sha256"], module.sha256_file(out))
            self.assertEqual(json.loads((tmp_path / "sft_2b.jsonl.stats.json").read_text())["total"], 3)

    def test_run_build_stage2b_from_real_trace_and_evaluator(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            trace = tmp_path / "seat-1.jsonl"
            trace.write_text(json.dumps(seat1_trace_views()) + "\n", encoding="utf-8")
            evaluator = tmp_path / "evaluator.jsonl"
            evaluator.write_text(json.dumps(real_record()) + "\n", encoding="utf-8")
            out = tmp_path / "sft_2b.jsonl"
            # Four decisions (1 call, 3 checks) trip the 0.55 guard by design;
            # this test checks pairing, not balance.
            stats = module.run_build(
                "stage2b",
                trace,
                out,
                tmp_path / "manifest.json",
                max_class_share=1.0,
                seed_source=evaluator,
            )
            self.assertEqual(stats["total"], 4)
            self.assertEqual(stats["by_street"], {"preflop": 1, "flop": 1, "turn": 1, "river": 1})

    def test_run_build_stage2b_trace_without_evaluator_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            trace = tmp_path / "seat-1.jsonl"
            trace.write_text(json.dumps(seat1_trace_views()) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                module.run_build(
                    "stage2b", trace, tmp_path / "out.jsonl", tmp_path / "m.json", max_class_share=1.0
                )

    def test_class_imbalance_rejects_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rows = [
                mk_stage2a(f"Flop spot {i}. Hero holds Ah Kd on 2c 3d 9h. Pot 10, to call 5.", "Bet 75")
                for i in range(4)
            ]
            train = tmp_path / "train.jsonl"
            train.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            out = tmp_path / "sft.jsonl"
            with self.assertRaises(ValueError):
                module.run_build("stage2a", train, out, tmp_path / "manifest.json")
            self.assertFalse(out.exists())  # nothing written on a failed build

    def test_main_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rows = [
                mk_decision(seed=7, action={"type": "raise_to", "amount": 120}),
                mk_decision(seed=8, action={"type": "check"}),
                mk_decision(seed=9, action={"type": "fold"}),
            ]
            gz = tmp_path / "lab.jsonl.gz"
            gz.write_bytes(gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode()))
            out = tmp_path / "sft_2b.jsonl"
            code = module.main(
                [
                    "stage2b",
                    "--input", str(gz),
                    "--out", str(out),
                    "--manifest", str(tmp_path / "manifest.json"),
                    "--seed-blocklist", "41-80,901",
                    "--hero-seat", "0",
                ]
            )
            self.assertEqual(code, 0)
            self.assertEqual(out.read_text(encoding="utf-8").count("\n"), 3)
            train = tmp_path / "train.jsonl"
            train.write_text(
                "".join(
                    json.dumps(
                        mk_stage2a(
                            f"Flop mode collapse {i}. Hero holds Ah Kd on 2c 3d 9h. Pot 10, to call 5.",
                            "Bet 75",
                        )
                    )
                    + "\n"
                    for i in range(4)
                ),
                encoding="utf-8",
            )
            code = module.main(
                [
                    "stage2a",
                    "--input", str(train),
                    "--out", str(tmp_path / "bad.jsonl"),
                    "--manifest", str(tmp_path / "bad_manifest.json"),
                ]
            )
            self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
