#!/usr/bin/env python3
"""Unit tests for slumbot_eval.py.

Everything is offline and synthetic: HTTP is never touched. The local LLM and
the Slumbot opponent are exercised through in-memory fakes (subclasses /
overrides of the transport methods); no socket is opened by any test.

Covers:
- Slumbot state parsing across all 4 streets (unspaced protocol strings:
  'ck/', 'b20000c///', 'b200c/kk/kb200', ...), preflop BB option, all-in
  runout completeness
- exact NLHE bet legality (any size in [min_to, max_to] + short all-in),
  standard candidate sizings
- action-string formatting round-trips (canonical unspaced strings)
- reasoning-trace extraction (reasoning_effort=none / low; unclosed <think>
  rejected; last JSON object wins; probability filtering)
- mixed-strategy sampling determinism (seeded RNG)
- local-only LLM URL guard, no-proxy/no-redirect transport, llama-server
  chat_template_kwargs payload
- Slumbot opponent URL guard (only https://slumbot.com/api or a localhost mock)
- the REAL Slumbot wire protocol (token / incr / cumulative action /
  client_pos / hole_cards / board / winnings-only-when-over / error_msg)
- pot odds = price / (pot + price) and scaffold.rs-style draw facts
- mbb/hand, bb/100 and bootstrap-CI calculation (determinism included)
- resumable session runner: summary includes resumed payoffs; per-hand RNG
  deterministic from (seed, hand_index)
"""

from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from slumbot_eval import (
    BB,
    SB,
    STACK,
    STREET_NAMES,
    LLMDecision,
    LocalLLMClient,
    SlumbotSession,
    bb_per_100,
    bet_bounds,
    bet_candidates,
    bootstrap_ci,
    format_action_string,
    is_legal_action,
    legal_actions,
    mbb_from_payoff,
    made_hand_facts,
    parse_action,
    parse_action_string,
    render_prompt,
    require_slumbot_opponent,
    sample_mixed_action,
    summarize_payoffs,
)
from training_guard import require_local_endpoint


# ---------------------------------------------------------------------------
# Slumbot state parsing across all four streets (unspaced protocol strings)
# ---------------------------------------------------------------------------


class TestParsePreflop(unittest.TestCase):
    def test_blinds_are_implicit(self):
        state = parse_action_string("")
        self.assertEqual(state.street, 0)
        self.assertFalse(state.complete)
        self.assertEqual(state.hero_client_pos, 1)
        # SB 50 / BB 100 seeded for the correct players; hero acts first.
        self.assertEqual(state.contributions[0]["hero"], SB)
        self.assertEqual(state.contributions[0]["villain"], BB)
        self.assertEqual(state.total_pot(), SB + BB)

    def test_client_pos_zero_swaps_blinds(self):
        state = parse_action_string("", hero_client_pos=0)
        self.assertEqual(state.contributions[0]["hero"], BB)
        self.assertEqual(state.contributions[0]["villain"], SB)
        self.assertFalse(state.hero_next)  # villain (SB) acts first

    def test_sb_cannot_check_preflop(self):
        state = parse_action_string("")
        self.assertNotIn("k", legal_actions(state, "hero"))
        self.assertIn("c", legal_actions(state, "hero"))
        self.assertIn("f", legal_actions(state, "hero"))
        self.assertIn("b200", legal_actions(state, "hero"))  # min-raise over blinds

    def test_preflop_raise_then_call(self):
        state = parse_action_string("b300c")
        self.assertEqual(state.street, 1)
        self.assertEqual(state.contributions[0]["hero"], 300)
        self.assertEqual(state.contributions[0]["villain"], 300)
        self.assertEqual(state.total_pot(), 600)
        self.assertFalse(state.hero_next)  # villain (BB) acts first postflop

    def test_sb_limp_keeps_bb_option(self):
        state = parse_action_string("c")
        self.assertEqual(state.street, 0)  # preflop NOT over
        self.assertFalse(state.hero_next)  # the big blind has the option
        self.assertTrue(is_legal_action(state, "villain", "k"))
        self.assertFalse(is_legal_action(state, "villain", "c"))  # nothing to call
        self.assertIn("b200", legal_actions(state, "villain"))  # min-raise over blinds
        self.assertEqual(state.total_pot(), 2 * BB)

    def test_sb_limp_then_bb_check(self):
        state = parse_action_string("ck")
        self.assertEqual(state.street, 1)
        self.assertEqual(state.total_pot(), 2 * BB)
        self.assertFalse(state.hero_next)  # BB (villain) acts first postflop

    def test_sb_limp_then_bb_raise(self):
        state = parse_action_string("cb300")
        self.assertEqual(state.street, 0)
        self.assertTrue(state.hero_next)  # hero (SB) faces 300 with 100 in
        self.assertEqual(state.call_price("hero"), 200)

    def test_min_raise_chain(self):
        state = parse_action_string("b200b500")
        # Hero re-raised to 500 (increment 300); the BB's min raise-to is 800.
        self.assertIn("b800", legal_actions(state, "hero"))

    def test_preflop_fold(self):
        state = parse_action_string("f")
        self.assertTrue(state.complete)
        self.assertEqual(state.folded_player, "hero")


class TestParsePostflop(unittest.TestCase):
    def test_flop_check_check(self):
        state = parse_action_string("ck/kk")
        self.assertEqual(state.street, 2)  # turn
        self.assertEqual(state.total_pot(), 2 * BB)
        # The BB (villain) acts first on EVERY postflop street.
        self.assertFalse(state.hero_next)

    def test_flop_bet_call_to_turn(self):
        # flop: villain (BB) checks, hero bets 600, villain calls
        state = parse_action_string("ck/kb600c")
        self.assertEqual(state.street, 2)
        self.assertEqual(state.contributions[1]["villain"], 600)
        self.assertEqual(state.contributions[1]["hero"], 600)
        self.assertEqual(state.total_pot(), 2 * BB + 1200)
        self.assertFalse(state.hero_next)  # BB (villain) is first on the turn

    def test_facing_bet_check_is_illegal(self):
        state = parse_action_string("ck/b600")
        self.assertNotIn("k", legal_actions(state, "hero"))
        self.assertEqual(state.call_price("hero"), 600)

    def test_full_hand_to_river_showdown(self):
        state = parse_action_string("b200c/kb600c/kb1200c/kb2000c")
        self.assertTrue(state.complete)  # river betting closed: showdown
        self.assertEqual(state.street, len(STREET_NAMES))
        self.assertIsNone(state.folded_player)
        self.assertEqual(state.total_pot(), 400 + 1200 + 2400 + 4000)

    def test_river_close_completes_hand(self):
        state = parse_action_string("ck/kk/kk/kk")
        # preflop ck; flop/turn/river: BB (villain) first on each street
        self.assertTrue(state.complete)
        self.assertIsNone(state.folded_player)

    def test_mid_hand_fold(self):
        # preflop: hero bets 200, villain calls; flop: villain bets 600, hero folds
        state = parse_action_string("b200c/b600f")
        self.assertTrue(state.complete)
        self.assertEqual(state.folded_player, "hero")
        self.assertEqual(state.street, 1)

    def test_first_flop_check_does_not_close_flop(self):
        state = parse_action_string("ck/k")
        self.assertEqual(state.street, 1)
        self.assertTrue(state.hero_next)  # hero must still act on the flop

    def test_all_in_runout_is_complete(self):
        for history in ("b20000c", "b20000c///"):
            state = parse_action_string(history)
            self.assertTrue(state.complete, history)
            self.assertEqual(legal_actions(state), [], history)

    def test_street_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            parse_action_string("c/kk")  # preflop still open (BB option)


class TestLegalActions(unittest.TestCase):
    def test_first_bet_minimum_is_one_big_blind(self):
        state = parse_action_string("ck/k")
        self.assertIn("b100", legal_actions(state, "hero"))

    def test_full_bet_range_legality(self):
        state = parse_action_string("ck/k")
        # Pot is 200; any size in [100, all-in] is legal NLHE sizing.
        for amount in ("b100", "b250", "b300", "b600", "b19900"):
            self.assertTrue(is_legal_action(state, "hero", amount), amount)
        self.assertFalse(is_legal_action(state, "hero", "b99"))
        self.assertFalse(is_legal_action(state, "hero", "b19901"))

    def test_facing_bet_full_range_legality(self):
        state = parse_action_string("ck/b600")
        min_to, max_to = bet_bounds(state, "hero")
        self.assertEqual(min_to, 1200)  # call 600 + raise 600
        self.assertEqual(max_to, 19900)  # hero all-in
        for amount in ("b1200", "b1600", "b2600", "b19900"):
            self.assertTrue(is_legal_action(state, "hero", amount), amount)
        self.assertFalse(is_legal_action(state, "hero", "b1199"))
        self.assertFalse(is_legal_action(state, "hero", "b19901"))
        # The short all-in when it is below the min-raise: hero faces a bet
        # that leaves less than a min-raise behind.
        state = parse_action_string("b19900")
        min_to, max_to = bet_bounds(state, "villain")
        self.assertEqual(max_to, 20000)  # villain all-in
        self.assertTrue(is_legal_action(state, "villain", "b20000"))

    def test_standard_candidate_sizings(self):
        state = parse_action_string("ck/k")
        candidates = bet_candidates(state, "hero")
        self.assertIn(100, candidates)  # min bet
        self.assertIn(200, candidates)  # ~pot (pot is 200)
        # Facing a bet: min-raise and ~half-pot raise appear.
        state = parse_action_string("ck/b600")
        candidates = bet_candidates(state, "hero")
        self.assertIn(1200, candidates)  # min-raise
        self.assertIn(1300, candidates)  # call 600 + ~half-pot raise (700)
        self.assertIn(2000, candidates)  # call 600 + pot-size raise

    def test_all_in_cap(self):
        state = parse_action_string("b19900")
        actions = legal_actions(state, "villain")
        self.assertIn("f", actions)
        self.assertIn("c", actions)
        self.assertIn("b20000", actions)  # all-in
        self.assertNotIn("b30000", actions)

    def test_min_raise_over_bet(self):
        state = parse_action_string("ck/b600")
        actions = legal_actions(state, "hero")
        self.assertIn("b1200", actions)  # call 600 + raise 600
        self.assertNotIn("b900", actions)

    def test_pot_odds_and_spr(self):
        state = parse_action_string("ck/b600")
        # pot = 200 + 600; call price 600; required equity = 600 / (800 + 600)
        self.assertAlmostEqual(state.pot_odds("hero"), 600 / (800 + 600))
        self.assertAlmostEqual(state.spr("hero"), (STACK - BB) / 800)

    def test_pot_odds_zero_when_nothing_to_call(self):
        state = parse_action_string("ck/kk")
        self.assertEqual(state.pot_odds("hero"), 0.0)

    def test_no_actions_when_complete(self):
        state = parse_action_string("f")
        self.assertEqual(legal_actions(state), [])

    def test_no_actions_after_river_close(self):
        state = parse_action_string("ck/kk/kk/kk")
        self.assertEqual(legal_actions(state), [])

    def test_illegal_tokens_rejected(self):
        with self.assertRaises(ValueError):
            parse_action_string("x100")
        with self.assertRaises(ValueError):
            parse_action_string("b99")  # below min bet
        with self.assertRaises(ValueError):
            parse_action_string("k")  # cannot check facing the big blind
        with self.assertRaises(ValueError):
            parse_action_string("fk")  # action after a complete hand
        with self.assertRaises(ValueError):
            parse_action_string("ck/kb600b700")  # raise below the min raise
        with self.assertRaises(ValueError):
            parse_action_string("ck//kb600c")  # empty street mid-hand
        with self.assertRaises(ValueError):
            parse_action_string("kckk")  # BB cannot check first preflop


class TestFormatRoundTrip(unittest.TestCase):
    def test_round_trip_preflop(self):
        state = parse_action_string("b300c")
        self.assertEqual(format_action_string(state), "b300c/")

    def test_round_trip_multi_street(self):
        history = "b200c/kb600c/kb1200c/kb2000c"
        state = parse_action_string(history)
        self.assertEqual(format_action_string(state), history)

    def test_round_trip_trailing_empty_street(self):
        state = parse_action_string("ck/")
        self.assertEqual(format_action_string(state), "ck/")

    def test_round_trip_tolerates_whitespace(self):
        state = parse_action_string(" b300 c / k b900 c ")
        self.assertEqual(format_action_string(state), "b300c/kb900c/")


# ---------------------------------------------------------------------------
# Made-hand and draw facts (scaffold.rs semantics)
# ---------------------------------------------------------------------------


class TestMadeHandFacts(unittest.TestCase):
    def test_preflop_no_board(self):
        facts = made_hand_facts("As Kd", "")
        self.assertEqual(facts["street"], "preflop")
        self.assertEqual(facts["made_hand"], "preflop")
        self.assertFalse(facts["flush_draw"])
        self.assertEqual(facts["straight_completing_ranks"], 0)

    def test_flop_pair(self):
        facts = made_hand_facts("As Kd", "Ad 7c 2h")
        self.assertEqual(facts["made_hand"], "pair")

    def test_flop_straight_flush(self):
        facts = made_hand_facts("As Kd", "9s Ts Js Qs Ks")
        self.assertEqual(facts["made_hand"], "straight flush")

    def test_turn_full_house(self):
        facts = made_hand_facts("As Kd", "Ad Ac 2h 2c")
        self.assertEqual(facts["made_hand"], "full house")

    def test_flush_draw_requires_hole_card(self):
        self.assertTrue(made_hand_facts("As Ks", "2s 7s 9h")["flush_draw"])
        # Board-only 4-flush (no hole card of the suit) is not a draw.
        self.assertFalse(made_hand_facts("Ah Kd", "2s 7s 9s")["flush_draw"])

    def test_no_flush_draw(self):
        self.assertFalse(made_hand_facts("As Kd", "2s 7s 9h")["flush_draw"])

    def test_made_flush_is_not_a_draw(self):
        facts = made_hand_facts("As Ks", "2s 7s 9s")
        self.assertEqual(facts["made_hand"], "flush")
        self.assertFalse(facts["flush_draw"])

    def test_no_draws_on_river(self):
        facts = made_hand_facts("As Ks", "2s 7s 9s Jd 3c")
        self.assertEqual(facts["street"], "river")
        self.assertFalse(facts["flush_draw"])
        self.assertEqual(facts["straight_completing_ranks"], 0)
        self.assertFalse(facts["open_ended_straight_draw"])
        self.assertFalse(facts["gutshot_draw"])

    def test_open_ended_straight_draw(self):
        facts = made_hand_facts("6s 7d", "8h 9c 2s")
        self.assertEqual(facts["straight_completing_ranks"], 2)
        self.assertTrue(facts["open_ended_straight_draw"])
        self.assertFalse(facts["gutshot_draw"])

    def test_gutshot_draw(self):
        facts = made_hand_facts("6s 7d", "9h Tc 2s")
        self.assertEqual(facts["straight_completing_ranks"], 1)
        self.assertFalse(facts["open_ended_straight_draw"])
        self.assertTrue(facts["gutshot_draw"])

    def test_wheel_gutshot_ace_low(self):
        # As + 3,4 on board: adding the 2 completes A-2-3-4-5 (ace plays low).
        facts = made_hand_facts("As 2d", "3h 4c 9s")
        self.assertEqual(facts["straight_completing_ranks"], 1)
        self.assertTrue(facts["gutshot_draw"])
        facts = made_hand_facts("As 2d", "4h 5c 9s")
        self.assertEqual(facts["straight_completing_ranks"], 1)
        self.assertTrue(facts["gutshot_draw"])

    def test_wheel_oesd_ace_low(self):
        # 2,3 in hand + 4,5 on board: the ace OR the 6 completes -> OESD.
        facts = made_hand_facts("2d 3c", "4h 5s 9c")
        self.assertEqual(facts["straight_completing_ranks"], 2)
        self.assertTrue(facts["open_ended_straight_draw"])

    def test_made_straight_is_not_a_draw(self):
        facts = made_hand_facts("6s 7d", "8h 9c Tc")
        self.assertEqual(facts["made_hand"], "straight")
        self.assertEqual(facts["straight_completing_ranks"], 0)
        self.assertFalse(facts["open_ended_straight_draw"])
        self.assertFalse(facts["gutshot_draw"])

    def test_overcards(self):
        facts = made_hand_facts("As Kd", "7c 5h 2s")
        self.assertEqual(facts["overcards"], 2)

    def test_paired_board(self):
        facts = made_hand_facts("As Kd", "7c 7h 2s")
        self.assertTrue(facts["pair_on_board"])

    def test_street_naming(self):
        self.assertEqual(made_hand_facts("As Kd", "")["street"], "preflop")
        self.assertEqual(made_hand_facts("As Kd", "2s 3h 4c")["street"], "flop")
        self.assertEqual(made_hand_facts("As Kd", "2s 3h 4c 5d")["street"], "turn")
        self.assertEqual(
            made_hand_facts("As Kd", "2s 3h 4c 5d 9h")["street"], "river"
        )

    def test_duplicate_cards_rejected(self):
        with self.assertRaises(ValueError):
            made_hand_facts("As Kd", "As 3h 4c")

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            made_hand_facts("As", "2s 3h 4c")  # HUNL = exactly two hole cards
        with self.assertRaises(ValueError):
            made_hand_facts("As Kd", "2s 3h")  # not a street
        with self.assertRaises(ValueError):
            made_hand_facts("As Kd", "XX 3h 4c")  # bad card


# ---------------------------------------------------------------------------
# Reasoning-trace extraction (reasoning_effort=none / low)
# ---------------------------------------------------------------------------


class TestParseAction(unittest.TestCase):
    def test_plain_json_none_effort(self):
        decision = parse_action('{"action": "b600"}')
        self.assertEqual(decision.action, "b600")
        self.assertEqual(decision.reasoning, "")

    def test_json_with_probabilities(self):
        decision = parse_action(
            '{"action": "c", "probabilities": {"c": 0.7, "b1200": 0.3}}'
        )
        self.assertEqual(decision.action, "c")
        self.assertEqual(decision.probabilities, {"c": 0.7, "b1200": 0.3})

    def test_think_block_low_effort(self):
        response = (
            "<think>Pot odds 3:1, I have a flush draw so calling is fine.</think>"
            '{"action": "c"}'
        )
        decision = parse_action(response)
        self.assertEqual(decision.action, "c")
        self.assertIn("flush draw", decision.reasoning)

    def test_think_block_with_probabilities(self):
        response = (
            "<think>Two ways to play this; a mix is best.</think>"
            '{"action": "c", "probabilities": {"c": 0.6, "b600": 0.4}}'
        )
        decision = parse_action(response)
        self.assertEqual(decision.action, "c")
        self.assertEqual(decision.probabilities, {"c": 0.6, "b600": 0.4})
        self.assertIn("mix", decision.reasoning)

    def test_unclosed_think_rejected(self):
        with self.assertRaises(ValueError):
            parse_action('<think>{"action": "c"}')  # truncated reasoning
        with self.assertRaises(ValueError):
            parse_action("<think>reasoning stuff never closed and {\"action\": \"c\"}")

    def test_last_json_object_wins(self):
        response = (
            "<think>first idea {\"action\": \"k\"} then better</think>"
            '{"action": "b600"}'
        )
        decision = parse_action(response)
        self.assertEqual(decision.action, "b600")

    def test_bare_action_string(self):
        decision = parse_action("k")
        self.assertEqual(decision.action, "k")

    def test_move_alias_key(self):
        decision = parse_action('{"move": "f"}')
        self.assertEqual(decision.action, "f")

    def test_garbage_rejected(self):
        with self.assertRaises(ValueError):
            parse_action("I am not sure what to do here!")

    def test_illegal_action_rejected_by_predicate(self):
        with self.assertRaises(ValueError):
            parse_action('{"action": "b1199"}', allowed=lambda a: a in ("b1200", "c"))

    def test_probability_mass_on_illegal_actions_dropped(self):
        decision = parse_action(
            '{"action": "c", "probabilities": {"c": 0.6, "b1199": 0.4}}',
            allowed=lambda a: a in ("c", "b1200"),
        )
        self.assertEqual(decision.probabilities, {"c": 0.6})

    def test_json_embedded_in_prose(self):
        decision = parse_action('Sure! My move: {"action": "k"} hope that helps')
        self.assertEqual(decision.action, "k")


# ---------------------------------------------------------------------------
# Mixed-strategy sampling determinism
# ---------------------------------------------------------------------------


class TestMixedSampling(unittest.TestCase):
    def test_deterministic_same_seed(self):
        decision = LLMDecision(action="c", probabilities={"c": 0.5, "b600": 0.5})
        first = sample_mixed_action(decision, ["c", "b600"], random.Random(7))
        second = sample_mixed_action(decision, ["c", "b600"], random.Random(7))
        self.assertEqual(first, second)

    def test_distinct_seeds_can_differ(self):
        decision = LLMDecision(action="c", probabilities={"c": 0.5, "b600": 0.5})
        results = {
            sample_mixed_action(decision, ["c", "b600"], random.Random(seed))
            for seed in (0, 1)  # verified distinct draws
        }
        self.assertEqual(results, {"c", "b600"})

    def test_no_probabilities_returns_argmax(self):
        decision = LLMDecision(action="k", probabilities={})
        self.assertEqual(
            sample_mixed_action(decision, ["k", "b100"], random.Random(1)), "k"
        )

    def test_zero_weight_actions_never_sampled(self):
        decision = LLMDecision(action="c", probabilities={"c": 0.0, "b600": 1.0})
        results = {
            sample_mixed_action(decision, ["c", "b600"], random.Random(seed))
            for seed in range(50)
        }
        self.assertEqual(results, {"b600"})

    def test_renormalized_over_candidates(self):
        decision = LLMDecision(action="k", probabilities={"k": 0.5, "b600": 0.5, "f": 0.9})
        results = {
            sample_mixed_action(decision, ["k", "b600"], random.Random(seed))
            for seed in range(50)
        }
        self.assertTrue(results <= {"k", "b600"})


# ---------------------------------------------------------------------------
# Endpoint guards
# ---------------------------------------------------------------------------


class TestLocalEndpointGuard(unittest.TestCase):
    def test_local_endpoints_accepted(self):
        for url in (
            "http://127.0.0.1:8000",
            "http://localhost:8000",
            "http://[::1]:8000",
            "https://127.0.0.1:8000",
        ):
            require_local_endpoint(url)

    def test_remote_llm_endpoint_refused(self):
        for url in (
            "https://api.openai.com/v1",
            "http://openrouter.ai/api",
            "https://slumbot.com/api",
        ):
            with self.assertRaises(RuntimeError):
                require_local_endpoint(url)

    def test_localclient_refuses_remote(self):
        with self.assertRaises(RuntimeError):
            LocalLLMClient("https://api.openai.com/v1", "inkling")
        with self.assertRaises(RuntimeError):
            LocalLLMClient("http://127.0.0.1:8000", "  ")  # blank model

    def test_reasoning_effort_whitelist(self):
        LocalLLMClient("http://127.0.0.1:8000", "inkling", reasoning_effort="none")
        LocalLLMClient("http://127.0.0.1:8000", "inkling", reasoning_effort="low")
        with self.assertRaises(RuntimeError):
            LocalLLMClient("http://127.0.0.1:8000", "inkling", reasoning_effort="high")


class TestSlumbotOpponentGuard(unittest.TestCase):
    def test_public_api_accepted(self):
        self.assertEqual(
            require_slumbot_opponent("https://slumbot.com/api"),
            "https://slumbot.com/api",
        )
        self.assertEqual(
            require_slumbot_opponent("https://slumbot.com/api/new_hand"),
            "https://slumbot.com/api/new_hand",
        )

    def test_localhost_mock_accepted(self):
        require_slumbot_opponent("http://127.0.0.1:59999/api")
        require_slumbot_opponent("http://localhost:59999/api/new_hand")

    def test_refusals(self):
        for url in (
            "http://slumbot.com/api",  # plain http
            "https://evil.example.com/api",
            "https://slumbot.com/other",  # wrong path
            "",
            "not a url at all",
        ):
            with self.assertRaises(RuntimeError):
                require_slumbot_opponent(url)


# ---------------------------------------------------------------------------
# Metrics: mbb/hand, bb/100, bootstrap CI
# ---------------------------------------------------------------------------


class TestMetrics(unittest.TestCase):
    def test_mbb_conversion(self):
        self.assertEqual(mbb_from_payoff(BB), 1000.0)  # one bb = 1000 mbb
        self.assertEqual(mbb_from_payoff(0), 0.0)
        self.assertEqual(mbb_from_payoff(-50), -500.0)

    def test_bb_per_100(self):
        self.assertEqual(bb_per_100(0.0), 0.0)
        self.assertAlmostEqual(bb_per_100(1500.0), 150.0)  # +1.5 bb/hand

    def test_bootstrap_ci_contains_mean(self):
        payoffs = [BB, -BB, 2 * BB, -BB, 0, 3 * BB, -2 * BB, BB]
        low, high = bootstrap_ci(payoffs, n_boot=2000, seed=0)
        values = [mbb_from_payoff(p) for p in payoffs]
        mean = sum(values) / len(values)
        self.assertLessEqual(low, mean)
        self.assertLessEqual(mean, high)

    def test_bootstrap_ci_deterministic(self):
        payoffs = [BB, -BB, 2 * BB, -BB, 0]
        first = bootstrap_ci(payoffs, seed=0)
        second = bootstrap_ci(payoffs, seed=0)
        self.assertEqual(first, second)

    def test_bootstrap_ci_empty(self):
        low, high = bootstrap_ci([])
        self.assertTrue(low != low)  # NaN
        self.assertTrue(high != high)

    def test_summarize_payoffs(self):
        payoffs = [BB, -BB, 2 * BB, -BB, 0]
        summary = summarize_payoffs(payoffs, seed=0)
        self.assertEqual(summary["hands"], 5)
        self.assertAlmostEqual(summary["mean_mbb"], 200.0)  # +0.2 bb/hand
        self.assertAlmostEqual(summary["bb_per_100"], 20.0)
        self.assertLessEqual(summary["ci95_low"], summary["mean_mbb"])
        self.assertGreaterEqual(summary["ci95_high"], summary["mean_mbb"])

    def test_summarize_empty(self):
        summary = summarize_payoffs([])
        self.assertEqual(summary["hands"], 0)
        self.assertIsNone(summary["mean_mbb"])


# ---------------------------------------------------------------------------
# Fakes: local LLM and Slumbot opponent (no sockets opened anywhere)
# ---------------------------------------------------------------------------


class FakeLocalLLM(LocalLLMClient):
    """Overrides the transport; still enforces the local-only URL guard."""

    def __init__(self, replies: list[str], endpoint: str = "http://127.0.0.1:9800"):
        super().__init__(endpoint, "inkling-test:free")
        self.replies = list(replies)
        self.prompts: list[str] = []
        self.payloads: list[dict[str, Any]] = []

    def _post_json(self, path, payload):  # noqa: D102 - fake transport
        self.payloads.append({"path": path, **payload})
        raise AssertionError("FakeLocalLLM must not hit the network in tests")

    def chat(
        self,
        prompt,
        temperature=0.0,
        max_tokens=256,
        seed=None,
        system_prompt=None,
        prefill=None,
        reasoning_effort_override=None,
    ):
        self.prompts.append(prompt)
        return self.replies.pop(0), "", 1, 1, 0.0


def full_hand_script() -> dict[int, dict[str, Any]]:
    """A scripted hand in the REAL Slumbot wire protocol.

    Hero is client_pos 1 (SB: first preflop, second postflop — the BB,
    Slumbot, acts first on EVERY postflop street).
    Hero limps, the BB checks preflop and the flop, hero bets the flop,
    the BB calls, hero checks the turn, the BB checks the turn back and
    checks the river, hero checks the river: showdown. Hero wins 150 chips.

    Responses:
      new_hand: action '', client_pos 1, hole_cards ['As','Kd'], board []
      act #1 (hero 'c' limp): bot checks preflop AND checks the flop
        (it is first postflop) -> action 'ck/k', board ['2s','3h','4c']
      act #2 (hero flop 'b600'): bot calls; the turn opens with the bot,
        which checks -> 'ck/kb600c/k', board gets the turn card
      act #3 (hero turn 'k'): bot checks the river (first on the river)
        -> 'ck/kb600c/kk/k', board gets the river card
      act #4 (hero river 'k'): showdown -> 'ck/kb600c/kk/kk', winnings 150
    """
    return {
        0: {
            "new_hand": {
                "error_msg": "",
                "token": "tok-0",
                "client_pos": 1,
                "hole_cards": ["As", "Kd"],
                "board": [],
                "action": "",
            },
            "acts": [
                {
                    "error_msg": "",
                    "token": "tok-1",
                    "action": "ck/k",
                    "board": ["2s", "3h", "4c"],
                },
                {
                    "error_msg": "",
                    "token": "tok-2",
                    "action": "ck/kb600c/k",
                    "board": ["2s", "3h", "4c", "Jh"],
                },
                {
                    "error_msg": "",
                    "token": "tok-3",
                    "action": "ck/kb600c/kk/k",
                    "board": ["2s", "3h", "4c", "Jh", "9d"],
                },
                {
                    "error_msg": "",
                    "token": "tok-4",
                    "action": "ck/kb600c/kk/kk",
                    "board": ["2s", "3h", "4c", "Jh", "9d"],
                    "winnings": 150,
                },
            ],
        }
    }


class FakeSession(SlumbotSession):
    """SlumbotSession with the opponent transport faked out."""

    def __init__(self, client, script: dict[int, dict[str, Any]], **kwargs):
        super().__init__(client, "http://127.0.0.1:59999/api", **kwargs)
        self.script = script
        self._consumed: dict[int, int] = {}

    def _opponent_post(self, path, payload):  # noqa: D102 - fake transport
        if path == "new_hand":
            # new_hand carries no index: pick the scripted hand that has not
            # been started yet (or the one with the fewest consumed acts on
            # replay), which mirrors one new_hand per played hand index.
            if self._consumed:
                index = min(
                    self._consumed, key=lambda k: (self._consumed[k], k)
                )
            else:
                index = min(self.script)
            self._current_index = index
        else:
            # act payloads carry only the protocol fields; the fake keeps
            # the current hand index from the matching new_hand call.
            index = getattr(self, "_current_index", 0)
        if index not in self._consumed:
            self._consumed[index] = 0
        seed_script = self.script[index]
        if path == "new_hand":
            return dict(seed_script["new_hand"])
        acts = seed_script["acts"]
        consumed = self._consumed[index]
        if consumed >= len(acts):
            raise AssertionError(f"Unexpected extra act call: {payload}")
        self._consumed[index] = consumed + 1
        return dict(acts[consumed])


# ---------------------------------------------------------------------------
# Session runner
# ---------------------------------------------------------------------------


class TestSessionRunner(unittest.TestCase):
    def _fake(self, replies: list[str], script=None) -> FakeSession:
        return FakeSession(
            FakeLocalLLM(replies),
            script if script is not None else full_hand_script(),
            out_path=None,
            seed=0,
            mixed_sampling=False,
        )

    def test_full_hand_plays_and_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "hands.jsonl"
            session = FakeSession(
                FakeLocalLLM([
                    '{"action": "c"}',      # preflop limp
                    '{"action": "b600"}',   # flop bet
                    '{"action": "k"}',      # turn check
                    '{"action": "k"}',      # river check
                ]),
                full_hand_script(),
                out_path=out,
                seed=0,
                mixed_sampling=False,
            )
            summary = session.run(1)
            lines = out.read_text().strip().splitlines()
            self.assertEqual(len(lines), 1)
            record = json.loads(lines[0])
            self.assertEqual(record["hand_index"], 0)
            self.assertEqual(record["hole_cards"], ["As", "Kd"])
            self.assertEqual(record["board"], ["2s", "3h", "4c", "Jh", "9d"])
            self.assertEqual(record["action"], "ck/kb600c/kk/kk")
            self.assertEqual(record["payoff_chips"], 150)
            self.assertEqual(record["payoff_mbb"], 1500.0)
            self.assertEqual(len(record["steps"]), 4)
            self.assertEqual(
                [step["street"] for step in record["steps"]],
                ["preflop", "flop", "turn", "river"],
            )
            self.assertTrue(all(step["legal"] for step in record["steps"]))
            self.assertEqual(summary["played"], 1)
            self.assertEqual(summary["hands"], 1)
            self.assertAlmostEqual(summary["mean_mbb"], 1500.0)
            # The prompts carried the canonical PlayerView + decision_aids + HUD contract.
            first_prompt = session.client.prompts[0]
            obs = json.loads(first_prompt)
            self.assertEqual(obs["street"], "Preflop")
            self.assertEqual(obs["hole"], ["As", "Kd"])
            self.assertEqual(obs["decision_aids"]["position"], "button_small_blind")
            self.assertEqual(obs["decision_aids"]["to_call"], 50)
            self.assertIn("hud_stats", obs)
            self.assertEqual(record["client_pos"], 1)
            self.assertEqual(record["position"], "button_small_blind")

    def test_session_token_is_forwarded(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "hands.jsonl"
            script = full_hand_script()
            session = FakeSession(
                FakeLocalLLM([
                    '{"action": "c"}',      # preflop limp
                    '{"action": "b600"}',   # flop bet
                    '{"action": "k"}',      # turn check
                    '{"action": "k"}',      # river check
                ]),
                script,
                out_path=out,
                seed=0,
                mixed_sampling=False,
            )
            session.run(1)
            # The token chain from new_hand ('tok-0') through every act
            # response was stored; the last token seen is 'tok-4'.
            self.assertEqual(session._token, "tok-4")

    def test_resume_from_disk_includes_prior_payoffs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "hands.jsonl"
            out.write_text(
                json.dumps(
                    {"hand_index": 0, "payoff_chips": 150, "payoff_mbb": 1500.0,
                     "error": None}
                )
                + "\n"
                # A previously-errored hand (payoff 0 + error) must not be
                # treated as a valid payoff on resume.
                + json.dumps(
                    {"hand_index": 0, "payoff_chips": 0, "payoff_mbb": 0.0,
                     "error": "Slumbot protocol error: ..."}
                )
                + "\n",
                encoding="utf-8",
            )
            # Second hand script (index 1): hero folds preflop, loses the SB.
            script = {
                1: {
                    "new_hand": {
                        "error_msg": "",
                        "token": "tok-b",
                        "client_pos": 0,  # hero is the big blind
                        "hole_cards": ["7c", "2d"],
                        "board": [],
                        "action": "b200",
                    },
                    "acts": [
                        {
                            "error_msg": "",
                            "token": "tok-c",
                            "action": "b200f",
                            "board": [],
                            "winnings": -100,
                        }
                    ],
                }
            }
            session = FakeSession(
                FakeLocalLLM(['{"action": "f"}']),
                script,
                out_path=out,
                seed=0,
                mixed_sampling=False,
            )
            summary = session.run(2)
            self.assertEqual(summary["played"], 1)  # only index 1 was played
            self.assertEqual(summary["resume_skipped"], 1)
            self.assertEqual(summary["hands"], 2)
            # Summary includes the resumed hand's payoff: (1500 + -1000) / 2.
            self.assertAlmostEqual(summary["mean_mbb"], 250.0)
            lines = out.read_text().strip().splitlines()
            self.assertEqual(len(lines), 3)  # valid + errored fixture + played
            played = json.loads(lines[-1])
            self.assertEqual(played["hand_index"], 1)
            self.assertEqual(played["payoff_chips"], -100)

    def test_per_hand_rng_deterministic_across_runs(self):
        # Same seed + hand index => identical mixed-strategy sampling.
        client_a = FakeLocalLLM([
            '{"action": "c", "probabilities": {"c": 0.5, "b200": 0.5}}'
        ])
        client_b = FakeLocalLLM([
            '{"action": "c", "probabilities": {"c": 0.5, "b200": 0.5}}'
        ])
        script = {
            0: {
                "new_hand": {
                    "error_msg": "",
                    "token": "tok-r",
                    "client_pos": 1,
                    "hole_cards": ["Qd", "Qh"],
                    "board": [],
                    "action": "",
                },
                "acts": [
                    {
                        "error_msg": "",
                        "token": "tok-r2",
                        "action": "b200c",
                        "board": [],
                        "winnings": 0,
                    }
                ],
            }
        }
        session_a = FakeSession(client_a, script, seed=0, mixed_sampling=True)
        session_b = FakeSession(client_b, script, seed=0, mixed_sampling=True)
        record_a = session_a.play_hand(0)
        record_b = session_b.play_hand(0)
        self.assertEqual(
            record_a["steps"][0]["action"], record_b["steps"][0]["action"]
        )

    def test_slumbot_error_propagates(self):
        script = full_hand_script()
        script[0]["acts"][0]["error_msg"] = "Malformed action"
        session = FakeSession(
            FakeLocalLLM(['{"action": "c"}']), script, seed=0, mixed_sampling=False
        )
        with self.assertRaises(RuntimeError):
            session.play_hand(0)

    def test_completed_hand_without_winnings_raises(self):
        # The action string completes the hand but the response omits
        # 'winnings': no silent zero payoff is allowed.
        script = full_hand_script()
        resp = script[0]["acts"][3]
        del resp["winnings"]
        session = FakeSession(
            FakeLocalLLM([
                '{"action": "c"}', '{"action": "b600"}',
                '{"action": "k"}', '{"action": "k"}',
            ]),
            script, seed=0, mixed_sampling=False,
        )
        with self.assertRaises(RuntimeError) as ctx:
            session.play_hand(0)
        self.assertIn("no 'winnings'", str(ctx.exception))

    def test_waiting_on_slumbot_raises(self):
        # Slumbot must act but its action never arrived: no silent zero.
        script = full_hand_script()
        resp = script[0]["acts"][0]
        resp["action"] = "ck"  # preflop closed, but no flop bot action
        del resp["board"]
        session = FakeSession(
            FakeLocalLLM(['{"action": "c"}']),
            script, seed=0, mixed_sampling=False,
        )
        with self.assertRaises(RuntimeError) as ctx:
            session.play_hand(0)
        self.assertIn("waiting on Slumbot", str(ctx.exception))

    def test_illegal_model_action_raises(self):
        # An illegal model answer raises from play_hand — the runner does
        # not silently swallow model misbehavior (and never scores it 0).
        script = full_hand_script()
        session = FakeSession(
            FakeLocalLLM(['{"action": "b99999"}']), script, seed=0, mixed_sampling=False
        )
        with self.assertRaises(ValueError):
            session.play_hand(0)

    def test_prompt_carries_state_facts(self):
        # Hero is the BB; the villain SB opened with b300 over the blinds.
        state = parse_action_string("b300", hero_client_pos=0)
        prompt = render_prompt(state, "As Kd", "")
        self.assertIn("Call price: 200", prompt)
        self.assertIn("Pot: 400 chips", prompt)
        self.assertIn("b500", prompt)  # min raise-to
        self.assertIn("Made hand: preflop", prompt)
        self.assertIn("f, c, b500", prompt)
        self.assertIn("Required equity (pot odds): 0.333", prompt)


class TestLLMPayloadShape(unittest.TestCase):
    def test_chat_template_kwargs_forwarded(self):
        client = LocalLLMClient(
            "http://127.0.0.1:9800", "inkling", reasoning_effort="low"
        )
        seen: dict[str, Any] = {}

        def fake_post(path, payload):
            seen.update(payload, path=path)
            return {
                "choices": [
                    {
                        "message": {
                            "content": '{"action": "k"}',
                            "reasoning_content": "chain of thought",
                        }
                    }
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 5},
            }

        client._post_json = fake_post  # type: ignore[method-assign]
        content, reasoning_content, p, c, _ = client.chat("hi")
        self.assertEqual(content, '{"action": "k"}')
        self.assertEqual(reasoning_content, "chain of thought")
        self.assertEqual(seen["reasoning_effort"], "low")
        self.assertEqual(
            seen["chat_template_kwargs"],
            {"enable_thinking": True, "reasoning_effort": "low"},
        )
        # reasoning_effort=none disables thinking in the template kwargs.
        client_none = LocalLLMClient(
            "http://127.0.0.1:9800", "inkling", reasoning_effort="none"
        )
        client_none._post_json = fake_post  # type: ignore[method-assign]
        client_none.chat("hi")
        self.assertEqual(
            seen["chat_template_kwargs"],
            {"enable_thinking": False, "reasoning_effort": "none"},
        )


if __name__ == "__main__":
    unittest.main()
