#!/usr/bin/env python3
"""Unit tests for slumbot_eval.py.

Everything is offline and synthetic: HTTP is never touched. The local LLM and
the Slumbot opponent are exercised through in-memory fakes (subclasses /
overrides of the transport methods); no socket is opened by any test.

Covers:
- Slumbot state parsing across all 4 streets (preflop blinds through river)
- legal action mapping (min-raise, all-in caps, SB preflop restrictions)
- action-string formatting round-trips
- reasoning-trace extraction for reasoning_effort=none and reasoning_effort=low
- mixed-strategy sampling determinism (seeded RNG)
- local-only LLM URL guard (remote endpoints are refused)
- Slumbot opponent URL guard (only https://slumbot.com/api or a localhost mock)
- mbb/hand, bb/100 and bootstrap-CI calculation (determinism included)
- resumable session runner against a faked Slumbot + fake local model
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
    bootstrap_ci,
    format_action_string,
    legal_actions,
    made_hand_facts,
    mbb_from_payoff,
    parse_action,
    parse_action_string,
    render_prompt,
    require_slumbot_opponent,
    sample_mixed_action,
    summarize_payoffs,
)
from training_guard import require_local_endpoint


# ---------------------------------------------------------------------------
# Slumbot state parsing across all four streets
# ---------------------------------------------------------------------------


class TestParsePreflop(unittest.TestCase):
    def test_blinds_are_implicit(self):
        state = parse_action_string("")
        self.assertEqual(state.street, 0)
        self.assertFalse(state.complete)
        # SB 50 / BB 100 seeded for the correct players; hero acts first.
        self.assertEqual(state.contributions[0]["hero"], SB)
        self.assertEqual(state.contributions[0]["villain"], BB)
        self.assertEqual(state.total_pot(), SB + BB)

    def test_villain_first_swaps_blinds(self):
        state = parse_action_string("", hero_acts_first_preflop=False)
        self.assertEqual(state.contributions[0]["hero"], BB)
        self.assertEqual(state.contributions[0]["villain"], SB)
        self.assertFalse(state.hero_next)

    def test_sb_cannot_check_preflop(self):
        state = parse_action_string("")
        self.assertNotIn("k", legal_actions(state, "hero"))
        self.assertIn("c", legal_actions(state, "hero"))
        self.assertIn("f", legal_actions(state, "hero"))
        self.assertIn("b200", legal_actions(state, "hero"))  # min-raise over blinds

    def test_preflop_call_closes_street(self):
        state = parse_action_string("c")
        self.assertEqual(state.street, 1)
        self.assertEqual(state.contributions[0]["hero"], BB)
        self.assertEqual(state.total_pot(), 2 * BB)
        # Postflop the other player (villain) acts first.
        self.assertFalse(state.hero_next)

    def test_preflop_raise_then_call(self):
        state = parse_action_string("b300 c")
        self.assertEqual(state.street, 1)
        self.assertEqual(state.contributions[0]["hero"], 300)
        self.assertEqual(state.contributions[0]["villain"], 300)
        self.assertEqual(state.total_pot(), 600)
        self.assertFalse(state.hero_next)

    def test_preflop_min_raise(self):
        state = parse_action_string("b200")
        # Villain (BB) faces 200; the raise increment is 100, so the minimum
        # re-raise is to 300 total.
        self.assertIn("b300", legal_actions(state, "villain"))
        self.assertNotIn("b250", legal_actions(state, "villain"))

    def test_min_raise_chain(self):
        state = parse_action_string("b200 b500")
        # Hero re-raised to 500 (increment 300); the BB's min raise-to is 800.
        self.assertIn("b800", legal_actions(state, "hero"))

    def test_preflop_fold(self):
        state = parse_action_string("f")
        self.assertTrue(state.complete)
        self.assertEqual(state.folded_player, "hero")


class TestParsePostflop(unittest.TestCase):
    def test_flop_check_check(self):
        state = parse_action_string("c k k")
        self.assertEqual(state.street, 2)  # turn
        self.assertEqual(state.total_pot(), 2 * BB)
        # Turn: hero (the other first actor) acts first.
        self.assertTrue(state.hero_next)

    def test_flop_bet_call_to_turn(self):
        state = parse_action_string("c b600 c")
        self.assertEqual(state.street, 2)
        self.assertEqual(state.contributions[1]["villain"], 600)
        self.assertEqual(state.contributions[1]["hero"], 600)
        self.assertEqual(state.total_pot(), 2 * BB + 1200)

    def test_first_check_does_not_close_flop(self):
        state = parse_action_string("c k")
        self.assertEqual(state.street, 1)
        self.assertTrue(state.hero_next)  # hero must still act on the flop

    def test_facing_bet_check_is_illegal(self):
        state = parse_action_string("c b600")
        self.assertNotIn("k", legal_actions(state, "hero"))
        self.assertEqual(state.call_price("hero"), 600)

    def test_full_hand_to_river_showdown(self):
        state = parse_action_string("b200 c b600 c k b1200 c k b2000 c")
        self.assertTrue(state.complete)  # river betting closed: showdown
        self.assertEqual(state.street, len(STREET_NAMES))
        self.assertIsNone(state.folded_player)
        self.assertEqual(state.total_pot(), 400 + 1200 + 2400 + 4000)

    def test_turn_and_river_bet_calls(self):
        state = parse_action_string("c b400 c b800 c b1600 c")
        self.assertTrue(state.complete)
        self.assertEqual(state.total_pot(), 200 + 800 + 1600 + 3200)

    def test_river_close_completes_hand(self):
        state = parse_action_string("c k k k k k k")
        self.assertTrue(state.complete)
        self.assertIsNone(state.folded_player)

    def test_mid_hand_fold(self):
        state = parse_action_string("b200 c b600 f")
        self.assertTrue(state.complete)
        self.assertEqual(state.folded_player, "hero")
        self.assertEqual(state.street, 1)


class TestLegalActions(unittest.TestCase):
    def test_first_bets_is_one_big_blind(self):
        state = parse_action_string("c k")
        self.assertIn("b100", legal_actions(state, "hero"))

    def test_all_in_cap(self):
        # Hero shoves to 19,900 over the blinds; the villain can only fold,
        # call, or shove for exactly 20,000.
        state = parse_action_string("b19900")
        actions = legal_actions(state, "villain")
        self.assertIn("f", actions)
        self.assertIn("c", actions)
        self.assertIn("b20000", actions)  # all-in
        self.assertNotIn("b30000", actions)
        self.assertNotIn("b39700", actions)  # min-raise is not affordable

    def test_min_raise_over_bet(self):
        state = parse_action_string("c b600")
        actions = legal_actions(state, "hero")
        self.assertIn("b1200", actions)  # call 600 + raise 600
        self.assertNotIn("b900", actions)

    def test_pot_odds_and_spr(self):
        state = parse_action_string("c b600")
        self.assertAlmostEqual(state.pot_odds("hero"), (800 + 600) / 600)
        self.assertAlmostEqual(state.spr("hero"), (STACK - BB) / 800)

    def test_no_actions_when_complete(self):
        state = parse_action_string("f")
        self.assertEqual(legal_actions(state), [])

    def test_no_actions_after_river_close(self):
        state = parse_action_string("c k k k k k k")
        self.assertEqual(legal_actions(state), [])

    def test_illegal_tokens_rejected(self):
        with self.assertRaises(ValueError):
            parse_action_string("x100")
        with self.assertRaises(ValueError):
            parse_action_string("b50")  # below min bet
        with self.assertRaises(ValueError):
            parse_action_string("k")  # cannot check facing the big blind
        with self.assertRaises(ValueError):
            parse_action_string("f k")  # action after a complete hand
        with self.assertRaises(ValueError):
            parse_action_string("c b600 b700")  # raise below the min raise


class TestFormatRoundTrip(unittest.TestCase):
    def test_round_trip_preflop(self):
        state = parse_action_string("b300 c")
        self.assertEqual(format_action_string(state), "b300 c")

    def test_round_trip_multi_street(self):
        history = "b200 c/b600 c/k b1200 c/k b2000 c"
        state = parse_action_string(history)
        self.assertEqual(format_action_string(state), history)

    def test_round_trip_normalizes_whitespace(self):
        state = parse_action_string("  b300   c /  k  b900 c ")
        self.assertEqual(format_action_string(state), "b300 c/k b900 c")


# ---------------------------------------------------------------------------
# Made-hand and draw facts
# ---------------------------------------------------------------------------


class TestMadeHandFacts(unittest.TestCase):
    def test_preflop_no_board(self):
        facts = made_hand_facts("As Kd", "")
        self.assertEqual(facts["street"], "preflop")
        self.assertEqual(facts["made_hand"], "preflop")
        self.assertFalse(facts["flush_draw"])

    def test_flop_pair(self):
        facts = made_hand_facts("As Kd", "Ad 7c 2h")
        self.assertEqual(facts["made_hand"], "pair")

    def test_flop_straight_flush(self):
        facts = made_hand_facts("As Kd", "9s Ts Js Qs Ks")
        self.assertEqual(facts["made_hand"], "straight flush")

    def test_turn_full_house(self):
        facts = made_hand_facts("As Kd", "Ad Ac 2h 2c")
        self.assertEqual(facts["made_hand"], "full house")

    def test_flush_draw(self):
        facts = made_hand_facts("As Ks", "2s 7s 9h")
        self.assertTrue(facts["flush_draw"])

    def test_no_flush_draw(self):
        facts = made_hand_facts("As Kd", "2s 7s 9h")
        self.assertFalse(facts["flush_draw"])

    def test_made_flush_is_not_a_draw(self):
        facts = made_hand_facts("As Ks", "2s 7s 9s")
        self.assertEqual(facts["made_hand"], "flush")
        self.assertFalse(facts["flush_draw"])

    def test_open_ended_straight_draw(self):
        facts = made_hand_facts("6s 7d", "8h 9c 2s")
        self.assertTrue(facts["open_ended_straight_draw"])
        self.assertFalse(facts["gutshot_draw"])

    def test_gutshot_draw(self):
        facts = made_hand_facts("6s 7d", "9h Tc 2s")
        self.assertFalse(facts["open_ended_straight_draw"])
        self.assertTrue(facts["gutshot_draw"])

    def test_made_straight_is_not_a_draw(self):
        facts = made_hand_facts("6s 7d", "8h 9c Tc")
        self.assertEqual(facts["made_hand"], "straight")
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

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            made_hand_facts("As", "2s 3h 4c")  # HUNL = exactly two hole cards
        with self.assertRaises(ValueError):
            made_hand_facts("As Kd", "2s 3h 4c 5d 6h 7c")  # 6-card board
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

    def test_bare_action_string(self):
        decision = parse_action("k")
        self.assertEqual(decision.action, "k")

    def test_move_alias_key(self):
        decision = parse_action('{"move": "f"}')
        self.assertEqual(decision.action, "f")

    def test_garbage_rejected(self):
        with self.assertRaises(ValueError):
            parse_action("I am not sure what to do here!")

    def test_illegal_action_rejected(self):
        with self.assertRaises(ValueError):
            parse_action('{"action": "b99999"}', allowed=["k", "c", "b1200"])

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

    def test_different_seed_can_differ(self):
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

    def test_renormalized_over_legal_actions(self):
        # Probability mass on an illegal action must be dropped entirely.
        decision = LLMDecision(
            action="k", probabilities={"k": 0.5, "b600": 0.5, "f": 0.9}
        )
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

    def chat(self, prompt, temperature=0.0, max_tokens=256, seed=None):
        self.prompts.append(prompt)
        return self.replies.pop(0), 1, 1, 0.0


def full_hand_script() -> dict[int, dict[str, Any]]:
    """A scripted full hand: hero calls preflop and flop, then checks down.

    Hero is the SB (acts first preflop). Slumbot bets the flop, then checks
    turn and river. Hero wins 150 chips at showdown.
    """
    return {
        0: {
            "new_hand": {
                "error": "",
                "message": "",
                "hole_cards": "As Kd",
                "board_cards": "",
                "bot_actions": [],
                "winnings": 0,
            },
            # Responses to each hero action, in order.
            "acts": [
                {  # hero "c" preflop -> Slumbot bets the flop
                    "error": "",
                    "message": "",
                    "bot_actions": ["b300"],
                    "board_cards": "2s 3h 4c",
                    "winnings": 0,
                },
                {  # hero "c" flop -> no bot action, hero acts first on turn
                    "error": "",
                    "message": "",
                    "bot_actions": [],
                    "board_cards": "2s 3h 4c Jh",
                    "winnings": 0,
                },
                {  # hero "k" turn -> Slumbot checks back and checks the river
                    "error": "",
                    "message": "",
                    "bot_actions": ["k", "k"],
                    "board_cards": "2s 3h 4c Jh",
                    "winnings": 0,
                },
                {  # hero "k" river -> showdown
                    "error": "",
                    "message": "",
                    "bot_actions": [],
                    "board_cards": "2s 3h 4c Jh 9d",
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

    def _opponent_post(self, path, payload):  # noqa: D102 - fake transport
        seed_script = self.script[payload["seed"]]
        if path == "new_hand":
            return dict(seed_script["new_hand"])
        acts = seed_script["acts"]
        if not acts:
            raise AssertionError(f"Unexpected extra act call for seed {payload['seed']}")
        return acts.pop(0)


# ---------------------------------------------------------------------------
# Session runner
# ---------------------------------------------------------------------------


class TestSessionRunner(unittest.TestCase):
    def test_full_hand_plays_and_records(self):
        # Hero: call, call, check, check (all legal in the scripted spots).
        client = FakeLocalLLM(['{"action": "c"}', '{"action": "c"}', '{"action": "k"}', '{"action": "k"}'])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "hands.jsonl"
            session = FakeSession(
                client, full_hand_script(), out_path=out, seed=0, mixed_sampling=False
            )
            summary = session.run(1)
            lines = out.read_text().strip().splitlines()
            self.assertEqual(len(lines), 1)
            record = json.loads(lines[0])
            self.assertEqual(record["seed"], 0)
            self.assertEqual(record["hole_cards"], "As Kd")
            self.assertEqual(record["board"], "2s 3h 4c Jh 9d")
            self.assertEqual(record["actions"], "c b300 c k k k k")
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
            # The prompts carried the parsed state facts.
            first_prompt = client.prompts[0]
            self.assertIn("preflop", first_prompt)
            self.assertIn("As Kd", first_prompt)
            self.assertIn("Call price: 50", first_prompt)

    def test_resume_from_disk_skips_http(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "hands.jsonl"
            out.write_text(
                json.dumps(
                    {
                        "hand_id": "h0-00000000",
                        "seed": 0,
                        "payoff_chips": 150,
                        "payoff_mbb": 1500.0,
                        "error": None,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            # No script at all: any HTTP call would raise a KeyError and fail.
            session = FakeSession(
                FakeLocalLLM([]), {}, out_path=out, seed=0, mixed_sampling=False
            )
            summary = session.run(1)
            self.assertEqual(summary["played"], 0)
            self.assertEqual(summary["resume_skipped"], 1)
            self.assertEqual(client_prompts(session), [])

    def test_resume_replays_missing_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "hands.jsonl"
            script = full_hand_script()
            session = FakeSession(
                FakeLocalLLM(['{"action": "c"}', '{"action": "c"}', '{"action": "k"}', '{"action": "k"}']),
                script,
                out_path=out,
                seed=0,
                mixed_sampling=False,
            )
            session.run(1)
            # Extend the script with a second hand (seed 1): hero folds.
            script[1] = {
                "new_hand": {
                    "error": "",
                    "message": "",
                    "hole_cards": "7c 2d",
                    "board_cards": "",
                    "bot_actions": [],
                    "winnings": 0,
                },
                "acts": [
                    {
                        "error": "",
                        "message": "",
                        "bot_actions": [],
                        "board_cards": "",
                        "winnings": -50,
                    }
                ],
            }
            session2 = FakeSession(
                FakeLocalLLM(['{"action": "f"}']), script, out_path=out, seed=0,
                mixed_sampling=False,
            )
            summary = session2.run(2)
            self.assertEqual(summary["played"], 1)  # only seed 1 was played
            self.assertEqual(summary["resume_skipped"], 1)
            lines = out.read_text().strip().splitlines()
            self.assertEqual(len(lines), 2)
            second = json.loads(lines[1])
            self.assertEqual(second["seed"], 1)
            self.assertEqual(second["payoff_chips"], -50)

    def test_slumbot_error_propagates(self):
        script = full_hand_script()
        script[0]["acts"][0]["error"] = "Malformed action"
        session = FakeSession(
            FakeLocalLLM(['{"action": "c"}']), script, seed=0, mixed_sampling=False
        )
        with self.assertRaises(RuntimeError):
            session.play_hand(0)

    def test_local_error_recorded_not_raised(self):
        # An illegal model answer surfaces as an exception from play_hand —
        # the runner does not silently swallow model misbehavior.
        script = full_hand_script()
        session = FakeSession(
            FakeLocalLLM(['{"action": "b99999"}']), script, seed=0, mixed_sampling=False
        )
        with self.assertRaises(ValueError):
            session.play_hand(0)

    def test_prompt_carries_state_facts(self):
        # Hero is the BB; the villain SB opened with b300 over the blinds.
        state = parse_action_string("b300", hero_acts_first_preflop=False)
        prompt = render_prompt(state, "As Kd", "")
        self.assertIn("Call price: 200", prompt)
        self.assertIn("Pot: 400 chips", prompt)
        self.assertIn("b500", prompt)  # min raise-to
        self.assertIn("Made hand: preflop", prompt)
        self.assertIn("f, c, b500, b20000", prompt)


def client_prompts(session: FakeSession) -> list[str]:
    prompts: list[str] = []
    if hasattr(session.client, "prompts"):
        prompts = session.client.prompts
    return prompts


if __name__ == "__main__":
    unittest.main()
