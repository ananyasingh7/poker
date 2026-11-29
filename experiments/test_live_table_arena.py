"""Offline tests for the live human-vs-Inkling arena (Phase 3).

Everything runs locally only: the OpenAI-compatible endpoint used by the
Inkling client is mocked with a real HTTPServer bound to 127.0.0.1 on an
ephemeral port, so the local-endpoint cost guard stays exercised end-to-end
while zero external calls happen.
"""

from contextlib import contextmanager
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, str(Path(__file__).resolve().parent))

import live_table_arena as arena_mod  # noqa: E402
from live_table_arena import (  # noqa: E402
    Arena,
    ArenaConfig,
    HUDTracker,
    InklingClient,
    JSONLHandLogger,
    LegalActionError,
    Seat,
    ScriptedOpponent,
    Table,
    build_web_server,
    card_str,
    evaluate_hand,
    extract_json_object,
    hand_to_pokerstars,
    make_deck,
    parse_card,
    write_summary_and_report,
)
from training_guard import require_local_endpoint  # noqa: E402


def C(text):
    """Parse 'As 2d ...' into card tuples."""
    return [parse_card(t) for t in text.split()]


# ---------------------------------------------------------------------------
# Hand evaluator
# ---------------------------------------------------------------------------

class HandEvaluatorTests(unittest.TestCase):
    def test_all_nine_categories(self):
        cases = [
            ("As Ks Qs Js Ts", 8, (14,)),                    # royal flush
            ("9h Th Jh Qh Kh", 8, (13,)),                    # straight flush
            ("7s 7h 7d 7c 2s", 7, (7, 2)),                   # quads
            ("7s 7h 7d 2c 2s", 6, (7, 2)),                   # full house
            ("Ah Kh 9h 5h 3h", 5, (14, 13, 9, 5, 3)),        # flush
            ("9h Td Jc Qs Kh", 4, (13,)),                    # straight
            ("9s 9h 9d Kc 2s", 3, (9, 13, 2)),               # trips
            ("Ah Ac 9d 9c Ks", 2, (14, 9, 13)),              # two pair
            ("Ah Ac 9d 6c 2s", 1, (14, 9, 6, 2)),            # pair
            ("Ah Kd 9c 5h 2s", 0, (14, 13, 9, 5, 2)),        # high card
        ]
        for text, cat, tb in cases:
            with self.subTest(hand=text):
                self.assertEqual(evaluate_hand(C(text)), (cat, tb))

    def test_wheel_straight(self):
        # A-2-3-4-5 is a five-high straight, not an ace-high one.
        self.assertEqual(evaluate_hand(C("Ah 2d 3c 4s 5h")), (4, (5,)))
        # ...and it loses to a six-high straight.
        wheel = evaluate_hand(C("Ah 2d 3c 4s 5h"))
        six = evaluate_hand(C("2h 3d 4c 5s 6h"))
        self.assertLess(wheel, six)
        # Wheel straight flush.
        self.assertEqual(evaluate_hand(C("Ah 2h 3h 4h 5h")), (8, (5,)))

    def test_kickers_and_ties(self):
        # Pair kickers.
        ace_king = evaluate_hand(C("Ah Ac Kd 9c 2s"))
        ace_queen = evaluate_hand(C("Ah Ac Qd 9c 2s"))
        self.assertGreater(ace_king, ace_queen)
        # Two pair kickers.
        self.assertGreater(
            evaluate_hand(C("Ah Ac 9d 9c Ks")),
            evaluate_hand(C("Ah Ac 9d 9c Qs")))
        # Identical hand values compare equal (play the board).
        self.assertEqual(
            evaluate_hand(C("Ah Kd Qd Jd Td")),
            evaluate_hand(C("As Kc Qc Jc Tc")))
        # Flush beats straight; straight beats trips.
        self.assertGreater(evaluate_hand(C("Ah Kh 9h 5h 3h")),
                           evaluate_hand(C("9h Td Jc Qs Kh")))
        self.assertGreater(evaluate_hand(C("9h Td Jc Qs Kh")),
                           evaluate_hand(C("9s 9h 9d Kc 2s")))

    def test_seven_card_selection(self):
        # Two pair out of 7 cards.
        cat, tb = evaluate_hand(C("As Ks Ah Kh Qh 2c 3d"))
        self.assertEqual((cat, tb), (2, (14, 13, 12)))
        # Full house out of 7 cards.
        cat, tb = evaluate_hand(C("2s 2d 2h 7c 7d 9c Kd"))
        self.assertEqual((cat, tb), (6, (2, 7)))
        # Quads out of 7 cards with the best kicker chosen.
        cat, tb = evaluate_hand(C("9s 9d 9h 9c 2c 3d Kh"))
        self.assertEqual((cat, tb), (7, (9, 13)))
        # Board plays: everyone plays the board straight.
        board = C("Ah Kd Qd Jd Td")
        self.assertEqual(evaluate_hand(C("2c 3c") + board), (4, (14,)))
        # As Ks over the board is still an ace-high straight (no flush),
        # and it beats the bare-board straight via... it doesn't: equal.
        self.assertEqual(evaluate_hand(C("As Ks") + board), (4, (14,)))


# ---------------------------------------------------------------------------
# Side pots & all-in settlement
# ---------------------------------------------------------------------------

def _rigged_table(contribs, stacks, board="Ah 7d 8c 9h 2s", holes=None,
                  button=0):
    seats = [Seat(name=name) for name in ("p1", "p2", "p3")]
    table = Table(seats, small_blind=50, big_blind=100, rng=None, button=button)
    table.board = C(board)
    table.street = "complete"
    table.stat_events = {i: set() for i in range(3)}
    for i, seat in enumerate(seats):
        seat.folded = False
        seat.all_in = False
        seat.total_contrib = contribs[i]
        seat.stack = stacks[i]
    table.hole = None
    if holes:
        for i, hole in enumerate(holes):
            seats[i].hole = C(hole)
    return table


class SidePotTests(unittest.TestCase):
    def test_side_pot_short_stack_wins_only_main_pot(self):
        # A contributed 300 (all-in), B and C 500 each.
        # Main pot 300x3=900 (all eligible); side pot 200x2=400 (B, C).
        # A has the best hand (J-high straight) -> wins only the main pot;
        # B (T-high straight) beats C (pair of aces) for the side pot.
        table = _rigged_table(
            contribs=[300, 500, 500], stacks=[0, 0, 4500],
            holes=["Jh Th", "6c Td", "Ac Kc"])
        table._showdown()
        stacks = {s.name: s.stack for s in table.seats}
        self.assertEqual(stacks["p1"], 900)
        self.assertEqual(stacks["p2"], 400)
        self.assertEqual(stacks["p3"], 4500)
        self.assertTrue(table.hand_over)

    def test_split_pot_with_odd_chip_to_earliest_after_button(self):
        # Board plays for the two non-folded players: pot 303 (101 x 3)
        # splits between p1 and p3 with 1 odd chip (151 + 152).
        table = _rigged_table(
            contribs=[101, 101, 101], stacks=[0, 0, 399],
            board="Ah Kd Qd Jd Tc", button=0)
        table.seats[2].folded = True   # p3 folded after contributing
        table._showdown()
        stacks = {s.name: s.stack for s in table.seats}
        # Winner order after the button: p2, p1 -> p2 (seat 1) gets the
        # odd chip.
        self.assertEqual(stacks["p1"], 151)
        self.assertEqual(stacks["p2"], 152)
        self.assertEqual(stacks["p3"], 399)

    def test_fold_win_returns_uncalled_bet(self):
        seats = [Seat(name="a"), Seat(name="b")]
        table = Table(seats, small_blind=50, big_blind=100, button=0)
        table.start_hand()
        table.street = "river"
        seats[0].total_contrib = 1000
        seats[1].total_contrib = 400
        seats[1].folded = True
        seats[0].stack = 9000
        seats[1].stack = 9100
        table._finish_fold_win()
        # 600 uncalled returned to a; a wins the 800 pot.
        self.assertEqual(seats[0].stack, 9000 + 600 + 800)
        self.assertEqual(seats[1].stack, 9100)

    def test_side_pot_layering_with_folded_middle_stack(self):
        # Folded player with a mid-sized contribution; two all-ins remain.
        seats = [Seat(name="a"), Seat(name="b"), Seat(name="c")]
        table = Table(seats, small_blind=50, big_blind=100, button=0)
        table.board = C("2c 3c 4c 5c 6c")
        table.street = "complete"
        table.stat_events = {i: set() for i in range(3)}
        table.seats[0].hole = C("Ac Kc")   # straight flush -> wins all
        table.seats[1].hole = C("Ah Ad")   # aces (folded already)
        table.seats[2].hole = C("Kh Qd")   # high card
        table.seats[0].folded = False
        table.seats[1].folded = True
        table.seats[2].folded = False
        table.seats[0].total_contrib = 200
        table.seats[1].total_contrib = 400
        table.seats[2].total_contrib = 400
        table.seats[0].stack = 0
        table.seats[1].stack = 0
        table.seats[2].stack = 0
        table._showdown()
        pots = table._build_side_pots(table.active_seats())
        # Layer 1: 200 x 3 = 600 (a,c eligible); layer 2: 200 x 2 = 400.
        self.assertEqual(pots, [(600, [0, 2]), (400, [2])])


# ---------------------------------------------------------------------------
# Legal action validation
# ---------------------------------------------------------------------------

class LegalActionTests(unittest.TestCase):
    def _hu_table(self, stacks=(10000, 10000)):
        seats = [Seat(name="hero", stack=stacks[0]),
                 Seat(name="Inkling", stack=stacks[1])]
        table = Table(seats, small_blind=50, big_blind=100, button=0)
        table.start_hand()
        return table

    def test_not_your_turn(self):
        table = self._hu_table()
        # Preflop both seats owe action (SB first); after the SB acts, the
        # SB may not act again until responded to.
        table.apply_action(0, "call")
        with self.assertRaises(LegalActionError):
            table.legal_actions(0)
        with self.assertRaises(LegalActionError):
            table.apply_action(0, "raise", 300)

    def test_cannot_fold_when_check_is_free(self):
        table = self._hu_table()
        # Big blind (seat 1) faces no raise after limping is impossible to
        # fold for zero; get there by having seat 0 call then seat 1 acts.
        table.apply_action(0, "call")  # hero completes to 100
        # Inkling (BB) now has the option: check is legal, fold is not.
        legal = table.legal_actions(1)
        self.assertTrue(legal["check"])
        self.assertFalse(legal["fold"])
        with self.assertRaises(LegalActionError):
            table.apply_action(1, "fold")

    def test_cannot_check_facing_a_bet(self):
        table = self._hu_table()
        table.apply_action(0, "raise", 300)
        legal = table.legal_actions(1)
        self.assertFalse(legal["check"])
        self.assertEqual(legal["call"], 200)
        with self.assertRaises(LegalActionError):
            table.apply_action(1, "check")

    def test_opening_bet_minimum_is_one_big_blind(self):
        table = self._hu_table()
        table.apply_action(0, "call")
        table.apply_action(1, "check")  # preflop closes
        self.assertEqual(table.street, "flop")
        # Inkling is first to act postflop in HU.
        legal = table.legal_actions(1)
        lo, hi = legal["bet"]
        self.assertEqual(lo, 100)  # one big blind
        with self.assertRaises(LegalActionError):
            table.apply_action(1, "bet", 99)
        table.apply_action(1, "bet", 100)  # exactly min bet is fine
        self.assertEqual(table.current_bet, 100)

    def test_raise_must_exceed_current_bet(self):
        table = self._hu_table()
        table.apply_action(0, "raise", 300)
        with self.assertRaises(LegalActionError):
            table.apply_action(1, "raise", 100)  # just a call size
        with self.assertRaises(LegalActionError):
            table.apply_action(1, "raise", 300)  # no raise at all

    def test_min_raise_ladder(self):
        table = self._hu_table()
        table.apply_action(0, "raise", 300)   # 2bb+ open -> ladder 200
        legal = table.legal_actions(1)
        lo, hi = legal["raise"]
        self.assertEqual(lo, 500)  # 300 + 200 min raise increment
        table.apply_action(1, "raise", 700)   # increment 400 -> new ladder
        legal = table.legal_actions(0)
        lo, _hi = legal["raise"]
        self.assertEqual(lo, 1100)  # 700 + 400
        with self.assertRaises(LegalActionError):
            table.apply_action(0, "raise", 1099)

    def test_short_allin_raise_allowed_and_caps_already_acted(self):
        seats = [Seat(name="hero", stack=10000),
                 Seat(name="Inkling", stack=450)]
        table = Table(seats, small_blind=50, big_blind=100, button=0,
                      stack_mode="cash")
        table.start_hand()
        table.apply_action(0, "raise", 300)  # hero (SB) opens 300
        # Inkling (BB, 350 behind + 100 posted) can only shove to 450,
        # which is below the min raise-to of 500.
        legal = table.legal_actions(1)
        self.assertEqual(legal["raise"], (450, 450))
        table.apply_action(1, "allin")  # short all-in raise to 450
        self.assertTrue(table.seats[1].all_in)
        # Hero already acted: may only call or fold, not re-raise.
        legal = table.legal_actions(0)
        self.assertIsNone(legal["raise"])
        self.assertEqual(legal["call"], 150)
        table.apply_action(0, "call")
        # Both hands run out to showdown with a 900 pot.
        self.assertTrue(table.hand_over)
        self.assertEqual(table.pot_total(), 900)

    def test_call_short_allin(self):
        seats = [Seat(name="hero", stack=10000),
                 Seat(name="Inkling", stack=260)]
        table = Table(seats, small_blind=50, big_blind=100, button=0,
                      stack_mode="cash")
        table.start_hand()
        table.apply_action(0, "raise", 1000)
        legal = table.legal_actions(1)
        self.assertIsNone(legal["call"])       # cannot fully call 900
        self.assertEqual(legal["call_allin"], 160)  # all that is left
        table.apply_action(1, "call")  # canonical call -> capped all-in
        self.assertTrue(table.seats[1].all_in)
        self.assertEqual(table.seats[1].total_contrib, 260)
        # Hero may not act again (only one opponent, betting closed) ->
        # runout to showdown with uncalled 740 returned to hero.
        self.assertTrue(table.hand_over)
        self.assertEqual(table.seats[0].total_contrib, 260)
        # Chips are conserved: 10000 + 260 all counted at the end.
        self.assertEqual(
            sum(s.stack for s in table.seats), 10000 + 260)

    def test_unknown_action_rejected(self):
        table = self._hu_table()
        with self.assertRaises(LegalActionError):
            table.apply_action(0, "minraise-please")


# ---------------------------------------------------------------------------
# HUD tracker
# ---------------------------------------------------------------------------

class HUDTrackerTests(unittest.TestCase):
    def test_sliding_window_stats(self):
        hud = HUDTracker()
        hud.update("hero", {"vpip", "pfr", "threebet", "threebet_opp",
                            "cbet", "cbet_opp", "saw_flop", "wtsd",
                            "river_face", "river_fold", "bet"})
        hud.update("hero", {"vpip", "saw_flop"})
        hud.update("hero", {"vpip", "pfr", "saw_flop", "call"})
        stats = hud.stats("hero")
        self.assertEqual(stats["hands"], 3)
        self.assertEqual(stats["vpip"], 100.0)       # 3/3
        self.assertAlmostEqual(stats["pfr"], 66.7)   # 2/3
        self.assertEqual(stats["threebet"], 100.0)   # 1/1 opportunity
        self.assertEqual(stats["cbet"], 100.0)       # 1/1 opportunity
        self.assertAlmostEqual(stats["wtsd"], 33.3)  # 1/3 saw flop
        self.assertEqual(stats["river_fold_to_bet"], 100.0)  # 1/1 face
        self.assertEqual(stats["af"], 1.0)           # 1 agg / 1 call

    def test_af_undefined_without_calls(self):
        hud = HUDTracker()
        hud.update("ink", {"vpip", "pfr", "saw_flop", "bet"})
        self.assertIsNone(hud.stats("ink")["af"])

    def test_zero_denominators_are_zero(self):
        hud = HUDTracker()
        hud.update("x", set())
        stats = hud.stats("x")
        for key in ("vpip", "pfr", "threebet", "cbet", "wtsd",
                    "river_fold_to_bet"):
            self.assertEqual(stats[key], 0.0)


# ---------------------------------------------------------------------------
# Endpoint guard (cost safety)
# ---------------------------------------------------------------------------

class EndpointGuardTests(unittest.TestCase):
    def test_remote_endpoints_rejected(self):
        for url in ("http://api.openai.com/v1", "http://example.com:8000",
                    "https://openrouter.ai/v1", "http://10.0.0.5:8000"):
            with self.subTest(url=url):
                with self.assertRaises(RuntimeError):
                    InklingClient(url, "inkling:free")
                with self.assertRaises(RuntimeError):
                    require_local_endpoint(url)

    def test_loopback_endpoints_accepted(self):
        for url in ("http://127.0.0.1:8000", "http://localhost:8000",
                    "http://[::1]:8000"):
            client = InklingClient(url, "inkling:free", timeout=1)
            self.assertEqual(client.endpoint, url.rstrip("/"))

    def test_arena_rejects_remote_endpoint(self):
        config = ArenaConfig(endpoint="http://api.openai.com/v1")
        with self.assertRaises(RuntimeError):
            Arena(config)

    def test_empty_model_rejected(self):
        with self.assertRaises(RuntimeError):
            InklingClient("http://127.0.0.1:8000", "   ")


# ---------------------------------------------------------------------------
# JSON extraction
# ---------------------------------------------------------------------------

class ExtractJsonTests(unittest.TestCase):
    def test_plain_fenced_and_think_wrapped(self):
        obj = {"action": "raise", "amount": 300}
        text = json.dumps(obj)
        self.assertEqual(extract_json_object(text), obj)
        self.assertEqual(
            extract_json_object(f"```json\n{text}\n```"), obj)
        self.assertEqual(
            extract_json_object(
                f"<think>consider flush.</think>\n{text}"), obj)
        self.assertIsNone(extract_json_object("<think>{}</think> no answer"))
        self.assertIsNone(extract_json_object(""))


# ---------------------------------------------------------------------------
# Mock loopback OpenAI server
# ---------------------------------------------------------------------------

class _MockOpenAIHandler(BaseHTTPRequestHandler):
    delay = 0.0
    content = '{"action": "call", "amount": 0, "rationale": "test"}'

    def log_message(self, *args):
        pass

    def do_POST(self):
        if _MockOpenAIHandler.delay:
            time.sleep(_MockOpenAIHandler.delay)
        length = int(self.headers.get("Content-Length") or 0)
        try:
            json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self.send_response(400)
            self.end_headers()
            return
        body = json.dumps({
            "id": "mock", "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant",
                                     "content": _MockOpenAIHandler.content}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5,
                      "total_tokens": 15},
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@contextmanager
def mock_openai_server(delay=0.0, content=None):
    _MockOpenAIHandler.delay = delay
    if content is not None:
        _MockOpenAIHandler.content = content
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def drive_arena(arena: Arena, hands: int, max_steps: int = 20000) -> None:
    """Automated hero policy: never fold, call/check to keep hands moving."""
    steps = 0
    arena.next_hand()
    while arena.hands_played < hands and steps < max_steps:
        steps += 1
        if arena.table.hand_over:
            arena.next_hand()
            continue
        turn = arena.table.next_to_act()
        if turn is None:
            raise AssertionError(
                f"stuck: street={arena.table.street} "
                f"needs_action={sorted(arena.table.needs_action)}")
        if turn == arena.hero_idx:
            legal = arena.table.legal_actions(arena.hero_idx)
            if legal.get("call"):
                arena.apply_hero_action("call")
            elif legal.get("call_allin"):
                arena.apply_hero_action("call_allin")
            else:
                arena.apply_hero_action("check")
            continue
        arena.step()
    if arena.hands_played < hands:
        raise AssertionError(
            f"arena did not reach {hands} hands within {max_steps} steps")


class LiveMatchTests(unittest.TestCase):
    def _arena(self, endpoint, seats=("human", "inkling"), seed=7,
               out_dir=None, hands_config=None):
        config = ArenaConfig(
            seat_kinds=list(seats), seed=seed, endpoint=endpoint,
            model="Inkling-2-Mini:peft:65536:free",
            decision_timeout=5.0, out_dir=out_dir or "results/test_arena")
        arena = Arena(config)
        if out_dir:
            arena.open_log(Path(out_dir) / "session.jsonl")
        return arena

    def test_hunl_match_completes_with_telemetry(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock_openai_server() as endpoint:
            arena = self._arena(endpoint, out_dir=tmp)
            self.addCleanup(lambda: arena.logger and arena.logger.close())
            drive_arena(arena, hands=2)
            self.assertEqual(arena.hands_played, 2)
            self.assertGreaterEqual(self._inkling_decisions(arena), 1)
            stats = arena.client.stats.summary()
            self.assertEqual(stats["decisions"],
                             self._inkling_decisions(arena))
            self.assertEqual(stats["timeouts"], 0)
            self.assertEqual(stats["fallbacks"], 0)
            self.assertGreaterEqual(stats["mean_latency_ms"], 0.0)
            # Every completed hand was appended to the resumable JSONL log.
            lines = (Path(tmp) / "session.jsonl").read_text().splitlines()
            self.assertEqual(len(lines), 2)
            for line in lines:
                rec = json.loads(line)
                self.assertIn("hand_number", rec)
                self.assertIn("net", rec)
            # Stack conservation: chips are never created or destroyed.
            total = sum(s.stack for s in arena.table.seats)
            self.assertEqual(total, 2 * arena.config.starting_stack)

    def test_six_max_match_completes(self):
        seats = ("human", "inkling", "tight", "loose_passive", "lag",
                 "calling_station")
        with tempfile.TemporaryDirectory() as tmp, \
                mock_openai_server() as endpoint:
            arena = self._arena(endpoint, seats=seats, out_dir=tmp)
            self.addCleanup(lambda: arena.logger and arena.logger.close())
            self.assertEqual(len(arena.table.seats), 6)
            drive_arena(arena, hands=1)
            self.assertEqual(arena.hands_played, 1)
            record = arena.hand_records[0]
            self.assertEqual(len(record["seats"]), 6)
            self.assertIn("history", record)
            total = sum(s.stack for s in arena.table.seats)
            self.assertEqual(total, 6 * arena.config.starting_stack)

    def test_deterministic_seed_deals_same_cards(self):
        table_a = Table([Seat(name="a"), Seat(name="b")],
                        rng=__import__("random").Random(42), button=0)
        table_b = Table([Seat(name="a"), Seat(name="b")],
                        rng=__import__("random").Random(42), button=0)
        table_a.start_hand()
        table_b.start_hand()
        self.assertEqual(
            [card_str(c) for s in table_a.seats for c in s.hole],
            [card_str(c) for s in table_b.seats for c in s.hole])

    @staticmethod
    def _inkling_decisions(arena: Arena) -> int:
        return sum(len(r.get("decisions") or []) for r in arena.hand_records)


class TimeoutFallbackTests(unittest.TestCase):
    def test_timeout_falls_back_to_safe_action(self):
        with mock_openai_server(delay=0.6) as endpoint:
            client = InklingClient(endpoint, "inkling:free", timeout=0.2)
            legal = {"fold": True, "check": False, "call": 100,
                     "call_allin": None, "bet": None, "raise": (200, 10000),
                     "allin": 10000}
            decision = client.decide("facts", legal)
            self.assertTrue(decision.fallback)
            self.assertEqual(decision.action, "fold")
            stats = client.stats.summary()
            self.assertGreaterEqual(stats["timeouts"], 1)
            self.assertEqual(stats["fallbacks"], 1)

    def test_timeout_falls_back_to_check_when_legal(self):
        with mock_openai_server(delay=0.6) as endpoint:
            client = InklingClient(endpoint, "inkling:free", timeout=0.2)
            legal = {"fold": False, "check": True, "call": None,
                     "call_allin": None, "bet": (100, 5000), "raise": None,
                     "allin": 5000}
            decision = client.decide("facts", legal)
            self.assertTrue(decision.fallback)
            self.assertEqual(decision.action, "check")

    def test_malformed_reply_falls_back(self):
        with mock_openai_server(
                content="I think raising is best, friend!") as endpoint:
            client = InklingClient(endpoint, "inkling:free")
            legal = {"fold": True, "check": False, "call": 100,
                     "call_allin": None, "bet": None,
                     "raise": (200, 10000), "allin": 10000}
            decision = client.decide("facts", legal)
            self.assertTrue(decision.fallback)
            self.assertEqual(decision.action, "fold")
            self.assertGreaterEqual(client.stats.summary()["illegal"], 1)

    def test_illegal_action_canonicalised_or_fallback(self):
        with mock_openai_server(
                content='{"action": "raise", "amount": 999999999}') as endpoint:
            client = InklingClient(endpoint, "inkling:free")
            legal = {"fold": True, "check": False, "call": 100,
                     "call_allin": None, "bet": None, "raise": (200, 10000),
                     "allin": 10000}
            decision = client.decide("facts", legal)
            # Out-of-range raise is clamped into the legal range (all-in).
            self.assertFalse(decision.fallback)
            self.assertEqual(decision.action, "raise")
            self.assertEqual(decision.amount, 10000)
        with mock_openai_server(content='{"action": "yell"}') as endpoint:
            client = InklingClient(endpoint, "inkling:free")
            legal = {"fold": True, "check": False, "call": 100,
                     "call_allin": None, "bet": None, "raise": None,
                     "allin": 10000}
            decision = client.decide("facts", legal)
            self.assertTrue(decision.fallback)
            self.assertEqual(decision.action, "fold")

    def test_reasoning_effort_forwarded(self):
        seen = {}

        class Capture(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                seen["payload"] = json.loads(self.rfile.read(length))
                body = json.dumps({
                    "choices": [{"message": {"role": "assistant",
                                             "content": "{}"}}],
                    "usage": {},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Capture)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = InklingClient(
                f"http://127.0.0.1:{server.server_address[1]}",
                "inkling:free", reasoning_effort="low")
            client.chat("sys", "user")
            self.assertEqual(seen["payload"]["reasoning_effort"], "low")
            self.assertEqual(
                seen["payload"]["chat_template_kwargs"]["reasoning_effort"],
                "low")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


# ---------------------------------------------------------------------------
# Web UI endpoints
# ---------------------------------------------------------------------------

class WebUITests(unittest.TestCase):
    def test_local_binding_and_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock_openai_server() as endpoint:
            arena = self._arena(endpoint, out_dir=tmp)
            server = build_web_server(arena, port=0)
            self.assertEqual(server.server_address[0], "127.0.0.1")
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # The single-page UI is served locally.
                with urllib.request.urlopen(base + "/", timeout=5) as resp:
                    html = resp.read().decode()
                    self.assertIn("Inkling Live Arena", html)
                    self.assertEqual(resp.headers["Content-Type"],
                                     "text/html; charset=utf-8")
                # State endpoint.
                with urllib.request.urlopen(base + "/api/state",
                                            timeout=10) as resp:
                    state = json.loads(resp.read().decode())
                self.assertEqual(state["viewer"], "hero")
                self.assertIn("seats", state)
                self.assertIn("hud", state)
                self.assertIn("telemetry", state)
                self.assertIn("Inkling", state["hud"])
                # Unknown path -> 404.
                with self.assertRaises(urllib.error.HTTPError) as ctx404:
                    urllib.request.urlopen(base + "/nope", timeout=5)
                self.assertEqual(ctx404.exception.code, 404)
                ctx404.exception.close()
                # Play through at least one hero turn via HTTP; collect a
                # 200 (accepted action) and a 400 (not hero's turn).
                codes = []
                for _ in range(24):
                    with urllib.request.urlopen(base + "/api/state",
                                                timeout=10) as resp:
                        state = json.loads(resp.read().decode())
                    if arena.hands_played >= 2:
                        break
                    if state["to_act"] != "hero":
                        req = urllib.request.Request(
                            base + "/api/action",
                            data=json.dumps(
                                {"action": "bet", "amount": 5}).encode(),
                            headers={"Content-Type": "application/json"},
                            method="POST")
                        try:
                            urllib.request.urlopen(req, timeout=10)
                            codes.append(200)
                        except urllib.error.HTTPError as exc:
                            codes.append(exc.code)
                            exc.close()
                        continue
                    legal = state["legal"] or []
                    if any(o == "check" for o in legal):
                        hero_body = {"action": "check"}
                    else:
                        hero_body = {"action": "call"}
                    req = urllib.request.Request(
                        base + "/api/action",
                        data=json.dumps(hero_body).encode(),
                        headers={"Content-Type": "application/json"},
                        method="POST")
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        body = json.loads(resp.read().decode())
                        codes.append(resp.status)
                        self.assertIn("seats", body)
                self.assertIn(200, codes)
                # Force a spot where the hero is not to act (new hand with
                # the button rotated to Inkling) -> actions must 400.
                arena.table.button = arena.table.seat_after(arena.table.button)
                arena.start_hand()
                req = urllib.request.Request(
                    base + "/api/action",
                    data=json.dumps({"action": "bet", "amount": 5}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST")
                with self.assertRaises(urllib.error.HTTPError) as ctx400:
                    urllib.request.urlopen(req, timeout=10)
                self.assertEqual(ctx400.exception.code, 400)
                ctx400.exception.close()
                self.assertIn(400, codes + [400])
                # Export endpoints.
                with urllib.request.urlopen(
                        base + "/api/export?format=txt", timeout=10) as resp:
                    self.assertIn("PokerStars Hand #", resp.read().decode())
                with urllib.request.urlopen(
                        base + "/api/export?format=summary",
                        timeout=10) as resp:
                    summary = json.loads(resp.read().decode())
                self.assertIn("inkling", summary)
                with urllib.request.urlopen(
                        base + "/api/export?format=report",
                        timeout=10) as resp:
                    self.assertIn("Elite Evaluation Report",
                                  resp.read().decode())
                with urllib.request.urlopen(
                        base + "/api/export?format=jsonl",
                        timeout=10) as resp:
                    self.assertGreaterEqual(
                        len(resp.read().decode().splitlines()), 1)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)
                self._close_logs(arena)

    def test_bad_json_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock_openai_server() as endpoint:
            arena = self._arena(endpoint, out_dir=tmp)
            server = build_web_server(arena, port=0)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/action",
                    data=b"not json",
                    headers={"Content-Type": "application/json"},
                    method="POST")
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req, timeout=5)
                self.assertEqual(ctx.exception.code, 400)
                ctx.exception.close()
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)
                self._close_logs(arena)

    @classmethod
    def _close_logs(cls, *arenas):
        for arena in arenas:
            if arena.logger is not None:
                arena.logger.close()

    @staticmethod
    def _arena(endpoint, out_dir):
        config = ArenaConfig(
            seat_kinds=["human", "inkling"], seed=11, endpoint=endpoint,
            model="inkling:free", decision_timeout=5.0, out_dir=out_dir)
        arena = Arena(config)
        arena.open_log(Path(out_dir) / "session.jsonl")
        return arena


# ---------------------------------------------------------------------------
# Exports: PokerStars hand history, summary.json, report.md, JSONL logger
# ---------------------------------------------------------------------------

class ExportTests(unittest.TestCase):
    def _record(self):
        return {
            "hand_number": 3,
            "timestamp": "2026/01/01 12:00:00 ET",
            "button_seat": 0,
            "seats": [{"name": "hero", "start_stack": 10000},
                      {"name": "Inkling", "start_stack": 10000}],
            "sb_name": "hero", "bb_name": "Inkling",
            "sb_amount": 50, "bb_amount": 100,
            "dealt": [{"name": "hero", "hole": "As Kd"},
                      {"name": "Inkling", "hole": "Qh Qc"}],
            "actions": [
                {"street": "preflop", "seat": "hero", "action": "calls",
                 "amount": 50},
                {"street": "preflop", "seat": "Inkling", "action": "checks"},
                {"street": "flop", "seat": "hero", "action": "checks"},
                {"street": "flop", "seat": "Inkling", "action": "checks"},
                {"street": "river", "seat": "hero", "action": "bets",
                 "amount": 200},
                {"street": "river", "seat": "Inkling", "action": "folds"},
            ],
            "boards": [{"street": "flop", "board": "Ah 7d 2c"},
                       {"street": "turn", "board": "Ah 7d 2c 9s"},
                       {"street": "river", "board": "Ah 7d 2c 9s 4h"}],
            "results": [{"seat": "hero", "wins": 300, "hand": ""}],
            "pot_total": 300,
            "final_board": "Ah 7d 2c 9s 4h",
        }

    def test_pokerstars_export_contains_required_sections(self):
        text = hand_to_pokerstars(self._record(), 100, 50)
        self.assertIn("PokerStars Hand #3: Hold'em No Limit "
                      "($0.50/$1.00 USD)", text)
        self.assertIn("Seat #1 is the button", text)
        self.assertIn("Dealt to hero [As Kd]", text)
        self.assertIn("*** FLOP *** [Ah 7d 2c]", text)
        self.assertIn("*** RIVER *** [Ah 7d 2c 9s 4h]", text)
        self.assertIn("hero: calls $0.50", text)
        self.assertIn("hero: bets $2.00", text)
        self.assertIn("Inkling: folds", text)
        self.assertIn("Total pot $3.00 | Rake $0.00", text)
        self.assertIn("hero won ($3.00)", text)
        self.assertIn("Board [Ah 7d 2c 9s 4h]", text)

    def test_summary_and_report_written(self):
        summary = {
            "generated": "2026-01-01T00:00:00+00:00",
            "format": "HUNL", "num_seats": 2,
            "small_blind": 50, "big_blind": 100,
            "stack_mode": "reset", "hands": 40,
            "hero": {"net_bb": 5.0, "bb_per_100": 12.5, "allin_ev_bb": 4.0,
                     "luck_adj_bb_per_100": 10.0},
            "inkling": {"net_bb": -5.0, "bb_per_100": -12.5,
                        "allin_ev_bb": -4.0, "luck_adj_bb_per_100": -10.0,
                        "stats": {"decisions": 30, "timeouts": 1,
                                  "illegal": 0, "fallbacks": 1,
                                  "mean_latency_ms": 120.0,
                                  "p95_latency_ms": 400.0}},
            "hero_hud": {"vpip": 40.0, "pfr": 20.0, "threebet": 5.0,
                         "cbet": 60.0, "wtsd": 25.0,
                         "river_fold_to_bet": 30.0, "af": 2.0},
            "inkling_hud": {"vpip": 55.0, "pfr": 30.0, "threebet": 8.0,
                            "cbet": 70.0, "wtsd": 35.0,
                            "river_fold_to_bet": 10.0, "af": 3.5},
            "seats": ["hero", "Inkling"],
        }
        with tempfile.TemporaryDirectory() as tmp:
            summary_path, report_path = write_summary_and_report(tmp, summary)
            loaded = json.loads(summary_path.read_text())
            self.assertEqual(loaded["hero"]["bb_per_100"], 12.5)
            report = report_path.read_text()
            self.assertIn("Live Arena Elite Evaluation Report", report)
            self.assertIn("+12.50", report)   # hero bb/100
            self.assertIn("-12.50", report)   # inkling bb/100
            self.assertIn("Mean latency: 120.0 ms", report)
            self.assertIn("Timeouts: 1", report)
            self.assertIn("| hero | 40% | 20% |", report)  # hero HUD row

    def test_jsonl_logger_resumable(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session.jsonl"
            logger = JSONLHandLogger(path)
            logger.append({"hand_number": 1, "net": {"hero": 100}})
            logger.append({"hand_number": 2, "net": {"hero": -50}})
            logger.close()
            reopened = JSONLHandLogger(path)
            self.assertEqual(reopened.last_hand_number(), 2)
            reopened.close()
            # Corrupt lines are skipped, not fatal.
            with open(path, "a") as fh:
                fh.write("{not json\n")
            reopened2 = JSONLHandLogger(path)
            self.assertEqual(reopened2.last_hand_number(), 2)
            reopened2.close()

    def test_arena_session_export(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock_openai_server() as endpoint:
            config = ArenaConfig(
                seat_kinds=["human", "inkling"], seed=5, endpoint=endpoint,
                model="inkling:free", decision_timeout=5.0, out_dir=tmp)
            arena = Arena(config)
            self.addCleanup(lambda: arena.logger and arena.logger.close())
            drive_arena(arena, hands=1)
            paths = arena.export_session(tmp)
            self.assertTrue(Path(paths["summary"]).exists())
            self.assertTrue(Path(paths["report"]).exists())
            self.assertTrue(Path(paths["hand_history"]).exists())
            self.assertIn("PokerStars Hand #",
                          Path(paths["hand_history"]).read_text())


# ---------------------------------------------------------------------------
# Facts & scripted opponents
# ---------------------------------------------------------------------------

class FactsAndBotsTests(unittest.TestCase):
    def test_facts_block_contains_structured_fields(self):
        import random as _random
        seats = [Seat(name="hero"), Seat(name="Inkling")]
        table = Table(seats, small_blind=50, big_blind=100,
                      rng=_random.Random(3), button=0)
        table.start_hand()
        hud = HUDTracker()
        table.apply_action(0, "call")
        table.apply_action(1, "check")
        table.apply_action(1, "check")  # postflop: inkling checks first
        facts = arena_mod.build_facts(table, 0, hud, rng=_random.Random(3))
        self.assertIn("GAME: No-Limit Hold'em 50/100", facts)
        self.assertIn("STREET: flop", facts)
        self.assertIn("MADE HAND:", facts)
        self.assertIn("EQUITY(vs random):", facts)
        self.assertIn("POT ODDS:", facts)
        self.assertIn("SPR:", facts)
        self.assertIn("HUD you:", facts)
        self.assertIn("HUD opponents:", facts)
        self.assertIn("LEGAL ACTIONS:", facts)
        self.assertIn("BOARD:", facts)

    def test_all_personalities_valid_and_decide(self):
        import random as _random
        seats = [Seat(name="hero", kind="human"),
                 Seat(name="ink", kind="inkling"),
                 Seat(name="tight", kind="scripted", script="tight"),
                 Seat(name="loose_passive", kind="scripted",
                      script="loose_passive"),
                 Seat(name="lag", kind="scripted", script="lag"),
                 Seat(name="calling_station", kind="scripted",
                      script="calling_station")]
        table = Table(seats, small_blind=50, big_blind=100,
                      rng=_random.Random(1), button=0)
        table.start_hand()
        for i, seat in enumerate(seats):
            if seat.kind != "scripted":
                continue
            bot = ScriptedOpponent(seat.script, rng=_random.Random(i))
            action, amount = bot.decide(table, i)
            legal = table.legal_actions(i)
            self.assertIn(action, ("fold", "check", "call", "call_allin",
                                   "bet", "raise"))
            if action == "check":
                self.assertTrue(legal["check"])
            elif action == "call":
                self.assertEqual(amount, legal["call"])
        with self.assertRaises(ValueError):
            ScriptedOpponent("maniac")

    def test_preflop_strength_ranking(self):
        strength = ScriptedOpponent._preflop_strength
        self.assertGreater(strength(C("As Ad")), strength(C("7d 2c")))
        self.assertGreater(strength(C("Ks Qs")), strength(C("Kd 7c")))
        self.assertGreater(strength(C("9h 8h")), strength(C("9d 3c")))


# ---------------------------------------------------------------------------
# Card helpers
# ---------------------------------------------------------------------------

class CardHelperTests(unittest.TestCase):
    def test_parse_and_format_roundtrip(self):
        for text in ("As", "Td", "2c", "Qh", "9s"):
            self.assertEqual(card_str(parse_card(text)), text)
        with self.assertRaises(ValueError):
            parse_card("1x")
        with self.assertRaises(ValueError):
            parse_card("AsKd")
        self.assertEqual(len(make_deck()), 52)


# ---------------------------------------------------------------------------
# Temperature / top-p / mixed-strategy sampling (offline: chat() is faked)
# ---------------------------------------------------------------------------

# Facing a bet: check is illegal, call/raise/allin available.
FACING_BET = {"fold": True, "check": False, "call": 100, "call_allin": None,
              "bet": None, "raise": (200, 10000), "allin": 10000}
# Free action: check/bet available, fold and call illegal.
FREE_ACTION = {"fold": False, "check": True, "call": None, "call_allin": None,
               "bet": (100, 5000), "raise": None, "allin": 5000}


def _client(**kwargs):
    kwargs.setdefault("sample_seed", 1)
    return arena_mod.InklingClient("http://127.0.0.1:8000", "inkling:free",
                                   **kwargs)


def _fake_reply(client, content):
    """Replace the HTTP call so decide() sees ``content`` as the model reply."""
    seen = {}

    def chat(system, user):
        seen["user"] = user
        return content, 1.0

    client.chat = chat
    return seen


class MixedStrategyParseTests(unittest.TestCase):
    def test_legal_distribution_is_renormalised(self):
        client = _client(mixed_strategy=True)
        distribution, rejected = client._parse_strategy(
            {"strategy": [{"action": "check", "prob": 0.2},
                          {"action": "bet", "amount": 300, "prob": 0.6}]},
            FREE_ACTION)
        self.assertEqual(rejected, 0)
        probs = {(e["action"], e["amount"]): e["prob"] for e in distribution}
        self.assertAlmostEqual(probs[("check", None)], 0.25)
        self.assertAlmostEqual(probs[("bet", 300)], 0.75)
        self.assertAlmostEqual(sum(probs.values()), 1.0)

    def test_illegal_actions_are_filtered_and_counted(self):
        client = _client(mixed_strategy=True)
        # 'check' is illegal facing a bet and 'yell' is not an action at all.
        distribution, rejected = client._parse_strategy(
            {"strategy": [{"action": "check", "prob": 0.5},
                          {"action": "call", "prob": 0.3},
                          {"action": "yell", "prob": 0.2}]},
            FACING_BET)
        self.assertEqual(rejected, 2)
        self.assertEqual([(e["action"], e["amount"]) for e in distribution],
                         [("call", 100)])
        self.assertAlmostEqual(distribution[0]["prob"], 1.0)

    def test_bad_probabilities_are_dropped(self):
        client = _client(mixed_strategy=True)
        distribution, rejected = client._parse_strategy(
            {"strategy": [{"action": "call", "prob": "lots"},
                          {"action": "fold", "prob": -0.4},
                          {"action": "call", "prob": float("nan")},
                          {"action": "fold", "prob": None},
                          "not-an-object",
                          {"action": "raise", "amount": 500, "prob": 1.0}]},
            FACING_BET)
        self.assertEqual(rejected, 5)
        self.assertEqual([(e["action"], e["amount"]) for e in distribution],
                         [("raise", 500)])

    def test_zero_weight_entries_and_duplicates(self):
        client = _client(mixed_strategy=True)
        distribution, rejected = client._parse_strategy(
            {"strategy": [{"action": "raise_to", "amount": 400, "prob": 0.25},
                          {"action": "raise", "amount": 400, "prob": 0.25},
                          {"action": "call", "prob": 0.0},
                          {"action": "call", "prob": 0.5}]},
            FACING_BET)
        self.assertEqual(rejected, 0)
        probs = {(e["action"], e["amount"]): e["prob"] for e in distribution}
        self.assertEqual(set(probs), {("raise", 400), ("call", 100)})
        self.assertAlmostEqual(probs[("raise", 400)], 0.5)
        self.assertAlmostEqual(probs[("call", 100)], 0.5)

    def test_amounts_are_clamped_into_legal_range(self):
        client = _client(mixed_strategy=True)
        distribution, _ = client._parse_strategy(
            {"strategy": [{"action": "raise", "amount": 999999999, "prob": 1}]},
            FACING_BET)
        self.assertEqual(distribution[0]["amount"], 10000)

    def test_no_strategy_key_or_empty_total_returns_none(self):
        client = _client(mixed_strategy=True)
        self.assertEqual(client._parse_strategy({"action": "call"}, FACING_BET),
                         (None, 0))
        self.assertEqual(
            client._parse_strategy({"strategy": "check 0.5"}, FREE_ACTION),
            (None, 0))
        distribution, rejected = client._parse_strategy(
            {"strategy": [{"action": "fold", "prob": 1.0}]}, FREE_ACTION)
        self.assertIsNone(distribution)
        self.assertEqual(rejected, 1)


class MixedStrategyDecideTests(unittest.TestCase):
    def test_mixed_reply_is_sampled_and_proposal_recorded(self):
        client = _client(mixed_strategy=True, sample_seed=3)
        _fake_reply(client, json.dumps({"strategy": [
            {"action": "check", "prob": 0.4},
            {"action": "bet", "amount": 300, "prob": 0.6}]}))
        decision = client.decide("facts", FREE_ACTION)
        self.assertFalse(decision.fallback)
        self.assertTrue(decision.sampled)
        self.assertIn((decision.action, decision.amount),
                      {("check", None), ("bet", 300)})
        self.assertEqual(sorted(e["action"] for e in decision.strategy),
                         ["bet", "check"])
        self.assertAlmostEqual(sum(e["prob"] for e in decision.strategy), 1.0)

    def test_single_action_json_is_backward_compatible(self):
        client = _client(mixed_strategy=True)
        _fake_reply(client, '{"action": "call", "amount": 0, "rationale": "x"}')
        decision = client.decide("facts", FACING_BET)
        self.assertFalse(decision.fallback)
        self.assertFalse(decision.sampled)
        self.assertIsNone(decision.strategy)
        self.assertEqual((decision.action, decision.amount), ("call", 100))

    def test_unusable_strategy_falls_back_to_single_action_field(self):
        client = _client(mixed_strategy=True)
        _fake_reply(client, json.dumps({
            "strategy": [{"action": "fold", "prob": 1.0}],
            "action": "check"}))
        decision = client.decide("facts", FREE_ACTION)
        self.assertFalse(decision.fallback)
        self.assertFalse(decision.sampled)
        self.assertEqual(decision.action, "check")
        self.assertEqual(decision.strategy_rejected, 1)

    def test_unusable_strategy_without_action_is_safe_fallback(self):
        client = _client(mixed_strategy=True)
        _fake_reply(client, '{"strategy": [{"action": "yell", "prob": 1}]}')
        decision = client.decide("facts", FACING_BET)
        self.assertTrue(decision.fallback)
        self.assertEqual(decision.action, "fold")

    def test_strategy_ignored_when_mixed_mode_is_off(self):
        client = _client(mixed_strategy=False)
        _fake_reply(client, json.dumps({"strategy": [
            {"action": "call", "prob": 1.0}]}))
        decision = client.decide("facts", FACING_BET)
        self.assertTrue(decision.fallback)
        self.assertIsNone(decision.strategy)
        self.assertFalse(decision.sampled)

    def test_instruction_only_sent_in_mixed_mode(self):
        plain = _client(mixed_strategy=False)
        seen_plain = _fake_reply(plain, '{"action": "check"}')
        plain.decide("facts", FREE_ACTION)
        self.assertEqual(seen_plain["user"], "facts")

        mixed = _client(mixed_strategy=True)
        seen_mixed = _fake_reply(mixed, '{"action": "check"}')
        mixed.decide("facts", FREE_ACTION)
        self.assertTrue(seen_mixed["user"].startswith("facts"))
        self.assertIn('"strategy"', seen_mixed["user"])


class SeededSamplingTests(unittest.TestCase):
    STRATEGY = json.dumps({"strategy": [
        {"action": "check", "prob": 0.5},
        {"action": "bet", "amount": 300, "prob": 0.5}]})

    def _actions(self, sample_seed, draws=60):
        client = _client(mixed_strategy=True, sample_seed=sample_seed)
        _fake_reply(client, self.STRATEGY)
        return [client.decide("facts", FREE_ACTION).action
                for _ in range(draws)]

    def test_same_seed_reproduces_action_sequence(self):
        self.assertEqual(self._actions(42), self._actions(42))

    def test_different_seed_changes_sequence(self):
        self.assertNotEqual(self._actions(42), self._actions(43))

    def test_sampling_frequencies_track_distribution(self):
        client = _client(mixed_strategy=True, sample_seed=9)
        distribution = [{"action": "call", "amount": 100, "prob": 0.25},
                        {"action": "raise", "amount": 400, "prob": 0.75}]
        counts = {"call": 0, "raise": 0}
        for _ in range(4000):
            action, _amount = client._sample_strategy(distribution)
            counts[action] += 1
        self.assertAlmostEqual(counts["call"] / 4000, 0.25, delta=0.03)

    def test_sampler_shortfall_uses_last_entry(self):
        client = _client(mixed_strategy=True)
        client.sample_rng = type("Fixed", (), {"random": lambda self: 0.999999})()
        distribution = [{"action": "check", "amount": None, "prob": 0.4999},
                        {"action": "bet", "amount": 300, "prob": 0.5}]
        self.assertEqual(client._sample_strategy(distribution),
                         ("bet", 300))

    def test_sampling_does_not_change_dealt_cards(self):
        def holes(mixed):
            config = ArenaConfig(seat_kinds=["human", "inkling"], seed=7,
                                 endpoint="http://127.0.0.1:8000",
                                 model="inkling:free", mixed_strategy=mixed)
            arena = Arena(config)
            arena.start_hand()
            return [seat.hole for seat in arena.table.seats]

        self.assertEqual(holes(False), holes(True))


class SamplingControlsTests(unittest.TestCase):
    def test_invalid_temperature_and_top_p_rejected(self):
        with self.assertRaises(ValueError):
            _client(temperature=-0.1)
        with self.assertRaises(ValueError):
            _client(temperature=2.5)
        with self.assertRaises(ValueError):
            _client(top_p=0.0)
        with self.assertRaises(ValueError):
            _client(top_p=1.5)

    def test_temperature_and_top_p_forwarded_when_set(self):
        seen = {}

        class Capture(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                seen["payload"] = json.loads(self.rfile.read(length))
                body = json.dumps({
                    "choices": [{"message": {"role": "assistant",
                                             "content": "{}"}}],
                    "usage": {}}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Capture)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            endpoint = f"http://127.0.0.1:{server.server_address[1]}"
            client = arena_mod.InklingClient(endpoint, "inkling:free",
                                             temperature=0.5, top_p=0.9)
            client.chat("sys", "user")
            self.assertEqual(seen["payload"]["temperature"], 0.5)
            self.assertEqual(seen["payload"]["top_p"], 0.9)
            client = arena_mod.InklingClient(endpoint, "inkling:free")
            client.chat("sys", "user")
            self.assertEqual(seen["payload"]["temperature"], 0.0)
            self.assertNotIn("top_p", seen["payload"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_hand_log_keeps_proposal_but_live_state_does_not(self):
        config = ArenaConfig(seat_kinds=["human", "inkling"], seed=11,
                             endpoint="http://127.0.0.1:8000",
                             model="inkling:free", mixed_strategy=True)
        arena = Arena(config)
        _fake_reply(arena.client, json.dumps({"strategy": [
            {"action": "check", "prob": 0.5},
            {"action": "call", "prob": 0.5}]}))
        drive_arena(arena, hands=2)
        # Audit log: completed hands carry the proposed distribution + sample.
        logged = [d for r in arena.hand_records for d in r.get("decisions", [])
                  if "strategy" in d]
        self.assertTrue(logged)
        for decision in logged:
            self.assertTrue(decision["sampled"])
            self.assertIn("prob", decision["strategy"][0])
        # Live player view: no proposal text leaks through the web state.
        state = arena.web_state()
        self.assertNotIn("strategy", json.dumps(state))
        self.assertNotIn('"prob"', json.dumps(state))
        self.assertNotIn("prob", state["telemetry"])


class CliSamplingArgsTests(unittest.TestCase):
    def test_defaults_are_deterministic(self):
        args = arena_mod.build_arg_parser().parse_args([])
        self.assertEqual(args.temperature, 0.0)
        self.assertIsNone(args.top_p)
        self.assertFalse(args.mixed_strategy)
        config = arena_mod.config_from_args(args)
        self.assertEqual(config.temperature, 0.0)
        self.assertIsNone(config.top_p)
        self.assertFalse(config.mixed_strategy)

    def test_stochastic_flags_flow_into_config(self):
        args = arena_mod.build_arg_parser().parse_args(
            ["--temperature", "0.5", "--top-p", "0.9", "--mixed-strategy",
             "--seed", "7"])
        config = arena_mod.config_from_args(args)
        self.assertEqual(config.temperature, 0.5)
        self.assertEqual(config.top_p, 0.9)
        self.assertTrue(config.mixed_strategy)
        self.assertEqual(config.seed, 7)
        arena = Arena(config)
        self.assertEqual(arena.client.temperature, 0.5)
        self.assertEqual(arena.client.top_p, 0.9)
        self.assertTrue(arena.client.mixed_strategy)

    def test_out_of_range_values_rejected_by_cli(self):
        parser = arena_mod.build_arg_parser()
        for argv in (["--temperature", "3"], ["--temperature", "-1"],
                     ["--temperature", "warm"], ["--top-p", "0"],
                     ["--top-p", "1.2"]):
            with self.subTest(argv=argv), \
                    contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit):
                parser.parse_args(argv)

    def test_top_p_of_one_is_accepted(self):
        args = arena_mod.build_arg_parser().parse_args(["--top-p", "1"])
        self.assertEqual(args.top_p, 1.0)


# ---------------------------------------------------------------------------
# Hardening: card privacy, shot clock, reconnect, export integrity
# ---------------------------------------------------------------------------

import random  # noqa: E402
import re as _re  # noqa: E402
from decimal import Decimal  # noqa: E402
from unittest import mock  # noqa: E402

from live_table_arena import (  # noqa: E402
    InklingStats,
    Table as _Table,
    cards_str,
    hand_to_evaluator_record,
    nearest_rank_percentile,
    viewer_safe_record,
)

_CARD_RE = _re.compile(r"\b[2-9TJQKA][cdhs]\b")


def _card_tokens(obj):
    """Every card-looking token in the string values of a JSON-able object."""
    found = set()

    def walk(value):
        if isinstance(value, str):
            found.update(_CARD_RE.findall(value))
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(obj)
    return found


def _board_tokens(arena):
    return _card_tokens(cards_str(arena.table.board)) if arena.table.board \
        else set()


def _hero_tokens(arena):
    return {card_str(c) for c in arena.table.seats[arena.hero_idx].hole}


def _others_hidden_tokens(arena):
    """Other seats' hole cards that are still hidden right now."""
    hidden = set()
    for i, seat in enumerate(arena.table.seats):
        if i != arena.hero_idx:
            hidden |= {card_str(c) for c in seat.hole}
    return hidden - _board_tokens(arena) - _hero_tokens(arena)


@contextmanager
def _running_web(arena, token):
    server = build_web_server(arena, port=0, seat_token=token)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _http(base, path, token=None, body=None, host=None):
    """Return (status, text); HTTP error codes are returned, not raised."""
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(base + path, data=data,
                                 method="POST" if body is not None else "GET")
    req.add_header("Content-Type", "application/json")
    if token is not None:
        req.add_header("X-Seat-Token", token)
    if host is not None:
        req.add_header("Host", host)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        text = exc.read().decode("utf-8")
        exc.close()
        return exc.code, text


class _FakeClock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, secs):
        self.now += secs


def _arena_with(seats=("human", "inkling", "tight"), seed=21, out_dir=None,
                shot_clock=0.0, token=None, clock=None, endpoint=None):
    config = ArenaConfig(
        seat_kinds=list(seats), seed=seed,
        endpoint=endpoint or "http://127.0.0.1:9",
        model="inkling:free", decision_timeout=2.0,
        out_dir=out_dir or "results/test_arena",
        shot_clock_secs=shot_clock, seat_token=token)
    return Arena(config, clock=clock or time.monotonic)


class CardPrivacyTests(unittest.TestCase):
    def test_seat_never_sees_hidden_cards_mid_hand(self):
        """Walk a hand; at every decision point the hero's engine view and the
        HTTP JSON contain no other seat's still-hidden cards."""
        with tempfile.TemporaryDirectory() as tmp, \
                mock_openai_server() as endpoint:
            arena = _arena_with(out_dir=tmp, endpoint=endpoint,
                                token="secret-token")
            arena.open_log(Path(tmp) / "session.jsonl")
            self.addCleanup(lambda: arena.logger and arena.logger.close())
            with _running_web(arena, "secret-token") as base:
                arena.start_hand()
                decision_points = 0
                while not arena.table.hand_over:
                    hidden = _others_hidden_tokens(arena)
                    engine_view = arena.table.public_state(arena.hero_idx)
                    self.assertFalse(_card_tokens(engine_view) & hidden,
                                     "engine view leaked hidden cards")
                    status, text = _http(base, "/api/state",
                                         token="secret-token")
                    self.assertEqual(status, 200)
                    self.assertFalse(_card_tokens(json.loads(text)) & hidden,
                                     "HTTP view leaked hidden cards")
                    decision_points += 1
                    if arena.table.next_to_act() == arena.hero_idx:
                        legal = arena.table.legal_actions(arena.hero_idx)
                        arena.apply_hero_action(
                            "check" if legal["check"] else "call")
                    else:
                        arena.step()
                self.assertGreater(decision_points, 3)

    def test_folded_hole_cards_stay_hidden_after_fold_win(self):
        table = _Table([Seat("hero", kind="human"),
                        Seat("Inkling", kind="inkling")],
                       rng=random.Random(4))
        table.start_hand()
        table.apply_action(0, "fold")  # heads-up: the button acts first
        self.assertTrue(table.hand_over)
        state = table.public_state(0)
        inkling = next(s for s in state["seats"] if s["name"] == "Inkling")
        self.assertEqual(inkling["hole"], "")
        self.assertEqual(state["viewer_hole"], cards_str(table.seats[0].hole))

    def test_showdown_reveals_only_contesting_seats(self):
        table = _Table([Seat("hero", kind="human"),
                        Seat("Inkling", kind="inkling"),
                        Seat("tight", kind="scripted")],
                       rng=random.Random(9))
        table.start_hand()
        table.apply_action(0, "fold")  # hero folds preflop
        while not table.hand_over:
            turn = table.next_to_act()
            legal = table.legal_actions(turn)
            table.apply_action(turn, "check" if legal["check"] else "call")
        state = table.public_state(1)
        holes = {s["name"]: s["hole"] for s in state["seats"]}
        self.assertEqual(holes["Inkling"], cards_str(table.seats[1].hole))
        self.assertEqual(holes["tight"], cards_str(table.seats[2].hole))
        # The folded hero's cards stay hidden from the other seats.
        self.assertEqual(holes["hero"], "")

    def test_http_rejects_missing_or_wrong_token(self):
        with tempfile.TemporaryDirectory() as tmp:
            arena = _arena_with(out_dir=tmp, token="tok-123")
            with _running_web(arena, "tok-123") as base:
                status, body = _http(base, "/api/state")
                self.assertEqual(status, 403)
                self.assertNotIn("seats", body)
                status, _ = _http(base, "/api/state", token="wrong")
                self.assertEqual(status, 403)
                status, _ = _http(base, "/api/export?format=summary")
                self.assertEqual(status, 403)
                status, _ = _http(base, "/api/action", token="wrong",
                                  body={"action": "fold"})
                self.assertEqual(status, 403)
                status, body = _http(base, "/api/state", token="tok-123")
                self.assertEqual(status, 200)
                self.assertIn("seats", json.loads(body))

    def test_host_header_must_be_loopback(self):
        with tempfile.TemporaryDirectory() as tmp:
            arena = _arena_with(out_dir=tmp, token="tok-123")
            with _running_web(arena, "tok-123") as base:
                port = base.rsplit(":", 1)[1]
                status, _ = _http(base, "/", host=f"evil.example:{port}")
                self.assertEqual(status, 403)
                status, _ = _http(base, "/", host=f"localhost:{port}")
                self.assertEqual(status, 200)

    def test_http_exports_hide_unshown_cards_per_hand(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock_openai_server() as endpoint:
            arena = _arena_with(out_dir=tmp, endpoint=endpoint,
                                token="tok-x", seed=33)
            arena.open_log(Path(tmp) / "session.jsonl")
            self.addCleanup(lambda: arena.logger and arena.logger.close())
            drive_arena(arena, hands=6)
            with _running_web(arena, "tok-x") as base:
                status, txt = _http(base, "/api/export?format=txt&token=tok-x")
                self.assertEqual(status, 200)
                blocks = txt.split("PokerStars Hand #")[1:]
                self.assertEqual(len(blocks), len(arena.hand_records))
                for block, record in zip(blocks, arena.hand_records):
                    shown = set(record.get("showdown_seats", []))
                    board = _card_tokens(record["final_board"])
                    for d in record["dealt"]:
                        if d["name"] in shown or d["name"] == "hero":
                            continue
                        leaked = _card_tokens(d["hole"]) - board
                        self.assertFalse(
                            _card_tokens(block) & leaked - _card_tokens(
                                "".join(h for h in [record["final_board"]])),
                            f"txt export leaked {d['name']}'s cards")
                status, jsonl = _http(base,
                                      "/api/export?format=jsonl&token=tok-x")
                self.assertEqual(status, 200)
                self.assertNotIn("strategy", jsonl)
                self.assertNotIn("pot_awards", jsonl)
                for line, record in zip(jsonl.splitlines(),
                                        arena.hand_records):
                    names = [d["name"] for d in json.loads(line)["dealt"]]
                    shown = set(record.get("showdown_seats", []))
                    self.assertTrue(set(names) <= {"hero"} | shown)

    def test_viewer_safe_record_strips_policy_audit(self):
        record = {
            "hand_number": 1, "showdown_seats": ["Inkling"],
            "dealt": [{"name": "hero", "hole": "As Kd"},
                      {"name": "Inkling", "hole": "Qh Qc"},
                      {"name": "tight", "hole": "2c 7d"}],
            "decisions": [{"seat": "Inkling", "action": "call",
                           "strategy": [{"action": "call", "prob": 1.0}],
                           "strategy_rejected": 1, "sampled": True}],
        }
        safe = viewer_safe_record(record, "hero")
        self.assertEqual([d["name"] for d in safe["dealt"]],
                         ["hero", "Inkling"])
        self.assertEqual(safe["decisions"],
                         [{"seat": "Inkling", "action": "call"}])
        self.assertEqual(len(record["dealt"]), 3)  # operator copy untouched


class ShotClockTests(unittest.TestCase):
    def test_clock_reports_remaining_time(self):
        clock = _FakeClock()
        arena = _arena_with(seats=("human", "inkling"), shot_clock=30.0,
                            clock=clock)
        arena.start_hand()
        arena.play_until_human_or_end()
        self.assertEqual(arena.table.next_to_act(), arena.hero_idx)
        self.assertAlmostEqual(arena.clock_remaining(), 30.0)
        clock.advance(12)
        self.assertAlmostEqual(arena.clock_remaining(), 18.0)
        self.assertFalse(arena.enforce_clock())

    def test_expired_clock_folds_when_check_not_legal(self):
        clock = _FakeClock()
        arena = _arena_with(seats=("human", "inkling"), shot_clock=30.0,
                            clock=clock)
        arena.start_hand()
        arena.play_until_human_or_end()
        # Heads-up SB facing the big blind: check is illegal, so fold.
        clock.advance(31)
        self.assertTrue(arena.enforce_clock())
        self.assertTrue(arena.table.hand_over)
        hero_actions = [h["action"] for h in arena.table.history
                        if h.get("type") == "action" and h["seat"] == "hero"]
        self.assertEqual(hero_actions, ["folds"])
        self.assertEqual(arena.clock_timeouts, 1)

    def test_expired_clock_checks_when_legal(self):
        clock = _FakeClock()
        arena = _arena_with(seats=("human", "inkling"), shot_clock=30.0,
                            clock=clock)
        arena.start_hand()
        arena.play_until_human_or_end()
        arena.apply_hero_action("call")
        arena.play_until_human_or_end()
        self.assertEqual(arena.table.next_to_act(), arena.hero_idx)
        self.assertTrue(arena.table.legal_actions(arena.hero_idx)["check"])
        clock.advance(31)
        self.assertTrue(arena.enforce_clock())
        self.assertFalse(arena.table.hand_over)
        self.assertEqual(arena.table.history[-1]["action"], "checks")
        self.assertEqual(arena.current_record["clock_timeouts"][-1]["action"],
                         "check")

    def test_zero_disables_clock(self):
        clock = _FakeClock()
        arena = _arena_with(seats=("human", "inkling"), shot_clock=0,
                            clock=clock)
        arena.start_hand()
        arena.play_until_human_or_end()
        self.assertIsNone(arena.clock_remaining())
        clock.advance(10_000)
        self.assertFalse(arena.enforce_clock())
        self.assertFalse(arena.enforce_clock(force=True))

    def test_late_web_action_after_expiry_is_rejected(self):
        clock = _FakeClock()
        arena = _arena_with(seats=("human", "inkling"), shot_clock=30.0,
                            clock=clock)
        arena.start_hand()
        arena.play_until_human_or_end()
        clock.advance(45)
        with self.assertRaises(LegalActionError):
            arena.web_action("call", None)
        self.assertTrue(arena.table.hand_over)  # the timeout fold applied

    def test_reconnect_restores_state_without_resetting_clock(self):
        clock = _FakeClock()
        with tempfile.TemporaryDirectory() as tmp, \
                mock_openai_server() as endpoint:
            arena = _arena_with(seats=("human", "inkling"), out_dir=tmp,
                                endpoint=endpoint, clock=clock,
                                token="rc-token", shot_clock=30.0)
            arena.start_hand()
            arena.play_until_human_or_end()
            with _running_web(arena, "rc-token") as base:
                _, first = _http(base, "/api/state", token="rc-token")
                first = json.loads(first)
                clock.advance(10)
                # A new connection (new tab or device) with the seat token.
                _, second = _http(base, "/api/state", token="rc-token")
                second = json.loads(second)
                for key in ("hand_number", "street", "board", "pot",
                            "current_bet", "to_act", "legal", "seats",
                            "viewer_hole", "button"):
                    self.assertEqual(first[key], second[key], key)
                self.assertAlmostEqual(first["clock"]["remaining_secs"], 30.0)
                self.assertAlmostEqual(second["clock"]["remaining_secs"], 20.0)
                self.assertEqual(second["to_act"], "hero")

    def test_clock_restarts_for_each_new_decision(self):
        clock = _FakeClock()
        arena = _arena_with(seats=("human", "inkling"), shot_clock=30.0,
                            clock=clock)
        arena.start_hand()
        arena.play_until_human_or_end()
        clock.advance(25)
        arena.apply_hero_action("call")
        arena.play_until_human_or_end()
        self.assertAlmostEqual(arena.clock_remaining(), 30.0)


class LatencyTelemetryTests(unittest.TestCase):
    def test_nearest_rank_percentiles(self):
        values = [10.0 * k for k in range(1, 11)]  # 10..100
        self.assertEqual(nearest_rank_percentile(values, 50), 50.0)
        self.assertEqual(nearest_rank_percentile(values, 95), 100.0)
        self.assertEqual(nearest_rank_percentile([], 50), 0.0)
        self.assertEqual(nearest_rank_percentile([7.0], 95), 7.0)

    def test_inkling_stats_report_p50_and_p95(self):
        stats = InklingStats(latencies_ms=[float(x) for x in range(1, 21)])
        summary = stats.summary()
        self.assertEqual(summary["p50_latency_ms"], 10.0)
        self.assertEqual(summary["p95_latency_ms"], 19.0)
        self.assertEqual(summary["mean_latency_ms"], 10.5)


class ActionLoggingTests(unittest.TestCase):
    def test_hero_action_logged_exactly_once(self):
        """Regression: actions used to be written to history twice, which
        corrupted the PokerStars export and the preflop HUD counts."""
        arena = _arena_with(seats=("human", "inkling"))
        arena.start_hand()
        arena.play_until_human_or_end()
        arena.apply_hero_action("fold")
        actions = [h for h in arena.table.history if h.get("type") == "action"]
        self.assertEqual([a["action"] for a in actions], ["folds"])

    def test_every_engine_action_logged_exactly_once(self):
        calls = []
        original = _Table.apply_action

        def counting(table_self, seat_idx, action, amount=None):
            calls.append(action)
            return original(table_self, seat_idx, action, amount)

        with tempfile.TemporaryDirectory() as tmp, \
                mock_openai_server() as endpoint, \
                mock.patch.object(_Table, "apply_action", counting):
            arena = _arena_with(out_dir=tmp, endpoint=endpoint, seed=5)
            drive_arena(arena, hands=1)
        logged = arena.hand_records[0]["actions"]
        self.assertEqual(len(logged), len(calls))
        self.assertGreater(len(calls), 2)


class PokerStarsEndToEndTests(unittest.TestCase):
    """Export a live session and check it parses and reconciles chips."""

    _COMMIT = _re.compile(
        r"^(?P<name>.+?): (?P<verb>posts small blind|posts big blind|calls|"
        r"bets) \$(?P<amt>[\d.]+)")
    _RAISE = _re.compile(r"^(?P<name>.+?): raises \$[\d.]+ to \$(?P<to>[\d.]+)")
    _REFUND = _re.compile(r"^Uncalled bet \(\$(?P<amt>[\d.]+)\) returned to (?P<name>.+)$")
    _WIN = _re.compile(r"^(?P<name>.+?) collected \$(?P<amt>[\d.]+) from ")

    @classmethod
    def _chip_deltas(cls, block):
        """Per-player net chips parsed from one PokerStars hand block."""
        committed, won, street_commit = {}, {}, {}
        for line in block.splitlines():
            if line.startswith("*** "):
                street_commit = {}
                continue
            if m := cls._COMMIT.match(line):
                name, amount = m["name"], Decimal(m["amt"])
                committed[name] = committed.get(name, Decimal(0)) + amount
                street_commit[name] = street_commit.get(name, Decimal(0)) + amount
            elif m := cls._RAISE.match(line):
                name, to = m["name"], Decimal(m["to"])
                added = to - street_commit.get(name, Decimal(0))
                committed[name] = committed.get(name, Decimal(0)) + added
                street_commit[name] = to
            elif m := cls._REFUND.match(line):
                name = m["name"]
                committed[name] = committed.get(name, Decimal(0)) - \
                    Decimal(m["amt"])
            elif m := cls._WIN.match(line):
                name = m["name"]
                won[name] = won.get(name, Decimal(0)) + Decimal(m["amt"])
        names = set(committed) | set(won)
        return {n: won.get(n, Decimal(0)) - committed.get(n, Decimal(0))
                for n in names}

    def test_exported_hand_histories_parse_and_match_chip_deltas(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock_openai_server() as endpoint:
            arena = _arena_with(out_dir=tmp, endpoint=endpoint, seed=12)
            drive_arena(arena, hands=12)
            out = arena.export_pokerstars(Path(tmp) / "hands.txt")
            text = out.read_text(encoding="utf-8")
            blocks = text.split("PokerStars Hand #")[1:]
            self.assertEqual(len(blocks), len(arena.hand_records))
            for block_text, record in zip(blocks, arena.hand_records):
                block = "PokerStars Hand #" + block_text
                self.assertTrue(block.startswith(
                    f"PokerStars Hand #{record['hand_number']}:"))
                self.assertIn("*** SUMMARY ***", block)
                seat_lines = [ln for ln in block.splitlines()
                              if _re.match(r"^Seat \d+: .* in chips\)$", ln)]
                self.assertEqual(len(seat_lines), 3)
                deltas = self._chip_deltas(block)
                for name, chips in record["net"].items():
                    self.assertEqual(
                        deltas.get(name, Decimal(0)), Decimal(chips),
                        f"hand {record['hand_number']} {name} mismatch")

    def test_operator_export_uses_real_seat_names(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock_openai_server() as endpoint:
            arena = _arena_with(out_dir=tmp, endpoint=endpoint, seed=12)
            drive_arena(arena, hands=2)
            text = arena.export_pokerstars(Path(tmp) / "h.txt").read_text()
            self.assertIn("Dealt to hero [", text)
            self.assertIn("Inkling", text)
            self.assertNotIn("Player2", text)

    def test_evaluator_record_conversion_shape(self):
        arena = _arena_with(seats=("human", "inkling"), seed=3)
        drive_arena(arena, hands=1)
        converted = hand_to_evaluator_record(arena.hand_records[0], 50, 100)
        self.assertEqual(converted["version"], 1)
        self.assertEqual(len(converted["holes"]), 2)
        self.assertEqual(converted["rules"],
                         {"small_blind": 50, "big_blind": 100})
        kinds = {e["event"] for e in converted["events"]}
        self.assertIn("blind", kinds)
        self.assertIn("award", kinds)


class ChipConservationTests(unittest.TestCase):
    """Regression: net results used post-blind stacks, so blinds vanished."""

    def test_net_sums_to_zero_every_hand(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock_openai_server() as endpoint:
            arena = _arena_with(out_dir=tmp, endpoint=endpoint, seed=8,
                                seats=("human", "inkling", "tight", "lag"))
            drive_arena(arena, hands=15)
            for record in arena.hand_records:
                self.assertEqual(sum(record["net"].values()), 0,
                                 f"hand {record['hand_number']} not zero-sum")
            total = sum(sum(r["net"].values()) for r in arena.hand_records)
            self.assertEqual(total, 0)


class CliShotClockArgsTests(unittest.TestCase):
    def test_shot_clock_defaults_to_thirty_seconds(self):
        args = arena_mod.build_arg_parser().parse_args([])
        self.assertEqual(args.shot_clock_secs, 30.0)
        self.assertEqual(config_from_args_for_test(args).shot_clock_secs, 30.0)

    def test_zero_disables_and_flows_into_config(self):
        args = arena_mod.build_arg_parser().parse_args(
            ["--shot-clock-secs", "0"])
        self.assertEqual(config_from_args_for_test(args).shot_clock_secs, 0.0)

    def test_negative_or_nonfinite_shot_clock_rejected(self):
        parser = arena_mod.build_arg_parser()
        for bad in ("-1", "nan", "inf", "soon"):
            with self.assertRaises(SystemExit):
                with contextlib.redirect_stderr(io.StringIO()):
                    parser.parse_args(["--shot-clock-secs", bad])

    def test_export_pokerstars_flag(self):
        args = arena_mod.build_arg_parser().parse_args(
            ["--export-pokerstars", "/tmp/x.txt"])
        self.assertEqual(args.export_pokerstars, "/tmp/x.txt")
        self.assertIsNone(arena_mod.build_arg_parser().parse_args(
            []).export_pokerstars)


def config_from_args_for_test(args):
    return arena_mod.config_from_args(args)


# ---------------------------------------------------------------------------
# Multi-human table: per-seat tokens, privacy, shot clocks, reconnect, exports
# ---------------------------------------------------------------------------

def _drive_multi_human_arena(
    arena: Arena,
    hands: int,
    policy=None,
    max_steps: int = 30000,
) -> None:
    """Drive a multi-human arena for ``hands`` completed hands."""
    steps = 0
    arena.next_hand()
    while arena.hands_played < hands and steps < max_steps:
        steps += 1
        if arena.table.hand_over:
            arena.next_hand()
            continue
        turn = arena.table.next_to_act()
        if turn is None:
            raise AssertionError(
                f"stuck: street={arena.table.street} "
                f"needs_action={sorted(arena.table.needs_action)}")
        seat = arena.table.seats[turn]
        if seat.kind == "human":
            legal = arena.table.legal_actions(turn)
            if policy is not None:
                action, amount = policy(arena, turn, legal)
            elif legal.get("call"):
                action, amount = "call", None
            elif legal.get("call_allin"):
                action, amount = "call_allin", None
            else:
                action, amount = "check", None
            arena.apply_human_action(turn, action, amount)
            continue
        arena.step()
    if arena.hands_played < hands:
        raise AssertionError(
            f"arena did not reach {hands} hands within {max_steps} steps")


def _hidden_tokens_for_viewer(arena: Arena, viewer_idx: int) -> set:
    """Cards dealt to non-viewer, non-revealed seats (minus board & viewer)."""
    board = _board_tokens(arena)
    own = {card_str(c) for c in arena.table.seats[viewer_idx].hole}
    hidden = set()
    for i, seat in enumerate(arena.table.seats):
        if i != viewer_idx and i not in arena.table.revealed_seats:
            hidden |= {card_str(c) for c in seat.hole}
    return hidden - board - own


@contextmanager
def _running_multi_web(arena: Arena, seat_tokens=None):
    server = build_web_server(arena, port=0, seat_tokens=seat_tokens)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class MultiHumanConfigAndTokenTests(unittest.TestCase):
    def test_human_seats_counts_one_through_five(self):
        parser = arena_mod.build_arg_parser()
        for count in range(1, 6):
            with self.subTest(count=count):
                args = parser.parse_args(["--human-seats", str(count)])
                config = arena_mod.config_from_args(args)
                arena = Arena(config)
                self.assertEqual(len(arena.human_indices), count)
                self.assertEqual(arena.table.n(), count + 1)
                self.assertEqual(len(arena.seat_tokens), count)
                tokens = list(arena.seat_tokens.values())
                self.assertEqual(len(set(tokens)), count)
                for idx in arena.human_indices:
                    tok = arena.seat_tokens[idx]
                    self.assertGreaterEqual(len(tok), 32)
                    self.assertEqual(arena.token_for_seat(idx), tok)
                    self.assertEqual(
                        arena.token_for_seat(arena.table.seats[idx].name), tok)
                    self.assertEqual(arena.seat_for_token(tok), idx)
                self.assertIsNone(arena.seat_for_token("wrong-token"))
                self.assertIsNone(arena.seat_for_token(""))
                self.assertIsNone(arena.seat_for_token(None))
                if count == 1:
                    self.assertEqual(
                        [s.name for s in arena.table.seats],
                        ["hero", "Inkling"])
                    self.assertEqual(arena.hero_token, arena.seat_tokens[0])
                else:
                    expected = [f"hero_{k}" for k in range(1, count + 1)] + [
                        "Inkling"
                    ]
                    self.assertEqual(
                        [s.name for s in arena.table.seats], expected)

    def test_explicit_seat_indices_and_mixed_lineups(self):
        parser = arena_mod.build_arg_parser()

        # Standalone comma-separated indices: seats 0 and 2 are humans, 1 is AI.
        cfg1 = arena_mod.config_from_args(
            parser.parse_args(["--human-seats", "0,2"]))
        a1 = Arena(cfg1)
        self.assertEqual(a1.human_indices, [0, 2])
        self.assertEqual(
            [s.name for s in a1.table.seats], ["hero_1", "Inkling", "hero_2"])

        # Explicit indices matching an explicit --seats lineup keep every bot.
        cfg2 = arena_mod.config_from_args(parser.parse_args([
            "--seats", "human,inkling,human,tight,lag,calling_station",
            "--human-seats", "0,2",
        ]))
        a2 = Arena(cfg2)
        self.assertEqual(a2.human_indices, [0, 2])
        self.assertEqual(
            [s.name for s in a2.table.seats],
            ["hero_1", "Inkling", "hero_2", "tight", "lag", "calling_station"])

        # Explicit indices pointing at non-human bot seats raise ValueError
        # rather than silently dropping bots.
        with self.assertRaisesRegex(ValueError, "non-human"):
            arena_mod.config_from_args(parser.parse_args([
                "--seats", "tight,inkling,lag,calling_station",
                "--human-seats", "0,2",
            ]))

        # Single explicit non-zero human seat index (standalone and matching --seats).
        cfg3_auto = arena_mod.config_from_args(
            parser.parse_args(["--human-seat-indices", "2"]))
        a3_auto = Arena(cfg3_auto)
        self.assertEqual(a3_auto.human_indices, [2])
        self.assertEqual(a3_auto.hero_idx, 2)
        self.assertEqual(
            [s.name for s in a3_auto.table.seats],
            ["Inkling", "tight", "hero"])

        cfg3 = arena_mod.config_from_args(parser.parse_args([
            "--seats", "tight,inkling,human",
            "--human-seat-indices", "2",
        ]))
        a3 = Arena(cfg3)
        self.assertEqual(a3.human_indices, [2])
        self.assertEqual(a3.hero_idx, 2)
        self.assertEqual(
            [s.name for s in a3.table.seats], ["tight", "Inkling", "hero"])

        # Count combined with explicit non-human --seats lineup.
        cfg4 = arena_mod.config_from_args(parser.parse_args([
            "--seats", "inkling,tight,lag",
            "--human-seats", "2",
        ]))
        a4 = Arena(cfg4)
        self.assertEqual(
            [s.name for s in a4.table.seats],
            ["hero_1", "hero_2", "Inkling", "tight", "lag"])

        # Named human seats and duplicate scripted bot disambiguation.
        cfg5 = ArenaConfig(
            seat_kinds=[
                "human:Alice", "inkling", "human:Bob", "tight", "tight"
            ])
        a5 = Arena(cfg5)
        self.assertEqual(
            [s.name for s in a5.table.seats],
            ["Alice", "Inkling", "Bob", "tight_1", "tight_2"])

        # --human-names CLI option.
        cfg6 = arena_mod.config_from_args(parser.parse_args([
            "--human-seats", "3", "--human-names", "Alice,Bob,Carol",
        ]))
        a6 = Arena(cfg6)
        self.assertEqual(
            [s.name for s in a6.table.seats],
            ["Alice", "Bob", "Carol", "Inkling"])

    def test_invalid_multi_human_configs_and_tokens_rejected(self):
        parser = arena_mod.build_arg_parser()
        bad_cli = (
            ["--human-seats", "0"],
            ["--human-seats", "6"],
            ["--human-seats", "-1"],
            ["--human-seats", "0,6"],
            ["--human-seats", "1,1"],
            ["--human-seats", "many"],
            ["--human-seat-indices", "2,2"],
            ["--human-seat-indices", "9"],
            ["--human-seats", "2", "--human-seat-indices", "0"],
        )
        for argv in bad_cli:
            with self.subTest(argv=argv), \
                    contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit):
                parser.parse_args(argv)

        # Out-of-range index for explicit 3-seat lineup.
        with self.assertRaises(ValueError):
            ArenaConfig(
                seat_kinds=["tight", "inkling", "lag"], human_seats=[3])
        # Overwriting the only Inkling seat with a human seat.
        with self.assertRaises(ValueError):
            Arena(ArenaConfig(
                seat_kinds=["tight", "inkling", "lag"], human_seats=[1]))
        # Exceeding 6-max table limit.
        with self.assertRaises(ValueError):
            ArenaConfig(
                seat_kinds=["inkling", "tight", "lag", "calling_station"],
                human_seats=3)
        # Conflicting human position in seat_kinds vs human_seats indices.
        with self.assertRaises(ValueError):
            ArenaConfig(
                seat_kinds=["human", "inkling", "tight"], human_seats=[2])
        # Duplicate custom human names.
        with self.assertRaises(ValueError):
            Arena(ArenaConfig(human_seats=2, human_names=["Same", "Same"]))
        # Duplicate explicit seat tokens.
        with self.assertRaises(ValueError):
            Arena(ArenaConfig(human_seats=2, seat_tokens=["dup", "dup"]))
        # Token assigned to a non-human seat.
        with self.assertRaises(ValueError):
            Arena(ArenaConfig(human_seats=2, seat_tokens={2: "tok-inkling"}))
        # Passing a single seat_token to build_web_server on a multi-human table.
        multi_arena = Arena(ArenaConfig(human_seats=2))
        with self.assertRaises(ValueError):
            build_web_server(multi_arena, port=0, seat_token="only-one")

    def test_web_main_prints_distinct_per_seat_urls_and_single_human_compat(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Multi-human web startup prints one unique #token= URL per seat.
            out_multi = io.StringIO()
            with mock.patch.object(
                ThreadingHTTPServer, "serve_forever",
                side_effect=KeyboardInterrupt,
            ), contextlib.redirect_stdout(out_multi):
                rc = arena_mod.main([
                    "--ui", "web", "--port", "0",
                    "--human-seats", "3",
                    "--out", str(Path(tmp) / "multi"),
                ])
            self.assertEqual(rc, 0)
            multi_txt = out_multi.getvalue()
            tokens_found = _re.findall(r"#token=([A-Za-z0-9_\-]+)", multi_txt)
            self.assertEqual(len(tokens_found), 3)
            self.assertEqual(len(set(tokens_found)), 3)
            for label in ("Seat 1 (hero_1):", "Seat 2 (hero_2):",
                          "Seat 3 (hero_3):"):
                self.assertIn(label, multi_txt)

            # Single-human web startup keeps backward-compatible output.
            out_single = io.StringIO()
            with mock.patch.object(
                ThreadingHTTPServer, "serve_forever",
                side_effect=KeyboardInterrupt,
            ), contextlib.redirect_stdout(out_single):
                rc = arena_mod.main([
                    "--ui", "web", "--port", "0",
                    "--out", str(Path(tmp) / "single"),
                ])
            self.assertEqual(rc, 0)
            single_txt = out_single.getvalue()
            self.assertIn("Inkling Live Arena: http://127.0.0.1:", single_txt)
            self.assertEqual(
                len(_re.findall(r"#token=([A-Za-z0-9_\-]+)", single_txt)), 1)


class MultiHumanCardPrivacyTests(unittest.TestCase):
    def test_five_human_six_max_http_and_engine_privacy_every_step(self):
        """5 humans + Inkling: at every decision point, every human token sees
        ONLY its own hole cards (plus showdown cards, if any), never another
        human's or Inkling's hidden cards."""
        with tempfile.TemporaryDirectory() as tmp, \
                mock_openai_server() as endpoint:
            config = ArenaConfig(
                human_seats=5, seed=19, endpoint=endpoint,
                model="inkling:free", decision_timeout=5.0,
                out_dir=tmp, shot_clock_secs=0.0)
            arena = Arena(config)
            self.assertEqual(len(arena.human_indices), 5)
            # Multi-human build_web_server enforces per-seat tokens by default.
            with _running_multi_web(arena) as base:
                # Missing and wrong tokens are rejected on a multi-human server.
                status, _ = _http(base, "/api/state")
                self.assertEqual(status, 403)
                status, _ = _http(base, "/api/state", token="bad-token")
                self.assertEqual(status, 403)

                checked_states = 0
                for hand_idx in range(3):
                    arena.next_hand()
                    while not arena.table.hand_over:
                        for h_idx in arena.human_indices:
                            hidden = _hidden_tokens_for_viewer(arena, h_idx)
                            seat = arena.table.seats[h_idx]
                            tok = arena.seat_tokens[h_idx]

                            eng = arena.table.public_state(h_idx)
                            self.assertEqual(eng["viewer"], seat.name)
                            self.assertEqual(
                                eng["viewer_hole"], cards_str(seat.hole))
                            self.assertFalse(
                                _card_tokens(eng) & hidden,
                                f"engine leaked hidden cards to {seat.name}")

                            # Header auth and query-param auth both isolate seat.
                            path = (
                                "/api/state" if hand_idx % 2 == 0
                                else f"/api/state?token={tok}"
                            )
                            hdr_tok = tok if hand_idx % 2 == 0 else None
                            status, raw = _http(base, path, token=hdr_tok)
                            self.assertEqual(status, 200)
                            http_state = json.loads(raw)
                            self.assertEqual(http_state["viewer"], seat.name)
                            self.assertEqual(
                                http_state["viewer_hole"], cards_str(seat.hole))
                            self.assertFalse(
                                _card_tokens(http_state) & hidden,
                                f"HTTP leaked hidden cards to {seat.name}")
                            checked_states += 1

                        turn = arena.table.next_to_act()
                        if turn in arena.seat_tokens:
                            legal = arena.table.legal_actions(turn)
                            # Have seat 0 fold on hand 1, seat 2 fold on hand 2
                            # so folded-human privacy is exercised too.
                            if hand_idx == 1 and turn == 0 and legal["fold"]:
                                arena.apply_human_action(turn, "fold")
                            elif hand_idx == 2 and turn == 2 and legal["fold"]:
                                arena.apply_human_action(turn, "fold")
                            elif legal["check"]:
                                arena.apply_human_action(turn, "check")
                            else:
                                arena.apply_human_action(turn, "call")
                        else:
                            arena.step()
                self.assertGreater(checked_states, 30)

    def test_folded_human_cards_never_revealed_after_fold_win_or_showdown(self):
        config = ArenaConfig(
            human_seats=3, human_names=["Alice", "Bob", "Carol"],
            seed=23, shot_clock_secs=0.0)
        arena = Arena(config)

        # Hand 1: everyone folds to one player -> fold-win reveals NO cards.
        arena.start_hand()
        turn = arena.table.next_to_act()
        arena.table.apply_action(turn, "raise", 300)
        while not arena.table.hand_over:
            nxt = arena.table.next_to_act()
            arena.table.apply_action(nxt, "fold")
        self.assertEqual(arena.table.revealed_seats, set())
        for viewer_idx in arena.human_indices:
            view = arena.table.public_state(viewer_idx)
            for i, s in enumerate(view["seats"]):
                if i == viewer_idx:
                    self.assertEqual(
                        s["hole"], cards_str(arena.table.seats[i].hole))
                else:
                    self.assertEqual(
                        s["hole"], "",
                        f"fold-win leaked {s['name']}'s cards to seat {viewer_idx}")

        # Hand 2: Alice folds preflop, Bob folds on flop, Carol + Inkling reach
        # showdown -> Alice and Bob stay hidden from each other and from Carol.
        arena.table.button = arena.table.seat_after(arena.table.button)
        arena.start_hand()
        while not arena.table.hand_over:
            nxt = arena.table.next_to_act()
            name = arena.table.seats[nxt].name
            legal = arena.table.legal_actions(nxt)
            if name == "Alice" and arena.table.street == "preflop":
                if legal["fold"]:
                    arena.table.apply_action(nxt, "fold")
                else:
                    arena.table.apply_action(nxt, "check")
            elif name == "Bob" and arena.table.street == "flop":
                if legal["bet"]:
                    # Have Carol/Inkling bet first so Bob can fold facing a bet.
                    arena.table.apply_action(nxt, "check")
                elif legal["fold"]:
                    arena.table.apply_action(nxt, "fold")
                else:
                    arena.table.apply_action(nxt, "check")
            elif name == "Carol" and arena.table.street == "flop" \
                    and legal["bet"] and not arena.table.seats[1].folded:
                arena.table.apply_action(nxt, "bet", 100)
            else:
                arena.table.apply_action(
                    nxt, "check" if legal["check"] else "call")

        self.assertTrue(arena.table.seats[0].folded)  # Alice folded
        self.assertTrue(arena.table.seats[1].folded)  # Bob folded
        self.assertIn(2, arena.table.revealed_seats)  # Carol reached showdown
        self.assertIn(3, arena.table.revealed_seats)  # Inkling reached showdown

        alice_view = {s["name"]: s["hole"]
                      for s in arena.table.public_state(0)["seats"]}
        bob_view = {s["name"]: s["hole"]
                    for s in arena.table.public_state(1)["seats"]}
        carol_view = {s["name"]: s["hole"]
                      for s in arena.table.public_state(2)["seats"]}

        self.assertNotEqual(alice_view["Alice"], "")
        self.assertEqual(alice_view["Bob"], "")
        self.assertNotEqual(alice_view["Carol"], "")
        self.assertNotEqual(alice_view["Inkling"], "")

        self.assertEqual(bob_view["Alice"], "")
        self.assertNotEqual(bob_view["Bob"], "")
        self.assertNotEqual(bob_view["Carol"], "")
        self.assertNotEqual(bob_view["Inkling"], "")

        self.assertEqual(carol_view["Alice"], "")
        self.assertEqual(carol_view["Bob"], "")
        self.assertNotEqual(carol_view["Carol"], "")
        self.assertNotEqual(carol_view["Inkling"], "")

    def test_cross_seat_action_spoofing_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock_openai_server() as endpoint:
            config = ArenaConfig(
                human_seats=2, human_names=["Alice", "Bob"],
                seed=5, endpoint=endpoint, model="inkling:free",
                out_dir=tmp, shot_clock_secs=0.0)
            arena = Arena(config)
            tok_alice = arena.token_for_seat("Alice")
            tok_bob = arena.token_for_seat("Bob")
            with _running_multi_web(arena) as base:
                # Start hand via state poll; button rotated to 1 (Bob), SB=Inkling,
                # BB=Alice -> Bob (seat 1) acts first preflop in 3-max.
                status, raw = _http(base, "/api/state", token=tok_alice)
                self.assertEqual(status, 200)
                state = json.loads(raw)
                first_actor = state["to_act"]
                other_name = "Alice" if first_actor == "Bob" else "Bob"
                first_tok = tok_bob if first_actor == "Bob" else tok_alice
                other_tok = tok_alice if first_actor == "Bob" else tok_bob

                # Other human tries to act out of turn (even spoofing seat fields).
                status, err = _http(
                    base, "/api/action", token=other_tok,
                    body={"action": "fold", "seat": first_actor, "seat_idx": 1})
                self.assertEqual(status, 400)
                self.assertIn(f"not {other_name}'s turn", err)

                # Correct human acts and succeeds.
                status, ok_body = _http(
                    base, "/api/action", token=first_tok,
                    body={"action": "call"})
                self.assertEqual(status, 200)
                next_state = json.loads(ok_body)
                self.assertNotEqual(next_state["to_act"], first_actor)


class MultiHumanShotClockAndReconnectTests(unittest.TestCase):
    def test_independent_per_seat_clocks_and_polling_isolation(self):
        clock = _FakeClock()
        with tempfile.TemporaryDirectory() as tmp, \
                mock_openai_server() as endpoint:
            config = ArenaConfig(
                human_seats=2, seed=14, endpoint=endpoint,
                model="inkling:free", out_dir=tmp, shot_clock_secs=30.0)
            arena = Arena(config, clock=clock)
            # Seat 0 = hero_1 (BTN), Seat 1 = hero_2 (SB), Seat 2 = Inkling (BB).
            arena.start_hand()
            arena.play_until_human_or_end()
            self.assertEqual(arena.table.next_to_act(), 0)
            self.assertAlmostEqual(arena.clock_remaining(0), 30.0)
            self.assertIsNone(arena.clock_remaining(1))

            tok0 = arena.seat_tokens[0]
            tok1 = arena.seat_tokens[1]
            with _running_multi_web(arena) as base:
                clock.advance(11.0)
                # Seat 1 polling sees its own clock idle, active_seat=hero_1 at
                # 19.0s, and never resets Seat 0's clock.
                status, raw1 = _http(base, "/api/state", token=tok1)
                self.assertEqual(status, 200)
                s1 = json.loads(raw1)
                self.assertIsNone(s1["clock"]["remaining_secs"])
                self.assertEqual(s1["clock"]["active_seat"], "hero_1")
                self.assertAlmostEqual(
                    s1["clock"]["active_remaining_secs"], 19.0)
                self.assertAlmostEqual(arena.clock_remaining(0), 19.0)

                # Seat 0 acts; Seat 1 immediately gets a full fresh 30.0s clock.
                status, _ = _http(
                    base, "/api/action", token=tok0, body={"action": "call"})
                self.assertEqual(status, 200)
                self.assertEqual(arena.table.next_to_act(), 1)
                self.assertIsNone(arena.clock_remaining(0))
                self.assertAlmostEqual(arena.clock_remaining(1), 30.0)

    def test_one_seat_timeout_does_not_penalise_next_human_seat(self):
        clock = _FakeClock()
        with tempfile.TemporaryDirectory() as tmp, \
                mock_openai_server() as endpoint:
            config = ArenaConfig(
                human_seats=2, seed=14, endpoint=endpoint,
                model="inkling:free", out_dir=tmp, shot_clock_secs=30.0)
            arena = Arena(config, clock=clock)
            arena.start_hand()
            arena.play_until_human_or_end()
            self.assertEqual(arena.table.next_to_act(), 0)

            tok0 = arena.seat_tokens[0]
            tok1 = arena.seat_tokens[1]
            with _running_multi_web(arena) as base:
                # Seat 0 stalls 45s (>30s); late action by Seat 0 gets 400 and
                # auto-folds Seat 0, starting Seat 1's fresh 30s clock at t+45s.
                clock.advance(45.0)
                status, err = _http(
                    base, "/api/action", token=tok0, body={"action": "call"})
                self.assertEqual(status, 400)
                self.assertIn("shot clock expired", err)
                self.assertEqual(
                    arena.seat_clock_timeouts, {"hero_1": 1, "hero_2": 0})
                self.assertEqual(
                    arena.current_record["clock_timeouts"],
                    [{"seat": "hero_1", "street": "preflop", "action": "fold"}],
                )
                self.assertEqual(arena.table.next_to_act(), 1)
                self.assertAlmostEqual(arena.clock_remaining(1), 30.0)

                # Seat 1 can act normally within its own fresh 30s clock.
                clock.advance(5.0)
                status, _ = _http(
                    base, "/api/action", token=tok1, body={"action": "call"})
                self.assertEqual(status, 200)
                self.assertEqual(
                    arena.seat_clock_timeouts, {"hero_1": 1, "hero_2": 0})

    def test_per_seat_reconnect_preserves_state_and_remaining_clock(self):
        clock = _FakeClock()
        with tempfile.TemporaryDirectory() as tmp, \
                mock_openai_server() as endpoint:
            config = ArenaConfig(
                human_seats=2, seed=29, endpoint=endpoint,
                model="inkling:free", out_dir=tmp, shot_clock_secs=30.0)
            arena = Arena(config, clock=clock)
            arena.start_hand()
            arena.play_until_human_or_end()
            tok0, tok1 = arena.seat_tokens[0], arena.seat_tokens[1]
            with _running_multi_web(arena) as base:
                _, init0 = _http(base, "/api/state", token=tok0)
                init0 = json.loads(init0)
                clock.advance(9.0)
                # Both seats reconnect independently.
                _, recon0 = _http(base, "/api/state", token=tok0)
                _, recon1 = _http(base, "/api/state", token=tok1)
                recon0, recon1 = json.loads(recon0), json.loads(recon1)
                self.assertEqual(recon0["viewer"], "hero_1")
                self.assertEqual(recon1["viewer"], "hero_2")
                self.assertNotEqual(
                    recon0["viewer_hole"], recon1["viewer_hole"])
                self.assertEqual(recon0["viewer_hole"], init0["viewer_hole"])
                self.assertAlmostEqual(
                    recon0["clock"]["remaining_secs"], 21.0)
                self.assertIsNone(recon1["clock"]["remaining_secs"])

                # Advance turn to hero_2, elapse 14s, reconnect hero_2.
                _http(base, "/api/action", token=tok0, body={"action": "call"})
                clock.advance(14.0)
                _, recon1_turn = _http(base, "/api/state", token=tok1)
                recon1_turn = json.loads(recon1_turn)
                self.assertEqual(recon1_turn["to_act"], "hero_2")
                self.assertAlmostEqual(
                    recon1_turn["clock"]["remaining_secs"], 16.0)


class MultiHumanExportsAndEndToEndTests(unittest.TestCase):
    def test_per_seat_viewer_exports_isolate_each_humans_cards(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock_openai_server() as endpoint:
            config = ArenaConfig(
                seat_kinds=[
                    "human:Alice", "human:Bob", "human:Carol",
                    "inkling", "tight",
                ],
                seed=31, endpoint=endpoint, model="inkling:free",
                mixed_strategy=True, out_dir=tmp, shot_clock_secs=0.0)
            arena = Arena(config)
            arena.open_log(Path(tmp) / "session.jsonl")
            self.addCleanup(lambda: arena.logger and arena.logger.close())
            _fake_reply(arena.client, json.dumps({"strategy": [
                {"action": "check", "prob": 0.5},
                {"action": "call", "prob": 0.5}]}))

            # Policy: fold one human on odd hands so unshown human hands exist.
            def policy(ar, seat_idx, legal):
                if ar.table.hand_number % 2 == 1 and seat_idx == (
                    ar.table.hand_number % 3
                ) and legal["fold"]:
                    return "fold", None
                if legal["call"]:
                    return "call", None
                if legal["call_allin"]:
                    return "call_allin", None
                return "check", None

            _drive_multi_human_arena(arena, hands=6, policy=policy)
            self.assertEqual(arena.hands_played, 6)

            with _running_multi_web(arena) as base:
                for viewer_idx in arena.human_indices:
                    viewer_name = arena.table.seats[viewer_idx].name
                    tok = arena.seat_tokens[viewer_idx]

                    status, txt = _http(
                        base, f"/api/export?format=txt&token={tok}")
                    self.assertEqual(status, 200)
                    blocks = txt.split("PokerStars Hand #")[1:]
                    self.assertEqual(len(blocks), 6)
                    for block, record in zip(blocks, arena.hand_records):
                        shown = set(record.get("showdown_seats", []))
                        board = _card_tokens(record["final_board"])
                        self.assertIn(f"Dealt to {viewer_name} [", block)
                        for d in record["dealt"]:
                            if d["name"] == viewer_name or d["name"] in shown:
                                continue
                            leaked = _card_tokens(d["hole"]) - board
                            self.assertFalse(
                                _card_tokens(block) & leaked,
                                f"{viewer_name}'s txt export leaked "
                                f"{d['name']}'s hidden cards")

                    status, jsonl = _http(
                        base, "/api/export?format=jsonl", token=tok)
                    self.assertEqual(status, 200)
                    self.assertNotIn("strategy", jsonl)
                    self.assertNotIn("pot_awards", jsonl)
                    lines = jsonl.splitlines()
                    self.assertEqual(len(lines), 6)
                    for line, record in zip(lines, arena.hand_records):
                        parsed = json.loads(line)
                        dealt_names = {d["name"] for d in parsed["dealt"]}
                        shown = set(record.get("showdown_seats", []))
                        self.assertIn(viewer_name, dealt_names)
                        self.assertTrue(dealt_names <= {viewer_name} | shown)

                    status, summary_raw = _http(
                        base, "/api/export?format=summary", token=tok)
                    self.assertEqual(status, 200)
                    summary = json.loads(summary_raw)
                    self.assertEqual(summary["hero_name"], viewer_name)
                    self.assertEqual(set(summary["humans"]), {viewer_name})
                    self.assertEqual(set(summary["humans_hud"]), {viewer_name})
                    self.assertEqual(
                        set(summary["players"]), {viewer_name, "Inkling"})
                    self.assertEqual(
                        set(summary["seat_clock_timeouts"]), {viewer_name})

                    status, report = _http(
                        base, "/api/export?format=report", token=tok)
                    self.assertEqual(status, 200)
                    self.assertIn(f"| {viewer_name} |", report)
                    self.assertIn("| Inkling |", report)
                    for other in ({"Alice", "Bob", "Carol"} - {viewer_name}):
                        self.assertNotIn(f"| {other} |", report)

            # Operator summary/report (viewer_only=False) includes all humans.
            op_summary = arena.session_summary()
            self.assertEqual(
                set(op_summary["humans"]), {"Alice", "Bob", "Carol"})
            self.assertEqual(
                set(op_summary["humans_hud"]), {"Alice", "Bob", "Carol"})
            self.assertEqual(
                set(op_summary["seat_clock_timeouts"]),
                {"Alice", "Bob", "Carol"})
            paths = arena.export_session(tmp)
            op_report = Path(paths["report"]).read_text(encoding="utf-8")
            for player in ("Alice", "Bob", "Carol", "Inkling"):
                self.assertIn(f"| {player} |", op_report)

    def test_single_human_six_max_facts_byte_identical_to_main(self):
        """Regression guard: single-human 6-max build_facts() keeps the 2-villain
        HUD cap and stays byte-identical to main for the same seed, whereas
        multi-human tables list all active opponents."""
        import hashlib

        seats = [
            "human", "inkling", "tight", "loose_passive",
            "lag", "calling_station",
        ]
        cfg = ArenaConfig(
            seat_kinds=seats, seed=7,
            endpoint="http://127.0.0.1:8000", model="inkling:free")
        arena = Arena(cfg)
        captured = []

        def fake_chat(system, user):
            captured.append(user)
            return '{"action": "call", "amount": 0}', 1.0

        arena.client.chat = fake_chat
        drive_arena(arena, hands=3)

        expected_first_prompt = (
            "GAME: No-Limit Hold'em 50/100 | HAND #1 | STREET: preflop\n"
            "YOUR HAND: 8d Qd | BOARD: (none)\n"
            "MADE HAND: preflop | EQUITY(vs random): 0.51\n"
            "POT: 1050 (10.5bb) | TO CALL: 300 (3.0bb) | POT ODDS: 4.5:1 "
            "(call 300 to win 1350) | SPR: 9.5\n"
            "YOUR STACK: 10000 (100.0bb) | ACTIVE OPPONENTS: 5 | "
            "STREETS LEFT: 3\n"
            "HUD you: VPIP 0% PFR 0% 3BET 0% CBET 0% WTSD 0% "
            "RIVER-FOLD 0% AF n/a\n"
            "HUD opponents:\n"
            "  hero: VPIP 0% PFR 0% 3BET 0% AF None\n"
            "  tight: VPIP 0% PFR 0% 3BET 0% AF None\n"
            "LEGAL ACTIONS: fold, call 300, raise to 500-10000, all-in 10000\n"
            "Decide your action. Reply with ONLY a JSON object like "
            '{"action": "call", "amount": 0, "rationale": "..."}. '
            "For bets/raises use the raise-to total amount in 'amount'; "
            "use action 'fold', 'check', 'call', 'bet', 'raise' or 'allin'."
        )
        self.assertEqual(len(captured), 13)
        self.assertEqual(captured[0], expected_first_prompt)
        digest = hashlib.sha256(
            "\n===PROMPT===\n".join(captured).encode("utf-8")
        ).hexdigest()
        self.assertEqual(
            digest,
            "d7a62f0fc189699ef2e3bfa7d9e0ba9d2a1b479ffba38a3f428a5fed5d71adb6",
        )

        # Multi-human 6-max includes all 5 active human seats in HUD opponents.
        multi_arena = Arena(ArenaConfig(
            human_seats=5, seed=7,
            endpoint="http://127.0.0.1:8000", model="inkling:free"))
        multi_arena.start_hand()
        for idx in range(5):
            turn = multi_arena.table.next_to_act()
            if turn in multi_arena.seat_tokens:
                multi_arena.apply_human_action(turn, "call")
        facts_multi = arena_mod.build_facts(
            multi_arena.table, multi_arena.inkling_idx,
            multi_arena.hud, rng=random.Random(7))
        for k in range(1, 6):
            self.assertIn(f"  hero_{k}: VPIP ", facts_multi)

    def test_five_human_pokerstars_operator_export_and_chip_conservation(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock_openai_server() as endpoint:
            config = ArenaConfig(
                human_seats=5, seed=41, endpoint=endpoint,
                model="inkling:free", out_dir=tmp, shot_clock_secs=0.0)
            arena = Arena(config)
            _drive_multi_human_arena(arena, hands=8)
            self.assertEqual(
                sum(s.stack for s in arena.table.seats),
                6 * config.starting_stack)
            for record in arena.hand_records:
                self.assertEqual(sum(record["net"].values()), 0)

            out = arena.export_pokerstars(Path(tmp) / "six_max_humans.txt")
            blocks = out.read_text(encoding="utf-8").split(
                "PokerStars Hand #")[1:]
            self.assertEqual(len(blocks), 8)
            for block_body, record in zip(blocks, arena.hand_records):
                block = "PokerStars Hand #" + block_body
                deltas = PokerStarsEndToEndTests._chip_deltas(block)
                for name, chips in record["net"].items():
                    self.assertEqual(
                        deltas.get(name, Decimal(0)), Decimal(chips),
                        f"hand {record['hand_number']} {name} delta mismatch")

    def test_cli_multi_human_hotseat_mode_isolates_hole_cards(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock_openai_server() as endpoint:
            stdout = io.StringIO()
            # Button rotates to seat 1 (hero_2): hero_2 raises 300 preflop,
            # Inkling calls, hero_1 folds preflop, then hero_2 checks down
            # flop/turn/river.
            stdin = io.StringIO("raise 300\nfold\ncheck\ncheck\ncheck\n")
            with mock.patch.object(sys, "stdin", stdin), \
                    contextlib.redirect_stdout(stdout):
                rc = arena_mod.main([
                    "--ui", "cli",
                    "--human-seats", "2",
                    "--hands", "1",
                    "--shot-clock-secs", "0",
                    "--seed", "17",
                    "--endpoint", endpoint,
                    "--model", "inkling:free",
                    "--out", tmp,
                ])
            self.assertEqual(rc, 0)
            rendered = stdout.getvalue()
            logged = json.loads(
                (Path(tmp) / "session.jsonl").read_text().splitlines()[0])
            holes = {d["name"]: d["hole"] for d in logged["dealt"]}
            # First prompt is hero_2 preflop; second prompt is hero_1 preflop;
            # remaining prompts are hero_2 postflop after hero_1 folded.
            first_h2, rest = rendered.split("hero_2 action> ", 1)
            before_h1, after_h1 = rest.split("hero_1 action> ", 1)
            self.assertIn(holes["hero_2"], first_h2)
            self.assertNotIn(holes["hero_1"], first_h2)
            self.assertNotIn(holes["Inkling"], first_h2)

            self.assertIn(holes["hero_1"], before_h1)
            self.assertNotIn(holes["hero_2"], before_h1)
            self.assertNotIn(holes["Inkling"], before_h1)

            # After hero_1 folds, hero_1's cards never appear on hero_2's views
            # or at showdown.
            self.assertNotIn(holes["hero_1"], after_h1)


if __name__ == "__main__":
    unittest.main()


# ---------------------------------------------------------------------------
# Preflop BB option: raise / min-raise / all-in in a limped pot
# ---------------------------------------------------------------------------

class BigBlindOptionTests(unittest.TestCase):
    """Regression: BB option (to_call == 0, current_bet > 0) rejected raises."""

    SB, BB = 50, 100

    def _table(self, n, stacks=None):
        stacks = stacks or [10000] * n
        seats = [Seat(name=f"P{i}", stack=stacks[i]) for i in range(n)]
        table = Table(seats, small_blind=self.SB, big_blind=self.BB, button=0,
                      stack_mode="cash")
        table.start_hand()
        return table

    def _limp_to_bb(self, table):
        """Everyone before the BB limps (SB completes); stop at BB option."""
        while True:
            turn = table.next_to_act()
            la = table.legal_actions(turn)
            if la["check"] and table.current_bet == self.BB \
                    and table.seats[turn].bet_this_street == self.BB:
                return turn
            table.apply_action(turn, "call")

    def _record(self, table):
        """Mirror Arena._finish_hand's record for export tests."""
        table.finish_stat_events()
        rec = {
            "hand_number": table.hand_number, "button_seat": table.button,
            "seats": [{"name": s.name, "start_stack": s.start_stack}
                      for s in table.seats],
            "dealt": [{"name": s.name, "hole": cards_str(s.hole)}
                      for s in table.seats],
            "history": table.history,
            "actions": [h for h in table.history if h.get("type") == "action"],
            "results": table.showdown_results,
            "showdown_seats": sorted(
                table.seats[i].name for i in table.revealed_seats),
            "pot_awards": [dict(p) for p in table.pot_awards],
            "pot_total": table.pot_total(),
            "final_board": cards_str(table.board),
            "boards": [],
        }
        for h in table.history:
            if h.get("type") == "blinds":
                rec.update(sb_name=h["sb"], bb_name=h["bb"],
                           sb_amount=h["sb_amount"], bb_amount=h["bb_amount"])
        return rec

    def _check_option_state(self, n):
        table = self._table(n)
        bb = self._limp_to_bb(table)
        la = table.legal_actions(bb)
        self.assertTrue(la["check"])
        self.assertIsNone(la["bet"])
        self.assertEqual(la["raise"], (2 * self.BB, 10000))
        return table, bb

    def test_option_legal_actions_all_table_sizes(self):
        for n in (2, 3, 6):
            with self.subTest(n=n):
                self._check_option_state(n)

    def test_bb_option_raise_all_table_sizes(self):
        for n in (2, 3, 6):
            with self.subTest(n=n):
                table, bb = self._check_option_state(n)
                table.apply_action(bb, "raise", 400)
                self.assertEqual(table.current_bet, 400)
                self.assertEqual(table.seats[bb].bet_this_street, 400)
                self.assertEqual(table.min_raise_to, 700)
                last = [h for h in table.history if h["type"] == "action"][-1]
                self.assertEqual(last["action"], "raises to")
                self.assertEqual(last["amount"], 400)
                self.assertNotIn(bb, table.needs_action)
                # Every limper now owes a response to the raise.
                others = {i for i, s in enumerate(table.seats)
                          if i != bb and s.active}
                self.assertEqual(table.needs_action, others)
                for i in others:
                    self.assertEqual(table.legal_actions(i)["call"], 400 - (
                        table.seats[i].bet_this_street))

    def test_bb_option_min_raise_and_below_min_rejected(self):
        for n in (2, 3, 6):
            with self.subTest(n=n):
                table, bb = self._check_option_state(n)
                with self.assertRaises(LegalActionError):
                    table.apply_action(bb, "raise", 150)
                with self.assertRaises(LegalActionError):
                    table.apply_action(bb, "raise", 100)
                table.apply_action(bb, "raise", 200)
                self.assertEqual(table.current_bet, 200)
                self.assertEqual(table.min_raise_to, 300)

    def test_bb_option_bet_verb_is_treated_as_raise(self):
        table, bb = self._check_option_state(3)
        table.apply_action(bb, "bet", 300)
        last = [h for h in table.history if h["type"] == "action"][-1]
        self.assertEqual(last["action"], "raises to")

    def test_bb_option_allin_all_table_sizes(self):
        for n in (2, 3, 6):
            with self.subTest(n=n):
                table, bb = self._check_option_state(n)
                table.apply_action(bb, "allin")
                self.assertTrue(table.seats[bb].all_in)
                self.assertEqual(table.current_bet, 10000)
                last = [h for h in table.history if h["type"] == "action"][-1]
                self.assertEqual(last["action"], "raises all-in to")
                self.assertEqual(last["amount"], 10000)

    def test_bb_option_allin_via_raise_amount(self):
        table, bb = self._check_option_state(3)
        table.apply_action(bb, "raise", 10000)
        self.assertTrue(table.seats[bb].all_in)

    def test_bb_option_short_stack_allin_is_short_raise(self):
        # BB has 150 total: shove of 150 is below min-raise-to 200.
        table = self._table(3, stacks=[10000, 10000, 150])
        bb = self._limp_to_bb(table)
        la = table.legal_actions(bb)
        self.assertEqual(la["raise"], (150, 150))
        with self.assertRaises(LegalActionError):
            table.apply_action(bb, "raise", 120)
        table.apply_action(bb, "allin")
        self.assertEqual(table.current_bet, 150)
        self.assertEqual(table.min_raise_to, 200)  # not reopened
        self.assertTrue(table.seats[bb].all_in)

    def test_bb_option_check_still_works(self):
        table, bb = self._check_option_state(6)
        table.apply_action(bb, "check")
        self.assertEqual(table.street, "flop")
        self.assertEqual(table.current_bet, 0)

    def test_bb_option_stat_events(self):
        table, bb = self._check_option_state(3)
        table.apply_action(bb, "raise", 400)
        for i in range(3):
            if i != bb:
                table.apply_action(i, "fold")
        table.finish_stat_events()
        ev = table.stat_events[bb]
        self.assertIn("vpip", ev)
        self.assertIn("pfr", ev)
        self.assertNotIn("threebet", ev)  # first raise of the hand
        self.assertNotIn("threebet_opp", ev)
        self.assertTrue(table.hand_over)

    def test_limped_pot_reraise_is_threebet(self):
        table, bb = self._check_option_state(3)
        table.apply_action(bb, "raise", 400)
        nxt = table.next_to_act()
        table.apply_action(nxt, "raise", 1000)
        table.finish_stat_events()
        self.assertIn("threebet", table.stat_events[nxt])

    def test_postflop_opening_bet_unaffected(self):
        table, bb = self._check_option_state(3)
        table.apply_action(bb, "check")
        self.assertEqual(table.current_bet, 0)
        actor = table.next_to_act()
        la = table.legal_actions(actor)
        self.assertEqual(la["bet"], (self.BB, 9900))
        self.assertIsNone(la["raise"])
        table.apply_action(actor, "bet", 200)
        last = [h for h in table.history if h["type"] == "action"][-1]
        self.assertEqual(last["action"], "bets")
        # "raise" with nothing to raise is still an opening bet, not an error.
        table2, bb2 = self._check_option_state(3)
        table2.apply_action(bb2, "check")
        table2.apply_action(table2.next_to_act(), "raise", 300)
        last = [h for h in table2.history if h["type"] == "action"][-1]
        self.assertEqual(last["action"], "bets")

    def test_raise_below_current_bet_when_to_call_zero_rejected(self):
        table, bb = self._check_option_state(2)
        with self.assertRaises(LegalActionError):
            table.apply_action(bb, "raise", 50)

    def test_call_with_nothing_owed_is_rejected_not_recursed(self):
        table, bb = self._check_option_state(2)
        with self.assertRaises(LegalActionError):
            table.apply_action(bb, "call")

    def test_short_blind_other_cases(self):
        # BB posts its whole 100 stack: all-in blind never gets an option.
        table = self._table(3, stacks=[10000, 10000, 100])
        self.assertTrue(table.seats[2].all_in)
        self.assertEqual(table.current_bet, 100)
        # BB is all-in: it never gets an option.
        self.assertNotIn(2, table.needs_action)

    def test_bb_raise_exports_pokerstars_and_evaluator(self):
        import pokerstars_export
        for n in (2, 3, 6):
            for shove in (False, True):
                with self.subTest(n=n, shove=shove):
                    table, bb = self._check_option_state(n)
                    if shove:
                        table.apply_action(bb, "allin")
                    else:
                        table.apply_action(bb, "raise", 400)
                    while table.next_to_act() is not None:
                        table.apply_action(table.next_to_act(), "fold")
                    self.assertTrue(table.hand_over)
                    rec = self._record(table)
                    text = hand_to_pokerstars(rec, self.BB, self.SB)
                    bbname = f"P{bb}"
                    amt = "100.00" if shove else "4.00"
                    self.assertIn(f"{bbname}: raises ", text)
                    self.assertIn(f"to ${amt}", text)
                    if shove:
                        self.assertIn("and is all-in", text)
                    # poker-lab evaluator schema -> PokerStars export.
                    ev = hand_to_evaluator_record(rec, self.SB, self.BB)
                    raise_events = [e for e in ev["events"]
                                    if e["event"] == "act"
                                    and e["action"]["type"] == "raise_to"]
                    self.assertEqual(len(raise_events), 1)
                    self.assertEqual(raise_events[0]["seat"], bb)
                    ps = pokerstars_export.Exporter(
                        hero="P0", hero_seat=0,
                        seat_names=[f"P{i}" for i in range(n)]).export([ev])
                    self.assertIn(f"{bbname}: raises ", ps)
                    # Blinds precede the HOLE CARDS marker, which the shared
                    # helper treats as a street reset; drop it so preflop
                    # raise-to arithmetic includes the posted blinds.
                    ps_flat = ps.replace("*** HOLE CARDS ***\n", "")
                    deltas = PokerStarsEndToEndTests._chip_deltas(ps_flat)
                    self.assertEqual(sum(deltas.values()), Decimal(0))
                    for seat in table.seats:
                        self.assertEqual(deltas[seat.name],
                                         seat.stack - 10000)

    def test_chips_conserved_after_bb_shove_called(self):
        table, bb = self._check_option_state(3)
        table.apply_action(bb, "allin")
        while table.next_to_act() is not None:
            actor = table.next_to_act()
            table.apply_action(actor, "call")
        self.assertTrue(table.hand_over)
        self.assertEqual(sum(s.stack for s in table.seats), 30000)
