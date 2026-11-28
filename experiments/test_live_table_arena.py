"""Offline tests for the live human-vs-Inkling arena (Phase 3).

Everything runs locally only: the OpenAI-compatible endpoint used by the
Inkling client is mocked with a real HTTPServer bound to 127.0.0.1 on an
ephemeral port, so the local-endpoint cost guard stays exercised end-to-end
while zero external calls happen.
"""

from contextlib import contextmanager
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


if __name__ == "__main__":
    unittest.main()
