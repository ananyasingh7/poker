#!/usr/bin/env python3
"""Parity and contract tests for experiments/canonical_schema.py."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import canonical_schema as cs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "target/debug/poker-lab"


class RustParityTests(unittest.TestCase):
    """Verify byte/field-level parity between Python canonical_schema and Rust poker-lab."""

    def test_live_rust_poker_lab_parity_decision_aids_and_hud_tracker(self):
        if not LAB.is_file():
            self.skipTest(f"poker-lab binary not built at {LAB}")

        captured_requests: list[dict] = []

        class MockOpenRouter(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length))
                captured_requests.append(body)
                obs = json.loads(body["messages"][1]["content"])
                legal = obs["legal"]
                if legal.get("check"):
                    reply = '{"action":"check","amount":null}'
                elif legal.get("call") is not None:
                    reply = '{"action":"call","amount":null}'
                else:
                    reply = '{"action":"fold","amount":null}'
                resp = {
                    "choices": [{
                        "finish_reason": "stop",
                        "message": {"content": reply},
                    }]
                }
                encoded = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        server = HTTPServer(("127.0.0.1", 0), MockOpenRouter)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                cfg = {
                    "model": "test-parity",
                    "local_port": port,
                    "seats": 6,
                    "model_seat": 0,
                    "hands": 25,
                    "seed": 777001,
                    "scaffold": "features",
                    "memory": "stats",
                    "max_tokens": 64,
                    "max_requests": 1000,
                    "spend_limit_usd": 0.0001,
                    "opponents": "mixed",
                    "reset_stacks": True,
                }
                cfg_path = tmp_path / "cfg.json"
                cfg_path.write_text(json.dumps(cfg))
                run_dir = tmp_path / "run"
                res = subprocess.run(
                    [str(LAB), "openrouter", str(cfg_path), str(run_dir)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(res.returncode, 0, msg=res.stderr)

                # Replay seat-0.jsonl with Python HudTracker and compare EVERY decision request!
                seat_lines = [
                    json.loads(line)
                    for line in (run_dir / "seat-0.jsonl").read_text().splitlines()
                    if line.strip()
                ]
                tracker = cs.HudTracker(20)
                req_idx = 0
                checked_postflop = 0
                checked_after_window = 0
                for hand_idx, views in enumerate(seat_lines):
                    for v in views:
                        if v.get("legal") is None:
                            continue
                        rust_body = captured_requests[req_idx]
                        req_idx += 1
                        rust_sys = rust_body["messages"][0]["content"]
                        rust_obs = json.loads(rust_body["messages"][1]["content"])

                        py_sys = cs.canonical_system_prompt(has_memory=True, has_aids=True)
                        py_obs = cs.build_canonical_observation(
                            v, include_aids=True, hud_tracker=tracker
                        )

                        self.assertEqual(py_sys, rust_sys)
                        self.assertEqual(py_obs["decision_aids"], rust_obs["decision_aids"])
                        self.assertEqual(
                            py_obs["completed_hand_stats"],
                            rust_obs["completed_hand_stats"],
                        )
                        self._assert_json_close(py_obs["hud_stats"], rust_obs["hud_stats"])
                        self.assertEqual(
                            py_obs["stats_definitions"],
                            rust_obs["stats_definitions"],
                        )
                        if v["street"] != "Preflop":
                            checked_postflop += 1
                        if hand_idx >= 21:
                            checked_after_window += 1
                    # Observe completed hand view (exact same moment Rust OpenRouterAgent does).
                    tracker.observe(views[-1])

                self.assertEqual(req_idx, len(captured_requests))
                self.assertGreater(checked_postflop, 5)
                self.assertGreater(checked_after_window, 2)
        finally:
            server.shutdown()
            server.server_close()

    def _assert_json_close(self, a, b):
        if isinstance(a, dict) and isinstance(b, dict):
            self.assertEqual(set(a.keys()), set(b.keys()))
            for k in a:
                self._assert_json_close(a[k], b[k])
        elif isinstance(a, list) and isinstance(b, list):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self._assert_json_close(x, y)
        elif isinstance(a, float) and isinstance(b, float):
            self.assertAlmostEqual(a, b, places=12)
        else:
            self.assertEqual(a, b)


class PokerBenchTranslatorTests(unittest.TestCase):
    def test_detect_street_ignores_your_turn_phrase(self):
        preflop = (
            "Before the flop, UTG raise 2.0, CO call.\n"
            "Now it is your turn to make a move.\n"
            "To remind you, the current pot size is 7.5 chips."
        )
        flop = (
            "Before the flop, HJ raise 2.0 chips, and BB call.\n"
            "The flop comes Ten Of Heart, Four Of Club, and Five Of Diamond, then BB check.\n"
            "Now it is your turn to make a move.\n"
        )
        turn = (
            "The flop comes Ten Of Heart, Four Of Club, and Five Of Diamond, then BB check.\n"
            "The turn comes Eight Of Diamond, then BB check, and BTN bet 4 chips.\n"
            "Now it is your turn to make a move.\n"
        )
        river = (
            "The flop comes Ten Of Heart, Four Of Club, and Five Of Diamond.\n"
            "The turn comes Eight Of Diamond.\n"
            "The river comes Seven Of Club, then BB check.\n"
            "Now it is your turn to make a move.\n"
        )
        self.assertEqual(cs.detect_pokerbench_street(preflop), "preflop")
        self.assertEqual(cs.detect_pokerbench_street(flop), "flop")
        self.assertEqual(cs.detect_pokerbench_street(turn), "turn")
        self.assertEqual(cs.detect_pokerbench_street(river), "river")

    def test_pokerbench_river_translation_and_decision_aids(self):
        row = {
            "instruction": (
                "The small blind is 0.5 chips and the big blind is 1 chips. Everyone started with 100 chips.\n"
                "The player positions involved in this game are UTG, HJ, CO, BTN, SB, BB.\n"
                "In this hand, your position is HJ, and your holding is [King of Diamond and Jack of Spade].\n"
                "Before the flop, HJ raise 2.0 chips, and BB call. Assume that all other players that is not mentioned folded.\n"
                "The flop comes King Of Spade, Seven Of Heart, and Two Of Diamond, then BB check, and HJ check.\n"
                "The turn comes Jack Of Club, then BB check, HJ bet 3 chips, BB raise 10 chips, and HJ call.\n"
                "The river comes Seven Of Club, then BB check.\n\n"
                "Now it is your turn to make a move.\n"
                "To remind you, the current pot size is 24.0 chips, and your holding is [King of Diamond and Jack of Spade]."
            ),
            "output": "bet 18",
        }
        translated = cs.pokerbench_to_canonical(row, chip_scale=10)
        obs = translated["observation"]
        self.assertEqual(translated["street"], "river")
        self.assertEqual(obs["street"], "River")
        self.assertEqual(obs["seat"], 4)  # HJ
        self.assertEqual(obs["pot"], 240)
        self.assertEqual(obs["hole"], ["Kd", "Js"])
        self.assertEqual(obs["board"], ["Ks", "7h", "2d", "Jc", "7c"])
        self.assertEqual(obs["decision_aids"]["made_hand"], "two_pair")
        self.assertEqual(obs["decision_aids"]["position"], "hijack")
        self.assertTrue(obs["decision_aids"]["in_position_postflop"])
        self.assertEqual(obs["decision_aids"]["to_call"], 0)
        self.assertEqual(translated["gold_canonical"], ("raise_to", 180))
        self.assertTrue(cs.is_legal_canonical_action("raise_to", 180, obs["legal"]))
        self.assertEqual(
            cs.canonical_to_pokerbench_action("raise_to", 180, obs["legal"], chip_scale=10),
            ("bet", 18.0),
        )

    def test_pokerbench_facing_bet_maps_raise_to_raise(self):
        row = {
            "instruction": (
                "The small blind is 0.5 chips and the big blind is 1 chips. Everyone started with 100 chips.\n"
                "In this hand, your position is BB, and your holding is [Seven of Diamond and Six of Diamond].\n"
                "Before the flop, BTN raise 2.5 chips, and BB call. Assume that all other players that is not mentioned folded.\n"
                "The flop comes Ten Of Diamond, Six Of Heart, and Four Of Heart, then BB check, and BTN check.\n"
                "The turn comes Eight Of Diamond, then BB check, and BTN bet 4 chips.\n"
                "Now it is your turn to make a move.\n"
                "To remind you, the current pot size is 9.0 chips, and your holding is [Seven of Diamond and Six of Diamond]."
            ),
            "output": "raise 13",
        }
        translated = cs.pokerbench_to_canonical(row, chip_scale=10)
        obs = translated["observation"]
        self.assertEqual(translated["street"], "turn")
        self.assertEqual(obs["pot"], 90)
        self.assertEqual(obs["legal"]["call"], 40)
        self.assertEqual(obs["decision_aids"]["draws"]["flush_draw"], True)
        self.assertEqual(obs["decision_aids"]["draws"]["straight_completing_ranks"], 2)
        self.assertEqual(translated["gold_canonical"], ("raise_to", 130))
        self.assertEqual(
            cs.canonical_to_pokerbench_action("raise_to", 130, obs["legal"], chip_scale=10),
            ("raise", 13.0),
        )


class SlumbotTranslatorTests(unittest.TestCase):
    def test_slumbot_explicit_position_and_structured_history(self):
        # The exact bug from Dec 1 trace: BB facing preflop b200c/ on monotone 8c 7c 4c holding Js 8s.
        tracker = cs.HudTracker(20)
        res = cs.slumbot_to_canonical(
            client_pos=0,  # BB
            action_str="b200c/",
            hole_cards=["Js", "8s"],
            board=["8c", "7c", "4c"],
            hud_tracker=tracker,
        )
        obs = res["observation"]
        self.assertEqual(obs["seat"], 1)
        self.assertEqual(obs["button"], 0)
        self.assertEqual(obs["street"], "Flop")
        self.assertEqual(obs["decision_aids"]["position"], "big_blind")
        self.assertFalse(obs["decision_aids"]["in_position_postflop"])
        self.assertEqual(obs["decision_aids"]["made_hand"], "pair")
        self.assertEqual(obs["decision_aids"]["board_texture"]["suit_counts"]["monotone"], True)
        self.assertEqual(obs["pot"], 400)
        self.assertTrue(obs["legal"]["check"])
        self.assertIsNone(obs["legal"]["call"])
        # No raw wire string 'b200c/' anywhere in observation!
        self.assertNotIn("b200c/", json.dumps(obs))
        # History shows structured blind + raise_to(200) + call + flop board.
        self.assertEqual(obs["history"][2], {"event": "act", "seat": 0, "action": {"type": "raise_to", "amount": 200}})
        self.assertEqual(obs["history"][3], {"event": "act", "seat": 1, "action": {"type": "call"}})
        self.assertEqual(obs["history"][4]["event"], "board")
        self.assertIn("hud_stats", obs)

    def test_slumbot_hud_accumulates_recent_20(self):
        tracker = cs.HudTracker(20)
        completed = cs.slumbot_to_canonical(
            client_pos=1,  # SB/BTN
            action_str="b200c/kb300c/kk/kb600f",
            hole_cards=["As", "Kd"],
            board=["Ah", "7c", "2d", "9s", "3h"],
            complete=True,
        )
        tracker.observe(completed["view"])
        hud = tracker.tracker_json()
        # Seat 1 (BB) faced a river bet (600) and folded.
        self.assertEqual(hud[1]["recent_20"]["hud"]["river_faced_bets"], 1)
        self.assertEqual(hud[1]["recent_20"]["hud"]["river_folds_to_bets"], 1)
        self.assertEqual(hud[1]["recent_20"]["fold_to_river_bet_rate"], 1.0)


class ActionParserTests(unittest.TestCase):
    def test_parses_think_and_canonical_json(self):
        legal = {"fold": True, "check": False, "call": 30, "min_raise_to": 60, "max_raise_to": 200, "short_all_in_to": None}
        parsed = cs.parse_canonical_action(
            '<think>Pot odds are 25%, we have top set.</think>\n{"action":"raise_to","amount":120}',
            legal=legal,
        )
        self.assertEqual(parsed["action"], "raise_to")
        self.assertEqual(parsed["amount"], 120)
        self.assertIn("top set", parsed["thinking"])

    def test_normalizes_call_amount_matching_legal_call(self):
        legal = {"fold": True, "check": False, "call": 30, "min_raise_to": 60, "max_raise_to": 200, "short_all_in_to": None}
        parsed = cs.parse_canonical_action('{"action":"call","amount":30}', legal=legal)
        self.assertEqual(parsed["action"], "call")
        self.assertIsNone(parsed["amount"])

    def test_rejects_illegal_raise(self):
        legal = {"fold": True, "check": False, "call": 30, "min_raise_to": 60, "max_raise_to": 200, "short_all_in_to": None}
        with self.assertRaises(ValueError):
            cs.parse_canonical_action('{"action":"raise_to","amount":45}', legal=legal)


class CanonicalSFTBuilderTests(unittest.TestCase):
    def test_canonical_stage2a_and_stage2b_with_real_hud_ev_weights_and_star_cot(self):
        import build_fulltable_sft as sft

        # 1. Stage 2A PokerBench: 100% non-null pot, exact decision_aids, STaR rejection teacher.
        pb_rows = [
            {
                "instruction": (
                    "The small blind is 0.5 chips and the big blind is 1 chips. Everyone started with 100 chips.\n"
                    "In this hand, your position is HJ, and your holding is [King of Diamond and Jack of Spade].\n"
                    "Before the flop, HJ raise 2.0 chips, and BB call. Assume that all other players that is not mentioned folded.\n"
                    "The flop comes King Of Spade, Seven Of Heart, and Two Of Diamond, then BB check, and HJ check.\n"
                    "The turn comes Jack Of Club, then BB check, HJ bet 3 chips, BB raise 10 chips, and HJ call.\n"
                    "The river comes Seven Of Club, then BB check.\n\n"
                    "Now it is your turn to make a move.\n"
                    "To remind you, the current pot size is 24.0 chips, and your holding is [King of Diamond and Jack of Spade]."
                ),
                "output": "bet 18",
            },
            {
                "instruction": (
                    "The small blind is 0.5 chips and the big blind is 1 chips. Everyone started with 100 chips.\n"
                    "In this hand, your position is BB, and your holding is [Nine of Spade and Seven of Spade].\n"
                    "Before the flop, UTG raise 2.0, CO call, and BTN call. Assume that all other players that is not mentioned folded.\n"
                    "Now it is your turn to make a move.\n"
                    "To remind you, the current pot size is 7.5 chips, and your holding is [Nine of Spade and Seven of Spade]."
                ),
                "output": "fold",
            },
        ]

        def stub_teacher(sys_prompt, user_json, legal, action, amount):
            obs = json.loads(user_json)
            self.assertIn("decision_aids", obs)
            self.assertGreater(obs["pot"], 0)
            return f"Analyzed {obs['street']} with pot {obs['pot']} and chose {action}."

        examples_2a, stats_2a = sft.build_canonical_stage2a_examples(
            pb_rows, teacher_fn=stub_teacher, max_class_share=1.0
        )
        self.assertEqual(stats_2a["total"], 2)
        self.assertEqual(stats_2a["non_null_pot"], 2)
        self.assertEqual(stats_2a["by_street"], {"river": 1, "preflop": 1})
        self.assertGreater(examples_2a[0]["weight"], examples_2a[1]["weight"])

        # 2. Stage 2B Rust lab run dir: real seat-0.jsonl HUD + decisions.jsonl EV grades + notebook!
        sample_run = ROOT / "runs/phase1-harvest-seed-3000001/station_to_overfolder/fresh_obs_notes/seed-3000001"
        if sample_run.is_dir():
            examples_2b, stats_2b = sft.build_canonical_stage2b_from_run_dir(
                sample_run,
                teacher_fn=stub_teacher,
                require_graded=True,
                use_optimal_label=True,
                max_class_share=1.0,
                allow_sealed_seeds=True,  # fixture is from sealed seed 3000001
            )
            self.assertGreater(stats_2b["total"], 20)
            # Every post-hand-1 example carries real non-empty HUD stats!
            self.assertGreater(stats_2b["with_hud"], 20)
            self.assertGreater(stats_2b["with_notebook"], 10)
            self.assertGreater(stats_2b["mean_weight"], 1.5)
            # Check that a huge missed river value bet (hand 3: 77 set folded for 131.7bb loss)
            # is relabeled to optimal raise_to 120 with high EV weight!
            h3 = [e for e in examples_2b if e["meta"]["hand"] == 3 and e["meta"]["graded_street"] == "river"]
            self.assertEqual(len(h3), 1)
            self.assertEqual(h3[0]["action"], "raise_to")
            self.assertEqual(h3[0]["amount"], 120)
            self.assertGreater(h3[0]["weight"], 5.0)
            obs3 = json.loads(h3[0]["user"])
            self.assertEqual(obs3["decision_aids"]["made_hand"], "three_of_a_kind")
            self.assertIn("hud_stats", obs3)
            self.assertIn("recent_20", obs3["hud_stats"][1])

    def test_parallel_resume_deadline_and_recorded_optimal_reuse(self):
        import datetime
        import tempfile
        import threading
        import time

        from experiments import build_fulltable_sft as sft

        # 1. parse_stop_at rollover + min with max_minutes
        base_dt = datetime.datetime(2026, 12, 5, 23, 30, 0)
        base_ts = base_dt.timestamp()
        d_next = sft.parse_stop_at("06:50", now=base_ts)
        expected_next = datetime.datetime(2026, 12, 6, 6, 50, 0).timestamp()
        self.assertEqual(d_next, expected_next)
        d_capped = sft.parse_stop_at("06:50", max_minutes=30.0, now=base_ts)
        self.assertEqual(d_capped, base_ts + 1800.0)

        # 2. Stage 2A parallel workers + incremental resume skips both hits and misses
        pb_rows = [
            {
                "instruction": (
                    "You are a specialist in playing 6-handed No Limit Texas Holdem.\n"
                    f"In this hand, your position is BTN, and your holding is [{c1} and {c2}].\n"
                    "Before the flop, BTN raise 2.5 chips, BB call.\n"
                    "The flop comes Two of Club, Seven of Diamond, Jack of Heart, then BB check.\n"
                    "Now it is your turn to make a move.\n"
                    "To remind you, the current pot size is 5.5 chips."
                ),
                "output": "check",
            }
            for c1, c2 in [
                ("Ace of Spade", "King of Spade"),
                ("Queen of Heart", "Ten of Club"),
                ("Nine of Spade", "Eight of Spade"),
                ("Six of Diamond", "Five of Diamond"),
            ]
        ]

        seen_calls: list[str] = []
        call_lock = threading.Lock()

        def flaky_teacher(sys_prompt, user_json, legal, action, amount):
            with call_lock:
                seen_calls.append(user_json)
                idx = len(seen_calls)
            # First two succeed, third misses
            if idx == 3:
                return None
            return f"Worker evaluated {action} cleanly on call {idx}."

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "stage2a.jsonl"
            ex1, st1 = sft.build_canonical_stage2a_examples(
                pb_rows,
                teacher_fn=flaky_teacher,
                max_class_share=1.0,
                workers=2,
                out_path=out_path,
                resume=False,
                max_teacher_spots=3,
            )
            self.assertEqual(st1["total"], 2)
            self.assertEqual(st1["rejected"].get("rejection_sampled_miss"), 1)
            self.assertEqual(len(seen_calls), 3)

            # Resume should only call teacher on the 4th (unattempted) row!
            ex2, st2 = sft.build_canonical_stage2a_examples(
                pb_rows,
                teacher_fn=lambda *a: "Resumed fourth row.",
                max_class_share=1.0,
                workers=2,
                out_path=out_path,
                resume=True,
            )
            self.assertEqual(st2["total"], 3)
            self.assertEqual(st2["new_this_run"], 1)
            self.assertEqual(len(out_path.read_text().splitlines()), 3)

            # Already-expired deadline stops immediately with 0 new calls
            deadline_calls = 0

            def should_not_run(*_a):
                nonlocal deadline_calls
                deadline_calls += 1
                return "nope"

            out_dead = Path(tmp) / "stage2a_dead.jsonl"
            ex_d, st_d = sft.build_canonical_stage2a_examples(
                pb_rows,
                teacher_fn=should_not_run,
                max_class_share=1.0,
                workers=2,
                deadline_epoch=time.time() - 5.0,
                out_path=out_dead,
            )
            self.assertEqual(deadline_calls, 0)
            self.assertEqual(st_d["total"], 0)
            self.assertTrue(st_d["stopped_by_deadline"])

        # 3. Stage 2B recorded_optimal reuse + EV-regret priority order on a real v3 run dir
        v3_run = ROOT / "runs/switching-learning/v3/station_to_overfolder/tracker_plus_notes/seed-3000001"
        if v3_run.is_dir():
            visited_losses: list[float] = []

            def recording_teacher(sys_prompt, user_json, legal, action, amount):
                visited_losses.append(1.0)
                return f"Corrected to {action} ({amount})."

            ex_v3, st_v3 = sft.build_canonical_stage2b_from_run_dirs(
                [v3_run],
                teacher_fn=recording_teacher,
                require_graded=True,
                reuse_optimal_traces=True,
                prioritize_by_ev=True,
                max_teacher_spots=5,
                max_class_share=1.0,
                workers=1,
            )
            # Free recorded optimal traces harvested with 0 teacher calls, plus 5 highest-EV mistakes!
            self.assertGreater(st_v3["reused_optimal_this_run"], 15)
            self.assertEqual(st_v3["rejection_sampled_this_run"], 5)
            self.assertEqual(len(visited_losses), 5)
            sampled = [e for e in ex_v3 if e["meta"]["cot_source"] == "rejection_sampled"]
            regrets = [e["meta"]["regret_bb"] for e in sampled]
            self.assertEqual(regrets, sorted(regrets, reverse=True))
            self.assertGreater(regrets[0], 20.0)

    def test_tinker_free_teacher_guards_and_batched_sampling(self):
        import datetime
        from types import SimpleNamespace

        from experiments import build_fulltable_sft as sft

        # 1. Refuses any non-:free model immediately
        with self.assertRaises(RuntimeError):
            sft.make_tinker_free_rejection_teacher(
                "thinkingmachines/Inkling-2-Mini",
                clock=lambda: datetime.datetime(2026, 12, 6, 1, 0, 0),
            )

        # 2. Refuses starting outside 23:30-05:30 window
        with self.assertRaises(RuntimeError):
            sft.make_tinker_free_rejection_teacher(
                "thinkingmachines/Inkling-2-Mini:peft:65536:free",
                clock=lambda: datetime.datetime(2026, 12, 5, 22, 0, 0),
            )

        # 3. Batched num_samples=3 picks matching sample & extracts thinking trace
        class FakeRenderer:
            def get_stop_sequences(self):
                return [200006]

            def build_generation_prompt(self, messages, effort=0.3):
                self.last_effort = effort
                return messages

            def parse_response(self, tokens):
                if tokens == [1]:
                    return (
                        {
                            "role": "assistant",
                            "content": [
                                {"type": "thinking", "thinking": "Check is too passive."},
                                {"type": "text", "text": '{"action":"check","amount":null}'},
                            ],
                        },
                        "stop_sequence",
                    )
                return (
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": "Top set vs station: value bet 20."},
                            {"type": "text", "text": '{"action":"raise_to","amount":20}'},
                        ],
                    },
                    "stop_sequence",
                )

        sample_calls = []

        class FakeSampler:
            def sample(self, *, prompt, num_samples, sampling_params):
                sample_calls.append((num_samples, sampling_params))
                return SimpleNamespace(
                    sequences=[
                        SimpleNamespace(tokens=[1]),
                        SimpleNamespace(tokens=[2]),
                    ]
                )

        class FakeService:
            def create_sampling_client(self, *, base_model):
                self.base_model = base_model
                return FakeSampler()

        current_time = [datetime.datetime(2026, 12, 6, 0, 15, 0)]
        ren = FakeRenderer()
        svc = FakeService()
        teacher = sft.make_tinker_free_rejection_teacher(
            "thinkingmachines/Inkling-2-Mini:peft:65536:free",
            attempts=3,
            temperature=0.6,
            effort=0.3,
            service_client=svc,
            tokenizer=object(),
            renderer=ren,
            sdk=SimpleNamespace(),
            clock=lambda: current_time[0],
        )
        legal = {"can_check": True, "can_fold": False, "call_amount": None, "min_raise_to": 4, "max_raise_to": 100}
        trace = teacher("sys", "{}", legal, "raise_to", 20)
        self.assertEqual(trace, "Top set vs station: value bet 20.")
        self.assertEqual(ren.last_effort, 0.3)
        self.assertEqual(sample_calls[0][0], 3)

        # 4. Once clock crosses 05:30, teacher returns None with 0 additional API calls
        current_time[0] = datetime.datetime(2026, 12, 6, 5, 31, 0)
        self.assertIsNone(teacher("sys", "{}", legal, "raise_to", 20))
        self.assertEqual(len(sample_calls), 1)


if __name__ == "__main__":
    unittest.main()
