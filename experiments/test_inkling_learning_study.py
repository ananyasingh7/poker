"""Offline tests for the Phase 1 SwitchingBot in-game learning study (v2).

No network, no poker-lab binary, no real subprocesses: every lab call,
server spawn and inference call is patched with synthetic fixtures.
"""

from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import argparse
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parent))

import inkling_learning_study as study


def write_atomic(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def style_row(**overrides):
    row = {
        "label": "inkling-2-mini", "is_model": True, "seat_hands": 40,
        "bb_per_100": 5.0, "adjusted_bb_per_100": 4.0,
        "river_cost_bb_per_100": 1.5, "turn_cost_bb_per_100": 0.5,
        "river_graded": 10, "turn_graded": 8,
    }
    row.update(overrides)
    return row


def clean_summary(hands):
    return {"completed_hands": hands, "requested_hands": hands, "clean": True,
            "outage": False, "stats": {}}


def fake_poker_lab_creates_run_dir(argv, clean=True):
    """Mirrors `poker-lab openrouter`: the config must exist beside the run dir,
    the run dir is created fresh (create_dir refuses an existing one), and the
    lab writes its summary there."""
    config, run_dir = Path(argv[2]), Path(argv[3])
    if not config.is_file():
        raise AssertionError("poker-lab needs the config staged before it runs")
    if run_dir.exists():
        raise AssertionError(f"{run_dir}: File exists (os error 17)")
    run_dir.mkdir()
    write_atomic(run_dir / "summary.json", {**clean_summary(120), "clean": clean})


def probe_row(direction, arm, seed, hand, archetype, correct=None):
    truth = study.ground_truth(direction, hand)
    return {
        "key": study.probe_row_key(direction, arm, seed, hand),
        "direction": direction, "arm": arm, "seed": seed, "hand": hand,
        "regime": study.regime_at(direction, hand), "ground_truth": truth,
        "answer": {"archetype": archetype, "confidence": 0.5,
                   "evidence": "synthetic", "valid_json": True},
        "correct": (archetype == truth) if correct is None else correct,
    }


def hand_view(history, players=None):
    return {"players": players or [{"seat": 0}, {"seat": 1, "folded": False}],
            "history": history}


class _nullcontext:
    def __enter__(self):
        return self

    def __exit__(self, *exception):
        return False


class ProtocolTests(unittest.TestCase):
    def test_protocol_validates_and_freezes_the_matrix(self):
        study.validate_protocol()
        self.assertEqual(set(study.ARMS), {
            "no_memory", "frozen_notes_h40", "fresh_obs_notes",
            "sliding_tracker", "tracker_plus_notes", "oracle_cheat_sheet",
        })
        self.assertEqual(study.ARMS["frozen_notes_h40"], "notes")
        self.assertEqual(study.ARMS["fresh_obs_notes"], "notes")
        self.assertEqual(study.ARMS["no_memory"], "none")
        self.assertEqual(study.ARMS["sliding_tracker"], "stats")
        self.assertEqual(study.ARMS["tracker_plus_notes"], "both")
        self.assertEqual(study.ARMS["oracle_cheat_sheet"], "oracle")

    def test_only_the_stale_notes_arm_freezes_its_notebook(self):
        self.assertEqual(study.FREEZE_AT_SWITCH, frozenset({"frozen_notes_h40"}))
        self.assertEqual(study.NOTEBOOK_ARMS,
                         frozenset({"frozen_notes_h40", "fresh_obs_notes",
                                    "tracker_plus_notes"}))

    def test_every_session_is_one_continuous_120_hand_run(self):
        self.assertEqual(study.PROTOCOL["hands"], 120)
        for name in study.DIRECTIONS:
            hands = study.segment_hands(name)
            self.assertEqual(hands["pre"] + hands["post"], study.PROTOCOL["hands"])
            self.assertGreater(hands["pre"], 0)
            self.assertGreater(hands["post"], 0)

    def test_directions_cover_both_switch_pairs_plus_shams(self):
        for name in ("station_to_overfolder", "overfolder_to_station",
                     "tight_to_aggressive", "aggressive_to_tight",
                     "sham_stationary_h40", "sham_stationary_h60"):
            self.assertIn(name, study.DIRECTIONS)
        self.assertEqual(study.DIRECTIONS["station_to_overfolder"]["switch_hand"], 40)
        self.assertEqual(study.DIRECTIONS["tight_to_aggressive"]["switch_hand"], 60)

    def test_switch_convention_matches_the_lab(self):
        # Hands <= switch play the old regime; hands > switch the new one.
        self.assertEqual(study.regime_at("station_to_overfolder", 40), "pre")
        self.assertEqual(study.regime_at("station_to_overfolder", 41), "post")
        self.assertEqual(study.ground_truth("station_to_overfolder", 39), "station")
        self.assertEqual(study.ground_truth("station_to_overfolder", 41), "overfolder")
        for hand in (1, 40, 120):
            self.assertEqual(study.ground_truth("sham_stationary_h40", hand), "station")
        for hand in (1, 60, 120):
            self.assertEqual(study.ground_truth("sham_stationary_h60", hand), "tight")

    def test_probe_hands_straddle_every_switch(self):
        for name in study.DIRECTIONS:
            split = study.probe_split(name)
            switch = study.DIRECTIONS[name]["switch_hand"]
            self.assertTrue(all(hand <= switch for hand in split["pre"]))
            self.assertTrue(all(hand > switch for hand in split["post"]))
            self.assertGreater(len(split["post"]), 0)
        self.assertEqual(study.probe_split("station_to_overfolder")["pre"], [20, 35])
        self.assertEqual(study.probe_split("station_to_overfolder")["post"], [55, 80, 110])
        self.assertEqual(study.probe_split("tight_to_aggressive")["pre"], [20, 35, 55])
        self.assertEqual(study.probe_split("tight_to_aggressive")["post"], [80, 110])

    def test_stationary_field_is_four_distinct_varied_styles(self):
        self.assertEqual(len(study.STATIONARY_FIELD), 4)
        self.assertEqual(len(set(study.STATIONARY_FIELD)), 4)
        for style in study.STATIONARY_FIELD:
            self.assertIn(style, study.STYLES)


class ArmConfigTests(unittest.TestCase):
    def test_every_session_config_matches_the_protocol(self):
        port = 9934
        for arm in study.ARMS:
            for direction in study.DIRECTIONS:
                with self.subTest(arm=arm, direction=direction):
                    config = study.table_config(arm, direction, 3000001, port)
                    self.assertEqual(config["seats"], 6)
                    self.assertEqual(config["model_seat"], 0)
                    self.assertEqual(config["local_port"], port)
                    self.assertEqual(config["hands"], 120)
                    self.assertEqual(config["memory"], study.ARMS[arm])
                    self.assertEqual(config["scaffold"], "features")
                    self.assertTrue(config["reasoning_enabled"])
                    self.assertEqual(config["max_tokens"], 4096)
                    self.assertTrue(config["reask_truncated"])
                    # The lab refuses reasoning_effort on local endpoints;
                    # low effort is enforced by the server launch flags.
                    self.assertNotIn("reasoning_effort", config)
                    self.assertFalse(config["local_json_prefill"])
                    self.assertEqual(config["seed"], 3000001)
                    self.assertEqual(config["spend_limit_usd"], 0.0001)
                    self.assertEqual(config["opponents"], "mixed")
                    self.assertEqual(config["opponent_field"],
                                     [study.ground_truth(direction, 1),
                                      *study.STATIONARY_FIELD])
                    self.assertEqual(config["opponent_variation"],
                                     {"personalities": True, "mixing": 0.1,
                                      "random_field": False})
                    self.assertTrue(config["reset_stacks"])
                    self.assertEqual(config["max_requests"], 120 * 250)
                    if config["memory"] in ("notes", "both"):
                        self.assertEqual(config["notebook_every"], 5)
                        self.assertEqual(config["notebook_style"], "compact_profiles")
                        self.assertEqual(config["notebook_chars"], 1600)
                        self.assertTrue(config["notes_thinking_off"])
                    else:
                        self.assertNotIn("notebook_every", config)

    def test_stale_arm_uses_the_same_memory_as_the_fresh_arm(self):
        frozen = study.table_config("frozen_notes_h40", "station_to_overfolder",
                                    3000002, 9934)
        fresh = study.table_config("fresh_obs_notes", "station_to_overfolder",
                                   3000002, 9934)
        self.assertEqual(frozen["memory"], fresh["memory"])
        self.assertEqual(frozen["notebook_every"], fresh["notebook_every"])

    def test_switch_args_wire_the_target_at_seat_one(self):
        self.assertEqual(study.switch_args("station_to_overfolder"),
                         ["--switch", "1:station->overfolder@40"])
        self.assertEqual(study.switch_args("aggressive_to_tight"),
                         ["--switch", "1:aggressive->tight@60"])
        self.assertEqual(study.switch_args("sham_stationary_h40"),
                         ["--switch", "1:station->station@40"])

    def test_only_the_stale_arm_carries_the_freeze_cutoff(self):
        self.assertEqual(study.freeze_args("frozen_notes_h40", "station_to_overfolder"),
                         ["--freeze-notes-at-hand", "40"])
        self.assertEqual(study.freeze_args("frozen_notes_h40", "tight_to_aggressive"),
                         ["--freeze-notes-at-hand", "60"])
        for arm in ("fresh_obs_notes", "no_memory", "sliding_tracker",
                    "tracker_plus_notes", "oracle_cheat_sheet"):
            self.assertEqual(study.freeze_args(arm, "station_to_overfolder"), [])

    def test_session_command_is_a_single_lab_invocation(self):
        config = Path("/tmp/config.json")
        run = Path("/tmp/run")
        command = study.session_command(Path("/lab"), config, run,
                                        "frozen_notes_h40", "station_to_overfolder")
        self.assertEqual(command, ["/lab", "openrouter", str(config), str(run),
                                   "--switch", "1:station->overfolder@40",
                                   "--freeze-notes-at-hand", "40"])
        fresh = study.session_command(Path("/lab"), config, run,
                                      "fresh_obs_notes", "station_to_overfolder")
        self.assertNotIn("--freeze-notes-at-hand", fresh)
        self.assertEqual(fresh.count("openrouter"), 1)

    def test_unknown_arm_or_direction_is_rejected(self):
        with self.assertRaises(ValueError):
            study.table_config("notes_only", "sham_stationary_h40", 3000001, 9934)
        with self.assertRaises(ValueError):
            study.table_config("no_memory", "not_a_direction", 3000001, 9934)
        with self.assertRaises(ValueError):
            study.switch_args("not_a_direction")

    def test_serve_command_enforces_low_effort_thinking(self):
        command = study.serve_command(9934)
        self.assertEqual(command[:2], [str(study.LAUNCHER), "--port"])
        self.assertEqual(command[command.index("--reasoning") + 1], "on")
        self.assertEqual(command[command.index("--effort") + 1], "low")
        parallel = study.serve_command(9934, slots=4)
        self.assertEqual(parallel[parallel.index("--ctx-size") + 1], "65536")

    def test_short_slots_fail_preflight_before_inference(self):
        with patch.object(study, "post_json", side_effect=[
            {"status": "ok"}, {"default_generation_settings": {"n_ctx": 8192}},
        ]), self.assertRaisesRegex(RuntimeError, "needs 16384 tokens per slot"):
            study.wait_healthy(9934, 2)


class SeedGuardTests(unittest.TestCase):
    def test_sealed_and_historical_seeds_are_refused(self):
        blocked = [41, 80, 901, 21, 40, 1140000, 1140095,
                   1410000, 1410047, 1420000, 1420047,
                   1430000, 1430047, 1210000, 1270399, 1440000, 1460239, 225001]
        for seed in blocked:
            with self.subTest(seed=seed), self.assertRaises(ValueError) as caught:
                study.assert_fresh_seeds([seed])
            self.assertIn(str(seed), str(caught.exception))

    def test_default_seeds_are_fresh(self):
        self.assertEqual(study.assert_fresh_seeds(study.DEFAULT_SEEDS),
                         list(study.DEFAULT_SEEDS))
        self.assertTrue(all(seed > 1_500_000 for seed in study.DEFAULT_SEEDS))

    def test_malformed_seed_lists_are_refused(self):
        for seeds in ([], [3000001, 3000001], [0], [2 ** 64], ["7"], [True], [3.0]):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                study.assert_fresh_seeds(seeds)

    def test_guard_runs_even_in_plan_mode(self):
        with self.assertRaises(ValueError):
            study.main(["--seeds", "41"])


class EndpointGuardTests(unittest.TestCase):
    def test_only_loopback_endpoints_with_explicit_ports_pass(self):
        self.assertEqual(study.endpoint_port("http://127.0.0.1:9934"), ("127.0.0.1", 9934))
        self.assertEqual(study.endpoint_port("http://localhost:8080/"), ("localhost", 8080))

    def test_remote_or_portless_endpoints_are_refused_before_any_work(self):
        for url in ("http://api.openrouter.ai:9934", "http://example.com:8080",
                    "http://127.0.0.1", "http://localhost", "https://localhost:9934"):
            with self.subTest(url=url), self.assertRaises((RuntimeError, ValueError)):
                study.endpoint_port(url)
            with self.subTest(url=url), self.assertRaises((RuntimeError, ValueError)):
                study.main(["--url", url])

    def test_training_guard_is_the_single_source_of_truth(self):
        from training_guard import require_local_endpoint
        with self.assertRaises(RuntimeError):
            require_local_endpoint("http://0.0.0.0:9934")
        self.assertEqual(require_local_endpoint("http://127.0.0.1:9934"), "127.0.0.1")

    def test_probe_client_does_not_follow_http_redirects(self):
        class Redirect(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/redirect-target":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"{}")
                    return
                self.send_response(302)
                self.send_header("Location", "/redirect-target")
                self.end_headers()

            def log_message(self, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Redirect) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with self.assertRaises(HTTPError) as caught:
                    study.post_json(f"http://localhost:{server.server_port}/health", None, 2)
                self.assertEqual(caught.exception.code, 302)
                caught.exception.close()
            finally:
                server.shutdown()
                thread.join()


class ProbeParsingTests(unittest.TestCase):
    ANSWER = {"archetype": "overfolder", "confidence": 0.8, "evidence": "folded river"}

    def test_clean_fenced_and_prose_wrapped_replies(self):
        text = json.dumps(self.ANSWER)
        for content in (
            text, f"```json\n{text}\n```",
            f'<think> junk </think> tail ' + text,
            f"first note {text} and nothing else",
        ):
            with self.subTest(content=content):
                parsed = study.parse_probe_answer(content)
                self.assertEqual(parsed["archetype"], "overfolder")
                self.assertEqual(parsed["confidence"], 0.8)
                self.assertTrue(parsed["valid_json"])

    def test_reasoning_blocks_are_ignored(self):
        content = ('<think> wrong ' + chr(123) + '"archetype":"solid"' + chr(125) + ' </think>patrol ' + json.dumps(self.ANSWER))
        self.assertEqual(study.parse_probe_answer(content)["archetype"], "overfolder")
        self.assertIsNone(study.final_json_object('<think> {"archetype":"solid"}'))
        self.assertIsNone(study.final_json_object('{"archetype": "tight"'))

    def test_invalid_or_missing_archetypes_never_guess(self):
        for content in ('{"archetype": "maniac", "confidence": 0.9}',
                        '{"confidence": 0.9}', '{"archetype": 7}',
                        "no json here", None, '["overfolder"]'):
            with self.subTest(content=content):
                parsed = study.parse_probe_answer(content)
                self.assertTrue(parsed is None or parsed["archetype"] is None)

    def test_confidence_bounds_and_aliases(self):
        self.assertIsNone(study.parse_probe_answer(
            '{"archetype":"station","confidence":1.5}')["confidence"])
        self.assertIsNone(study.parse_probe_answer(
            '{"archetype":"station","confidence":"high"}')["confidence"])
        self.assertIsNone(study.parse_probe_answer(
            '{"archetype":"station","confidence":true}')["confidence"])
        self.assertEqual(study.parse_probe_answer(
            '{"archetype":"station","confidence":0}')["confidence"], 0)
        for raw, canonical in (("Calling Station", "station"),
                               ("calling_station", "station"),
                               ("Over Folder", "overfolder"),
                               ("over_folder", "overfolder"),
                               ("TIGHT", "tight"), ("solid", "solid")):
            with self.subTest(raw=raw):
                self.assertEqual(study.normalize_archetype(raw), canonical)

    def test_probe_prompt_demands_json_and_lists_the_menu(self):
        self.assertIn("JSON", study.PROBE_SYSTEM)
        for style in study.STYLES:
            self.assertIn(style, study.PROBE_SYSTEM)


class ProbeLeakTests(unittest.TestCase):
    def test_probe_observation_never_carries_the_ground_truth(self):
        views = [[hand_view([{"event": "act", "seat": 1,
                              "action": {"type": "raise_to", "amount": 12}}])]]
        observation = study.build_probe_observation(
            [("session", views, 1)], "notes about betting", None, 20)
        text = json.dumps(observation)
        for style in study.STYLES:
            self.assertNotIn(f'"{style}"', text)
            self.assertNotIn(style.capitalize(), text)

    def test_oracle_arm_is_never_probed(self):
        with patch.object(study, "post_json",
                          side_effect=AssertionError("oracle must not be probed")):
            study.run_probes(
                argparse.Namespace(runs=Path("."), url="http://127.0.0.1:9", port=9),
                "sham_stationary_h40", "oracle_cheat_sheet", 3000001,
                set(), io.StringIO())


class ProbeContextTests(unittest.TestCase):
    def test_target_actions_showdowns_and_folds_as_the_model_saw_them(self):
        hand1 = [hand_view([
            {"event": "blind", "seat": 1, "amount": 1},
            {"event": "act", "seat": 1, "action": {"type": "raise_to", "amount": 6}},
            {"event": "act", "seat": 0, "action": {"type": "call"}},
            {"event": "act", "seat": 1, "action": {"type": "fold"}},
        ])]
        early = [
            {"event": "act", "seat": 1, "action": {"type": "call"}},
            {"event": "board", "street": "flop", "cards": ["As", "7d", "2c"]},
            {"event": "act", "seat": 1, "action": {"type": "check"}},
        ]
        hand2 = [
            hand_view(early),
            hand_view(early + [
                {"event": "act", "seat": 1, "action": {"type": "raise_to", "amount": 20}},
                {"event": "reveal", "seat": 1, "cards": ["Kd", "Ks"]},
            ]),
        ]
        rows = study.target_notes([hand1, hand2], start_hand=1)
        self.assertEqual(rows[0]["actions"],
                         [{"street": "preflop", "action": "raise_to", "amount": 6},
                          {"street": "preflop", "action": "fold"}])
        self.assertEqual(rows[1]["actions"],
                         [{"street": "preflop", "action": "call"},
                          {"street": "flop", "action": "check"},
                          {"street": "flop", "action": "raise_to", "amount": 20}])
        self.assertEqual(rows[1]["showed"], ["Kd", "Ks"])
        self.assertIsNone(rows[0]["showed"])
        self.assertEqual([row["hand"] for row in rows], [1, 2])

    def test_blinds_and_the_models_own_actions_are_not_seat_one(self):
        views = [[hand_view([
            {"event": "act", "seat": 0, "action": {"type": "raise_to", "amount": 30}},
            {"event": "act", "seat": 1, "action": {"type": "fold"}},
        ]), hand_view([], players=[{"seat": 0}, {"seat": 1, "folded": True}])]]
        row = study.target_notes(views)[0]
        self.assertEqual(row["actions"], [{"street": "preflop", "action": "fold"}])
        self.assertTrue(row["folded_seen"])

    def test_audit_log_yields_notebooks_and_aligned_tracker_stats(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            views = [[hand_view([{"event": "act", "seat": 1,
                                  "action": {"type": "fold"}}])]] * 3
            (run / "seat-0.jsonl").write_text(
                "\n".join(json.dumps(view) for view in views) + "\n")

            def stats(dealt):
                return [{"dealt": dealt}, {"dealt": dealt}, {"dealt": 0}]

            def request(dealt):
                return {"kind": "request", "purpose": "action", "attempt": 1,
                        "body": {"messages": [
                            {"role": "system", "content": "s"},
                            {"role": "user", "content": json.dumps(
                                {"completed_hand_stats": stats(dealt)})}]}}

            lines = [
                {"kind": "notebook_update", "hand": 2, "before": "",
                 "after": "seat 1 bets often"},
                request(1),
                {**request(99), "attempt": 2},  # retry: never counted
                request(2),
                request(3),
                {"kind": "response", "purpose": "action", "attempt": 1},
            ]
            (run / "model-private.jsonl").write_text(
                "\n".join(json.dumps(line) for line in lines) + "\n")
            audit = study.load_audit(run)
            self.assertEqual(audit["notebooks"], {2: "seat 1 bets often"})
            first = study.align_stats(views, audit["stat_snapshots"])
            # Three hands, one decision each: the three first attempts align
            # to 0-based hands 0, 1 and 2.
            self.assertEqual(sorted(first), [0, 1, 2])
            self.assertEqual(first[1][1]["dealt"], 2)
            # Stats as of the end of 1-based hand 1 = first request of
            # 0-based hand 1 (= the second hand).
            self.assertEqual(study.stats_through(first, 1, 2)[1]["dealt"], 2)
            # At the session's final hand, the newest known stats stand in.
            self.assertEqual(study.stats_through(first, 2, 2)[1]["dealt"], 3)
            self.assertIsNone(study.stats_through({}, 0, 2))

    def test_align_stats_skips_terminal_complete_views(self):
        # Real seat-0.jsonl rows append a terminal {street: Complete, legal: None} view
        # after the acting decision views; align_stats must not shift later hands.
        views = [
            [{"street": "Preflop", "legal": {"fold": True}}, {"street": "Complete", "legal": None}],
            [{"street": "Preflop", "legal": {"fold": True}}, {"street": "Flop", "legal": {"check": True}},
             {"street": "Complete", "legal": None}],
            [{"street": "Preflop", "legal": {"fold": True}}, {"street": "Complete", "legal": None}],
        ]
        snapshots = [
            [{"dealt": 0}, {"dealt": 0}],  # hand 0 decision 0
            [{"dealt": 1}, {"dealt": 1}],  # hand 1 decision 0
            [{"dealt": 1}, {"dealt": 1}],  # hand 1 decision 1
            [{"dealt": 2}, {"dealt": 2}],  # hand 2 decision 0
        ]
        first = study.align_stats(views, snapshots)
        self.assertEqual(sorted(first), [0, 1, 2])
        self.assertEqual(first[0][1]["dealt"], 0)
        self.assertEqual(first[1][1]["dealt"], 1)
        self.assertEqual(first[2][1]["dealt"], 2)

    def test_probe_memory_for_fresh_notes_follows_every_update(self):
        audit = {"notebooks": {5: "early", 40: "pre-switch", 60: "post-switch"},
                 "first_stats": {}}
        notebook, _ = study.probe_memory("fresh_obs_notes", "station_to_overfolder",
                                         35, audit)
        self.assertEqual(notebook, "early")
        notebook, _ = study.probe_memory("fresh_obs_notes", "station_to_overfolder",
                                         80, audit)
        self.assertEqual(notebook, "post-switch")

    def test_stale_arm_probes_receive_the_frozen_pre_switch_notes(self):
        # The lab stopped the frozen arm's notebook at hand 40, so its audit
        # log has no later updates: post-switch probes see the pre-switch text.
        audit = {"notebooks": {5: "early", 40: "pre-switch"}, "first_stats": {}}
        notebook, _ = study.probe_memory("frozen_notes_h40", "station_to_overfolder",
                                         55, audit)
        self.assertEqual(notebook, "pre-switch")
        notebook, _ = study.probe_memory("frozen_notes_h40", "station_to_overfolder",
                                         110, audit)
        self.assertEqual(notebook, "pre-switch")
        notebook, _ = study.probe_memory("frozen_notes_h40", "station_to_overfolder",
                                         20, {"notebooks": {}, "first_stats": {}})
        self.assertIsNone(notebook)

    def test_tracker_arm_gets_stats_and_never_notes(self):
        audit = {"notebooks": {20: "ignored"},
                 "first_stats": {20: [{"dealt": 20}, {"dealt": 20}],
                                 56: [{"dealt": 56}, {"dealt": 56}]}}
        notebook, stats = study.probe_memory("sliding_tracker", "station_to_overfolder",
                                             20, audit)
        self.assertIsNone(notebook)
        self.assertEqual(stats, {"dealt": 20})
        notebook, stats = study.probe_memory("sliding_tracker", "station_to_overfolder",
                                             55, audit)
        self.assertEqual(stats, {"dealt": 56})

    def test_probe_observation_stitches_regimes_in_play_order(self):
        pre = [[hand_view([{"event": "act", "seat": 1,
                            "action": {"type": "fold"}}])]] * 40
        post = [[hand_view([{"event": "act", "seat": 1,
                             "action": {"type": "check"}}])]] * 80
        observation = study.build_probe_observation(
            [("pre", pre, 1), ("post", post, 41)], "notebook", None, 55)
        self.assertEqual(observation["hands_observed"], 55)
        self.assertEqual(observation["observed_hands"][0]["hand"], 1)
        self.assertEqual(observation["observed_hands"][40]["hand"], 41)
        self.assertEqual(observation["observed_hands"][-1]["hand"], 55)
        self.assertEqual(observation["your_notes"], "notebook")
        clipped = study.build_probe_observation(
            [("pre", pre, 1), ("post", post, 41)], None, None, 35)
        self.assertEqual(clipped["hands_observed"], 35)
        self.assertNotIn("your_notes", clipped)
        self.assertNotIn("tracker_stats_seat1", clipped)

    def test_probe_payload_asks_for_low_effort_thinking_json(self):
        payload = study.probe_payload({"seat": 1})
        self.assertEqual(payload["temperature"], 0)
        self.assertEqual(payload["max_tokens"], study.PROTOCOL["probe_max_tokens"])
        self.assertEqual(payload["chat_template_kwargs"],
                         {"enable_thinking": True, "reasoning_effort": "low"})
        self.assertEqual(payload["messages"][0]["role"], "system")
        self.assertEqual(json.loads(payload["messages"][1]["content"]), {"seat": 1})

    def test_compact_probe_retains_all_fields_and_order(self):
        hand = {"hand": 120, "folded_seen": True, "showed": ["Ac", "Ks"],
                "actions": [{"street": "preflop", "action": "raise_to", "amount": 125},
                            {"street": "turn", "action": "check"}]}
        observation = {"seat": 1, "probe_after_hand": 120, "hands_observed": 120,
                       "observed_hands": [{**hand, "hand": i} for i in range(1, 121)],
                       "your_notes": "seat 1: often opens", "tracker_stats_seat1": {"dealt": 120}}
        payload = study.probe_payload(observation)
        contents = payload["messages"][1]["content"]
        compact = json.loads(contents)
        self.assertLess(len(contents), len(json.dumps(observation)) * 0.6)
        self.assertEqual([row[0] for row in compact["observed_hands"]], list(range(1, 121)))
        self.assertEqual(compact["observed_hands"][-1],
                         [120, [["preflop", "raise_to", 125], ["turn", "check"]],
                          True, ["Ac", "Ks"]])
        for key in ("your_notes", "tracker_stats_seat1"):
            self.assertEqual(compact[key], observation[key])


class BootstrapTests(unittest.TestCase):
    def test_constant_differences_collapse_onto_the_mean(self):
        result = study.paired_bootstrap_ci([2.0] * 7, draws=200, seed=1)
        self.assertEqual(result["n"], 7)
        self.assertEqual(result["ci95"], [2.0, 2.0])
        self.assertEqual(result["mean"], 2.0)

    def test_clear_effects_exclude_zero_and_repeat_deterministically(self):
        diffs = [5.0, 6.0, 7.0, 5.5, 6.5, 6.2, 5.8, 6.9]
        first = study.paired_bootstrap_ci(diffs, draws=2000, seed=42)
        second = study.paired_bootstrap_ci(diffs, draws=2000, seed=42)
        self.assertEqual(first, second)
        self.assertGreater(first["ci95"][0], 0)
        self.assertLess(first["ci95"][1], 7.0)
        self.assertLessEqual(first["ci95"][0], first["mean"])
        self.assertLessEqual(first["mean"], first["ci95"][1])

    def test_outliers_widen_the_interval(self):
        narrow = [1.0 if seed % 2 else -1.0 for seed in range(8)]
        wide = narrow + [20.0, -20.0]
        low = study.paired_bootstrap_ci(narrow, draws=4000, seed=7)
        high = study.paired_bootstrap_ci(wide, draws=4000, seed=7)
        self.assertLess(low["ci95"][1] - low["ci95"][0],
                        high["ci95"][1] - high["ci95"][0])

    def test_empty_input_reports_nothing(self):
        result = study.paired_bootstrap_ci([], draws=100, seed=1)
        self.assertEqual((result["n"], result["mean"], result["ci95"]), (0, None, None))

    def test_contrasts_pair_on_shared_complete_seeds_only(self):
        records = {
            ("d", "arm", 1): {"m": 3.0}, ("d", "arm", 2): {"m": 5.0},
            ("d", "base", 1): {"m": 1.0}, ("d", "base", 3): {"m": 9.0},
        }
        result = study.contrast(records, "d", "arm", "base", "m", draws=100)
        self.assertEqual(result["n"], 1)  # seed 3 missing from arm, 2 from base
        self.assertEqual(result["mean"], 2.0)
        self.assertEqual(result["field"], "m")

    def test_contrast_seed_is_deterministic_per_name(self):
        self.assertEqual(study.bootstrap_seed("a/b"), study.bootstrap_seed("a/b"))
        self.assertNotEqual(study.bootstrap_seed("a/b"), study.bootstrap_seed("b/a"))

    def test_percentile_indices_follow_the_standard_convention(self):
        # 2.5% at index int(0.025 * draws): 250 at the protocol's 10,000 draws.
        self.assertEqual(study._percentile_indices(10_000), (250, 9750))
        self.assertEqual(study._percentile_indices(40), (1, 39))
        self.assertEqual(study._percentile_indices(2), (0, 1))
        self.assertEqual(study._percentile_indices(1), (0, 0))


class PreRegistrationWordingTests(unittest.TestCase):
    def test_docstring_discloses_the_single_session_and_stale_arm(self):
        doc = study.__doc__ or ""
        self.assertIn("ONE continuous 120-hand lab run", doc)
        self.assertIn("--freeze-notes-at-hand", doc)
        self.assertIn("true stale notes", doc)
        self.assertIn("--switch 1:PRE->POST@HAND", doc)

    def test_summary_states_the_stale_arm_limitation(self):
        lines = "\n".join(study.summary_lines(
            {"generated": "test", "layers": {}}, [3000001]))
        self.assertIn("each session is one continuous 120-hand lab run", lines)
        self.assertIn("frozen pre-switch", lines)
        self.assertIn("stale versus rebuilt notes", lines)


def persona(seed, arm):
    """Deterministic synthetic truth: fresh notes learn the switch."""
    fresh = arm == "fresh_obs_notes"
    return {
        "pre_correct": (True, False, True)[seed % 3],
        "post_correct": (True, True, True)[seed % 3] if fresh else (False, False, True)[seed % 3],
        "post_river_turn_cost": 6.0 - (2.0 if fresh else 0.0) - 0.1 * seed,
        "post_adjusted": 8.0 + (3.0 if fresh else 0.0) + 0.2 * seed,
        "post_raw": 10.0 + 0.2 * seed,
    }


def build_synthetic_runs(root: Path, seeds, arms=("fresh_obs_notes", "frozen_notes_h40", "no_memory"),
                         directions=("station_to_overfolder", "sham_stationary_h40"),
                         drop_frozen_seed=None, dirty_seed=None, probes=True):
    """A small synthetic study tree: one session per (direction, arm, seed).

    Each session carries its cached lab gradings (split.json), decision
    grades for two post-switch river spots (one exact, one sampled), and
    seat-0 logs; probes.jsonl holds the belief rows when requested.
    """
    view = [hand_view([{"event": "act", "seat": 1, "action": {"type": "fold"}}])]
    for direction in directions:
        switch = study.DIRECTIONS[direction]["switch_hand"]
        for arm in arms:
            for seed in seeds:
                if arm == "frozen_notes_h40" and seed == drop_frozen_seed:
                    continue  # simulate a session that never finished
                run = study.session_dir(root, direction, arm, seed)
                dirty = dirty_seed is not None and seed == dirty_seed
                summary = clean_summary(study.PROTOCOL["hands"])
                if dirty:
                    summary["clean"] = False
                write_atomic(run / "summary.json", summary)
                data = persona(seed, arm)
                write_atomic(run / "split.json", {
                    "switch_hand": switch,
                    "pre": style_row(seat_hands=switch, bb_per_100=1.0,
                                     adjusted_bb_per_100=0.5,
                                     river_cost_bb_per_100=4.0,
                                     turn_cost_bb_per_100=1.0),
                    "post": style_row(seat_hands=120 - switch,
                                      bb_per_100=data["post_raw"],
                                      adjusted_bb_per_100=data["post_adjusted"],
                                      river_cost_bb_per_100=data["post_river_turn_cost"] * 0.75,
                                      turn_cost_bb_per_100=data["post_river_turn_cost"] * 0.25),
                })
                rows = [{"hand": switch + 1, "seat": 0,
                         "river": {"range_sizes": [20, 10], "loss": 0.0}},
                        {"hand": switch + 2, "seat": 0,
                         "river": {"range_sizes": [30, 20], "loss": 1.0}}]
                (run / "decisions.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in rows))
                (run / "seat-0.jsonl").write_text(json.dumps(view) + "\n")
                (run / "model-private.jsonl").write_text("")
    if probes:
        rows = []
        for direction in directions:
            for arm in arms:
                for seed in seeds:
                    if arm == "frozen_notes_h40" and seed == drop_frozen_seed:
                        continue
                    data = persona(seed, arm)
                    for hand in study.PROTOCOL["probe_hands"]:
                        pre = study.regime_at(direction, hand) == "pre"
                        flag = data["pre_correct"] if pre else data["post_correct"]
                        rows.append(probe_row(direction, arm, seed, hand,
                                              study.ground_truth(direction, hand)
                                              if flag else "solid"))
        (root / "probes.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows))
    return root


class AnalysisTests(unittest.TestCase):
    @staticmethod
    def args(runs, out, seeds, draws=400, arms=None, directions=None):
        return argparse.Namespace(runs=Path(runs), out=Path(out), seeds=list(seeds),
                                  arms=arms, directions=directions, draws=draws)

    def test_three_layer_analysis_on_synthetic_sessions(self):
        seeds = (3000001, 3000002, 3000003)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            build_synthetic_runs(root / "runs", seeds)
            analysis = study.analyze_runs(self.args(root / "runs", root / "out", seeds))
            self.assertTrue((root / "out" / "analysis.json").is_file())
            self.assertTrue((root / "out" / "summary.md").is_file())
            layers = analysis["layers"]["station_to_overfolder"]
            fresh = layers["belief"]["fresh_obs_notes"]
            frozen = layers["belief"]["frozen_notes_h40"]
            self.assertEqual(fresh["post_accuracy"]["n"], 3)
            self.assertAlmostEqual(fresh["post_accuracy"]["mean"], 1.0)
            self.assertAlmostEqual(frozen["post_accuracy"]["mean"], 1 / 3)
            self.assertGreater(fresh["shift"]["mean"], frozen["shift"]["mean"])
            self.assertIn("post_accuracy_minus_sham", fresh)
            self.assertIn("shift_minus_sham", fresh)
            decision = layers["decision"][
                "fresh_obs_notes_minus_frozen_notes_h40__post_river_turn_cost"]
            self.assertEqual(decision["n"], 3)
            self.assertAlmostEqual(decision["mean"], -2.0)
            self.assertLess(decision["ci95"][1], 0.0)
            outcome = layers["outcome"][
                "fresh_obs_notes_minus_frozen_notes_h40__post_adjusted_bb_per_100"]
            self.assertAlmostEqual(outcome["mean"], 3.0)
            # Half of the post-switch river grades were sampled multiway.
            self.assertAlmostEqual(
                layers["decision"]["fresh_obs_notes__sampled_river_fraction"], 0.5)
            primary = analysis["primary"]["station_to_overfolder"]
            self.assertEqual(primary["field"], "post_river_turn_cost")
            self.assertAlmostEqual(primary["mean"], -2.0)
            summary = (root / "out" / "summary.md").read_text()
            self.assertIn("Limitations", summary)
            self.assertIn("sampled", summary)

    def test_incomplete_sessions_and_missing_pairs_are_excluded(self):
        seeds = (3000001, 3000002, 3000003, 3000004)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            build_synthetic_runs(root / "runs", seeds,
                                 drop_frozen_seed=3000004, dirty_seed=3000001)
            analysis = study.analyze_runs(self.args(root / "runs", root / "out", seeds))
            coverage = analysis["coverage"]["station_to_overfolder"]
            self.assertEqual(coverage["fresh_obs_notes"], 3)  # dirty seed dropped
            self.assertEqual(coverage["frozen_notes_h40"], 2)  # dirty + missing dropped
            decision = analysis["layers"]["station_to_overfolder"]["decision"][
                "fresh_obs_notes_minus_frozen_notes_h40__post_river_turn_cost"]
            self.assertEqual(decision["n"], 2)

    def test_session_split_is_read_back_only_when_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "session"
            self.assertIsNone(study.read_split(run))
            write_atomic(run / "split.json", {"pre": style_row()})
            self.assertIsNone(study.read_split(run))
            write_atomic(run / "split.json", {"pre": style_row(), "post": style_row()})
            self.assertIsNotNone(study.read_split(run))

    def test_sampled_river_follows_the_labs_joint_combination_budget(self):
        def graded_for(sizes):
            run = Path(tempfile.mkdtemp())
            try:
                (run / "decisions.jsonl").write_text(
                    json.dumps({"hand": 41, "seat": 0,
                                "river": {"range_sizes": sizes, "loss": 0.0}}) + "\n"
                    + json.dumps({"hand": 10, "seat": 0,  # pre-switch: ignored
                                  "river": {"range_sizes": [99, 99], "loss": 0.0}}) + "\n")
                return study.sampled_river(run, 40)
            finally:
                shutil.rmtree(run)
        self.assertEqual(graded_for([20, 10]), (1, 0))  # 200 joint holdings: enumerated
        self.assertEqual(graded_for([25, 20]), (1, 1))  # 500 joint holdings: sampled

    def test_analyze_only_writes_outputs(self):
        seeds = (3000001, 3000002)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            build_synthetic_runs(root / "runs", seeds)
            with redirect_stdout(io.StringIO()):
                code = study.main(["--analyze-only", "--runs", str(root / "runs"),
                                   "--out", str(root / "out"), "--draws", "100"])
            self.assertEqual(code, 0)
            self.assertTrue((root / "out" / "analysis.json").is_file())

    def test_analyze_retains_the_protocol_recorded_for_archived_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / "runs"
            runs.mkdir()
            historical = {"max_tokens": 2048, "probe_max_tokens": 512}
            write_atomic(runs / "manifest.json", {"design": {"protocol": historical}})
            analysis = study.analyze_runs(self.args(runs, root / "out", [3000001]))
            self.assertEqual(analysis["protocol"], historical)


class SplitAndSessionTests(unittest.TestCase):
    def test_split_records_cut_the_single_session_at_the_switch(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "evaluator.jsonl").write_text(
                "".join(f'{{"hand": {hand}}}\n' for hand in range(1, 121)))
            parts = study.split_records(run, "station_to_overfolder")
            self.assertEqual(len(parts["pre"]), 40)
            self.assertEqual(len(parts["post"]), 80)
            self.assertIn('"hand": 40}', parts["pre"][-1])
            self.assertIn('"hand": 41}', parts["post"][0])

    def test_split_records_refuse_a_session_without_both_regimes(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "evaluator.jsonl").write_text('{"hand": 1}\n' * 40)
            with self.assertRaisesRegex(ValueError, "no post-switch hands"):
                study.split_records(run, "station_to_overfolder")

    def test_split_grades_slice_outcomes_and_derive_grades_from_full_session_rows(self):
        seen = []

        def fake_lab(argv, **kwargs):
            view = Path(argv[2])
            hands = len((view / "evaluator.jsonl").read_text().splitlines())
            seen.append((argv[-1], hands))
            payload = {"style": [style_row(seat_hands=hands),
                                 style_row(label="station", is_model=False)]}
            return types.SimpleNamespace(stdout=json.dumps(payload))

        # Model-seat decisions on hands 1..120; hand 40 is pre, hand 41 is post.
        decisions = [
            {"label": "inkling-2-mini", "hand": 40, "river": {"loss": 4.0}},
            {"label": "inkling-2-mini", "hand": 41, "river": {"loss": 2.0},
             "turn": {"loss": 1.0}},
            {"label": "inkling-2-mini", "hand": 90, "river": None, "turn": {"loss": 3.0}},
            {"label": "station", "hand": 90, "river": {"loss": 99.0}},
        ]
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            write_atomic(run / "manifest.json", {"rules": {"big_blind": 2}})
            (run / "evaluator.jsonl").write_text('{"hand": 0}\n' * 120)
            with patch.object(study.subprocess, "run", side_effect=fake_lab):
                split = study.split_grades(Path("lab"), run, "station_to_overfolder",
                                           decisions)
        # Slices carry the pre and post hands only, graded by no replay at all.
        self.assertEqual(seen, [("--no-grades", 40), ("--no-grades", 80)])
        self.assertEqual(split["switch_hand"], 40)
        self.assertTrue(split["pre"]["is_model"])
        # Pre: hand 40's river loss 4.0 over 40 hands at big blind 2 -> 5.0 bb/100.
        self.assertEqual(split["pre"]["river_graded"], 1)
        self.assertAlmostEqual(split["pre"]["river_cost_bb_per_100"], 5.0)
        self.assertIsNone(split["pre"]["turn_cost_bb_per_100"])
        # Post: river loss 2.0 over 80 hands -> 1.25 bb/100; turn 1.0 + 3.0 -> 2.5.
        self.assertEqual(split["post"]["river_graded"], 1)
        self.assertAlmostEqual(split["post"]["river_cost_bb_per_100"], 1.25)
        self.assertEqual(split["post"]["turn_graded"], 2)
        self.assertAlmostEqual(split["post"]["turn_cost_bb_per_100"], 2.5)

    def test_split_costs_is_none_for_a_street_with_no_graded_spots(self):
        self.assertEqual(
            study.split_costs([], "inkling-2-mini", 2, 40, lambda hand: True),
            {"river_graded": 0, "river_cost_bb_per_100": None,
             "turn_graded": 0, "turn_cost_bb_per_100": None},
        )

    def test_analyze_session_grades_the_whole_session_once_with_turn(self):
        calls = []

        def fake_lab(argv, **kwargs):
            calls.append(argv)
            if "--decisions" in argv:
                stdout = json.dumps({"hand": 1, "label": "inkling-2-mini",
                                     "river": {"loss": 1.0}}) + "\n"
            else:
                stdout = json.dumps({"river_grade_errors": [], "style": []})
            return types.SimpleNamespace(stdout=stdout)

        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "session"
            write_atomic(run / "manifest.json", {"rules": {"big_blind": 2}})
            with patch.object(study.subprocess, "run", side_effect=fake_lab), \
                 patch.object(study, "split_grades", return_value={"pre": {}}) as split:
                study.analyze_session(Path("lab"), run, "station_to_overfolder")
            self.assertEqual(calls[0], ["lab", "analyze", str(run), "--json", "--turn"])
            self.assertEqual(calls[1], ["lab", "analyze", str(run), "--decisions", "--turn"])
            self.assertEqual(split.call_args.args[3][0]["hand"], 1)
            self.assertTrue((run / "decisions.jsonl").is_file())
            self.assertTrue((run / "split.json").is_file())

    def test_analyze_session_fails_when_the_lab_cannot_grade_a_river(self):
        def aggregate_error(argv, **kwargs):
            return types.SimpleNamespace(stdout=json.dumps(
                {"river_grade_errors": ["station: no holdings"], "style": []}))

        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "session"
            with patch.object(study.subprocess, "run", side_effect=aggregate_error), \
                 patch.object(study, "split_grades") as split, \
                 self.assertRaisesRegex(RuntimeError, "could not grade"):
                study.analyze_session(Path("lab"), run, "station_to_overfolder")
            split.assert_not_called()

    def test_analyze_session_fails_when_a_decision_row_has_a_river_error(self):
        def decision_error(argv, **kwargs):
            if "--decisions" in argv:
                return types.SimpleNamespace(stdout=json.dumps(
                    {"hand": 5, "river_error": "no holdings consistent"}) + "\n")
            return types.SimpleNamespace(stdout=json.dumps(
                {"river_grade_errors": [], "style": []}))

        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "session"
            run.mkdir()
            with patch.object(study.subprocess, "run", side_effect=decision_error), \
                 patch.object(study, "split_grades") as split, \
                 self.assertRaisesRegex(RuntimeError, "1 decisions"):
                study.analyze_session(Path("lab"), run, "station_to_overfolder")
            split.assert_not_called()

    def test_run_session_is_one_lab_invocation_with_switch_and_freeze(self):
        calls = []

        def fake_lab(argv, **kwargs):
            calls.append(argv)
            fake_poker_lab_creates_run_dir(argv)
            return types.SimpleNamespace(stdout="")

        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "session"
            with patch.object(study.subprocess, "run", side_effect=fake_lab), \
                 patch.object(study, "analyze_session") as analyze:
                study.run_session(Path("lab"), {"hands": 120, "local_port": 9934}, run,
                                  "frozen_notes_h40", "station_to_overfolder")
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][1], "openrouter")
            self.assertIn("--switch", calls[0])
            self.assertEqual(calls[0][calls[0].index("--switch") + 1],
                             "1:station->overfolder@40")
            self.assertEqual(calls[0][calls[0].index("--freeze-notes-at-hand") + 1], "40")
            analyze.assert_called_once()
            # The config travelled beside the run dir, then into it after the lab ran.
            self.assertEqual(Path(calls[0][2]).parent, run.parent)
            self.assertFalse(Path(calls[0][2]).exists())
            self.assertEqual(json.loads((run / "config.json").read_text()),
                             {"hands": 120, "local_port": 9934})

    def test_run_session_rejects_a_config_without_a_local_port(self):
        with patch.object(study.subprocess, "run") as invoke:
            with self.assertRaisesRegex(ValueError, "explicit local_port"):
                study.run_session(Path("lab"), {"hands": 120}, Path("unused"),
                                  "fresh_obs_notes", "station_to_overfolder")
            invoke.assert_not_called()

    def test_run_session_fails_loudly_on_an_unclean_session(self):
        def fake_lab(argv, **kwargs):
            fake_poker_lab_creates_run_dir(argv, clean=False)
            return types.SimpleNamespace(stdout="")

        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "session"
            with patch.object(study.subprocess, "run", side_effect=fake_lab), \
                 patch.object(study, "analyze_session") as analyze, \
                 self.assertRaisesRegex(RuntimeError, "did not complete cleanly"):
                study.run_session(Path("lab"), {"hands": 120, "local_port": 9934}, run,
                                  "no_memory", "station_to_overfolder")
            analyze.assert_not_called()

    def test_run_session_does_not_precreate_the_run_dir_poker_lab_creates(self):
        # poker-lab's create_dir fails on an existing directory, so run_session
        # must leave run_dir for the lab and only ever create its parent.
        def fake_lab(argv, **kwargs):
            fake_poker_lab_creates_run_dir(argv)
            return types.SimpleNamespace(stdout="")

        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "arm" / "session"
            with patch.object(study.subprocess, "run", side_effect=fake_lab), \
                 patch.object(study, "analyze_session"):
                study.run_session(Path("lab"), {"hands": 120, "local_port": 9934}, run,
                                  "no_memory", "station_to_overfolder")
            self.assertTrue((run / "summary.json").is_file())

    def test_run_session_removes_the_staged_config_when_the_lab_fails(self):
        def failing_lab(argv, **kwargs):
            raise study.subprocess.CalledProcessError(1, argv)

        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "session"
            with patch.object(study.subprocess, "run", side_effect=failing_lab), \
                 patch.object(study, "analyze_session") as analyze, \
                 self.assertRaises(study.subprocess.CalledProcessError):
                study.run_session(Path("lab"), {"hands": 120, "local_port": 9934}, run,
                                  "no_memory", "station_to_overfolder")
            analyze.assert_not_called()
            self.assertEqual(list(Path(directory).iterdir()), [])


class PlanAndExecuteTests(unittest.TestCase):
    def test_plan_mode_prints_a_design_and_never_runs_anything(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "out"
            with patch.object(study.subprocess, "run",
                              side_effect=AssertionError("plan must not run")), \
                 patch.object(study.subprocess, "Popen",
                              side_effect=AssertionError("plan must not spawn")), \
                 redirect_stdout(io.StringIO()) as stdout:
                code = study.main(["--seeds", "3000001,3000002",
                                   "--runs", str(Path(directory) / "runs"),
                                   "--out", str(out)])
            self.assertEqual(code, 0)
            design = json.loads(stdout.getvalue())
            self.assertEqual(design["totals"]["sessions"], 72)  # 6x6 arms/dirs x 2
            self.assertEqual(design["totals"]["lab_runs"], 72)  # one run per session
            self.assertEqual(design["totals"]["hands"], 72 * 120)
            self.assertEqual(design["design"]["seeds"], [3000001, 3000002])
            self.assertEqual(design["endpoint"]["host"], "127.0.0.1")
            self.assertFalse(out.exists())

    def test_execute_refuses_remote_endpoints_before_spawning(self):
        with patch.object(study, "serving",
                          side_effect=AssertionError("must not reach serving")), \
             patch.object(study.subprocess, "run",
                          side_effect=AssertionError("must not run the lab")):
            with self.assertRaises((RuntimeError, ValueError)):
                study.main(["--execute", "--url", "http://api.example.com:9934",
                            "--runs", "runs-nowhere", "--out", "out-nowhere"])

    def test_execute_requires_a_built_lab(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "poker-lab"
            with patch.object(study, "LAB", missing):
                with self.assertRaisesRegex(RuntimeError, "cargo build"):
                    study.main(["--execute", "--seeds", "3000001",
                                "--runs", str(Path(directory) / "runs"),
                                "--out", str(Path(directory) / "out")])

    def test_session_completion_requires_a_clean_full_run(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "session"
            self.assertFalse(study.session_complete(run))
            write_atomic(run / "summary.json", clean_summary(120))
            self.assertTrue(study.session_complete(run))
            for mutation in ({"clean": False}, {"completed_hands": 119},
                             {"outage": True}, {"stats": {"halt_reason": "spend"}}):
                write_atomic(run / "summary.json", {**clean_summary(120), **mutation})
                self.assertFalse(study.session_complete(run), mutation)
            (run / "summary.json").write_text("{broken")
            self.assertFalse(study.session_complete(run))

    def test_degraded_pilot_resumes_at_grading_and_is_exploratory_only(self):
        seed = 3000001
        direction, arm = "station_to_overfolder", "fresh_obs_notes"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs, out = root / "runs", root / "out"
            build_synthetic_runs(runs, [seed], directions=[direction], arms=[arm])
            run = study.session_dir(runs, direction, arm, seed)
            pilot = {**clean_summary(120), "clean": False, "pilot_only": True,
                     "execution": "in_process", "lifecycle_errors": [{"error": "notebook:Truncated"}],
                     "stats": {"fallbacks": 9, "memory_errors": 1, "infra_failures": 0,
                               "outage_decisions": 0, "halt_reason": None}}
            write_atomic(run / "summary.json", pilot)
            split = json.loads((run / "split.json").read_text())
            (run / "split.json").unlink()
            argv = ["--seeds", str(seed), "--directions", direction, "--arms", arm,
                    "--runs", str(runs), "--out", str(out)]
            with patch.object(study, "LAB", _touch(runs)), \
                 patch.object(study, "serving", lambda *a, **k: _nullcontext()), \
                 patch.object(study, "run_session", side_effect=AssertionError("replayed hands")), \
                 patch.object(study, "analyze_session", side_effect=lambda *a:
                              write_atomic(run / "split.json", split)) as grade, \
                 redirect_stdout(io.StringIO()):
                study.main(["--execute", *argv])
                grade.assert_called_once_with(study.LAB, run, direction)
                self.assertEqual(json.loads((out / "analysis.json").read_text())["coverage"][direction][arm], 0)
                study.main(["--analyze-only", "--accept-pilot", *argv])
            analysis = json.loads((out / "analysis.json").read_text())
            self.assertEqual(analysis["coverage"][direction][arm], 1)
            self.assertEqual(analysis["included_degraded_pilots"], [f"{direction}/{arm}/{seed}"])
            self.assertEqual(json.loads((run / "summary.json").read_text()), pilot)
            for mutation in ({"completed_hands": 119}, {"completed_hands": 20, "requested_hands": 20},
                             {"outage": True}, {"cleanup_error": "shutdown"},
                             {"stats": {**pilot["stats"], "halt_reason": "spend"}},
                             {"stats": {**pilot["stats"], "infra_failures": 1}},
                             {"execution": "subprocess"}, {"lifecycle_errors": [{"error": "worker"}]}):
                write_atomic(run / "summary.json", {**pilot, **mutation})
                self.assertFalse(study.session_complete(run, accept_pilot=True), mutation)

    def test_resume_skips_complete_sessions_and_recorded_probes(self):
        seeds = (3000001,)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / "runs"
            build_synthetic_runs(runs, seeds,
                                 directions=("sham_stationary_h40",),
                                 arms=("fresh_obs_notes", "frozen_notes_h40",
                                       "no_memory"))
            # A torn tail line in the probe journal must not stop the resume.
            with (runs / "probes.jsonl").open("a") as journal:
                journal.write('{"key": "tore')
            with patch.object(study, "LAB", _touch(runs)), \
                 patch.object(study, "run_session",
                              side_effect=AssertionError("sessions are complete")), \
                 patch.object(study, "post_json",
                              side_effect=AssertionError("probes already recorded")), \
                 patch.object(study, "serving", lambda *a, **k: _nullcontext()), \
                 redirect_stdout(io.StringIO()):
                study.main(["--execute", "--seeds", "3000001",
                            "--directions", "sham_stationary_h40",
                            "--arms", "fresh_obs_notes", "frozen_notes_h40",
                            "--runs", str(runs), "--out", str(root / "out"),
                            "--draws", "50"])
            rows = []
            for line in (runs / "probes.jsonl").read_text().splitlines():
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        pass  # the torn tail stays torn; valid rows survive
            # The builder journaled all three arms (3 x 5 rows); the resume
            # re-probes none of them and keeps every valid row.
            self.assertEqual(len(rows), 15)
            self.assertTrue((root / "out" / "analysis.json").is_file())

    def test_probes_run_once_each_session_is_complete(self):
        seeds = (3000001,)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / "runs"
            build_synthetic_runs(runs, seeds, directions=("sham_stationary_h40",),
                                 arms=("fresh_obs_notes", "frozen_notes_h40"),
                                 probes=False)
            calls = []

            def fake_post_json(url, payload, timeout):
                self.assertEqual(url, "http://127.0.0.1:9934/v1/chat/completions")
                calls.append(json.loads(payload["messages"][1]["content"]))
                return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(
                    {"archetype": "station", "confidence": 0.9,
                     "evidence": "never bets"})}}], "usage": {}}

            with patch.object(study, "LAB", _touch(runs)), \
                 patch.object(study, "run_session",
                              side_effect=AssertionError("sessions are complete")), \
                 patch.object(study, "post_json", fake_post_json), \
                 patch.object(study, "serving", lambda *a, **k: _nullcontext()), \
                 redirect_stdout(io.StringIO()):
                study.main(["--execute", "--seeds", "3000001",
                            "--directions", "sham_stationary_h40",
                            "--arms", "fresh_obs_notes", "frozen_notes_h40",
                            "--runs", str(runs), "--out", str(root / "out"),
                            "--draws", "50"])
            self.assertEqual(len(calls), 10)
            self.assertTrue(all(obs["seat"] == 1 for obs in calls))
            self.assertNotIn("ground_truth", json.dumps(calls))
            rows = [json.loads(line) for line in
                    (runs / "probes.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 10)
            self.assertTrue(all(row["correct"] for row in rows))  # sham stays station

    def test_probe_reasks_with_same_observation_after_truncation(self):
        answer = json.dumps({"archetype": "station", "confidence": 0.9,
                             "evidence": "calls frequently"})
        responses = [
            {"choices": [{"finish_reason": finish, "message": {"content": answer}}]}
            for finish in ("length", "stop")
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            direction, arm = "station_to_overfolder", "fresh_obs_notes"
            args = types.SimpleNamespace(url=study.LOCAL_URL, runs=root)
            archive = {"notebooks": {100: "seat 1 often calls"}, "stat_snapshots": []}
            journal = root / "probes.jsonl"
            with patch.dict(study.PROTOCOL, probe_hands=(110,)), \
                 patch.object(study, "load_views", return_value=[[]] * 120), \
                 patch.object(study, "load_audit", return_value=archive), \
                 patch.object(study, "post_json", side_effect=responses) as send, \
                 journal.open("w") as stream:
                study.run_probes(args, direction, arm, 3000001, set(), stream)
            result = json.loads(journal.read_text())
        first, retry = (call.args[1] for call in send.call_args_list)
        self.assertEqual(first["messages"], retry["messages"][:-1])
        self.assertEqual(retry["messages"][-1], {"role": "assistant", "content": "{"})
        self.assertTrue(first["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(retry["chat_template_kwargs"],
                         {"enable_thinking": False, "reasoning_effort": "none"})
        self.assertEqual([attempt["finish_reason"] for attempt in result["attempts"]],
                         ["length", "stop"])
        self.assertEqual(result["answer"]["archetype"], "station")

    def test_probes_wait_for_a_clean_session(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / "runs"

            def failing_session(lab, config, run_dir, arm, direction):
                raise RuntimeError(f"Session did not complete cleanly: {run_dir}")

            with patch.object(study, "LAB", _touch(runs)), \
                 patch.object(study, "run_session", failing_session), \
                 patch.object(study, "post_json",
                              side_effect=AssertionError("probes must wait")), \
                 patch.object(study, "serving", lambda *a, **k: _nullcontext()), \
                 redirect_stdout(io.StringIO()), \
                 self.assertRaisesRegex(RuntimeError, "did not complete cleanly"):
                study.main(["--execute", "--seeds", "3000001",
                            "--directions", "sham_stationary_h40",
                            "--arms", "fresh_obs_notes",
                            "--runs", str(runs), "--out", str(root / "out"),
                            "--draws", "50"])
            journal = runs / "probes.jsonl"
            self.assertFalse(journal.exists() and journal.read_text().strip())

    def test_manifest_locks_the_design_but_allows_narrower_resumes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / "runs"
            build_synthetic_runs(runs, (3000001,),
                                 directions=("sham_stationary_h40",),
                                 arms=("oracle_cheat_sheet",), probes=False)
            base = ["--execute", "--seeds", "3000001", "--runs", str(runs),
                    "--out", str(root / "out"), "--draws", "50"]
            with patch.object(study, "LAB", _touch(runs)), \
                 patch.object(study, "run_session",
                              side_effect=AssertionError("nothing is pending")), \
                 patch.object(study, "post_json",
                              side_effect=AssertionError("oracle is not probed")), \
                 patch.object(study, "serving", lambda *a, **k: _nullcontext()), \
                 redirect_stdout(io.StringIO()):
                study.main(base + ["--directions", "sham_stationary_h40",
                                   "--arms", "oracle_cheat_sheet"])
                manifest = json.loads((runs / "manifest.json").read_text())
                self.assertEqual(manifest["design"]["seeds"], [3000001])
                self.assertEqual(len(manifest["design"]["directions"]), 6)
                self.assertEqual(manifest["filters"]["arms"], ["oracle_cheat_sheet"])
                # A different seed subset is a legal resume (sessions are keyed per seed).
                with patch.object(study, "run_session",
                                  side_effect=AssertionError("reached run_session")):
                    with self.assertRaisesRegex(AssertionError, "reached run_session"):
                        study.main(base + ["--seeds", "3000002"])
                # A changed scientific protocol value is still refused.
                with patch.dict(study.PROTOCOL, {"notebook_every": 10}):
                    with self.assertRaisesRegex(ValueError, "Design differs"):
                        study.main(base)
                # Request timeouts are serving settings and may differ on resume.
                with patch.dict(study.PROTOCOL, {"timeout_ms": 1}):
                    study.main(base + ["--directions", "sham_stationary_h40",
                                       "--arms", "oracle_cheat_sheet"])


def _touch(runs: Path) -> Path:
    lab = Path(runs) / "poker-lab-fixture"
    lab.parent.mkdir(parents=True, exist_ok=True)
    if not lab.exists():
        lab.write_text("")
    return lab


class PostRiverTurnTests(unittest.TestCase):
    def test_post_river_turn_cost_keeps_a_turn_only_split(self):
        self.assertEqual(study.post_river_turn_cost(1.0, 2.0), 3.0)
        self.assertEqual(study.post_river_turn_cost(1.0, None), 1.0)
        self.assertEqual(study.post_river_turn_cost(None, 2.5), 2.5)
        self.assertIsNone(study.post_river_turn_cost(None, None))


class LoadAuditStatsTests(unittest.TestCase):
    def test_probes_read_the_sliding_window_stats_the_model_saw(self):
        hud = [[], {"session_total": {"dealt": 4}, "recent_20": {"dealt": 2}}]
        legacy = [[], {"dealt": 4}]

        def request(context):
            return {"kind": "request", "purpose": "action", "attempt": 1,
                    "body": {"messages": [{"role": "system", "content": "s"},
                                          {"role": "user", "content": json.dumps(context)}]}}

        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            lines = [
                request({"completed_hand_stats": legacy, "hud_stats": hud}),
                request({"completed_hand_stats": legacy}),  # pre-hud legacy log
            ]
            (run / "model-private.jsonl").write_text(
                "\n".join(json.dumps(line) for line in lines) + "\n")
            audit = study.load_audit(run)
        self.assertEqual(audit["stat_snapshots"], [hud, legacy])


@unittest.skipUnless(study.LAB.is_file() and os.environ.get("INKLING_LIVE_LAB_TESTS") == "1",
                    "set INKLING_LIVE_LAB_TESTS=1 with target/debug/poker-lab built "
                    "(a turn-graded session takes several minutes)")
class LiveLabSessionTests(unittest.TestCase):
    """One real `poker-lab openrouter` session against a loopback mock model.

    The mock answers every model request on 127.0.0.1 with a fixed action, so
    the session costs nothing. It exercises run_session, the lab's own
    analyzer and load_audit together, the way the study runs them.
    """

    def test_switching_session_grades_completely_and_audits_hud_stats(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _ChatHandler)
        server.reply = _legal_action_reply
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        direction = "station_to_overfolder"
        config = study.table_config("sliding_tracker", direction, 1,
                                    server.server_address[1])
        lab_run = subprocess.run

        def quiet_lab(argv, **kwargs):
            # The lab narrates every hand on stdout; the study reads its files.
            if "openrouter" in argv:
                kwargs.setdefault("stdout", subprocess.DEVNULL)
            return lab_run(argv, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "sliding_tracker" / "seed-1"
            with patch.object(study.subprocess, "run", side_effect=quiet_lab):
                study.run_session(study.LAB, config, run, "sliding_tracker", direction)
            self.assertTrue(study.session_complete(run))
            aggregate = json.loads((run / "analyze.json").read_text())
            self.assertEqual(aggregate["river_grade_errors"], [])
            split = study.read_split(run)
            self.assertIsNotNone(split)
            self.assertEqual(split["pre"]["seat_hands"], 40)
            self.assertEqual(split["post"]["seat_hands"], 80)
            self.assertEqual(split["pre"]["river_graded"] + split["post"]["river_graded"],
                             sum(1 for line in (run / "decisions.jsonl").read_text().splitlines()
                                 if json.loads(line).get("river")))
            audit = study.load_audit(run)
            self.assertTrue(audit["stat_snapshots"])
            self.assertTrue(any(snapshot[1].get("recent_20") for snapshot in
                                audit["stat_snapshots"] if len(snapshot) > 1))


@unittest.skipUnless(study.LAB.is_file() and os.environ.get("INKLING_LIVE_LAB_TESTS") == "1",
                     "set INKLING_LIVE_LAB_TESTS=1 with target/debug/poker-lab built")
class RecoveryReplayTests(unittest.TestCase):
    def test_120_hand_lab_replay_recovers_truncated_actions_and_compacts_notes(self):
        calls = {"cut": 0, "compress": 0}

        def reply(request_text):
            request = json.loads(request_text)
            system = request["messages"][0]["content"]
            thinking = request["chat_template_kwargs"]["enable_thinking"]
            if system.startswith("The notebook draft is"):
                calls["compress"] += 1
                self.assertFalse(thinking)
                self.assertEqual(len(request["messages"]), 3)
                self.assertEqual(request["messages"][-1], {"role": "assistant", "content": "{"})
                return '{"operation":"replace","notebook":"Seat 1 sometimes calls."}'
            if "prior_notebook" in request["messages"][1]["content"]:
                self.assertFalse(thinking)
                self.assertEqual(request["messages"][-1], {"role": "assistant", "content": "{"})
                return json.dumps({"operation": "replace", "notebook": "x" * 1601})
            if thinking:
                calls["cut"] += 1
                self.assertEqual(request["max_tokens"], 4096)
                return "length", ""
            self.assertEqual(request["max_tokens"], 256)
            self.assertEqual(request["messages"][-1], {"role": "assistant", "content": "{"})
            return _legal_action_reply(request_text)

        with ThreadingHTTPServer(("127.0.0.1", 0), _ChatHandler) as server:
            server.reply = reply
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with tempfile.TemporaryDirectory(dir=study.ROOT / "target") as directory:
                    root = Path(directory)
                    run = root / "run"
                    direction = "station_to_overfolder"
                    arm = "fresh_obs_notes"
                    config = study.table_config(arm, direction, 3000001, server.server_port)
                    write_atomic(root / "config.json", config)
                    subprocess.run(study.session_command(study.LAB, root / "config.json", run,
                                                         arm, direction), check=True,
                                   capture_output=True)
                    summary = study.completed_summary(run)
                    self.assertIsNotNone(summary)
                    counts = study.session_reliability(run, summary)
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(calls["cut"], counts["action_decisions"])
        self.assertEqual(counts["reasked_actions"], counts["truncated_actions"])
        self.assertEqual(calls["compress"], 24)
        self.assertEqual(counts["memory_errors"], 0)
        self.assertLess(counts["fallbacks"] / counts["action_decisions"], 0.005)


@unittest.skipUnless(os.environ.get("INKLING_PHASE1_REPLAY_ROOT"),
                     "set INKLING_PHASE1_REPLAY_ROOT to the archived seed-3000001 runs")
class ArchivedContextReplayTests(unittest.TestCase):
    def test_120_hand_archives_fit_all_registered_probes_with_completion_headroom(self):
        root = Path(os.environ["INKLING_PHASE1_REPLAY_ROOT"])
        base = os.environ.get("INKLING_PHASE1_TOKENIZER_URL", study.LOCAL_URL).rstrip("/")
        runs = sorted(root.glob("*/*/seed-3000001"))
        self.assertEqual(len(runs), 4)
        lengths = []
        for run in runs:
            views = study.load_views(run)
            self.assertEqual(len(views), 120)
            direction, arm = run.parts[-3:-1]
            audit = study.load_audit(run)
            audit["first_stats"] = study.align_stats(views, audit["stat_snapshots"])
            for hand in study.PROTOCOL["probe_hands"]:
                notebook, stats = study.probe_memory(arm, direction, hand, audit)
                observation = study.build_probe_observation(
                    [("session", views, 1)], notebook, stats, hand)
                for thinking in (True, False):
                    payload = study.probe_payload(observation, thinking=thinking)
                    prompt = study.post_json(f"{base}/apply-template", payload, 10)["prompt"]
                    tokens = study.post_json(f"{base}/tokenize",
                                             {"content": prompt, "add_special": True}, 10)["tokens"]
                    total = len(tokens) + payload["max_tokens"]
                    self.assertLess(total, study.PROTOCOL["context_per_slot"], (run, hand))
                    lengths.append(total)
        print(f"Longest archived prompt plus completion allowance: {max(lengths)} tokens")


def _legal_action_reply(request_text: str) -> str:
    """Check when the observation makes check legal, otherwise call.

    The observation is JSON inside the request body, so its quotes are escaped
    there; matching the bare `check":true` token covers both forms.
    """
    if 'check\\":true' in request_text or 'check":true' in request_text:
        return '{"action":"check","amount":null}'
    return '{"action":"call","amount":null}'


class _ChatHandler(BaseHTTPRequestHandler):
    """Answers every chat-completion request with the server's reply function."""

    def do_POST(self):
        request_text = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()
        reply = self.server.reply(request_text)
        finish, content = reply if isinstance(reply, tuple) else ("stop", reply)
        body = json.dumps({
            "id": "mock", "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": finish,
                         "message": {"role": "assistant",
                                     "content": content}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class SeedParsingTests(unittest.TestCase):
    def test_ranges_and_singles_parse(self):
        self.assertEqual(study.seed_list("3000001..3000003, 3000009"),
                         [3000001, 3000002, 3000003, 3000009])
        self.assertEqual(study.parser().parse_args([]).seeds, list(study.DEFAULT_SEEDS))
        for value in ("3000002..3000001", "abc", "1..2,1"):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                study.seed_list(value)


if __name__ == "__main__":
    unittest.main()
