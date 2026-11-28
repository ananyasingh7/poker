"""Offline tests for the Phase 1 SwitchingBot in-game learning study.

No network, no poker-lab binary, no real subprocesses: every lab call,
server spawn and inference call is patched with synthetic fixtures.
"""

from contextlib import redirect_stdout
import argparse
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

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


def probe_row(direction, arm, seed, hand, archetype, correct=None):
    truth = study.ground_truth(direction, hand)
    return {
        "key": study.probe_row_key(direction, arm, seed, hand),
        "direction": direction, "arm": arm, "seed": seed, "hand": hand,
        "segment": study.regime_at(direction, hand), "ground_truth": truth,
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
        self.assertEqual(study.ARMS["frozen_notes_h40"], {"pre": "notes", "post": "none"})
        self.assertEqual(study.ARMS["fresh_obs_notes"], {"pre": "notes", "post": "notes"})
        self.assertEqual(study.ARMS["no_memory"], {"pre": "none", "post": "none"})
        self.assertEqual(study.ARMS["sliding_tracker"], {"pre": "stats", "post": "stats"})
        self.assertEqual(study.ARMS["tracker_plus_notes"], {"pre": "both", "post": "both"})
        self.assertEqual(study.ARMS["oracle_cheat_sheet"],
                         {"pre": "oracle", "post": "oracle"})

    def test_directions_cover_both_switch_pairs_plus_shams(self):
        for name in ("station_to_overfolder", "overfolder_to_station",
                     "tight_to_aggressive", "aggressive_to_tight",
                     "sham_stationary_h40", "sham_stationary_h60"):
            self.assertIn(name, study.DIRECTIONS)
        self.assertEqual(study.DIRECTIONS["station_to_overfolder"]["switch_hand"], 40)
        self.assertEqual(study.DIRECTIONS["tight_to_aggressive"]["switch_hand"], 60)
        for name in study.DIRECTIONS:
            hands = study.segment_hands(name)
            self.assertEqual(hands["pre"] + hands["post"], study.PROTOCOL["hands"])
            self.assertGreater(hands["pre"], 0)
            self.assertGreater(hands["post"], 0)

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
    def test_every_arm_segment_config_matches_the_protocol(self):
        port = 9934
        for arm in study.ARMS:
            for direction in study.DIRECTIONS:
                for segment in ("pre", "post"):
                    config = study.table_config(arm, direction, segment, 3000001, port)
                    with self.subTest(arm=arm, direction=direction, segment=segment):
                        self.assertEqual(config["seats"], 6)
                        self.assertEqual(config["model_seat"], 0)
                        self.assertEqual(config["local_port"], port)
                        self.assertEqual(config["memory"], study.ARMS[arm][segment])
                        self.assertEqual(config["scaffold"], "features")
                        self.assertTrue(config["reasoning_enabled"])
                        # The lab refuses reasoning_effort on local endpoints;
                        # low effort is enforced by the server launch flags.
                        self.assertNotIn("reasoning_effort", config)
                        self.assertFalse(config["local_json_prefill"])
                        self.assertEqual(config["seed"], 3000001)
                        self.assertEqual(config["spend_limit_usd"], 0.0001)
                        self.assertEqual(config["opponents"], "mixed")
                        self.assertEqual(
                            config["opponent_field"],
                            [study.ground_truth(
                                direction, 1 if segment == "pre" else 120),
                             *study.STATIONARY_FIELD])
                        self.assertEqual(config["opponent_variation"],
                                         {"personalities": True, "mixing": 0.1,
                                          "random_field": False})
                        self.assertTrue(config["reset_stacks"])
                        hands = study.segment_hands(direction)[segment]
                        self.assertEqual(config["hands"], hands)
                        self.assertEqual(config["max_requests"], hands * 250)
                        if config["memory"] in ("notes", "both"):
                            self.assertEqual(config["notebook_every"], 5)
                        else:
                            self.assertNotIn("notebook_every", config)

    def test_frozen_arm_matches_its_name_on_the_boundary(self):
        pre = study.table_config("frozen_notes_h40", "station_to_overfolder",
                                 "pre", 3000002, 9934)
        post = study.table_config("frozen_notes_h40", "station_to_overfolder",
                                  "post", 3000002, 9934)
        self.assertEqual(pre["memory"], "notes")
        self.assertEqual(post["memory"], "none")

    def test_segments_share_one_seed_across_the_boundary(self):
        for direction in study.DIRECTIONS:
            if direction.startswith("sham"):
                continue  # the sham target is stationary by design
            pre = study.table_config("no_memory", direction, "pre", 3000003, 9934)
            post = study.table_config("no_memory", direction, "post", 3000003, 9934)
            self.assertEqual(pre["seed"], post["seed"])
            self.assertNotEqual(pre["opponent_field"][0], post["opponent_field"][0])
            self.assertEqual(pre["opponent_field"][1:], post["opponent_field"][1:])

    def test_unknown_arm_or_segment_is_rejected(self):
        for kwargs in ({"arm": "notes_only", "direction": "sham_stationary_h40",
                        "segment": "pre"},
                       {"arm": "no_memory", "direction": "sham_stationary_h40",
                        "segment": "mid"}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                study.table_config(port=9934, seed=3000001, **kwargs)

    def test_serve_command_enforces_low_effort_thinking(self):
        command = study.serve_command(9934)
        self.assertEqual(command[:2], [str(study.LAUNCHER), "--port"])
        self.assertEqual(command[command.index("--reasoning") + 1], "on")
        self.assertEqual(command[command.index("--effort") + 1], "low")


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
            [("pre", views, 1)], "notes about betting", None, 20)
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
            # At the segment's final hand, the newest known stats stand in.
            self.assertEqual(study.stats_through(first, 2, 2)[1]["dealt"], 3)
            self.assertIsNone(study.stats_through({}, 0, 2))

    def test_probe_memory_maps_global_hands_to_segments(self):
        audits = {
            "pre": {"notebooks": {20: "pre notes", 35: "later pre notes"},
                    "first_stats": {20: [{"dealt": 20}, {"dealt": 20}]}},
            "post": {"notebooks": {15: "post notes"},
                     "first_stats": {15: [{"dealt": 15}, {"dealt": 15}]}},
        }
        notebook, stats = study.probe_memory("fresh_obs_notes", "station_to_overfolder",
                                             20, audits)
        self.assertEqual((notebook, stats), ("pre notes", None))
        notebook, stats = study.probe_memory("fresh_obs_notes", "station_to_overfolder",
                                             55, audits)
        self.assertEqual((notebook, stats), ("post notes", None))
        notebook, stats = study.probe_memory("sliding_tracker", "station_to_overfolder",
                                             55, audits)
        self.assertEqual((notebook, stats), (None, {"dealt": 15}))
        notebook, stats = study.probe_memory("sliding_tracker", "station_to_overfolder",
                                             20, audits)
        self.assertEqual(stats, {"dealt": 20})
        # Frozen notes exist before the switch and are gone after it.
        notebook, _ = study.probe_memory("frozen_notes_h40", "station_to_overfolder",
                                         35, audits)
        self.assertEqual(notebook, "later pre notes")
        notebook, _ = study.probe_memory("frozen_notes_h40", "station_to_overfolder",
                                         80, audits)
        self.assertIsNone(notebook)

    def test_probe_observation_stitches_segments_in_play_order(self):
        pre = [[hand_view([{"event": "act", "seat": 1,
                            "action": {"type": "fold"}}])]] * 40
        post = [[hand_view([{"event": "act", "seat": 1,
                             "action": {"type": "check"}}])]] * 15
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
    def test_docstring_discloses_that_the_frozen_arm_has_no_notes(self):
        doc = study.__doc__ or ""
        self.assertIn("cannot inject", doc)
        self.assertIn("does not measure the cost of stale", doc)
        self.assertNotIn("learning shows as lower regret for the updating arm", doc)

    def test_summary_states_the_frozen_arm_limitation(self):
        lines = "\n".join(study.summary_lines(
            {"generated": "test", "layers": {}}, [3000001]))
        self.assertIn("cannot switch a bot mid-session or inject notebook", lines)
        self.assertIn("plays post-switch with no notes", lines)
        self.assertIn("not stale vs", lines)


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
                         drop_frozen_post_seed=None, dirty_seed=None, probes=True):
    """A small synthetic study tree with cached lab gradings and probe rows."""
    view = [hand_view([{"event": "act", "seat": 1, "action": {"type": "fold"}}])]
    for direction in directions:
        switch = study.DIRECTIONS[direction]["switch_hand"]
        for arm in arms:
            for seed in seeds:
                if arm == "frozen_notes_h40" and seed == drop_frozen_post_seed:
                    continue  # simulate a session that never finished
                for segment in ("pre", "post"):
                    run = study.seg_dir(root, direction, arm, seed, segment)
                    hands = study.segment_hands(direction)[segment]
                    dirty = dirty_seed is not None and seed == dirty_seed
                    summary = clean_summary(hands)
                    if dirty:
                        summary["clean"] = False
                    write_atomic(run / "summary.json", summary)
                    data = persona(seed, arm)
                    post = segment == "post"
                    write_atomic(run / "analyze.json", {"style": [
                        style_row(
                            seat_hands=hands,
                            bb_per_100=data["post_raw"] if post else 1.0,
                            adjusted_bb_per_100=data["post_adjusted"] if post else 0.5,
                            river_cost_bb_per_100=(data["post_river_turn_cost"] * 0.75
                                                   if post else 4.0),
                            turn_cost_bb_per_100=(data["post_river_turn_cost"] * 0.25
                                                  if post else 1.0),
                            river_graded=2 if post else 1, turn_graded=1),
                        style_row(label="station", is_model=False),
                    ]})
                    # One exact river grade and one sampled multiway grade.
                    rows = ([{"hand": 1, "seat": 0,
                              "river": {"range_sizes": [20, 10], "loss": 0.0}},
                             {"hand": 2, "seat": 0,
                              "river": {"range_sizes": [30, 20], "loss": 1.0}}]
                            if post else [])
                    (run / "decisions.jsonl").write_text(
                        "".join(json.dumps(row) + "\n" for row in rows))
                    (run / "seat-0.jsonl").write_text(json.dumps(view) + "\n")
                    lines = []
                    if study.ARMS[arm][segment] in ("notes", "both"):
                        lines.append({"kind": "notebook_update", "hand": 1,
                                      "before": "", "after": "seat 1 folds a lot"})
                    (run / "model-private.jsonl").write_text(
                        "".join(json.dumps(line) + "\n" for line in lines))
    if probes:
        rows = []
        for direction in directions:
            for arm in arms:
                for seed in seeds:
                    if arm == "frozen_notes_h40" and seed == drop_frozen_post_seed:
                        continue
                    data = persona(seed, arm)
                    for hand in study.PROTOCOL["probe_hands"]:
                        pre = hand <= switch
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
            # Half of the post-segment river grades were sampled multiway.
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
                                 drop_frozen_post_seed=3000004, dirty_seed=3000001)
            analysis = study.analyze_runs(self.args(root / "runs", root / "out", seeds))
            coverage = analysis["coverage"]["station_to_overfolder"]
            self.assertEqual(coverage["fresh_obs_notes"], 3)  # dirty seed dropped
            self.assertEqual(coverage["frozen_notes_h40"], 2)  # dropped post segment
            decision = analysis["layers"]["station_to_overfolder"]["decision"][
                "fresh_obs_notes_minus_frozen_notes_h40__post_river_turn_cost"]
            self.assertEqual(decision["n"], 2)

    def test_segment_metrics_require_clean_complete_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "seg"
            write_atomic(run / "summary.json", clean_summary(40))
            write_atomic(run / "analyze.json", {"style": [style_row()]})
            (run / "decisions.jsonl").write_text("")
            metrics = study.segment_metrics(run)
            self.assertEqual(metrics["hands"], 40)
            self.assertEqual(metrics["river_cost_bb_per_100"], 1.5)
            self.assertEqual((metrics["graded_river"], metrics["sampled_river"]), (0, 0))
            write_atomic(run / "summary.json", {**clean_summary(40), "clean": False})
            self.assertIsNone(study.segment_metrics(run))
            self.assertIsNone(study.segment_metrics(run.parent / "missing"))

    def test_sampled_flag_follows_the_labs_joint_combination_budget(self):
        def metrics_for(sizes):
            run = Path(tempfile.mkdtemp())
            try:
                write_atomic(run / "summary.json", clean_summary(40))
                write_atomic(run / "analyze.json", {"style": [style_row(river_graded=1)]})
                (run / "decisions.jsonl").write_text(
                    json.dumps({"hand": 1, "seat": 0,
                                "river": {"range_sizes": sizes, "loss": 0.0}}) + "\n")
                return study.segment_metrics(run)
            finally:
                shutil.rmtree(run)
        exact = metrics_for([20, 10])    # 200 joint holdings: enumerated
        sampled = metrics_for([25, 20])  # 500 joint holdings: sampled
        self.assertEqual(exact["sampled_river"], 0)
        self.assertEqual(sampled["sampled_river"], 1)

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
            self.assertEqual(design["totals"]["segment_runs"], 144)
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
            run = Path(directory) / "seg"
            self.assertFalse(study.session_complete(run))
            write_atomic(run / "summary.json", clean_summary(40))
            self.assertTrue(study.session_complete(run))
            for mutation in ({"clean": False}, {"completed_hands": 39},
                             {"outage": True}, {"stats": {"halt_reason": "spend"}}):
                write_atomic(run / "summary.json", {**clean_summary(40), **mutation})
                self.assertFalse(study.session_complete(run), mutation)
            (run / "summary.json").write_text("{broken")
            self.assertFalse(study.session_complete(run))

    def test_resume_skips_complete_segments_and_recorded_probes(self):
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
            ran = []

            def fake_run_segment(lab, config, run_dir):
                ran.append(run_dir)
                write_atomic(run_dir / "summary.json", clean_summary(config["hands"]))
                write_atomic(run_dir / "analyze.json",
                             {"style": [style_row(seat_hands=config["hands"])]})
                (run_dir / "decisions.jsonl").write_text("")

            with patch.object(study, "LAB", _touch(runs)), \
                 patch.object(study, "run_segment", fake_run_segment), \
                 patch.object(study, "post_json",
                              side_effect=AssertionError("probes already recorded")), \
                 patch.object(study, "serving", lambda *a, **k: _nullcontext()), \
                 redirect_stdout(io.StringIO()):
                study.main(["--execute", "--seeds", "3000001",
                            "--directions", "sham_stationary_h40",
                            "--arms", "fresh_obs_notes", "frozen_notes_h40",
                            "--runs", str(runs), "--out", str(root / "out"),
                            "--draws", "50"])
            # Everything was already complete: nothing re-ran.
            self.assertEqual(ran, [])
            # The builder journaled all three arms (15 rows); the filtered
            # resume re-probes none of them and preserves every valid row.
            rows = []
            for line in (runs / "probes.jsonl").read_text().splitlines():
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        pass  # the torn tail stays torn; valid rows survive
            self.assertEqual(len(rows), 15)
            self.assertTrue((root / "out" / "analysis.json").is_file())

    def test_probes_run_once_both_segments_complete(self):
        seeds = (3000001,)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / "runs"
            build_synthetic_runs(runs, seeds,
                                 directions=("sham_stationary_h40",),
                                 arms=("fresh_obs_notes", "frozen_notes_h40",
                                       "no_memory"))
            (runs / "probes.jsonl").unlink()
            calls = []

            def fake_post_json(url, payload, timeout):
                calls.append(json.loads(payload["messages"][1]["content"]))
                return {"choices": [{"message": {"content": json.dumps(
                    {"archetype": "station", "confidence": 0.9,
                     "evidence": "never bets"})}}], "usage": {}}

            with patch.object(study, "LAB", _touch(runs)), \
                 patch.object(study, "run_segment",
                              side_effect=AssertionError("segments are complete")), \
                 patch.object(study, "post_json", fake_post_json), \
                 patch.object(study, "serving", lambda *a, **k: _nullcontext()), \
                 redirect_stdout(io.StringIO()):
                study.main(["--execute", "--seeds", "3000001",
                            "--directions", "sham_stationary_h40",
                            "--arms", "fresh_obs_notes", "frozen_notes_h40",
                            "--runs", str(runs), "--out", str(root / "out"),
                            "--draws", "50"])
            # Five probe hands per arm; the probe context stitches both
            # segments and carries no ground truth.
            self.assertEqual(len(calls), 10)
            self.assertTrue(all(obs["seat"] == 1 for obs in calls))
            self.assertNotIn("ground_truth", json.dumps(calls))
            rows = [json.loads(line) for line in
                    (runs / "probes.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 10)
            self.assertTrue(all(row["correct"] for row in rows))  # sham stays station

    def test_probes_wait_until_both_segments_are_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / "runs"
            build_synthetic_runs(runs, (3000001,),
                                 directions=("sham_stationary_h40",),
                                 arms=("fresh_obs_notes",))
            (runs / "probes.jsonl").unlink()
            # Break the fresh arm's post segment so probes must not run.
            write_atomic(study.seg_dir(runs, "sham_stationary_h40", "fresh_obs_notes",
                                       3000001, "post") / "summary.json",
                         {**clean_summary(80), "clean": False})
            ran = []

            def fake_run_segment(lab, config, run_dir):
                ran.append(run_dir)
                # The re-run fails its summary again: the segment stays pending.
                write_atomic(run_dir / "summary.json",
                             {**clean_summary(config["hands"]), "clean": False})
                write_atomic(run_dir / "analyze.json", {"style": [style_row()]})
                (run_dir / "decisions.jsonl").write_text("")

            with patch.object(study, "LAB", _touch(runs)), \
                 patch.object(study, "run_segment", fake_run_segment), \
                 patch.object(study, "post_json",
                              side_effect=AssertionError("probes must wait")), \
                 patch.object(study, "serving", lambda *a, **k: _nullcontext()), \
                 redirect_stdout(io.StringIO()):
                study.main(["--execute", "--seeds", "3000001",
                            "--directions", "sham_stationary_h40",
                            "--arms", "fresh_obs_notes",
                            "--runs", str(runs), "--out", str(root / "out"),
                            "--draws", "50"])
            self.assertEqual(len(ran), 1)  # only the dirty post segment re-ran
            journal = runs / "probes.jsonl"
            self.assertFalse(journal.exists() and journal.read_text().strip())

    def test_manifest_locks_the_design_but_allows_narrower_resumes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / "runs"
            build_synthetic_runs(runs, (3000001,),
                                 directions=("sham_stationary_h40",),
                                 arms=("oracle_cheat_sheet",))
            base = ["--execute", "--seeds", "3000001", "--runs", str(runs),
                    "--out", str(root / "out"), "--draws", "50"]
            with patch.object(study, "LAB", _touch(runs)), \
                 patch.object(study, "run_segment",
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
                with self.assertRaisesRegex(ValueError, "Design differs"):
                    study.main(base + ["--seeds", "3000002"])


def _touch(runs: Path) -> Path:
    lab = Path(runs) / "poker-lab-fixture"
    lab.parent.mkdir(parents=True, exist_ok=True)
    if not lab.exists():
        lab.write_text("")
    return lab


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
