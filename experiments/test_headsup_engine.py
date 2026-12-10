#!/usr/bin/env python3
"""Unit and end-to-end server tests for the Heads-Up freezeout engine and Arena server."""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer

from experiments import headsup_engine as hu
from experiments import headsup_server as hs


def test_seven_card_evaluator_rankings_and_wheel():
    sf, sf_name = hu.evaluate_seven(["As", "Ks", "Qs", "Js", "Ts", "2d", "3c"])
    quads, q_name = hu.evaluate_seven(["Ah", "Ad", "Ac", "As", "Kh", "2d", "3c"])
    fh, fh_name = hu.evaluate_seven(["Kh", "Kd", "Kc", "9s", "9d", "2c", "3h"])
    flush, fl_name = hu.evaluate_seven(["As", "9s", "7s", "4s", "2s", "Kd", "Qc"])
    wheel, w_name = hu.evaluate_seven(["Ah", "2d", "3c", "4s", "5h", "Kd", "Qc"])
    assert sf_name == "Straight Flush"
    assert q_name == "Four of a Kind"
    assert fh_name == "Full House"
    assert fl_name == "Flush"
    assert w_name == "Straight"
    assert sf > quads > fh > flush > wheel


def test_headsup_turn_order_no_autotopup_and_thoughts_visibility():
    m = hu.HeadsUpMatch(model_id="grpo_v3", starting_stack=400, seed=42, player_name="Alice")
    assert m.hand_number == 1
    assert m.button == 0  # Seat 0 (Human) is BTN/SB on hand 1
    assert m.to_act == 0  # BTN/SB acts first preflop in HU
    assert m.stacks == [399, 398]  # 1/2 blinds posted

    # Live state hides AI hole cards & thoughts
    live = m.to_client_state(role="player")
    assert live["ai_hole"] == ["??", "??"]
    assert live["current_thoughts"] == []

    # Human calls SB -> AI checks BB -> Flop
    m.apply_action(0, "call")
    assert m.to_act == 1
    # Canonical poker_action_v2 observation serializes cleanly
    obs_json = m.serialize_ai_prompt()
    obs = json.loads(obs_json)
    assert obs["seat"] == 1
    assert obs["legal"]["check"] is True

    th = hu.ThoughtRecord(street="preflop", action="check", amount=None, thinking="Free flop.", raw_text='{"action":"check","amount":null}')
    m.apply_action(1, "check", thought=th)
    assert m.street == "flop"
    assert len(m.board) == 3
    # Postflop in HU: BB (seat 1) acts first
    assert m.to_act == 1

    # Pause blocks actions
    m.toggle_pause(True)
    try:
        m.apply_action(1, "check")
        assert False, "Expected ValueError while paused"
    except ValueError:
        pass
    m.toggle_pause(False)

    # AI bets 4, Human folds -> hand_complete (not auto-dealt!)
    m.apply_action(1, "raise_to", 4, thought=hu.ThoughtRecord(street="flop", action="raise_to", amount=4, thinking="C-bet flop.", raw_text='{"action":"raise_to","amount":4}'))
    m.apply_action(0, "fold")
    assert m.phase == "hand_complete"
    # No auto-top-up: human lost 2 chips, AI gained 2 chips
    assert m.stacks == [398, 402]

    # Post-hand unlocks AI hole cards & thoughts
    done = m.to_client_state(role="spectator")
    assert done["ai_hole"] != ["??", "??"]
    assert len(done["current_thoughts"]) == 2
    assert done["legal"] is None  # spectator is read-only
    assert len(done["history"]) == 1

    # Next hand rotates button & keeps stacks (no auto-top-up!)
    m.start_next_hand()
    assert m.hand_number == 2
    assert m.button == 1
    assert m.to_act == 1
    assert sum(m.stacks) + m.pot == 800


def test_freezeout_elimination_and_restart():
    m = hu.HeadsUpMatch(model_id="grpo_v3", starting_stack=20, seed=7)
    # Seat 0 shoves all-in, Seat 1 calls -> one side hits 0 (unless exact split)
    m.apply_action(0, "raise_to", 20)
    m.apply_action(1, "call")
    if m.stacks[0] == 0 or m.stacks[1] == 0:
        assert m.phase == "match_over"
        assert m.match_winner in (0, 1)
    # Restart resets to full 20/20 stacks and clears history
    m.restart(model_id="sft_v3", seed=99)
    assert m.model_id == "sft_v3"
    assert m.hand_number == 1
    assert m.phase == "playing"
    assert sum(m.stacks) + m.pot == 40
    assert m.history == []


def test_server_auth_rooms_spectator_and_mock_play():
    async def _run():
        with tempfile.TemporaryDirectory() as td:
            agent = hs.TinkerFreeAgent(Path.cwd(), mock=True)
            arena = hs.ArenaApp(passcode="SECRET12", agent=agent, log_dir=Path(td))
            async with TestClient(TestServer(arena.make_web_app())) as client:
                # Unauthenticated rooms request rejected
                r = await client.get("/api/rooms")
                assert r.status == 401

                # Bad passcode rejected
                r = await client.post("/api/auth", json={"passcode": "WRONG"})
                assert r.status == 401

                # Good passcode sets cookie
                r = await client.post("/api/auth", json={"passcode": "SECRET12"})
                assert r.status == 200

                # Create room (default grpo_v3)
                r = await client.post("/api/rooms", json={"player_name": "Tester"})
                assert r.status == 200
                room = await r.json()
                rid = room["room_id"]
                ptok = room["player_token"]
                assert room["model_id"] == "grpo_v3"
                assert room["role"] == "player"

                # Spectator cannot act
                r = await client.post(f"/api/rooms/{rid}/action", json={"action": "fold"})
                assert r.status == 403

                # Spectator can read live room
                r = await client.get(f"/api/rooms/{rid}")
                assert r.status == 200
                spec_state = await r.json()
                assert spec_state["role"] == "spectator"
                assert spec_state["legal"] is None

                # Player pauses & resumes
                r = await client.post(
                    f"/api/rooms/{rid}/pause",
                    headers={"X-Player-Token": ptok},
                    json={"paused": True},
                )
                assert (await r.json())["paused"] is True
                r = await client.post(
                    f"/api/rooms/{rid}/pause",
                    headers={"X-Player-Token": ptok},
                    json={"paused": False},
                )
                assert (await r.json())["paused"] is False

                # Player folds -> hand_complete + logged to JSONL
                r = await client.post(
                    f"/api/rooms/{rid}/action",
                    headers={"X-Player-Token": ptok},
                    json={"action": "fold"},
                )
                st = await r.json()
                assert st["phase"] == "hand_complete"
                assert st["stacks"] == [399, 401]
                assert len(st["history"]) == 1

                # Next hand works
                r = await client.post(
                    f"/api/rooms/{rid}/next_hand",
                    headers={"X-Player-Token": ptok},
                    json={},
                )
                st2 = await r.json()
                assert st2["hand_number"] == 2
                await asyncio.sleep(0.05)

    asyncio.run(_run())


def test_canonical_decision_aids_river_parity():
    """Verify build_ai_observation emits the full canonical Rust PlayerView + 21-field decision_aids."""
    m = hu.HeadsUpMatch(model_id="grpo_v3", starting_stack=400, seed=123, player_name="Ananya")
    # Advance to hand 2 so Seat 1 (AI) is button/SB, then set up the exact Hand #2 river spot
    m.apply_action(0, "fold")
    m.start_next_hand()
    assert m.button == 1
    m.holes = [["Jd", "Ac"], ["7c", "Ah"]]
    # Preflop: AI raises to 4, Human 3-bets to 10, AI calls
    m.apply_action(1, "raise_to", 4)
    m.apply_action(0, "raise_to", 10)
    m.apply_action(1, "call")
    assert m.street == "flop"
    m.board = ["7d", "Ts", "Kc"]
    m.canonical_history[-1]["cards"] = list(m.board)
    # Flop: Human bets 7, AI calls
    m.apply_action(0, "raise_to", 7)
    m.apply_action(1, "call")
    assert m.street == "turn"
    m.board = ["7d", "Ts", "Kc", "Qc"]
    m.canonical_history[-1]["cards"] = list(m.board)
    # Turn: check, check
    m.apply_action(0, "check")
    m.apply_action(1, "check")
    assert m.street == "river"
    m.board = ["7d", "Ts", "Kc", "Qc", "6h"]
    m.canonical_history[-1]["cards"] = list(m.board)
    # River: Human bets 34
    m.apply_action(0, "raise_to", 34)
    assert m.to_act == 1

    obs = m.build_ai_observation()
    assert obs["street"] == "River"
    aids = obs["decision_aids"]
    assert aids["big_blind"] == 2
    assert aids["hand"] == "A7o"
    assert aids["made_hand"] == "pair"
    assert aids["best_five"]["category"] == "pair"
    assert aids["best_five"]["description"] == "pair, Sevens, A/K/Q kickers"
    assert aids["raises_this_street"] == 1
    assert aids["last_raiser_this_street"] == 0
    windows = [w["window"] for w in aids["board_texture"]["straight_windows"]]
    assert "T-J-Q-K-A" in windows
    assert "9-T-J-Q-K" in windows
    assert aids["blocker_cards"]["blocks_top_straight"] is True
    assert aids["blocker_cards"]["top_straight_window"] == "T-J-Q-K-A"

