#!/usr/bin/env python3
# ABOUTME: Cloud-backed (Tinker :free, $0, 0% Mac GPU) aiohttp server for playable & spectatable Heads-Up NLHE.
# ABOUTME: Supports multi-room live play, passcode auth, read-only spectator links, pause/resume, and post-hand <think>.
"""Heads-Up Poker Arena server backed by Tinker ``:free`` (``$0.00``) or mock/local backends."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from aiohttp import web

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_fulltable_sft as sft  # noqa: E402
import canonical_schema as cs  # noqa: E402
import headsup_engine as hu  # noqa: E402
from training_guard import (  # noqa: E402
    HARD_MAX_USD,
    require_free_tinker_model,
    require_zero_cost,
)

BASE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DEFAULT_EFFORT = 0.2
DEFAULT_MAX_TOKENS = 4096
DEFAULT_TEMPERATURE = 0.3
DEFAULT_TOP_P = 0.9
HTML_PATH = Path(__file__).resolve().parent / "headsup_web.html"

MODEL_REGISTRY: dict[str, dict[str, str | None]] = {
    "grpo_v5": {
        "label": "GRPO v5 (All-Time Champion · -66.5% EV cost · 97.9% Raw Cards)",
        "run_dir": "runs/grpo-v5",
        "fallback_uri": "tinker://98bffa0e-5c32-58b7-8a37-e97029af29d0:train:0/external_weights/grpo-000024",
    },
    "sft_v5_1": {
        "label": "SFT v5.1 (Raw-Card + Unguided Qwen3-32B · 301.5 River EV)",
        "run_dir": "runs/sft-v5.1",
        "fallback_uri": "tinker://31aa5128-43a3-594c-9e7d-54e1df72320c:train:0/external_weights/final",
    },
    "grpo_v3": {
        "label": "GRPO v3 (Prior 6-Max Champion · -55.8% EV cost)",
        "run_dir": "runs/canonical-grpo-v3",
        "fallback_uri": "tinker://dab84770-6f26-55ce-bbeb-5b00cb9c386d:train:0/external_weights/grpo-000020",
    },
    "sft_v3": {
        "label": "SFT v3 (GTO Champion · 46.7% PB120)",
        "run_dir": "runs/canonical-sft-v3",
        "fallback_uri": "tinker://383ddbb6-1588-5551-9abe-7da28e4f307e:train:0/external_weights/final",
    },
    "grpo_v4": {
        "label": "GRPO v4 (Mixed PB+6Max · 45.8% PB120)",
        "run_dir": "runs/canonical-grpo-v4",
        "fallback_uri": "tinker://c82dd024-c5a0-53ab-9988-692e0c85ebde:train:0/external_weights/grpo-000024",
    },
    "base": {
        "label": "Base Inkling-2-Mini (Untuned Baseline)",
        "run_dir": None,
        "fallback_uri": None,
    },
}


def resolve_model_uri(model_id: str, repo_root: Path) -> str | None:
    if model_id not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model_id {model_id!r}")
    entry = MODEL_REGISTRY[model_id]
    run_dir = entry["run_dir"]
    if run_dir:
        ckpt = repo_root / run_dir / "checkpoints.jsonl"
        if ckpt.is_file():
            lines = [json.loads(l) for l in ckpt.read_text(encoding="utf-8").splitlines() if l.strip()]
            if lines and isinstance(lines[-1].get("state_path"), str):
                return lines[-1]["state_path"]
    return entry["fallback_uri"]


class TinkerFreeAgent:
    """Thread-safe lazy Tinker ``:free`` sampler with 0-error answer-only re-ask."""

    def __init__(
        self,
        repo_root: Path,
        *,
        effort: float = DEFAULT_EFFORT,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = DEFAULT_TOP_P,
        mock: bool = False,
    ) -> None:
        self.repo_root = repo_root
        self.effort = float(effort)
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.mock = bool(mock)
        self._svc: Any = None
        self._sdk: Any = None
        self._tokenizer: Any = None
        self._renderer: Any = None
        self._stops: list[int] = []
        self._answer_header: list[int] = []
        self._samplers: dict[str, tuple[Any, Any]] = {}
        self._sys_prompt = cs.canonical_system_prompt()

    def _ensure_sdk(self) -> None:
        if self._svc is not None:
            return
        require_free_tinker_model(BASE_MODEL)
        require_zero_cost(0.0, HARD_MAX_USD)
        import tinker
        from tinker_cookbook import renderers, tokenizer_utils

        self._sdk = tinker
        self._svc = tinker.ServiceClient()
        self._tokenizer = tokenizer_utils.get_tokenizer(BASE_MODEL)
        self._renderer = renderers.get_renderer("tml_v0", self._tokenizer)
        self._stops = list(self._renderer.get_stop_sequences())
        try:
            u = [{"role": "user", "content": "hi"}]
            ex = u + [{"role": "assistant", "content": "hi"}]
            full = self._renderer.build_supervised_examples(ex)[0][0].to_ints()
            off = self._renderer.build_generation_prompt(u).length
            hdr = list(full[off : off + 2])
            if self._tokenizer.decode(hdr) == "<|message_model|><|content_text|>":
                self._answer_header = hdr
        except Exception:
            self._answer_header = []

    def _get_sampler(self, model_id: str) -> Any:
        if model_id in self._samplers:
            return self._samplers[model_id][0]
        self._ensure_sdk()
        require_free_tinker_model(BASE_MODEL)
        require_zero_cost(0.0, HARD_MAX_USD)
        uri = resolve_model_uri(model_id, self.repo_root)
        if uri is None:
            raw = self._svc.create_sampling_client(base_model=BASE_MODEL)
            sampler = raw.result() if hasattr(raw, "result") else raw
            self._samplers[model_id] = (sampler, None)
            return sampler
        tc_raw = self._svc.create_training_client_from_state(uri, base_model=BASE_MODEL)
        tc = tc_raw.result() if hasattr(tc_raw, "result") else tc_raw
        s_raw = tc.save_weights_and_get_sampling_client()
        sampler = s_raw.result() if hasattr(s_raw, "result") else s_raw
        self._samplers[model_id] = (sampler, tc)
        return sampler

    def choose_action_sync(self, match: hu.HeadsUpMatch) -> tuple[str, int | None, hu.ThoughtRecord]:
        t0 = time.time()
        obs = match.build_ai_observation()
        legal = obs["legal"]
        if self.mock:
            if legal["check"]:
                act, amt = "check", None
            elif legal["call"] is not None:
                act, amt = "call", None
            else:
                act, amt = "fold", None
            th = hu.ThoughtRecord(
                street=match.street,
                action=act,
                amount=amt,
                thinking=f"[mock] Pot is {match.pot}, legal={legal}. Choosing {act}.",
                raw_text=json.dumps({"action": act, "amount": amt}),
                reasked=False,
                latency_ms=int((time.time() - t0) * 1000),
                pot_before=match.pot,
                board=list(match.board),
            )
            return act, amt, th

        sampler = self._get_sampler(match.model_id)
        user_json = cs.serialize_observation(obs)
        msgs = [
            {"role": "system", "content": self._sys_prompt},
            {"role": "user", "content": user_json},
        ]

        def _sample(eff: float, max_tok: int, extra_msgs: list[dict[str, str]] | None = None, prefill: bool = False) -> tuple[str, str]:
            require_zero_cost(0.0, HARD_MAX_USD)
            prompt = self._renderer.build_generation_prompt(extra_msgs or msgs, effort=float(eff))
            if prefill and self._answer_header:
                prompt = self._sdk.ModelInput.from_ints(list(prompt.to_ints()) + list(self._answer_header))
            temp = 0.0 if prefill else self.temperature
            top_p = 1.0 if prefill else self.top_p
            params = self._sdk.SamplingParams(
                max_tokens=int(max_tok),
                temperature=float(temp),
                top_p=float(top_p),
                stop=self._stops,
            )
            fut = sampler.sample(prompt=prompt, num_samples=1, sampling_params=params)
            res = fut.result() if hasattr(fut, "result") else fut
            toks = list(getattr(res.sequences[0], "tokens", []) or [])
            if prefill and self._answer_header:
                txt = (
                    self._tokenizer.decode(toks)
                    .replace("<|end_message|>", "")
                    .replace("<|content_model_end_sampling|>", "")
                    .strip()
                )
                return "", txt
            parsed_msg, _ = self._renderer.parse_response(toks)
            th_out, txt_out = sft._extract_tinker_thinking_and_text(parsed_msg)
            if not th_out.strip() and toks:
                # Truncated <|content_thinking|> blocks don't close cleanly in parse_response;
                # decode raw tokens and strip control markers so the user still sees the thought process.
                raw_dec = self._tokenizer.decode(toks)
                for marker in (
                    "<|message_model|>",
                    "<|content_thinking|>",
                    "<|content_text|>",
                    "<|end_message|>",
                    "<|content_model_end_sampling|>",
                ):
                    raw_dec = raw_dec.replace(marker, "")
                th_out = raw_dec.strip()
            return th_out, txt_out

        reasked = False
        thinking, text = _sample(self.effort, self.max_tokens)
        try:
            pred = cs.parse_canonical_action(text, legal=legal, reasoning_content=thinking)
        except ValueError:
            reasked = True
            reask_msgs = msgs + [
                {
                    "role": "user",
                    "content": 'Do not think. Output ONLY the single legal JSON action object {"action":...,"amount":...} right now.',
                }
            ]
            _, rtext = _sample(0.0, 128, extra_msgs=reask_msgs, prefill=True)
            try:
                pred = cs.parse_canonical_action(rtext, legal=legal)
                text = rtext
            except ValueError:
                # Last-resort legal fallback so a live human match never crashes
                if legal["check"]:
                    pred = {"action": "check", "amount": None}
                elif legal["call"] is not None:
                    pred = {"action": "call", "amount": None}
                else:
                    pred = {"action": "fold", "amount": None}
                text = json.dumps(pred)

        act = pred["action"]
        amt = pred.get("amount")
        th = hu.ThoughtRecord(
            street=match.street,
            action=act,
            amount=amt,
            thinking=thinking.strip() or "(No thinking trace emitted — answered directly.)",
            raw_text=text.strip(),
            reasked=reasked,
            latency_ms=int((time.time() - t0) * 1000),
            pot_before=match.pot,
            board=list(match.board),
        )
        return act, amt, th


@dataclass
class Room:
    room_id: str
    player_token: str
    match: hu.HeadsUpMatch
    created_at: float = field(default_factory=time.time)
    ai_busy: bool = False
    ai_error: str | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    logged_hands: int = 0


class ArenaApp:
    """Multi-room Heads-Up Arena web application."""

    def __init__(
        self,
        *,
        passcode: str,
        agent: TinkerFreeAgent,
        log_dir: Path,
        default_model: str = "grpo_v5",
    ) -> None:
        self.passcode = passcode
        self.agent = agent
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.default_model = default_model
        self.rooms: dict[str, Room] = {}
        self.auth_tokens: set[str] = set()

    def _is_authed(self, req: web.Request) -> bool:
        tok = req.cookies.get("hu_auth") or req.headers.get("X-Arena-Auth")
        return bool(tok and tok in self.auth_tokens)

    def _persist_new_hands(self, room: Room) -> None:
        if len(room.match.history) <= room.logged_hands:
            return
        out = self.log_dir / f"room_{room.room_id}.jsonl"
        with out.open("a", encoding="utf-8") as fh:
            for rec in room.match.history[room.logged_hands :]:
                fh.write(json.dumps(rec.to_dict(), sort_keys=True) + "\n")
        room.logged_hands = len(room.match.history)

    async def _maybe_run_ai(self, room: Room) -> None:
        """Advance AI turns asynchronously whenever it's Seat 1's turn and not paused."""
        while True:
            async with room.lock:
                m = room.match
                if m.phase != "playing" or m.paused or m.to_act != 1:
                    room.ai_busy = False
                    self._persist_new_hands(room)
                    return
                room.ai_busy = True
                room.ai_error = None

            try:
                act, amt, thought = await asyncio.to_thread(self.agent.choose_action_sync, room.match)
            except Exception as exc:
                async with room.lock:
                    room.ai_busy = False
                    room.ai_error = f"AI error: {exc}"
                return

            async with room.lock:
                m = room.match
                if m.phase == "playing" and not m.paused and m.to_act == 1:
                    m.apply_action(1, act, amt, thought=thought)
                    self._persist_new_hands(room)
                if m.phase != "playing" or m.paused or m.to_act != 1:
                    room.ai_busy = False
                    return

    def _schedule_ai(self, room: Room) -> None:
        m = room.match
        if m.phase == "playing" and not m.paused and m.to_act == 1 and not room.ai_busy:
            room.ai_busy = True
            asyncio.create_task(self._maybe_run_ai(room))

    def _room_payload(self, room: Room, role: str) -> dict[str, Any]:
        state = room.match.to_client_state(role=role)
        state["room_id"] = room.room_id
        state["ai_busy"] = room.ai_busy
        state["ai_error"] = room.ai_error
        state["models"] = {k: v["label"] for k, v in MODEL_REGISTRY.items()}
        return state

    # --- HTTP handlers ---
    async def index(self, req: web.Request) -> web.Response:
        html = HTML_PATH.read_text(encoding="utf-8")
        return web.Response(
            text=html,
            content_type="text/html",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    async def api_auth(self, req: web.Request) -> web.Response:
        data = await req.json()
        code = str(data.get("passcode") or "").strip()
        if not secrets.compare_digest(code, self.passcode):
            return web.json_response({"ok": False, "error": "Invalid passcode"}, status=401)
        tok = secrets.token_urlsafe(24)
        self.auth_tokens.add(tok)
        resp = web.json_response({"ok": True})
        resp.set_cookie("hu_auth", tok, httponly=True, samesite="Lax", max_age=86400 * 7)
        return resp

    async def api_session_info(self, req: web.Request) -> web.Response:
        return web.json_response(
            {
                "authenticated": self._is_authed(req),
                "default_model": self.default_model,
                "models": {k: v["label"] for k, v in MODEL_REGISTRY.items()},
            }
        )

    async def api_list_rooms(self, req: web.Request) -> web.Response:
        if not self._is_authed(req):
            return web.json_response({"error": "Unauthorized"}, status=401)
        items = []
        for r in sorted(self.rooms.values(), key=lambda x: x.created_at, reverse=True):
            m = r.match
            items.append(
                {
                    "room_id": r.room_id,
                    "player_name": m.player_name,
                    "model_id": m.model_id,
                    "phase": m.phase,
                    "paused": m.paused,
                    "hand_number": m.hand_number,
                    "stacks": list(m.stacks),
                    "created_at": r.created_at,
                }
            )
        return web.json_response({"rooms": items})

    async def api_create_room(self, req: web.Request) -> web.Response:
        if not self._is_authed(req):
            return web.json_response({"error": "Unauthorized"}, status=401)
        data = await req.json()
        model_id = str(data.get("model_id") or self.default_model)
        if model_id not in MODEL_REGISTRY:
            return web.json_response({"error": f"Unknown model {model_id}"}, status=400)
        player_name = (str(data.get("player_name") or "Player").strip()[:24]) or "Player"
        room_id = secrets.token_hex(3).upper()
        player_token = secrets.token_urlsafe(16)
        match = hu.HeadsUpMatch(model_id=model_id, player_name=player_name)
        room = Room(room_id=room_id, player_token=player_token, match=match)
        self.rooms[room_id] = room
        self._schedule_ai(room)
        payload = self._room_payload(room, role="player")
        payload["player_token"] = player_token
        return web.json_response(payload)

    async def api_get_room(self, req: web.Request) -> web.Response:
        if not self._is_authed(req):
            return web.json_response({"error": "Unauthorized"}, status=401)
        room_id = req.match_info["room_id"].upper()
        room = self.rooms.get(room_id)
        if not room:
            return web.json_response({"error": "Room not found"}, status=404)
        ptok = req.query.get("token") or req.headers.get("X-Player-Token") or ""
        role = "player" if secrets.compare_digest(ptok, room.player_token) else "spectator"
        return web.json_response(self._room_payload(room, role=role))

    def _require_player(self, req: web.Request) -> tuple[Room | None, web.Response | None]:
        if not self._is_authed(req):
            return None, web.json_response({"error": "Unauthorized"}, status=401)
        room_id = req.match_info["room_id"].upper()
        room = self.rooms.get(room_id)
        if not room:
            return None, web.json_response({"error": "Room not found"}, status=404)
        ptok = req.query.get("token") or req.headers.get("X-Player-Token") or ""
        if not secrets.compare_digest(ptok, room.player_token):
            return None, web.json_response({"error": "Spectators are read-only"}, status=403)
        return room, None

    async def api_action(self, req: web.Request) -> web.Response:
        room, err = self._require_player(req)
        if err is not None:
            return err
        assert room is not None
        data = await req.json()
        act = str(data.get("action") or "")
        amt = data.get("amount")
        if amt is not None:
            amt = int(amt)
        async with room.lock:
            try:
                room.match.apply_action(0, act, amt)
            except ValueError as exc:
                return web.json_response({"error": str(exc)}, status=400)
            self._persist_new_hands(room)
            self._schedule_ai(room)
            return web.json_response(self._room_payload(room, role="player"))

    async def api_pause(self, req: web.Request) -> web.Response:
        room, err = self._require_player(req)
        if err is not None:
            return err
        assert room is not None
        data = await req.json() if req.can_read_body else {}
        paused_arg = data.get("paused") if isinstance(data, dict) else None
        async with room.lock:
            room.match.toggle_pause(paused_arg)
            if not room.match.paused:
                self._schedule_ai(room)
            return web.json_response(self._room_payload(room, role="player"))

    async def api_next_hand(self, req: web.Request) -> web.Response:
        room, err = self._require_player(req)
        if err is not None:
            return err
        assert room is not None
        async with room.lock:
            if room.match.phase != "hand_complete":
                return web.json_response({"error": f"Cannot deal next hand in phase {room.match.phase}"}, status=400)
            room.match.start_next_hand()
            self._schedule_ai(room)
            return web.json_response(self._room_payload(room, role="player"))

    async def api_restart(self, req: web.Request) -> web.Response:
        room, err = self._require_player(req)
        if err is not None:
            return err
        assert room is not None
        data = await req.json() if req.can_read_body else {}
        model_id = data.get("model_id") if isinstance(data, dict) else None
        if model_id and model_id not in MODEL_REGISTRY:
            return web.json_response({"error": f"Unknown model {model_id}"}, status=400)
        async with room.lock:
            room.match.restart(model_id=model_id)
            room.logged_hands = 0
            room.ai_error = None
            self._schedule_ai(room)
            return web.json_response(self._room_payload(room, role="player"))

    def make_web_app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/", self.index)
        app.router.add_get("/api/session", self.api_session_info)
        app.router.add_post("/api/auth", self.api_auth)
        app.router.add_get("/api/rooms", self.api_list_rooms)
        app.router.add_post("/api/rooms", self.api_create_room)
        app.router.add_get("/api/rooms/{room_id}", self.api_get_room)
        app.router.add_post("/api/rooms/{room_id}/action", self.api_action)
        app.router.add_post("/api/rooms/{room_id}/pause", self.api_pause)
        app.router.add_post("/api/rooms/{room_id}/next_hand", self.api_next_hand)
        app.router.add_post("/api/rooms/{room_id}/restart", self.api_restart)
        return app


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--passcode", default=None, help="Shared access passcode (random 8-char code if omitted)")
    p.add_argument("--default-model", default="grpo_v5", choices=list(MODEL_REGISTRY))
    p.add_argument("--effort", type=float, default=DEFAULT_EFFORT)
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument("--log-dir", type=Path, default=Path("runs/headsup-sessions"))
    p.add_argument("--mock", action="store_true", help="Offline mock AI for fast UI testing")
    args = p.parse_args(argv)

    repo_root = Path(__file__).resolve().parent.parent
    passcode = args.passcode or os.environ.get("HEADSUP_PASSCODE") or secrets.token_hex(4).upper()
    agent = TinkerFreeAgent(
        repo_root,
        effort=args.effort,
        max_tokens=args.max_tokens,
        mock=args.mock,
    )
    arena = ArenaApp(
        passcode=passcode,
        agent=agent,
        log_dir=args.log_dir,
        default_model=args.default_model,
    )
    print(f"[headsup] Listening on http://{args.host}:{args.port}", flush=True)
    print(f"[headsup] Passcode: {passcode}", flush=True)
    print(f"[headsup] Default model: {args.default_model} ({'MOCK' if args.mock else 'Tinker :free $0'})", flush=True)
    web.run_app(arena.make_web_app(), host=args.host, port=args.port, print=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
