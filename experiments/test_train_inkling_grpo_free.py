#!/usr/bin/env python3
# ABOUTME: Offline unit and Rust-referee regression tests for Stage 2C GRPO trainer.
# ABOUTME: Verifies reward shaping, GRPO/KL math, PFSP, Tinker SDK wiring, 05:30 cutoff, zero-cost guards, and resume.
"""Comprehensive offline tests for experiments/train_inkling_grpo_free.py.

All Tinker interactions are mocked via injectable ``service_factory`` and
``clock``; zero network or paid API calls are ever made. When the local Rust
``poker-lab`` binary is built, real loopback referee rollouts exercise all four
PFSP opponent modes (``varied``, ``switching``, ``adaptive``, ``self_play``).
"""

from __future__ import annotations

import io
import json
import random
import sys
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_inkling_grpo_free as grpo  # noqa: E402

OPEN = datetime(2026, 11, 28, 23, 30, 0)
MIDNIGHT = datetime(2026, 11, 29, 1, 15, 0)
CLOSE = datetime(2026, 11, 29, 5, 30, 0)
NOON = datetime(2026, 11, 28, 12, 0, 0)

SAMPLE_DECISION = grpo.Decision(
    text='<think>Pot odds favorable; check back.</think>\n{"action":"check","amount":null}',
    prompt=[11, 12],
    tokens=[13, 14],
    logprobs=[-0.1, -0.2],
    reference=[-0.3, -0.2],
    valid=True,
    cot="Pot odds favorable; check back.",
)


# ---------------------------------------------------------------------------
# High-level & low-level Tinker fakes (zero network calls)
# ---------------------------------------------------------------------------


class HighLevelBackend:
    """Lightweight backend fake recording trainer lifecycle and checkpoints."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.loaded: list[tuple[str | None, str | None]] = []
        self.batches: list[list[dict[str, Any]]] = []
        self.saves: list[int] = []
        self.deleted: list[str] = []
        self.snapshot_requests: list[str | None] = []

    def open(
        self,
        path: str | None,
        guard: Any,
        *,
        anchor_path: str | None = None,
    ) -> None:
        guard()
        self.loaded.append((path, anchor_path))

    def policy(self, guard: Any) -> Any:
        guard()
        return ("learner_policy", len(self.saves))

    def snapshot_policy(self, snapshot_path: str | None, guard: Any) -> Any:
        guard()
        self.snapshot_requests.append(snapshot_path)
        return ("snapshot_policy", snapshot_path)

    def backward(self, payloads: list[dict[str, Any]]) -> None:
        self.batches.append(list(payloads))

    def step(self, lr: float | None = None) -> None:
        self.calls.append(f"step:{lr}")

    def save(self, step: int) -> str:
        self.saves.append(step)
        return f"tinker://external/grpo-{step:06d}"

    def delete(self, path: str) -> None:
        self.deleted.append(path)

    def close(self) -> None:
        self.calls.append("close")


class _FakeFuture:
    def __init__(self, value: Any) -> None:
        self._value = value

    def result(self) -> Any:
        return self._value


@dataclass
class _FakeTensorData:
    data: list[Any]
    dtype: str
    shape: list[int]


@dataclass
class _FakeDatum:
    model_input: Any
    loss_fn_inputs: dict[str, _FakeTensorData]


class _FakeSDK:
    TensorData = _FakeTensorData
    Datum = _FakeDatum

    class ModelInput:
        def __init__(self, tokens: list[int]) -> None:
            self.tokens = list(tokens)
            self.length = len(tokens)

        @classmethod
        def from_ints(cls, tokens: list[int]) -> "_FakeSDK.ModelInput":
            return cls(tokens)

        def to_ints(self) -> list[int]:
            return list(self.tokens)

    @dataclass
    class SamplingParams:
        max_tokens: int
        temperature: float
        seed: int
        stop: list[int]

    @dataclass
    class AdamParams:
        learning_rate: float
        beta1: float = 0.9
        beta2: float = 0.95
        eps: float = 1e-8


class _FakeTokenizer:
    SPECIAL = {
        900: "<|message_model|>",
        901: "<|content_text|>",
        902: "<|end_message|>",
    }

    def encode(self, text: str) -> list[int]:
        return [ord(ch) for ch in text]

    def decode(self, tokens: list[int]) -> str:
        out: list[str] = []
        for tok in tokens:
            if tok in self.SPECIAL:
                out.append(self.SPECIAL[tok])
            else:
                out.append(chr(tok))
        return "".join(out)


class _FakeRenderer:
    def __init__(self, tokenizer: _FakeTokenizer) -> None:
        self.tokenizer = tokenizer

    def build_generation_prompt(self, messages: list[dict[str, str]]) -> _FakeSDK.ModelInput:
        joined = "\n".join(f"{m['role']}:{m['content']}" for m in messages)
        return _FakeSDK.ModelInput.from_ints(self.tokenizer.encode(joined))

    def build_supervised_examples(
        self, messages: list[dict[str, str]]
    ) -> tuple[list[_FakeSDK.ModelInput], list[float]]:
        prompt_ids = self.build_generation_prompt(messages[:-1]).to_ints()
        answer_ids = self.tokenizer.encode(messages[-1]["content"])
        full = prompt_ids + [900, 901] + answer_ids + [902]
        return ([_FakeSDK.ModelInput.from_ints(full)], [1.0])

    def get_stop_sequences(self) -> list[int]:
        return [902]


class _FakeSamplingClient:
    def __init__(
        self,
        tag: str,
        reply_text: str = '<think>Check safely.</think>\n{"action":"check","amount":null}',
        stop_reason: str = "stop",
    ) -> None:
        self.tag = tag
        self.reply_text = reply_text
        self.stop_reason = stop_reason
        self.sample_calls: list[Any] = []
        self.logprob_calls: list[list[int]] = []

    def sample(self, *, prompt: Any, num_samples: int, sampling_params: Any) -> _FakeFuture:
        self.sample_calls.append((prompt.to_ints(), num_samples, sampling_params))
        toks = [ord(c) for c in self.reply_text] + [902]
        lps = [-0.15 for _ in toks]
        seq = SimpleNamespace(tokens=toks, logprobs=lps, stop_reason=self.stop_reason)
        return _FakeFuture(SimpleNamespace(sequences=[seq]))

    def compute_logprobs(self, model_input: Any) -> _FakeFuture:
        ids = model_input.to_ints()
        self.logprob_calls.append(ids)
        return _FakeFuture([-0.25 for _ in ids])


class _FakeTrainingClient:
    def __init__(self, model: str, rank: int, loaded_from: str | None = None) -> None:
        self.model = model
        self.rank = rank
        self.loaded_from = loaded_from
        self.fb_calls: list[tuple[list[_FakeDatum], str]] = []
        self.optim_calls: list[Any] = []
        self.saved_external: list[str] = []
        self.sampler = _FakeSamplingClient("learner")
        self.sampler_snapshots = 0

    def get_info(self) -> Any:
        return SimpleNamespace(
            model_data=SimpleNamespace(model_name=self.model),
            lora_rank=self.rank,
        )

    def get_tokenizer(self) -> Any:
        # Faithful to tinker 0.39.2 on thinkingmachines/* models.
        raise RuntimeError("Thinking Machines models do not support get_tokenizer.")

    def save_weights_and_get_sampling_client(self) -> _FakeFuture:
        self.sampler_snapshots += 1
        return _FakeFuture(self.sampler)

    def forward_backward(self, batch: list[_FakeDatum], loss_fn: str) -> _FakeFuture:
        self.fb_calls.append((list(batch), loss_fn))
        return _FakeFuture(None)

    def optim_step(self, params: Any) -> _FakeFuture:
        self.optim_calls.append(params)
        return _FakeFuture(None)

    def save_weights_external(self, name: str) -> _FakeFuture:
        uri = f"tinker://run/external_weights/{name}"
        self.saved_external.append(uri)
        return _FakeFuture(SimpleNamespace(path=uri))


class _FakeTinkerService:
    def __init__(self, override_rank: int | None = None) -> None:
        self.override_rank = override_rank
        self.training_clients: list[_FakeTrainingClient] = []
        self.sampling_specs: list[dict[str, Any]] = []
        self.deleted_paths: list[str] = []
        self.closed = False

    def create_lora_training_client(self, *, base_model: str, rank: int) -> _FakeFuture:
        tc = _FakeTrainingClient(base_model, self.override_rank or rank, None)
        self.training_clients.append(tc)
        return _FakeFuture(tc)

    def create_training_client_from_state(
        self, path: str, *, base_model: str
    ) -> _FakeFuture:
        tc = _FakeTrainingClient(base_model, self.override_rank or 16, path)
        self.training_clients.append(tc)
        return _FakeFuture(tc)

    def create_sampling_client(self, **kwargs: Any) -> _FakeFuture:
        if "/external_weights/" in str(kwargs.get("model_path", "")):
            raise ValueError("external weights are not sampler checkpoints")
        self.sampling_specs.append(dict(kwargs))
        tag = kwargs.get("model_path") or kwargs.get("base_model") or "unknown"
        return _FakeFuture(_FakeSamplingClient(str(tag)))

    def create_rest_client(self) -> Any:
        outer = self

        class _Rest:
            def delete_checkpoint_from_tinker_path(self, path: str) -> _FakeFuture:
                outer.deleted_paths.append(path)
                return _FakeFuture(None)

        return _Rest()

    def close(self, status: str, detail: str | None = None) -> _FakeFuture:
        # Mirrors tinker 0.39.2 ``ServiceClient.close(status, detail=None)``.
        assert status in ("success", "errored", "interrupted")
        self.closed = True
        return _FakeFuture(None)


# ---------------------------------------------------------------------------
# Test Suite
# ---------------------------------------------------------------------------


SDK_SIGNATURE_CHECK = r"""
import inspect, json, sys, tinker
from tinker import types as t
from tinker.lib.public_interfaces import rest_client as r
bad = []
def bind(fn, *a, **k):
    try: inspect.signature(fn).bind(*a, **k)
    except TypeError as e: bad.append(f"{fn.__qualname__}: {e}")
S, T, C = tinker.ServiceClient, tinker.TrainingClient, tinker.SamplingClient
bind(S.create_lora_training_client, None, base_model="m", rank=16)
bind(S.create_training_client_from_state, None, "p", base_model="m")
bind(S.create_sampling_client, None, model_path="p")
bind(S.create_sampling_client, None, base_model="m")
bind(S.close, None, "success")
bind(T.load_state, None, "p")
bind(T.forward_backward, None, [], "importance_sampling")
bind(T.optim_step, None, t.AdamParams(learning_rate=1e-5, beta1=0.9, beta2=0.95, eps=1e-8))
bind(T.save_weights_external, None, "grpo-000001")
bind(T.save_weights_and_get_sampling_client, None)
bind(C.sample, None, prompt=1, num_samples=1, sampling_params=t.SamplingParams(max_tokens=1, temperature=1.0, seed=1, stop=[1]))
bind(C.compute_logprobs, None, 1)
bind(r.RestClient.delete_checkpoint_from_tinker_path, None, "tinker://x")
assert "loss_fn" in inspect.signature(T.forward_backward).parameters
assert {"path"} <= set(t.SaveWeightsExternalResponse.model_fields)
assert "model_name" in t.GetInfoResponse.model_fields["model_data"].annotation.model_fields
assert "lora_rank" in t.GetInfoResponse.model_fields
assert "importance_sampling" in t.LossFnType.__args__
t.Datum(model_input=t.ModelInput.from_ints([1, 2]), loss_fn_inputs={
    "target_tokens": t.TensorData(data=[1, 2], dtype="int64", shape=[2]),
    "logprobs": t.TensorData(data=[0.1, 0.2], dtype="float32", shape=[2])})
print(json.dumps({"version": tinker.__version__, "bad": bad}))
"""
REAL_TINKER_PYTHON = Path("/Users/ananyasingh/poker/runs/inkling-training-env/bin/python")


class RealSdkSignatureTests(unittest.TestCase):
    @unittest.skipUnless(REAL_TINKER_PYTHON.is_file(), "inkling training venv not present")
    def test_calls_bind_against_installed_tinker_sdk(self) -> None:
        # Offline: only inspects signatures/pydantic types; never opens a client.
        out = subprocess.run(
            [str(REAL_TINKER_PYTHON), "-I", "-c", SDK_SIGNATURE_CHECK],
            capture_output=True, text=True, check=True,
        ).stdout
        report = json.loads(out.strip().splitlines()[-1])
        self.assertEqual(report["bad"], [])

    @unittest.skipUnless(REAL_TINKER_PYTHON.is_file(), "inkling training venv not present")
    def test_real_tml_tokenizer_renderer_header_and_stops(self) -> None:
        code = (
            "import json, tinker\n"
            "from tinker_cookbook import renderers, tokenizer_utils\n"
            f"m={grpo.BASE_MODEL!r}\n"
            "tok=tokenizer_utils.get_tokenizer(m); r=renderers.get_renderer('tml_v0',tok)\n"
            "u=[{'role':'user','content':'hello'}]\n"
            "full=r.build_supervised_examples(u+[{'role':'assistant','content':'hello'}])[0][0].to_ints()\n"
            "off=r.build_generation_prompt(u).length\n"
            "h=full[off:off+2]\n"
            "end=next(t for t in reversed(full) if tok.decode([t])=='<|end_message|>')\n"
            "stops=list(dict.fromkeys([end,*r.get_stop_sequences()]))\n"
            "tinker.types.SamplingParams(max_tokens=1,stop=stops)\n"
            "print(json.dumps([tok.decode(h),stops]))\n"
        )
        out = subprocess.run(
            [str(REAL_TINKER_PYTHON), "-I", "-c", code],
            capture_output=True, text=True, check=True,
        ).stdout
        header, stops = json.loads(out.strip().splitlines()[-1])
        self.assertEqual(header, "<|message_model|><|content_text|>")
        self.assertEqual(stops, [200010, 200006])


class TrainerTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.backend = HighLevelBackend()
        self.now = OPEN
        self.rollout_calls: list[tuple[str, int, Any, int]] = []

    def rollout(
        self,
        policy: Any,
        opponent: str,
        deal: int,
        hands: int,
        rng: random.Random,
        guard: Any,
        *,
        opponent_policy: Any = None,
        seats: int = 2,
    ) -> list[grpo.Hand]:
        guard()
        self.rollout_calls.append((opponent, deal, opponent_policy, seats))
        return [
            grpo.Hand(
                decisions=[SAMPLE_DECISION],
                adjusted_bb=rng.choice([-4.0, 6.0]),
                river_regret=rng.choice([0.0, 1.5]),
                turn_regret=rng.choice([0.0, 0.5]),
                invalid=0,
                seats=seats,
            )
            for _ in range(hands)
        ]

    def run_trainer(self, **overrides: Any) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "iterations": 2,
            "group_size": 3,
            "hands": 2,
            "seed": 2_600_001,
            "service_factory": lambda _: self.backend,
            "rollout_runner": self.rollout,
            "clock": lambda: self.now,
        }
        kwargs.update(overrides)
        return grpo.run_training(self.directory, **kwargs)

    def test_reward_shaping_and_validation(self) -> None:
        # Non-double-counted reward: when regret > 0, uses pure negative regret
        # minus invalid penalty (never subtracting regret on top of adjusted_bb).
        # 2-seat default penalty = 201bb; -(1 + 2) - 201*1 = -204
        self.assertEqual(grpo.Hand([], 9.0, 1.0, 2.0, 1, seats=2).reward(), -204.0)
        # 6-seat default penalty = 601bb; -(2 + 3) - 601*1 = -606
        self.assertEqual(grpo.Hand([], 10.0, 2.0, 3.0, 1, seats=6).reward(), -606.0)
        # Ungraded hand uses adjusted_bb directly.
        self.assertEqual(grpo.Hand([], 9.0, 0.0, 0.0, 0, seats=2).reward(), 9.0)
        # Early-street counterfactual EV adds back late-street regret (zero double-counting).
        self.assertEqual(grpo.Hand([], -5.0, 15.0, 0.0, 0).early_street_ev_bb(), 10.0)
        # Large missed value bet (125bb river regret) dominates small 3bb bluff regret
        big_mistake = grpo.Hand([], 0.0, 125.0, 0.0, 0).reward()
        small_mistake = grpo.Hand([], 0.0, 3.0, 0.0, 0).reward()
        self.assertLess(big_mistake, small_mistake - 120.0)

        # Multi-street credit assignment: river blunder / invalid river reply must NOT
        # poison preflop decision advantage in the same hand.
        pre_a = grpo.Decision("ok", [1, 2], [3], [-0.1], [-0.1], valid=True, street="preflop")
        riv_a = grpo.Decision("bad", [1, 2], [4], [-0.1], [-0.1], valid=False, street="river")
        pre_b = grpo.Decision("ok", [1, 2], [3], [-0.1], [-0.1], valid=True, street="preflop")
        riv_b = grpo.Decision("ok", [1, 2], [5], [-0.1], [-0.1], valid=True, street="river", regret_bb=0.0)
        peer_a = grpo.Hand([pre_a, riv_a], adjusted_bb=-10.0, river_regret=20.0, invalid=1)
        peer_b = grpo.Hand([pre_b, riv_b], adjusted_bb=4.0, river_regret=0.0, invalid=0)
        payloads, _ = grpo.group_decision_datums([peer_a, peer_b], kl=0.0)
        # peer_a's preflop EV (+10bb) > peer_b's preflop EV (+4bb) => pre_a gets +1.0 adv!
        self.assertGreater(payloads[0]["advantages"][-1], 0.0)
        # peer_a's invalid river decision still gets -1.0 in isolation.
        self.assertEqual(payloads[1]["advantages"][-1], -1.0)

        for bad in (
            grpo.Hand([], float("nan")),
            grpo.Hand([], float("inf")),
            grpo.Hand([], 5.0, -0.1, 0.0),
            grpo.Hand([], 5.0, 0.0, -0.1),
            grpo.Hand([], 5.0, 0.0, 0.0, -1),
        ):
            with self.assertRaises(ValueError):
                bad.reward()

    def test_grpo_advantages_and_kl_datum(self) -> None:
        self.assertEqual(grpo.advantages([4.0, 4.0, 4.0]), [0.0, 0.0, 0.0])
        advs = grpo.advantages([-125.0, -3.0, 2.0, 6.0])
        self.assertAlmostEqual(sum(advs), 0.0)
        self.assertAlmostEqual(sum(x * x for x in advs) / len(advs), 1.0)
        # 125bb error gets strongly negative advantage compared to 3bb error
        self.assertLess(advs[0], -1.5)
        self.assertGreater(advs[1], 0.0)

        payload = grpo.datum(SAMPLE_DECISION, 1.0, 0.5)
        self.assertEqual(payload["tokens"], [11, 12, 13])
        self.assertEqual(payload["target_tokens"], [12, 13, 14])
        self.assertEqual(payload["logprobs"], [0.0, -0.1, -0.2])
        # old - ref = [0.2, 0.0] -> 1.0 - 0.5 * [0.2, 0.0] = [0.9, 1.0]
        self.assertAlmostEqual(payload["advantages"][0], 0.0)
        self.assertAlmostEqual(payload["advantages"][1], 0.9)
        self.assertAlmostEqual(payload["advantages"][2], 1.0)

        # All-fail zero-variance group still penalizes invalid decisions
        bad_dec = grpo.Decision("garbage", [11, 12], [13], [-0.2], [-0.2], valid=False)
        bad_payload = grpo.datum(bad_dec, 0.0, 0.02)
        self.assertLess(bad_payload["advantages"][-1], -0.99)

        for malformed in (
            grpo.Decision("", [1], [2], [], []),
            grpo.Decision("", [], [2], [-0.1], [-0.1]),
            grpo.Decision("", [1], [2], [0.1], [-0.1]),
            grpo.Decision("", [1], [2], [float("nan")], [-0.1]),
        ):
            with self.assertRaises(ValueError):
                grpo.datum(malformed, 1.0, 0.02)

    def test_policy_v1_prompt_and_strict_cot_action_parser(self) -> None:
        view = {
            "protocol": 2,
            "seat": 0,
            "button": 1,
            "street": "River",
            "hole": ["Ah", "Kd"],
            "board": ["Qh", "Jh", "Tc", "2c", "5d"],
            "pot": 40,
            "players": [
                {"seat": 0, "stack": 160, "committed": 40, "street_committed": 0, "folded": False},
                {"seat": 1, "stack": 160, "committed": 40, "street_committed": 20, "folded": False},
            ],
            "history": [],
            "legal": {
                "fold": True,
                "check": False,
                "call": 20,
                "min_raise_to": 40,
                "max_raise_to": 160,
                "short_all_in_to": None,
            },
            "decision_aids": {
                "made_hand": "straight",
                "pricing_and_stacks": {"call_price_bb": 10.0},
            },
            "hud_stats": [
                {"session_total": {"stats": {"dealt": 8}}, "recent_20": {"stats": {"dealt": 8}}},
                {
                    "session_total": {"stats": {"dealt": 8}, "fold_to_river_bet_rate": 0.1},
                    "recent_20": {"stats": {"dealt": 8}, "fold_to_river_bet_rate": 0.0},
                },
            ],
            "private_notebook": "Opponent profiles supplied by the experimenter: Seat 1 station",
        }
        rendered = json.loads(grpo.render_policy_v1_prompt(view))
        self.assertEqual(rendered["schema"], "policy.v1")
        self.assertEqual(rendered["game_state"]["street"], "river")
        self.assertEqual(rendered["facts"]["hand_category"], "straight")
        self.assertAlmostEqual(rendered["facts"]["pot_odds"], 20 / 60, places=4)
        self.assertIn("seat_1", rendered["hud"])
        self.assertNotIn("seat_0", rendered["hud"])
        self.assertEqual(rendered["hud"]["seat_1"]["window"], 20)
        self.assertIn("recent_20", rendered["hud"]["seat_1"])
        # Oracle cheat-sheet text must never leak into prompts
        self.assertNotIn("observations", rendered)

        legal = {
            "check": False,
            "fold": True,
            "call": 2,
            "short_all_in_to": 3,
            "min_raise_to": 6,
            "max_raise_to": 20,
        }
        for rejected in (
            "",
            "{}",
            '{"action":"check","amount":null}',
            '{"action":"call","amount":2}',
            '{"action":"fold","amount":null,"extra":1}',
            '{"action":"fold","amount":null} trailing',
            '{"action":"call","action":"fold","amount":null}',
            '{"action":"raise_to","amount":true}',
            '{"action":"raise_to","amount":4}',
            '{"action":"raise_to","amount":21}',
            '<think>unclosed\n{"action":"fold","amount":null}',
            'stray</think>\n{"action":"fold","amount":null}',
            '<think>a</think><think>b</think>\n{"action":"fold","amount":null}',
            '```json\n{"action":"fold","amount":null}\n```',
        ):
            self.assertIsNone(grpo.action(rejected, legal), msg=rejected)

        cot, shove = grpo.parse_cot_and_action(
            '<think>Short stack jam with nut blocker.</think>\n{"action":"raise_to","amount":3}',
            legal,
        )
        self.assertEqual(cot, "Short stack jam with nut blocker.")
        self.assertEqual(shove, {"action": "raise_to", "amount": 3})
        self.assertEqual(
            grpo.action('Pot odds good.\n{"action":"call","amount":null}', legal),
            {"action": "call", "amount": None},
        )

    def test_pfsp_opponent_and_snapshot_sampling(self) -> None:
        stats = {
            "varied": [0, 200],
            "switching": [50, 200],
            "adaptive": [100, 200],
            "self_play": [200, 200],
        }
        rng = random.Random(12)
        draws = [grpo.pfsp(stats, rng) for _ in range(6000)]
        self.assertEqual(set(draws), set(grpo.POOL))
        self.assertGreater(draws.count("varied"), draws.count("self_play") * 8)
        self.assertGreater(draws.count("switching"), draws.count("adaptive"))

        snap_stats = {"anchor": [180, 200], "tinker://snap1": [10, 200]}
        snap_draws = [
            grpo.pfsp(snap_stats, rng, ["anchor", "tinker://snap1"]) for _ in range(1000)
        ]
        self.assertGreater(snap_draws.count("tinker://snap1"), snap_draws.count("anchor") * 5)

    def test_safety_guards_fence_before_service(self) -> None:
        for bad_kwargs in (
            {"base_model": "other:free"},
            {"base_model": "thinkingmachines/Inkling-2-Mini"},
            {"base_model": grpo.BASE_MODEL + " "},
            {"estimated_usd": 0.000101},
            {"estimated_usd": float("nan")},
            {"estimated_usd": -0.01},
            {"clock": lambda: CLOSE},
            {"clock": lambda: NOON},
            {"seed": 42},          # sealed 41..80
            {"seed": 901},         # sealed smoke seed
            {"seed": 1_140_010},   # sealed overnight seed
            {"seats": 1},
            {"seats": 7},
            {"max_external_checkpoints": 0},
        ):
            with self.assertRaises((RuntimeError, ValueError), msg=str(bad_kwargs)):
                self.run_trainer(
                    service_factory=lambda _: self.fail("service opened past guard"),
                    **bad_kwargs,
                )

        # CLI refuses sealed seed or outside-window start with exit code 2 and no traceback
        for cli_args, fake_clock in (
            (["--run-dir", str(self.directory / "cli1"), "--iterations", "1", "--seed", "42"], OPEN),
            (["--run-dir", str(self.directory / "cli2"), "--iterations", "1"], NOON),
        ):
            out_buf, err_buf = io.StringIO(), io.StringIO()
            fake_dt = SimpleNamespace(now=lambda _t=fake_clock: _t)
            orig_dt = grpo.datetime
            grpo.datetime = fake_dt  # type: ignore[assignment]
            try:
                with redirect_stdout(out_buf), redirect_stderr(err_buf):
                    rc = grpo.main(cli_args)
                self.assertEqual(rc, 2)
                self.assertIn("REFUSED", err_buf.getvalue())
                if fake_clock == NOON:
                    # Proves the injected clock (not the real wall clock) drove the refusal.
                    self.assertIn("Training-window guard", err_buf.getvalue())
                    self.assertIn("Current local time is 2026-11-28 12:00:00", err_buf.getvalue())
            finally:
                grpo.datetime = orig_dt

    def test_night_two_resume_never_samples_external_weights_paths(self) -> None:
        svc = _FakeTinkerService()
        backend = grpo.TinkerBackend(
            grpo.BASE_MODEL, service=svc, sdk=_FakeSDK,
            renderer_factory=lambda _n, tok: _FakeRenderer(tok),
            tokenizer_factory=lambda _m: _FakeTokenizer(),
        )
        guard = lambda: None
        backend.open(
            "tinker://r/external_weights/grpo-000001", guard,
            anchor_path="tinker://r/external_weights/final",
        )
        backend.snapshot_policy("tinker://r/external_weights/grpo-000001", guard)
        self.assertEqual(svc.sampling_specs, [])
        self.assertEqual(
            [tc.loaded_from for tc in svc.training_clients],
            ["tinker://r/external_weights/grpo-000001", "tinker://r/external_weights/final",
             "tinker://r/external_weights/grpo-000001"],
        )

    def test_tinker_backend_sdk_wiring_and_sft_kl_anchor(self) -> None:
        # 1. Starting from a Stage 2A/2B CoT SFT checkpoint (multi-line checkpoints.jsonl)
        sft_dir = self.directory / "sft_2b"
        sft_dir.mkdir()
        (sft_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "trainer": "train_inkling_cot_free",
                    "base_model": grpo.BASE_MODEL,
                    "lora_rank": 16,
                }
            )
        )
        (sft_dir / "checkpoints.jsonl").write_text(
            json.dumps({"step": 10, "model": grpo.BASE_MODEL, "state_path": "tinker://sft/resume"})
            + "\n"
            + json.dumps({"step": 40, "model": grpo.BASE_MODEL, "state_path": "tinker://sft/final"})
            + "\n"
        )

        fake_service = _FakeTinkerService()

        def factory(model: str) -> grpo.TinkerBackend:
            return grpo.TinkerBackend(
                model,
                service=fake_service,
                sdk=_FakeSDK,
                renderer_factory=lambda _name, tok: _FakeRenderer(tok),
                tokenizer_factory=lambda _m: _FakeTokenizer(),
            )

        def sdk_rollout(
            policy: Any,
            opponent: str,
            deal: int,
            hands: int,
            rng: random.Random,
            guard: Any,
            *,
            opponent_policy: Any = None,
            seats: int = 2,
        ) -> list[grpo.Hand]:
            dec = policy('{"schema":"policy.v1"}', rng.randrange(1000), True)
            if opponent == "self_play" and opponent_policy is not None:
                opp_dec = opponent_policy('{"schema":"policy.v1"}', 7, False)
                self.assertEqual(opp_dec.reference, [])
            return [
                grpo.Hand([dec], adjusted_bb=float(rng.choice([-2.0, 5.0])), seats=seats)
                for _ in range(hands)
            ]

        res = self.run_trainer(
            iterations=1,
            sft_run=sft_dir,
            service_factory=factory,
            rollout_runner=sdk_rollout,
        )
        self.assertEqual(res["stopped"], "complete")
        tc = fake_service.training_clients[0]
        self.assertEqual(tc.loaded_from, "tinker://sft/final")
        # KL reference MUST anchor to the SFT parent checkpoint, NOT raw base model!
        # (SDK 0.39.2: anchor is a snapshot of the loaded client, not an external path.)
        self.assertEqual(fake_service.sampling_specs, [])
        self.assertGreaterEqual(tc.sampler_snapshots, 1)
        batch, loss_fn = tc.fb_calls[0]
        self.assertEqual(loss_fn, "importance_sampling")
        self.assertTrue(all(isinstance(d, _FakeDatum) for d in batch))
        self.assertEqual(
            set(batch[0].loss_fn_inputs.keys()),
            {"target_tokens", "logprobs", "advantages"},
        )
        self.assertEqual(batch[0].loss_fn_inputs["target_tokens"].dtype, "int64")
        self.assertEqual(batch[0].loss_fn_inputs["advantages"].dtype, "float32")
        self.assertTrue(fake_service.closed)

        # Reject shortcut-poisoned Session 001 Step 140 checkpoint
        (sft_dir / "checkpoints.jsonl").write_text(
            json.dumps(
                {
                    "model": grpo.BASE_MODEL,
                    "state_path": "tinker://e70a1d2c-1234/weights/000140",
                }
            )
        )
        with self.assertRaisesRegex(ValueError, "Step 140"):
            grpo.parent_checkpoint(sft_dir)

        # Reject mismatched LoRA rank from server get_info()
        bad_rank_service = _FakeTinkerService(override_rank=32)
        with self.assertRaisesRegex(RuntimeError, "rank"):
            grpo.run_training(
                self.directory / "bad_rank",
                iterations=1,
                service_factory=lambda m: grpo.TinkerBackend(
                    m,
                    service=bad_rank_service,
                    sdk=_FakeSDK,
                    renderer_factory=lambda _n, tok: _FakeRenderer(tok),
                    tokenizer_factory=lambda _m: _FakeTokenizer(),
                ),
                rollout_runner=sdk_rollout,
                clock=lambda: OPEN,
            )

    def test_rolling_external_checkpoint_cap_and_self_play_snapshots(self) -> None:
        summary = self.run_trainer(
            iterations=5,
            group_size=2,
            hands=2,
            seed=2_600_099,
            max_external_checkpoints=2,
        )
        self.assertEqual(summary["step"], 5)
        self.assertEqual(self.backend.saves, [1, 2, 3, 4, 5])
        # With cap=2, checkpoints 1, 2, 3 are retired & deleted; only 4 and 5 remain
        self.assertEqual(
            self.backend.deleted,
            [
                "tinker://external/grpo-000001",
                "tinker://external/grpo-000002",
                "tinker://external/grpo-000003",
            ],
        )
        ledger = [
            json.loads(line)
            for line in (self.directory / "checkpoints.jsonl").read_text().splitlines()
            if line.strip()
        ]
        self.assertEqual(len(ledger), 2)
        self.assertEqual(ledger[-1]["name"], "final")
        self.assertTrue(all(row["external"] for row in ledger))

        # Idempotent re-run when already complete
        again = self.run_trainer(
            iterations=5,
            group_size=2,
            hands=2,
            seed=2_600_099,
            max_external_checkpoints=2,
            service_factory=lambda _: self.fail("should not open service when complete"),
        )
        self.assertEqual(again["stopped"], "already_complete")

        # Recipe change on resume is refused
        with self.assertRaisesRegex(ValueError, "recipe"):
            self.run_trainer(iterations=6, seed=2_600_100)

        # Verify self-play passes frozen historical snapshot policy and crash-safe retire flushes
        state_path = self.directory / "grpo-checkpoint.json"
        saved_state = json.loads(state_path.read_text())
        saved_state["retire"] = ["tinker://external/orphan-crash-ckpt"]
        saved_state["pool"] = {
            "varied": [100, 100],
            "switching": [100, 100],
            "adaptive": [100, 100],
            "self_play": [0, 100],
        }
        state_path.write_text(json.dumps(saved_state))
        resumed = self.run_trainer(
            iterations=6,
            group_size=2,
            hands=2,
            seed=2_600_099,
            max_external_checkpoints=2,
        )
        self.assertEqual(resumed["step"], 6)
        self.assertIn("tinker://external/orphan-crash-ckpt", self.backend.deleted)
        self.assertTrue(
            any(
                opp == "self_play" and isinstance(opp_pol, tuple) and opp_pol[0] == "snapshot_policy"
                for opp, _deal, opp_pol, _s in self.rollout_calls
            )
        )

    def test_0530_cutoff_clean_exit_and_resume(self) -> None:
        def cutoff_on_fourth_rollout(*args: Any, **kwargs: Any) -> list[grpo.Hand]:
            tr = self.rollout(*args, **kwargs)
            if len(self.rollout_calls) == 4:
                self.now = CLOSE
            return tr

        first = self.run_trainer(rollout_runner=cutoff_on_fourth_rollout)
        self.assertEqual(
            first,
            {
                "exit_code": 0,
                "stopped": "outside_training_window",
                "step": 1,
                "steps_run": 1,
            },
        )
        self.assertEqual(len(self.backend.batches), 1)
        interrupted_pair = self.rollout_calls[-1][:2]

        metrics_rows = [
            json.loads(line)
            for line in (self.directory / "metrics.jsonl").read_text().splitlines()
        ]
        self.assertEqual(metrics_rows[-1]["event"], "window_closed")
        self.assertEqual(metrics_rows[-1]["next_step"], 1)

        # Next night at 23:30: resumes from external checkpoint 1 while keeping base KL anchor (None)
        self.now = MIDNIGHT
        second = self.run_trainer()
        self.assertEqual(second["stopped"], "complete")
        self.assertEqual(second["step"], 2)
        self.assertEqual(second["steps_run"], 1)
        self.assertEqual(
            self.backend.loaded,
            [(None, None), ("tinker://external/grpo-000001", None)],
        )
        self.assertEqual(self.rollout_calls[4][:2], interrupted_pair)

        state = json.loads((self.directory / "grpo-checkpoint.json").read_text())
        self.assertEqual(sum(v[1] for v in state["pool"].values()), 12)

    def test_cutoff_after_gradient_discards_unapplied_step(self) -> None:
        self.backend.backward = lambda _payloads: setattr(self, "now", CLOSE)  # type: ignore[method-assign]
        summary = self.run_trainer()
        self.assertEqual(summary["exit_code"], 0)
        self.assertEqual(summary["stopped"], "outside_training_window")
        self.assertEqual(summary["step"], 0)
        self.assertEqual(self.backend.saves, [])
        self.assertEqual(self.backend.calls, ["close"])

    @unittest.skipUnless(grpo.BINARY.is_file(), "build poker-lab to exercise the real referee")
    def test_real_rust_rollout_all_four_opponent_modes(self) -> None:
        seen_streets: set[str] = set()

        def passive_cot_policy(prompt_json: str, _seed: int, is_hero: bool) -> grpo.Decision:
            payload = json.loads(prompt_json)
            # Canonical Rust PlayerView + decision_aids + hud_stats (recent_20) contract!
            self.assertIn("decision_aids", payload)
            self.assertIn("pricing_and_stacks", payload["decision_aids"])
            self.assertIn("hud_stats", payload)
            if payload["hud_stats"]:
                self.assertIn("recent_20", payload["hud_stats"][0])
            if is_hero:
                seen_streets.add(str(payload["street"]).lower())
            legal = payload["legal"]
            act_name = "check" if legal["check"] else "call"
            reply = f'<think>Play {act_name} using HUD.</think>\n{{"action":"{act_name}","amount":null}}'
            return grpo.Decision(reply, [1, 2], [3, 4], [-0.1, -0.1], [-0.1, -0.1])

        for idx, mode in enumerate(grpo.POOL):
            hands = grpo.rust_rollout(
                passive_cot_policy,
                mode,
                2_610_000 + idx,
                2,
                random.Random(idx),
                lambda: None,
                seats=2,
            )
            self.assertEqual(len(hands), 2, msg=mode)
            for h in hands:
                self.assertEqual(h.invalid, 0, msg=mode)
                self.assertTrue(isinstance(h.reward(), float), msg=mode)
                self.assertGreaterEqual(h.river_regret, 0.0, msg=mode)
                self.assertGreaterEqual(h.turn_regret, 0.0, msg=mode)

        self.assertEqual(seen_streets, {"preflop", "flop", "turn", "river"})

        # Verify invalid output triggers Rust legal fallback and severe negative reward
        def faulty_hero(prompt_json: str, _seed: int, is_hero: bool) -> grpo.Decision:
            payload = json.loads(prompt_json)
            legal = payload["legal"]
            hud = payload.get("hud_stats") or []
            if is_hero and len(hud) > 1 and hud[1]["session_total"]["stats"]["dealt"] == 1:
                return grpo.Decision("not-json", [1], [2], [-0.5], [-0.5])
            act_name = "check" if legal["check"] else "call"
            return grpo.Decision(
                f'{{"action":"{act_name}","amount":null}}', [1], [2], [-0.1], [-0.1]
            )

        fault_hands = grpo.rust_rollout(
            faulty_hero, "self_play", 2_610_099, 2, random.Random(9), lambda: None
        )
        self.assertEqual(fault_hands[0].invalid, 0)
        self.assertGreater(fault_hands[1].invalid, 0)
        self.assertLess(fault_hands[1].reward(), -100.0)


if __name__ == "__main__":
    unittest.main()
