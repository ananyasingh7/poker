#!/usr/bin/env python3
"""Offline unit tests for train_inkling_cot_free.py (Phase 2 trainer).

Everything is mocked: the Tinker service client is a fake, the clock is an
injected sequence of datetimes, and no network call ever happens.

Covers:
- paid-model rejection (require_free_tinker_model)
- outside-window rejection (require_training_window)
- mid-run 05:30 clock crossing: graceful checkpoint-and-stop with exit 0,
  then resume from the saved checkpoint
- cosine LR schedule values
- EV-advantage weight scaling and clamping
- external weight saving with a rolling single-checkpoint cap
- dataset SHA-256 manifest fidelity and max_length dropping
"""

from __future__ import annotations

import json
import sys
import unittest
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_inkling_cot_free import (  # noqa: E402
    BASE_MODEL,
    MAX_SERVER_CHECKPOINTS,
    clamp_weight,
    cosine_lr,
    dataset_sha256,
    example_weight,
    example_weights,
    filter_by_length,
    _output_logprobs,
    load_examples,
    run_training,
)

# A window-opening datetime: 23:30 local.
IN_WINDOW = datetime(2026, 2, 9, 23, 30, 0)
# The hard closing boundary: 05:30 local.
WINDOW_CLOSE = datetime(2026, 2, 10, 5, 30, 0)
NOON = datetime(2026, 2, 9, 12, 0, 0)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class FakeFuture:
    def __init__(self, value):
        self._value = value

    def result(self):
        return self._value


@dataclass
class FakeOutput:
    logprobs: list = field(default_factory=list)


@dataclass
class FakeFBResult:
    loss_fn_outputs: list = field(default_factory=list)


class FakeTrainingClient:
    def __init__(self, service: "FakeService", base_model: str, rank: int, load_state_path):
        self.service = service
        self.base_model = base_model
        self.rank = rank
        self.load_state_path = load_state_path
        self.forward_backward_calls = []
        self.optim_steps = []
        self.saved_weights = []
        self.get_info_calls = 0

    def get_info(self):
        self.get_info_calls += 1
        return SimpleNamespace(
            model_data=SimpleNamespace(model_name=self.base_model),
            lora_rank=self.rank,
        )

    def forward_backward(self, batch, loss_fn):
        self.forward_backward_calls.append((batch, loss_fn))
        self.service.fb_batches.append(list(batch))
        return FakeFuture(
            FakeFBResult(loss_fn_outputs=[FakeOutput(logprobs=[-0.5, -0.7]) for _ in batch])
        )

    def optim_step(self, optim_params=None, *, adam_params=None):
        """Mirror tinker 0.39 ``TrainingClient.optim_step`` (adam_params kwarg)."""
        params = adam_params if adam_params is not None else optim_params
        learning_rate = (
            params["learning_rate"] if isinstance(params, dict) else params.learning_rate
        )
        self.optim_steps.append(params)
        self.service.optim_lrs.append(learning_rate)
        return FakeFuture(None)

    def save_weights_external(self, name):
        path = f"tinker://external/{name}/{len(self.saved_weights)}"
        self.saved_weights.append((name, path))
        self.service.save_calls.append((name, path))
        return FakeFuture(SimpleNamespace(path=path))


class FakeService:
    """Mock of tinker.ServiceClient: records every created client."""

    def __init__(self):
        self.created_clients = []
        self.fb_batches = []
        self.optim_lrs = []
        self.save_calls = []

    def create_lora_training_client(self, base_model, rank, load_state_path=None):
        client = FakeTrainingClient(self, base_model, rank, load_state_path)
        self.created_clients.append(client)
        return client

    def create_training_client_from_state(self, path, base_model=None):
        """Mock of tinker 0.39+ resume: creates a client from a state path."""
        return self.create_lora_training_client(
            base_model=base_model, rank=16, load_state_path=path
        )


class FakeClock:
    """Injects an explicit sequence of datetimes; returns the last one if exhausted."""

    def __init__(self, times):
        self.times = list(times)

    def __call__(self):
        if len(self.times) > 1:
            return self.times.pop(0)
        return self.times[0]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_example(n_tokens=10, ev=None, weight=None, rank_hint=0):
    tokens = [(i + rank_hint * 7) % 50000 for i in range(n_tokens)]
    example = {"tokens": tokens}
    if ev is not None:
        example["ev_advantage"] = ev
    if weight is not None:
        example["weight"] = weight
    return example


def write_dataset(path, examples):
    path.write_text(
        "".join(json.dumps(e) + "\n" for e in examples), encoding="utf-8"
    )


def train_kwargs(dataset, run_dir, service, clock, **overrides):
    kwargs = dict(
        dataset_path=dataset,
        run_dir=run_dir,
        service_factory=lambda model: service,
        clock=clock,
        batch_size=1,
        max_steps=overrides.pop("max_steps", None),
    )
    kwargs.update(overrides)
    return kwargs


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestPaidModelRejection(unittest.TestCase):
    def test_paid_base_model_rejected(self):
        service = FakeService()
        with self.assertRaises(RuntimeError) as ctx:
            run_training(
                dataset_path=Path("unused.jsonl"),
                run_dir=Path("/tmp/unused-run"),
                service_factory=lambda model: service,
                clock=FakeClock([IN_WINDOW]),
                base_model="thinkingmachines/Inkling-2-Mini",
            )
        self.assertIn(":free", str(ctx.exception))
        self.assertEqual(service.created_clients, [])

    def test_whitespace_suffixed_model_rejected(self):
        with self.assertRaises(RuntimeError):
            run_training(
                dataset_path=Path("unused.jsonl"),
                run_dir=Path("/tmp/unused-run"),
                service_factory=lambda model: FakeService(),
                clock=FakeClock([IN_WINDOW]),
                base_model="thinkingmachines/Inkling-2-Mini:peft:65536:free ",
            )

    def test_free_base_model_accepted(self):
        # The canonical free base model passes the model guard (later stages
        # may still raise for other reasons, so assert on the error type).
        try:
            run_training(
                dataset_path=Path("unused.jsonl"),
                run_dir=Path("/tmp/unused-run"),
                service_factory=lambda model: FakeService(),
                clock=FakeClock([IN_WINDOW]),
                base_model=BASE_MODEL,
            )
        except RuntimeError as exc:
            self.assertNotIn("does not end with ':free'", str(exc))
        except FileNotFoundError:
            pass  # Reached dataset loading: model guard passed.


class TestOutsideWindowRejection(unittest.TestCase):
    def test_noon_start_rejected(self):
        service = FakeService()
        with self.assertRaises(RuntimeError) as ctx:
            train_kwargs(Path("unused.jsonl"), Path("/tmp/r"), service, FakeClock([NOON]))
            run_training(**train_kwargs(Path("unused.jsonl"), Path("/tmp/r"), service, FakeClock([NOON])))
        self.assertIn("23:30", str(ctx.exception))
        self.assertEqual(service.created_clients, [])

    def test_05_30_sharp_rejected(self):
        service = FakeService()
        with self.assertRaises(RuntimeError):
            run_training(
                **train_kwargs(Path("unused.jsonl"), Path("/tmp/r"), service, FakeClock([WINDOW_CLOSE]))
            )

    def test_no_client_created_outside_window(self):
        service = FakeService()
        try:
            run_training(
                **train_kwargs(Path("unused.jsonl"), Path("/tmp/r2"), service, FakeClock([NOON]))
            )
        except RuntimeError:
            pass
        self.assertEqual(service.created_clients, [])


class TestMidRunWindowCloseAndResume(unittest.TestCase):
    def setUp(self):
        import tempfile

        self.tmp = Path(tempfile.mkdtemp())
        self.dataset = self.tmp / "train.jsonl"
        self.run_dir = self.tmp / "run"
        write_dataset(
            self.dataset, [make_example() for _ in range(4)]
        )

    def test_window_close_saves_checkpoint_and_exits_zero(self):
        service = FakeService()
        # Start 23:30; one step at 00:00; then the clock hits 05:30.
        clock = FakeClock([IN_WINDOW, datetime(2026, 2, 10, 0, 0), datetime(2026, 2, 10, 1, 0), WINDOW_CLOSE])
        summary = run_training(
            **train_kwargs(self.dataset, self.run_dir, service, clock)
        )
        self.assertEqual(summary["exit_code"], 0)
        self.assertEqual(summary["stopped"], "outside_training_window")
        self.assertEqual(summary["steps_run"], 1)
        # Clean checkpoint was saved externally before stopping.
        self.assertEqual(len(service.save_calls), 1)
        checkpoints = [
            json.loads(line)
            for line in (self.run_dir / "checkpoints.jsonl").read_text().splitlines()
        ]
        self.assertEqual(len(checkpoints), 1)
        self.assertEqual(checkpoints[0]["step"], 1)
        self.assertTrue(checkpoints[0]["external"])
        metrics = [
            json.loads(line)
            for line in (self.run_dir / "metrics.jsonl").read_text().splitlines()
        ]
        self.assertEqual(metrics[-1]["event"], "window_closed")
        self.assertEqual(metrics[-1]["next_step"], 1)

    def test_resume_continues_from_saved_checkpoint(self):
        service = FakeService()
        clock = FakeClock([IN_WINDOW, datetime(2026, 2, 10, 0, 0), datetime(2026, 2, 10, 1, 0), WINDOW_CLOSE])
        run_training(**train_kwargs(self.dataset, self.run_dir, service, clock))
        self.assertEqual(service.created_clients[0].load_state_path, None)

        # Next night: window reopens, training resumes from the checkpoint.
        resumed_clock = FakeClock(
            [datetime(2026, 2, 10, 23, 30), datetime(2026, 2, 11, 0, 0)]
        )
        summary = run_training(
            **train_kwargs(self.dataset, self.run_dir, service, resumed_clock)
        )
        self.assertEqual(summary["start_step"], 1)
        self.assertEqual(summary["stopped"], "complete")
        self.assertEqual(summary["steps_run"], 3)  # steps 1, 2, 3
        self.assertEqual(
            service.created_clients[1].load_state_path,
            service.created_clients[0].saved_weights[0][1],
        )
        # Final external checkpoint saved with name "final".
        self.assertEqual(service.save_calls[-1][0], "final")
        checkpoints = [
            json.loads(line)
            for line in (self.run_dir / "checkpoints.jsonl").read_text().splitlines()
        ]
        self.assertEqual(checkpoints[0]["step"], 4)
        self.assertEqual(checkpoints[0]["name"], "final")

    def test_resume_when_already_complete_is_noop(self):
        service = FakeService()
        full_clock = FakeClock(
            [IN_WINDOW] + [datetime(2026, 2, 10, i, 0) for i in range(1, 6)]
        )
        run_training(**train_kwargs(self.dataset, self.run_dir, service, full_clock))
        checkpoints = [
            json.loads(line)
            for line in (self.run_dir / "checkpoints.jsonl").read_text().splitlines()
        ]
        self.assertEqual(checkpoints[0]["step"], 4)
        summary = run_training(
            **train_kwargs(
                self.dataset,
                self.run_dir,
                service,
                FakeClock([datetime(2026, 2, 11, 0, 0)]),
            )
        )
        self.assertEqual(summary["stopped"], "already_complete")
        self.assertEqual(summary["exit_code"], 0)


class TestCosineLR(unittest.TestCase):
    def test_peak_at_zero(self):
        self.assertAlmostEqual(cosine_lr(0, 100, 5e-5), 5e-5)

    def test_half_at_midpoint(self):
        self.assertAlmostEqual(cosine_lr(50, 100, 5e-5), 2.5e-5)

    def test_floor_at_end(self):
        self.assertAlmostEqual(cosine_lr(100, 100, 5e-5), 0.0)

    def test_monotonically_nonincreasing(self):
        lrs = [cosine_lr(s, 40, 5e-5) for s in range(41)]
        self.assertEqual(lrs, sorted(lrs, reverse=True))

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            cosine_lr(0, 0, 5e-5)
        with self.assertRaises(ValueError):
            cosine_lr(5, 4, 5e-5)

    def test_recorded_lr_follows_schedule(self):
        import tempfile

        tmp = Path(tempfile.mkdtemp())
        dataset = tmp / "d.jsonl"
        write_dataset(dataset, [make_example() for _ in range(3)])
        service = FakeService()
        clock = FakeClock([IN_WINDOW] + [datetime(2026, 2, 10, i, 0) for i in range(1, 5)])
        run_training(
            **train_kwargs(dataset, tmp / "run", service, clock, peak_lr=6e-5)
        )
        lrs = service.optim_lrs
        self.assertAlmostEqual(lrs[0], 6e-5)
        self.assertAlmostEqual(lrs[1], 4.5e-5)  # cosine(1/3): 0.75 * peak
        self.assertAlmostEqual(lrs[2], 1.5e-5)  # cosine(2/3): 0.25 * peak


class TestOutputLogprobs(unittest.TestCase):
    def test_tensor_data_like_value_is_converted(self):
        class FakeTensorData:
            def tolist(self):
                return [-0.5, -1.25]

        self.assertEqual(_output_logprobs({"logprobs": FakeTensorData()}), [-0.5, -1.25])

    def test_plain_list_and_missing_values(self):
        self.assertEqual(_output_logprobs(SimpleNamespace(logprobs=[-0.1])), [-0.1])
        self.assertEqual(_output_logprobs({}), [])
        self.assertEqual(_output_logprobs(SimpleNamespace(logprobs=None)), [])


class TestEVWeightScaling(unittest.TestCase):
    def test_high_ev_error_outweighs_marginal_bluff(self):
        # A checked 125bb value bet (large EV advantage) versus a 3bb
        # marginal bluff (tiny EV advantage).
        value_bet_error = make_example(ev=8.0)
        marginal_bluff = make_example(ev=0.05)
        weights = example_weights([value_bet_error, marginal_bluff])
        self.assertGreater(weights[0], weights[1])

    def test_clamped_positive(self):
        self.assertGreaterEqual(example_weight(make_example(ev=-100.0)), 0.1)
        self.assertGreaterEqual(example_weight(make_example(ev=0.0)), 0.1)
        self.assertLessEqual(example_weight(make_example(ev=1e9)), 10.0)
        self.assertGreater(example_weight(make_example(ev=1e9)), 0)

    def test_missing_metadata_defaults_to_one(self):
        self.assertEqual(example_weight(make_example()), 1.0)

    def test_explicit_weight_takes_priority(self):
        self.assertEqual(example_weight(make_example(ev=9.0, weight=2.0)), 2.0)

    def test_clamp_weight_non_numeric_and_nonfinite(self):
        self.assertEqual(clamp_weight("nonsense", 0.1, 10.0), 1.0)
        self.assertEqual(clamp_weight(float("nan"), 0.1, 10.0), 1.0)
        self.assertEqual(clamp_weight(float("inf"), 0.1, 10.0), 1.0)
        self.assertEqual(clamp_weight(True, 0.1, 10.0), 1.0)

    def test_weights_reach_the_batch(self):
        import tempfile

        tmp = Path(tempfile.mkdtemp())
        dataset = tmp / "d.jsonl"
        write_dataset(
            dataset,
            [make_example(ev=8.0), make_example(ev=0.05)],
        )
        service = FakeService()
        clock = FakeClock(
            [IN_WINDOW, datetime(2026, 2, 10, 0, 0), datetime(2026, 2, 10, 1, 0)]
        )
        kwargs = train_kwargs(dataset, tmp / "run", service, clock, batch_size=1)
        kwargs["datum_builder"] = lambda payload: payload  # inspect raw payloads
        run_training(**kwargs)
        high_batch, low_batch = service.fb_batches[0], service.fb_batches[1]
        self.assertEqual(high_batch[0]["weights"], [8.0] * len(high_batch[0]["weights"]))
        self.assertEqual(low_batch[0]["weights"], [0.1] * len(low_batch[0]["weights"]))


class TestExternalWeightSaving(unittest.TestCase):
    def test_saves_are_external_only(self):
        import tempfile

        tmp = Path(tempfile.mkdtemp())
        dataset = tmp / "d.jsonl"
        write_dataset(dataset, [make_example() for _ in range(2)])
        service = FakeService()
        clock = FakeClock([IN_WINDOW, datetime(2026, 2, 10, 0, 0), datetime(2026, 2, 10, 1, 0)])
        run_training(**train_kwargs(dataset, tmp / "run", service, clock))
        names = [name for name, _ in service.save_calls]
        self.assertEqual(names, ["final"])
        checkpoints = [
            json.loads(line)
            for line in (tmp / "run" / "checkpoints.jsonl").read_text().splitlines()
        ]
        self.assertTrue(all(c["external"] for c in checkpoints))
        self.assertTrue(all(c["state_path"].startswith("tinker://external/") for c in checkpoints))

    def test_rolling_checkpoint_cap_of_one(self):
        import tempfile

        self.assertEqual(MAX_SERVER_CHECKPOINTS, 1)
        tmp = Path(tempfile.mkdtemp())
        dataset = tmp / "d.jsonl"
        write_dataset(dataset, [make_example() for _ in range(4)])
        service = FakeService()
        # Night 1: window closes after one step -> checkpoint 1.
        clock1 = FakeClock([IN_WINDOW, datetime(2026, 2, 10, 0, 0), WINDOW_CLOSE])
        run_training(**train_kwargs(dataset, tmp / "run", service, clock1))
        path = tmp / "run" / "checkpoints.jsonl"
        self.assertEqual(len(path.read_text().splitlines()), 1)
        # Night 2: completes -> checkpoint 2 replaces checkpoint 1 (rolling).
        clock2 = FakeClock([datetime(2026, 2, 10, 23, 30), datetime(2026, 2, 11, 0, 0)])
        run_training(**train_kwargs(dataset, tmp / "run", service, clock2))
        records = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(len(records), MAX_SERVER_CHECKPOINTS)
        self.assertEqual(records[0]["name"], "final")
        self.assertEqual(service.created_clients[0].saved_weights[0][0], "resume")
        self.assertEqual(service.created_clients[1].saved_weights[0][0], "final")


class TestDatasetHandling(unittest.TestCase):
    def test_sha256_in_manifest(self):
        import tempfile

        tmp = Path(tempfile.mkdtemp())
        dataset = tmp / "d.jsonl"
        examples = [make_example(), make_example()]
        write_dataset(dataset, examples)
        service = FakeService()
        run_training(
            **train_kwargs(dataset, tmp / "run", service, FakeClock([IN_WINDOW]), max_steps=1)
        )
        manifest = json.loads((tmp / "run" / "manifest.json").read_text())
        self.assertEqual(manifest["dataset_sha256"], dataset_sha256(dataset))
        self.assertEqual(manifest["dataset_examples"], 2)
        self.assertTrue(manifest["fresh_from_base"])
        self.assertEqual(manifest["base_model"], BASE_MODEL)

    def test_sha256_changes_are_detected(self):
        import tempfile

        tmp = Path(tempfile.mkdtemp())
        dataset = tmp / "d.jsonl"
        write_dataset(dataset, [make_example()])
        first = dataset_sha256(dataset)
        write_dataset(dataset, [make_example(), make_example(ev=2.0)])
        self.assertNotEqual(first, dataset_sha256(dataset))

    def test_overlong_examples_dropped_not_truncated(self):
        kept, dropped = filter_by_length(
            [make_example(n_tokens=10), make_example(n_tokens=2000)], max_length=1024
        )
        self.assertEqual(len(kept), 1)
        self.assertEqual(len(kept[0]["tokens"]), 10)
        self.assertEqual(len(dropped), 1)

    def test_load_examples_requires_tokens(self):
        import tempfile

        tmp = Path(tempfile.mkdtemp())
        dataset = tmp / "bad.jsonl"
        dataset.write_text(json.dumps({"prompt": "no tokens"}) + "\n")
        with self.assertRaises(ValueError):
            load_examples(dataset)

    def test_empty_dataset_rejected(self):
        import tempfile

        tmp = Path(tempfile.mkdtemp())
        dataset = tmp / "empty.jsonl"
        dataset.write_text("")
        with self.assertRaises(ValueError):
            load_examples(dataset)

    def test_everything_dropped_rejected(self):
        import tempfile

        tmp = Path(tempfile.mkdtemp())
        dataset = tmp / "big.jsonl"
        write_dataset(dataset, [make_example(n_tokens=2000)])
        service = FakeService()
        with self.assertRaises(ValueError):
            run_training(
                **train_kwargs(dataset, tmp / "run", service, FakeClock([IN_WINDOW]))
            )


class TestClientVerification(unittest.TestCase):
    def test_wrong_rank_rejected(self):
        import tempfile

        tmp = Path(tempfile.mkdtemp())
        dataset = tmp / "d.jsonl"
        write_dataset(dataset, [make_example()])

        class WrongRankService(FakeService):
            def create_lora_training_client(self, base_model, rank, load_state_path=None):
                client = super().create_lora_training_client(
                    base_model, rank, load_state_path
                )
                object.__setattr__(client, "rank", 32)
                return client

        service = WrongRankService()
        with self.assertRaises(RuntimeError) as ctx:
            run_training(
                **train_kwargs(dataset, tmp / "run", service, FakeClock([IN_WINDOW]))
            )
        self.assertIn("rank", str(ctx.exception))

    def test_prompt_token_masking_and_causal_shift(self):
        import tempfile as _tempfile
        with _tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            dataset = tmp / "masked.jsonl"
            # 6 tokens: prompt_len=4 => shifted input has len 5, first 3 targets masked to 0.0,
            # last 2 assistant targets weighted by ev_advantage=2.5 (no BOS wraparound!).
            dataset.write_text(
                json.dumps({"tokens": [10, 11, 12, 13, 14, 15], "prompt_len": 4, "ev_advantage": 2.5}) + "\n",
                encoding="utf-8",
            )
            service = FakeService()
            kwargs = train_kwargs(dataset, tmp / "run", service, FakeClock([IN_WINDOW, IN_WINDOW]))
            kwargs["batch_size"] = 1
            run_training(**kwargs)
            seen_datum = service.fb_batches[0][0]
            self.assertEqual(seen_datum["tokens"], [10, 11, 12, 13, 14])
            self.assertEqual(seen_datum["target_tokens"], [11, 12, 13, 14, 15])
            self.assertEqual(seen_datum["weights"], [0.0, 0.0, 0.0, 2.5, 2.5])


if __name__ == "__main__":
    unittest.main()
