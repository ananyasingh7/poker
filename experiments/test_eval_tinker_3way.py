import datetime
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from experiments import eval_tinker_3way as ev


class EvalTinker3WayTests(unittest.TestCase):
    def test_resolve_model_spec(self):
        self.assertEqual(ev.resolve_model_spec("base=base"), ("base", None))
        self.assertEqual(
            ev.resolve_model_spec("sft=tinker://abc:train:0/external_weights/final"),
            ("sft", "tinker://abc:train:0/external_weights/final"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "checkpoints.jsonl").write_text(
                json.dumps({"step": 1, "state_path": "tinker://first"}) + "\n"
                + json.dumps({"step": 2, "state_path": "tinker://second"}) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(ev.resolve_model_spec(f"grpo={p}"), ("grpo", "tinker://second"))

    def test_guards_sequential_eval_reask_and_resume(self):
        # 1. Refuses non-:free model and out-of-window calls
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                ev.evaluate_pokerbench_models(
                    [("base", None)],
                    [],
                    Path(tmp),
                    base_model="thinkingmachines/Inkling-2-Mini",
                    clock=lambda: datetime.datetime(2026, 12, 6, 1, 0, 0),
                )
            with self.assertRaises(RuntimeError):
                ev.evaluate_pokerbench_models(
                    [("base", None)],
                    [],
                    Path(tmp),
                    clock=lambda: datetime.datetime(2026, 12, 6, 12, 0, 0),
                )

            spots = [
                {
                    "instruction": (
                        "You are a specialist in playing 6-handed No Limit Texas Holdem.\n"
                        "In this hand, your position is BTN, and your holding is [Ace of Spade and King of Spade].\n"
                        "Before the flop, BTN raise 2.5 chips, BB call.\n"
                        "The flop comes Two of Club, Seven of Diamond, Jack of Heart, then BB check.\n"
                        "Now it is your turn to make a move.\n"
                        "To remind you, the current pot size is 5.5 chips."
                    ),
                    "output": "check",
                },
                {
                    "instruction": (
                        "You are a specialist in playing 6-handed No Limit Texas Holdem.\n"
                        "In this hand, your position is BTN, and your holding is [Queen of Heart and Ten of Club].\n"
                        "Before the flop, BTN raise 2.5 chips, BB call.\n"
                        "The flop comes Two of Club, Seven of Diamond, Jack of Heart, then BB check.\n"
                        "Now it is your turn to make a move.\n"
                        "To remind you, the current pot size is 5.5 chips."
                    ),
                    "output": "check",
                },
            ]

            efforts_seen = []

            class FakeRenderer:
                def get_stop_sequences(self):
                    return [200006]

                def build_generation_prompt(self, messages, effort=0.2):
                    efforts_seen.append(effort)
                    return (effort, len(messages))

                def parse_response(self, tokens):
                    if tokens == [99]:  # truncated -> triggers thinking-off reask!
                        return ({"role": "assistant", "content": [{"type": "thinking", "thinking": "cut off"}]}, "malformed")
                    return (
                        {
                            "role": "assistant",
                            "content": [
                                {"type": "thinking", "thinking": "Checked cleanly."},
                                {"type": "text", "text": '{"action":"check","amount":null}'},
                            ],
                        },
                        "stop_sequence",
                    )

            sample_calls = 0

            class FakeSampler:
                def sample(self, *, prompt, num_samples, sampling_params):
                    nonlocal sample_calls
                    sample_calls += 1
                    eff, _ = prompt
                    # First call on effort 0.2 truncates; effort 0.0 reask succeeds!
                    if sample_calls == 1 and eff > 0.0:
                        return SimpleNamespace(sequences=[SimpleNamespace(tokens=[99], stop_reason="length")])
                    return SimpleNamespace(sequences=[SimpleNamespace(tokens=[1], stop_reason="stop")])

            class FakeService:
                def create_sampling_client(self, *, base_model):
                    return FakeSampler()

            out_dir = Path(tmp) / "eval_out"
            summary = ev.evaluate_pokerbench_models(
                [("base", None)],
                spots,
                out_dir,
                effort=0.2,
                workers=1,
                service_client=FakeService(),
                tokenizer=object(),
                renderer=FakeRenderer(),
                sdk=SimpleNamespace(),
                clock=lambda: datetime.datetime(2026, 12, 6, 0, 30, 0),
            )
            self.assertEqual(summary["base"]["all"]["n"], 2)
            self.assertEqual(summary["base"]["all"]["errors"], 0)
            self.assertEqual(summary["base"]["all"]["action_type"], 1.0)
            self.assertEqual(summary["base"]["all"]["reasked"], 1)
            self.assertIn(0.2, efforts_seen)
            self.assertIn(0.0, efforts_seen)

            # Second call with resume=True makes 0 new sample calls!
            prev_calls = sample_calls
            summary2 = ev.evaluate_pokerbench_models(
                [("base", None)],
                spots,
                out_dir,
                effort=0.2,
                workers=1,
                resume=True,
                service_client=FakeService(),
                tokenizer=object(),
                renderer=FakeRenderer(),
                sdk=SimpleNamespace(),
                clock=lambda: datetime.datetime(2026, 12, 6, 0, 35, 0),
            )
            self.assertEqual(sample_calls, prev_calls)
            self.assertEqual(summary2["base"]["all"]["n"], 2)


if __name__ == "__main__":
    unittest.main()
