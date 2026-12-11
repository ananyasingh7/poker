#!/usr/bin/env python3
"""Unit tests for tinker_openai_bridge helper functions."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import tinker_openai_bridge as bridge  # noqa: E402


class TinkerBridgeTests(unittest.TestCase):
    def test_resolve_target(self) -> None:
        lbl, uri = bridge.resolve_target("base")
        self.assertEqual((lbl, uri), ("base", None))
        lbl2, uri2 = bridge.resolve_target("grpo_v3")
        self.assertEqual(lbl2, "grpo_v3")
        self.assertTrue(uri2 and uri2.startswith("tinker://"))
        lbl3, uri3 = bridge.resolve_target("custom=tinker://abc/final")
        self.assertEqual((lbl3, uri3), ("custom", "tinker://abc/final"))

    def test_resolve_effort(self) -> None:
        self.assertEqual(bridge.resolve_effort({"chat_template_kwargs": {"enable_thinking": False}}), 0.0)
        self.assertEqual(bridge.resolve_effort({"chat_template_kwargs": {"reasoning_effort": "none"}}), 0.0)
        self.assertEqual(bridge.resolve_effort({"chat_template_kwargs": {"reasoning_effort": "low"}}), 0.2)
        self.assertEqual(bridge.resolve_effort({"reasoning": {"enabled": False}}), 0.0)
        self.assertEqual(bridge.resolve_effort({}), 0.2)

    def test_split_trailing_prefill(self) -> None:
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "{"},
        ]
        clean, prefill = bridge.split_trailing_prefill(msgs)
        self.assertEqual(len(clean), 2)
        self.assertEqual(prefill, "{")

        clean2, prefill2 = bridge.split_trailing_prefill(msgs[:2])
        self.assertEqual(len(clean2), 2)
        self.assertIsNone(prefill2)

    def test_strip_markdown_json_fence(self) -> None:
        self.assertEqual(
            bridge.strip_markdown_json_fence('```json\n{"action":"check","amount":null}\n```'),
            '{"action":"check","amount":null}',
        )

    def test_resolve_schema_prefill(self) -> None:
        nb_payload = {"response_format": {"type": "json_schema", "json_schema": {"name": "notebook_v1"}}}
        act_payload = {"response_format": {"type": "json_schema", "json_schema": {"name": "poker_action_v1"}}}
        self.assertEqual(bridge.resolve_schema_prefill(nb_payload, "{"), '{"operation":"')
        self.assertEqual(bridge.resolve_schema_prefill(act_payload, "{"), '{"action":"')
        self.assertIsNone(bridge.resolve_schema_prefill(nb_payload, None))


if __name__ == "__main__":
    unittest.main()
