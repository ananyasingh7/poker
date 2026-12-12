#!/usr/bin/env python3
# ABOUTME: Loopback-only OpenAI-compatible HTTP bridge to a single Tinker :free FP16 sampler ($0, 0% Mac GPU).
# ABOUTME: Lets Rust poker-lab and inkling_learning_study.py run multi-seed SwitchingBot sessions on Tinker checkpoints.
"""Loopback OpenAI-compatible HTTP bridge backed by one Tinker ``:free`` sampler.

Binds strictly to ``127.0.0.1`` and enforces :mod:`experiments.training_guard`
(``require_free_tinker_model`` + ``require_zero_cost``). Loads ONE checkpoint
at startup so multiple concurrent ``poker-lab`` sessions can share a single
Tinker sampler without hitting per-org concurrent ``TrainingClient`` limits,
and closes the Tinker session cleanly on shutdown.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import json
import signal
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Sequence

from aiohttp import web

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_fulltable_sft as sft  # noqa: E402
from training_guard import (  # noqa: E402
    HARD_MAX_USD,
    require_free_tinker_model,
    require_zero_cost,
)

BASE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DEFAULT_EFFORT = 0.2
CONTEXT_WINDOW = 65536

MODEL_REGISTRY: dict[str, str | None] = {
    "base": None,
    "sft_v3": "tinker://383ddbb6-1588-5551-9abe-7da28e4f307e:train:0/external_weights/final",
    "grpo_v3": "tinker://dab84770-6f26-55ce-bbeb-5b00cb9c386d:train:0/external_weights/grpo-000020",
    "grpo_v4": "tinker://c82dd024-c5a0-53ab-9988-692e0c85ebde:train:0/external_weights/grpo-000024",
    "raw_scan_sft_v2": "tinker://7e053137-b9f7-5ecc-8f8c-39fe973cc5ec:train:0/external_weights/final",
    "sft_v5_1": "tinker://31aa5128-43a3-594c-9e7d-54e1df72320c:train:0/external_weights/final",
    "grpo_v5": "tinker://98bffa0e-5c32-58b7-8a37-e97029af29d0:train:0/external_weights/grpo-000024",
}

EFFORT_MAP: dict[str, float] = {
    "none": 0.0,
    "minimal": 0.05,
    "low": 0.2,
    "medium": 0.5,
    "high": 0.8,
}


def resolve_target(spec: str) -> tuple[str, str | None]:
    """Resolve a registry key, ``label=uri``, or raw ``tinker://`` URI."""
    s = spec.strip()
    if "=" in s:
        label, target = s.split("=", 1)
        label, target = label.strip(), target.strip()
        if target.lower() == "base":
            return label, None
        if target in MODEL_REGISTRY:
            return label, MODEL_REGISTRY[target]
        return label, target
    if s in MODEL_REGISTRY:
        return s, MODEL_REGISTRY[s]
    if s.startswith("tinker://"):
        return "custom", s
    raise ValueError(f"Unknown model spec: {spec!r}")


def resolve_effort(payload: dict[str, Any], default_effort: float = DEFAULT_EFFORT) -> float:
    """Map OpenAI/llama-server reasoning fields to a Tinker effort float."""
    kwargs = payload.get("chat_template_kwargs")
    if isinstance(kwargs, dict):
        if kwargs.get("enable_thinking") is False:
            return 0.0
        re_val = kwargs.get("reasoning_effort")
        if isinstance(re_val, str) and re_val.strip().lower() in EFFORT_MAP:
            return EFFORT_MAP[re_val.strip().lower()]
        if isinstance(re_val, (int, float)):
            return max(0.0, min(1.0, float(re_val)))
    re_top = payload.get("reasoning_effort")
    if isinstance(re_top, str) and re_top.strip().lower() in EFFORT_MAP:
        return EFFORT_MAP[re_top.strip().lower()]
    reasoning = payload.get("reasoning")
    if isinstance(reasoning, dict):
        if reasoning.get("enabled") is False:
            return 0.0
        eff = reasoning.get("effort")
        if isinstance(eff, str) and eff.strip().lower() in EFFORT_MAP:
            return EFFORT_MAP[eff.strip().lower()]
    return float(default_effort)


def split_trailing_prefill(messages: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], str | None]:
    """Split a trailing assistant prefill message (e.g. ``{"role":"assistant","content":"{"}``)."""
    clean: list[dict[str, Any]] = []
    for m in messages:
        role = str(m.get("role", "user"))
        content = m.get("content", "")
        if not isinstance(content, str):
            content = json.dumps(content)
        clean.append({"role": role, "content": content})
    if clean and clean[-1]["role"] == "assistant":
        prefix = clean.pop()["content"]
        return clean, prefix
    return clean, None


SCHEMA_PREFIX_MAP: dict[str, str] = {
    "poker_action_v1": '{"action":"',
    "notebook_v1": '{"operation":"',
    "notebook_profiles_v1": '{"operation":"',
}


def resolve_schema_prefill(payload: dict[str, Any], prefill: str | None) -> str | None:
    """Expand bare ``"{"`` prefill to the schema's required first key (GBNF equivalent)."""
    if prefill != "{":
        return prefill
    rf = payload.get("response_format")
    if isinstance(rf, dict) and rf.get("type") == "json_schema":
        js = rf.get("json_schema")
        if isinstance(js, dict):
            name = str(js.get("name") or "")
            if name in SCHEMA_PREFIX_MAP:
                return SCHEMA_PREFIX_MAP[name]
    return prefill


def strip_markdown_json_fence(text: str) -> str:
    """Strip accidental ```json ... ``` wrappers when caller requests JSON."""
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return s


def normalize_stop_reason(raw: Any) -> str:
    s = str(raw or "stop").strip().lower()
    if "length" in s or "max" in s or "trunc" in s:
        return "length"
    return "stop"


class TinkerFreeBackend:
    """Thread-safe wrapper around one Tinker ``:free`` sampler."""

    def __init__(
        self,
        model_label: str,
        model_uri: str | None,
        *,
        default_effort: float = DEFAULT_EFFORT,
        max_workers: int = 24,
    ) -> None:
        require_free_tinker_model(BASE_MODEL)
        require_zero_cost(0.0, HARD_MAX_USD)
        self.model_label = model_label
        self.model_uri = model_uri
        self.default_effort = float(default_effort)
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
        self._svc: Any = None
        self._sdk: Any = None
        self._tc: Any = None
        self._sampler: Any = None
        self._tokenizer: Any = None
        self._renderer: Any = None
        self._stops: list[int] = []
        self._answer_header: list[int] = []
        self.request_count = 0
        self.error_count = 0

    def load(self) -> None:
        require_free_tinker_model(BASE_MODEL)
        require_zero_cost(0.0, HARD_MAX_USD)
        import tinker
        from tinker_cookbook import renderers, tokenizer_utils

        self._sdk = tinker
        self._svc = tinker.ServiceClient()
        self._tokenizer = tokenizer_utils.get_tokenizer(BASE_MODEL)
        self._renderer = renderers.get_renderer("tml_v0", self._tokenizer)
        self._stops = list(self._renderer.get_stop_sequences())

        # Exact `<|message_model|><|content_text|>` header tokens for answer-channel prefill.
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

        if self.model_uri is None:
            raw = self._svc.create_sampling_client(base_model=BASE_MODEL)
            self._sampler = raw.result() if hasattr(raw, "result") else raw
        else:
            tc_raw = self._svc.create_training_client_from_state(self.model_uri, base_model=BASE_MODEL)
            self._tc = tc_raw.result() if hasattr(tc_raw, "result") else tc_raw
            s_raw = self._tc.save_weights_and_get_sampling_client()
            self._sampler = s_raw.result() if hasattr(s_raw, "result") else s_raw

    def close(self) -> None:
        self.pool.shutdown(wait=False)
        if self._svc is not None and hasattr(self._svc, "close"):
            try:
                res = self._svc.close("success")
                if hasattr(res, "result"):
                    res.result()
            except Exception:
                pass

    def complete_sync(self, payload: dict[str, Any]) -> dict[str, Any]:
        require_free_tinker_model(BASE_MODEL)
        require_zero_cost(0.0, HARD_MAX_USD)
        assert self._sampler is not None and self._renderer is not None and self._tokenizer is not None

        messages_raw = payload.get("messages") or []
        messages, prefill = split_trailing_prefill(messages_raw)
        prefill = resolve_schema_prefill(payload, prefill)
        effort = resolve_effort(payload, self.default_effort)
        max_tokens = int(payload.get("max_tokens") or 4096)
        temperature = float(payload.get("temperature") if payload.get("temperature") is not None else 0.0)
        top_p = float(payload.get("top_p") if payload.get("top_p") is not None else 1.0)
        wants_json = isinstance(payload.get("response_format"), dict)

        prompt = self._renderer.build_generation_prompt(messages, effort=effort)
        used_answer_prefill = False
        if prefill is not None and self._answer_header:
            prefill_ids = list(self._tokenizer.encode(prefill, add_special_tokens=False))
            prompt = self._sdk.ModelInput.from_ints(
                list(prompt.to_ints()) + list(self._answer_header) + prefill_ids
            )
            used_answer_prefill = True
        elif effort == 0.0 and self._answer_header:
            prompt = self._sdk.ModelInput.from_ints(list(prompt.to_ints()) + list(self._answer_header))
            used_answer_prefill = True

        prompt_tokens = len(prompt.to_ints()) if hasattr(prompt, "to_ints") else getattr(prompt, "length", 0)
        params = self._sdk.SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=self._stops,
        )
        res = self._sampler.sample(prompt=prompt, num_samples=1, sampling_params=params).result()
        seq = res.sequences[0]
        tokens = list(getattr(seq, "tokens", []) or [])
        finish_reason = normalize_stop_reason(getattr(seq, "stop_reason", "stop"))

        if used_answer_prefill:
            raw_text = self._tokenizer.decode(tokens)
            for marker in ("<|end_message|>", "<|content_model_end_sampling|>"):
                raw_text = raw_text.replace(marker, "")
            content = (prefill or "") + raw_text
            thinking = ""
        else:
            parsed_msg, _ = self._renderer.parse_response(tokens)
            thinking, content = sft._extract_tinker_thinking_and_text(parsed_msg)

        content = content.strip()
        if wants_json:
            content = strip_markdown_json_fence(content)

        self.request_count += 1
        message: dict[str, Any] = {"role": "assistant", "content": content}
        if thinking:
            message["reasoning_content"] = thinking

        return {
            "id": f"chatcmpl-tinker-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": payload.get("model") or self.model_label,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": int(prompt_tokens),
                "completion_tokens": len(tokens),
                "total_tokens": int(prompt_tokens) + len(tokens),
                "cost": 0.0,
            },
        }


def build_app(backend: TinkerFreeBackend) -> web.Application:
    app = web.Application(client_max_size=16 * 1024 * 1024)

    async def handle_health(_request: web.Request) -> web.Response:
        return web.json_response(
            {
                "status": "ok",
                "backend": "tinker_free",
                "base_model": BASE_MODEL,
                "model_label": backend.model_label,
                "model_uri": backend.model_uri,
                "requests": backend.request_count,
                "errors": backend.error_count,
            }
        )

    async def handle_props(_request: web.Request) -> web.Response:
        return web.json_response(
            {
                "backend": "tinker_free",
                "base_model": BASE_MODEL,
                "model_label": backend.model_label,
                "model_uri": backend.model_uri,
                "default_generation_settings": {
                    "n_ctx": CONTEXT_WINDOW,
                },
            }
        )

    async def handle_models(_request: web.Request) -> web.Response:
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {
                        "id": backend.model_label,
                        "object": "model",
                        "owned_by": "tinker-free",
                    }
                ],
            }
        )

    async def handle_chat(request: web.Request) -> web.Response:
        try:
            payload = await request.json()
        except Exception as exc:
            return web.json_response({"error": {"message": f"Invalid JSON: {exc}"}}, status=400)
        loop = asyncio.get_running_loop()
        try:
            resp = await loop.run_in_executor(backend.pool, backend.complete_sync, payload)
            return web.json_response(resp)
        except Exception as exc:
            backend.error_count += 1
            return web.json_response(
                {"error": {"message": f"Tinker bridge error: {exc}", "type": type(exc).__name__}},
                status=502,
            )

    app.router.add_get("/health", handle_health)
    app.router.add_get("/props", handle_props)
    app.router.add_get("/v1/models", handle_models)
    app.router.add_post("/v1/chat/completions", handle_chat)
    return app


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Loopback OpenAI bridge to one Tinker :free sampler.")
    parser.add_argument("--model", required=True, help="Registry key (base, sft_v3, grpo_v3, grpo_v4) or label=uri")
    parser.add_argument("--port", type=int, default=9935)
    parser.add_argument("--default-effort", type=float, default=DEFAULT_EFFORT)
    parser.add_argument("--max-workers", type=int, default=24)
    args = parser.parse_args(argv)

    label, uri = resolve_target(args.model)
    backend = TinkerFreeBackend(
        label,
        uri,
        default_effort=args.default_effort,
        max_workers=args.max_workers,
    )
    print(f"[tinker-bridge] loading {label} ({uri or 'base'}) on 127.0.0.1:{args.port}...", flush=True)
    backend.load()
    print(f"[tinker-bridge] READY {label} on http://127.0.0.1:{args.port} (cost=$0.00)", flush=True)

    app = build_app(backend)

    async def _run() -> None:
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", int(args.port))
        await site.start()
        stop_event = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop_event.set)
            except NotImplementedError:
                pass
        await stop_event.wait()
        await runner.cleanup()

    try:
        asyncio.run(_run())
    finally:
        print(f"[tinker-bridge] closing {label} (requests={backend.request_count}, errors={backend.error_count})", flush=True)
        backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
