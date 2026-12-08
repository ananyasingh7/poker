#!/usr/bin/env python3
# ABOUTME: Self-contained Colab A100/H100 vLLM offline STaR teacher distillation script for poker_action_v2.
# ABOUTME: Runs Qwen3-32B (or 32B-AWQ / 14B on 40GB) in batched n=4 unguided STaR and writes canonical SFT JSONL.
"""Distill strictly unguided, solver-verified poker <think> traces on a Colab GPU via vLLM."""

from __future__ import annotations

import gzip
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_JSON_RE = re.compile(r"\{[^{}]*\"action\"[^{}]*\}", re.DOTALL)


def ensure_vllm() -> None:
    try:
        import vllm  # noqa: F401
    except ImportError:
        print("[colab-distill] Installing vllm + huggingface_hub...", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "vllm", "huggingface_hub"]
        )
        import vllm  # noqa: F401
    # Work around vllm 0.34.0 unconditional minimax_m3_msa_warmup -> import cutlass crash
    try:
        import cutlass  # noqa: F401
    except ImportError:
        stub = Path(vllm.__file__).parent / "model_executor" / "warmup" / "minimax_m3_msa_warmup.py"
        if stub.is_file():
            stub.write_text(
                "def minimax_m3_msa_warmup(*args, **kwargs):\n    return None\n",
                encoding="utf-8",
            )
            print(f"[colab-distill] Patched unused minimax_m3 cutlass warmup in {stub}", flush=True)


def detect_gpu_vram_gb() -> float:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU available on Colab runtime!")
    props = torch.cuda.get_device_properties(0)
    gb = props.total_memory / (1024**3)
    print(f"[colab-distill] GPU: {props.name} ({gb:.1f} GB VRAM)", flush=True)
    return gb


def parse_action(raw_text: str, legal: dict[str, Any]) -> tuple[str, str, int | None] | None:
    """Extract ``(thinking, action, amount)`` and validate legality against ``legal``."""
    m_think = _THINK_RE.search(raw_text)
    if not m_think:
        return None
    thinking = " ".join(m_think.group(1).strip().split())
    if len(thinking) < 30 or len(thinking) > 3800:
        return None
    after = raw_text[m_think.end() :].strip()
    m_json = _JSON_RE.search(after)
    if not m_json:
        return None
    try:
        obj = json.loads(m_json.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    act = str(obj.get("action") or "").strip().lower()
    amt = obj.get("amount")
    if act not in ("fold", "check", "call", "raise_to"):
        return None
    if act in ("fold", "check", "call"):
        if act == "call" and amt is not None:
            # Allow call amount if it matches exact legal call
            if isinstance(amt, int) and amt == legal.get("call"):
                amt = None
            else:
                return None
        elif amt is not None:
            return None
        if act in ("fold", "check") and not bool(legal.get(act)):
            return None
        if act == "call" and legal.get("call") is None:
            return None
        return thinking, act, None
    # raise_to
    if isinstance(amt, bool) or not isinstance(amt, int):
        return None
    lo, hi = legal.get("min_raise_to"), legal.get("max_raise_to")
    short = legal.get("short_all_in_to")
    if amt != short and not (lo is not None and hi is not None and lo <= amt <= hi):
        return None
    return thinking, "raise_to", amt


def matches_target(
    pred_act: str,
    pred_amt: int | None,
    tgt_act: str,
    tgt_amt: int | None,
    rel_tol: float,
) -> bool:
    if pred_act != tgt_act:
        return False
    if tgt_act != "raise_to":
        return True
    if pred_amt is None or tgt_amt is None:
        return False
    if pred_amt == tgt_amt:
        return True
    return tgt_amt > 0 and abs(pred_amt - tgt_amt) / float(tgt_amt) <= rel_tol


def load_candidates(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if str(path).endswith(".gz") else open
    rows = []
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def select_and_load_llm(vram_gb: float, requested_model: str | None = None):
    from vllm import LLM

    if requested_model:
        candidates = [(requested_model, None)]
    elif vram_gb >= 72.0:
        candidates = [
            ("Qwen/Qwen3-32B", None),
            ("Qwen/Qwen3-14B", None),
        ]
    elif vram_gb >= 36.0:
        candidates = [
            ("Qwen/Qwen3-32B-AWQ", None),
            ("Qwen/Qwen3-14B", None),
        ]
    else:
        candidates = [
            ("Qwen/Qwen3-14B-AWQ", None),
            ("Qwen/Qwen3-14B-FP8", None),
            ("Qwen/Qwen3-8B", None),
        ]

    last_err = None
    for model_id, quant in candidates:
        for enforce_eager in (False, True):
            try:
                print(
                    f"[colab-distill] Loading {model_id} (quant={quant}, eager={enforce_eager})...",
                    flush=True,
                )
                kwargs: dict[str, Any] = {
                    "model": model_id,
                    "max_model_len": 8192,
                    "gpu_memory_utilization": 0.92,
                    "trust_remote_code": True,
                    "enforce_eager": enforce_eager,
                }
                if quant:
                    kwargs["quantization"] = quant
                elif "fp8" not in model_id.lower() and "awq" not in model_id.lower():
                    kwargs["dtype"] = "bfloat16"
                llm = LLM(**kwargs)
                print(f"[colab-distill] Loaded {model_id} cleanly.", flush=True)
                return llm, model_id
            except Exception as exc:
                print(
                    f"[colab-distill] Failed loading {model_id} (eager={enforce_eager}): {exc}",
                    flush=True,
                )
                last_err = exc
    raise RuntimeError(f"Could not load any teacher model: {last_err}")


def main() -> int:
    if len(sys.argv) < 3:
        print("Usage: colab_distill_teacher.py <candidates.jsonl[.gz]> <out.jsonl> [model_id]")
        return 2
    cand_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    req_model = sys.argv[3] if len(sys.argv) > 3 else None

    ensure_vllm()
    vram_gb = detect_gpu_vram_gb()
    candidates = load_candidates(cand_path)
    print(f"[colab-distill] Loaded {len(candidates)} candidates from {cand_path}", flush=True)

    # Resume support if out_path exists
    done_shas: set[str] = set()
    if out_path.is_file():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                sha = (json.loads(line).get("meta") or {}).get("prompt_sha256")
                if sha:
                    done_shas.add(sha)
    todo = [c for c in candidates if (c.get("meta") or {}).get("prompt_sha256") not in done_shas]
    print(f"[colab-distill] {len(done_shas)} cached, {len(todo)} remaining", flush=True)
    if not todo:
        return 0

    llm, model_id = select_and_load_llm(vram_gb, req_model)
    tokenizer = llm.get_tokenizer()
    from vllm import SamplingParams

    params = SamplingParams(
        n=4,
        temperature=0.6,
        top_p=0.95,
        max_tokens=1536,
    )

    chunk_size = 250
    total_accepted = 0
    t0 = time.time()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as out_fh:
        for start in range(0, len(todo), chunk_size):
            chunk = todo[start : start + chunk_size]
            prompts: list[str] = []
            valid_chunk: list[dict[str, Any]] = []
            skipped_long = 0
            for c in chunk:
                msgs = [
                    {
                        "role": "system",
                        "content": c["system"]
                        + "\nKeep your reasoning concise (3-6 sharp sentences covering hand strength, blockers, pot odds, and opponent stats) then output ONLY the single JSON action object.",
                    },
                    {"role": "user", "content": c["user"]},
                ]
                prompt_str = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
                )
                if len(tokenizer.encode(prompt_str, add_special_tokens=False)) > 6600:
                    skipped_long += 1
                    continue
                prompts.append(prompt_str)
                valid_chunk.append(c)
            if not prompts:
                continue
            outputs = llm.generate(prompts, params, use_tqdm=False)
            chunk_acc = 0
            for c, req_out in zip(valid_chunk, outputs):
                matched_trace = None
                for seq in req_out.outputs:
                    parsed = parse_action(seq.text, c["legal"])
                    if parsed is None:
                        continue
                    think, pa, pamt = parsed
                    if matches_target(pa, pamt, c["action"], c["amount"], float(c.get("sizing_rel_tol", 0.12))):
                        matched_trace = think
                        break
                if matched_trace:
                    final_json = json.dumps(
                        {"action": c["action"], "amount": c["amount"]}, separators=(",", ":")
                    )
                    assistant = f"<think>{matched_trace}</think>\n{final_json}"
                    row_out = {
                        "system": c["system"],
                        "user": c["user"],
                        "assistant": assistant,
                        "action": c["action"],
                        "amount": c["amount"],
                        "weight": float(c["weight"]),
                        "ev_advantage": float(c["weight"]),
                        "messages": [
                            {"role": "system", "content": c["system"]},
                            {"role": "user", "content": c["user"]},
                            {"role": "assistant", "content": assistant},
                        ],
                        "meta": {
                            **c["meta"],
                            "schema": "poker_action_v2",
                            "cot_source": f"colab_distill:{model_id}",
                        },
                    }
                    out_fh.write(json.dumps(row_out, sort_keys=True) + "\n")
                    chunk_acc += 1
            out_fh.flush()
            total_accepted += chunk_acc
            done_so_far = min(len(todo), start + len(chunk))
            print(
                f"[colab-distill] {done_so_far}/{len(todo)} processed | "
                f"chunk_acc={chunk_acc}/{len(chunk)} | total_accepted={total_accepted} | "
                f"{(time.time()-t0)/60:.1f}m",
                flush=True,
            )

    print(
        f"[colab-distill] COMPLETE: {total_accepted}/{len(todo)} accepted in {(time.time()-t0)/60:.1f}m -> {out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
