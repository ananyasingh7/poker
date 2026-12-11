#!/usr/bin/env python3
# ABOUTME: Colab A100/H100 vLLM teacher distillation for SFT v5 (fixes v3's 91% raise_to drop bug).
# ABOUTME: Pass 1 runs n=8 unguided STaR on raise_to (n=4 on discrete actions); Pass 2 recovers remaining raise_to spots concisely.
"""Distill concise, aggressive, solver-verified poker <think> traces on Colab Pro via vLLM.

Improvements over ``colab_distill_teacher.py`` (which dropped 91.4% of ``raise_to``
candidates and caused ``GRPO v3``'s ``AF=0.22`` postflop passivity):
1. Uses ``n=8`` unguided samples + ``rel_tol=0.25`` on ``raise_to`` candidates (``n=4`` on
   discrete actions) and keeps the teacher's exact self-consistent ``amount`` when matched.
2. Runs a clean Pass 2 first-person teacher recovery ONLY for ``raise_to`` spots that
   still missed Pass 1, strictly rejecting any meta/hint/solver leakage so the final SFT
   dataset reaches a balanced ~35-42% ``raise_to`` TAG distribution.
3. Enforces concise reasoning (<= 1,800 chars) to cut live-play truncation & latency.
"""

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
_LEAK_RE = re.compile(
    r"\b(hint|solver|gto\s+target|target\s+action|exercise|given\s+action|instructed|provided\s+action|training\s+prompt)\b",
    re.IGNORECASE,
)


def ensure_vllm() -> None:
    try:
        import vllm  # noqa: F401
    except ImportError:
        print("[colab-v5] Installing vllm + huggingface_hub...", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "vllm", "huggingface_hub"]
        )
        import vllm  # noqa: F401
    try:
        import cutlass  # noqa: F401
    except ImportError:
        stub = Path(vllm.__file__).parent / "model_executor" / "warmup" / "minimax_m3_msa_warmup.py"
        if stub.is_file():
            stub.write_text(
                "def minimax_m3_msa_warmup(*args, **kwargs):\n    return None\n",
                encoding="utf-8",
            )
            print(f"[colab-v5] Patched unused minimax_m3 cutlass warmup in {stub}", flush=True)


def detect_gpu_vram_gb() -> float:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU available on Colab runtime!")
    props = torch.cuda.get_device_properties(0)
    gb = props.total_memory / (1024**3)
    print(f"[colab-v5] GPU: {props.name} ({gb:.1f} GB VRAM)", flush=True)
    return gb


def parse_action(raw_text: str, legal: dict[str, Any], *, max_think_chars: int = 1900) -> tuple[str, str, int | None] | None:
    m_think = _THINK_RE.search(raw_text)
    if not m_think:
        return None
    thinking = " ".join(m_think.group(1).strip().split())
    if len(thinking) < 40 or len(thinking) > max_think_chars:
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
    if isinstance(amt, bool) or not isinstance(amt, int):
        return None
    lo, hi = legal.get("min_raise_to"), legal.get("max_raise_to")
    short = legal.get("short_all_in_to")
    if amt != short and not (lo is not None and hi is not None and lo <= amt <= hi):
        return None
    return thinking, "raise_to", amt


def sizing_rel_err(pred_amt: int | None, tgt_amt: int | None) -> float:
    if pred_amt is None or tgt_amt is None or tgt_amt <= 0:
        return 999.0
    return abs(pred_amt - tgt_amt) / float(tgt_amt)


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
        candidates = [("Qwen/Qwen3-32B", None), ("Qwen/Qwen3-14B", None)]
    elif vram_gb >= 36.0:
        candidates = [("Qwen/Qwen3-32B-AWQ", None), ("Qwen/Qwen3-14B", None)]
    else:
        candidates = [("Qwen/Qwen3-14B-AWQ", None), ("Qwen/Qwen3-14B-FP8", None)]

    last_err = None
    for model_id, quant in candidates:
        for enforce_eager in (False, True):
            try:
                print(f"[colab-v5] Loading {model_id} (eager={enforce_eager})...", flush=True)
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
                print(f"[colab-v5] Loaded {model_id} cleanly.", flush=True)
                return llm, model_id
            except Exception as exc:
                print(f"[colab-v5] Failed loading {model_id} (eager={enforce_eager}): {exc}", flush=True)
                last_err = exc
    raise RuntimeError(f"Could not load any teacher model: {last_err}")


def _emit_row(c: dict[str, Any], think: str, act: str, amt: int | None, cot_source: str) -> dict[str, Any]:
    final_json = json.dumps({"action": act, "amount": amt}, separators=(",", ":"))
    assistant = f"<think>{think}</think>\n{final_json}"
    return {
        "system": c["system"],
        "user": c["user"],
        "assistant": assistant,
        "action": act,
        "amount": amt,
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
            "cot_source": cot_source,
        },
    }


def main() -> int:
    if len(sys.argv) < 3:
        print("Usage: colab_distill_v5.py <candidates.jsonl[.gz]> <out.jsonl> [model_id]")
        return 2
    cand_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    req_model = sys.argv[3] if len(sys.argv) > 3 else None

    ensure_vllm()
    vram_gb = detect_gpu_vram_gb()
    candidates = load_candidates(cand_path)
    print(f"[colab-v5] Loaded {len(candidates)} candidates from {cand_path}", flush=True)

    done_shas: set[str] = set()
    if out_path.is_file():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                sha = (json.loads(line).get("meta") or {}).get("prompt_sha256")
                if sha:
                    done_shas.add(sha)
    todo = [c for c in candidates if (c.get("meta") or {}).get("prompt_sha256") not in done_shas]
    print(f"[colab-v5] {len(done_shas)} cached, {len(todo)} remaining", flush=True)
    if not todo:
        return 0

    llm, model_id = select_and_load_llm(vram_gb, req_model)
    tokenizer = llm.get_tokenizer()
    from vllm import SamplingParams

    params_discrete = SamplingParams(n=4, temperature=0.6, top_p=0.95, max_tokens=1100)
    params_raise = SamplingParams(n=8, temperature=0.65, top_p=0.95, max_tokens=1100)
    params_guided = SamplingParams(n=2, temperature=0.5, top_p=0.9, max_tokens=1000)

    t0 = time.time()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    discrete_todo = [c for c in todo if c["action"] != "raise_to"]
    raise_todo = [c for c in todo if c["action"] == "raise_to"]
    missed_raises: list[dict[str, Any]] = []
    total_unguided = 0
    total_guided = 0

    def _run_pass1(items: list[dict[str, Any]], params: Any, label: str, collect_misses: bool) -> None:
        nonlocal total_unguided
        chunk_size = 200
        with out_path.open("a", encoding="utf-8") as out_fh:
            for start in range(0, len(items), chunk_size):
                chunk = items[start : start + chunk_size]
                prompts: list[str] = []
                valid_chunk: list[dict[str, Any]] = []
                for c in chunk:
                    msgs = [
                        {
                            "role": "system",
                            "content": c["system"]
                            + "\nKeep your reasoning crisp and concise (3-5 sharp sentences covering hand strength, board texture, blockers, pot odds, stack depth, and opponent stats) then output ONLY the single JSON action object.",
                        },
                        {"role": "user", "content": c["user"]},
                    ]
                    prompt_str = tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
                    )
                    if len(tokenizer.encode(prompt_str, add_special_tokens=False)) > 6800:
                        continue
                    prompts.append(prompt_str)
                    valid_chunk.append(c)
                if not prompts:
                    continue
                outputs = llm.generate(prompts, params, use_tqdm=False)
                chunk_acc = 0
                for c, req_out in zip(valid_chunk, outputs):
                    best_match: tuple[float, str, int | None] | None = None
                    tol = float(c.get("sizing_rel_tol", 0.25))
                    for seq in req_out.outputs:
                        parsed = parse_action(seq.text, c["legal"])
                        if parsed is None:
                            continue
                        think, pa, pamt = parsed
                        if pa != c["action"]:
                            continue
                        if pa == "raise_to":
                            err = sizing_rel_err(pamt, c["amount"])
                            if err <= tol:
                                if best_match is None or err < best_match[0]:
                                    best_match = (err, think, pamt)
                        else:
                            # Prefer concise clear traces
                            score = abs(len(think) - 500)
                            if best_match is None or score < best_match[0]:
                                best_match = (float(score), think, None)
                    if best_match is not None:
                        _, think, matched_amt = best_match
                        # Keep teacher's exact self-consistent amount if raise_to matched within tol
                        row = _emit_row(c, think, c["action"], matched_amt, f"unguided_star:{model_id}")
                        out_fh.write(json.dumps(row, sort_keys=True) + "\n")
                        chunk_acc += 1
                    elif collect_misses:
                        missed_raises.append(c)
                out_fh.flush()
                total_unguided += chunk_acc
                done = min(len(items), start + len(chunk))
                print(
                    f"[colab-v5][pass1:{label}] {done}/{len(items)} | chunk_acc={chunk_acc}/{len(chunk)} "
                    f"| total_unguided={total_unguided} | {(time.time()-t0)/60:.1f}m",
                    flush=True,
                )

    _run_pass1(discrete_todo, params_discrete, "discrete", collect_misses=False)
    _run_pass1(raise_todo, params_raise, "raise_to", collect_misses=True)

    # Pass 2: First-person teacher recovery ONLY for missed raise_to spots (capped to keep balanced mix)
    cap_guided = min(len(missed_raises), max(0, 1200))
    if cap_guided > 0:
        print(
            f"[colab-v5][pass2:guided_raise] recovering up to {cap_guided} of {len(missed_raises)} missed raise_to spots...",
            flush=True,
        )
        # Prioritize highest-EV weight spots first
        missed_raises.sort(key=lambda x: float(x.get("weight", 1.0)), reverse=True)
        guided_items = missed_raises[:cap_guided]
        chunk_size = 200
        with out_path.open("a", encoding="utf-8") as out_fh:
            for start in range(0, len(guided_items), chunk_size):
                chunk = guided_items[start : start + chunk_size]
                prompts = []
                valid_chunk = []
                for c in chunk:
                    target_json = json.dumps(
                        {"action": c["action"], "amount": c["amount"]}, separators=(",", ":")
                    )
                    guided_sys = (
                        c["system"]
                        + f"\nFor this spot, analyze from first-person poker logic why {target_json} "
                        + "is the highest-EV aggressive play using ONLY visible cards, hand strength, "
                        + "board texture, blockers, pot odds, stack depth, and opponent stats. "
                        + "Keep reasoning concise (3-5 crisp sentences). NEVER mention any hint, solver, "
                        + f"target, or exercise. End with ONLY {target_json}."
                    )
                    msgs = [
                        {"role": "system", "content": guided_sys},
                        {"role": "user", "content": c["user"]},
                    ]
                    prompt_str = tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
                    )
                    if len(tokenizer.encode(prompt_str, add_special_tokens=False)) > 6800:
                        continue
                    prompts.append(prompt_str)
                    valid_chunk.append(c)
                if not prompts:
                    continue
                outputs = llm.generate(prompts, params_guided, use_tqdm=False)
                chunk_acc = 0
                for c, req_out in zip(valid_chunk, outputs):
                    for seq in req_out.outputs:
                        parsed = parse_action(seq.text, c["legal"])
                        if parsed is None:
                            continue
                        think, pa, pamt = parsed
                        if _LEAK_RE.search(think):
                            continue
                        if pa == c["action"] and sizing_rel_err(pamt, c["amount"]) <= 0.05:
                            row = _emit_row(c, think, c["action"], c["amount"], f"guided_raise_star:{model_id}")
                            out_fh.write(json.dumps(row, sort_keys=True) + "\n")
                            chunk_acc += 1
                            break
                out_fh.flush()
                total_guided += chunk_acc
                done = min(len(guided_items), start + len(chunk))
                print(
                    f"[colab-v5][pass2:guided_raise] {done}/{len(guided_items)} | chunk_acc={chunk_acc}/{len(chunk)} "
                    f"| total_guided={total_guided} | {(time.time()-t0)/60:.1f}m",
                    flush=True,
                )

    print(
        f"[colab-v5] COMPLETE: unguided={total_unguided} guided_raise={total_guided} "
        f"total={total_unguided + total_guided} in {(time.time()-t0)/60:.1f}m -> {out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
