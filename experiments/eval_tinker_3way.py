#!/usr/bin/env python3
# ABOUTME: Resumable, $0-fenced Tinker :free FP16 evaluator comparing Base vs SFT vs GRPO checkpoints.
# ABOUTME: Supports canonical PokerBench (effort=0.2, max_tokens=4096, reask) and held-out 6-max poker-lab grading.
"""Evaluate Base, Canonical SFT, and Canonical GRPO checkpoints on Tinker ``:free``.

All calls are strictly fenced by :mod:`experiments.training_guard`:
- ``require_free_tinker_model`` (``thinkingmachines/Inkling-2-Mini:peft:65536:free`` only)
- ``require_zero_cost`` (<= $0.0001)
- ``require_training_window`` / ``in_training_window`` (``23:30–05:30`` local, auto-capped at ``05:25``)

Loads ONE model at a time, writes incremental JSONL with ``--resume``, and uses
``effort=0.2`` (matching local GGUF ``reasoning_effort=low`` verbatim) plus a
thinking-off (``effort=0.0``) re-ask fallback if a spot truncates.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_fulltable_sft as sft  # noqa: E402
import canonical_schema as cs  # noqa: E402
import pokerbench_eval as pbe  # noqa: E402
import train_inkling_grpo_free as grpo  # noqa: E402
from training_guard import (  # noqa: E402
    HARD_MAX_USD,
    in_training_window,
    require_free_tinker_model,
    require_training_window,
    require_zero_cost,
)

BASE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DEFAULT_EFFORT = 0.2
DEFAULT_MAX_TOKENS = 4096


def resolve_model_spec(spec: str) -> tuple[str, str | None]:
    """Parse ``label=target`` into ``(label, tinker_uri_or_none)``.

    ``target`` may be ``base``, a ``tinker://...`` URI, or a run directory
    containing ``checkpoints.jsonl`` (from which the latest ``state_path`` is read).
    """
    if "=" not in spec:
        raise ValueError(f"Expected label=target (got {spec!r})")
    label, target = spec.split("=", 1)
    label, target = label.strip(), target.strip()
    if not label:
        raise ValueError(f"Empty model label in {spec!r}")
    if target.lower() == "base":
        return label, None
    if target.startswith("tinker://"):
        return label, target
    p = Path(target)
    ckpt_file = p / "checkpoints.jsonl" if p.is_dir() else p
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Cannot resolve checkpoint from {target!r}")
    lines = [json.loads(l) for l in ckpt_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not lines:
        raise ValueError(f"No checkpoints found in {ckpt_file}")
    uri = lines[-1].get("state_path")
    if not isinstance(uri, str) or not uri.startswith("tinker://"):
        raise ValueError(f"Invalid state_path in {ckpt_file}: {uri!r}")
    return label, uri


def _open_sampler(
    svc: Any,
    model: str,
    uri: str | None,
) -> tuple[Any, Any]:
    """Return ``(sampler, optional_training_client)`` for base or external weights."""
    require_free_tinker_model(model)
    require_zero_cost(0.0, HARD_MAX_USD)
    if uri is None:
        raw = svc.create_sampling_client(base_model=model)
        sampler = raw.result() if hasattr(raw, "result") else raw
        return sampler, None
    tc_raw = svc.create_training_client_from_state(uri, base_model=model)
    tc = tc_raw.result() if hasattr(tc_raw, "result") else tc_raw
    s_raw = tc.save_weights_and_get_sampling_client()
    sampler = s_raw.result() if hasattr(s_raw, "result") else s_raw
    return sampler, tc


def _answer_only_header(renderer: Any, tokenizer: Any) -> list[int]:
    """Return the exact ``<|message_model|><|content_text|>`` tokens for thinking-off reask."""
    try:
        u = [{"role": "user", "content": "hi"}]
        ex = u + [{"role": "assistant", "content": "hi"}]
        full = renderer.build_supervised_examples(ex)[0][0].to_ints()
        off = renderer.build_generation_prompt(u).length
        hdr = list(full[off : off + 2])
        if hasattr(tokenizer, "decode") and tokenizer.decode(hdr) == "<|message_model|><|content_text|>":
            return hdr
    except Exception:
        pass
    return []


def _score_pokerbench_spot(
    sampler: Any,
    renderer: Any,
    tokenizer: Any,
    sdk: Any,
    stops: list[int],
    answer_header: list[int],
    sys_prompt: str,
    row: dict[str, Any],
    idx: int,
    *,
    effort: float = DEFAULT_EFFORT,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    reask_truncated: bool = True,
    guard: Callable[[], None],
) -> dict[str, Any]:
    tr = cs.pokerbench_to_canonical(row, chip_scale=10, include_aids=True)
    obs = tr["observation"]
    user_json = cs.serialize_observation(obs)
    gold_act, gold_amt = tr["gold_canonical"]
    street = tr["street"]
    msgs = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_json},
    ]

    def _sample(
        eff: float,
        max_tok: int,
        extra_msgs: list[dict[str, str]] | None = None,
        prefill_header: bool = False,
    ) -> tuple[str, str, str]:
        guard()
        prompt = renderer.build_generation_prompt(extra_msgs or msgs, effort=float(eff))
        if prefill_header and answer_header and hasattr(prompt, "to_ints") and hasattr(sdk, "ModelInput"):
            prompt = sdk.ModelInput.from_ints(list(prompt.to_ints()) + list(answer_header))
        if hasattr(sdk, "SamplingParams"):
            params = sdk.SamplingParams(max_tokens=int(max_tok), temperature=0.0, stop=stops)
        else:
            params = {"max_tokens": int(max_tok), "temperature": 0.0, "stop": list(stops)}
        fut = sampler.sample(prompt=prompt, num_samples=1, sampling_params=params)
        res = fut.result() if hasattr(fut, "result") else fut
        seq = res.sequences[0]
        tokens = list(getattr(seq, "tokens", []) or [])
        stop_reason = str(getattr(seq, "stop_reason", "stop"))
        if prefill_header and answer_header and hasattr(tokenizer, "decode"):
            text = tokenizer.decode(tokens).replace("<|end_message|>", "").replace("<|content_model_end_sampling|>", "").strip()
            return "", text, stop_reason
        parsed_msg, _ = renderer.parse_response(tokens)
        thinking, text = sft._extract_tinker_thinking_and_text(parsed_msg)
        return thinking, text, stop_reason

    reasked = False
    try:
        thinking, text, stop_reason = _sample(effort, max_tokens)
        try:
            pred = cs.parse_canonical_action(text, legal=obs["legal"], reasoning_content=thinking)
        except ValueError:
            if not reask_truncated:
                raise
            reasked = True
            reask_msgs = msgs + [
                {
                    "role": "user",
                    "content": "Do not think. Output ONLY the single legal JSON action object {\"action\":...,\"amount\":...} right now.",
                }
            ]
            thinking2, text2, _ = _sample(0.0, 128, extra_msgs=reask_msgs, prefill_header=bool(answer_header))
            pred = cs.parse_canonical_action(text2 or thinking2, legal=obs["legal"], reasoning_content=thinking or thinking2)

        pa, pamt = pred["action"], pred["amount"]
        ok_type = pa == gold_act
        if not ok_type:
            ok_exact = False
        elif gold_act != "raise_to":
            ok_exact = True
        else:
            ok_exact = (
                pamt is not None
                and gold_amt is not None
                and abs(pamt - gold_amt) / max(1, gold_amt) <= 0.15
            )
        return {
            "index": idx,
            "street": street,
            "gold": gold_act,
            "gold_amount": gold_amt,
            "pred": pa,
            "pred_amount": pamt,
            "ok_type": ok_type,
            "ok_exact": ok_exact,
            "reasked": reasked,
            "stop_reason": stop_reason,
            "error": None,
        }
    except Exception as exc:
        return {
            "index": idx,
            "street": street,
            "gold": gold_act,
            "gold_amount": gold_amt,
            "pred": None,
            "pred_amount": None,
            "ok_type": False,
            "ok_exact": False,
            "reasked": reasked,
            "stop_reason": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def summarize_pokerbench_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0, "errors": 0, "action_type": 0.0, "exact": 0.0, "by_street": {}, "pred_dist": {}}
    errs = sum(1 for r in rows if r.get("error"))
    reasked = sum(1 for r in rows if r.get("reasked"))
    t_acc = sum(1 for r in rows if r.get("ok_type")) / n
    e_acc = sum(1 for r in rows if r.get("ok_exact")) / n
    by_st: dict[str, dict[str, Any]] = {}
    pred_dist: dict[str, int] = {}
    for r in rows:
        st = str(r.get("street") or "unknown")
        bucket = by_st.setdefault(st, {"n": 0, "ok_type": 0, "ok_exact": 0})
        bucket["n"] += 1
        bucket["ok_type"] += int(bool(r.get("ok_type")))
        bucket["ok_exact"] += int(bool(r.get("ok_exact")))
        pk = str(r.get("pred"))
        pred_dist[pk] = pred_dist.get(pk, 0) + 1
    for st, b in by_st.items():
        b["action_type"] = round(b["ok_type"] / b["n"], 4)
        b["exact"] = round(b["ok_exact"] / b["n"], 4)
    return {
        "n": n,
        "errors": errs,
        "reasked": reasked,
        "action_type": round(t_acc, 4),
        "exact": round(e_acc, 4),
        "by_street": by_st,
        "pred_dist": pred_dist,
    }


def evaluate_pokerbench_models(
    model_specs: Sequence[tuple[str, str | None]],
    spots: Sequence[dict[str, Any]],
    out_dir: Path,
    *,
    base_model: str = BASE_MODEL,
    effort: float = DEFAULT_EFFORT,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    workers: int = 12,
    resume: bool = True,
    reask_truncated: bool = True,
    deadline_epoch: float | None = None,
    enforce_window: bool = True,
    service_client: Any = None,
    tokenizer: Any = None,
    renderer: Any = None,
    sdk: Any = None,
    clock: Callable[[], datetime.datetime] = datetime.datetime.now,
) -> dict[str, Any]:
    """Evaluate each model sequentially on ``spots`` with incremental JSONL resume."""
    model = require_free_tinker_model(base_model)
    require_zero_cost(0.0, HARD_MAX_USD)
    if enforce_window:
        require_training_window(clock())

    if sdk is None:  # pragma: no cover - live tinker import
        import tinker as _tinker

        sdk = _tinker
    if service_client is None:  # pragma: no cover - live tinker client
        service_client = sdk.ServiceClient()
    if tokenizer is None:  # pragma: no cover - live tinker_cookbook import
        from tinker_cookbook import tokenizer_utils

        tokenizer = tokenizer_utils.get_tokenizer(model)
    if renderer is None:  # pragma: no cover - live tinker_cookbook import
        from tinker_cookbook import renderers

        renderer = renderers.get_renderer("tml_v0", tokenizer)

    stops = list(renderer.get_stop_sequences())
    answer_header = _answer_only_header(renderer, tokenizer)
    sys_prompt = cs.canonical_system_prompt(has_memory=False, has_aids=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    def guard() -> None:
        require_free_tinker_model(model)
        require_zero_cost(0.0, HARD_MAX_USD)
        if deadline_epoch is not None and time.time() >= deadline_epoch:
            raise RuntimeError("Eval deadline reached")
        if enforce_window and not in_training_window(clock()):
            raise RuntimeError("Outside 23:30-05:30 training window")

    summary: dict[str, Any] = {}
    for label, uri in model_specs:
        guard()
        jsonl_path = out_dir / f"pokerbench_{label}.jsonl"
        existing: dict[int, dict[str, Any]] = {}
        if resume and jsonl_path.is_file():
            for line in jsonl_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    if isinstance(rec.get("index"), int):
                        existing[rec["index"]] = rec

        todo = [(i, row) for i, row in enumerate(spots) if i not in existing]
        print(
            f"[eval:pokerbench] {label} (uri={uri or 'base'}): "
            f"{len(existing)} cached, {len(todo)} remaining",
            flush=True,
        )
        t0 = time.time()
        if todo:
            sampler, _tc = _open_sampler(service_client, model, uri)
            write_lock = threading.Lock()
            done_count = len(existing)
            with jsonl_path.open("a" if resume else "w", encoding="utf-8") as fh:
                with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
                    futs = {
                        pool.submit(
                            _score_pokerbench_spot,
                            sampler,
                            renderer,
                            tokenizer,
                            sdk,
                            stops,
                            answer_header,
                            sys_prompt,
                            row,
                            i,
                            effort=effort,
                            max_tokens=max_tokens,
                            reask_truncated=reask_truncated,
                            guard=guard,
                        ): i
                        for i, row in todo
                    }
                    for fut in concurrent.futures.as_completed(futs):
                        rec = fut.result()
                        with write_lock:
                            existing[rec["index"]] = rec
                            fh.write(json.dumps(rec, sort_keys=True) + "\n")
                            fh.flush()
                            done_count += 1
                            if done_count % 10 == 0 or done_count == len(spots):
                                print(
                                    f"[eval:pokerbench] {label}: {done_count}/{len(spots)} "
                                    f"({time.time() - t0:.1f}s)",
                                    flush=True,
                                )
            # Release reference so only one model is held at a time.
            del sampler, _tc

        ordered = [existing[i] for i in sorted(existing)]
        s_all = summarize_pokerbench_rows(ordered)
        s_40 = summarize_pokerbench_rows([r for r in ordered if r["index"] < 40])
        summary[label] = {
            "uri": uri or "base",
            "effort": effort,
            "max_tokens": max_tokens,
            "all": s_all,
            "first40": s_40,
        }
        print(
            f"[eval:pokerbench] DONE {label}: "
            f"n={s_all['n']} type={s_all['action_type']*100:.1f}% exact={s_all['exact']*100:.1f}% "
            f"errs={s_all['errors']} reasked={s_all['reasked']}",
            flush=True,
        )

    summary_path = out_dir / "pokerbench_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def evaluate_lab6max_models(
    model_specs: Sequence[tuple[str, str | None]],
    out_dir: Path,
    *,
    opponent: str = "switching",
    deal_seeds: Sequence[int] = (9_100_001,),
    hands: int = 40,
    seats: int = 6,
    effort: float = DEFAULT_EFFORT,
    max_tokens: int = 2048,
    lora_rank: int = 16,
    reask_on_truncation: bool = False,
    base_model: str = BASE_MODEL,
    deadline_epoch: float | None = None,
    enforce_window: bool = True,
    clock: Callable[[], datetime.datetime] = datetime.datetime.now,
) -> dict[str, Any]:
    """Run paired held-out 6-max ``poker-lab`` sessions across one or more seeds on Tinker ``:free``."""
    model = require_free_tinker_model(base_model)
    require_zero_cost(0.0, HARD_MAX_USD)
    if enforce_window:
        require_training_window(clock())

    out_dir.mkdir(parents=True, exist_ok=True)
    seeds_list = [int(s) for s in deal_seeds]

    def guard() -> None:
        require_free_tinker_model(model)
        require_zero_cost(0.0, HARD_MAX_USD)
        if deadline_epoch is not None and time.time() >= deadline_epoch:
            raise RuntimeError("Eval deadline reached")
        if enforce_window and not in_training_window(clock()):
            raise RuntimeError("Outside 23:30-05:30 training window")

    summary: dict[str, Any] = {}
    for label, uri in model_specs:
        guard()
        t0 = time.time()
        print(
            f"[eval:lab6max] {label} (uri={uri or 'base'}) opponent={opponent} "
            f"seeds={seeds_list} hands={hands}x{len(seeds_list)} seats={seats}...",
            flush=True,
        )
        backend = grpo.TinkerBackend(
            model,
            lora_rank=lora_rank,
            max_tokens=max_tokens,
            temperature=0.0,
            effort=effort,
            reask_on_truncation=reask_on_truncation,
        )
        grpo._open_backend(backend, uri, uri, guard)
        all_traj: list[grpo.Hand] = []
        per_seed: dict[str, Any] = {}
        try:
            policy = backend.policy(guard)
            for s in seeds_list:
                guard()
                traj = grpo.rust_rollout(
                    policy,
                    opponent,
                    s,
                    hands,
                    random.Random(s),
                    guard,
                    seats=seats,
                )
                all_traj.extend(traj)
                sn = max(1, len(traj))
                sr = (sum(h.river_regret for h in traj) / sn) * 100.0
                st = (sum(h.turn_regret for h in traj) / sn) * 100.0
                sa = (sum(h.adjusted_bb for h in traj) / sn) * 100.0
                per_seed[str(s)] = {
                    "hands": len(traj),
                    "river_cost_bb_per_100": round(sr, 2),
                    "turn_cost_bb_per_100": round(st, 2),
                    "combined_cost_bb_per_100": round(sr + st, 2),
                    "adjusted_bb_per_100": round(sa, 2),
                    "invalid": sum(h.invalid for h in traj),
                }
                print(f"[eval:lab6max]   {label} seed={s}: {json.dumps(per_seed[str(s)])}", flush=True)
        finally:
            backend.close()

        n = len(all_traj)
        river_bb100 = (sum(h.river_regret for h in all_traj) / max(1, n)) * 100.0
        turn_bb100 = (sum(h.turn_regret for h in all_traj) / max(1, n)) * 100.0
        adj_bb100 = (sum(h.adjusted_bb for h in all_traj) / max(1, n)) * 100.0
        all_decs = [d for h in all_traj for d in h.decisions]
        invalid = sum(h.invalid for h in all_traj)
        cot_share = (sum(bool(d.cot) for d in all_decs) / len(all_decs)) if all_decs else 0.0
        rec = {
            "uri": uri or "base",
            "opponent": opponent,
            "seeds": seeds_list,
            "hands": n,
            "seats": seats,
            "effort": effort,
            "decisions": len(all_decs),
            "invalid": invalid,
            "cot_share": round(cot_share, 4),
            "river_cost_bb_per_100": round(river_bb100, 2),
            "turn_cost_bb_per_100": round(turn_bb100, 2),
            "combined_cost_bb_per_100": round(river_bb100 + turn_bb100, 2),
            "adjusted_bb_per_100": round(adj_bb100, 2),
            "per_seed": per_seed,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        summary[label] = rec
        print(f"[eval:lab6max] DONE {label}: {json.dumps(rec)}", flush=True)
        (out_dir / "lab6max_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("pokerbench", help="Evaluate models sequentially on canonical PokerBench.")
    pb.add_argument("--models", nargs="+", required=True, help="label=base|tinker://...|run_dir")
    pb.add_argument("--spots", required=True, help="PokerBench JSONL file")
    pb.add_argument("--out-dir", required=True, type=Path)
    pb.add_argument("--effort", type=float, default=DEFAULT_EFFORT)
    pb.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    pb.add_argument("--workers", type=int, default=12)
    pb.add_argument("--no-resume", action="store_true")
    pb.add_argument("--no-reask", action="store_true")
    pb.add_argument("--stop-at", default="05:25")
    pb.add_argument("--allow-anytime", action="store_true", help="Allow cloud-only Tinker :free eval outside 23:30-05:30 (still enforces :free + $0 cost)")

    lab = sub.add_parser("lab6max", help="Evaluate models on paired held-out 6-max poker-lab sessions.")
    lab.add_argument("--models", nargs="+", required=True, help="label=base|tinker://...|run_dir")
    lab.add_argument("--out-dir", required=True, type=Path)
    lab.add_argument("--opponent", choices=["varied", "switching", "adaptive"], default="switching")
    lab.add_argument("--seeds", nargs="+", type=int, default=[9_100_001, 9_100_002, 9_100_003])
    lab.add_argument("--hands", type=int, default=40)
    lab.add_argument("--seats", type=int, default=6)
    lab.add_argument("--effort", type=float, default=DEFAULT_EFFORT)
    lab.add_argument("--max-tokens", type=int, default=2048)
    lab.add_argument("--lora-rank", type=int, default=16)
    lab.add_argument("--reask-on-truncation", action="store_true", help="Issue answer-only reask if thinking hits max_tokens")
    lab.add_argument("--stop-at", default="05:25")
    lab.add_argument("--allow-anytime", action="store_true", help="Allow cloud-only Tinker :free eval outside 23:30-05:30 (still enforces :free + $0 cost)")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    specs = [resolve_model_spec(s) for s in args.models]
    deadline = sft.parse_stop_at(args.stop_at) if (args.stop_at and not args.allow_anytime) else None
    enforce_window = not bool(args.allow_anytime)
    if args.cmd == "pokerbench":
        spots = list(pbe.load_dataset_rows(args.spots))
        evaluate_pokerbench_models(
            specs,
            spots,
            args.out_dir,
            effort=args.effort,
            max_tokens=args.max_tokens,
            workers=args.workers,
            resume=not args.no_resume,
            reask_truncated=not args.no_reask,
            deadline_epoch=deadline,
            enforce_window=enforce_window,
        )
    else:
        evaluate_lab6max_models(
            specs,
            args.out_dir,
            opponent=args.opponent,
            deal_seeds=args.seeds,
            hands=args.hands,
            seats=args.seats,
            effort=args.effort,
            max_tokens=args.max_tokens,
            lora_rank=args.lora_rank,
            reask_on_truncation=args.reask_on_truncation,
            deadline_epoch=deadline,
            enforce_window=enforce_window,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
