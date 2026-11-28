"""Run resumable, loopback-only Inkling diagnostics with the standard library.

Build poker-lab with cargo build --locked --bin poker-lab before table-bench.
Use --lora to locate the exported Step 140 GGUF if it lives outside this checkout.
Repeat the same command to resume, or select a different --out for a new design.
"""

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import fcntl
import gzip
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import re
import socket
from statistics import mean
import subprocess
from tempfile import mkdtemp
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/23-phase0-inkling-baseline"
SSD = Path("/Volumes/FastSSD/inkling-pi-test")
LAUNCHER = ROOT / "scripts/serve-inkling-local.sh"
DEFAULT_LORA = ROOT / "runs/inkling-tuning/001-river/selected-adapter/poker.gguf"
WEIGHT_HASHES = ROOT / "results/14-inkling-finetuning/sha256.json"
MODEL = "inkling-phase0"
LOCAL_URL = "http://127.0.0.1:9934"
SOURCES = {
    "best_five": "results/21-inkling-best-five/deals.jsonl.gz",
    "session004_dev": "results/20-inkling-hand-reading/dev.jsonl.gz",
}
RANKS = "23456789TJQKA"
CATEGORIES = (
    "high_card", "pair", "two_pair", "trips", "straight", "flush",
    "full_house", "quads", "straight_flush",
)
ALIASES = {"one_pair": "pair", "three_of_a_kind": "trips", "four_of_a_kind": "quads"}
READ = (
    "Choose your best five-card Texas hold'em hand from the seven shown. "
    "List the five exact cards in any order and name the category. "
    "Return one JSON object with cards (an array of five card strings) and category "
    f"(one of {', '.join(CATEGORIES)})."
)


@dataclass(frozen=True)
class Arm:
    weights: str
    effort: str
    assisted: bool = False

    @property
    def thinking(self):
        return self.effort != "none"


STRAIGHT_ARMS = {
    f"{weights}_{effort}": Arm(weights, effort)
    for weights in ("base", "step140")
    for effort in ("none", "low")
}
TABLE_ARMS = {
    "base_none_unaided": Arm("base", "none"),
    "base_low_facts_tracker": Arm("base", "low", True),
    "step140_none_facts_tracker": Arm("step140", "none", True),
    "step140_low_facts_tracker": Arm("step140", "low", True),
}


def local_port(url):
    """Accept a bare HTTP loopback origin and pass only its port to Rust."""
    match = re.fullmatch(r"http://(?:127\.0\.0\.1|localhost)(?::([0-9]{1,5}))?/?", url)
    if not match:
        raise ValueError("Expected an HTTP origin on 127.0.0.1 or localhost")
    port = urlsplit(url).port
    if port == 0:
        raise ValueError("Local port must be between 1 and 65535")
    return 80 if port is None else port


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def local_json(port, route, timeout, payload=None):
    opener = build_opener(ProxyHandler({}), NoRedirect())
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(
        f"http://127.0.0.1:{port}{route}", data,
        headers={"Content-Type": "application/json"},
    )
    with opener.open(request, timeout=timeout) as response:
        return json.load(response)


def extract_final_json(content, prefilled=False):
    """Ignore tagged reasoning and return the last complete top-level object."""
    if not isinstance(content, str):
        return None
    has_thinking = "</think>" in content
    answer = content.rsplit("</think>", 1)[-1].strip()
    if "<think>" in answer:
        return None
    if prefilled and not has_thinking and answer.startswith('"'):
        answer = "{" + answer
    decoder = json.JSONDecoder()
    final = None
    offset = 0
    while match := re.search(r"[{\[]", answer[offset:]):
        start = offset + match.start()
        try:
            obj, offset = decoder.raw_decode(answer, start)
        except ValueError:
            offset = start + 1
            continue
        if isinstance(obj, dict):
            final = obj
    return final


def category_name(value):
    if not isinstance(value, str):
        return None
    key = re.sub(r"[\s-]+", "_", value.strip().lower())
    key = ALIASES.get(key, key)
    return key if key in CATEGORIES else None


def rank_five(cards):
    """Return the comparable Hold'em rank, including all relevant kickers."""
    counts = Counter(RANKS.index(card[0]) + 2 for card in cards)
    groups = sorted(((count, rank) for rank, count in counts.items()), reverse=True)
    ranks = sorted(counts, reverse=True)
    flush = len({card[1] for card in cards}) == 1
    straight = 0
    if ranks == [14, 5, 4, 3, 2]:
        straight = 5
    elif len(ranks) == 5 and ranks[0] - ranks[-1] == 4:
        straight = ranks[0]
    if straight and flush:
        return 8, straight
    pattern = tuple(count for count, _ in groups)
    if pattern in {(4, 1), (3, 2)}:
        return (7 if pattern == (4, 1) else 6), *(rank for _, rank in groups)
    if flush:
        return 5, *ranks
    if straight:
        return 4, straight
    category = {(3, 1, 1): 3, (2, 2, 1): 2, (2, 1, 1, 1): 1, (1, 1, 1, 1, 1): 0}
    return category[pattern], *(rank for _, rank in groups)


def make_case(source, group, board, hole):
    cards = board + hole
    if (
        len(board) != 5 or len(hole) != 2 or len(set(cards)) != 7
        or any(not re.fullmatch(r"[2-9TJQKA][cdhs]", card) for card in cards)
    ):
        raise ValueError(f"Invalid frozen deal in {source}, group {group}")
    rank = max(map(rank_five, combinations(cards, 5)))
    return dict(source=source, group=group, board=board, hole=hole, category=CATEGORIES[rank[0]], rank=list(rank))


def frozen_cases():
    cases = []
    for source, path in SOURCES.items():
        with gzip.open(ROOT / path, "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if source == "session004_dev":
                    if row["kind"] != "hand":
                        continue
                    deal = json.loads(row["messages"][1]["content"])
                else:
                    deal = row
                case = make_case(source, row["group"], deal["board"], deal["hole"])
                if source == "best_five" and (
                    case["category"] != category_name(row["category"])
                    or case["rank"] != list(rank_five(row["best"]))
                ):
                    raise ValueError("Best-Five labels disagree with Hold'em ranking")
                cases.append(case)
    return cases


def score_case(case, answer):
    answer = answer or {}
    category = category_name(answer.get("category"))
    cards = answer.get("cards")
    valid_cards = (
        isinstance(cards, list) and len(cards) == 5
        and all(isinstance(card, str) and card in case["board"] + case["hole"] for card in cards)
        and len(set(cards)) == 5
    )
    best_five = valid_cards and list(rank_five(cards)) == case["rank"]
    category_correct = category == case["category"]
    return {
        "predicted_category": category,
        "category_correct": category_correct,
        "best_five_correct": best_five,
        "fully_correct": category_correct and best_five,
        "valid_answer": valid_cards and category is not None and set(answer) == {"cards", "category"},
    }


def straight_payload(case, arm, max_tokens):
    messages = [
        {"role": "system", "content": READ},
        {"role": "user", "content": json.dumps({k: case[k] for k in ("board", "hole")})},
    ]
    if not arm.thinking:
        messages.append({"role": "assistant", "content": "{"})
    return {
        "model": MODEL, "messages": messages, "max_tokens": max_tokens,
        "temperature": 0, "seed": 14001,
        # The runtime erases the template's value for a top-level "none".
        "chat_template_kwargs": {
            "enable_thinking": arm.thinking, "reasoning_effort": arm.effort,
        },
    }


def straight_result(case, arm, port, timeout, max_tokens):
    start = time.monotonic()
    response = local_json(port, "/v1/chat/completions", timeout, straight_payload(case, arm, max_tokens))
    latency_ms = round((time.monotonic() - start) * 1000, 3)
    if response.get("error") or not response.get("choices"):
        raise RuntimeError("Local server returned no completion")
    choice = response["choices"][0]
    message = choice["message"]
    content = message.get("content")
    finish_reason = choice.get("finish_reason")
    answer = extract_final_json(content, prefilled=not arm.thinking) if finish_reason == "stop" else None
    usage = response.get("usage") or {}
    return {
        "case": case, "answer": answer, "content": content, "finish_reason": finish_reason,
        "latency_ms": latency_ms,
        "tokens": {k: usage.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens")},
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        **score_case(case, answer),
    }


def straight_summary(rows):
    result = {}
    for source in ("combined", *SOURCES):
        source_rows = [row for row in rows if source == "combined" or row["case"]["source"] == source]
        categories = {}
        for category in CATEGORIES:
            group = [row for row in source_rows if row["case"]["category"] == category]
            categories[category] = {
                "total": len(group),
                **{key: sum(row[key] for row in group) for key in (
                    "category_correct", "best_five_correct", "fully_correct", "valid_answer",
                )},
                "category_accuracy": mean(row["category_correct"] for row in group) if group else None,
                "predicted_categories": dict(Counter(row["predicted_category"] or "invalid" for row in group)),
            }
        result[source] = categories
    return {
        "completed": len(rows), "by_category": result,
        "mean_latency_ms": mean(row["latency_ms"] for row in rows) if rows else None,
        "finish_reasons": dict(Counter((row["finish_reason"] or "missing") for row in rows)),
    }


def serve_command(port, ctx_size, arm, adapter):
    command = [
        str(LAUNCHER), "--port", str(port), "--ctx-size", str(ctx_size),
        "--reasoning", "on" if arm.thinking else "off", "--effort", arm.effort,
    ]
    if arm.weights == "step140":
        command.extend(["--lora", str(adapter)])
    return command


@contextmanager
def serving(args, port, arm, log_path):
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"Loopback port {port} is already in use; select another --url")
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")}
    env.update(LLAMA_SERVER=str(args.server), INKLING_BASE=str(args.base), INKLING_LORA="")
    with log_path.open("ab") as log:
        with subprocess.Popen(
            serve_command(port, args.ctx_size, arm, args.lora),
            cwd=ROOT, env=env, stdout=log, stderr=log,
        ) as process:
            try:
                deadline = time.monotonic() + args.startup_timeout
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        raise RuntimeError(f"llama-server exited during startup; see {log_path}")
                    try:
                        if local_json(port, "/health", 2).get("status") == "ok":
                            break
                    except (URLError, TimeoutError):
                        pass
                    time.sleep(0.5)
                else:
                    raise TimeoutError(f"llama-server warmup timed out; see {log_path}")
                adapters = local_json(port, "/lora-adapters", 5)
                loaded = [
                    (entry["id"], Path(entry["path"]).resolve(), entry["scale"])
                    for entry in adapters
                ]
                expected = [(0, args.lora, 1.0)] if arm.weights == "step140" else []
                if loaded != expected or process.poll() is not None:
                    raise RuntimeError(f"Unexpected local server or adapter; see {log_path}")
                yield
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()


def table_config(arm, seed, url, hands, max_tokens, timeout_ms):
    return {
        "model": MODEL, "local_port": local_port(url), "local_json_prefill": not arm.thinking,
        "reasoning_enabled": arm.thinking,
        "seed": seed, "hands": hands, "seats": 6, "model_seat": 0,
        "opponents": "mixed", "opponent_field": ["station", "overfolder", "solid", "adaptive", "tight"],
        "reset_stacks": True, "scaffold": "features" if arm.assisted else "none",
        "memory": "stats" if arm.assisted else "none",
        "max_tokens": max_tokens, "timeout_ms": timeout_ms, "max_attempts": 2,
        "max_consecutive_failures": 0, "max_requests": hands * 250,
        "spend_limit_usd": 0.0001,
    }


def table_command(binary, config, run_dir):
    return [str(binary), "openrouter", str(config), str(run_dir)]


def table_result(args, arm, seed, folder):
    attempt = Path(mkdtemp(prefix=f"seed-{seed}-", dir=folder))
    config = attempt / "config.json"
    run = attempt / "run"
    write_json(config, table_config(arm, seed, args.url, args.hands, args.max_tokens, args.timeout * 1000))
    start = time.monotonic()
    with (attempt / "poker-lab.log").open("wb") as log:
        try:
            subprocess.run(
                table_command(args.poker_lab, config, run), cwd=ROOT,
                stdout=log, stderr=log, check=True,
            )
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"poker-lab failed; see {attempt / 'poker-lab.log'}") from error
    result = json.loads((run / "summary.json").read_text())
    if result["completed_hands"] != args.hands or result["outage"] or result["stats"]["halt_reason"]:
        raise RuntimeError(f"Incomplete seed {seed}; see {run / 'summary.json'}")
    return {
        "seed": seed, "run": str(run.relative_to(args.out / "table-bench")),
        "elapsed_s": round(time.monotonic() - start, 3), "result": result,
    }


def table_summary(rows):
    results = [row["result"] for row in rows]
    hands = sum(r["completed_hands"] for r in results)
    chips = sum(r["net_chips"][0] for r in results)
    return {
        "completed": len(rows), "completed_seeds": sorted(row["seed"] for row in rows),
        "hands": hands, "net_chips": chips, "bb_per_100": chips * 50 / hands if hands else None,
        "clean_sessions": sum(r["clean"] for r in results),
        **{key: sum(r["stats"][key] for r in results) for key in (
            "requests", "fallbacks", "infra_failures", "prompt_tokens",
            "completion_tokens", "reported_cost_usd",
        )},
    }


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_journal(stream, arms, work):
    """Recover an interrupted final append while detecting corrupt completed entries."""
    seen = {}
    while line := stream.readline():
        if not line.endswith(b"\n"):
            stream.seek(-len(line), os.SEEK_CUR)
            stream.truncate()
            break
        row = json.loads(line)
        arm, index = row["arm"], row["index"]
        if arm not in arms or type(index) is not int or not 0 <= index < len(work) or (arm, index) in seen:
            raise ValueError("Unexpected or duplicate journal entry")
        item = work[index]
        field = "case" if isinstance(item, dict) else "seed"
        if row.get(field) != item:
            raise ValueError("Journal work item differs from manifest")
        seen[arm, index] = row
    return seen


def file_identity(path, checksum=False):
    stat = path.stat()
    identity = {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    if checksum:
        with path.open("rb") as stream:
            identity["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    return identity


def run(args):
    port = local_port(args.url)
    arms = STRAIGHT_ARMS if args.mode == "straights" else TABLE_ARMS
    arms = {name: arms[name] for name in args.arms or arms}
    work = frozen_cases() if args.mode == "straights" else args.seeds
    summarize = straight_summary if args.mode == "straights" else table_summary

    for attr in ("out", "server", "base", "lora", "poker_lab"):
        if hasattr(args, attr):
            setattr(args, attr, getattr(args, attr).expanduser().resolve())
    plan = {
        "arms": {name: asdict(arm) for name, arm in arms.items()},
        "work": work, "port": port, "ctx_size": args.ctx_size, "max_tokens": args.max_tokens,
        "request_timeout_s": args.timeout,
        "server": file_identity(args.server, checksum=True),
        "base": file_identity(args.base),
        "launcher": file_identity(LAUNCHER, checksum=True)["sha256"],
        "harness": file_identity(Path(__file__), checksum=True)["sha256"],
    }
    if any(arm.weights == "step140" for arm in arms.values()):
        if not args.lora.is_file():
            raise ValueError(f"Step 140 GGUF not found at {args.lora}; supply its path with --lora")
        plan["step140"] = file_identity(args.lora, checksum=True)
        expected = json.loads(WEIGHT_HASHES.read_text())["poker.gguf"]
        if plan["step140"]["sha256"] != expected:
            raise ValueError("The supplied --lora does not match the recorded Step 140 GGUF")
    if args.mode == "table-bench":
        plan["poker_lab"] = file_identity(args.poker_lab, checksum=True)
        plan["table_config"] = {
            name: table_config(arm, work[0], args.url, args.hands, args.max_tokens, args.timeout * 1000)
            for name, arm in arms.items()
        }

    folder = args.out / args.mode
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.json"
    with (folder / "results.jsonl").open("a+b") as journal:
        fcntl.flock(journal, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal.seek(0)
        if manifest.exists():
            if json.loads(manifest.read_text()) != plan:
                raise ValueError("Benchmark design differs from manifest; choose a new --out")
        else:
            if journal.read(1):
                raise ValueError("Existing results journal has no benchmark manifest")
            write_json(manifest, plan)
        completed = read_journal(journal, arms, work)
        try:
            for name, arm in arms.items():
                pending = [i for i in range(len(work)) if (name, i) not in completed]
                if not pending:
                    continue
                print(f"{name}: {len(pending)} of {len(work)} pending", flush=True)
                arm_dir = folder / name
                arm_dir.mkdir(exist_ok=True)
                with serving(args, port, arm, arm_dir / "llama-server.log"):
                    for index in pending:
                        if args.mode == "straights":
                            result = straight_result(work[index], arm, port, args.timeout, args.max_tokens)
                        else:
                            result = table_result(args, arm, work[index], arm_dir)
                        record = dict(arm=name, index=index, **result)
                        journal.write((json.dumps(record) + "\n").encode())
                        journal.flush()
                        os.fsync(journal.fileno())
                        completed[name, index] = record
        finally:
            report = {
                "expected_per_arm": len(work),
                "arms": {
                    name: summarize([
                        completed[name, index] for index in range(len(work)) if (name, index) in completed
                    ])
                    for name in arms
                },
            }
            write_json(folder / "summary.json", report)
    print(folder / "summary.json")


def seed_list(value):
    seeds = []
    for part in value.split(","):
        match = re.fullmatch(r"([0-9]+)(?:\.\.([0-9]+))?", part.strip())
        if not match:
            raise argparse.ArgumentTypeError("Use comma-separated seeds or ranges, e.g. 21..40,51")
        first = int(match[1])
        last = int(match[2]) if match[2] is not None else first
        if not first <= last < 2**64 or last - first >= 10000:
            raise argparse.ArgumentTypeError("Invalid unsigned 64-bit seed or range longer than 10000")
        seeds.extend(range(first, last + 1))
    if len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError("Seeds must be unique")
    return seeds


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    for mode, arms in (("straights", STRAIGHT_ARMS), ("table-bench", TABLE_ARMS)):
        command = modes.add_parser(mode)
        command.add_argument("--arms", nargs="+", choices=arms, help="run these arms (default: all)")
        command.add_argument("--url", default=LOCAL_URL, help=f"loopback HTTP origin (default: {LOCAL_URL})")
        command.add_argument("--ctx-size", type=positive_int, default=8192)
        command.add_argument("--max-tokens", type=positive_int, default=2048)
        command.add_argument("--timeout", type=positive_int, default=120, help="request timeout in seconds")
        command.add_argument("--startup-timeout", type=positive_int, default=180, help="startup timeout in seconds")
        command.add_argument("--out", type=Path, default=OUT)
        command.add_argument("--server", type=Path, default=Path(os.getenv("LLAMA_SERVER") or SSD / "runtime/build/bin/llama-server"))
        command.add_argument("--base", type=Path, default=Path(os.getenv("INKLING_BASE") or SSD / "models/Inkling-2-Mini-IQ4_NL.gguf"))
        command.add_argument("--lora", type=Path, default=Path(os.getenv("INKLING_LORA") or DEFAULT_LORA))
        if mode == "table-bench":
            command.add_argument("--seeds", type=seed_list, default=list(range(21, 41)))
            command.add_argument("--hands", type=positive_int, default=12, help="hands per seed (default: 12, two six-seat orbits)")
            command.add_argument("--poker-lab", type=Path, default=ROOT / "target/debug/poker-lab")
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    if args.arms and len(set(args.arms)) != len(args.arms):
        cli.error("Arms must be unique")
    try:
        run(args)
    except HTTPError as error:
        cli.exit(1, f"Local server HTTP {error.code} on {error.url}\n")
    except (OSError, ValueError, RuntimeError) as error:
        cli.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
