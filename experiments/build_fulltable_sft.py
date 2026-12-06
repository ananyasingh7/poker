# ABOUTME: Builds policy.v1 full-table CoT SFT datasets (Stage 2A GTO, Stage 2B lab) with safety validators.
# ABOUTME: Converts PokerBench train rows and Rust poker-lab records into Tinker-ready chat JSONL plus a SHA-256 manifest.
"""Build full-table CoT SFT datasets for the Inkling poker project.

Phase 2 moved away from zero-CoT binary river drills (Sessions 003/005 showed
75% always-bet mode collapse) to full-table neuro-symbolic CoT SFT:

* **Stage 2A** - GTO cold-start: stratified PokerBench *train* rows converted
  into policy.v1 chat examples whose assistant answer is a concise reasoning
  trace grounded in deterministic facts (hand category, draws, pot odds)
  computed from the parsed cards, ending in a strict JSON action. Every
  example is verified so the reasoning's final action matches the
  ground-truth GTO action with 100% consistency (a mismatch aborts the build).
* **Stage 2B** - exploitative full-table spots: recorded Rust poker-lab
  session records converted into policy.v1 examples that reference
  sliding-window HUD stats and observations-only notes. Accepted inputs:
  hand records (``events`` in the real ``{"event": ...}`` schema, with hero
  hole cards reconstructed from ``seed`` exactly as the engine deals them),
  and seat trace files (PlayerView arrays from ``seat-{i}.jsonl``, paired with
  the evaluator record for the seed). A hard seed-blocklist guard rejects
  reserved evaluation seeds (41..80 and 901 by default, plus any sealed seed
  list passed on the CLI).

policy.v1 example schema (one JSON object per output line)::

    {
      "system": "<static system prompt>",
      "user": "<JSON string: schema, game_state, facts, hud?, observations?>",
      "assistant": "<think block> followed by the strict JSON action",
      "action": "fold" | "check" | "call" | "raise_to",
      "amount": <int | null>,
      "messages": [{"role": "system", ...}, {"role": "user", ...},
                   {"role": "assistant", ...}],
      "meta": {"source": ..., "street": ..., "prompt_sha256": ..., "seed"?}
    }

Hard safety validators run before anything is written:

* action-class imbalance guard (any class share above
  ``--max-class-share``, default 0.55, fails the build - the Session
  003/005 mode-collapse guard);
* zero prompt-hash overlap against held-out dev/test/locked-exam files
  (``--exclude-prompts``: plain prompts, precomputed hashes, ``messages``
  chat rows, policy.v1 rows and lab records) and zero internal duplicates;
* a SHA-256 manifest plus summary statistics by street, action class and
  source.

CLI::

    python3 -B experiments/build_fulltable_sft.py stage2a \\
        --input train.jsonl --out sft_2a.jsonl \\
        --manifest sft_2a.manifest.json \\
        --exclude-prompts dev.jsonl test.jsonl exam.jsonl

    python3 -B experiments/build_fulltable_sft.py stage2b \\
        --input run.jsonl.gz --out sft_2b.jsonl \\
        --manifest sft_2b.manifest.json \\
        --hero-seat 1 --seed-source evaluator.jsonl \\
        --seed-blocklist-file sealed_seeds.txt
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import gzip
import itertools
import json
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

# Reuse the existing PokerBench parsing helpers. Works both as a package module
# and as a plain-file module load (the test suite loads it via spec_from_file).
try:
    from .pokerbench_eval import (  # type: ignore
        STREETS,
        PokerAction,
        extract_prompt,
        extract_reasoning_and_action,
        load_dataset_rows,
        normalize_row,
        parse_action_label,
        prompt_hash,
        sha256_file,
        write_manifest,
    )
except ImportError:  # pragma: no cover - exercised via spec_from_file_location
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from pokerbench_eval import (
        STREETS,
        PokerAction,
        extract_prompt,
        extract_reasoning_and_action,
        load_dataset_rows,
        normalize_row,
        parse_action_label,
        prompt_hash,
        sha256_file,
        write_manifest,
    )

try:
    from . import canonical_schema as cs  # type: ignore
    from .training_guard import (  # type: ignore
        HARD_MAX_USD,
        in_training_window,
        require_free_tinker_model,
        require_local_endpoint,
        require_training_window,
        require_zero_cost,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import canonical_schema as cs  # noqa: E402
    from training_guard import (  # noqa: E402
        HARD_MAX_USD,
        in_training_window,
        require_free_tinker_model,
        require_local_endpoint,
        require_training_window,
        require_zero_cost,
    )

__all__ = [
    "POLICY_SCHEMA",
    "ACTION_CLASSES",
    "SYSTEM_PROMPT",
    "DEFAULT_MAX_CLASS_SHARE",
    "DEFAULT_SEED_BLOCKLIST",
    "parse_card",
    "card_token",
    "hand_category",
    "draw_facts",
    "board_facts",
    "pot_odds_facts",
    "build_deterministic_facts",
    "split_cards_from_text",
    "extract_cards_from_text",
    "extract_amounts_from_text",
    "reconstruct_holes",
    "map_action_to_policy",
    "validate_action_dict",
    "build_policy_v1_example",
    "verify_example_consistency",
    "convert_stage2a_row",
    "convert_stage2b_row",
    "flatten_hand_record",
    "flatten_trace_views",
    "expand_stage2b_rows",
    "iter_records",
    "standardize_hud",
    "sanitize_observations",
    "parse_seed_spec",
    "load_seed_blocklist_file",
    "collect_exclude_hashes",
    "validate_class_imbalance",
    "validate_prompt_leakage",
    "build_dataset",
    "run_build",
    "main",
]

# ---------------------------------------------------------------------------
# policy.v1 constants
# ---------------------------------------------------------------------------

POLICY_SCHEMA = "policy.v1"

#: Literal think-block delimiters for the assistant field, assembled from
#: pieces so they survive templating/transport layers intact.
THINK_OPEN = "<" + "think>"
THINK_CLOSE = "<" + "/think>"

#: The full-table action classes: exactly the poker-lab ``Action`` enum.
ACTION_CLASSES = ("fold", "check", "call", "raise_to")

SYSTEM_PROMPT = (
    "You are Inkling, a six-seat no-limit hold'em player. "
    "Reason concisely inside a single think block using only the game state, "
    "the deterministic facts provided (hand category, draws, board texture, "
    "pot odds) and observations-only opponent notes; never invent numbers. "
    "End with exactly one strict JSON action: "
    '{"action": "fold"|"check"|"call"|"raise_to", "amount": <int or null>}. '
    "amount must be null for fold, check and call (call pays the supplied call "
    "amount implicitly). For raise_to, amount is the non-negative integer total "
    "bet on this street."
)

#: Session 003/005 mode-collapse guard: no single action class may exceed
#: this share of the dataset.
DEFAULT_MAX_CLASS_SHARE = 0.55

#: Reserved evaluation seeds that must never enter a training set: the
#: historical 41..80 reserved block and seed 901. Always enforced; extended
#: by the CLI ``--seed-blocklist`` / ``--seed-blocklist-file`` sealed lists.
DEFAULT_SEED_BLOCKLIST = frozenset(range(41, 81)) | {901}

MAX_OBSERVATIONS = 8
MAX_OBSERVATION_CHARS = 200

RANK_CHARS = "23456789TJQKA"
SUIT_CHARS = "cdhs"

#: Board size expected for each betting street (fail closed on mismatch).
_BOARD_SIZE_BY_STREET = {"preflop": 0, "flop": 3, "turn": 4, "river": 5}

#: Event kinds of the poker-lab ``Event`` enum (serde snake_case names).
_EVENT_KINDS = ("blind", "act", "board", "reveal", "refund", "award")

#: Tracker keys of poker-lab ``src/memory.rs`` (counts), whitelisted for HUD.
_TRACKER_KEYS = (
    "dealt",
    "preflop_opportunities",
    "showdowns",
    "postflop_bets_raises",
    "postflop_calls",
    "faced_postflop_bets",
    "folded_to_postflop_bets",
    "faced_river_bets",
    "folded_to_river_bets",
)

_HUD_KEYS = (
    "hands",
    "window",
    "vpip",
    "pfr",
    "three_bet",
    "cbet_flop",
    "fold_to_cbet",
    "aggression",
    "wt_sd",
) + _TRACKER_KEYS

# ---------------------------------------------------------------------------
# Deterministic card / hand facts
# ---------------------------------------------------------------------------


def parse_card(token: Any) -> tuple[int, int] | None:
    """Parse one card into ``(rank, suit_index)`` or ``None``.

    Accepts the poker-lab string form (``"Ah"``, ``"Tc"``, ``"10d"``) and the
    integer form 0..51 used by ``poker_lab::cards::Card`` where
    ``rank = value % 13 + 2`` and ``suit = value / 13`` in cdhs order.
    """
    if isinstance(token, bool) or token is None:
        return None
    if isinstance(token, int):
        if 0 <= token <= 51:
            return (token % 13 + 2, token // 13)
        return None
    if not isinstance(token, str):
        return None
    text = token.strip().lower()
    if text.startswith("10"):
        text = "t" + text[2:]
    if len(text) != 2:
        return None
    rank_char, suit_char = text[0], text[1]
    if rank_char not in RANK_CHARS.lower() or suit_char not in SUIT_CHARS:
        return None
    return (RANK_CHARS.lower().index(rank_char) + 2, SUIT_CHARS.index(suit_char))


def card_token(rank: int, suit: int) -> str:
    """Render ``(rank, suit_index)`` back into the ``"Ah"`` string form."""
    return f"{RANK_CHARS[rank - 2]}{SUIT_CHARS[suit]}"


def _cards_from(values: Any) -> list[tuple[int, int]]:
    """Parse a list of card tokens/ints, dropping anything unparseable."""
    if not isinstance(values, (list, tuple)):
        return []
    return [card for card in (parse_card(v) for v in values) if card is not None]


_CATEGORY_NAMES = (
    "high_card",
    "pair",
    "two_pair",
    "trips",
    "straight",
    "flush",
    "full_house",
    "quads",
    "straight_flush",
)


def _score5(cards5: Sequence[tuple[int, int]]) -> tuple[int, tuple[int, ...]]:
    """Score exactly five cards into ``(category_index, tiebreak)``."""
    ranks = sorted((c[0] for c in cards5), reverse=True)
    flush = len({c[1] for c in cards5}) == 1
    distinct = sorted({c[0] for c in cards5}, reverse=True)
    straight_high = None
    if len(distinct) == 5:
        if distinct[0] - distinct[4] == 4:
            straight_high = distinct[0]
        elif tuple(distinct) == (14, 5, 4, 3, 2):  # wheel A-2-3-4-5
            straight_high = 5
    counts: dict[int, int] = {}
    for r in ranks:
        counts[r] = counts.get(r, 0) + 1
    groups = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
    if straight_high is not None and flush:
        return (8, (straight_high,))
    if groups[0][1] == 4:
        return (7, (groups[0][0], groups[1][0]))
    if groups[0][1] == 3 and groups[1][1] == 2:
        return (6, (groups[0][0], groups[1][0]))
    if flush:
        return (5, tuple(ranks))
    if straight_high is not None:
        return (4, (straight_high,))
    if groups[0][1] == 3:
        return (3, (groups[0][0],) + tuple(r for r in ranks if r != groups[0][0]))
    if groups[0][1] == 2 and groups[1][1] == 2:
        kicker = [r for r in ranks if r != groups[0][0] and r != groups[1][0]]
        return (2, (groups[0][0], groups[1][0], kicker[0]))
    if groups[0][1] == 2:
        return (1, (groups[0][0],) + tuple(r for r in ranks if r != groups[0][0]))
    return (0, tuple(ranks))


def hand_category(cards: Sequence[tuple[int, int]]) -> dict[str, Any] | None:
    """Best five-card category among 5-7 distinct cards, deterministic.

    Repeated cards are rejected (``None``) instead of hallucinating pairs or
    trips from a duplicated token, matching ``poker_lab::cards`` validation.
    """
    if not (5 <= len(cards) <= 7):
        return None
    if len(set(cards)) != len(cards):
        return None
    best = max(_score5(list(combo)) for combo in itertools.combinations(cards, 5))
    return {"category": _CATEGORY_NAMES[best[0]], "tiebreak": list(best[1])}


def _has_straight(mask: int) -> bool:
    """True when the rank bitmask holds five consecutive ranks (ace high or low)."""
    if (mask >> 14) & 1:
        mask |= 1 << 1  # the ace also plays low
    return any(((mask >> low) & 0b11111) == 0b11111 for low in range(1, 11))


def draw_facts(hole: Sequence[tuple[int, int]], board: Sequence[tuple[int, int]]) -> dict[str, Any]:
    """Flush and straight draw facts on the flop and turn, attributed to hero.

    Mirrors ``src/scaffold.rs::draws``: a draw counts only when hero's hole
    cards contribute to it, a made straight is never reported as a draw, and
    the straight draw is ``open_ended`` when two or more distinct ranks
    complete a straight (``gutshot`` for exactly one). Board-only draws are
    never attributed to hero.
    """
    result: dict[str, Any] = {
        "flush_draw": False,
        "straight_draw": "none",
        "backdoor_flush": False,
    }
    if len(hole) != 2 or len(board) not in (3, 4):
        return result
    combined = list(hole) + list(board)
    if len(set(combined)) != len(combined):
        return result

    mine = 0
    for rank, _ in combined:
        mine |= 1 << rank
    table = 0
    for rank, _ in board:
        table |= 1 << rank

    if not _has_straight(mine):
        completing = [
            rank
            for rank in range(2, 15)
            if _has_straight(mine | (1 << rank)) and not _has_straight(table | (1 << rank))
        ]
        if len(completing) >= 2:
            result["straight_draw"] = "open_ended"
        elif len(completing) == 1:
            result["straight_draw"] = "gutshot"

    for suit in range(4):
        suited = sum(1 for _, card_suit in combined if card_suit == suit)
        hole_has_suit = any(card_suit == suit for _, card_suit in hole)
        if not hole_has_suit:
            continue
        if suited == 4:
            result["flush_draw"] = True
        if suited == 3 and len(board) == 3:
            result["backdoor_flush"] = True
    return result


def board_facts(board: Sequence[tuple[int, int]]) -> dict[str, Any]:
    """Deterministic board texture facts."""
    facts: dict[str, Any] = {"board_n": len(board)}
    if not board:
        facts.update({"board_paired": False, "board_suit_max": 0, "board_run": 0})
        return facts
    ranks = [r for r, _ in board]
    suits = [s for _, s in board]
    distinct = sorted(set(ranks))
    if 14 in distinct:
        distinct = [1] + distinct  # ace-low runs count too
    run = best_run = 1
    for prev, cur in zip(distinct, distinct[1:]):
        run = run + 1 if cur - prev == 1 else 1
        best_run = max(best_run, run)
    suit_counts = {s: suits.count(s) for s in set(suits)}
    facts.update(
        {
            "board_paired": len(set(ranks)) < len(ranks),
            "board_suit_max": max(suit_counts.values()),
            "board_run": best_run,
        }
    )
    return facts


def pot_odds_facts(pot: Any, to_call: Any) -> dict[str, Any]:
    """Pot odds for calling ``to_call`` into ``pot``; empty when inputs missing."""
    if not isinstance(pot, (int, float)) or not isinstance(to_call, (int, float)):
        return {}
    if isinstance(pot, bool) or isinstance(to_call, bool):
        return {}
    if pot < 0 or to_call < 0:
        return {}
    pot_i, call_i = int(pot), int(to_call)
    if call_i <= 0:
        return {
            "pot": pot_i,
            "to_call": call_i,
            "pot_odds": None,
            "breakeven_equity_pct": 0.0,
        }
    odds = call_i / (pot_i + call_i)
    return {
        "pot": pot_i,
        "to_call": call_i,
        "pot_odds": round(odds, 4),
        "breakeven_equity_pct": round(odds * 100, 2),
    }


def build_deterministic_facts(
    hole: Sequence[tuple[int, int]],
    board: Sequence[tuple[int, int]],
    pot: Any = None,
    to_call: Any = None,
) -> dict[str, Any]:
    """Grounded deterministic facts computed from parsed cards and amounts.

    ``available`` lists exactly which fact groups were grounded, so the
    reasoning trace can only cite facts that were actually computed.
    Draw facts are top-level keys and are listed under ``available`` as
    ``"draws"`` (flop and turn only).
    """
    facts: dict[str, Any] = {"available": []}
    combined = list(hole) + list(board)
    if len(hole) == 2 and len(board) >= 3:
        category = hand_category(combined)
        if category is not None:
            facts["hand_category"] = category["category"]
            facts["hand_tiebreak"] = category["tiebreak"]
            facts["available"].append("hand_category")
    if len(hole) == 2 and len(board) in (3, 4):
        facts.update(draw_facts(hole, board))
        facts["available"].append("draws")
    if board:
        facts.update(board_facts(board))
        facts["available"].append("board_texture")
    odds = pot_odds_facts(pot, to_call)
    if odds:
        facts.update(odds)
        facts["available"].append("pot_odds")
    return facts


# ---------------------------------------------------------------------------
# Stage 2A prompt parsing: card mentions, section cues, amounts
# ---------------------------------------------------------------------------

#: Short poker-lab / PokerBench card tokens. Case-sensitive so that English
#: words such as "as" or "ah" are never read as cards.
_SHORT_CARD_RE = re.compile(r"(?<![A-Za-z0-9])(10|[2-9TJQKA])([cdhs])(?![A-Za-z0-9])")

#: English card names, e.g. "Ace of Spades", "Ten of Hearts", "10 of Clubs".
_WORD_CARD_RE = re.compile(
    r"\b(two|deuce|three|four|five|six|seven|eight|nine|ten|jack|queen|king|ace|10|[2-9])"
    r"\s+of\s+(spades?|hearts?|diamonds?|clubs?)\b",
    re.IGNORECASE,
)
_RANK_WORDS = {
    "two": "2",
    "deuce": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "T",
    "10": "T",
    "jack": "J",
    "queen": "Q",
    "king": "K",
    "ace": "A",
}
_SUIT_WORDS = {"spade": "s", "heart": "h", "diamond": "d", "club": "c"}

#: Hole-card section cues ("Hero holds", "You hold", "your hand").
_HOLE_CUE_RE = re.compile(
    r"\b(?:hero\s+)?(?:holds?|holding|held|hole|your\s+hand|you\s+have|you\s+hold)\b",
    re.IGNORECASE,
)
#: Board section cues ("Flop:", "the board is", "River").
_BOARD_CUE_RE = re.compile(r"\b(?:flop|turn|river|board)\b", re.IGNORECASE)
#: Preflop mentions neutralise the "flop" inside "Pre-Flop" / "Preflop".
_PREFLOP_RE = re.compile(r"\bpre[\s-]?flop\b", re.IGNORECASE)
#: A sentence break stops a cue from labelling cards after it.
_SENTENCE_BREAK_RE = re.compile(r"[.;!?\n]")



def _card_mentions(text: str) -> list[tuple[int, int, tuple[int, int]]]:
    """All card mentions in ``text`` as ``(start, end, card)``, no overlaps."""
    found: list[tuple[int, int, tuple[int, int]]] = []
    for match in _SHORT_CARD_RE.finditer(text):
        card = parse_card(match.group(1) + match.group(2))
        if card is not None:
            found.append((match.start(), match.end(), card))
    for match in _WORD_CARD_RE.finditer(text):
        rank_char = _RANK_WORDS.get(match.group(1).lower(), match.group(1))
        suit_char = _SUIT_WORDS[match.group(2).lower().rstrip("s")]
        card = parse_card(rank_char + suit_char)
        if card is not None:
            found.append((match.start(), match.end(), card))
    found.sort()
    kept: list[tuple[int, int, tuple[int, int]]] = []
    last_end = -1
    for start, end, card in found:
        if start < last_end:
            continue  # overlapping span (should not happen; keep the first)
        kept.append((start, end, card))
        last_end = end
    return kept


def _label_mentions(
    text: str, mentions: Sequence[tuple[int, int, tuple[int, int]]]
) -> list[tuple[tuple[int, int], str | None]]:
    """Attach each card's section label from the nearest qualifying cue."""
    cues: list[tuple[int, int, str]] = [
        (m.start(), m.end(), "hole") for m in _HOLE_CUE_RE.finditer(text)
    ]
    preflop_spans = [(m.start(), m.end()) for m in _PREFLOP_RE.finditer(text)]
    for match in _BOARD_CUE_RE.finditer(text):
        if any(start <= match.start() < end for start, end in preflop_spans):
            continue
        cues.append((match.start(), match.end(), "board"))
    cues.sort()
    labelled: list[tuple[tuple[int, int], str | None]] = []
    for start, _end, card in mentions:
        label: str | None = None
        for _cue_start, cue_end, cue_label in cues:
            if cue_end > start:
                continue
            # Only the latest cue in the same sentence labels this card.
            if not _SENTENCE_BREAK_RE.search(text, cue_end, start):
                label = cue_label
        labelled.append((card, label))
    return labelled


def split_cards_from_text(text: str) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Split prompt cards into ``(hole, board)`` with deterministic rules.

    * Repeated card mentions are deduplicated (first occurrence wins), so the
      hole and board sets can never overlap.
    * Section cues decide the hole cards before positional fallback:
      ``hold/holding/hole/your hand`` marks hero's cards; ``flop/turn/river/
      board`` marks board cards. A sentence break stops a cue from labelling
      later cards.
    * Hero's hole cards are the first two hole-labelled cards; otherwise the
      first two cards that are not board-labelled. Every remaining card is
      board, in order of appearance.
    * Both token forms (``Ah``, ``10d``) and English names (``Ace of Spades``)
      are accepted.

    Board sizes are validated by the caller (0, 3, 4 or 5 cards).
    """
    unique: list[tuple[int, int, tuple[int, int]]] = []
    seen: set[tuple[int, int]] = set()
    for start, end, card in _card_mentions(text):
        if card in seen:
            continue
        seen.add(card)
        unique.append((start, end, card))
    labelled = _label_mentions(text, unique)

    hole_labelled = [card for card, label in labelled if label == "hole"]
    if len(hole_labelled) >= 2:
        hole = hole_labelled[:2]
    else:
        hole = list(hole_labelled)
        for card, label in labelled:
            if len(hole) == 2:
                break
            if label != "board" and card not in hole:
                hole.append(card)
    board = [card for card, _ in labelled if card not in hole]
    return hole, board


def extract_cards_from_text(text: str) -> list[tuple[int, int]]:
    """All distinct card mentions in ``text``, in order of first appearance."""
    ordered: list[tuple[int, int]] = []
    for _start, _end, card in _card_mentions(text):
        if card not in ordered:
            ordered.append(card)
    return ordered


_AMOUNT_POT_RE = re.compile(
    r"\bpot\s+(?:size\s+is\s+|size\s+of\s+|is\s+|of\s+|size\s+)?([\d,]+(?:\.\d+)?)",
    re.IGNORECASE,
)
_AMOUNT_CALL_RE = re.compile(r"\bto call\s+([\d,]+(?:\.\d+)?)", re.IGNORECASE)


def extract_amounts_from_text(text: str) -> tuple[int | None, int | None]:
    """Deterministic pot/to_call extractor supporting PokerBench 'pot size is X.0 chips'."""
    pot = to_call = None
    pot_match = _AMOUNT_POT_RE.search(text)
    if pot_match:
        pot = int(round(float(pot_match.group(1).replace(",", ""))))
    call_match = _AMOUNT_CALL_RE.search(text)
    if call_match:
        to_call = int(round(float(call_match.group(1).replace(",", ""))))
    return pot, to_call


# ---------------------------------------------------------------------------
# Deterministic deal reconstruction (poker-lab SplitMix64)
# ---------------------------------------------------------------------------

_MASK64 = (1 << 64) - 1


class _SplitMix64:
    """Port of ``poker_lab::cards::Rng`` (versioned, portable SplitMix64)."""

    def __init__(self, seed: int) -> None:
        self.state = seed & _MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & _MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        return z ^ (z >> 31)

    def below(self, bound: int) -> int:
        """Unbiased draw in ``0..bound`` (``n.wrapping_neg() % n`` rejection)."""
        threshold = ((1 << 64) - bound) % bound
        while True:
            value = self.next_u64()
            if value >= threshold:
                return value % bound


def _shuffled_deck(seed: int) -> list[int]:
    """The engine's deck for ``seed``: Fisher-Yates over 0..51 from SplitMix64."""
    cards = list(range(52))
    rng = _SplitMix64(seed)
    for index in range(51, 0, -1):
        other = rng.below(index + 1)
        cards[index], cards[other] = cards[other], cards[index]
    return cards


def reconstruct_holes(
    seed: int, seat_count: int, button: int
) -> list[list[tuple[int, int]]]:
    """Hole cards of every seat, dealt exactly as ``poker_lab`` deals them.

    Cards are popped from the end of the shuffled deck, two rounds, starting
    left of the button. Verified against the Reveal events and PlayerView
    holes of recorded hands; the engine deals this way, so the result is
    deterministic from ``seed``, ``seat_count`` and ``button`` alone.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= _MASK64:
        raise ValueError(f"seed must be a u64 integer, got {seed!r}")
    if not 2 <= seat_count <= 6:
        raise ValueError(f"seat_count must be 2..6, got {seat_count}")
    if not 0 <= button < seat_count:
        raise ValueError(f"button {button} outside 0..{seat_count - 1}")
    deck = _shuffled_deck(seed)
    holes: list[list[tuple[int, int]]] = [[] for _ in range(seat_count)]
    for _round in (0, 1):
        for offset in range(1, seat_count + 1):
            seat = (button + offset) % seat_count
            card = parse_card(deck.pop())
            holes[seat].append(card)
    return [list(pair) for pair in holes]


# ---------------------------------------------------------------------------
# policy.v1 example construction
# ---------------------------------------------------------------------------


def map_action_to_policy(action: PokerAction) -> tuple[str, int | None] | None:
    """Map a parsed source action onto the strict policy.v1 action schema.

    ``fold``/``check``/``call`` always map to ``amount=None``: poker-lab
    requires ``{"action": "call", "amount": null}`` (an explicit call amount
    is an illegal model fault unless ``normalize_call_amount`` is enabled).
    ``bet``/``raise``/``all_in`` become ``raise_to`` with a non-negative
    integer total. A raise with no size, a non-integer size (no rounding), or
    an unknown action returns ``None``.
    """
    kind = action.type
    if kind in ("fold", "check", "call"):
        return (kind, None)
    if kind in ("bet", "raise", "all_in", "raise_to"):
        if action.amount is None:
            return None
        amount = float(action.amount)
        if not amount.is_integer() or amount <= 0:
            return None
        return ("raise_to", int(amount))
    return None


def validate_action_dict(action: str, amount: int | None) -> None:
    """Enforce the strict policy.v1 action schema; raise ``ValueError``.

    ``fold``, ``check`` and ``call`` must carry ``amount=None``. ``raise_to``
    must carry a non-negative integer (bools are rejected).
    """
    if action not in ACTION_CLASSES:
        raise ValueError(
            f"invalid action {action!r}; expected one of {ACTION_CLASSES}"
        )
    if action == "raise_to":
        if isinstance(amount, bool) or not isinstance(amount, int):
            raise ValueError("raise_to requires an integer amount")
        if amount < 0:
            raise ValueError(f"raise_to amount must be non-negative, got {amount}")
        return
    if amount is not None:
        raise ValueError(f"{action} must carry amount=null, got {amount!r}")


def build_policy_v1_example(
    game_state: dict[str, Any],
    facts: dict[str, Any],
    think: str,
    action: str,
    amount: int | None,
    hud: dict[str, Any] | None = None,
    observations: Sequence[str] | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble one standardized policy.v1 chat SFT example.

    The assistant answer is a single concise think block followed by the
    strict final JSON action object. The ``messages`` list is the Tinker
    ``chat_sl`` format (system, user, assistant).
    """
    validate_action_dict(action, amount)
    payload: dict[str, Any] = {
        "schema": POLICY_SCHEMA,
        "game_state": game_state,
        "facts": facts,
    }
    if hud:
        payload["hud"] = hud
    if observations:
        payload["observations"] = list(observations)
    final_json = json.dumps(
        {"action": action, "amount": amount}, separators=(",", ":")
    )
    assistant_text = THINK_OPEN + think.strip() + THINK_CLOSE + "\n" + final_json
    user_text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    example: dict[str, Any] = {
        "system": SYSTEM_PROMPT,
        "user": user_text,
        "assistant": assistant_text,
        "action": action,
        "amount": amount,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ],
    }
    if meta:
        example["meta"] = dict(meta)
    return example


_THINK_BLOCK_RE = re.compile(
    re.escape(THINK_OPEN) + r"(.*?)" + re.escape(THINK_CLOSE),
    re.IGNORECASE | re.DOTALL,
)


def verify_example_consistency(
    assistant: str,
    expected_action: str,
    expected_amount: int | None,
) -> bool:
    """Check that a CoT example's final action equals the expected action.

    The think block is stripped, then the remaining body must be the strict
    policy.v1 JSON object ``{"action": ..., "amount": ...}`` (a plain-text
    final answer is still accepted as a fallback through the harness's
    ``parse_action_label``). A mismatch means an internal generation bug and
    must abort a strict 100%-consistent build.
    """
    body = _THINK_BLOCK_RE.sub("", assistant).strip()
    if body.startswith("{"):
        final: Any = None
        try:
            final = json.loads(body)
        except json.JSONDecodeError:
            final = None
        if isinstance(final, dict):
            action = final.get("action")
            amount = final.get("amount")
            if action != expected_action:
                return False
            if amount is None or expected_amount is None:
                return amount == expected_amount
            return (
                isinstance(amount, (int, float))
                and not isinstance(amount, bool)
                and abs(amount - expected_amount) < 1e-6
            )
    _, action_text = extract_reasoning_and_action(assistant)
    pred = parse_action_label(action_text)
    mapped = map_action_to_policy(pred.primary)
    if mapped is None:
        return False
    action, amount = mapped
    if action != expected_action:
        return False
    if amount is None or expected_amount is None:
        return amount == expected_amount
    return abs(amount - expected_amount) < 1e-6


# ---------------------------------------------------------------------------
# Stage 2A - PokerBench GTO cold-start rows
# ---------------------------------------------------------------------------

_SIZING_RE = re.compile(r"\b(?:bet|raise)\s*(\d+(?:\.\d+)?)\s*(%|x)?", re.IGNORECASE)


def _board_matches_street(street: str, board_size: int) -> bool:
    """Board size must match a known street; unknown streets accept any legal size."""
    if street in _BOARD_SIZE_BY_STREET:
        return board_size == _BOARD_SIZE_BY_STREET[street]
    return board_size in (0, 3, 4, 5)


def _resolve_gold_action(
    norm: dict[str, Any], pot: Any, to_call: Any
) -> tuple[PokerAction | None, str | None]:
    """Resolve the gold action to absolute chips, or explain why it is unusable.

    Absolute sizes ("Bet 75") pass through. Relative sizes are resolved only
    when the result is an exact integer: ``N%`` is N percent of the pot, and
    ``Nx`` is N times the amount to call (the bet being faced). Anything else
    (no pot or to-call, a non-integer result, a mixed frequency label with a
    bet/raise primary) is skipped rather than rounded.
    """
    gold_type = norm["_primary_action_type"]
    amount = norm["_primary_amount"]
    if gold_type not in ("bet", "raise"):
        return PokerAction(gold_type, amount), None
    if norm["_is_mixed"]:
        return None, "unusable mixed frequency label with a bet/raise primary"
    match = _SIZING_RE.search(norm["_raw_action"])
    unit = (match.group(2) or "").lower() if match else ""
    if unit == "%":
        if not _is_number(pot) or pot <= 0:
            return None, "unusable pot-percent sizing without a known pot"
        chips = float(pot) * float(amount) / 100.0
    elif unit == "x":
        if not _is_number(to_call) or to_call <= 0:
            return None, "unusable multiple sizing without a known amount to call"
        chips = float(to_call) * float(amount)
    else:
        return PokerAction(gold_type, amount), None
    if abs(chips - round(chips)) > 1e-9:
        return None, f"unusable relative sizing {norm['_raw_action']!r}: non-integer chips"
    return PokerAction(gold_type, int(round(chips))), None


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _cot_2a(
    street: str,
    facts: dict[str, Any],
    hole_tokens: Sequence[str],
    board_tokens: Sequence[str],
    action: str,
    amount: int | None,
) -> str:
    """Concise, deterministic reasoning citing only grounded facts."""
    parts: list[str] = []
    hole_text = " ".join(hole_tokens) if hole_tokens else "cards unparsed"
    board_text = " on board " + " ".join(board_tokens) if board_tokens else ""
    parts.append(f"Street {street}; holding {hole_text}{board_text}.")
    if "hand_category" in facts:
        parts.append(f"Best five-card hand: {facts['hand_category']}.")
    if "draws" in facts.get("available", ()):
        parts.append(_draw_sentence(facts))
    if "board_paired" in facts:
        parts.append(
            f"Board texture: paired={facts['board_paired']}, "
            f"max_suited={facts['board_suit_max']}, run={facts['board_run']}."
        )
    if facts.get("pot_odds") is not None:
        parts.append(
            f"Calling {facts['to_call']} into {facts['pot']} needs "
            f"{facts['breakeven_equity_pct']}% equity."
        )
    if amount is None:
        parts.append(f"The GTO solution for this spot is {action}.")
    else:
        parts.append(f"The GTO solution for this spot is {action} to {amount}.")
    return " ".join(parts)


def _draw_sentence(facts: dict[str, Any]) -> str:
    return (
        f"Draws: flush_draw={facts['flush_draw']}, "
        f"straight_draw={facts['straight_draw']}, "
        f"backdoor_flush={facts['backdoor_flush']}."
    )


def convert_stage2a_row(row: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Convert one PokerBench train row into a policy.v1 example.

    Returns ``(example, None)`` on success and ``(None, reason)`` when the
    row is unusable (unparseable, unknown action, unsized or unresolvable
    raise, card layout that does not form a hold'em spot). The reasoning
    trace's final action is strictly verified against the ground-truth GTO
    action; a mismatch aborts the build via ``ValueError``.
    """
    try:
        prompt = extract_prompt(row)
        norm = normalize_row(row)
    except ValueError as exc:
        return None, f"unparseable row: {exc}"
    street = norm["_street"]
    hole, board = split_cards_from_text(prompt)
    if len(hole) != 2:
        return None, "hero hole cards not parsed"
    if not _board_matches_street(street, len(board)):
        return None, f"board size {len(board)} does not match street {street}"

    pot, to_call = row.get("pot"), row.get("to_call")
    if pot is None or to_call is None:
        text_pot, text_call = extract_amounts_from_text(prompt)
        pot = text_pot if pot is None else pot
        to_call = text_call if to_call is None else to_call

    gold, reason = _resolve_gold_action(norm, pot, to_call)
    if reason is not None:
        return None, reason
    mapped = map_action_to_policy(gold) if gold is not None else None
    if mapped is None:
        return None, f"unusable gold action {norm['_raw_action']!r}"
    action, amount = mapped

    facts = build_deterministic_facts(hole, board, pot, to_call)
    hole_tokens = [card_token(r, s) for r, s in hole]
    board_tokens = [card_token(r, s) for r, s in board]
    game_state = {
        "street": street,
        "spot": " ".join(prompt.split()),
        "hero_cards": hole_tokens,
        "board": board_tokens,
        "pot": pot,
        "to_call": to_call,
    }
    think = _cot_2a(street, facts, hole_tokens, board_tokens, action, amount)
    example = build_policy_v1_example(
        game_state,
        facts,
        think,
        action,
        amount,
        meta={
            "source": "pokerbench_train",
            "street": street,
            "prompt_sha256": norm["_prompt_sha256"],
        },
    )
    if not verify_example_consistency(example["assistant"], action, amount):
        raise ValueError(
            "CoT/action consistency verification failed for prompt "
            f"{norm['_prompt_sha256']}; aborting a strict 100%-consistent build"
        )
    return example, None


# ---------------------------------------------------------------------------
# Stage 2B - Rust poker-lab session records
# ---------------------------------------------------------------------------


def normalize_street(value: Any) -> str | None:
    """Normalize a poker-lab street value to one of the four betting streets."""
    if not isinstance(value, str):
        return None
    lowered = value.strip().lower()
    return lowered if lowered in STREETS else None


def iter_records(path: str | Path) -> Iterator[Any]:
    """Yield records from a JSONL / .jsonl.gz file (or a whole-file JSON doc).

    JSONL is the primary format. Each line is either a JSON object (a hand
    record or a decision row) or a JSON array (a seat trace: the PlayerViews of
    one hand from ``seat-{i}.jsonl``). A single JSON object holding a ``hands``
    array (the lab's pretty-printed session format) or a bare JSON array of
    objects is also accepted.
    """
    path = Path(path)
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            text = handle.read()
    else:
        text = path.read_text(encoding="utf-8")
    stripped = text.strip()
    if not stripped:
        return
    if stripped[0] in "[{":
        try:
            whole = json.loads(stripped)
        except json.JSONDecodeError:
            whole = None
        if isinstance(whole, list):
            if _looks_like_trace(whole):
                yield whole
                return
            for item in whole:
                if isinstance(item, dict):
                    yield item
            return
        if isinstance(whole, dict):
            hands = whole.get("hands")
            if isinstance(hands, list):
                for item in hands:
                    if isinstance(item, dict):
                        yield item
                return
            yield whole
            return
    for line_number, line in enumerate(stripped.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSONL line ({exc})") from exc
        if not isinstance(record, (dict, list)):
            raise ValueError(f"{path}:{line_number}: expected a JSON object or array")
        yield record


def _looks_like_trace(items: list[Any]) -> bool:
    """A PlayerView array: non-empty dicts that carry ``hole`` and ``history``."""
    return bool(items) and all(
        isinstance(item, dict) and "hole" in item and "history" in item for item in items
    )


def _event_kind_payload(event: Any) -> tuple[str, dict[str, Any]] | None:
    """Read one poker-lab event in either serde form.

    The real engine uses internally tagged events, ``{"event": "act", ...}``
    (``src/engine.rs``). Externally tagged ``{"Act": {...}}`` fixtures are also
    accepted. Unknown shapes return ``None``.
    """
    if not isinstance(event, dict):
        return None
    tag = event.get("event")
    if isinstance(tag, str):
        kind = tag.strip().lower()
        if kind not in _EVENT_KINDS:
            return None
        return kind, {key: value for key, value in event.items() if key != "event"}
    if len(event) == 1:
        ((key, payload),) = event.items()
        if isinstance(payload, dict) and key.strip().lower() in _EVENT_KINDS:
            return key.strip().lower(), payload
    return None


def _iter_events(events: Iterable[Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    for event in events:
        parsed = _event_kind_payload(event)
        if parsed is not None:
            yield parsed


def _action_from_value(value: Any) -> tuple[str, int | None] | None:
    """Read a lab action value: ``{"type": ...}``, ``{"action": ...}`` or a string."""
    if isinstance(value, str):
        kind, amount = value.strip().lower(), None
    elif isinstance(value, dict):
        kind = value.get("type") or value.get("action")
        amount = value.get("amount")
        if not isinstance(kind, str):
            return None
        kind = kind.strip().lower()
        if amount is not None and not _is_number(amount):
            return None
    else:
        return None
    return map_action_to_policy(PokerAction(kind, amount))


def resolve_hero_seat(record: dict[str, Any], hero_seat: int | None = None) -> int:
    """Hero seat: explicit argument, else the record's ``model_seat``, else 0."""
    if hero_seat is not None:
        return int(hero_seat)
    model_seat = record.get("model_seat")
    if isinstance(model_seat, int) and not isinstance(model_seat, bool):
        return model_seat
    return 0


def _apply_decision_guard(
    decisions: Sequence[Any] | None, position: int, seat: int
) -> dict[str, Any] | None:
    """The decision aligned with Act number ``position``, checked for consistency."""
    if decisions is None or position >= len(decisions):
        return None
    decision = decisions[position]
    if not isinstance(decision, dict):
        return None
    if decision.get("seat") is not None and decision.get("seat") != seat:
        raise ValueError(
            f"decision {position} is for seat {decision.get('seat')} but the Act event is for seat {seat}"
        )
    return decision


def flatten_hand_record(
    record: dict[str, Any], hero_seat: int | None = None
) -> list[dict[str, Any]]:
    """Replay a lab hand record's events into hero decision rows.

    Deterministically reconstructs street, board, pot, to-call and hero hole
    cards at each hero decision:

    * hero hole cards come from the seed (``reconstruct_holes``) when the
      record has ``seed``, ``initial_stacks`` and ``button``; otherwise from
      Reveal events seen earlier in the replay (fixtures only, since the real
      engine reveals after the decisions);
    * a Board event carries cumulative cards (3 on the flop, 4 on the turn,
      5 on the river): cards replace the board when 3 or more are given, and a
      single card is appended as an incremental fixture;
    * ``call`` adds at most the remaining stack when ``initial_stacks`` is
      present, matching ``Hand::act``;
    * a decision whose ``error`` is set (a fallback applied after an illegal or
      failed model reply) still moves the state but is not trained on.

    Records without events fall back to their ``decisions`` list with
    passthrough state.
    """
    hero = resolve_hero_seat(record, hero_seat)
    seed = record.get("seed")
    events = record.get("events")
    decisions = record.get("decisions")
    decision_list = decisions if isinstance(decisions, list) else None
    if isinstance(events, list) and events:
        return _flatten_events(record, hero, seed, events, decision_list)
    return _flatten_decision_fallback(record, hero, seed, decision_list)


def _flatten_events(
    record: dict[str, Any],
    hero: int,
    seed: Any,
    events: Sequence[Any],
    decisions: Sequence[Any] | None,
) -> list[dict[str, Any]]:
    stacks = record.get("initial_stacks")
    button = record.get("button")
    has_stacks = (
        isinstance(stacks, list)
        and 2 <= len(stacks) <= 6
        and all(_is_number(s) for s in stacks)
    )
    hole: list[tuple[int, int]] = []
    if (
        isinstance(seed, int)
        and not isinstance(seed, bool)
        and has_stacks
        and isinstance(button, int)
        and not isinstance(button, bool)
        and 0 <= button < len(stacks)
    ):
        dealt = reconstruct_holes(seed, len(stacks), button)
        hole = dealt[hero] if hero < len(dealt) else []

    rows: list[dict[str, Any]] = []
    board: list[tuple[int, int]] = []
    street = "preflop"
    committed: dict[int, int] = {}  # chips in the pot this betting round
    paid: dict[int, int] = {}  # total chips each seat has put in
    pot_total = 0
    act_position = 0

    def to_call_for(seat: int) -> int:
        bet = max(committed.values()) if committed else 0
        owed = max(0, bet - committed.get(seat, 0))
        if has_stacks and 0 <= seat < len(stacks):  # type: ignore[arg-type]
            # A call is capped at the caller's remaining stack (Hand::act).
            remaining = stacks[seat] - paid.get(seat, 0)  # type: ignore[index]
            owed = min(owed, max(0, remaining))
        return owed

    for kind, payload in _iter_events(events):
        if kind == "reveal":
            if payload.get("seat") == hero and not hole:
                cards = _cards_from(payload.get("cards"))
                if len(cards) == 2:
                    hole = cards
        elif kind == "board":
            street = normalize_street(payload.get("street")) or street
            cards = _cards_from(payload.get("cards"))
            if len(cards) >= 3:
                board = cards  # cumulative board, as the engine emits it
            else:
                board = board + cards  # incremental single-card fixture
            committed = {}  # a new betting round opens
        elif kind == "blind":
            seat = payload.get("seat")
            amount = payload.get("amount") or 0
            if isinstance(seat, int) and _is_number(amount):
                chips = int(amount)
                committed[seat] = committed.get(seat, 0) + chips
                paid[seat] = paid.get(seat, 0) + chips
                pot_total += chips
        elif kind == "act":
            seat = payload.get("seat")
            action = payload.get("action")
            if not isinstance(seat, int) or not isinstance(action, dict):
                act_position += 1
                continue
            decision = _apply_decision_guard(decisions, act_position, seat)
            act_position += 1
            skip_training = decision is not None and decision.get("error") is not None
            if seat == hero and not skip_training:
                rows.append(
                    {
                        "seed": seed,
                        "hero_seat": hero,
                        "street": street,
                        "hero_cards": [card_token(r, s) for r, s in hole],
                        "board": [card_token(r, s) for r, s in board],
                        "pot": pot_total,
                        "to_call": to_call_for(seat),
                        "action": action,
                    }
                )
            act_kind = action.get("type")
            act_amount = action.get("amount")
            if act_kind == "call":
                add = to_call_for(seat)
                committed[seat] = committed.get(seat, 0) + add
                paid[seat] = paid.get(seat, 0) + add
                pot_total += add
            elif act_kind == "raise_to" and _is_number(act_amount):
                previous = committed.get(seat, 0)
                add = max(0, int(act_amount) - previous)
                committed[seat] = previous + add
                paid[seat] = paid.get(seat, 0) + add
                pot_total += add
    return rows


def _flatten_decision_fallback(
    record: dict[str, Any],
    hero: int,
    seed: Any,
    decisions: Sequence[Any] | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for decision in decisions or []:
        if not isinstance(decision, dict) or decision.get("seat") != hero:
            continue
        if decision.get("error") is not None:
            continue  # fallback decision: never a training target
        applied = decision.get("applied")
        if isinstance(applied, dict) and len(applied) == 1:
            applied = next(iter(applied.values()))  # externally-tagged fallback
        rows.append(
            {
                "seed": seed,
                "hero_seat": hero,
                "street": normalize_street(record.get("street")) or "unknown",
                "hero_cards": record.get("hero_cards", []),
                "board": record.get("board", []),
                "pot": record.get("pot"),
                "to_call": record.get("to_call"),
                "action": applied,
            }
        )
    return rows


def flatten_trace_views(
    views: Sequence[Any],
    seed: int | None = None,
    decisions: Sequence[Any] | None = None,
) -> list[dict[str, Any]]:
    """Turn one hand's seat trace (a PlayerView array) into hero decision rows.

    ``seat-{i}.jsonl`` holds, per hand, the hero's PlayerView at each decision
    followed by a final view (``legal`` is null) whose ``history`` lists every
    public event. The hero's k-th Act in that history is the action taken at
    the k-th decision view. ``seed`` and ``decisions`` come from the paired
    evaluator record; without a seed the rows are emitted with ``seed=None``
    and are rejected downstream (the seed blocklist cannot be enforced).
    """
    if not isinstance(views, (list, tuple)) or not views:
        raise ValueError("trace must be a non-empty list of PlayerView objects")
    if not all(isinstance(view, dict) for view in views):
        raise ValueError("every trace entry must be a PlayerView object")
    hero = views[0].get("seat")
    if not isinstance(hero, int) or isinstance(hero, bool):
        raise ValueError("trace view without an integer seat")
    final_history = views[-1].get("history")
    if not isinstance(final_history, list):
        raise ValueError("final trace view lacks a history list")

    hero_acts: list[tuple[int, dict[str, Any]]] = []
    act_position = 0
    for kind, payload in _iter_events(final_history):
        if kind != "act":
            continue
        if payload.get("seat") == hero and isinstance(payload.get("action"), dict):
            hero_acts.append((act_position, payload["action"]))
        act_position += 1

    decision_views = list(views[:-1])
    if len(decision_views) != len(hero_acts):
        raise ValueError(
            f"trace has {len(decision_views)} decision views but {len(hero_acts)} hero actions"
        )
    rows: list[dict[str, Any]] = []
    for view, (position, action) in zip(decision_views, hero_acts):
        decision = _apply_decision_guard(decisions, position, hero)
        if decision is not None and decision.get("error") is not None:
            continue
        legal = view.get("legal") if isinstance(view.get("legal"), dict) else {}
        call_amount = legal.get("call")
        rows.append(
            {
                "seed": seed,
                "hero_seat": hero,
                "street": normalize_street(view.get("street")) or "unknown",
                "hero_cards": view.get("hole") or [],
                "board": view.get("board") or [],
                "pot": view.get("pot"),
                "to_call": call_amount if _is_number(call_amount) else 0,
                "action": action,
                "hud": view.get("completed_hand_stats"),
                "observations": view.get("private_notebook"),
            }
        )
    return rows


def expand_stage2b_rows(
    records: Iterable[Any], hero_seat: int | None = None
) -> Iterator[dict[str, Any]]:
    """Expand session records into decision-level rows.

    * hand records (``events``/``decisions``) are flattened into hero rows;
    * trace wrappers ``{"trace_views": [...], "seed": ..., "decisions": ...}``
      (built by ``run_build`` from a seat file plus its evaluator record) and
      bare PlayerView arrays are flattened via ``flatten_trace_views``;
    * already-flattened decision rows pass through unchanged.
    """
    for record in records:
        if isinstance(record, list):
            yield from flatten_trace_views(record)
        elif isinstance(record, dict):
            if "trace_views" in record:
                yield from flatten_trace_views(
                    record["trace_views"],
                    seed=record.get("seed"),
                    decisions=record.get("decisions"),
                )
            elif "events" in record or "decisions" in record:
                yield from flatten_hand_record(record, hero_seat)
            else:
                yield record
        else:
            raise ValueError("stage2b records must be JSON objects or trace arrays")


# ---------------------------------------------------------------------------
# HUD and observation sanitizing
# ---------------------------------------------------------------------------

_SEAT_KEY_RE = re.compile(r"^(?:seat[\s_-]*)?([0-5])$", re.IGNORECASE)
_ORACLE_RE = re.compile(
    r"(supplied by the experimenter|accurate descriptions of fixed policies"
    r"|\boracle\b|cheat[\s-]*sheet)",
    re.IGNORECASE,
)


def _seat_index(key: Any) -> int | None:
    if isinstance(key, bool):
        return None
    if isinstance(key, int):
        return key if 0 <= key <= 5 else None
    if isinstance(key, str):
        match = _SEAT_KEY_RE.match(key.strip())
        if match:
            return int(match.group(1))
    return None


def _flat_hud(hud: dict[str, Any]) -> dict[str, Any]:
    """Keep whitelisted sliding-window HUD stats: numbers only, rounded."""
    clean: dict[str, Any] = {}
    for key in _HUD_KEYS:
        if key not in hud:
            continue
        value = hud[key]
        if isinstance(value, bool) or not _is_number(value):
            continue
        if key in ("window",) + _TRACKER_KEYS and isinstance(value, int):
            clean[key] = value
        else:
            clean[key] = round(float(value), 4)
    return clean


def standardize_hud(hud: Any, hero_seat: int | None = None) -> dict[str, Any]:
    """Whitelisted, numeric HUD stats for the table (6-max aware).

    * A flat dict of stats (``{"vpip": 0.4, "window": 20}``) is cleaned as-is.
    * A per-seat dict (``{"seat_1": {...}}``, ``{"Seat 1": {...}}``, ``{1: {...}}``)
      or a per-seat list (one dict per seat, index = seat, or a ``seat`` key)
      returns ``{"seat_N": {...}}`` for each opponent. The hero's own seat is
      excluded because the exploit reasoning reads opponent profiles.

    Tracker keys (``dealt``, ``postflop_bets_raises``, ...) from
    ``src/memory.rs`` are kept as integer counts.
    """
    if isinstance(hud, list):
        entries: dict[int, Any] = {}
        for index, entry in enumerate(hud):
            if not isinstance(entry, dict):
                continue
            seat = _seat_index(entry.get("seat"))
            entries[seat if seat is not None else index] = entry
        return _per_seat_hud(entries, hero_seat)
    if isinstance(hud, dict):
        seat_entries = {
            _seat_index(key): value
            for key, value in hud.items()
            if _seat_index(key) is not None and isinstance(value, dict)
        }
        if seat_entries:
            return _per_seat_hud(seat_entries, hero_seat)
        return _flat_hud(hud)
    return {}


def _per_seat_hud(entries: dict[Any, Any], hero_seat: int | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for seat in sorted(k for k in entries if isinstance(k, int)):
        if not 0 <= seat <= 5 or seat == hero_seat:
            continue
        clean = _flat_hud(entries[seat]) if isinstance(entries[seat], dict) else {}
        if clean:
            out[f"seat_{seat}"] = clean
    return out


def sanitize_observations(notes: Any) -> list[str]:
    """Sanitize observations-only notes into bounded single lines.

    Accepts a list of strings or one newline-delimited string (the lab's
    ``private_notebook`` form). Blank and non-string entries are dropped.
    A block that carries the experimenter's oracle cheat sheet (its header
    "Opponent profiles supplied by the experimenter ..." or any oracle
    marker) is rejected in full, since its per-seat lines are the true policy
    descriptions and must never reach a training prompt.
    """
    if isinstance(notes, str):
        lines = notes.splitlines()
    elif isinstance(notes, (list, tuple)):
        lines = [line for note in notes if isinstance(note, str) for line in note.splitlines()]
    else:
        return []
    if any(_ORACLE_RE.search(line) for line in lines):
        return []
    clean: list[str] = []
    for line in lines:
        text = line.strip()
        if not text:
            continue
        clean.append(text[:MAX_OBSERVATION_CHARS])
        if len(clean) >= MAX_OBSERVATIONS:
            break
    return clean


def _describe_hud(hud: dict[str, Any]) -> str:
    """One human-readable clause for flat or per-seat HUD stats."""
    if not hud:
        return ""
    if all(isinstance(value, dict) for value in hud.values()):
        seats = []
        for seat_key in sorted(hud):
            stats = ", ".join(f"{k}={v}" for k, v in sorted(hud[seat_key].items()) if k != "window")
            seats.append(f"{seat_key} ({stats})")
        return "Opponent HUD " + "; ".join(seats) + "."
    stats = ", ".join(f"{k}={hud[k]}" for k in sorted(hud) if k != "window")
    window = hud.get("window")
    suffix = f" over the last {window} hands" if isinstance(window, int) else ""
    return f"Sliding-window HUD ({stats}){suffix}."


# ---------------------------------------------------------------------------
# Stage 2B conversion
# ---------------------------------------------------------------------------


def _cot_2b(
    street: str,
    facts: dict[str, Any],
    hole_tokens: Sequence[str],
    board_tokens: Sequence[str],
    hud: dict[str, Any],
    observations: Sequence[str],
    action: str,
    amount: int | None,
) -> str:
    """Concise exploitative reasoning referencing grounded facts, HUD and notes."""
    parts: list[str] = []
    hole_text = " ".join(hole_tokens) if hole_tokens else "cards unparsed"
    board_text = " on board " + " ".join(board_tokens) if board_tokens else ""
    parts.append(f"Street {street}; holding {hole_text}{board_text}.")
    if "hand_category" in facts:
        parts.append(f"Best five-card hand: {facts['hand_category']}.")
    if "draws" in facts.get("available", ()):
        parts.append(_draw_sentence(facts))
    if facts.get("pot_odds") is not None:
        parts.append(
            f"Calling {facts['to_call']} into {facts['pot']} needs "
            f"{facts['breakeven_equity_pct']}% equity."
        )
    described = _describe_hud(hud)
    if described:
        parts.append(described)
    if observations:
        parts.append(
            f"{len(observations)} observation(s) from earlier hands support this read."
        )
    if amount is None:
        parts.append(f"Exploitative plan: {action}.")
    else:
        parts.append(f"Exploitative plan: {action} to {amount}.")
    return " ".join(parts)


def _lab_spot(row: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Game state and spot key for one lab decision row (shared with leakage)."""
    street = normalize_street(row.get("street")) or "unknown"
    hole_tokens = [card_token(r, s) for r, s in _cards_from(row.get("hero_cards"))]
    board_tokens = [card_token(r, s) for r, s in _cards_from(row.get("board"))]
    game_state: dict[str, Any] = {
        "street": street,
        "hero_cards": hole_tokens,
        "board": board_tokens,
        "pot": row.get("pot"),
        "to_call": row.get("to_call"),
    }
    if row.get("hand_id") is not None:
        game_state["hand_id"] = row["hand_id"]
    # Spot identity for dedup/leakage: seed + hand + state. Two decisions in
    # different seeds are different training spots even with identical cards.
    spot_key = prompt_hash(
        json.dumps({"seed": row.get("seed"), **game_state}, sort_keys=True)
    )
    return game_state, spot_key


def convert_stage2b_row(
    row: dict[str, Any],
    extra_blocklist: Iterable[int] = (),
) -> tuple[dict[str, Any] | None, str | None]:
    """Convert one lab decision row into a policy.v1 example.

    The seed blocklist is always enforced (``DEFAULT_SEED_BLOCKLIST``) and
    extended by ``extra_blocklist`` (sealed lists from the CLI). Rows without
    a usable seed are rejected, because the blocklist cannot be checked.
    Rows without exactly two hero hole cards, or with a board that does not
    match the street, are rejected too.
    """
    blocklist = set(DEFAULT_SEED_BLOCKLIST) | set(extra_blocklist)
    seed = row.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        return None, "missing or invalid seed"
    if seed in blocklist:
        return None, f"seed {seed} is blocklisted (reserved for evaluation)"

    raw_action = row.get("action") if row.get("action") is not None else row.get("applied")
    mapped = _action_from_value(raw_action)
    if mapped is None:
        return None, f"unusable action {raw_action!r}"
    action, amount = mapped

    street = normalize_street(row.get("street")) or "unknown"
    hole = _cards_from(row.get("hero_cards"))
    board = _cards_from(row.get("board"))
    if len(hole) != 2:
        return None, "hero hole cards unknown"
    if not _board_matches_street(street, len(board)):
        return None, f"board size {len(board)} does not match street {street}"

    facts = build_deterministic_facts(hole, board, row.get("pot"), row.get("to_call"))
    hud_source = row.get("hud") if row.get("hud") is not None else row.get("completed_hand_stats")
    hud = standardize_hud(hud_source, hero_seat=row.get("hero_seat"))
    notes = next(
        (
            row[key]
            for key in ("observations", "notes", "private_notebook")
            if row.get(key) is not None
        ),
        None,
    )
    observations = sanitize_observations(notes)
    game_state, spot_key = _lab_spot({**row, "seed": seed})
    hole_tokens = game_state["hero_cards"]
    board_tokens = game_state["board"]
    think = _cot_2b(
        street, facts, hole_tokens, board_tokens, hud, observations, action, amount
    )
    example = build_policy_v1_example(
        game_state,
        facts,
        think,
        action,
        amount,
        hud=hud or None,
        observations=observations or None,
        meta={
            "source": "rust_lab",
            "street": street,
            "seed": seed,
            "prompt_sha256": spot_key,
        },
    )
    if not verify_example_consistency(example["assistant"], action, amount):
        raise ValueError(
            f"CoT/action consistency verification failed for lab seed {seed}; "
            "aborting a strict 100%-consistent build"
        )
    return example, None


# ---------------------------------------------------------------------------
# Seed blocklist and leakage helpers
# ---------------------------------------------------------------------------


def parse_seed_spec(text: str) -> set[int]:
    """Parse a comma/space separated seed list with ``a-b`` ranges."""
    seeds: set[int] = set()
    for token in re.split(r"[,\s]+", text.strip()):
        if not token:
            continue
        range_match = re.fullmatch(r"(\d+)-(\d+)", token)
        if range_match:
            low, high = int(range_match.group(1)), int(range_match.group(2))
            if low > high:
                raise ValueError(f"invalid seed range {token!r}")
            seeds.update(range(low, high + 1))
        elif token.isdigit():
            seeds.add(int(token))
        else:
            raise ValueError(f"invalid seed token {token!r}")
    return seeds


def load_seed_blocklist_file(path: str | Path) -> set[int]:
    """Load a sealed seed list (one seed or ``a-b`` range per line)."""
    seeds: set[int] = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            seeds |= parse_seed_spec(line)
    return seeds


_HASH_RE = re.compile(r"[0-9a-f]{64}")


def _read_text(path: Path) -> str:
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return handle.read()
    return path.read_text(encoding="utf-8")


def _held_out_items(text: str) -> Iterator[tuple[str, Any]]:
    """Yield ``("hash", digest)``, ``("json", item)`` or ``("text", line)``."""
    stripped = text.strip()
    if stripped[:1] in "[{":
        try:
            whole = json.loads(stripped)
        except json.JSONDecodeError:
            whole = None
        if isinstance(whole, dict) and isinstance(whole.get("hands"), list):
            for item in whole["hands"]:
                yield "json", item
            return
        if isinstance(whole, list) and not _looks_like_trace(whole):
            for item in whole:
                yield "json", item
            return
        if whole is not None:
            yield "json", whole
            return
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if _HASH_RE.fullmatch(line):
            yield "hash", line
            continue
        try:
            yield "json", json.loads(line)
        except json.JSONDecodeError:
            yield "text", line


def _hashes_for_item(item: Any) -> set[str]:
    """Every digest under which a held-out item could reappear in a train set.

    A single item can carry several shapes at once (a policy.v1 example has
    both ``messages`` and ``meta``), so every applicable digest is collected.
    """
    if not isinstance(item, dict):
        return {prompt_hash(json.dumps(item, sort_keys=True))}
    digests: set[str] = set()
    messages = item.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if isinstance(message, dict) and message.get("role") == "user":
                content = message.get("content")
                if isinstance(content, str):
                    digests.add(prompt_hash(content))
    if isinstance(item.get("meta"), dict) and isinstance(item.get("user"), str):
        meta_digest = item["meta"].get("prompt_sha256")
        if isinstance(meta_digest, str):
            digests.add(meta_digest)
        digests.add(prompt_hash(item["user"]))
    if "events" in item or "decisions" in item:
        seat_count = (
            len(item["initial_stacks"])
            if isinstance(item.get("initial_stacks"), list)
            else 6
        )
        for seat in range(max(2, min(seat_count, 6))):
            for row in flatten_hand_record(item, seat):
                digests.add(_lab_spot(row)[1])
        digests.add(prompt_hash(json.dumps(item, sort_keys=True)))
    if "hero_cards" in item and "action" in item:
        digests.add(_lab_spot(item)[1])
    if digests:
        return digests
    try:
        return {prompt_hash(extract_prompt(item))}
    except ValueError:
        return {prompt_hash(json.dumps(item, sort_keys=True))}


def collect_exclude_hashes(paths: Sequence[str | Path]) -> set[str]:
    """Collect held-out hashes from dev/test/locked-exam files.

    Understands plain prompt lines, precomputed 64-hex SHA-256 lines,
    PokerBench rows (``prompt`` field), repo chat rows (``messages``),
    policy.v1 rows (``meta.prompt_sha256`` and ``user``), and lab hand records
    or decision rows (hashed by their spot identity, for every seat). Pretty
    JSON ``hands`` arrays and ``.jsonl.gz`` files are read too.
    """
    hashes: set[str] = set()
    for path in paths:
        for kind, value in _held_out_items(_read_text(Path(path))):
            if kind == "hash":
                hashes.add(value)
            elif kind == "text":
                hashes.add(prompt_hash(value))
            else:
                hashes |= _hashes_for_item(value)
    return hashes


# ---------------------------------------------------------------------------
# Safety validators
# ---------------------------------------------------------------------------


def validate_class_imbalance(examples: Sequence[dict[str, Any]], max_share: float) -> None:
    """Fail the build when one action class dominates (mode-collapse guard)."""
    if not examples:
        raise ValueError("no examples produced; refusing to write an empty dataset")
    if not 0.0 < max_share <= 1.0:
        raise ValueError(f"max_class_share must be in (0, 1], got {max_share}")
    total = len(examples)
    counts: dict[str, int] = {}
    for example in examples:
        counts[example["action"]] = counts.get(example["action"], 0) + 1
    for action, count in sorted(counts.items()):
        share = count / total
        if share > max_share + 1e-9:
            raise ValueError(
                f"action-class imbalance: '{action}' is {share:.1%} of {total} "
                f"examples, exceeding max_class_share {max_share:.1%} "
                "(Session 003/005 mode-collapse guard)"
            )


def validate_prompt_leakage(examples: Sequence[dict[str, Any]], exclude_hashes: set[str]) -> None:
    """Fail the build when an example's prompt overlaps a held-out file.

    Checks both the source prompt digest (``meta.prompt_sha256``) and the
    digest of the exact user payload (``prompt_hash(example["user"])``).
    """
    if not exclude_hashes:
        return
    for example in examples:
        for label, digest in (
            ("meta.prompt_sha256", example["meta"]["prompt_sha256"]),
            ("user payload", prompt_hash(example["user"])),
        ):
            if digest in exclude_hashes:
                raise ValueError(
                    f"prompt leakage: example {label} hash {digest[:16]}... "
                    "appears in a held-out dev/test/exam file"
                )


# ---------------------------------------------------------------------------
# Dataset assembly
# ---------------------------------------------------------------------------


def build_dataset(
    stage: str,
    rows: Iterable[dict[str, Any]],
    max_class_share: float = DEFAULT_MAX_CLASS_SHARE,
    exclude_hashes: set[str] | None = None,
    extra_seed_blocklist: Iterable[int] = (),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Convert rows, apply all safety validators, and build summary stats.

    Returns ``(examples, stats)``. Raises ``ValueError`` on any safety
    violation (imbalance, leakage, empty output) so nothing gets written.
    """
    if stage not in ("stage2a", "stage2b"):
        raise ValueError(f"unknown stage {stage!r}")
    examples: list[dict[str, Any]] = []
    rejected: dict[str, int] = {}
    for row in rows:
        if stage == "stage2a":
            example, reason = convert_stage2a_row(row)
        else:
            example, reason = convert_stage2b_row(row, extra_seed_blocklist)
        if example is None:
            key = reason or "unknown"
            rejected[key] = rejected.get(key, 0) + 1
            continue
        examples.append(example)

    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    duplicates = 0
    for example in examples:
        digest = example["meta"]["prompt_sha256"]
        if digest in seen:
            duplicates += 1
            continue
        seen.add(digest)
        unique.append(example)

    validate_class_imbalance(unique, max_class_share)
    validate_prompt_leakage(unique, exclude_hashes or set())

    stats: dict[str, Any] = {
        "total": len(unique),
        "by_street": {},
        "by_action": {},
        "by_source": {},
        "rejected": {**rejected, "duplicates": duplicates},
    }
    for example in unique:
        street = example["meta"]["street"]
        source = example["meta"]["source"]
        stats["by_street"][street] = stats["by_street"].get(street, 0) + 1
        stats["by_action"][example["action"]] = stats["by_action"].get(example["action"], 0) + 1
        stats["by_source"][source] = stats["by_source"].get(source, 0) + 1
    return unique, stats


def _attach_trace_seeds(
    records: list[Any], seed_records: list[Any]
) -> list[Any]:
    """Pair each seat trace line with its evaluator record (line-aligned)."""
    traces = [index for index, record in enumerate(records) if isinstance(record, list)]
    if traces and len(seed_records) != len(records):
        raise ValueError(
            f"seed source has {len(seed_records)} records but input has {len(records)}; "
            "trace lines must align one-to-one with evaluator records"
        )
    for index in traces:
        meta = seed_records[index] if isinstance(seed_records[index], dict) else {}
        records[index] = {
            "seed": meta.get("seed"),
            "decisions": meta.get("decisions"),
            "trace_views": records[index],
        }
    return records


def run_build(
    stage: str,
    input_path: str | Path,
    out_path: str | Path,
    manifest_path: str | Path,
    max_class_share: float = DEFAULT_MAX_CLASS_SHARE,
    exclude_prompts: Sequence[str | Path] = (),
    extra_seed_blocklist: Iterable[int] = (),
    stats_path: str | Path | None = None,
    hero_seat: int | None = None,
    seed_source: str | Path | None = None,
) -> dict[str, Any]:
    """End-to-end build: load, convert, validate, write JSONL + manifest + stats."""
    exclude = collect_exclude_hashes(exclude_prompts) if exclude_prompts else None
    if stage == "stage2a":
        rows: Iterable[dict[str, Any]] = load_dataset_rows(str(input_path))
        examples, stats = build_dataset(
            stage, rows, max_class_share=max_class_share, exclude_hashes=exclude
        )
    elif stage == "stage2b":
        records = list(iter_records(input_path))
        if seed_source is not None:
            records = _attach_trace_seeds(records, list(iter_records(seed_source)))
        rows = list(expand_stage2b_rows(records, hero_seat=hero_seat))
        examples, stats = build_dataset(
            stage,
            rows,
            max_class_share=max_class_share,
            exclude_hashes=exclude,
            extra_seed_blocklist=extra_seed_blocklist,
        )
    else:
        raise ValueError(f"unknown stage {stage!r}")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, sort_keys=True) + "\n")
    stats_out = Path(stats_path) if stats_path else Path(str(out) + ".stats.json")
    stats_out.parent.mkdir(parents=True, exist_ok=True)
    stats_out.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest = write_manifest(
        manifest_path,
        out,
        schema=POLICY_SCHEMA,
        stage=stage,
        input=str(input_path),
        max_class_share=max_class_share,
        stats=stats,
    )
    print(f"Wrote {len(examples)} examples to {out}")
    print(f"Stats written to {stats_out}")
    print(f"Manifest written to {manifest_path} (sha256 {manifest['sha256'][:16]}...)")
    return stats


# ---------------------------------------------------------------------------
# Canonical v2 Neuro-Symbolic SFT Pipeline (Real HUDs + EV Weights + STaR CoT)
# ---------------------------------------------------------------------------

CANONICAL_SFT_SCHEMA = cs.SCHEMA_VERSION
FULL_SEALED_SEED_RANGES: tuple[tuple[int, int], ...] = (
    (21, 40),
    (41, 80),
    (901, 901),
    (225_001, 225_003),
    (1_140_000, 1_140_095),
    (1_210_000, 1_270_399),
    (1_410_000, 1_460_239),
    (3_000_001, 3_000_099),
)
_ORACLE_NOTEBOOK_RE = re.compile(
    r"\b(?:oracle|cheat[\s_-]*sheet|supplied by the experimenter|ground[\s_-]*truth)\b",
    re.IGNORECASE,
)


def is_sealed_seed(seed: int, extra_blocklist: Iterable[int] = ()) -> bool:
    """True when ``seed`` belongs to any reserved evaluation band or extra blocklist."""
    if seed in extra_blocklist:
        return True
    return any(lo <= seed <= hi for lo, hi in FULL_SEALED_SEED_RANGES)


def ev_regret_weight(
    delta_ev_bb: float,
    *,
    min_weight: float = 0.5,
    max_weight: float = 10.0,
) -> float:
    """Cost-aware SFT loss weight: ``1 + log(1 + delta_ev_bb)``, clamped to [min, max].

    Ensures a 150bb missed river value bet outweighs a 0.5bb marginal spot.
    """
    import math as _math

    val = 1.0 + _math.log1p(max(0.0, float(delta_ev_bb)))
    return round(max(float(min_weight), min(float(max_weight), val)), 4)


def parse_stop_at(
    stop_at: str | None = None,
    max_minutes: float | None = None,
    *,
    now: float | None = None,
) -> float | None:
    """Compute a Unix deadline epoch from ``HH:MM`` local wall-clock and/or ``max_minutes``.

    When ``stop_at`` is ``"HH:MM"``, resolves to the next occurrence of that local
    time after ``now`` (today if still ahead, otherwise tomorrow). When both
    ``stop_at`` and ``max_minutes`` are given, returns the earlier deadline.
    """
    now_ts = time.time() if now is None else float(now)
    deadlines: list[float] = []
    if max_minutes is not None:
        if float(max_minutes) <= 0:
            raise ValueError(f"max_minutes must be > 0, got {max_minutes}")
        deadlines.append(now_ts + float(max_minutes) * 60.0)
    if stop_at:
        raw = stop_at.strip()
        if re.fullmatch(r"\d{1,2}:\d{2}", raw):
            hh, mm = (int(part) for part in raw.split(":"))
            if not (0 <= hh <= 23 and 0 <= mm <= 59):
                raise ValueError(f"Invalid --stop-at time {stop_at!r}")
            now_dt = datetime.datetime.fromtimestamp(now_ts)
            target = now_dt.replace(hour=hh, minute=mm, second=0, microsecond=0)
            if target.timestamp() <= now_ts:
                target += datetime.timedelta(days=1)
            deadlines.append(target.timestamp())
        else:
            dt = datetime.datetime.fromisoformat(raw)
            deadlines.append(dt.timestamp())
    return min(deadlines) if deadlines else None


def _attempted_state_path(out_path: Path) -> Path:
    return Path(f"{out_path}.attempted.jsonl")


def _load_resume_state(out_path: Path) -> tuple[list[dict[str, Any]], set[str]]:
    """Load already-accepted examples and all attempted prompt hashes for ``--resume``."""
    existing: list[dict[str, Any]] = []
    attempted: set[str] = set()
    if out_path.is_file():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                existing.append(row)
                sha = (row.get("meta") or {}).get("prompt_sha256")
                if isinstance(sha, str) and sha:
                    attempted.add(sha)
    state_path = _attempted_state_path(out_path)
    if state_path.is_file():
        for line in state_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            sha = row.get("prompt_sha256") if isinstance(row, dict) else None
            if isinstance(sha, str) and sha:
                attempted.add(sha)
    return existing, attempted


class _IncrementalSftWriter:
    """Thread-safe incremental writer for accepted SFT rows and attempted hashes."""

    def __init__(self, out_path: Path, *, append: bool) -> None:
        self.out_path = out_path
        self.state_path = _attempted_state_path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        mode = "a" if append else "w"
        self._out_fh = self.out_path.open(mode, encoding="utf-8")
        self._state_fh = self.state_path.open(mode, encoding="utf-8")

    def write_example(self, example: dict[str, Any]) -> None:
        sha = (example.get("meta") or {}).get("prompt_sha256", "")
        with self._lock:
            self._out_fh.write(json.dumps(example, sort_keys=True) + "\n")
            self._out_fh.flush()
            if sha:
                self._state_fh.write(
                    json.dumps({"prompt_sha256": sha, "status": "accepted"}, sort_keys=True)
                    + "\n"
                )
                self._state_fh.flush()

    def record_miss(self, prompt_sha256: str) -> None:
        with self._lock:
            self._state_fh.write(
                json.dumps({"prompt_sha256": prompt_sha256, "status": "miss"}, sort_keys=True)
                + "\n"
            )
            self._state_fh.flush()

    def close(self) -> None:
        with self._lock:
            self._out_fh.close()
            self._state_fh.close()

    def __enter__(self) -> "_IncrementalSftWriter":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def _deadline_reached(deadline_epoch: float | None) -> bool:
    return deadline_epoch is not None and time.time() >= deadline_epoch


def _canonical_action_matches(
    pred_action: str,
    pred_amount: int | None,
    target_action: str,
    target_amount: int | None,
    *,
    sizing_rel_tol: float = 0.0,
) -> bool:
    if pred_action != target_action:
        return False
    if target_action != "raise_to":
        return True
    if pred_amount is None or target_amount is None:
        return False
    if pred_amount == target_amount:
        return True
    if sizing_rel_tol > 0.0 and target_amount > 0:
        return abs(pred_amount - target_amount) / float(target_amount) <= sizing_rel_tol
    return False


def _extract_tinker_thinking_and_text(parsed_message: Any) -> tuple[str, str]:
    """Extract ``(thinking, text)`` from a ``TmlV0Renderer.parse_response`` Message."""
    content = parsed_message.get("content") if isinstance(parsed_message, dict) else getattr(parsed_message, "content", "")
    if isinstance(content, str):
        return "", content
    if isinstance(content, list):
        thinking_parts: list[str] = []
        text_parts: list[str] = []
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype == "thinking":
                thinking_parts.append(str(part.get("thinking") or ""))
            elif ptype == "text":
                text_parts.append(str(part.get("text") or ""))
        return "\n".join(p for p in thinking_parts if p).strip(), "\n".join(p for p in text_parts if p).strip()
    return "", str(content or "")


def make_tinker_free_rejection_teacher(
    model: str = "thinkingmachines/Inkling-2-Mini:peft:65536:free",
    *,
    attempts: int = 4,
    temperature: float = 0.6,
    max_tokens: int = 2048,
    effort: float = 0.3,
    sizing_rel_tol: float = 0.0,
    deadline_epoch: float | None = None,
    enforce_window: bool = True,
    service_client: Any = None,
    tokenizer: Any = None,
    renderer: Any = None,
    sdk: Any = None,
    clock: Callable[[], datetime.datetime] = datetime.datetime.now,
) -> Any:
    """Build a strictly ``$0`` Tinker ``:free`` STaR rejection-sampling teacher.

    Hard operational fences (enforced at startup AND before every sample call):
    - ``require_free_tinker_model(model)`` — refuses any non-``:free`` model.
    - ``require_zero_cost(0.0, HARD_MAX_USD)`` — zero spend ceiling.
    - ``in_training_window()`` — refuses sampling outside ``23:30–05:30`` local
      when ``enforce_window=True``.

    Uses Tinker's batched ``sampler.sample(prompt=..., num_samples=attempts)`` so all
    rejection-sampling candidates share the prompt KV cache in a single GPU call.
    """
    validated_model = require_free_tinker_model(model)
    require_zero_cost(0.0, HARD_MAX_USD)
    if enforce_window:
        require_training_window(clock())

    if sdk is None:  # pragma: no cover - live tinker import
        import tinker as _tinker

        sdk = _tinker
    if service_client is None:  # pragma: no cover - live tinker client
        service_client = sdk.ServiceClient()
    sampler_raw = service_client.create_sampling_client(base_model=validated_model)
    sampler = sampler_raw.result() if hasattr(sampler_raw, "result") else sampler_raw

    if tokenizer is None:  # pragma: no cover - live tinker_cookbook import
        from tinker_cookbook import tokenizer_utils

        tokenizer = tokenizer_utils.get_tokenizer(validated_model)
    if renderer is None:  # pragma: no cover - live tinker_cookbook import
        from tinker_cookbook import renderers

        renderer = renderers.get_renderer("tml_v0", tokenizer)

    stops = list(renderer.get_stop_sequences())
    n_samples = max(1, int(attempts))

    def _teacher(
        system_prompt: str,
        user_obs_json: str,
        legal: dict[str, Any],
        target_action: str,
        target_amount: int | None,
    ) -> str | None:
        require_free_tinker_model(validated_model)
        require_zero_cost(0.0, HARD_MAX_USD)
        if _deadline_reached(deadline_epoch):
            return None
        if enforce_window and not in_training_window(clock()):
            return None

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_obs_json},
        ]
        prompt = renderer.build_generation_prompt(messages, effort=float(effort))
        if hasattr(sdk, "SamplingParams"):
            params = sdk.SamplingParams(
                max_tokens=int(max_tokens),
                temperature=float(temperature),
                stop=stops,
            )
        else:
            params = {
                "max_tokens": int(max_tokens),
                "temperature": float(temperature),
                "stop": list(stops),
            }
        try:
            future = sampler.sample(
                prompt=prompt,
                num_samples=n_samples,
                sampling_params=params,
            )
            result = future.result() if hasattr(future, "result") else future
        except Exception:
            return None

        sequences = getattr(result, "sequences", None) or []
        for seq in sequences:
            tokens = list(getattr(seq, "tokens", []) or [])
            if not tokens:
                continue
            parsed_msg, _term = renderer.parse_response(tokens)
            thinking, text = _extract_tinker_thinking_and_text(parsed_msg)
            try:
                parsed = cs.parse_canonical_action(
                    text, legal=legal, reasoning_content=thinking
                )
            except ValueError:
                continue
            trace = parsed["thinking"].strip()
            if not trace:
                continue
            if _canonical_action_matches(
                parsed["action"],
                parsed["amount"],
                target_action,
                target_amount,
                sizing_rel_tol=sizing_rel_tol,
            ):
                return trace
        return None

    return _teacher


_RATIONALIZATION_LEAK_RE = re.compile(
    r"\b(?:hint|solver|gto\s+solution|ground[\s_-]*truth|oracle|cheat[\s_-]*sheet|"
    r"told\s+(?:me|to|that)|given\s+(?:the\s+)?(?:answer|action|label)|"
    r"instructed\s+to|target\s+action|correct\s+action\s+is\s+given|user\s+hint|"
    r"optimal\s+action\s+is\s+provided|as\s+requested)\b",
    re.IGNORECASE,
)


def make_tinker_free_rationalization_teacher(
    model: str = "thinkingmachines/Inkling-2-Mini:peft:65536:free",
    *,
    attempts: int = 4,
    temperature: float = 0.6,
    max_tokens: int = 2048,
    effort: float = 0.3,
    sizing_rel_tol: float = 0.15,
    deadline_epoch: float | None = None,
    enforce_window: bool = True,
    service_client: Any = None,
    tokenizer: Any = None,
    renderer: Any = None,
    sdk: Any = None,
    clock: Callable[[], datetime.datetime] = datetime.datetime.now,
) -> Any:
    """STaR Rationalization teacher (Zelikman et al., 2022) on strictly ``$0`` Tinker ``:free``.

    Used ONLY for high-EV-regret spots where unguided rejection sampling missed.
    Passes a separate rationalization prompt naming the target action so the model
    derives genuine in-distribution poker reasoning from visible cards/pricing/HUD/notes,
    then strictly rejects any trace that mentions hints/solvers/oracles or fails to
    produce the exact legal canonical JSON action. The saved SFT row uses the CLEAN
    unhinted canonical observation prompt.
    """
    validated_model = require_free_tinker_model(model)
    require_zero_cost(0.0, HARD_MAX_USD)
    if enforce_window:
        require_training_window(clock())

    if sdk is None:  # pragma: no cover - live tinker import
        import tinker as _tinker

        sdk = _tinker
    if service_client is None:  # pragma: no cover - live tinker client
        service_client = sdk.ServiceClient()
    sampler_raw = service_client.create_sampling_client(base_model=validated_model)
    sampler = sampler_raw.result() if hasattr(sampler_raw, "result") else sampler_raw

    if tokenizer is None:  # pragma: no cover - live tinker_cookbook import
        from tinker_cookbook import tokenizer_utils

        tokenizer = tokenizer_utils.get_tokenizer(validated_model)
    if renderer is None:  # pragma: no cover - live tinker_cookbook import
        from tinker_cookbook import renderers

        renderer = renderers.get_renderer("tml_v0", tokenizer)

    stops = list(renderer.get_stop_sequences())
    n_samples = max(1, int(attempts))

    def _teacher(
        system_prompt: str,
        user_obs_json: str,
        legal: dict[str, Any],
        target_action: str,
        target_amount: int | None,
    ) -> str | None:
        require_free_tinker_model(validated_model)
        require_zero_cost(0.0, HARD_MAX_USD)
        if _deadline_reached(deadline_epoch):
            return None
        if enforce_window and not in_training_window(clock()):
            return None

        target_json = cs.format_action_json(target_action, target_amount)
        rat_system = (
            system_prompt
            + "\n\nFor this training exercise, think carefully about why the best play in this spot is "
            + target_json
            + " using ONLY the visible cards, hand strength, blockers, pot odds, stack depth, HUD stats, and notes. "
            + "Reason naturally in first person as a poker player deciding this play from scratch. "
            + "NEVER mention any hint, exercise, solver, or that an action was provided. "
            + "End with the exact JSON "
            + target_json
            + "."
        )
        messages = [
            {"role": "system", "content": rat_system},
            {"role": "user", "content": user_obs_json},
        ]
        prompt = renderer.build_generation_prompt(messages, effort=float(effort))
        if hasattr(sdk, "SamplingParams"):
            params = sdk.SamplingParams(
                max_tokens=int(max_tokens),
                temperature=float(temperature),
                stop=stops,
            )
        else:
            params = {
                "max_tokens": int(max_tokens),
                "temperature": float(temperature),
                "stop": list(stops),
            }
        try:
            future = sampler.sample(
                prompt=prompt,
                num_samples=n_samples,
                sampling_params=params,
            )
            result = future.result() if hasattr(future, "result") else future
        except Exception:
            return None

        sequences = getattr(result, "sequences", None) or []
        for seq in sequences:
            tokens = list(getattr(seq, "tokens", []) or [])
            if not tokens:
                continue
            parsed_msg, _term = renderer.parse_response(tokens)
            thinking, text = _extract_tinker_thinking_and_text(parsed_msg)
            try:
                parsed = cs.parse_canonical_action(
                    text, legal=legal, reasoning_content=thinking
                )
            except ValueError:
                continue
            trace = parsed["thinking"].strip()
            if not trace or len(trace) < 40:
                continue
            if _RATIONALIZATION_LEAK_RE.search(trace):
                continue
            if _canonical_action_matches(
                parsed["action"],
                parsed["amount"],
                target_action,
                target_amount,
                sizing_rel_tol=sizing_rel_tol,
            ):
                return trace
        return None

    return _teacher


def make_local_rejection_teacher(
    endpoint: str,
    model: str,
    *,
    attempts: int = 3,
    temperature: float = 0.35,
    max_tokens: int = 1024,
    reasoning_effort: str = "low",
    sizing_rel_tol: float = 0.0,
    timeout: float = 120.0,
    deadline_epoch: float | None = None,
) -> Any:
    """Build a strictly local rejection-sampling teacher (STaR/RFT) for real ``<think>`` traces.

    Calls ``endpoint`` (validated loopback-only via ``require_local_endpoint``)
    on the exact canonical ``[system, user]`` prompt up to ``attempts`` times.
    Returns the first real ``<think>`` trace whose parsed canonical action matches
    ``(target_action, target_amount)`` — or ``None`` if no attempt matched or
    ``deadline_epoch`` was reached.
    """
    import urllib.request

    base = endpoint.rstrip("/")
    require_local_endpoint(base)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _matches(
        pred_action: str,
        pred_amount: int | None,
        target_action: str,
        target_amount: int | None,
    ) -> bool:
        if pred_action != target_action:
            return False
        if target_action != "raise_to":
            return True
        if pred_amount is None or target_amount is None:
            return False
        if pred_amount == target_amount:
            return True
        if sizing_rel_tol > 0.0 and target_amount > 0:
            return abs(pred_amount - target_amount) / float(target_amount) <= sizing_rel_tol
        return False

    def _teacher(
        system_prompt: str,
        user_obs_json: str,
        legal: dict[str, Any],
        target_action: str,
        target_amount: int | None,
    ) -> str | None:
        require_local_endpoint(base)
        for attempt in range(max(1, int(attempts))):
            if _deadline_reached(deadline_epoch):
                return None
            req_timeout = float(timeout)
            if deadline_epoch is not None:
                remaining = deadline_epoch - time.time()
                if remaining <= 2.0:
                    return None
                req_timeout = min(req_timeout, max(5.0, remaining))
            temp = 0.0 if attempt == 0 else float(temperature)
            payload: dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_obs_json},
                ],
                "temperature": temp,
                "max_tokens": int(max_tokens),
                "reasoning_effort": reasoning_effort,
                "chat_template_kwargs": {
                    "enable_thinking": reasoning_effort != "none",
                    "reasoning_effort": reasoning_effort,
                },
            }
            req = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with opener.open(req, timeout=req_timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
            except Exception:
                continue
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            content = msg.get("content") or ""
            reasoning_content = msg.get("reasoning_content") or ""
            try:
                parsed = cs.parse_canonical_action(
                    content, legal=legal, reasoning_content=reasoning_content
                )
            except ValueError:
                continue
            trace = parsed["thinking"].strip()
            if not trace:
                continue
            if _matches(parsed["action"], parsed["amount"], target_action, target_amount):
                return trace
        return None

    return _teacher


def _run_teacher_candidates(
    candidates: Sequence[dict[str, Any]],
    *,
    teacher_fn: Any,
    build_row_fn: Callable[[dict[str, Any], str], dict[str, Any]],
    workers: int = 1,
    deadline_epoch: float | None = None,
    writer: _IncrementalSftWriter | None = None,
    max_teacher_spots: int | None = None,
    label: str = "canonical-sft",
    verbose: bool = False,
) -> tuple[list[dict[str, Any]], int, bool]:
    """Run ``teacher_fn`` across ``candidates`` sequentially or across ``workers`` threads.

    Submits at most ``workers`` in-flight calls at a time so hitting
    ``deadline_epoch`` stops submitting new work immediately. Returns
    ``(accepted_examples, miss_count, stopped_by_deadline)``.
    """
    selected = list(candidates)
    if max_teacher_spots is not None:
        selected = selected[: max(0, int(max_teacher_spots))]
    if not selected:
        return [], 0, False

    accepted: list[dict[str, Any]] = []
    misses = 0
    stopped_by_deadline = False
    started_at = time.time()
    n_workers = max(1, int(workers))

    def _eval_one(cand: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
        trace = teacher_fn(
            cand["system_prompt"],
            cand["user_json"],
            cand["obs"]["legal"],
            cand["action"],
            cand["amount"],
        )
        clean = str(trace).strip() if trace else ""
        return cand, (clean or None)

    def _handle_result(cand: dict[str, Any], trace: str | None) -> None:
        nonlocal misses
        if trace:
            ex = build_row_fn(cand, trace)
            accepted.append(ex)
            if writer is not None:
                writer.write_example(ex)
        else:
            misses += 1
            if writer is not None and not _deadline_reached(deadline_epoch):
                writer.record_miss(cand["user_sha"])

    if n_workers == 1:
        for idx, cand in enumerate(selected, 1):
            if _deadline_reached(deadline_epoch):
                stopped_by_deadline = True
                break
            c_out, trace = _eval_one(cand)
            _handle_result(c_out, trace)
            if verbose and (idx % 10 == 0 or idx == len(selected)):
                elapsed_m = (time.time() - started_at) / 60.0
                print(
                    f"[{label}] {idx}/{len(selected)} attempted | "
                    f"{len(accepted)} accepted | {misses} misses | {elapsed_m:.1f}m",
                    flush=True,
                )
        return accepted, misses, stopped_by_deadline

    # Bounded sliding window of at most n_workers active futures.
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        it = iter(selected)
        in_flight: set[concurrent.futures.Future[tuple[dict[str, Any], str | None]]] = set()
        completed = 0

        def _submit_next() -> bool:
            nonlocal stopped_by_deadline
            if _deadline_reached(deadline_epoch):
                stopped_by_deadline = True
                return False
            try:
                cand = next(it)
            except StopIteration:
                return False
            in_flight.add(pool.submit(_eval_one, cand))
            return True

        while len(in_flight) < n_workers and _submit_next():
            pass

        while in_flight:
            done, in_flight = concurrent.futures.wait(
                in_flight, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for fut in done:
                c_out, trace = fut.result()
                _handle_result(c_out, trace)
                completed += 1
                if verbose and (completed % 10 == 0 or completed == len(selected)):
                    elapsed_m = (time.time() - started_at) / 60.0
                    print(
                        f"[{label}] {completed}/{len(selected)} attempted | "
                        f"{len(accepted)} accepted | {misses} misses | {elapsed_m:.1f}m",
                        flush=True,
                    )
            while len(in_flight) < n_workers and _submit_next():
                pass

    return accepted, misses, stopped_by_deadline


def _build_canonical_sft_row(
    *,
    system_prompt: str,
    observation: dict[str, Any],
    action: str,
    amount: int | None,
    thinking_trace: str,
    weight: float,
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Assemble one canonical ``poker_action_v2`` SFT example with real CoT + EV weight."""
    user_json = cs.serialize_observation(observation)
    action_json = cs.format_action_json(action, amount)
    clean_trace = " ".join(thinking_trace.strip().split())
    if not clean_trace:
        raise ValueError("Canonical SFT refuses empty <think> trace")
    assistant = f"<think>{clean_trace}</think>\n{action_json}"
    sha = prompt_hash(user_json)
    full_meta = {
        **meta,
        "schema": CANONICAL_SFT_SCHEMA,
        "prompt_sha256": sha,
    }
    return {
        "system": system_prompt,
        "user": user_json,
        "assistant": assistant,
        "action": action,
        "amount": amount,
        "weight": float(weight),
        "ev_advantage": float(weight),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_json},
            {"role": "assistant", "content": assistant},
        ],
        "meta": full_meta,
    }


def build_canonical_stage2a_examples(
    rows: Iterable[dict[str, Any]],
    *,
    teacher_fn: Any,
    chip_scale: int = 10,
    exclude_hashes: set[str] | None = None,
    max_class_share: float = DEFAULT_MAX_CLASS_SHARE,
    workers: int = 1,
    deadline_epoch: float | None = None,
    out_path: str | Path | None = None,
    resume: bool = False,
    max_teacher_spots: int | None = None,
    verbose: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build canonical Stage 2A (PokerBench) SFT rows using exact PlayerView + STaR CoT."""
    sys_prompt = cs.canonical_system_prompt(has_memory=False, has_aids=True)
    examples: list[dict[str, Any]] = []
    seen: set[str] = set()
    rejected: dict[str, int] = {}

    out_p = Path(out_path) if out_path is not None else None
    if resume and out_p is not None:
        prev_examples, prev_attempted = _load_resume_state(out_p)
        examples.extend(prev_examples)
        seen |= prev_attempted

    candidates: list[dict[str, Any]] = []
    for row in rows:
        try:
            translated = cs.pokerbench_to_canonical(row, chip_scale=chip_scale, include_aids=True)
        except Exception as exc:
            k = f"translate_error:{type(exc).__name__}"
            rejected[k] = rejected.get(k, 0) + 1
            continue
        obs = translated["observation"]
        gold = translated["gold_canonical"]
        if gold is None:
            rejected["missing_gold"] = rejected.get("missing_gold", 0) + 1
            continue
        action, amount = gold
        if not cs.is_legal_canonical_action(action, amount, obs["legal"]):
            rejected["illegal_gold"] = rejected.get("illegal_gold", 0) + 1
            continue

        raw_prompt = extract_prompt(row)
        raw_sha = prompt_hash(raw_prompt)
        user_json = cs.serialize_observation(obs)
        user_sha = prompt_hash(user_json)
        if exclude_hashes and (raw_sha in exclude_hashes or user_sha in exclude_hashes):
            rejected["excluded_leakage"] = rejected.get("excluded_leakage", 0) + 1
            continue
        if user_sha in seen:
            rejected["duplicate"] = rejected.get("duplicate", 0) + 1
            continue
        seen.add(user_sha)
        pot_bb = float(obs["pot"]) / float(obs["decision_aids"]["big_blind"])
        candidates.append(
            {
                "system_prompt": sys_prompt,
                "obs": obs,
                "user_json": user_json,
                "user_sha": user_sha,
                "raw_sha": raw_sha,
                "action": action,
                "amount": amount,
                "street": translated["street"],
                "pot_bb": pot_bb,
                "weight": ev_regret_weight(pot_bb * 0.25),
            }
        )

    def _build_2a(cand: dict[str, Any], trace: str) -> dict[str, Any]:
        return _build_canonical_sft_row(
            system_prompt=cand["system_prompt"],
            observation=cand["obs"],
            action=cand["action"],
            amount=cand["amount"],
            thinking_trace=trace,
            weight=cand["weight"],
            meta={
                "source": "pokerbench_train",
                "street": cand["street"],
                "pot_bb": round(cand["pot_bb"], 2),
                "has_hud": False,
                "has_notebook": False,
                "cot_source": "rejection_sampled",
                "raw_prompt_sha256": cand["raw_sha"],
            },
        )

    writer: _IncrementalSftWriter | None = None
    try:
        if out_p is not None:
            writer = _IncrementalSftWriter(out_p, append=bool(resume))
        newly_accepted, misses, stopped_by_deadline = _run_teacher_candidates(
            candidates,
            teacher_fn=teacher_fn,
            build_row_fn=_build_2a,
            workers=workers,
            deadline_epoch=deadline_epoch,
            writer=writer,
            max_teacher_spots=max_teacher_spots,
            label="canonical-stage2a",
            verbose=verbose,
        )
    finally:
        if writer is not None:
            writer.close()

    examples.extend(newly_accepted)
    if misses:
        rejected["rejection_sampled_miss"] = rejected.get("rejection_sampled_miss", 0) + misses

    if examples and max_class_share < 1.0:
        validate_class_imbalance(examples, max_share=max_class_share)

    stats: dict[str, Any] = {
        "schema": CANONICAL_SFT_SCHEMA,
        "total": len(examples),
        "new_this_run": len(newly_accepted),
        "candidates_total": len(candidates),
        "stopped_by_deadline": stopped_by_deadline,
        "by_street": {},
        "by_action": {},
        "non_null_pot": sum(1 for e in examples if json.loads(e["user"]).get("pot", 0) > 0),
        "rejected": rejected,
    }
    for ex in examples:
        st = ex["meta"]["street"]
        stats["by_street"][st] = stats["by_street"].get(st, 0) + 1
        stats["by_action"][ex["action"]] = stats["by_action"].get(ex["action"], 0) + 1
    return examples, stats


def _load_notebook_timeline(run_dir: Path) -> dict[int, str]:
    """Extract non-oracle notebook updates keyed by 1-based completed hand."""
    notebooks: dict[int, str] = {}
    audit_path = run_dir / "model-private.jsonl"
    if not audit_path.is_file():
        return notebooks
    for line in audit_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("kind") == "notebook_update":
            text = str(row.get("after") or "")
            if text and _ORACLE_NOTEBOOK_RE.search(text):
                continue
            hand_num = row.get("hand")
            if isinstance(hand_num, int):
                notebooks[hand_num] = text
    return notebooks


def _load_decision_traces(run_dir: Path) -> dict[tuple[int, int], tuple[str, int | None, str]]:
    """Load verified ``(action, amount, thinking_trace)`` for clean action responses in ``model-private.jsonl``.

    Keyed by ``(hand_1based, per_hand_dec_0based)``. Only records clean ``purpose == "action"``
    responses whose ``result`` is ``{"Ok": ...}`` and whose parsed ``raw_response`` matches
    that exact action with a non-empty thinking trace (skipping truncated re-asks or faults).
    """
    traces: dict[tuple[int, int], tuple[str, int | None, str]] = {}
    audit_path = run_dir / "model-private.jsonl"
    if not audit_path.is_file():
        return traces
    per_hand_counter: dict[int, int] = {}
    for line in audit_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("kind") != "response" or row.get("purpose") != "action":
            continue
        req_id = row.get("id")
        if not isinstance(req_id, dict):
            continue
        hand_num = req_id.get("hand")
        if not isinstance(hand_num, int):
            continue
        dec_idx = per_hand_counter.get(hand_num, 0)
        per_hand_counter[hand_num] = dec_idx + 1

        res = row.get("result")
        if not isinstance(res, dict) or not isinstance(res.get("Ok"), dict):
            continue
        ok_act = res["Ok"]
        ok_type = str(ok_act.get("type", "")).lower()
        ok_amount = ok_act.get("amount") if ok_type == "raise_to" else None

        raw_str = row.get("raw_response")
        if not isinstance(raw_str, str) or not raw_str.strip():
            continue
        try:
            raw = json.loads(raw_str)
        except json.JSONDecodeError:
            continue
        choice = (raw.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        reasoning_content = msg.get("reasoning_content") or ""
        try:
            parsed = cs.parse_canonical_action(
                content, reasoning_content=reasoning_content
            )
        except ValueError:
            continue
        think = parsed["thinking"].strip()
        if not think:
            continue
        if parsed["action"] == ok_type and parsed["amount"] == ok_amount:
            traces[(hand_num, dec_idx)] = (ok_type, ok_amount, think)
    return traces


def _latest_notebook_before(notebooks: dict[int, str], hand_1based: int) -> str | None:
    if not notebooks:
        return None
    prior = [h for h in notebooks if h < hand_1based]
    if not prior:
        return ""
    return notebooks[max(prior)]


def _load_decision_grades(run_dir: Path) -> dict[tuple[int, int], dict[str, Any]]:
    """Load exact per-decision river/turn grades keyed by (1-based hand, 0-based seat0 decision idx)."""
    path = run_dir / "decisions.jsonl"
    grades: dict[tuple[int, int], dict[str, Any]] = {}
    if not path.is_file():
        return grades
    per_hand_counter: dict[int, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        hand_num = row.get("hand")
        if not isinstance(hand_num, int):
            continue
        idx = per_hand_counter.get(hand_num, 0)
        per_hand_counter[hand_num] = idx + 1
        grades[(hand_num, idx)] = row
    return grades


def _extract_stage2b_candidates_for_run_dir(
    rdir: Path,
    *,
    sys_prompt: str,
    require_graded: bool,
    use_optimal_label: bool,
    min_delta_ev_bb: float,
    hud_window: int,
    extra_seed_blocklist: Iterable[int],
    exclude_hashes: set[str] | None,
    allow_sealed_seeds: bool,
    reuse_optimal_traces: bool,
    seen: set[str],
    rejected: dict[str, int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract ``(free_optimal_candidates, teacher_candidates)`` from one Rust run dir."""
    seat_path = rdir / "seat-0.jsonl"
    if not seat_path.is_file():
        raise FileNotFoundError(f"Missing seat-0.jsonl in {rdir}")

    eval_seeds: list[int | None] = []
    eval_path = rdir / "evaluator.jsonl"
    if eval_path.is_file():
        for line in eval_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                eval_seeds.append(json.loads(line).get("seed"))

    notebooks = _load_notebook_timeline(rdir)
    grades = _load_decision_grades(rdir)
    recorded_traces = _load_decision_traces(rdir) if reuse_optimal_traces else {}
    tracker = cs.HudTracker(hud_window)

    free_optimal: list[dict[str, Any]] = []
    need_teacher: list[dict[str, Any]] = []

    hand_lines = [
        json.loads(line)
        for line in seat_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    run_label = "/".join(rdir.parts[-3:]) if len(rdir.parts) >= 3 else rdir.name

    for hand_idx, views in enumerate(hand_lines):
        hand_1based = hand_idx + 1
        seed = eval_seeds[hand_idx] if hand_idx < len(eval_seeds) else None
        if (
            not allow_sealed_seeds
            and isinstance(seed, int)
            and is_sealed_seed(seed, extra_seed_blocklist)
        ):
            rejected["sealed_seed"] = rejected.get("sealed_seed", 0) + 1
            if views:
                tracker.observe(views[-1])
            continue

        notebook = _latest_notebook_before(notebooks, hand_1based) if notebooks else None
        dec_idx = 0
        terminal = views[-1] if views else {}
        hero_played = [
            ev["action"]
            for ev in terminal.get("history", [])
            if ev.get("event") == "act" and ev.get("seat") == terminal.get("seat", 0)
        ]

        for v in views:
            if v.get("legal") is None:
                continue
            cur_dec = dec_idx
            dec_idx += 1

            obs = cs.build_canonical_observation(
                v,
                include_aids=True,
                hud_tracker=tracker,
                private_notebook=notebook,
            )
            grade_row = grades.get((hand_1based, cur_dec))
            grade = None
            grade_street = None
            if grade_row is not None:
                if grade_row.get("river") is not None:
                    grade = grade_row["river"]
                    grade_street = "river"
                elif grade_row.get("turn") is not None:
                    grade = grade_row["turn"]
                    grade_street = "turn"

            if require_graded and grade is None:
                rejected["ungraded_spot"] = rejected.get("ungraded_spot", 0) + 1
                continue

            bb = max(1, int(obs["decision_aids"]["big_blind"]))
            pot_bb = float(obs["pot"]) / float(bb)
            raw_loss_bb = 0.0
            if grade is not None and use_optimal_label and isinstance(grade.get("best"), dict):
                best = grade["best"]
                target_action = str(best.get("type", "")).lower()
                target_amount = best.get("amount") if target_action == "raise_to" else None
                loss_chips = float(grade.get("loss", 0.0) or 0.0)
                raw_loss_bb = loss_chips / bb
                delta_ev_bb = raw_loss_bb
                if delta_ev_bb == 0.0:
                    delta_ev_bb = pot_bb / 4.0
            else:
                if cur_dec >= len(hero_played):
                    rejected["missing_played_action"] = rejected.get("missing_played_action", 0) + 1
                    continue
                played = hero_played[cur_dec]
                target_action = str(played.get("type", "")).lower()
                target_amount = played.get("amount") if target_action == "raise_to" else None
                delta_ev_bb = 0.0

            if delta_ev_bb < min_delta_ev_bb:
                rejected["below_min_ev"] = rejected.get("below_min_ev", 0) + 1
                continue

            if not cs.is_legal_canonical_action(target_action, target_amount, obs["legal"]):
                rejected["illegal_target"] = rejected.get("illegal_target", 0) + 1
                continue

            user_json = cs.serialize_observation(obs)
            user_sha = prompt_hash(user_json)
            if exclude_hashes and user_sha in exclude_hashes:
                rejected["excluded_leakage"] = rejected.get("excluded_leakage", 0) + 1
                continue
            if user_sha in seen:
                rejected["duplicate"] = rejected.get("duplicate", 0) + 1
                continue
            seen.add(user_sha)

            has_nonzero_hud = bool(
                obs.get("hud_stats")
                and any(
                    entry["session_total"]["stats"]["dealt"] > 0
                    for entry in obs["hud_stats"]
                )
            )
            cand: dict[str, Any] = {
                "system_prompt": sys_prompt,
                "obs": obs,
                "user_json": user_json,
                "user_sha": user_sha,
                "action": target_action,
                "amount": target_amount,
                "weight": ev_regret_weight(delta_ev_bb),
                "raw_loss_bb": raw_loss_bb,
                "pot_bb": pot_bb,
                "delta_ev_bb": delta_ev_bb,
                "meta_base": {
                    "source": "rust_lab_canonical",
                    "run_dir": run_label,
                    "hand": hand_1based,
                    "decision": cur_dec,
                    "seed": seed,
                    "street": str(obs["street"]).lower(),
                    "graded_street": grade_street,
                    "delta_ev_bb": round(delta_ev_bb, 3),
                    "regret_bb": round(raw_loss_bb, 3),
                    "has_hud": has_nonzero_hud,
                    "has_notebook": bool(notebook and notebook.strip()),
                },
            }

            reused = None
            if reuse_optimal_traces and raw_loss_bb <= 1e-9:
                rec = recorded_traces.get((hand_1based, cur_dec))
                if rec is not None and rec[0] == target_action and rec[1] == target_amount and rec[2]:
                    reused = rec[2]

            if reused is not None:
                cand["recorded_trace"] = reused
                free_optimal.append(cand)
            else:
                need_teacher.append(cand)

        if views:
            tracker.observe(views[-1])

    return free_optimal, need_teacher


def build_canonical_stage2b_from_run_dirs(
    run_dirs: Sequence[str | Path],
    *,
    teacher_fn: Any,
    require_graded: bool = True,
    use_optimal_label: bool = True,
    min_delta_ev_bb: float = 0.0,
    hud_window: int = cs.DEFAULT_HUD_WINDOW,
    extra_seed_blocklist: Iterable[int] = (),
    exclude_hashes: set[str] | None = None,
    max_class_share: float = DEFAULT_MAX_CLASS_SHARE,
    allow_sealed_seeds: bool = False,
    reuse_optimal_traces: bool = True,
    prioritize_by_ev: bool = True,
    workers: int = 1,
    deadline_epoch: float | None = None,
    out_path: str | Path | None = None,
    resume: bool = False,
    retry_misses: bool = False,
    only_actions: set[str] | None = None,
    teacher_cot_source: str = "rejection_sampled",
    max_teacher_spots: int | None = None,
    verbose: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build canonical Stage 2B SFT examples across one or more Rust run directories.

    - Replays each session's ``seat-0.jsonl`` through ``HudTracker(20)`` and attaches
      non-oracle ``private_notebook`` and exact ``decisions.jsonl`` EV grades.
    - When ``reuse_optimal_traces=True``, reuses verified real ``<think>`` traces from
      ``model-private.jsonl`` on already-optimal (``loss == 0``) spots with 0 LLM calls.
    - When ``prioritize_by_ev=True``, sorts remaining mistake spots by highest EV regret
      descending so the largest leaks are mined first.
    - Supports parallel ``workers``, incremental ``--resume`` persistence, and ``deadline_epoch``.
    """
    sys_prompt = cs.canonical_system_prompt(has_memory=True, has_aids=True)
    examples: list[dict[str, Any]] = []
    seen: set[str] = set()
    rejected: dict[str, int] = {}

    out_p = Path(out_path) if out_path is not None else None
    if resume and out_p is not None:
        prev_examples, prev_attempted = _load_resume_state(out_p)
        examples.extend(prev_examples)
        if retry_misses:
            # Skip already-accepted rows in out_p, but allow retrying prior misses.
            for row in prev_examples:
                sha = (row.get("meta") or {}).get("prompt_sha256")
                if isinstance(sha, str) and sha:
                    seen.add(sha)
        else:
            seen |= prev_attempted

    free_optimal: list[dict[str, Any]] = []
    need_teacher: list[dict[str, Any]] = []
    for rdir in run_dirs:
        opt_part, teach_part = _extract_stage2b_candidates_for_run_dir(
            Path(rdir),
            sys_prompt=sys_prompt,
            require_graded=require_graded,
            use_optimal_label=use_optimal_label,
            min_delta_ev_bb=min_delta_ev_bb,
            hud_window=hud_window,
            extra_seed_blocklist=extra_seed_blocklist,
            exclude_hashes=exclude_hashes,
            allow_sealed_seeds=allow_sealed_seeds,
            reuse_optimal_traces=reuse_optimal_traces,
            seen=seen,
            rejected=rejected,
        )
        free_optimal.extend(opt_part)
        need_teacher.extend(teach_part)

    if only_actions:
        need_teacher = [c for c in need_teacher if c["action"] in only_actions]

    if prioritize_by_ev:
        need_teacher.sort(key=lambda c: (-c["raw_loss_bb"], -c["pot_bb"]))

    def _build_2b(cand: dict[str, Any], trace: str, cot_source: str) -> dict[str, Any]:
        return _build_canonical_sft_row(
            system_prompt=cand["system_prompt"],
            observation=cand["obs"],
            action=cand["action"],
            amount=cand["amount"],
            thinking_trace=trace,
            weight=cand["weight"],
            meta={**cand["meta_base"], "cot_source": cot_source},
        )

    reused_examples: list[dict[str, Any]] = []
    writer: _IncrementalSftWriter | None = None
    try:
        if out_p is not None:
            writer = _IncrementalSftWriter(out_p, append=bool(resume))
        for cand in free_optimal:
            ex = _build_2b(cand, cand["recorded_trace"], "recorded_optimal")
            reused_examples.append(ex)
            if writer is not None:
                writer.write_example(ex)
        if verbose and reused_examples:
            print(
                f"[canonical-stage2b] harvested {len(reused_examples)} free recorded_optimal traces; "
                f"{len(need_teacher)} teacher spots queued",
                flush=True,
            )
        newly_sampled, misses, stopped_by_deadline = _run_teacher_candidates(
            need_teacher,
            teacher_fn=teacher_fn,
            build_row_fn=lambda c, t: _build_2b(c, t, teacher_cot_source),
            workers=workers,
            deadline_epoch=deadline_epoch,
            writer=writer,
            max_teacher_spots=max_teacher_spots,
            label="canonical-stage2b",
            verbose=verbose,
        )
    finally:
        if writer is not None:
            writer.close()

    examples.extend(reused_examples)
    examples.extend(newly_sampled)
    if misses:
        rejected["rejection_sampled_miss"] = rejected.get("rejection_sampled_miss", 0) + misses

    if examples and len(examples) >= 4 and max_class_share < 1.0:
        validate_class_imbalance(examples, max_share=max_class_share)

    stats: dict[str, Any] = {
        "schema": CANONICAL_SFT_SCHEMA,
        "total": len(examples),
        "reused_optimal_this_run": len(reused_examples),
        "rejection_sampled_this_run": len(newly_sampled),
        "teacher_candidates_queued": len(need_teacher),
        "stopped_by_deadline": stopped_by_deadline,
        "by_street": {},
        "by_action": {},
        "by_cot_source": {},
        "with_hud": sum(1 for e in examples if e["meta"].get("has_hud")),
        "with_notebook": sum(1 for e in examples if e["meta"].get("has_notebook")),
        "mean_weight": (
            round(sum(e["weight"] for e in examples) / len(examples), 3) if examples else 0.0
        ),
        "rejected": rejected,
    }
    for ex in examples:
        st = ex["meta"]["street"]
        stats["by_street"][st] = stats["by_street"].get(st, 0) + 1
        stats["by_action"][ex["action"]] = stats["by_action"].get(ex["action"], 0) + 1
        src = ex["meta"].get("cot_source", "unknown")
        stats["by_cot_source"][src] = stats["by_cot_source"].get(src, 0) + 1
    return examples, stats


def build_canonical_stage2b_from_run_dir(
    run_dir: str | Path,
    *,
    teacher_fn: Any,
    require_graded: bool = True,
    use_optimal_label: bool = True,
    min_delta_ev_bb: float = 0.0,
    hud_window: int = cs.DEFAULT_HUD_WINDOW,
    extra_seed_blocklist: Iterable[int] = (),
    exclude_hashes: set[str] | None = None,
    max_class_share: float = DEFAULT_MAX_CLASS_SHARE,
    allow_sealed_seeds: bool = False,
    reuse_optimal_traces: bool = True,
    prioritize_by_ev: bool = True,
    workers: int = 1,
    deadline_epoch: float | None = None,
    out_path: str | Path | None = None,
    resume: bool = False,
    max_teacher_spots: int | None = None,
    verbose: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Single-run-directory wrapper around :func:`build_canonical_stage2b_from_run_dirs`."""
    return build_canonical_stage2b_from_run_dirs(
        [run_dir],
        teacher_fn=teacher_fn,
        require_graded=require_graded,
        use_optimal_label=use_optimal_label,
        min_delta_ev_bb=min_delta_ev_bb,
        hud_window=hud_window,
        extra_seed_blocklist=extra_seed_blocklist,
        exclude_hashes=exclude_hashes,
        max_class_share=max_class_share,
        allow_sealed_seeds=allow_sealed_seeds,
        reuse_optimal_traces=reuse_optimal_traces,
        prioritize_by_ev=prioritize_by_ev,
        workers=workers,
        deadline_epoch=deadline_epoch,
        out_path=out_path,
        resume=resume,
        max_teacher_spots=max_teacher_spots,
        verbose=verbose,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build full-table CoT SFT datasets (Stage 2A/2B).")
    subparsers = parser.add_subparsers(dest="stage", required=True)

    c2a = subparsers.add_parser(
        "canonical-stage2a",
        help="Build poker_action_v2 PokerBench SFT with exact PlayerView+decision_aids and STaR rejection-sampled CoT.",
    )
    c2a.add_argument("--input", required=True, help="PokerBench train JSONL")
    c2a.add_argument("--out", required=True, help="Output JSONL path")
    c2a.add_argument("--manifest", required=True, help="Manifest JSON path")
    c2a.add_argument("--stats", default=None, help="Stats JSON path")
    c2a.add_argument("--teacher-backend", choices=["local", "tinker-free", "tinker-free-rationalize"], default="local")
    c2a.add_argument("--teacher-endpoint", default=None, help="Local llama-server endpoint (127.0.0.1 only, required for --teacher-backend local)")
    c2a.add_argument("--teacher-model", default=None, help="Model alias (defaults to thinkingmachines/Inkling-2-Mini:peft:65536:free for tinker-free)")
    c2a.add_argument("--attempts", type=int, default=2, help="Rejection sampling attempts / num_samples per spot")
    c2a.add_argument("--temperature", type=float, default=0.35)
    c2a.add_argument("--max-tokens", type=int, default=2048)
    c2a.add_argument("--reasoning-effort", default="low")
    c2a.add_argument("--tinker-effort", type=float, default=0.2, help="Tinker TmlV0Renderer effort in [0.0, 1.0) (0.2 matches local low)")
    c2a.add_argument("--sizing-rel-tol", type=float, default=0.10)
    c2a.add_argument("--workers", type=int, default=1, help="Parallel local teacher worker threads")
    c2a.add_argument("--resume", action="store_true", help="Resume incrementally from existing --out and .attempted.jsonl")
    c2a.add_argument("--stop-at", default=None, help="Local wall-clock deadline HH:MM (or ISO timestamp)")
    c2a.add_argument("--max-minutes", type=float, default=None, help="Hard runtime cap in minutes")
    c2a.add_argument("--max-teacher-spots", type=int, default=None, help="Max candidate spots to query teacher on this run")
    c2a.add_argument("--limit", type=int, default=None, help="Optional max input rows to read")
    c2a.add_argument("--exclude-prompts", nargs="*", default=[])
    c2a.add_argument("--max-class-share", type=float, default=1.0)
    c2a.add_argument("--verbose", action="store_true")
    c2a.set_defaults(stage_name="canonical-stage2a")

    c2b = subparsers.add_parser(
        "canonical-stage2b",
        help="Build poker_action_v2 Rust-lab SFT from run dirs (real seat-0 HUDs + decisions.jsonl EV grades + STaR CoT).",
    )
    c2b.add_argument("--run-dirs", nargs="+", required=True, help="One or more Rust run directories containing seat-0.jsonl")
    c2b.add_argument("--out", required=True, help="Output JSONL path")
    c2b.add_argument("--manifest", required=True, help="Manifest JSON path")
    c2b.add_argument("--stats", default=None, help="Stats JSON path")
    c2b.add_argument("--teacher-backend", choices=["local", "tinker-free", "tinker-free-rationalize"], default="local")
    c2b.add_argument("--only-actions", default=None, help="Optional comma-separated action filter (e.g. raise_to,fold)")
    c2b.add_argument("--retry-misses", action="store_true", help="On --resume, skip already-accepted rows in --out but retry previous misses")
    c2b.add_argument("--teacher-endpoint", default=None, help="Local llama-server endpoint (127.0.0.1 only, required for --teacher-backend local)")
    c2b.add_argument("--teacher-model", default=None, help="Model alias (defaults to thinkingmachines/Inkling-2-Mini:peft:65536:free for tinker-free)")
    c2b.add_argument("--attempts", type=int, default=2)
    c2b.add_argument("--temperature", type=float, default=0.35)
    c2b.add_argument("--max-tokens", type=int, default=2048)
    c2b.add_argument("--reasoning-effort", default="low")
    c2b.add_argument("--tinker-effort", type=float, default=0.2, help="Tinker TmlV0Renderer effort in [0.0, 1.0) (0.2 matches local low)")
    c2b.add_argument("--sizing-rel-tol", type=float, default=0.15)
    c2b.add_argument("--workers", type=int, default=1, help="Parallel local teacher worker threads")
    c2b.add_argument("--resume", action="store_true", help="Resume incrementally from existing --out and .attempted.jsonl")
    c2b.add_argument("--stop-at", default=None, help="Local wall-clock deadline HH:MM (or ISO timestamp)")
    c2b.add_argument("--max-minutes", type=float, default=None, help="Hard runtime cap in minutes")
    c2b.add_argument("--max-teacher-spots", type=int, default=None, help="Max teacher spots to attempt on this run")
    c2b.add_argument("--no-reuse-optimal", action="store_true", help="Do not reuse recorded optimal <think> traces from model-private.jsonl")
    c2b.add_argument("--no-prioritize-by-ev", action="store_true", help="Keep chronological order instead of sorting highest-EV-regret spots first")
    c2b.add_argument("--allow-sealed-seeds", action="store_true", help="Allow sealed seed ranges")
    c2b.add_argument("--include-ungraded", action="store_true", help="Include preflop/flop spots without turn/river grades")
    c2b.add_argument("--min-delta-ev-bb", type=float, default=0.0)
    c2b.add_argument("--exclude-prompts", nargs="*", default=[])
    c2b.add_argument("--seed-blocklist", default="")
    c2b.add_argument("--seed-blocklist-file", default=None)
    c2b.add_argument("--max-class-share", type=float, default=1.0)
    c2b.add_argument("--verbose", action="store_true")
    c2b.set_defaults(stage_name="canonical-stage2b")

    stage2a = subparsers.add_parser(
        "stage2a", help="Legacy: convert PokerBench train rows into policy.v1 CoT SFT."
    )
    stage2a.add_argument("--input", required=True, help="PokerBench train JSONL")
    stage2a.add_argument("--out", required=True, help="Output JSONL path")
    stage2a.add_argument("--manifest", required=True, help="Manifest JSON path")
    stage2a.add_argument("--stats", default=None, help="Stats JSON path")
    stage2a.add_argument(
        "--exclude-prompts",
        nargs="*",
        default=[],
        help="Held-out dev/test/exam files for the prompt-leakage guard",
    )
    stage2a.add_argument(
        "--max-class-share",
        type=float,
        default=DEFAULT_MAX_CLASS_SHARE,
        help="Maximum allowed share per action class",
    )
    stage2a.set_defaults(stage_name="stage2a")

    stage2b = subparsers.add_parser(
        "stage2b", help="Convert Rust lab session records into policy.v1 CoT SFT."
    )
    stage2b.add_argument("--input", required=True, help="Lab hand/trace JSONL or .jsonl.gz")
    stage2b.add_argument("--out", required=True, help="Output JSONL path")
    stage2b.add_argument("--manifest", required=True, help="Manifest JSON path")
    stage2b.add_argument("--stats", default=None, help="Stats JSON path")
    stage2b.add_argument(
        "--exclude-prompts",
        nargs="*",
        default=[],
        help="Held-out dev/test/exam files for the prompt-leakage guard",
    )
    stage2b.add_argument(
        "--hero-seat",
        type=int,
        default=None,
        help="Hero seat for hand records (default: the record's model_seat, else 0)",
    )
    stage2b.add_argument(
        "--seed-source",
        default=None,
        help="Evaluator JSONL line-aligned with seat trace input (supplies seeds)",
    )
    stage2b.add_argument(
        "--seed-blocklist",
        default="",
        help="Extra reserved seeds (comma/space separated, 'a-b' ranges allowed)",
    )
    stage2b.add_argument(
        "--seed-blocklist-file",
        default=None,
        help="Sealed seed-list file (one seed or 'a-b' range per line)",
    )
    stage2b.add_argument(
        "--max-class-share",
        type=float,
        default=DEFAULT_MAX_CLASS_SHARE,
        help="Maximum allowed share per action class",
    )
    stage2b.set_defaults(stage_name="stage2b")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.stage_name in ("canonical-stage2a", "canonical-stage2b"):
            deadline = parse_stop_at(args.stop_at, args.max_minutes)
            teacher_cot_source = "rejection_sampled"
            if args.teacher_backend in ("tinker-free", "tinker-free-rationalize"):
                tinker_model = args.teacher_model or "thinkingmachines/Inkling-2-Mini:peft:65536:free"
                # Never cross the 05:30 training window boundary.
                window_cap = parse_stop_at("05:25")
                if deadline is None or (window_cap is not None and window_cap < deadline):
                    deadline = window_cap
                if args.teacher_backend == "tinker-free-rationalize":
                    teacher_cot_source = "star_rationalized"
                    teacher = make_tinker_free_rationalization_teacher(
                        tinker_model,
                        attempts=args.attempts,
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                        effort=args.tinker_effort,
                        sizing_rel_tol=args.sizing_rel_tol,
                        deadline_epoch=deadline,
                    )
                else:
                    teacher = make_tinker_free_rejection_teacher(
                        tinker_model,
                        attempts=args.attempts,
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                        effort=args.tinker_effort,
                        sizing_rel_tol=args.sizing_rel_tol,
                        deadline_epoch=deadline,
                    )
            else:
                if not args.teacher_endpoint or not args.teacher_model:
                    raise ValueError("--teacher-endpoint and --teacher-model are required for --teacher-backend local")
                teacher = make_local_rejection_teacher(
                    args.teacher_endpoint,
                    args.teacher_model,
                    attempts=args.attempts,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    reasoning_effort=args.reasoning_effort,
                    sizing_rel_tol=args.sizing_rel_tol,
                    deadline_epoch=deadline,
                )
            exclude = collect_exclude_hashes(args.exclude_prompts) if args.exclude_prompts else None
            out = Path(args.out)
            if args.stage_name == "canonical-stage2a":
                raw_rows = list(load_dataset_rows(str(args.input)))
                if args.limit is not None:
                    raw_rows = raw_rows[: args.limit]
                examples, stats = build_canonical_stage2a_examples(
                    raw_rows,
                    teacher_fn=teacher,
                    exclude_hashes=exclude,
                    max_class_share=args.max_class_share,
                    workers=args.workers,
                    deadline_epoch=deadline,
                    out_path=out,
                    resume=args.resume,
                    max_teacher_spots=args.max_teacher_spots,
                    verbose=args.verbose,
                )
                src_label = str(args.input)
            else:
                extra_blocklist: set[int] = set()
                if args.seed_blocklist:
                    extra_blocklist |= parse_seed_spec(args.seed_blocklist)
                if args.seed_blocklist_file:
                    extra_blocklist |= load_seed_blocklist_file(args.seed_blocklist_file)
                only_actions = (
                    {a.strip().lower() for a in args.only_actions.split(",") if a.strip()}
                    if args.only_actions
                    else None
                )
                examples, stats = build_canonical_stage2b_from_run_dirs(
                    args.run_dirs,
                    teacher_fn=teacher,
                    require_graded=not args.include_ungraded,
                    min_delta_ev_bb=args.min_delta_ev_bb,
                    extra_seed_blocklist=extra_blocklist,
                    exclude_hashes=exclude,
                    max_class_share=args.max_class_share,
                    allow_sealed_seeds=args.allow_sealed_seeds,
                    reuse_optimal_traces=not args.no_reuse_optimal,
                    prioritize_by_ev=not args.no_prioritize_by_ev,
                    workers=args.workers,
                    deadline_epoch=deadline,
                    out_path=out,
                    resume=args.resume,
                    retry_misses=args.retry_misses,
                    only_actions=only_actions,
                    teacher_cot_source=teacher_cot_source,
                    max_teacher_spots=args.max_teacher_spots,
                    verbose=args.verbose,
                )
                src_label = ",".join(args.run_dirs)
            stats_out = Path(args.stats) if args.stats else Path(str(out) + ".stats.json")
            stats_out.parent.mkdir(parents=True, exist_ok=True)
            stats_out.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            manifest = write_manifest(
                args.manifest,
                out,
                schema=CANONICAL_SFT_SCHEMA,
                stage=args.stage_name,
                input=src_label,
                max_class_share=args.max_class_share,
                stats=stats,
            )
            print(f"Wrote {len(examples)} canonical examples to {out}")
            print(f"Stats written to {stats_out}")
            print(f"Manifest written to {args.manifest} (sha256 {manifest['sha256'][:16]}...)")
            return 0

        extra_blocklist = set()
        if args.stage_name == "stage2b":
            if args.seed_blocklist:
                extra_blocklist |= parse_seed_spec(args.seed_blocklist)
            if args.seed_blocklist_file:
                extra_blocklist |= load_seed_blocklist_file(args.seed_blocklist_file)
        run_build(
            args.stage_name,
            args.input,
            args.out,
            args.manifest,
            max_class_share=args.max_class_share,
            exclude_prompts=args.exclude_prompts,
            extra_seed_blocklist=extra_blocklist,
            stats_path=args.stats,
            hero_seat=getattr(args, "hero_seat", None),
            seed_source=getattr(args, "seed_source", None),
        )
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
