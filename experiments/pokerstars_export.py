"""Export poker-lab hand records as PokerStars hand histories for solver EV analysis.

Reads the evaluator-only replay records that poker-lab writes (one JSON object per
line in `evaluator.jsonl`, version 1, see `src/arena.rs`): rules, seed, button,
initial stacks, applied decisions, and the event stream (blind / act / board /
reveal / refund / award). Any recorded session or live match can be converted, so
the resulting text imports into GTOWizard, TexasSolver, or PokerTracker.

Details worth knowing:

- Hole cards are not in the records except at showdown, so they are reconstructed
  by replaying the engine's portable SplitMix64 deck shuffle (`src/cards.rs`) and
  its deal order (`Hand::with_deck`). This is verified against Reveal events.
- Cards serialize as integers 0..51 in the records (rank = code % 13 + 2,
  suit = code // 13 over c/d/h/s) and are rendered as `Ah`, `Td`, ...
- Chip amounts are unitless integers. They are shown as dollars after scaling the
  record's big blind to a display big blind (default: chips are dollars, e.g. a
  1/2 chip game prints $1.00/$2.00). `--blinds 0.50/1.00` rescales every amount.
- By default only the hero's hole cards are dealt visibly (as in a real PokerStars
  file); other seats' cards appear only when they show at showdown. `--redact`
  hides non-hero showdown cards too.

CLI: python3 experiments/pokerstars_export.py <input.jsonl[.gz]> -o <output.txt>
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from datetime import datetime, timedelta
from decimal import Decimal, ROUND_HALF_UP
from itertools import combinations

DEFAULT_DATE = "2026/01/01 00:00:00"
DEFAULT_TABLE = "poker-lab"
RANK_CHARS = "23456789TJQKA"
SUIT_CHARS = "cdhs"
RANK_NAMES = {
    2: "Deuce", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven",
    8: "Eight", 9: "Nine", 10: "Ten", 11: "Jack", 12: "Queen", 13: "King",
    14: "Ace",
}
STREET_ORDER = {"Preflop": 0, "Flop": 1, "Turn": 2, "River": 3}
STREET_LABEL = {0: "before Flop", 1: "on the Flop", 2: "on the Turn", 3: "on the River"}

_MASK64 = (1 << 64) - 1


class ExportError(Exception):
    """A record cannot be exported as written."""


def card_str(card: int) -> str:
    """Render an integer card code (rank = code % 13 + 2, suit = code // 13)."""
    if not 0 <= int(card) <= 51:
        raise ExportError(f"card code {card!r} outside 0..51")
    return RANK_CHARS[int(card) % 13] + SUIT_CHARS[int(card) // 13]


def cards_str(cards) -> str:
    return " ".join(card_str(c) for c in cards)


def _splitmix_next(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & _MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return state, z ^ (z >> 31)


def _rng_below(state: int, n: int) -> tuple[int, int]:
    """The Rust `Rng::below`: uniform via rejection below 2**64 % n."""
    threshold = (1 << 64) % n
    while True:
        state, value = _splitmix_next(state)
        if value >= threshold:
            return state, value % n


def shuffled_deck(seed: int) -> list[int]:
    """Replicate `deck(seed)` from src/cards.rs (Fisher-Yates over 0..51)."""
    cards = list(range(52))
    state = seed
    for i in range(51, 0, -1):
        state, j = _rng_below(state, i + 1)
        cards[i], cards[j] = cards[j], cards[i]
    return cards


def reconstruct_holes(record: dict) -> dict[int, list[int]]:
    """Hole cards per seat: explicit `holes` when present (non-engine sources
    such as the live arena), otherwise replayed from the record's seed."""
    if record.get("holes") is not None:
        return _explicit_holes(record)
    seed = record.get("seed")
    if seed is None:
        raise ExportError("record has no seed")
    seed = int(seed)
    if not 0 <= seed < 1 << 64:
        raise ExportError(f"seed {seed} outside u64")
    stacks = record.get("initial_stacks")
    if not isinstance(stacks, list) or not 2 <= len(stacks) <= 6:
        raise ExportError("initial_stacks must list 2..6 seats")
    button = record.get("button")
    if not isinstance(button, int) or not 0 <= button < len(stacks):
        raise ExportError(f"button {button!r} invalid for {len(stacks)} seats")
    deck = shuffled_deck(seed)
    seats = len(stacks)
    holes: dict[int, list[int]] = {s: [None, None] for s in range(seats)}
    drawn = 0
    for round_ in (0, 1):
        for offset in range(1, seats + 1):
            seat = (button + offset) % seats
            holes[seat][round_] = deck[len(deck) - 1 - drawn]
            drawn += 1
    return holes


def _explicit_holes(record: dict) -> dict[int, list[int]]:
    """Validate and return the record's explicit per-seat hole cards."""
    stacks = record.get("initial_stacks")
    if not isinstance(stacks, list) or not 2 <= len(stacks) <= 6:
        raise ExportError("initial_stacks must list 2..6 seats")
    listed = record["holes"]
    if not isinstance(listed, list) or len(listed) != len(stacks):
        raise ExportError("holes must give one entry per seat")
    holes: dict[int, list[int]] = {}
    for seat, pair in enumerate(listed):
        if not isinstance(pair, list) or len(pair) != 2:
            raise ExportError(f"holes for seat {seat} must be two card codes")
        for card in pair:
            if not isinstance(card, int) or not 0 <= card <= 51:
                raise ExportError(f"bad hole card {card!r} for seat {seat}")
        holes[seat] = [int(pair[0]), int(pair[1])]
    return holes


def _rank_five(cards) -> tuple:
    """Score one 5-card hand; larger tuples are stronger (categories 8..0)."""
    ranks = sorted((c % 13 + 2 for c in cards), reverse=True)
    flush = len({c // 13 for c in cards}) == 1
    counts: dict[int, int] = {}
    for rank in ranks:
        counts[rank] = counts.get(rank, 0) + 1
    groups = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
    shape = tuple(count for _, count in groups)
    unique = sorted(counts, reverse=True)
    straight_high = 0
    if len(unique) == 5:
        if unique[0] - unique[4] == 4:
            straight_high = unique[0]
        elif unique == [14, 5, 4, 3, 2]:
            straight_high = 5
    if flush and straight_high:
        return (8, straight_high)
    if shape == (4, 1):
        return (7, groups[0][0], groups[1][0])
    if shape == (3, 2):
        return (6, groups[0][0], groups[1][0])
    if flush:
        return (5, *ranks)
    if straight_high:
        return (4, straight_high)
    if shape == (3, 1, 1):
        return (3, groups[0][0], groups[1][0], groups[2][0])
    if shape == (2, 2, 1):
        return (2, groups[0][0], groups[1][0], groups[2][0])
    if shape == (2, 1, 1, 1):
        return (1, groups[0][0], groups[1][0], groups[2][0], groups[3][0])
    return (0, *ranks)


def rank_seven(cards) -> tuple:
    """Best 5-card score from 5..7 cards (the strongest of all 5-card subsets)."""
    if not 5 <= len(cards) <= 7:
        raise ExportError(f"ranking needs 5..7 cards, got {len(cards)}")
    return max(_rank_five(hand) for hand in combinations(cards, 5))


def describe_score(score: tuple) -> str:
    """PokerStars-style description for a `rank_seven` score."""
    category = score[0]
    if category == 8:
        if score[1] == 14:
            return "a royal flush"
        return f"a straight flush, {_rank_name(score[1])} high"
    if category == 7:
        return f"four of a kind, {_plural(score[1])}"
    if category == 6:
        return f"a full house, {_plural(score[1])} full of {_plural(score[2])}"
    if category == 5:
        return f"a flush, {_rank_name(score[1])} high"
    if category == 4:
        if score[1] == 14:
            return "a straight, Ten to Ace"
        return f"a straight, {_rank_name(score[1])} high"
    if category == 3:
        return f"three of a kind, {_plural(score[1])}"
    if category == 2:
        return f"two pair, {_plural(score[1])} and {_plural(score[2])}"
    if category == 1:
        return f"a pair of {_plural(score[1])}"
    return f"high card, {_rank_name(score[1])}"


def describe_hand(cards) -> str:
    return describe_score(rank_seven(cards))


def _rank_name(rank: int) -> str:
    return RANK_NAMES[rank]


def _plural(rank: int) -> str:
    return "Sixes" if rank == 6 else RANK_NAMES[rank] + "s"


def read_records(path: str) -> list[dict]:
    """Read hand records from JSON / JSONL / .jsonl.gz (or a list of records)."""
    if not os.path.exists(path):
        raise ExportError(f"input file not found: {path}")
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            text = handle.read()
    else:
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
    try:
        whole = json.loads(text)
    except json.JSONDecodeError:
        whole = None
    if isinstance(whole, dict):
        return [whole]
    if isinstance(whole, list):
        return whole
    records = []
    for number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise ExportError(f"{path} line {number}: {error}") from error
    return records


class Exporter:
    """Convert records to PokerStars hand-history text with fixed options."""

    def __init__(
        self,
        hero: str = "Hero",
        hero_seat: int = 0,
        blinds: str | None = None,
        table: str = DEFAULT_TABLE,
        date: str = DEFAULT_DATE,
        redact: bool = False,
        seat_names: list[str] | None = None,
    ) -> None:
        if hero_seat < 0:
            raise ExportError("hero seat must be >= 0")
        self.hero = hero
        self.hero_seat = hero_seat
        self.table = table
        self.redact = redact
        # Optional display names per seat index; default is Player<N>.
        self.seat_names = list(seat_names) if seat_names else None
        self._date_base = self._parse_date(date)
        self._raw_date = date if self._date_base is None else None
        display_sb, display_bb = self._parse_blinds(blinds)
        self._display_sb = display_sb
        self._display_bb = display_bb
        self._fixed_blinds = blinds is not None

    @staticmethod
    def _parse_blinds(blinds: str | None) -> tuple[Decimal, Decimal]:
        if blinds is None:
            return Decimal(1), Decimal(2)
        parts = str(blinds).replace("$", "").split("/")
        if len(parts) != 2:
            raise ExportError("--blinds expects SMALL/BIG, e.g. 0.50/1.00")
        try:
            small, big = Decimal(parts[0]), Decimal(parts[1])
        except ArithmeticError as error:
            raise ExportError(f"bad --blinds {blinds!r}") from error
        if small <= 0 or big < small:
            raise ExportError("--blinds needs 0 < small <= big")
        return small, big

    @staticmethod
    def _parse_date(date: str):
        try:
            return datetime.strptime(str(date).strip(), "%Y/%m/%d %H:%M:%S")
        except ValueError:
            return None

    def export(self, records: list[dict]) -> str:
        blocks = [self._export_record(record, index) for index, record in enumerate(records)]
        return "\n\n".join("\n".join(block) for block in blocks) + ("\n" if blocks else "")

    def _name(self, seat: int) -> str:
        if seat == self.hero_seat:
            return self.hero
        if self.seat_names is not None and seat < len(self.seat_names):
            return self.seat_names[seat]
        return f"Player{seat + 1}"

    def _money(self, chips: int, record: dict) -> str:
        """Chips to '$X.XX', scaled so the record's big blind prints as the
        configured display big blind."""
        big = record.get("rules", {}).get("big_blind", 0)
        if not big:
            raise ExportError("record rules need a big_blind")
        if self._fixed_blinds:
            amount = Decimal(int(chips)) * self._display_bb / Decimal(int(big))
        else:
            amount = Decimal(int(chips))
        return f"${amount.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)}"

    def _blinds_header(self, record: dict) -> str:
        big = record.get("rules", {}).get("big_blind", 0)
        small = record.get("rules", {}).get("small_blind", 0)
        if not small or not big:
            raise ExportError("record rules need small_blind and big_blind")
        if self._fixed_blinds:
            scale = self._display_bb / Decimal(int(big))
            sb = (Decimal(int(small)) * scale).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            bb = self._display_bb.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        else:
            sb = Decimal(int(small)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            bb = Decimal(int(big)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        return f"${sb}/${bb}"

    def _timestamp(self, index: int, record: dict | None = None) -> str:
        # A record's own timestamp (e.g. a live session hand) wins over the
        # synthetic base date, which is only used for engine replay records.
        own = (record or {}).get("timestamp")
        if own:
            own_date = self._parse_date(str(own).removesuffix(" ET"))
            if own_date is not None:
                return f"{own_date.strftime('%Y/%m/%d %H:%M:%S')} ET"
        if self._raw_date is not None:
            return f"{self._raw_date} ET"
        moment = self._date_base + timedelta(seconds=index)
        return moment.strftime("%Y/%m/%d %H:%M:%S") + " ET"

    def _export_record(self, record: dict, index: int) -> list[str]:
        self._validate(record)
        seats = len(record["initial_stacks"])
        if self.hero_seat >= seats:
            raise ExportError(f"hero seat {self.hero_seat} out of range for {seats} seats")
        holes = reconstruct_holes(record)
        hand_id = record.get("hand_id", record.get("seed"))
        if hand_id is None:
            raise ExportError("record needs a hand_id or seed")
        lines = [
            f"PokerStars Hand #{hand_id}: Hold'em No Limit "
            f"({self._blinds_header(record)} USD) - {self._timestamp(index, record)}",
            f"Table '{self.table}' {seats}-max Seat #{record['button'] + 1} is the button",
        ]
        for seat in range(seats):
            lines.append(
                f"Seat {seat + 1}: {self._name(seat)} "
                f"({self._money(record['initial_stacks'][seat], record)} in chips)"
            )
        return lines + self._body(record, seats, holes)

    @staticmethod
    def _validate(record: dict) -> None:
        if not isinstance(record, dict):
            raise ExportError("record must be a JSON object")
        if record.get("version") != 1:
            raise ExportError(f"unsupported record version {record.get('version')!r}")
        rules = record.get("rules")
        if not isinstance(rules, dict) or "small_blind" not in rules or "big_blind" not in rules:
            raise ExportError("record needs rules with blinds")

    def _body(self, record: dict, seats: int, holes: dict[int, list[int]]) -> list[str]:
        lines: list[str] = []
        stacks = [int(s) for s in record["initial_stacks"]]
        committed = [0] * seats  # total chips each seat has put in the pot
        street_committed = [0] * seats
        current = int(record["rules"]["big_blind"])  # the engine opens at the big blind
        street = 0
        board: list[int] = []
        folder_street: dict[int, int] = {}
        hole_shown = False
        settled: list[dict] | None = None
        blind_count = 0
        events = record.get("events", [])
        # The engine settles refunds after the runout, but PokerStars expects the
        # "Uncalled bet" line right after the final betting action of the street,
        # before any later board cards. Refunds only ever trail the last action.
        refund_lines = self._refund_lines(
            [e for e in events if e.get("event") == "refund"], record
        )
        last_act = max(
            (i for i, e in enumerate(events) if e.get("event") == "act"), default=None
        )
        refunds_emitted = False

        def emit_holes() -> None:
            nonlocal hole_shown
            if hole_shown:
                return
            hole_shown = True
            lines.append("*** HOLE CARDS ***")
            if self.hero_seat in holes and all(c is not None for c in holes[self.hero_seat]):
                lines.append(f"Dealt to {self.hero} [{cards_str(holes[self.hero_seat])}]")

        for position, event in enumerate(events):
            kind = event.get("event")
            if kind == "refund":
                continue  # already rendered inline after the final betting action
            if settled is None and kind in ("reveal", "award"):
                settled = [e for e in events[position:] if e.get("event") != "refund"]
                break
            if kind == "blind":
                seat, amount = int(event["seat"]), int(event["amount"])
                stacks[seat] -= amount
                street_committed[seat] += amount
                committed[seat] += amount
                suffix = " and is all-in" if stacks[seat] == 0 else ""
                role = "small blind" if blind_count == 0 else "big blind"
                blind_count += 1
                lines.append(
                    f"{self._name(seat)}: posts {role} {self._money(amount, record)}{suffix}"
                )
            elif kind == "act":
                emit_holes()
                seat = int(event["seat"])
                action = event.get("action", {})
                atype = action.get("type")
                if atype == "fold":
                    folder_street[seat] = street
                    lines.append(f"{self._name(seat)}: folds")
                elif atype == "check":
                    lines.append(f"{self._name(seat)}: checks")
                elif atype == "call":
                    owed = current - street_committed[seat]
                    paid = max(0, min(owed, stacks[seat]))
                    stacks[seat] -= paid
                    street_committed[seat] += paid
                    committed[seat] += paid
                    suffix = " and is all-in" if stacks[seat] == 0 and paid > 0 else ""
                    lines.append(
                        f"{self._name(seat)}: calls {self._money(paid, record)}{suffix}"
                    )
                elif atype == "raise_to":
                    to = int(action["amount"])
                    paid = to - street_committed[seat]
                    stacks[seat] -= paid
                    street_committed[seat] += paid
                    committed[seat] += paid
                    suffix = " and is all-in" if stacks[seat] == 0 else ""
                    if current == 0:
                        lines.append(f"{self._name(seat)}: bets {self._money(paid, record)}{suffix}")
                    else:
                        lines.append(
                            f"{self._name(seat)}: raises {self._money(to - current, record)} "
                            f"to {self._money(to, record)}{suffix}"
                        )
                    current = to
                else:
                    raise ExportError(f"unknown action {atype!r}")
                if position == last_act and refund_lines:
                    lines.extend(refund_lines)
                    refunds_emitted = True
            elif kind == "board":
                emit_holes()
                label = event.get("street")
                if label not in STREET_ORDER:
                    raise ExportError(f"unknown street {label!r}")
                street = STREET_ORDER[label]
                board = [int(c) for c in event.get("cards", [])]
                if label == "Flop":
                    lines.append(f"*** FLOP *** [{cards_str(board)}]")
                elif label == "Turn":
                    lines.append(f"*** TURN *** [{cards_str(board[:3])}] [{cards_str(board[3:])}]")
                elif label == "River":
                    lines.append(
                        f"*** RIVER *** [{cards_str(board[:4])}] [{cards_str(board[4:])}]"
                    )
                current = 0
                street_committed = [0] * seats
            else:
                raise ExportError(f"unknown event {kind!r}")
        emit_holes()
        if refund_lines and not refunds_emitted:
            lines.extend(refund_lines)
        if settled is None:
            settled = []
        return lines + self._settlement(
            record, settled, holes, board, folder_street, street, committed
        )

    def _refund_lines(self, refunds: list[dict], record: dict) -> list[str]:
        """One merged 'Uncalled bet' line per seat, in first-appearance order."""
        totals: dict[int, int] = {}
        for refund in refunds:
            seat, amount = int(refund["seat"]), int(refund["amount"])
            totals[seat] = totals.get(seat, 0) + amount
        return [
            f"Uncalled bet ({self._money(amount, record)}) returned to {self._name(seat)}"
            for seat, amount in totals.items()
        ]

    @staticmethod
    def _merge_awards(awards: list[dict]) -> list[dict]:
        """Merge consecutive award tiers with the same eligible set.

        The engine cuts a tier at every distinct committed total, including
        folded seats' blinds, so one logical pot can arrive as several awards
        whose eligible (live) players are identical. True side pots differ in
        who is eligible. Returns pots as {"amount", "winners", "shares"} in
        ascending level order (main pot first).
        """
        pots: list[dict] = []
        for award in awards:
            eligible = tuple(award.get("eligible", []))
            winners = [int(w) for w in award.get("winners", [])]
            if not winners:
                raise ExportError("award has no winners")
            if pots and pots[-1]["eligible"] == eligible:
                pot = pots[-1]
                pot["amount"] += int(award.get("amount", 0))
                for seat, share in zip(award.get("winners", []), award.get("shares", [])):
                    pot["shares"][int(seat)] = pot["shares"].get(int(seat), 0) + int(share)
                for winner in winners:
                    if winner not in pot["winners"]:
                        pot["winners"].append(winner)
            else:
                pots.append(
                    {
                        "eligible": eligible,
                        "amount": int(award.get("amount", 0)),
                        "winners": winners,
                        "shares": {
                            int(seat): int(share)
                            for seat, share in zip(
                                award.get("winners", []), award.get("shares", [])
                            )
                        },
                    }
                )
        return pots

    @staticmethod
    def _pot_label(index: int, count: int) -> str:
        if count == 1:
            return "pot"
        if index == 0:
            return "main pot"
        if count == 2:
            return "side pot"
        return f"side pot-{index}"

    @staticmethod
    def _summary_pot_label(index: int, count: int) -> str:
        if index == 0:
            return "Main pot"
        if count == 2:
            return "Side pot"
        return f"Side pot-{index}"

    @staticmethod
    def _position_tags(seat: int, button: int, seats: int) -> str:
        """PokerStars summary tags, e.g. '(button) (small blind)' heads-up."""
        small = button if seats == 2 else (button + 1) % seats
        big = (small + 1) % seats
        roles = []
        if seat == button:
            roles.append("button")
        if seat == small:
            roles.append("small blind")
        if seat == big:
            roles.append("big blind")
        if not roles:
            return ""
        return " ".join(f"({role})" for role in roles) + " "

    def _settlement(
        self,
        record: dict,
        settled: list[dict],
        holes: dict[int, list[int]],
        board: list[int],
        folder_street: dict[int, int],
        street: int,
        committed: list[int],
    ) -> list[str]:
        lines: list[str] = []
        reveals: list[dict] = []
        awards: list[dict] = []
        for event in settled:
            kind = event.get("event")
            if kind == "reveal":
                reveals.append(event)
            elif kind == "award":
                awards.append(event)
            else:
                raise ExportError(f"unknown settlement event {kind!r}")
        pots = self._merge_awards(awards)
        won: dict[int, int] = {}
        for pot in pots:
            for seat, share in pot["shares"].items():
                won[seat] = won.get(seat, 0) + share
        if reveals:
            lines.append("*** SHOW DOWN ***")
            for reveal in reveals:
                seat = int(reveal["seat"])
                cards = [int(c) for c in reveal.get("cards", [])]
                # Redaction keeps showdown winners' cards (they are public in
                # PokerStars) and hides only losing non-hero hands.
                if seat == self.hero_seat or not self.redact or seat in won:
                    known = cards or holes.get(seat, [])
                    score = rank_seven([*known, *board]) if board else rank_seven(known)
                    lines.append(
                        f"{self._name(seat)}: shows [{cards_str(known)}] ({describe_score(score)})"
                    )
                else:
                    lines.append(f"{self._name(seat)}: mucks hand")
        for index in reversed(range(len(pots))):
            label = self._pot_label(index, len(pots))
            for seat in pots[index]["winners"]:
                share = pots[index]["shares"].get(seat, 0)
                lines.append(
                    f"{self._name(seat)} collected {self._money(share, record)} from {label}"
                )
        lines += self._summary(
            record, pots, won, reveals, board, folder_street, committed, holes
        )
        return lines

    def _summary(
        self,
        record: dict,
        pots: list[dict],
        won: dict[int, int],
        reveals: list[dict],
        board: list[int],
        folder_street: dict[int, int],
        committed: list[int],
        holes: dict[int, list[int]],
    ) -> list[str]:
        total = sum(pot["amount"] for pot in pots)
        pot_line = f"Total pot {self._money(total, record)}"
        if len(pots) > 1:
            breakdown = " ".join(
                f"{self._summary_pot_label(index, len(pots))} "
                f"{self._money(pot['amount'], record)}."
                for index, pot in enumerate(pots)
            )
            pot_line = f"{pot_line} {breakdown}"
        lines = ["*** SUMMARY ***", f"{pot_line} | Rake $0.00"]
        if board:
            lines.append(f"Board [{cards_str(board)}]")
        revealed = {int(r["seat"]): [int(c) for c in r.get("cards", [])] for r in reveals}
        seats = len(record["initial_stacks"])
        button = int(record["button"])
        for seat in range(seats):
            tags = self._position_tags(seat, button, seats)
            name = f"{self._name(seat)} {tags}".rstrip()
            share = won.get(seat, 0)
            if seat in revealed:
                cards = revealed[seat] or holes.get(seat, [])
                visible = seat == self.hero_seat or not self.redact or share
                if visible:
                    known = cards or holes.get(seat, [])
                    score = rank_seven([*known, *board]) if board else rank_seven(known)
                    detail = f"showed [{cards_str(known)}] and "
                    detail += (
                        f"won ({self._money(share, record)}) with {describe_score(score)}"
                        if share
                        else f"lost with {describe_score(score)}"
                    )
                else:
                    detail = "mucked"
                lines.append(f"Seat {seat + 1}: {name} {detail}")
            elif share:
                lines.append(f"Seat {seat + 1}: {name} collected ({self._money(share, record)})")
            elif seat in folder_street:
                line = f"Seat {seat + 1}: {name} folded {STREET_LABEL[folder_street[seat]]}"
                if committed[seat] == 0:
                    line += " (didn't bet)"
                lines.append(line)
            else:
                lines.append(f"Seat {seat + 1}: {name} mucked")
        return lines

    @staticmethod
    def _pot_total(record: dict) -> int:
        return sum(int(e.get("amount", 0)) for e in record.get("events", []) if e.get("event") == "award")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export poker-lab hand records as PokerStars hand histories."
    )
    parser.add_argument("input", help="hand records: .json, .jsonl, or .jsonl.gz")
    parser.add_argument("-o", "--output", help="output file (default: stdout)")
    parser.add_argument("--hero", default="Hero", help="hero display name (default: Hero)")
    parser.add_argument("--seat", type=int, default=0, help="hero seat index (default: 0)")
    parser.add_argument(
        "--blinds",
        default=None,
        help='display stakes as SMALL/BIG, e.g. "0.50/1.00" (default: chip values as dollars)',
    )
    parser.add_argument("--table", default=DEFAULT_TABLE, help="table name (default: poker-lab)")
    parser.add_argument(
        "--date",
        default=DEFAULT_DATE,
        help='base timestamp "YYYY/MM/DD HH:MM:SS" (hands advance one second each)',
    )
    parser.add_argument(
        "--redact",
        action="store_true",
        help="hide non-hero showdown cards",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        exporter = Exporter(
            hero=args.hero,
            hero_seat=args.seat,
            blinds=args.blinds,
            table=args.table,
            date=args.date,
            redact=args.redact,
        )
        text = exporter.export(read_records(args.input))
    except ExportError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except OSError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
