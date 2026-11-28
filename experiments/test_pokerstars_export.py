"""Tests for the PokerStars hand-history exporter (pokerstars_export.py).

Covers card rendering, the SplitMix64 deck replication, hand descriptions,
JSON/JSONL/gzip readers, preflop fold-around, multi-street showdowns with
raises/all-ins/side pots, uncalled-bet returns, blind rescaling, redaction,
the CLI, and round-trip export of two real poker-lab hand records.
"""

import gzip
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pokerstars_export as pse

# Real hand records, captured verbatim from `poker-lab` evaluator.jsonl logs
# (scripted agents, src/arena.rs Record schema, version 1).
REAL_HEADS_UP = json.loads(
    """
    {"version": 1, "rules": {"small_blind": 1, "big_blind": 2}, "seed": 7191089600892374487,
     "button": 0, "initial_stacks": [200, 200],
     "decisions": [{"seat": 0, "proposed": {"Ok": {"type": "raise_to", "amount": 200}},
                    "applied": {"type": "raise_to", "amount": 200}, "error": null},
                   {"seat": 1, "proposed": {"Ok": {"type": "call"}},
                    "applied": {"type": "call"}, "error": null}],
     "events": [{"event": "blind", "seat": 0, "amount": 1},
                {"event": "blind", "seat": 1, "amount": 2},
                {"event": "act", "seat": 0, "action": {"type": "raise_to", "amount": 200}},
                {"event": "act", "seat": 1, "action": {"type": "call"}},
                {"event": "board", "street": "Flop", "cards": [27, 0, 34]},
                {"event": "board", "street": "Turn", "cards": [27, 0, 34, 23]},
                {"event": "board", "street": "River", "cards": [27, 0, 34, 23, 5]},
                {"event": "reveal", "seat": 0, "cards": [32, 14]},
                {"event": "reveal", "seat": 1, "cards": [21, 27]},
                {"event": "award", "amount": 400, "eligible": [0, 1], "winners": [1],
                 "shares": [400]}],
     "final_stacks": [0, 400]}
    """
)

# Six-way preflop all-in with an uncalled excess, a main pot and a side pot.
REAL_SIX_MAX = json.loads(
    """
    {"version": 1, "rules": {"small_blind": 1, "big_blind": 2}, "seed": 14175156974908062646,
     "button": 2, "initial_stacks": [200, 200, 200, 800, 200, 1000],
     "decisions": [],
     "events": [{"event": "blind", "seat": 3, "amount": 1},
                {"event": "blind", "seat": 4, "amount": 2},
                {"event": "act", "seat": 5, "action": {"type": "raise_to", "amount": 1000}},
                {"event": "act", "seat": 0, "action": {"type": "call"}},
                {"event": "act", "seat": 1, "action": {"type": "call"}},
                {"event": "act", "seat": 2, "action": {"type": "call"}},
                {"event": "act", "seat": 3, "action": {"type": "call"}},
                {"event": "act", "seat": 4, "action": {"type": "call"}},
                {"event": "board", "street": "Flop", "cards": [27, 0, 34]},
                {"event": "board", "street": "Turn", "cards": [27, 0, 34, 23]},
                {"event": "board", "street": "River", "cards": [27, 0, 34, 23, 5]},
                {"event": "reveal", "seat": 0, "cards": [24, 49]},
                {"event": "reveal", "seat": 1, "cards": [46, 26]},
                {"event": "reveal", "seat": 2, "cards": [10, 22]},
                {"event": "reveal", "seat": 3, "cards": [38, 11]},
                {"event": "reveal", "seat": 4, "cards": [41, 16]},
                {"event": "reveal", "seat": 5, "cards": [42, 35]},
                {"event": "award", "amount": 1200, "eligible": [0, 1, 2, 3, 4, 5],
                 "winners": [0], "shares": [1200]},
                {"event": "award", "amount": 1200, "eligible": [3, 5], "winners": [3],
                 "shares": [1200]},
                {"event": "refund", "seat": 5, "amount": 200}],
     "final_stacks": [1200, 0, 0, 1200, 0, 200]}
    """
)


def fold_around_record() -> dict:
    """Three seats; the button and the small blind fold, the big blind collects."""
    return {
        "version": 1,
        "rules": {"small_blind": 1, "big_blind": 2},
        "seed": 42,
        "button": 0,
        "initial_stacks": [200, 200, 200],
        "decisions": [],
        "events": [
            {"event": "blind", "seat": 1, "amount": 1},
            {"event": "blind", "seat": 2, "amount": 2},
            {"event": "act", "seat": 0, "action": {"type": "fold"}},
            {"event": "act", "seat": 1, "action": {"type": "fold"}},
            {"event": "award", "amount": 2, "eligible": [1, 2], "winners": [2], "shares": [2]},
            {"event": "refund", "seat": 2, "amount": 1},
        ],
        "final_stacks": [200, 199, 201],
    }


def multistreet_record() -> dict:
    """Three seats; preflop raise, flop check/raise war, both callers all-in,
    turn and river run out, showdown with a main pot and a side pot."""
    return {
        "version": 1,
        "rules": {"small_blind": 1, "big_blind": 2},
        "seed": 7,
        "button": 0,
        "initial_stacks": [200, 200, 200],
        "decisions": [],
        "events": [
            {"event": "blind", "seat": 1, "amount": 1},
            {"event": "blind", "seat": 2, "amount": 2},
            {"event": "act", "seat": 0, "action": {"type": "raise_to", "amount": 6}},
            {"event": "act", "seat": 1, "action": {"type": "call"}},
            {"event": "act", "seat": 2, "action": {"type": "fold"}},
            {"event": "board", "street": "Flop", "cards": [17, 33, 4]},
            {"event": "act", "seat": 1, "action": {"type": "check"}},
            {"event": "act", "seat": 0, "action": {"type": "raise_to", "amount": 8}},
            {"event": "act", "seat": 1, "action": {"type": "raise_to", "amount": 24}},
            {"event": "act", "seat": 0, "action": {"type": "raise_to", "amount": 194}},
            {"event": "act", "seat": 1, "action": {"type": "call"}},
            {"event": "board", "street": "Turn", "cards": [17, 33, 4, 50]},
            {"event": "board", "street": "River", "cards": [17, 33, 4, 50, 12]},
            {"event": "reveal", "seat": 0, "cards": [25, 38]},
            {"event": "reveal", "seat": 1, "cards": [19, 44]},
            {"event": "award", "amount": 6, "eligible": [0, 1], "winners": [0], "shares": [6]},
            {"event": "award", "amount": 394, "eligible": [0, 1], "winners": [0], "shares": [394]},
        ],
        "final_stacks": [400, 0, 198],
    }


def uncalled_record() -> dict:
    """Two seats; a flop bet is not called, so it is returned in full."""
    return {
        "version": 1,
        "rules": {"small_blind": 1, "big_blind": 2},
        "seed": 9,
        "button": 0,
        "initial_stacks": [200, 200],
        "decisions": [],
        "events": [
            {"event": "blind", "seat": 0, "amount": 1},
            {"event": "blind", "seat": 1, "amount": 2},
            {"event": "act", "seat": 0, "action": {"type": "raise_to", "amount": 10}},
            {"event": "act", "seat": 1, "action": {"type": "call"}},
            {"event": "board", "street": "Flop", "cards": [17, 33, 4]},
            {"event": "act", "seat": 1, "action": {"type": "check"}},
            {"event": "act", "seat": 0, "action": {"type": "raise_to", "amount": 58}},
            {"event": "act", "seat": 1, "action": {"type": "fold"}},
            {"event": "award", "amount": 20, "eligible": [0, 1], "winners": [0], "shares": [20]},
            {"event": "refund", "seat": 0, "amount": 1},
            {"event": "refund", "seat": 0, "amount": 58},
        ],
        "final_stacks": [210, 190],
    }


def export_text(record: dict, **options) -> str:
    return pse.Exporter(**options).export([record])


def lines_of(text: str) -> list[str]:
    return text.splitlines()


class CardTests(unittest.TestCase):
    def test_card_codes_render_as_rank_then_suit(self):
        self.assertEqual(pse.card_str(0), "2c")
        self.assertEqual(pse.card_str(12), "Ac")
        self.assertEqual(pse.card_str(13), "2d")
        self.assertEqual(pse.card_str(25), "Ad")
        self.assertEqual(pse.card_str(26), "2h")
        self.assertEqual(pse.card_str(38), "Ah")
        self.assertEqual(pse.card_str(39), "2s")
        self.assertEqual(pse.card_str(51), "As")

    def test_out_of_range_card_is_rejected(self):
        with self.assertRaises(pse.ExportError):
            pse.card_str(52)
        with self.assertRaises(pse.ExportError):
            pse.card_str(-1)

    def test_deck_replication_is_deterministic(self):
        self.assertEqual(pse.shuffled_deck(1), pse.shuffled_deck(1))
        self.assertEqual(sorted(pse.shuffled_deck(12345)), list(range(52)))
        self.assertNotEqual(pse.shuffled_deck(1), pse.shuffled_deck(2))

    def test_reconstructed_holes_match_real_reveals(self):
        for record in (REAL_HEADS_UP, REAL_SIX_MAX):
            holes = pse.reconstruct_holes(record)
            reveals = {e["seat"]: e["cards"] for e in record["events"] if e["event"] == "reveal"}
            self.assertTrue(reveals, "fixture should contain showdowns")
            for seat, cards in reveals.items():
                self.assertEqual(holes[seat], cards, f"seat {seat} of seed {record['seed']}")

    def test_reconstruction_rejects_bad_records(self):
        with self.assertRaises(pse.ExportError):
            pse.reconstruct_holes({"seed": 1, "button": 0, "initial_stacks": [1] * 7})
        with self.assertRaises(pse.ExportError):
            pse.reconstruct_holes({"button": 0, "initial_stacks": [1, 1]})
        with self.assertRaises(pse.ExportError):
            pse.reconstruct_holes({"seed": 1, "button": 5, "initial_stacks": [1, 1]})


def cards(*specs) -> list[int]:
    """Card codes from (rank, suit) pairs, e.g. cards(("A", "s"), ("K", "h"))."""
    return [pse.SUIT_CHARS.index(suit) * 13 + pse.RANK_CHARS.index(rank) for rank, suit in specs]


class DescriptionTests(unittest.TestCase):
    def test_pair_and_plural_sixes(self):
        self.assertEqual(
            pse.describe_hand(cards(("A", "s"), ("A", "d"), ("7", "c"), ("J", "d"), ("Q", "h"))),
            "a pair of Aces",
        )
        self.assertEqual(
            pse.describe_hand(cards(("6", "c"), ("6", "d"), ("9", "h"), ("T", "c"), ("J", "d"))),
            "a pair of Sixes",
        )

    def test_two_pair_and_trips(self):
        self.assertEqual(
            pse.describe_hand(cards(("A", "s"), ("A", "h"), ("K", "c"), ("K", "d"), ("7", "c"))),
            "two pair, Aces and Kings",
        )
        self.assertEqual(
            pse.describe_hand(cards(("9", "c"), ("9", "d"), ("9", "h"), ("2", "c"), ("3", "d"))),
            "three of a kind, Nines",
        )

    def test_straights_name_high_and_low_ends(self):
        self.assertEqual(
            pse.describe_hand(cards(("T", "c"), ("J", "d"), ("Q", "h"), ("K", "s"), ("A", "c"))),
            "a straight, Ten to Ace",
        )
        self.assertEqual(
            pse.describe_hand(cards(("A", "h"), ("2", "c"), ("3", "d"), ("4", "h"), ("5", "s"))),
            "a straight, Five high",
        )

    def test_flushes_full_houses_and_quads(self):
        self.assertEqual(
            pse.describe_hand(cards(("K", "s"), ("9", "s"), ("6", "s"), ("3", "s"), ("2", "s"))),
            "a flush, King high",
        )
        self.assertEqual(
            pse.describe_hand(cards(("9", "c"), ("9", "d"), ("9", "h"), ("8", "c"), ("8", "d"))),
            "a full house, Nines full of Eights",
        )
        self.assertEqual(
            pse.describe_hand(cards(("9", "c"), ("9", "d"), ("9", "h"), ("9", "s"), ("2", "c"))),
            "four of a kind, Nines",
        )

    def test_straight_flushes(self):
        self.assertEqual(
            pse.describe_hand(cards(("2", "c"), ("3", "c"), ("4", "c"), ("5", "c"), ("6", "c"))),
            "a straight flush, Six high",
        )
        self.assertEqual(
            pse.describe_hand(cards(("T", "h"), ("J", "h"), ("Q", "h"), ("K", "h"), ("A", "h"))),
            "a royal flush",
        )

    def test_high_card(self):
        self.assertEqual(
            pse.describe_hand(cards(("A", "s"), ("Q", "h"), ("J", "d"), ("9", "c"), ("5", "c"))),
            "high card, Ace",
        )


class ReaderTests(unittest.TestCase):
    def _records(self, payload: bytes | str, suffix: str) -> list[dict]:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / f"hands{suffix}"
            if suffix.endswith(".gz"):
                with gzip.open(path, "wt", encoding="utf-8") as handle:
                    handle.write(payload)
            else:
                path.write_text(payload, encoding="utf-8")
            return pse.read_records(str(path))

    def test_jsonl_lines_and_blank_lines(self):
        payload = json.dumps(REAL_HEADS_UP) + "\n\n" + json.dumps(REAL_SIX_MAX) + "\n"
        records = self._records(payload, ".jsonl")
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["seed"], REAL_HEADS_UP["seed"])

    def test_single_json_object_and_list(self):
        single = self._records(json.dumps(REAL_HEADS_UP), ".json")
        self.assertEqual(len(single), 1)
        listed = self._records(json.dumps([REAL_HEADS_UP, REAL_SIX_MAX]), ".json")
        self.assertEqual(len(listed), 2)

    def test_gzip_jsonl(self):
        payload = json.dumps(REAL_SIX_MAX) + "\n"
        records = self._records(payload, ".jsonl.gz")
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["seed"], REAL_SIX_MAX["seed"])

    def test_malformed_line_names_the_file(self):
        with self.assertRaises(pse.ExportError) as caught:
            self._records('{"version": 1}\nnot json\n', ".jsonl")
        self.assertIn("line 2", str(caught.exception))


class FoldAroundTests(unittest.TestCase):
    def test_preflop_fold_around_text(self):
        text = export_text(fold_around_record())
        self.assertIn(
            "PokerStars Hand #42: Hold'em No Limit ($1.00/$2.00 USD) - 2026/01/01 00:00:00 ET",
            text,
        )
        self.assertIn("Table 'poker-lab' 3-max Seat #1 is the button", text)
        self.assertIn("Seat 1: Hero ($200.00 in chips)", text)
        self.assertIn("Seat 2: Player2 ($200.00 in chips)", text)
        self.assertIn("Player2: posts small blind $1.00", text)
        self.assertIn("Player3: posts big blind $2.00", text)
        self.assertIn("*** HOLE CARDS ***", text)
        self.assertIn("Dealt to Hero [", text)
        self.assertIn("Hero: folds", text)
        self.assertIn("Player2: folds", text)
        self.assertNotIn("Player3: folds", text)
        self.assertIn("Uncalled bet ($1.00) returned to Player3", text)
        self.assertIn("Player3 collected $2.00 from pot", text)
        self.assertIn("*** SUMMARY ***", text)
        self.assertIn("Total pot $2.00 | Rake $0.00", text)
        self.assertNotIn("Board [", text)
        self.assertIn("Seat 1: Hero folded before the Flop", text)
        self.assertIn("Seat 2: Player2 folded before the Flop", text)
        self.assertIn("Seat 3: Player3 collected ($2.00)", text)

    def test_default_blinds_are_chip_values(self):
        text = export_text(fold_around_record())
        self.assertIn("($1.00/$2.00 USD)", text)

    def test_blind_rescaling_scales_every_amount(self):
        text = export_text(fold_around_record(), blinds="0.50/1.00")
        self.assertIn("Hold'em No Limit ($0.50/$1.00 USD)", text)
        self.assertIn("posts small blind $0.50", text)
        self.assertIn("posts big blind $1.00", text)
        self.assertIn("Uncalled bet ($0.50) returned to Player3", text)
        self.assertIn("Player3 collected $1.00 from pot", text)
        self.assertIn("Total pot $1.00 | Rake $0.00", text)
        self.assertIn("Seat 1: Hero ($100.00 in chips)", text)

    def test_hero_seat_and_name_are_configurable(self):
        text = export_text(fold_around_record(), hero_seat=2, hero="Inkling")
        self.assertIn("Dealt to Inkling [", text)
        self.assertNotIn("Dealt to Player3 [", text)
        self.assertIn("Seat 3: Inkling collected ($2.00)", text)
        self.assertIn("Inkling: posts big blind $2.00", text)


class MultiStreetTests(unittest.TestCase):
    def test_full_action_and_showdown_text(self):
        text = export_text(multistreet_record())
        self.assertIn("Hero: raises $4.00 to $6.00", text)
        self.assertIn("Player2: calls $5.00", text)
        self.assertIn("Player3: folds", text)
        self.assertIn("*** FLOP *** [6d 9h 6c]", text)
        self.assertIn("Player2: checks", text)
        self.assertIn("Hero: bets $8.00", text)
        self.assertIn("Player2: raises $16.00 to $24.00", text)
        self.assertIn("Hero: raises $170.00 to $194.00 and is all-in", text)
        self.assertIn("Player2: calls $170.00 and is all-in", text)
        self.assertIn("*** TURN *** [6d 9h 6c] [Ks]", text)
        self.assertIn("*** RIVER *** [6d 9h 6c Ks] [Ac]", text)
        self.assertIn("*** SHOW DOWN ***", text)
        self.assertIn("Hero: shows [Ad Ah] (a full house, Aces full of Sixes)", text)
        self.assertIn("Player2: shows [8d 7s] (a pair of Sixes)", text)
        self.assertIn("Hero collected $394.00 from side pot", text)
        self.assertIn("Hero collected $6.00 from main pot", text)
        self.assertIn("Total pot $400.00 | Rake $0.00", text)
        self.assertIn("Board [6d 9h 6c Ks Ac]", text)
        self.assertIn("Seat 1: Hero showed [Ad Ah] and won ($400.00) with a full house, Aces full of Sixes", text)
        self.assertIn("Seat 2: Player2 showed [8d 7s] and lost with a pair of Sixes", text)
        self.assertIn("Seat 3: Player3 folded before the Flop", text)

    def test_showdown_won_amounts_equal_award_shares(self):
        text = export_text(multistreet_record())
        self.assertIn("won ($400.00)", text)

    def test_postflop_folder_names_the_street(self):
        record = uncalled_record()
        text = export_text(record)
        self.assertIn("Player2 folded on the Flop", text)


class UncalledBetTests(unittest.TestCase):
    def test_uncalled_bets_are_returned_before_collection(self):
        text = export_text(uncalled_record())
        self.assertIn("Uncalled bet ($1.00) returned to Hero", text)
        self.assertIn("Uncalled bet ($58.00) returned to Hero", text)
        self.assertIn("Hero collected $20.00 from pot", text)
        self.assertIn("Total pot $20.00 | Rake $0.00", text)
        lines = lines_of(text)
        folds = next(i for i, line in enumerate(lines) if line.endswith(": folds"))
        first_uncalled = next(i for i, line in enumerate(lines) if line.startswith("Uncalled bet"))
        collected = next(i for i, line in enumerate(lines) if "collected" in line)
        self.assertGreater(first_uncalled, folds)
        self.assertGreater(collected, first_uncalled)

    def test_total_pot_excludes_returned_chips(self):
        record = uncalled_record()
        text = export_text(record)
        awards = sum(e["amount"] for e in record["events"] if e["event"] == "award")
        self.assertIn(f"Total pot ${awards}.00 | Rake $0.00", text)
        # 400 chips at the table: 220 + 190 at the end, nothing lost in the text.
        header_chips = sum(
            int(line.split("($")[1].split(" in chips")[0].replace(".", ""))
            for line in lines_of(text)
            if " in chips" in line
        )
        self.assertEqual(header_chips, 40000)


class RedactionTests(unittest.TestCase):
    def test_by_default_only_hero_cards_are_dealt(self):
        text = export_text(REAL_SIX_MAX)
        self.assertEqual(text.count("Dealt to "), 1)
        self.assertIn("Dealt to Hero [Kd Qs]", text)
        self.assertEqual(text.count(": shows ["), 6)

    def test_redact_hides_non_hero_showdown_cards(self):
        text = export_text(REAL_SIX_MAX, redact=True)
        self.assertEqual(text.count(": shows ["), 1)
        self.assertIn("Player2: has mucked", text)
        self.assertIn("Seat 2: Player2 mucked and lost", text)
        self.assertIn("Seat 1: Hero showed [Kd Qs] and won ($1200.00)", text)
        self.assertNotIn("Player4: shows [", text)


class RealFixtureRoundTripTests(unittest.TestCase):
    """Export the real records and re-verify the money and the cards."""

    def _exported_invariants(self, record: dict) -> dict:
        text = pse.Exporter().export([record])
        header_chips = 0
        for line in lines_of(text):
            if " in chips" in line:
                header_chips += int(round(float(line.split("($")[1].split(" in chips")[0]) * 100))
        collected = 0
        returned = 0
        total_pot = 0
        for line in lines_of(text):
            if "collected $" in line:
                collected += int(round(float(line.split("collected $")[1].split(" from")[0]) * 100))
            if line.startswith("Uncalled bet ($"):
                returned += int(round(float(line.split("($")[1].split(")")[0]) * 100))
            if line.startswith("Total pot $"):
                total_pot = int(round(float(line.split("Total pot $")[1].split(" |")[0]) * 100))
        awards = sum(e["amount"] for e in record["events"] if e["event"] == "award")
        refunds = sum(e["amount"] for e in record["events"] if e["event"] == "refund")
        return {
            "text": text,
            "header_chips": header_chips,
            "collected": collected,
            "returned": returned,
            "total_pot": total_pot,
            "awards": awards,
            "refunds": refunds,
        }

    def test_heads_up_all_in_round_trip(self):
        record = REAL_HEADS_UP
        data = self._exported_invariants(record)
        self.assertEqual(data["header_chips"], sum(record["final_stacks"]) * 100)
        self.assertEqual(data["collected"], data["awards"] * 100)
        self.assertEqual(data["returned"], data["refunds"] * 100)
        self.assertEqual(data["total_pot"], data["awards"] * 100)
        self.assertIn("Table 'poker-lab' 2-max Seat #1 is the button", data["text"])
        self.assertIn("Hero: raises $198.00 to $200.00 and is all-in", data["text"])
        self.assertIn("Player2: calls $198.00 and is all-in", data["text"])
        self.assertIn("Dealt to Hero [8h 3d]", data["text"])
        self.assertIn("Hero: shows [8h 3d] (a pair of Threes)", data["text"])
        self.assertIn("Player2: shows [Td 3h] (two pair, Tens and Threes)", data["text"])
        self.assertIn("Player2 collected $400.00 from pot", data["text"])
        self.assertIn("Seat 1: Hero showed [8h 3d] and lost with a pair of Threes", data["text"])
        self.assertIn("Seat 2: Player2 showed [Td 3h] and won ($400.00) with two pair, Tens and Threes", data["text"])

    def test_six_way_all_in_side_pot_round_trip(self):
        record = REAL_SIX_MAX
        data = self._exported_invariants(record)
        self.assertEqual(data["header_chips"], sum(record["final_stacks"]) * 100)
        self.assertEqual(data["collected"], data["awards"] * 100)
        self.assertEqual(data["returned"], data["refunds"] * 100)
        self.assertEqual(data["total_pot"], 240000)
        self.assertIn("Player6: raises $998.00 to $1000.00 and is all-in", data["text"])
        self.assertEqual(data["text"].count(" and is all-in"), 6)  # the raise plus five calls
        self.assertIn("Hero: calls $200.00 and is all-in", data["text"])
        self.assertIn("Player4: calls $799.00 and is all-in", data["text"])
        self.assertIn("Player5: calls $198.00 and is all-in", data["text"])
        self.assertIn("*** FLOP *** [3h 2c Th]", data["text"])
        self.assertIn("*** TURN *** [3h 2c Th] [Qd]", data["text"])
        self.assertIn("*** RIVER *** [3h 2c Th Qd] [7c]", data["text"])
        self.assertIn("Uncalled bet ($200.00) returned to Player6", data["text"])
        self.assertIn("Player4 collected $1200.00 from side pot", data["text"])
        self.assertIn("Hero collected $1200.00 from main pot", data["text"])
        self.assertEqual(data["text"].count(": shows ["), 6)
        self.assertIn("Seat 1: Hero showed [Kd Qs] and won ($1200.00)", data["text"])
        self.assertIn("Total pot $2400.00 | Rake $0.00", data["text"])

    def test_exported_actions_match_record_decision_count(self):
        for record in (REAL_HEADS_UP, REAL_SIX_MAX):
            text = export_text(record)
            acts = sum(1 for e in record["events"] if e["event"] == "act")
            folds = sum(1 for e in record["events"] if e.get("action", {}).get("type") == "fold")
            calls = sum(1 for e in record["events"] if e.get("action", {}).get("type") == "call")
            raises = sum(1 for e in record["events"] if e.get("action", {}).get("type") == "raise_to")
            self.assertEqual(text.count(": folds"), folds)
            self.assertEqual(text.count(": calls $"), calls)
            aggressive = sum(
                1 for line in lines_of(text) if ": raises " in line or ": bets " in line
            )
            self.assertEqual(aggressive, raises)
            self.assertEqual(
                text.count(": folds") + text.count(": calls $") + text.count(": checks") + aggressive,
                acts,
            )


class ValidationTests(unittest.TestCase):
    def test_wrong_version_is_rejected(self):
        bad = dict(REAL_HEADS_UP, version=2)
        with self.assertRaises(pse.ExportError):
            export_text(bad)

    def test_bad_event_and_action_are_rejected(self):
        with self.assertRaises(pse.ExportError):
            export_text(dict(REAL_HEADS_UP, events=[{"event": "teleport", "seat": 0}]))
        with self.assertRaises(pse.ExportError):
            export_text(dict(REAL_HEADS_UP, events=[{"event": "act", "seat": 0, "action": {"type": "strut"}}]))

    def test_hero_seat_out_of_range(self):
        with self.assertRaises(pse.ExportError):
            export_text(REAL_HEADS_UP, hero_seat=5)

    def test_bad_blinds_option(self):
        with self.assertRaises(pse.ExportError):
            pse.Exporter(blinds="1.00")
        with self.assertRaises(pse.ExportError):
            pse.Exporter(blinds="2.00/1.00")

    def test_custom_date_and_table(self):
        text = export_text(REAL_HEADS_UP, date="2026/03/05 12:30:00", table="inkling-arena")
        self.assertIn("Hold'em No Limit ($1.00/$2.00 USD) - 2026/03/05 12:30:00 ET", text)
        self.assertIn("Table 'inkling-arena' 2-max", text)


class CliTests(unittest.TestCase):
    def test_main_writes_output_file(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "hands.jsonl"
            target = Path(folder) / "stars.txt"
            source.write_text(json.dumps(REAL_HEADS_UP) + "\n" + json.dumps(fold_around_record()), encoding="utf-8")
            code = pse.main([str(source), "-o", str(target), "--hero", "Inkling"])
            self.assertEqual(code, 0)
            text = target.read_text(encoding="utf-8")
            self.assertEqual(text.count("PokerStars Hand #"), 2)
            self.assertIn("Dealt to Inkling [", text)
            self.assertIn("PokerStars Hand #7191089600892374487", text)

    def test_main_reports_bad_input_via_exit_code(self):
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as folder:
            missing = Path(folder) / "nope.jsonl"
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = pse.main([str(missing)])
            self.assertEqual(code, 2)
            self.assertIn(f"input file not found: {missing}", stderr.getvalue())
            # The same handling applies to gzip inputs.
            missing_gz = Path(folder) / "nope.jsonl.gz"
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = pse.main([str(missing_gz)])
            self.assertEqual(code, 2)
            self.assertIn(f"input file not found: {missing_gz}", stderr.getvalue())

    def test_gzip_end_to_end(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "hands.jsonl.gz"
            target = Path(folder) / "stars.txt"
            with gzip.open(source, "wt", encoding="utf-8") as handle:
                handle.write(json.dumps(REAL_SIX_MAX) + "\n")
            self.assertEqual(pse.main([str(source), "-o", str(target)]), 0)
            text = target.read_text(encoding="utf-8")
            self.assertIn("Player6: raises $998.00 to $1000.00 and is all-in", text)


if __name__ == "__main__":
    unittest.main()
