// ABOUTME: Milestone 9 scaffold treatments: deterministic decision aids computed from one seat's
// ABOUTME: PlayerView only (features, then equity, then a rule-based suggestion) for the model prompt.
use crate::{
    cards::{Card, Rank, evaluate},
    engine::{Action, Event, PlayerView, Street},
    equity::equity_against,
    opponents::Style,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::cmp::Reverse;

/// Monte Carlo run-outs for the equity aid. Deterministic: seeded from the visible cards.
pub const EQUITY_SAMPLES: u32 = 300;

/// Cumulative treatments: each level includes everything below it, so adjacent levels differ
/// by exactly one added aid and paired differences isolate that aid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Scaffold {
    #[default]
    None,
    /// Descriptive facts the model could compute itself: position, pot odds, stack depth,
    /// hand notation, made hand and draws.
    Features,
    /// Features plus Monte Carlo showdown equity against random hands.
    Equity,
    /// Equity plus the action a fixed equity-versus-pot-odds rule would take.
    Advice,
}
impl Scaffold {
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Features => "features",
            Self::Equity => "equity",
            Self::Advice => "advice",
        }
    }
    /// The system-prompt sentence that accompanies the aids, empty for `None`.
    pub fn instruction(self) -> &'static str {
        match self {
            Self::None => "",
            _ => {
                " The observation includes decision_aids computed by the host from your own observation only (no hidden information). They are approximate and may be wrong; the decision is yours."
            }
        }
    }
}

const NOTATION: &[u8; 13] = b"23456789TJQKA";
const SUITS: [char; 4] = ['c', 'd', 'h', 's'];
const CATEGORIES: [&str; 9] = [
    "high_card",
    "pair",
    "two_pair",
    "three_of_a_kind",
    "straight",
    "flush",
    "full_house",
    "four_of_a_kind",
    "straight_flush",
];
const STRAIGHT_WINDOWS: [(&str, [u8; 5], u8, bool); 10] = [
    ("T-J-Q-K-A", [10, 11, 12, 13, 14], 14, false),
    ("9-T-J-Q-K", [9, 10, 11, 12, 13], 13, false),
    ("8-9-T-J-Q", [8, 9, 10, 11, 12], 12, false),
    ("7-8-9-T-J", [7, 8, 9, 10, 11], 11, false),
    ("6-7-8-9-T", [6, 7, 8, 9, 10], 10, false),
    ("5-6-7-8-9", [5, 6, 7, 8, 9], 9, false),
    ("4-5-6-7-8", [4, 5, 6, 7, 8], 8, false),
    ("3-4-5-6-7", [3, 4, 5, 6, 7], 7, false),
    ("2-3-4-5-6", [2, 3, 4, 5, 6], 6, false),
    ("A-2-3-4-5", [14, 2, 3, 4, 5], 5, true),
];

/// Exact 5-card best hand selected from hero's hole cards and the visible board.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BestFive {
    /// Exact 5 cards forming hero's best made hand, ordered from primary rank group to kickers
    /// (5-4-3-2-A for wheel straights and steel wheels).
    pub cards: [String; 5],
    /// Hand category matching `made_hand` (e.g. `"straight"`, `"flush"`, `"full_house"`).
    pub category: String,
    /// Explicit rank and kicker description so straights, wheels, flushes, full houses, and
    /// kickers are unambiguous without mental card sorting.
    pub description: String,
    /// Primary rank(s) of the made hand in descending importance.
    pub primary_ranks: Vec<String>,
    /// Kicker rank(s) in descending order.
    pub kickers: Vec<String>,
    /// True when the best 5-card hand is an A-2-3-4-5 wheel straight or steel wheel.
    pub is_wheel: bool,
    /// Number of hero's hole cards used in the canonical best 5-card hand (0, 1, or 2).
    pub hole_cards_used: u8,
    /// True on a 5-card board when hero's best hand equals the board alone (board plays).
    pub board_plays: bool,
}

/// Suit distribution and flush-texture summary of the visible board.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuitCounts {
    pub c: u8,
    pub d: u8,
    pub h: u8,
    pub s: u8,
    pub max_suit_count: u8,
    /// Unique suit with 3 or more cards on the board, if any (`"c"`, `"d"`, `"h"`, or `"s"`).
    pub flush_suit: Option<String>,
    /// Coarse board suit texture: `"monotone"`, `"rainbow"`, `"four_flush"`,
    /// `"flush_possible"`, `"flush_draw"`, or `"no_flush"`.
    pub texture: String,
    pub rainbow: bool,
    pub monotone: bool,
    pub flush_draw: bool,
    pub flush_possible: bool,
    pub four_to_a_flush: bool,
}

/// One 5-card straight rank window that is either completed on the board or open for a 1- or
/// 2-hole-card completion.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StraightWindow {
    pub window: String,
    pub high_rank: String,
    pub is_wheel: bool,
    pub board_ranks_present: u8,
    pub missing_ranks: Vec<String>,
    /// `"completed"` (5 on board), `"one_card"` (4 on board), or `"two_card"` (3 on board).
    pub status: String,
}

/// Deterministic board texture computed strictly from the visible community cards.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoardTexture {
    pub paired_board: bool,
    pub trips_or_quads_on_board: bool,
    pub suit_counts: SuitCounts,
    pub straight_windows: Vec<StraightWindow>,
}

/// Key card-removal / blocker facts computed strictly from hero's hole cards and the board.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockerCards {
    /// True on a 3+ suited board when hero holds the highest unseen card of the flush suit
    /// (Ace, or King when Ace is on the board, etc.).
    pub blocks_nut_flush: bool,
    /// True on a 3+ suited board when hero holds the second-highest unseen card of the flush suit.
    pub blocks_second_nut_flush: bool,
    /// True on a 3+ suited board when hero holds the Ace or King of the flush suit.
    pub blocks_ace_or_king_flush: bool,
    /// Hero's hole card(s) acting as Ace/King or nut/second-nut flush blockers on a 3+ suited board.
    pub flush_blocker_cards: Vec<String>,
    /// True when hero holds a missing rank of the highest open straight window that beats any
    /// board-completed straight.
    pub blocks_top_straight: bool,
    /// The highest open straight window beating any board-completed straight, if any.
    pub top_straight_window: Option<String>,
    /// Hero's hole card(s) blocking `top_straight_window`.
    pub top_straight_blocker_cards: Vec<String>,
    /// True when hero holds a missing rank of any 4-to-a-straight (`one_card`) window beating any
    /// board-completed straight.
    pub blocks_one_card_straight: bool,
    /// True when hero holds a card matching the highest rank on the board.
    pub blocks_top_pair_or_set: bool,
    /// Hero's hole card(s) matching the highest rank on the board.
    pub top_pair_blocker_cards: Vec<String>,
    /// True when the board is paired/trips/quads and hero holds a card matching a paired+ rank.
    pub blocks_board_pair_or_trips: bool,
}

/// Effective stack depth against one active (non-folded) opponent seat.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EffectiveStackBySeat {
    pub seat: usize,
    pub position: String,
    pub stack_bb: f64,
    pub effective_bb: f64,
    pub all_in: bool,
}

/// Legal raise sizing bounds and reference pot-fraction raise-to amounts (in chips).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegalRaiseBounds {
    pub min_raise_to: u64,
    pub max_raise_to: u64,
    pub half_pot_raise_to: u64,
    pub pot_sized_raise_to: u64,
    pub short_all_in_only: bool,
}

/// Pricing, per-opponent effective stacks, and legal raise bounds computed from `PlayerView`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PricingAndStacks {
    pub call_price_bb: f64,
    pub effective_bb_by_seat: Vec<EffectiveStackBySeat>,
    pub legal_raise_bounds: Option<LegalRaiseBounds>,
}

fn rank_label(rank: u8) -> String {
    (NOTATION[(rank - 2) as usize] as char).to_string()
}

fn rank_plural(rank: u8) -> &'static str {
    match rank {
        2 => "Twos",
        3 => "Threes",
        4 => "Fours",
        5 => "Fives",
        6 => "Sixes",
        7 => "Sevens",
        8 => "Eights",
        9 => "Nines",
        10 => "Tens",
        11 => "Jacks",
        12 => "Queens",
        13 => "Kings",
        14 => "Aces",
        _ => "Unknown",
    }
}

fn straight_sequence_desc(high: u8) -> String {
    if high == 5 {
        return "A-2-3-4-5".to_owned();
    }
    (0..5)
        .map(|offset| rank_label(high - offset))
        .collect::<Vec<_>>()
        .join("-")
}

fn order_best_five(mut cards: [Card; 5], rank: Rank) -> [Card; 5] {
    let category = rank.0[0];
    if (category == 4 || category == 8) && rank.0[1] == 5 {
        cards.sort_unstable_by(|a, b| {
            let ra = if a.rank() == 14 { 1 } else { a.rank() };
            let rb = if b.rank() == 14 { 1 } else { b.rank() };
            rb.cmp(&ra).then_with(|| b.suit().cmp(&a.suit()))
        });
        return cards;
    }
    let mut counts = [0u8; 15];
    for c in cards {
        counts[c.rank() as usize] += 1;
    }
    cards.sort_unstable_by(|a, b| {
        counts[b.rank() as usize]
            .cmp(&counts[a.rank() as usize])
            .then_with(|| b.rank().cmp(&a.rank()))
            .then_with(|| b.suit().cmp(&a.suit()))
    });
    cards
}

fn describe_rank(rank: Rank) -> (String, Vec<String>, Vec<String>, bool) {
    let r = rank.0;
    match r[0] {
        8 => {
            let is_wheel = r[1] == 5;
            let desc = if r[1] == 14 {
                "straight_flush, A-high (royal flush A-K-Q-J-T)".to_owned()
            } else if is_wheel {
                "straight_flush, 5-high (steel wheel A-2-3-4-5)".to_owned()
            } else {
                format!(
                    "straight_flush, {}-high ({})",
                    rank_label(r[1]),
                    straight_sequence_desc(r[1])
                )
            };
            (desc, vec![rank_label(r[1])], vec![], is_wheel)
        }
        7 => (
            format!(
                "four_of_a_kind, {}, {} kicker",
                rank_plural(r[1]),
                rank_label(r[2])
            ),
            vec![rank_label(r[1])],
            vec![rank_label(r[2])],
            false,
        ),
        6 => (
            format!(
                "full_house, {} full of {}",
                rank_plural(r[1]),
                rank_plural(r[2])
            ),
            vec![rank_label(r[1]), rank_label(r[2])],
            vec![],
            false,
        ),
        5 => {
            let ranks: Vec<String> = r[1..=5].iter().map(|&x| rank_label(x)).collect();
            (
                format!("flush, {}-high ({})", ranks[0], ranks.join("-")),
                vec![ranks[0].clone()],
                ranks[1..].to_vec(),
                false,
            )
        }
        4 => {
            let is_wheel = r[1] == 5;
            let desc = if is_wheel {
                "straight, 5-high (wheel A-2-3-4-5)".to_owned()
            } else if r[1] == 14 {
                "straight, A-high (broadway A-K-Q-J-T)".to_owned()
            } else {
                format!(
                    "straight, {}-high ({})",
                    rank_label(r[1]),
                    straight_sequence_desc(r[1])
                )
            };
            (desc, vec![rank_label(r[1])], vec![], is_wheel)
        }
        3 => (
            format!(
                "three_of_a_kind, {}, {}/{} kickers",
                rank_plural(r[1]),
                rank_label(r[2]),
                rank_label(r[3])
            ),
            vec![rank_label(r[1])],
            vec![rank_label(r[2]), rank_label(r[3])],
            false,
        ),
        2 => (
            format!(
                "two_pair, {} and {}, {} kicker",
                rank_plural(r[1]),
                rank_plural(r[2]),
                rank_label(r[3])
            ),
            vec![rank_label(r[1]), rank_label(r[2])],
            vec![rank_label(r[3])],
            false,
        ),
        1 => (
            format!(
                "pair, {}, {}/{}/{} kickers",
                rank_plural(r[1]),
                rank_label(r[2]),
                rank_label(r[3]),
                rank_label(r[4])
            ),
            vec![rank_label(r[1])],
            vec![rank_label(r[2]), rank_label(r[3]), rank_label(r[4])],
            false,
        ),
        _ => {
            let ranks: Vec<String> = r[1..=5].iter().map(|&x| rank_label(x)).collect();
            (
                format!("high_card, {}-high ({})", ranks[0], ranks.join("-")),
                vec![ranks[0].clone()],
                ranks[1..].to_vec(),
                false,
            )
        }
    }
}

/// Computes hero's exact canonical best 5-card hand from `hole` and a 3..=5 card `board`.
/// Returns `None` preflop or if cards are invalid/duplicated.
pub fn best_five(hole: [Card; 2], board: &[Card]) -> Option<BestFive> {
    if !(3..=5).contains(&board.len()) {
        return None;
    }
    let mut all = Vec::with_capacity(2 + board.len());
    all.extend_from_slice(&hole);
    all.extend_from_slice(board);
    // Validate distinctness and rankability against the authoritative evaluator.
    evaluate(&all).ok()?;

    struct Candidate {
        rank: Rank,
        hole_used: u8,
        tie_key: [(u8, u8); 5],
        ordered: [Card; 5],
    }

    let mut chosen: Option<Candidate> = None;
    let n = all.len();
    for a in 0..n - 4 {
        for b in a + 1..n - 3 {
            for c in b + 1..n - 2 {
                for d in c + 1..n - 1 {
                    for e in d + 1..n {
                        let subset = [all[a], all[b], all[c], all[d], all[e]];
                        let rank = evaluate(&subset).ok()?;
                        let hole_used =
                            [a, b, c, d, e].into_iter().filter(|&i| i < 2).count() as u8;
                        let ordered = order_best_five(subset, rank);
                        let tie_key = ordered.map(|card| (card.rank(), card.suit()));
                        let candidate = Candidate {
                            rank,
                            hole_used,
                            tie_key,
                            ordered,
                        };
                        let better = match &chosen {
                            None => true,
                            Some(cur) => {
                                (
                                    candidate.rank,
                                    Reverse(candidate.hole_used),
                                    candidate.tie_key,
                                ) > (cur.rank, Reverse(cur.hole_used), cur.tie_key)
                            }
                        };
                        if better {
                            chosen = Some(candidate);
                        }
                    }
                }
            }
        }
    }

    let Candidate {
        rank,
        hole_used: hole_cards_used,
        ordered,
        ..
    } = chosen?;
    let board_plays = board.len() == 5 && evaluate(board).ok().is_some_and(|b| rank == b);
    let (description, primary_ranks, kickers, is_wheel) = describe_rank(rank);
    Some(BestFive {
        cards: ordered.map(|c| c.to_string()),
        category: CATEGORIES[rank.0[0] as usize].to_owned(),
        description,
        primary_ranks,
        kickers,
        is_wheel,
        hole_cards_used,
        board_plays,
    })
}

/// Computes deterministic board texture facts from a 3..=5 card community board.
pub fn board_texture(board: &[Card]) -> Option<BoardTexture> {
    if !(3..=5).contains(&board.len()) {
        return None;
    }
    let mut rank_counts = [0u8; 15];
    let mut suit_counts_arr = [0u8; 4];
    let mut rank_mask = 0u16;
    for &c in board {
        rank_counts[c.rank() as usize] += 1;
        suit_counts_arr[c.suit() as usize] += 1;
        rank_mask |= 1u16 << c.rank();
    }
    let max_rank_count = rank_counts.into_iter().max().unwrap_or(0);
    let paired_board = max_rank_count >= 2;
    let trips_or_quads_on_board = max_rank_count >= 3;

    let max_suit_count = suit_counts_arr.into_iter().max().unwrap_or(0);
    let flush_suit = suit_counts_arr
        .iter()
        .enumerate()
        .find(|(_, count)| **count >= 3)
        .map(|(s, _)| SUITS[s].to_string());
    let rainbow = max_suit_count == 1;
    let monotone = max_suit_count as usize == board.len();
    let flush_possible = max_suit_count >= 3;
    let four_to_a_flush = max_suit_count >= 4;
    let flush_draw = board.len() < 5 && max_suit_count >= 2;
    let texture = if monotone {
        "monotone"
    } else if rainbow {
        "rainbow"
    } else if four_to_a_flush {
        "four_flush"
    } else if flush_possible {
        "flush_possible"
    } else if flush_draw {
        "flush_draw"
    } else {
        "no_flush"
    }
    .to_owned();

    let mut straight_windows = Vec::new();
    for (label, ranks, high, is_wheel) in STRAIGHT_WINDOWS {
        let mut missing_ranks = Vec::new();
        let mut present = 0u8;
        for r in ranks {
            if (rank_mask >> r) & 1 != 0 {
                present += 1;
            } else {
                missing_ranks.push(rank_label(r));
            }
        }
        if present >= 3 {
            let status = match present {
                5 => "completed",
                4 => "one_card",
                _ => "two_card",
            }
            .to_owned();
            straight_windows.push(StraightWindow {
                window: label.to_owned(),
                high_rank: rank_label(high),
                is_wheel,
                board_ranks_present: present,
                missing_ranks,
                status,
            });
        }
    }

    Some(BoardTexture {
        paired_board,
        trips_or_quads_on_board,
        suit_counts: SuitCounts {
            c: suit_counts_arr[0],
            d: suit_counts_arr[1],
            h: suit_counts_arr[2],
            s: suit_counts_arr[3],
            max_suit_count,
            flush_suit,
            texture,
            rainbow,
            monotone,
            flush_draw,
            flush_possible,
            four_to_a_flush,
        },
        straight_windows,
    })
}

/// Computes hero's key flush, straight, and pair/set blockers from `hole` and a 3..=5 card `board`.
pub fn blocker_cards(hole: [Card; 2], board: &[Card]) -> Option<BlockerCards> {
    if !(3..=5).contains(&board.len()) {
        return None;
    }
    let mut hole_sorted = hole;
    hole_sorted.sort_unstable_by(|a, b| {
        b.rank()
            .cmp(&a.rank())
            .then_with(|| b.suit().cmp(&a.suit()))
    });

    // 1. Flush blockers on a 3+ suited board.
    let mut suit_counts = [0u8; 4];
    let mut board_suit_ranks = [0u16; 4];
    let mut rank_counts = [0u8; 15];
    let mut board_rank_mask = 0u16;
    let mut top_board_rank = 0u8;
    for &c in board {
        let s = c.suit() as usize;
        suit_counts[s] += 1;
        board_suit_ranks[s] |= 1u16 << c.rank();
        rank_counts[c.rank() as usize] += 1;
        board_rank_mask |= 1u16 << c.rank();
        top_board_rank = top_board_rank.max(c.rank());
    }

    let mut blocks_nut_flush = false;
    let mut blocks_second_nut_flush = false;
    let mut blocks_ace_or_king_flush = false;
    let mut flush_blocker_cards = Vec::new();
    if let Some((flush_suit, _)) = suit_counts
        .iter()
        .enumerate()
        .find(|(_, count)| **count >= 3)
    {
        let unseen: Vec<u8> = (2..=14)
            .rev()
            .filter(|&r| (board_suit_ranks[flush_suit] >> r) & 1 == 0)
            .collect();
        let nut_rank = unseen.first().copied();
        let second_nut_rank = unseen.get(1).copied();
        for c in hole_sorted {
            if c.suit() as usize != flush_suit {
                continue;
            }
            let is_nut = nut_rank == Some(c.rank());
            let is_second_nut = second_nut_rank == Some(c.rank());
            let is_ak = c.rank() == 14 || c.rank() == 13;
            blocks_nut_flush |= is_nut;
            blocks_second_nut_flush |= is_second_nut;
            blocks_ace_or_king_flush |= is_ak;
            if is_nut || is_second_nut || is_ak {
                flush_blocker_cards.push(c.to_string());
            }
        }
    }

    // 2. Straight blockers for open windows beating any board-completed straight.
    let mut completed_high = 0u8;
    let mut open_windows: Vec<(&str, Vec<u8>, u8)> = Vec::new();
    for (label, ranks, high, _) in STRAIGHT_WINDOWS {
        let missing: Vec<u8> = ranks
            .into_iter()
            .filter(|&r| (board_rank_mask >> r) & 1 == 0)
            .collect();
        if missing.is_empty() {
            completed_high = completed_high.max(high);
        } else if missing.len() <= 2 {
            open_windows.push((label, missing, high));
        }
    }
    let live_open: Vec<_> = open_windows
        .into_iter()
        .filter(|(_, _, high)| *high > completed_high)
        .collect();

    let (top_straight_window, top_straight_blocker_cards) = match live_open.first() {
        Some((label, missing, _)) => {
            let cards: Vec<String> = hole_sorted
                .iter()
                .filter(|c| missing.contains(&c.rank()))
                .map(ToString::to_string)
                .collect();
            (Some((*label).to_owned()), cards)
        }
        None => (None, Vec::new()),
    };
    let blocks_top_straight = !top_straight_blocker_cards.is_empty();
    let blocks_one_card_straight = live_open
        .iter()
        .filter(|(_, missing, _)| missing.len() == 1)
        .any(|(_, missing, _)| hole_sorted.iter().any(|c| c.rank() == missing[0]));

    // 3. Top pair/set and paired-board rank blockers.
    let top_pair_blocker_cards: Vec<String> = hole_sorted
        .iter()
        .filter(|c| c.rank() == top_board_rank)
        .map(ToString::to_string)
        .collect();
    let blocks_top_pair_or_set = !top_pair_blocker_cards.is_empty();
    let blocks_board_pair_or_trips = hole_sorted
        .iter()
        .any(|c| rank_counts[c.rank() as usize] >= 2);

    Some(BlockerCards {
        blocks_nut_flush,
        blocks_second_nut_flush,
        blocks_ace_or_king_flush,
        flush_blocker_cards,
        blocks_top_straight,
        top_straight_window,
        top_straight_blocker_cards,
        blocks_one_card_straight,
        blocks_top_pair_or_set,
        top_pair_blocker_cards,
        blocks_board_pair_or_trips,
    })
}

/// Computes exact pricing, per-seat effective stacks in BB, and legal raise bounds strictly
/// from `view`.
pub fn pricing_and_stacks(view: &PlayerView) -> PricingAndStacks {
    let bb = big_blind(view);
    let own = &view.players[view.seat];
    let own_street_total = own.stack.saturating_add(own.street_committed);
    let to_call = view.legal.as_ref().and_then(|l| l.call).unwrap_or(0);
    let call_price_bb = round(to_call as f64 / bb as f64, 2);

    let effective_bb_by_seat = view
        .players
        .iter()
        .filter(|p| !p.folded && p.seat != view.seat)
        .map(|p| {
            let opp_street_total = p.stack.saturating_add(p.street_committed);
            let eff_chips = own_street_total.min(opp_street_total);
            EffectiveStackBySeat {
                seat: p.seat,
                position: position(view.players.len(), p.seat, view.button).to_owned(),
                stack_bb: round(p.stack as f64 / bb as f64, 2),
                effective_bb: round(eff_chips as f64 / bb as f64, 2),
                all_in: p.stack == 0,
            }
        })
        .collect();

    let legal_raise_bounds = view.legal.as_ref().and_then(|legal| {
        if let (Some(min), Some(max)) = (legal.min_raise_to, legal.max_raise_to) {
            let call = legal.call.unwrap_or(0);
            let committed = own.street_committed;
            let pot_after_call = view.pot.saturating_add(call) as f64;
            let half_pot_raise_to = committed
                .saturating_add(call)
                .saturating_add((pot_after_call * 0.5).round() as u64)
                .clamp(min, max);
            let pot_sized_raise_to = committed
                .saturating_add(call)
                .saturating_add(pot_after_call.round() as u64)
                .clamp(min, max);
            Some(LegalRaiseBounds {
                min_raise_to: min,
                max_raise_to: max,
                half_pot_raise_to,
                pot_sized_raise_to,
                short_all_in_only: false,
            })
        } else {
            legal.short_all_in_to.map(|short| LegalRaiseBounds {
                min_raise_to: short,
                max_raise_to: short,
                half_pot_raise_to: short,
                pot_sized_raise_to: short,
                short_all_in_only: true,
            })
        }
    });

    PricingAndStacks {
        call_price_bb,
        effective_bb_by_seat,
        legal_raise_bounds,
    }
}

/// Conventional seat name from the button offset. Heads-up the button posts the small blind.
pub fn position(seats: usize, seat: usize, button: usize) -> &'static str {
    let offset = (seat + seats - button) % seats;
    if seats == 2 {
        return if offset == 0 {
            "button_small_blind"
        } else {
            "big_blind"
        };
    }
    match (offset, seats - offset) {
        (0, _) => "button",
        (1, _) => "small_blind",
        (2, _) => "big_blind",
        (3, _) => "under_the_gun",
        (_, 1) => "cutoff",
        _ => "hijack",
    }
}

/// "AKs", "T9o", "77": higher rank first.
pub fn notation(hole: [Card; 2]) -> String {
    let (hi, lo) = if hole[0].rank() >= hole[1].rank() {
        (hole[0], hole[1])
    } else {
        (hole[1], hole[0])
    };
    let mut text: String = [hi, lo]
        .iter()
        .map(|c| NOTATION[(c.rank() - 2) as usize] as char)
        .collect();
    if hi.rank() != lo.rank() {
        text.push(if hi.suit() == lo.suit() { 's' } else { 'o' });
    }
    text
}

fn has_straight(ranks: u16) -> bool {
    // Bit r set for rank r (2..=14); the ace also plays low.
    let ranks = ranks | ((ranks >> 14) & 1) << 1;
    (1..=10).any(|low| (ranks >> low) & 0b11111 == 0b11111)
}

/// Draw information on the flop and turn: a four-card flush using a hole card, and the number
/// of ranks that would complete a straight that uses a hole card (2 = open-ended, 1 = gutshot).
fn draws(hole: [Card; 2], board: &[Card]) -> Value {
    let all: Vec<Card> = hole.iter().chain(board).copied().collect();
    let flush_draw = (0..4).any(|suit| {
        all.iter().filter(|c| c.suit() == suit).count() == 4
            && hole.iter().any(|c| c.suit() == suit)
    });
    let mask = |cards: &[Card]| cards.iter().fold(0u16, |m, c| m | 1 << c.rank());
    let (mine, table) = (mask(&all), mask(board));
    let straight_ranks = if has_straight(mine) {
        0
    } else {
        (2..=14)
            .filter(|r| has_straight(mine | 1 << r) && !has_straight(table | 1 << r))
            .count()
    };
    json!({"flush_draw":flush_draw,"straight_completing_ranks":straight_ranks})
}

fn big_blind(view: &PlayerView) -> u64 {
    view.history
        .iter()
        .filter_map(|e| match e {
            Event::Blind { amount, .. } => Some(*amount),
            _ => None,
        })
        .max()
        .unwrap_or(1)
        .max(1)
}

/// Seats acting after this one on later streets get to see this seat act first.
fn in_position(view: &PlayerView) -> bool {
    let n = view.players.len();
    let order = |seat: usize| match (seat + n - view.button) % n {
        0 => n,
        offset => offset,
    };
    view.players
        .iter()
        .filter(|p| !p.folded && p.seat != view.seat)
        .all(|p| order(p.seat) < order(view.seat))
}

fn round(value: f64, places: i32) -> f64 {
    let scale = 10f64.powi(places);
    (value * scale).round() / scale
}

/// Descriptive features available to every scaffold level above `None`.
pub fn features(view: &PlayerView) -> Value {
    let bb = big_blind(view);
    let own = &view.players[view.seat];
    let to_call = view.legal.as_ref().and_then(|l| l.call).unwrap_or(0);
    let opponents: Vec<_> = view
        .players
        .iter()
        .filter(|p| !p.folded && p.seat != view.seat)
        .collect();
    let effective = opponents
        .iter()
        .map(|p| p.stack + p.street_committed)
        .max()
        .unwrap_or(0)
        .min(own.stack + own.street_committed);
    let street_start = view
        .history
        .iter()
        .rposition(|e| matches!(e, Event::Board { .. }))
        .map_or(0, |i| i + 1);
    let mut raises = 0;
    let mut aggressor = None;
    for event in &view.history[street_start..] {
        if let Event::Act {
            seat,
            action: Action::RaiseTo(_),
        } = event
        {
            raises += 1;
            aggressor = Some(*seat);
        }
    }
    let mut out = json!({
        "position": position(view.players.len(), view.seat, view.button),
        "in_position_postflop": in_position(view),
        "big_blind": bb,
        "opponents_in_hand": opponents.len(),
        "to_call": to_call,
        "pot_before_call": view.pot,
        "pot_odds_required_equity": round(to_call as f64 / (view.pot + to_call).max(1) as f64, 3),
        "stack_bb": round(own.stack as f64 / bb as f64, 1),
        "effective_stack_bb": round(effective as f64 / bb as f64, 1),
        "stack_to_pot_ratio": round(effective as f64 / view.pot.max(1) as f64, 2),
        "raises_this_street": raises,
        "last_raiser_this_street": aggressor,
        "hand": notation(view.hole),
        "pricing_and_stacks": pricing_and_stacks(view),
    });
    if view.street != Street::Preflop && view.board.len() >= 3 {
        let mut cards = view.hole.to_vec();
        cards.extend(&view.board);
        let made = evaluate(&cards).expect("valid visible cards");
        out["made_hand"] = json!(CATEGORIES[made.0[0] as usize]);
        out["best_five"] = json!(best_five(view.hole, &view.board).expect("valid visible cards"));
        out["board_texture"] = json!(board_texture(&view.board).expect("valid board"));
        out["blocker_cards"] =
            json!(blocker_cards(view.hole, &view.board).expect("valid visible cards"));
        if view.board.len() == 5 {
            let board = evaluate(&view.board).expect("valid board");
            out["board_alone_makes"] = json!(CATEGORIES[board.0[0] as usize]);
            out["hole_cards_improve_board"] = json!(made > board);
        } else {
            out["draws"] = draws(view.hole, &view.board);
        }
    }
    out
}

/// The decision aids for one decision, or `None` when the scaffold is off or the seat is not
/// acting. Uses only `view`, so it carries no information the seat was not already given.
pub fn aids(scaffold: Scaffold, view: &PlayerView) -> Option<Value> {
    if scaffold == Scaffold::None || view.legal.is_none() {
        return None;
    }
    let mut out = features(view);
    if scaffold >= Scaffold::Equity {
        let opponents = out["opponents_in_hand"].as_u64().unwrap_or(1).max(1) as usize;
        let equity = equity_against(view.hole, &view.board, opponents, EQUITY_SAMPLES);
        out["equity_vs_random_hands"] = json!(round(equity, 3));
        out["equity_note"] = json!(
            "Share of showdowns won against the remaining opponents holding uniformly random cards. Opponents who bet or raise usually hold stronger hands than random."
        );
    }
    if scaffold == Scaffold::Advice {
        out["suggested_action"] = suggestion(view).map(reply).unwrap_or(Value::Null);
        out["suggestion_source"] = json!(
            "A fixed rule: preflop hand-strength thresholds, postflop equity against random hands versus pot odds. It ignores who the opponents are."
        );
    }
    Some(out)
}

/// The reference rule's choice: the default `Solid` scripted policy, deterministic per view.
pub fn suggestion(view: &PlayerView) -> Option<Action> {
    Style::Solid.agent().decide(view).ok()
}

/// An action in the model's reply schema.
pub fn reply(action: Action) -> Value {
    match action {
        Action::Fold => json!({"action":"fold","amount":null}),
        Action::Check => json!({"action":"check","amount":null}),
        Action::Call => json!({"action":"call","amount":null}),
        Action::RaiseTo(n) => json!({"action":"raise_to","amount":n}),
    }
}

/// Coarse action kind for agreement statistics: raise sizes are not compared.
pub fn kind(action: Action) -> &'static str {
    match action {
        Action::Fold => "fold",
        Action::Check | Action::Call => "passive",
        Action::RaiseTo(_) => "raise",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{Hand, Rules};

    fn card(text: &str) -> Card {
        let b = text.as_bytes();
        let rank = NOTATION.iter().position(|c| *c == b[0]).unwrap() as u8;
        let suit = b"cdhs".iter().position(|c| *c == b[1]).unwrap() as u8;
        Card::try_from(suit * 13 + rank).unwrap()
    }

    #[test]
    fn positions_follow_the_blinds() {
        for seats in 2..=6 {
            for button in 0..seats {
                let hand = Hand::new(Rules::default(), vec![200; seats], button, 9).unwrap();
                let view = hand.view(0).unwrap();
                let blinds: Vec<usize> = view
                    .history
                    .iter()
                    .filter_map(|e| match e {
                        Event::Blind { seat, .. } => Some(*seat),
                        _ => None,
                    })
                    .collect();
                assert!(position(seats, blinds[0], button).contains("small_blind"));
                assert_eq!(position(seats, blinds[1], button), "big_blind");
            }
        }
        let six: Vec<_> = (0..6).map(|s| position(6, s, 0)).collect();
        assert_eq!(
            six,
            [
                "button",
                "small_blind",
                "big_blind",
                "under_the_gun",
                "hijack",
                "cutoff"
            ]
        );
    }

    #[test]
    fn notation_and_draws() {
        assert_eq!(notation([card("Kd"), card("As")]), "AKo");
        assert_eq!(notation([card("9h"), card("Th")]), "T9s");
        assert_eq!(notation([card("7c"), card("7d")]), "77");
        let flop = [card("8h"), card("7c"), card("2h")];
        let d = draws([card("9h"), card("Th")], &flop);
        assert_eq!(d["flush_draw"], true);
        assert_eq!(d["straight_completing_ranks"], 2); // J or 6
        let d = draws([card("9c"), card("Js")], &flop);
        assert_eq!(d["flush_draw"], false);
        assert_eq!(d["straight_completing_ranks"], 1); // T only
        // A straight on the board alone is not the player's draw.
        let board = [card("5c"), card("6d"), card("7h"), card("8s")];
        let d = draws([card("Ac"), card("Kd")], &board);
        assert_eq!(d["straight_completing_ranks"], 0);
        assert!(has_straight(1 << 14 | 0b111100)); // A-5 wheel
    }

    #[test]
    fn aids_are_cumulative_and_deterministic() {
        let hand = Hand::new(Rules::default(), vec![200; 6], 0, 4).unwrap();
        let actor = (0..6)
            .find(|&s| hand.view(s).unwrap().legal.is_some())
            .unwrap();
        let view = hand.view(actor).unwrap();
        assert!(aids(Scaffold::None, &view).is_none());
        let other = (actor + 1) % 6;
        assert!(aids(Scaffold::Advice, &hand.view(other).unwrap()).is_none());
        let f = aids(Scaffold::Features, &view).unwrap();
        assert_eq!(f["position"], "under_the_gun");
        assert_eq!(f["opponents_in_hand"], 5);
        assert_eq!(f["to_call"], 2);
        assert!(f.get("equity_vs_random_hands").is_none());
        let e = aids(Scaffold::Equity, &view).unwrap();
        assert!(e["equity_vs_random_hands"].as_f64().unwrap() > 0.0);
        assert!(e.get("suggested_action").is_none());
        let a = aids(Scaffold::Advice, &view).unwrap();
        assert_eq!(a, aids(Scaffold::Advice, &view).unwrap());
        assert_eq!(a["suggested_action"], reply(suggestion(&view).unwrap()));
        for key in f.as_object().unwrap().keys() {
            assert_eq!(a[key], f[key], "{key}");
        }
    }
}
