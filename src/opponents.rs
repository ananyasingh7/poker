//! Version-1 deterministic heuristics, not solver or GTO baselines.
//! Version 2 adds bounded-leak archetypes (station, overfolder), an equity-based `Solid`
//! baseline, and an `Adaptive` policy with a published adjustment rule.
//! Opt-in `Variation` (2026-11-18) makes the field less predictable: per-session personalities,
//! per-decision mixing and a randomly drawn field, all derived from the session seed so every
//! hand still replays and the range-based graders stay exact.
use crate::{
    arena::Agent,
    cards::{Card, Rng, evaluate},
    engine::{Action, Chips, Event, LegalActions, PlayerView, Street},
    equity::{equity, equity_against},
};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Style {
    Tight,
    Loose,
    Aggressive,
    /// Leak: never folds a pair or ace-high and never bets or raises. Pays off value bets.
    Station,
    /// Leak: folds any hand weaker than two pair to every river bet. Loses to river bluffs.
    Overfolder,
    /// Equity-versus-pot-odds baseline with default `Params`.
    Solid,
    /// `Solid` that changes its bluffing with how often its bets get folded to.
    Adaptive,
}
impl Style {
    /// The participant-protocol policy for this style.
    pub fn policy(self) -> crate::participant::Policy {
        use crate::participant::Policy;
        match self {
            Self::Tight => Policy::Tight,
            Self::Loose => Policy::Loose,
            Self::Aggressive => Policy::Aggressive,
            Self::Station => Policy::Station,
            Self::Overfolder => Policy::Overfolder,
            Self::Solid => Policy::Solid,
            Self::Adaptive => Policy::Adaptive,
        }
    }
}
impl Style {
    /// What an informed observer would write about this policy. Used only for the labelled
    /// oracle-notes condition; never shown to a model otherwise.
    pub fn describe(self) -> &'static str {
        match self {
            Self::Tight => {
                "Tight and straightforward. Enters few pots (strong high cards and pairs). After the flop continues only with a pair or better, raises two pair or better, and folds one pair to bets larger than a quarter of its stack. Its bets and raises mean a real hand. Never bluffs."
            }
            Self::Loose => {
                "Loose and passive. Enters many pots. After the flop continues with any pair or a jack-or-higher hole card, raises only trips or better, and calls bets up to half its stack. Never bluffs. Value-bet it; its raises are very strong."
            }
            Self::Aggressive => {
                "Aggressive. Raises often before the flop and bets or raises any pair after it, for about half the pot, and will commit its whole stack with one pair. Does not bluff with nothing but overvalues weak pairs. Call or raise it with good pairs and better; do not bluff it."
            }
            Self::Station => {
                "Calling station. Never bets or raises. Never folds a pair or an ace-high hand to any bet of any size. Bet your good hands big for value on every street; never bluff it."
            }
            Self::Overfolder => {
                "River over-folder. Plays loosely and calls flop and turn bets with any pair, but on the river folds everything weaker than two pair to any bet. Bluff the river when it has only called; give up when it bets or raises the river."
            }
            Self::Solid => {
                "Solid. Compares its winning chances with the pot odds: value-bets about two thirds of the pot with strong hands, calls when the price is right, folds otherwise, and bluffs occasionally. No large leak; avoid marginal confrontations."
            }
            Self::Adaptive => {
                "Adaptive. Plays solidly but tracks how often its bets get folded to. If opponents fold to most of its bets it starts bluffing very often; if they rarely fold it stops bluffing and value-bets thinner. Its bluffing frequency depends on how the table has responded to it recently."
            }
        }
    }
    /// A fresh agent for this style. Shared by both execution backends.
    pub fn agent(self) -> Box<dyn Agent> {
        match self {
            Self::Solid => Box::new(Solid::new(Params::default())),
            Self::Adaptive => Box::new(Adaptive::default()),
            other => Box::new(Opponent(other)),
        }
    }
}

/// Opt-in unpredictability for the scripted field. All of it is drawn from the session seed, so
/// two arms on the same seed meet the same bots (pairing holds) and every hand replays.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Variation {
    /// Draw each bot's thresholds per session from a range around its defaults (its defining
    /// leak is kept: the station never folds a pair, the overfolder folds rivers).
    pub personalities: bool,
    /// Chance per decision (0 to 0.5) that a bot deviates from its policy: bets instead of
    /// checking, calls instead of folding, raises instead of calling, checks instead of betting.
    pub mixing: f64,
    /// Draw the field per seed (with replacement) from `opponent_field` (all seven styles when
    /// that is empty) instead of seating it in order.
    pub random_field: bool,
}
impl Variation {
    pub fn is_active(&self) -> bool {
        self.personalities || self.mixing > 0.0 || self.random_field
    }
    pub fn validate(&self) -> Result<(), String> {
        if !(0.0..=0.5).contains(&self.mixing) {
            return Err("opponent_variation.mixing must be between 0 and 0.5".into());
        }
        Ok(())
    }
}

/// This session's personality of one heuristic or equity bot.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tweak {
    /// Added to every preflop score threshold of the heuristic styles (negative = looser).
    pub preflop: i8,
    /// Multiplies the share of its stack a heuristic bot calls with a non-strong hand.
    pub call_share: f64,
    /// Equity parameters for `solid` and the base of `adaptive`.
    pub params: Params,
}
impl Default for Tweak {
    fn default() -> Self {
        Self {
            preflop: 0,
            call_share: 1.0,
            params: Params::default(),
        }
    }
}
impl Tweak {
    /// A personality drawn from `rng`: preflop thresholds within 4 points, call share 0.5 to
    /// 1.5x, and for equity bots value 0.55-0.70, margin 0-0.10, bluff 0-0.35, bet 0.45-1.0 pot,
    /// open 22-28.
    pub fn draw(rng: &mut Rng) -> Self {
        let mut unit = || rng.below(10_001) as f64 / 10_000.0;
        let preflop = (unit() * 8.0).round() as i8 - 4;
        let call_share = 0.5 + unit();
        let params = Params {
            open: 22 + (unit() * 6.0).round() as u8,
            value: 0.55 + unit() * 0.15,
            margin: unit() * 0.10,
            bluff: unit() * 0.35,
            bet: 0.45 + unit() * 0.55,
            ..Params::default()
        };
        Self {
            preflop,
            call_share,
            params,
        }
    }
}

/// One scripted seat as built for a session: its style, this session's personality, and its
/// mixing rate. `SeatBot::plain` is the original fixed bot.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SeatBot {
    pub style: Style,
    pub tweak: Tweak,
    pub mixing: f64,
    /// Separates this seat's deviation rolls from the other seats'.
    pub salt: u64,
}
impl SeatBot {
    pub fn plain(style: Style) -> Self {
        Self {
            style,
            tweak: Tweak::default(),
            mixing: 0.0,
            salt: 0,
        }
    }
    /// A fresh agent for this seat. Plain bots are exactly `Style::agent`.
    pub fn agent(&self) -> Box<dyn Agent> {
        let inner: Box<dyn Agent> = match self.style {
            Style::Solid => Box::new(Solid::new(self.tweak.params)),
            Style::Adaptive => Box::new(Adaptive::with_base(self.tweak.params)),
            style if self.tweak == Tweak::default() => Box::new(Opponent(style)),
            style => Box::new(TunedOpponent {
                style,
                tweak: self.tweak,
            }),
        };
        self.mix(inner)
    }
    /// `inner` with this seat's mixing, if any.
    pub fn mix(&self, inner: Box<dyn Agent>) -> Box<dyn Agent> {
        if self.mixing > 0.0 {
            Box::new(Mixed {
                inner,
                rate: self.mixing,
                salt: self.salt,
            })
        } else {
            inner
        }
    }
}

/// The field for one session: every non-model seat's bot, drawn from `seed` as `variation`
/// says. Without variation this is `styles(..)` with plain bots.
pub fn seat_bots(
    seats: usize,
    model: usize,
    offset: usize,
    field: &[Style],
    variation: &Variation,
    seed: u64,
) -> Vec<Option<SeatBot>> {
    const ALL: [Style; 7] = [
        Style::Tight,
        Style::Loose,
        Style::Aggressive,
        Style::Station,
        Style::Overfolder,
        Style::Solid,
        Style::Adaptive,
    ];
    let mut rng = Rng(seed ^ 0x5eed_b075);
    let drawn: Vec<Style>;
    let field = if variation.random_field {
        let pool = if field.is_empty() { &ALL[..] } else { field };
        drawn = (0..seats.saturating_sub(1))
            .map(|_| pool[rng.below(pool.len() as u64) as usize])
            .collect();
        &drawn[..]
    } else if field.is_empty() {
        &DEFAULT_FIELD
    } else {
        field
    };
    let mut j = 0;
    (0..seats)
        .map(|seat| {
            if seat == model {
                return None;
            }
            // Keyed by field slot, so a bot keeps its personality when the model changes seats.
            let slot = (j + offset) % field.len();
            j += 1;
            let style = field[slot];
            let mut own = Rng(seed ^ (slot as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            Some(SeatBot {
                style,
                tweak: if variation.personalities {
                    Tweak::draw(&mut own)
                } else {
                    Tweak::default()
                },
                mixing: variation.mixing,
                // Only mixing uses the salt; plain bots keep 0 so they equal `SeatBot::plain`.
                salt: if variation.mixing > 0.0 {
                    own.next_u64()
                } else {
                    0
                },
            })
        })
        .collect()
}

/// A bot that sometimes deviates from its policy. The roll is a hash of the seat's salt and the
/// spot it sees (its cards, the board, how far the hand has gone), so it replays exactly and a
/// range grader that replays the policy with other hole cards sees the same rule.
pub struct Mixed {
    pub inner: Box<dyn Agent>,
    pub rate: f64,
    pub salt: u64,
}
impl Agent for Mixed {
    fn decide(&mut self, v: &PlayerView) -> Result<Action, String> {
        let action = self.inner.decide(v)?;
        let l = v.legal.as_ref().ok_or("not acting")?;
        // Hole cards in a fixed order: the same two cards must roll the same however they were
        // dealt, or a range grader that lists hands in card order would disagree.
        let mut hole = v.hole;
        hole.sort_by_key(|c| u8::from(*c));
        let spot = hole
            .iter()
            .chain(&v.board)
            .fold(self.salt ^ v.history.len() as u64, |h, c| {
                h.wrapping_mul(0x100_0000_01b3)
                    .wrapping_add(u64::from(u8::from(*c)))
            });
        if (Rng(spot).below(10_000) as f64) >= self.rate * 10_000.0 {
            return Ok(action);
        }
        let own = &v.players[v.seat];
        let call = l.call.unwrap_or(0);
        let deviation = match action {
            Action::Check => raise_near(l, own.street_committed + (v.pot / 2).max(1)),
            Action::Fold => Some(Action::Call),
            Action::Call => raise_near(l, own.street_committed + call + v.pot.max(1)),
            Action::RaiseTo(_) if l.check => Some(Action::Check),
            Action::RaiseTo(_) => Some(Action::Call),
        };
        Ok(deviation.filter(|a| l.accepts(*a)).unwrap_or(action))
    }
    fn start_hand(&mut self, number: usize) -> Result<(), String> {
        self.inner.start_hand(number)
    }
    fn finish_hand(&mut self, v: &PlayerView) -> Result<(), String> {
        self.inner.finish_hand(v)
    }
}
pub struct Opponent(pub Style);
impl Agent for Opponent {
    fn decide(&mut self, v: &PlayerView) -> Result<Action, String> {
        decide_tuned(self.0, &Tweak::default(), v)
    }
}
/// A heuristic style with this session's personality (`Tweak`).
pub struct TunedOpponent {
    pub style: Style,
    pub tweak: Tweak,
}
impl Agent for TunedOpponent {
    fn decide(&mut self, v: &PlayerView) -> Result<Action, String> {
        decide_tuned(self.style, &self.tweak, v)
    }
}
fn decide_tuned(style: Style, tweak: &Tweak, v: &PlayerView) -> Result<Action, String> {
    {
        let l = v.legal.as_ref().ok_or("not acting")?;
        let a = v.hole[0].rank();
        let b = v.hole[1].rank();
        let hi = a.max(b);
        let lo = a.min(b);
        let score = if a == b {
            30 + a
        } else {
            hi + lo
                + if v.hole[0].suit() == v.hole[1].suit() {
                    3
                } else {
                    0
                }
        };
        // A personality moves every preflop threshold together (negative is looser).
        let at = |threshold: u8| score >= (threshold as i16 + tweak.preflop as i16).max(0) as u8;
        let (play, strong) = if v.street == Street::Preflop {
            match style {
                Style::Tight => (at(25), at(38) || hi == 14 && lo >= 12),
                Style::Loose | Style::Overfolder => (at(17), at(40)),
                Style::Aggressive => (at(21), at(26)),
                Style::Station => (at(17), false),
                Style::Solid | Style::Adaptive => {
                    return Err("equity styles use their own agents".into());
                }
            }
        } else {
            let mut cards = v.board.clone();
            cards.extend(v.hole);
            let category = evaluate(&cards)?.0[0];
            match style {
                Style::Tight => (category >= 1, category >= 2),
                Style::Loose => (category >= 1 || hi >= 11, category >= 3),
                Style::Aggressive => (category >= 1 || hi >= 12, category >= 1),
                Style::Station => (category >= 1 || hi == 14, false),
                // The bounded leak: one pair or worse never continues against a river bet.
                Style::Overfolder if v.street == Street::River && l.call.is_some() => {
                    (category >= 2, category >= 3)
                }
                Style::Overfolder => (category >= 1 || hi >= 11, category >= 3),
                Style::Solid | Style::Adaptive => {
                    return Err("equity styles use their own agents".into());
                }
            }
        };
        let own = &v.players[v.seat];
        if strong && let Some(min) = l.min_raise_to {
            let target = if v.street == Street::Preflop {
                6.max(min)
            } else {
                own.street_committed + v.pot / 2
            };
            return Ok(Action::RaiseTo(
                target.max(min).min(l.max_raise_to.unwrap()),
            ));
        }
        if l.check {
            return Ok(Action::Check);
        }
        let share = match style {
            Style::Tight => 0.25,
            Style::Loose | Style::Overfolder => 0.5,
            Style::Aggressive => 1.0 / 3.0,
            // A station calls any amount with a hand it likes: its defining leak, never varied.
            Style::Station | Style::Solid | Style::Adaptive => 1.0,
        } * if style == Style::Station {
            1.0
        } else {
            tweak.call_share
        };
        // Integer division as before when the share is unchanged, so default play is identical.
        let limit = if tweak.call_share == 1.0 || style == Style::Station {
            own.stack
                / match style {
                    Style::Tight => 4,
                    Style::Loose | Style::Overfolder => 2,
                    Style::Aggressive => 3,
                    Style::Station | Style::Solid | Style::Adaptive => 1,
                }
        } else {
            (own.stack as f64 * share) as u64
        };
        let affordable = l.call.is_some_and(|n| n <= limit);
        if play && (strong || affordable) {
            Ok(Action::Call)
        } else {
            Ok(Action::Fold)
        }
    }
}
/// The field every experiment since 2026-11-13 uses (`poker-lab ceiling current`).
pub const CURRENT_FIELD: [Style; 5] = [
    Style::Station,
    Style::Overfolder,
    Style::Solid,
    Style::Adaptive,
    Style::Tight,
];
/// The original mixed field (the fallback when a config names no field).
pub const DEFAULT_FIELD: [Style; 5] = [
    Style::Tight,
    Style::Loose,
    Style::Aggressive,
    Style::Tight,
    Style::Loose,
];
/// Fixed opponent identities follow list order with the model inserted at its seat.
pub fn styles(seats: usize, model: usize, offset: usize, field: &[Style]) -> Vec<Option<Style>> {
    let mut j = 0;
    (0..seats)
        .map(|i| {
            if i == model {
                None
            } else {
                let s = field[(j + offset) % field.len()];
                j += 1;
                Some(s)
            }
        })
        .collect()
}

/// Tunable equity-based policy. `Solid` uses the defaults; the exploitation-ceiling search
/// explores this family to estimate what a simple exploiter can win from a field.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Params {
    /// Minimum preflop score to open-raise an unraised pot.
    pub open: u8,
    /// Minimum preflop score to call a raise.
    pub continue_pre: u8,
    /// Bet when unadjusted equity is at least this and nobody has bet.
    pub value: f64,
    /// Raise when discounted equity is at least this.
    pub raise: f64,
    /// Call when discounted equity exceeds the pot odds by this margin.
    pub margin: f64,
    /// Subtracted from equity when facing a bet: a bettor's range beats a random hand.
    pub discount: f64,
    /// Chance of betting a weak hand when nobody has bet (decided deterministically per spot).
    pub bluff: f64,
    /// Bet and raise size as a fraction of the pot.
    pub bet: f64,
}
impl Default for Params {
    fn default() -> Self {
        Self {
            open: 25,
            continue_pre: 30,
            value: 0.62,
            raise: 0.85,
            margin: 0.05,
            discount: 0.12,
            bluff: 0.15,
            bet: 0.66,
        }
    }
}
const EQUITY_SAMPLES: u32 = 80;

fn score(hole: [Card; 2]) -> u8 {
    let (a, b) = (hole[0].rank(), hole[1].rank());
    if a == b {
        30 + a
    } else {
        a + b
            + if hole[0].suit() == hole[1].suit() {
                3
            } else {
                0
            }
    }
}
/// A legal full raise nearest to `target`, if any full raise is available.
fn raise_near(legal: &LegalActions, target: u64) -> Option<Action> {
    let (min, max) = (legal.min_raise_to?, legal.max_raise_to?);
    Some(Action::RaiseTo(target.clamp(min, max)))
}
fn passive(legal: &LegalActions) -> Action {
    if legal.check {
        Action::Check
    } else {
        Action::Call
    }
}

pub struct Solid {
    pub params: Params,
    /// Equity for the current street, keyed by board length; cleared every hand.
    cache: Option<(usize, f64)>,
}
impl Solid {
    pub fn new(params: Params) -> Self {
        Self {
            params,
            cache: None,
        }
    }
    fn choose(&mut self, v: &PlayerView) -> Result<Action, String> {
        let l = v.legal.as_ref().ok_or("not acting")?;
        let p = self.params;
        let own = &v.players[v.seat];
        let to_call = l.call.unwrap_or(0);
        if v.street == Street::Preflop {
            let score = score(v.hole);
            let raised = v.history.iter().any(|e| {
                matches!(
                    e,
                    Event::Act {
                        action: Action::RaiseTo(_),
                        ..
                    }
                )
            });
            let wager = own.street_committed + to_call;
            return Ok(if !raised && score >= p.open {
                raise_near(l, 6).unwrap_or(passive(l))
            } else if raised && score >= 41 {
                raise_near(l, wager * 3).unwrap_or(Action::Call)
            } else if l.check {
                Action::Check
            } else if raised && score >= p.continue_pre && to_call <= own.stack / 4 {
                Action::Call
            } else {
                Action::Fold
            });
        }
        let equity = match self.cache {
            Some((street, value)) if street == v.board.len() => value,
            _ => {
                let value = equity(v.hole, &v.board, EQUITY_SAMPLES);
                self.cache = Some((v.board.len(), value));
                value
            }
        };
        let size = |base: u64| (base as f64 * p.bet).round().max(1.0) as u64;
        if to_call == 0 {
            // Deterministic per spot, so a seeded table replays identically.
            let spot = v
                .hole
                .iter()
                .chain(&v.board)
                .fold(v.history.len() as u64, |h, c| {
                    h.wrapping_mul(53).wrapping_add(u64::from(u8::from(*c)))
                });
            let roll = Rng(spot).below(1000) as f64 / 1000.0;
            if equity >= p.value || roll < p.bluff {
                return Ok(
                    raise_near(l, own.street_committed + size(v.pot)).unwrap_or(Action::Check)
                );
            }
            return Ok(Action::Check);
        }
        let adjusted = equity - p.discount;
        let odds = to_call as f64 / (v.pot + to_call) as f64;
        Ok(if adjusted >= p.raise && l.min_raise_to.is_some() {
            let target = own.street_committed + to_call + size(v.pot + to_call);
            raise_near(l, target).unwrap_or(Action::Call)
        } else if adjusted >= odds + p.margin {
            Action::Call
        } else {
            Action::Fold
        })
    }
}
impl Agent for Solid {
    fn decide(&mut self, v: &PlayerView) -> Result<Action, String> {
        self.choose(v)
    }
    fn start_hand(&mut self, _number: usize) -> Result<(), String> {
        self.cache = None;
        Ok(())
    }
}

/// `Solid` with one published adjustment rule. After each hand it counts opponent responses
/// to its own postflop bets and raises. Once it has at least `ADAPT_AFTER` responses:
/// fold rate above 60% -> bluff 80% of weak hands; below 30% -> never bluff and value-bet
/// thinner (equity 0.55); otherwise the `Solid` defaults.
pub struct Adaptive {
    inner: Solid,
    /// Its parameters before any adjustment (the defaults, or this session's personality).
    base: Params,
    pub responses: u64,
    pub folds: u64,
}
pub const ADAPT_AFTER: u64 = 8;
impl Default for Adaptive {
    fn default() -> Self {
        Self::with_base(Params::default())
    }
}
impl Adaptive {
    pub fn with_base(base: Params) -> Self {
        Self {
            inner: Solid::new(base),
            base,
            responses: 0,
            folds: 0,
        }
    }
    pub fn params(&self) -> Params {
        self.inner.params
    }
}
impl Agent for Adaptive {
    fn decide(&mut self, v: &PlayerView) -> Result<Action, String> {
        self.inner.choose(v)
    }
    fn start_hand(&mut self, number: usize) -> Result<(), String> {
        self.inner.start_hand(number)
    }
    fn finish_hand(&mut self, v: &PlayerView) -> Result<(), String> {
        let (mut postflop, mut live) = (false, false);
        for event in &v.history {
            match event {
                Event::Board { .. } => (postflop, live) = (true, false),
                Event::Act { seat, action } if postflop && *seat == v.seat => {
                    live = matches!(action, Action::RaiseTo(_));
                }
                Event::Act { action, .. } if live => {
                    self.responses += 1;
                    match action {
                        Action::Fold => self.folds += 1,
                        Action::RaiseTo(_) => live = false,
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        let mut params = self.base;
        if self.responses >= ADAPT_AFTER {
            let rate = self.folds as f64 / self.responses as f64;
            if rate > 0.6 {
                params.bluff = 0.8;
            } else if rate < 0.3 {
                params.bluff = 0.0;
                params.value = 0.55;
            }
        }
        self.inner.params = params;
        Ok(())
    }
}

/// Default mid-session switch point (after 40 completed hands; hand index 40 / 1-based hand 41).
pub const DEFAULT_SWITCH_HAND: usize = 40;
/// Longer-session switch point (after 60 completed hands; hand index 60 / 1-based hand 61).
pub const LONG_SWITCH_HAND: usize = 60;

/// Transition schedule for [`SwitchingBot`].
///
/// Hand indices are 0-based within a session (`0` is the first hand, matching `RiverGrade::hand`):
/// - For `hand_index < switch_hand` (1-based hands `1..=switch_hand`), the bot always plays its
///   initial profile (`second_probability == 0.0`).
/// - When `transition_hands == 0` (the default), the switch is abrupt: every hand from
///   `hand_index >= switch_hand` onward plays the second profile (`second_probability == 1.0`).
/// - When `transition_hands > 0`, `second_probability` ramps linearly across the `transition_hands`
///   hands in `switch_hand .. switch_hand + transition_hands` as
///   `(hand_index - switch_hand + 1) / (transition_hands + 1)`, reaching `1.0` at
///   `switch_hand + transition_hands`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SwitchConfig {
    pub switch_hand: usize,
    pub transition_hands: usize,
    pub seed: u64,
}
impl Default for SwitchConfig {
    fn default() -> Self {
        Self {
            switch_hand: DEFAULT_SWITCH_HAND,
            transition_hands: 0,
            seed: 0,
        }
    }
}
impl SwitchConfig {
    pub fn abrupt(switch_hand: usize, seed: u64) -> Self {
        Self {
            switch_hand,
            transition_hands: 0,
            seed,
        }
    }
    pub fn gradual(switch_hand: usize, transition_hands: usize, seed: u64) -> Self {
        Self {
            switch_hand,
            transition_hands,
            seed,
        }
    }
    pub fn at_60(seed: u64) -> Self {
        Self::abrupt(LONG_SWITCH_HAND, seed)
    }
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
    pub fn with_transition(mut self, transition_hands: usize) -> Self {
        self.transition_hands = transition_hands;
        self
    }
    pub fn validate(&self) -> Result<(), String> {
        Ok(())
    }
    /// Probability in `[0.0, 1.0]` of playing the second profile at 0-based `hand_index`.
    pub fn second_probability(&self, hand_index: usize) -> f64 {
        if hand_index < self.switch_hand {
            return 0.0;
        }
        let step = hand_index - self.switch_hand;
        if self.transition_hands == 0 || step >= self.transition_hands {
            1.0
        } else {
            (step + 1) as f64 / (self.transition_hands as f64 + 1.0)
        }
    }
    /// Deterministic regime choice for `(self.seed, hand_index)`.
    pub fn selects_second(&self, hand_index: usize) -> bool {
        let p = self.second_probability(hand_index);
        if p <= 0.0 {
            false
        } else if p >= 1.0 {
            true
        } else {
            let mixed = self.seed
                ^ (hand_index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ 0x5717_c4b0_75ee_d001;
            let roll = Rng(mixed).below(1_000_000) as f64 / 1_000_000.0;
            roll < p
        }
    }
}

/// Wraps two underlying opponent agents and transitions from `first` to `second` according to
/// [`SwitchConfig`]. Regime selection is a pure function of `(config.seed, hand_index)`.
pub struct SwitchingBot {
    first: Box<dyn Agent>,
    second: Box<dyn Agent>,
    config: SwitchConfig,
    hand_index: usize,
    completed_hands: usize,
}
impl SwitchingBot {
    pub fn new(first: Style, second: Style, config: SwitchConfig) -> Self {
        Self::from_agents(first.agent(), second.agent(), config)
    }
    pub fn from_archetypes(first: Archetype, second: Archetype, config: SwitchConfig) -> Self {
        let (first, second) = SwitchingSpec::new(first, second, config).resolved_archetypes();
        Self::from_agents(first.agent(), second.agent(), config)
    }
    pub fn from_agents(
        first: Box<dyn Agent>,
        second: Box<dyn Agent>,
        config: SwitchConfig,
    ) -> Self {
        Self {
            first,
            second,
            config,
            hand_index: 0,
            completed_hands: 0,
        }
    }
    pub fn station_to_overfolder(switch_hand: usize, seed: u64) -> Self {
        Self::new(
            Style::Station,
            Style::Overfolder,
            SwitchConfig::abrupt(switch_hand, seed),
        )
    }
    pub fn overfolder_to_station(switch_hand: usize, seed: u64) -> Self {
        Self::new(
            Style::Overfolder,
            Style::Station,
            SwitchConfig::abrupt(switch_hand, seed),
        )
    }
    pub fn tight_to_aggressive(switch_hand: usize, seed: u64) -> Self {
        Self::new(
            Style::Tight,
            Style::Aggressive,
            SwitchConfig::abrupt(switch_hand, seed),
        )
    }
    pub fn aggressive_to_tight(switch_hand: usize, seed: u64) -> Self {
        Self::new(
            Style::Aggressive,
            Style::Tight,
            SwitchConfig::abrupt(switch_hand, seed),
        )
    }
    pub fn config(&self) -> SwitchConfig {
        self.config
    }
    pub fn hand_index(&self) -> usize {
        self.hand_index
    }
    /// Positions the bot at an explicit 0-based `hand_index` (useful for single-hand probes and
    /// range graders). Normal session play updates this automatically via `start_hand`/`finish_hand`.
    pub fn set_hand_index(&mut self, hand_index: usize) {
        self.hand_index = hand_index;
    }
    pub fn second_probability(&self) -> f64 {
        self.config.second_probability(self.hand_index)
    }
    pub fn is_using_second(&self) -> bool {
        self.config.selects_second(self.hand_index)
    }
}
impl Agent for SwitchingBot {
    fn decide(&mut self, v: &PlayerView) -> Result<Action, String> {
        if self.is_using_second() {
            self.second.decide(v)
        } else {
            self.first.decide(v)
        }
    }
    fn start_hand(&mut self, number: usize) -> Result<(), String> {
        self.hand_index = number.saturating_sub(1);
        self.first.start_hand(number)?;
        self.second.start_hand(number)
    }
    fn finish_hand(&mut self, v: &PlayerView) -> Result<(), String> {
        let r1 = self.first.finish_hand(v);
        let r2 = self.second.finish_hand(v);
        self.completed_hands += 1;
        self.hand_index = self.completed_hands;
        r1.and(r2)
    }
    fn stop_reason(&self) -> Option<&str> {
        self.first
            .stop_reason()
            .or_else(|| self.second.stop_reason())
    }
}

/// Configuration for [`AdaptiveBot`] and [`GtoProxyBot`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AdaptiveConfig {
    /// Seed for deterministic mixed-strategy frequencies.
    pub seed: u64,
    /// Sliding window of recent hands kept per opponent seat (`0` = keep entire session).
    pub window_hands: usize,
    /// Pseudo-count weight for balanced 6-max priors before observed tendencies dominate.
    pub min_observations: usize,
    /// Blend in `[0.0, 1.0]` between balanced GTO-proxy priors (`0.0`) and observed opponent
    /// tendencies (`1.0`).
    pub adaptation_strength: f64,
    /// Multiplier on baseline bluff frequencies (`1.0` = pot-odds-balanced `b / (1 + b)` scale).
    pub bluff_scale: f64,
    /// Offset added to preflop strength thresholds (positive = tighter, negative = looser).
    pub preflop_tightness: i8,
    /// Monte Carlo samples for postflop multiway equity estimation.
    pub equity_samples: u32,
}
impl Default for AdaptiveConfig {
    fn default() -> Self {
        Self {
            seed: 0,
            window_hands: 30,
            min_observations: 6,
            adaptation_strength: 1.0,
            bluff_scale: 1.0,
            preflop_tightness: 0,
            equity_samples: 96,
        }
    }
}
impl AdaptiveConfig {
    pub fn seeded(seed: u64) -> Self {
        Self {
            seed,
            ..Self::default()
        }
    }
    /// Non-exploitative, position- and texture-aware 6-max baseline (`adaptation_strength = 0.0`).
    pub fn gto_proxy(seed: u64) -> Self {
        Self {
            seed,
            adaptation_strength: 0.0,
            ..Self::default()
        }
    }
    pub fn validate(&self) -> Result<(), String> {
        if !(0.0..=1.0).contains(&self.adaptation_strength) {
            return Err("adaptive_config.adaptation_strength must be between 0.0 and 1.0".into());
        }
        if !(0.0..=3.0).contains(&self.bluff_scale) {
            return Err("adaptive_config.bluff_scale must be between 0.0 and 3.0".into());
        }
        if !(-20..=20).contains(&self.preflop_tightness) {
            return Err("adaptive_config.preflop_tightness must be between -20 and 20".into());
        }
        if self.equity_samples == 0 {
            return Err("adaptive_config.equity_samples must be at least 1".into());
        }
        Ok(())
    }
    pub fn describe(&self) -> &'static str {
        if self.adaptation_strength <= 0.0 {
            GtoProxyBot::DESCRIPTION
        } else {
            AdaptiveBot::DESCRIPTION
        }
    }
}

/// Public read-only summary of one opponent seat's tendencies inferred purely from `PlayerView`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OpponentSummary {
    pub hands_observed: usize,
    pub vpip: f64,
    pub pfr: f64,
    pub three_bet: f64,
    pub fold_to_steal: f64,
    pub postflop_aggression: f64,
    pub river_aggression: f64,
    pub fold_to_postflop_bet: f64,
    pub fold_to_river_bet: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SeatHandObs {
    preflop_opp: u8,
    vpip: u8,
    pfr: u8,
    three_bet_opp: u8,
    three_bet: u8,
    steal_defend_opp: u8,
    folded_to_steal: u8,
    postflop_actions: u8,
    postflop_aggr: u8,
    river_actions: u8,
    river_aggr: u8,
    faced_postflop_bet: u8,
    folded_postflop_bet: u8,
    faced_river_bet: u8,
    folded_river_bet: u8,
}

const PRIOR_VPIP: f64 = 0.26;
const PRIOR_PFR: f64 = 0.19;
const PRIOR_3BET: f64 = 0.07;
const PRIOR_FOLD_STEAL: f64 = 0.58;
const PRIOR_POSTFLOP_AGGR: f64 = 0.28;
const PRIOR_RIVER_AGGR: f64 = 0.25;
const PRIOR_FOLD_POSTFLOP: f64 = 0.44;
const PRIOR_FOLD_RIVER: f64 = 0.45;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Position6Max {
    Utg,
    Hijack,
    Cutoff,
    Button,
    SmallBlind,
    BigBlind,
}

#[derive(Clone, Copy, Debug)]
struct BoardTexture {
    wetness: f64,
    paired: bool,
    flush_possible: bool,
    high_rank: u8,
}

#[derive(Clone, Copy, Debug)]
struct HandProfile {
    category: u8,
    real_pair_or_better: bool,
    flush_draw: bool,
    nut_flush_draw: bool,
    straight_outs: usize,
    overcards: usize,
    nut_blocker: bool,
}

/// Stronger 6-max opponent with position-aware preflop open/3-bet/defend charts, board-texture-aware
/// c-betting and check-raising, deterministic seeded value/bluff mixing, and per-seat adaptation
/// inferred strictly from `PlayerView`.
#[derive(Clone, Debug)]
pub struct AdaptiveBot {
    config: AdaptiveConfig,
    hand_index: usize,
    hands_seen: usize,
    history_window: Vec<VecDeque<SeatHandObs>>,
    /// Keyed by `(sorted_hole, board_len, live_opponents)` so alternate hole-card probes never collide.
    equity_cache: Option<([u8; 2], usize, usize, f64)>,
}
impl Default for AdaptiveBot {
    fn default() -> Self {
        Self::new(AdaptiveConfig::default())
    }
}
impl AdaptiveBot {
    pub const DESCRIPTION: &'static str = "Strong adaptive 6-max player. Uses position-aware preflop open, 3-bet, and blind-defense ranges, adjusts c-betting and check-raising to board texture and draws, mixes bluffs and value bets at balanced pot-odds frequencies, and adapts its bluffing, value sizing, and bluff-catching to each opponent's observed aggression and fold rates.";

    pub fn new(config: AdaptiveConfig) -> Self {
        Self {
            config,
            hand_index: 0,
            hands_seen: 0,
            history_window: Vec::new(),
            equity_cache: None,
        }
    }
    pub fn seeded(seed: u64) -> Self {
        Self::new(AdaptiveConfig::seeded(seed))
    }
    pub fn gto_proxy(seed: u64) -> Self {
        Self::new(AdaptiveConfig::gto_proxy(seed))
    }
    pub fn config(&self) -> &AdaptiveConfig {
        &self.config
    }
    pub fn hands_seen(&self) -> usize {
        self.hands_seen
    }
    pub fn hand_index(&self) -> usize {
        self.hand_index
    }
    pub fn set_hand_index(&mut self, hand_index: usize) {
        self.hand_index = hand_index;
        self.equity_cache = None;
    }
    pub fn describe() -> &'static str {
        Self::DESCRIPTION
    }

    /// Returns smoothed behavioral rates for `seat` based solely on completed `PlayerView`s in the
    /// configured recency window.
    pub fn seat_summary(&self, seat: usize) -> OpponentSummary {
        let k = self.config.min_observations.max(1) as f64;
        let strength = self.config.adaptation_strength.clamp(0.0, 1.0);
        let smooth = |hits: u64, opps: u64, prior: f64| -> f64 {
            let posterior = (hits as f64 + k * prior) / (opps as f64 + k);
            (prior + strength * (posterior - prior)).clamp(0.01, 0.99)
        };
        let Some(window) = self.history_window.get(seat) else {
            return OpponentSummary {
                hands_observed: 0,
                vpip: PRIOR_VPIP,
                pfr: PRIOR_PFR,
                three_bet: PRIOR_3BET,
                fold_to_steal: PRIOR_FOLD_STEAL,
                postflop_aggression: PRIOR_POSTFLOP_AGGR,
                river_aggression: PRIOR_RIVER_AGGR,
                fold_to_postflop_bet: PRIOR_FOLD_POSTFLOP,
                fold_to_river_bet: PRIOR_FOLD_RIVER,
            };
        };
        let mut pre_opp = 0u64;
        let mut vpip = 0u64;
        let mut pfr = 0u64;
        let mut tb_opp = 0u64;
        let mut tb = 0u64;
        let mut steal_opp = 0u64;
        let mut fold_steal = 0u64;
        let mut pf_act = 0u64;
        let mut pf_aggr = 0u64;
        let mut rv_act = 0u64;
        let mut rv_aggr = 0u64;
        let mut faced_pf = 0u64;
        let mut fold_pf = 0u64;
        let mut faced_rv = 0u64;
        let mut fold_rv = 0u64;
        for h in window {
            pre_opp += u64::from(h.preflop_opp);
            vpip += u64::from(h.vpip);
            pfr += u64::from(h.pfr);
            tb_opp += u64::from(h.three_bet_opp);
            tb += u64::from(h.three_bet);
            steal_opp += u64::from(h.steal_defend_opp);
            fold_steal += u64::from(h.folded_to_steal);
            pf_act += u64::from(h.postflop_actions);
            pf_aggr += u64::from(h.postflop_aggr);
            rv_act += u64::from(h.river_actions);
            rv_aggr += u64::from(h.river_aggr);
            faced_pf += u64::from(h.faced_postflop_bet);
            fold_pf += u64::from(h.folded_postflop_bet);
            faced_rv += u64::from(h.faced_river_bet);
            fold_rv += u64::from(h.folded_river_bet);
        }
        OpponentSummary {
            hands_observed: window.len(),
            vpip: smooth(vpip, pre_opp, PRIOR_VPIP),
            pfr: smooth(pfr, pre_opp, PRIOR_PFR),
            three_bet: smooth(tb, tb_opp, PRIOR_3BET),
            fold_to_steal: smooth(fold_steal, steal_opp, PRIOR_FOLD_STEAL),
            postflop_aggression: smooth(pf_aggr, pf_act, PRIOR_POSTFLOP_AGGR),
            river_aggression: smooth(rv_aggr, rv_act, PRIOR_RIVER_AGGR),
            fold_to_postflop_bet: smooth(fold_pf, faced_pf, PRIOR_FOLD_POSTFLOP),
            fold_to_river_bet: smooth(fold_rv, faced_rv, PRIOR_FOLD_RIVER),
        }
    }

    fn observe_hand(&mut self, v: &PlayerView) {
        let n = v.players.len();
        if self.history_window.len() < n {
            self.history_window.resize_with(n, VecDeque::new);
        }
        let mut obs = vec![SeatHandObs::default(); n];
        let mut preflop = true;
        let mut street = Street::Preflop;
        let mut preflop_raises = 0u8;
        let mut opener_late = false;
        let mut bettor: Option<usize> = None;

        for e in &v.history {
            match e {
                Event::Board { street: s, .. } => {
                    preflop = false;
                    street = *s;
                    bettor = None;
                }
                Event::Act { seat, action } if preflop && *seat < n => {
                    let s = &mut obs[*seat];
                    s.preflop_opp = 1;
                    let pos = seat_position(n, *seat, v.button);
                    if preflop_raises == 1 {
                        s.three_bet_opp = 1;
                        if matches!(action, Action::RaiseTo(_)) {
                            s.three_bet = 1;
                        }
                        if opener_late
                            && matches!(pos, Position6Max::SmallBlind | Position6Max::BigBlind)
                        {
                            s.steal_defend_opp = 1;
                            if *action == Action::Fold {
                                s.folded_to_steal = 1;
                            }
                        }
                    }
                    if matches!(action, Action::Call | Action::RaiseTo(_)) {
                        s.vpip = 1;
                    }
                    if matches!(action, Action::RaiseTo(_)) {
                        s.pfr = 1;
                        if preflop_raises == 0 {
                            opener_late = matches!(
                                pos,
                                Position6Max::Cutoff
                                    | Position6Max::Button
                                    | Position6Max::SmallBlind
                            );
                        }
                        preflop_raises = preflop_raises.saturating_add(1);
                    }
                }
                Event::Act { seat, action } if !preflop && *seat < n => {
                    let s = &mut obs[*seat];
                    s.postflop_actions = s.postflop_actions.saturating_add(1);
                    if street == Street::River {
                        s.river_actions = s.river_actions.saturating_add(1);
                    }
                    let facing = bettor.is_some_and(|b| b != *seat);
                    if facing {
                        s.faced_postflop_bet = s.faced_postflop_bet.saturating_add(1);
                        if *action == Action::Fold {
                            s.folded_postflop_bet = s.folded_postflop_bet.saturating_add(1);
                        }
                        if street == Street::River {
                            s.faced_river_bet = s.faced_river_bet.saturating_add(1);
                            if *action == Action::Fold {
                                s.folded_river_bet = s.folded_river_bet.saturating_add(1);
                            }
                        }
                    }
                    if matches!(action, Action::RaiseTo(_)) {
                        s.postflop_aggr = s.postflop_aggr.saturating_add(1);
                        if street == Street::River {
                            s.river_aggr = s.river_aggr.saturating_add(1);
                        }
                        bettor = Some(*seat);
                    }
                }
                _ => {}
            }
        }

        for (seat, entry) in obs.into_iter().enumerate() {
            if seat == v.seat {
                continue;
            }
            let q = &mut self.history_window[seat];
            if self.config.window_hands > 0 && q.len() >= self.config.window_hands {
                q.pop_front();
            }
            q.push_back(entry);
        }
    }

    fn postflop_equity(&mut self, hole: [Card; 2], board: &[Card], live_opponents: usize) -> f64 {
        let opps = live_opponents.clamp(1, 5);
        let mut key = [u8::from(hole[0]), u8::from(hole[1])];
        key.sort_unstable();
        if let Some((cached_hole, len, cached_opps, val)) = self.equity_cache
            && cached_hole == key
            && len == board.len()
            && cached_opps == opps
        {
            return val;
        }
        let samples = self.config.equity_samples.max(1);
        let val = equity_against(hole, board, opps, samples);
        self.equity_cache = Some((key, board.len(), opps, val));
        val
    }

    fn choose(&mut self, v: &PlayerView) -> Result<Action, String> {
        let legal = v.legal.as_ref().ok_or("not acting")?;
        if v.seat >= v.players.len() {
            return Err("invalid seat".into());
        }
        let action = if v.street == Street::Preflop || v.board.len() < 3 {
            self.choose_preflop(v, legal)
        } else {
            self.choose_postflop(v, legal)?
        };
        if legal.accepts(action) {
            Ok(action)
        } else {
            Ok(legal.fallback())
        }
    }

    fn choose_preflop(&self, v: &PlayerView, legal: &LegalActions) -> Action {
        let n = v.players.len().max(2);
        let bb = infer_big_blind(v);
        let own = &v.players[v.seat];
        let to_call = legal.call.unwrap_or(0);
        let pos = seat_position(n, v.seat, v.button);
        let strength = preflop_strength(v.hole);
        let tightness = i16::from(self.config.preflop_tightness);

        let live_opps: Vec<usize> = v
            .players
            .iter()
            .filter(|p| !p.folded && p.seat != v.seat)
            .map(|p| p.seat)
            .collect();
        let max_opp_total = live_opps
            .iter()
            .map(|&s| v.players[s].stack + v.players[s].street_committed)
            .max()
            .unwrap_or(own.stack + own.street_committed);
        let effective = (own.stack + own.street_committed).min(max_opp_total);
        let effective_bb = effective as f64 / bb as f64;

        let mut raises = 0usize;
        let mut limpers = 0usize;
        let mut last_raiser: Option<usize> = None;
        let mut hero_raised = false;
        for e in &v.history {
            match e {
                Event::Board { .. } => break,
                Event::Act { seat, action } => match action {
                    Action::RaiseTo(_) => {
                        raises += 1;
                        last_raiser = Some(*seat);
                        if *seat == v.seat {
                            hero_raised = true;
                        }
                    }
                    Action::Call if raises == 0 => {
                        limpers += 1;
                    }
                    _ => {}
                },
                _ => {}
            }
        }

        let roll_mix = spot_roll(self.config.seed, self.hand_index, v, 0x101);
        let roll_bluff = spot_roll(self.config.seed, self.hand_index, v, 0x102);
        let suited = v.hole[0].suit() == v.hole[1].suit();
        let hi = v.hole[0].rank().max(v.hole[1].rank());
        let lo = v.hole[0].rank().min(v.hole[1].rank());
        let is_pair = hi == lo;
        let blocker_bluff_hand =
            (hi == 14 && suited && lo <= 5) || (suited && hi >= 10 && hi - lo <= 2);

        // Short-stack push/fold discipline (<= 16 BB effective).
        if effective_bb <= 16.0 {
            let push_thresh = match raises {
                0 => match pos {
                    Position6Max::Utg => 66,
                    Position6Max::Hijack => 60,
                    Position6Max::Cutoff => 52,
                    Position6Max::Button | Position6Max::SmallBlind => 44,
                    Position6Max::BigBlind => 58,
                },
                1 => 70,
                _ => 84,
            } + tightness;
            if strength >= push_thresh {
                let jam = own.street_committed + own.stack;
                return raise_or_jam(legal, jam, true, passive(legal));
            }
            if legal.check {
                return Action::Check;
            }
            if to_call <= bb && strength >= 44 + tightness {
                return Action::Call;
            }
            return Action::Fold;
        }

        // Case 1: Unraised pot (RFI or isolation over limpers).
        if raises == 0 {
            let base_open = match pos {
                Position6Max::Utg => 68,
                Position6Max::Hijack => 61,
                Position6Max::Cutoff => 51,
                Position6Max::Button => 40,
                Position6Max::SmallBlind => 43,
                Position6Max::BigBlind => 64, // check option unless isolating strong/polarized
            };
            // Steal adjustment from blinds' observed fold-to-steal & VPIP.
            let steal_spot = matches!(
                pos,
                Position6Max::Cutoff | Position6Max::Button | Position6Max::SmallBlind
            ) && limpers == 0;
            let steal_adj = if steal_spot && !live_opps.is_empty() {
                let avg_fold: f64 = live_opps
                    .iter()
                    .map(|&s| self.seat_summary(s).fold_to_steal)
                    .sum::<f64>()
                    / live_opps.len() as f64;
                ((PRIOR_FOLD_STEAL - avg_fold) * 26.0).round() as i16
            } else {
                0
            };
            let iso_adj = (limpers.min(3) as i16) * 4;
            let open_thresh = base_open + tightness + steal_adj + iso_adj;

            // Borderline hands within 4 points mix deterministically (~45%) to stay unexploitable.
            let should_open = strength >= open_thresh
                || (strength >= open_thresh - 4 && roll_mix < 0.45 && limpers == 0);

            if should_open {
                let mult_half_bb = match pos {
                    Position6Max::SmallBlind => 6, // 3.0 BB
                    _ => 5,                        // 2.5 BB
                } + (limpers as u64) * 2;
                let target = ((mult_half_bb * bb).div_ceil(2)).max(bb * 2);
                return raise_or_jam(legal, target, false, passive(legal));
            }
            // Polarized BB iso-bluff occasionally vs passive limper(s).
            if legal.check {
                if blocker_bluff_hand && limpers == 1 && roll_bluff < 0.18 * self.config.bluff_scale
                {
                    return raise_or_jam(legal, bb * 4, false, Action::Check);
                }
                return Action::Check;
            }
            // SB limp with high-implied-odds small pair / suited connector in multiway limped pot.
            if limpers >= 1 && to_call <= bb && (is_pair || (suited && hi - lo <= 2)) {
                return Action::Call;
            }
            return Action::Fold;
        }

        // Case 2: Facing a single open-raise (2-bet pot).
        if raises == 1 {
            let raiser_summary = last_raiser.map(|s| self.seat_summary(s));
            let raiser_pos = last_raiser
                .map(|s| seat_position(n, s, v.button))
                .unwrap_or(Position6Max::Utg);
            let pos_tightness = match raiser_pos {
                Position6Max::Utg => 6,
                Position6Max::Hijack => 3,
                Position6Max::Cutoff => 0,
                Position6Max::Button | Position6Max::SmallBlind => -4,
                Position6Max::BigBlind => 2,
            };
            let pfr_adj = raiser_summary.map_or(0, |s| {
                ((PRIOR_PFR - s.pfr) * 30.0).round().clamp(-7.0, 8.0) as i16
            });
            let raiser_fold_pf =
                raiser_summary.map_or(PRIOR_FOLD_POSTFLOP, |s| s.fold_to_postflop_bet);

            let value_3bet_thresh = 82 + pos_tightness + pfr_adj + tightness;
            let in_pos = matches!(pos, Position6Max::Button | Position6Max::Cutoff)
                && !matches!(raiser_pos, Position6Max::Button);

            // Value 3-bet (strong linear/merged hands; slightly wider vs sticky stations).
            let merged_bonus = if raiser_fold_pf < 0.28 { -4 } else { 0 };
            let can_bluff_3bet = raiser_fold_pf >= 0.30 && live_opps.len() <= 2;
            let bluff_3bet_prob = (0.28
                * self.config.bluff_scale
                * (raiser_fold_pf / PRIOR_FOLD_POSTFLOP).clamp(0.4, 1.8))
            .clamp(0.0, 0.55);

            let wager = own.street_committed + to_call;
            let three_bet_target = if in_pos {
                wager * 3
            } else {
                (wager * 7).div_ceil(2) + bb
            };

            if strength >= value_3bet_thresh + merged_bonus
                || (can_bluff_3bet
                    && blocker_bluff_hand
                    && strength >= 56 + pos_tightness
                    && roll_bluff < bluff_3bet_prob)
            {
                return raise_or_jam(legal, three_bet_target, true, Action::Call);
            }

            if legal.check {
                return Action::Check;
            }

            // Cold-call / BB defense thresholds: BB gets superior pot odds and closes action;
            // SB avoids flatting wide OOP; IP calls playable suited hands & set-mining pairs.
            let price_ratio = to_call as f64 / bb as f64;
            let size_penalty = ((price_ratio - 2.5).max(0.0) * 4.0).round() as i16;
            let base_call = match pos {
                Position6Max::BigBlind => 47,
                Position6Max::Button => 58,
                Position6Max::Cutoff => 62,
                Position6Max::SmallBlind => 68,
                Position6Max::Hijack | Position6Max::Utg => 66,
            };
            let call_thresh = base_call + pos_tightness + pfr_adj + size_penalty + tightness;
            let set_mine = is_pair && to_call * 11 <= effective;
            let suited_playability = suited && hi - lo <= 2 && lo >= 6 && to_call * 14 <= effective;

            if (strength >= call_thresh && to_call * 4 <= effective)
                || set_mine
                || (in_pos && suited_playability)
                || (pos == Position6Max::BigBlind && suited_playability && price_ratio <= 3.5)
            {
                return Action::Call;
            }
            return Action::Fold;
        }

        // Case 3: Facing a 3-bet or 4-bet+.
        let raiser_3bet = last_raiser.map_or(PRIOR_3BET, |s| self.seat_summary(s).three_bet);
        let loose_3bettor_adj = ((PRIOR_3BET - raiser_3bet) * 45.0).round().clamp(-6.0, 6.0) as i16;
        let wager = own.street_committed + to_call;

        if raises == 2 {
            let cold = !hero_raised;
            let four_bet_val = (if cold { 94 } else { 90 }) + loose_3bettor_adj + tightness;
            let four_bet_bluff = !cold
                && effective_bb >= 55.0
                && hi == 14
                && suited
                && lo <= 5
                && raiser_3bet > 0.06
                && roll_bluff < 0.20 * self.config.bluff_scale;
            if strength >= four_bet_val || four_bet_bluff {
                let target = (wager * 23).div_ceil(10);
                return raise_or_jam(legal, target, true, Action::Call);
            }
            let defend_thresh = (if cold { 86 } else { 75 }) + loose_3bettor_adj + tightness;
            let set_mine_3bet = !cold && is_pair && strength >= 65 && to_call * 9 <= effective;
            let pot_odds_call = !cold && to_call * 4 <= v.pot && strength >= 48 + tightness;
            if !legal.check
                && ((strength >= defend_thresh && to_call * 3 <= effective)
                    || set_mine_3bet
                    || pot_odds_call)
            {
                return Action::Call;
            }
            return if legal.check {
                Action::Check
            } else {
                Action::Fold
            };
        }

        // Facing 4-bet+: continue only with premium value (QQ+/AKs, or AA/KK jam).
        if strength >= 96 + tightness {
            let jam = own.street_committed + own.stack;
            return raise_or_jam(legal, jam, true, Action::Call);
        }
        if !legal.check
            && strength >= 91 + loose_3bettor_adj + tightness
            && to_call * 2 <= effective
        {
            return Action::Call;
        }
        if legal.check {
            Action::Check
        } else {
            Action::Fold
        }
    }

    fn choose_postflop(&mut self, v: &PlayerView, legal: &LegalActions) -> Result<Action, String> {
        let own = &v.players[v.seat];
        let to_call = legal.call.unwrap_or(0);
        let bb = infer_big_blind(v);

        let live_opps: Vec<usize> = v
            .players
            .iter()
            .filter(|p| !p.folded && p.seat != v.seat)
            .map(|p| p.seat)
            .collect();
        let opp_count = live_opps.len().max(1);
        let in_pos = is_in_position_postflop(v);

        let max_opp_rem = live_opps
            .iter()
            .map(|&s| v.players[s].stack + v.players[s].street_committed)
            .max()
            .unwrap_or(own.stack + own.street_committed);
        let effective = (own.stack + own.street_committed).min(max_opp_rem);
        let spr = effective as f64 / v.pot.max(1) as f64;

        let equity = self.postflop_equity(v.hole, &v.board, opp_count);
        let texture = analyze_board(&v.board);
        let hand = analyze_hand(v.hole, &v.board, &texture)?;

        // Street & preflop action context from public `v.history`.
        let mut preflop_aggressor: Option<usize> = None;
        let mut street_start = 0usize;
        for (idx, e) in v.history.iter().enumerate() {
            match e {
                Event::Board { .. } => street_start = idx + 1,
                Event::Act {
                    seat,
                    action: Action::RaiseTo(_),
                } if street_start == 0 => {
                    preflop_aggressor = Some(*seat);
                }
                _ => {}
            }
        }
        let is_pfa = preflop_aggressor == Some(v.seat);
        let mut raises_this_street = 0usize;
        let mut last_bettor: Option<usize> = None;
        let mut hero_checked_this_street = false;
        for e in &v.history[street_start..] {
            if let Event::Act { seat, action } = e {
                match action {
                    Action::RaiseTo(_) => {
                        raises_this_street += 1;
                        last_bettor = Some(*seat);
                    }
                    Action::Check if *seat == v.seat => {
                        hero_checked_this_street = true;
                    }
                    _ => {}
                }
            }
        }

        let roll_primary = spot_roll(self.config.seed, self.hand_index, v, 0x201);
        let roll_trap = spot_roll(self.config.seed, self.hand_index, v, 0x202);

        // Aggregate live opponents' fold rates and aggression from `PlayerView` observations.
        let joint_fold_prob = if live_opps.is_empty() {
            PRIOR_FOLD_POSTFLOP
        } else {
            live_opps
                .iter()
                .map(|&s| {
                    let sum = self.seat_summary(s);
                    if v.street == Street::River {
                        sum.fold_to_river_bet
                    } else {
                        sum.fold_to_postflop_bet
                    }
                })
                .product::<f64>()
        };
        let max_opp_aggr = live_opps
            .iter()
            .map(|&s| {
                let sum = self.seat_summary(s);
                if v.street == Street::River {
                    sum.river_aggression
                } else {
                    sum.postflop_aggression
                }
            })
            .fold(PRIOR_POSTFLOP_AGGR, f64::max);
        let min_opp_fold = live_opps
            .iter()
            .map(|&s| {
                let sum = self.seat_summary(s);
                if v.street == Street::River {
                    sum.fold_to_river_bet
                } else {
                    sum.fold_to_postflop_bet
                }
            })
            .fold(1.0f64, f64::min);

        let strong_draw = hand.flush_draw || hand.straight_outs >= 2;
        let combo_draw = (hand.flush_draw && hand.straight_outs >= 1)
            || (hand.nut_flush_draw && hand.overcards >= 1);

        // Branch A: Checked to us (`to_call == 0`).
        if to_call == 0 {
            let station_present = min_opp_fold < 0.26;
            let overfolder_spot = opp_count == 1 && joint_fold_prob > 0.56;

            // Choose texture-, street-, and opponent-aware bet sizing (fraction of pot).
            let mut bet_frac: f64 = match v.street {
                Street::Flop => {
                    if texture.paired && texture.wetness < 0.30 {
                        0.33 // crisp 1/3-pot range c-bet on dry paired flops
                    } else if texture.wetness < 0.30 {
                        0.38 // small range/c-bet on dry static flops
                    } else if texture.wetness < 0.55 {
                        0.60
                    } else {
                        0.75 // larger polarized c-bet on wet dynamic flops
                    }
                }
                Street::Turn => {
                    if texture.wetness < 0.35 {
                        0.62
                    } else {
                        0.78
                    }
                }
                Street::River => {
                    if hand.category >= 3 && station_present {
                        1.20 // overbet value against calling stations
                    } else if overfolder_spot && equity < 0.45 {
                        0.58 // risk-efficient river bluff size vs overfolders
                    } else {
                        0.75
                    }
                }
                _ => 0.66,
            };
            if station_present && equity >= 0.56 {
                bet_frac = bet_frac.max(0.90);
            }

            let target_bet = |frac: f64| -> Chips {
                let raw = (v.pot.max(bb) as f64 * frac).round().max(bb as f64) as Chips;
                let total = own.street_committed + raw;
                // Commit whole stack cleanly when SPR is shallow and leaving crumbs behind.
                if own.stack > raw && own.stack <= raw * 3 / 2 && equity >= 0.68 {
                    own.street_committed + own.stack
                } else {
                    total
                }
            };

            // Value threshold adapts to street, multiway count, and calling-station presence.
            let base_val = match v.street {
                Street::Flop => {
                    if is_pfa && opp_count == 1 && texture.wetness < 0.30 {
                        0.54
                    } else {
                        0.60
                    }
                }
                Street::Turn => 0.62,
                Street::River => 0.64,
                _ => 0.62,
            };
            let opp_adj = if station_present {
                -0.07 // thinner value vs stations
            } else if overfolder_spot && v.street == Street::River {
                0.04 // against river overfolders who only call two-pair+, check medium pairs!
            } else {
                0.0
            };
            let multiway_adj = (opp_count.saturating_sub(1) as f64) * 0.03;
            let value_thresh = (base_val + opp_adj + multiway_adj).clamp(0.48, 0.82);

            // OOP Check-Raise Trap: against aggressive opponents behind us (or when OOP to the PFA),
            // check monsters and strong made hands some fraction of the time to induce bets!
            if !in_pos && !station_present && v.street != Street::River {
                let pfa_acts_behind =
                    preflop_aggressor.is_some_and(|pfa| pfa != v.seat && live_opps.contains(&pfa));
                if !is_pfa && pfa_acts_behind && equity < 0.72 && !combo_draw {
                    // Respect PFA's range advantage: check to the raiser instead of donk-betting.
                    return Ok(Action::Check);
                }
                if equity >= 0.83 && (max_opp_aggr > 0.26 || pfa_acts_behind) {
                    let trap_prob = ((max_opp_aggr - 0.15) * 0.85).clamp(0.20, 0.55);
                    if roll_trap < trap_prob {
                        return Ok(Action::Check);
                    }
                }
            }

            // Value bet!
            if equity >= value_thresh && (hand.real_pair_or_better || equity >= 0.68) {
                return Ok(raise_or_jam(
                    legal,
                    target_bet(bet_frac),
                    true,
                    Action::Check,
                ));
            }

            // Showdown-value pot-control zone: medium made hands check rather than turning into bluffs!
            let showdown_floor = if v.street == Street::River {
                0.38
            } else {
                0.44
            };
            if hand.real_pair_or_better && equity >= showdown_floor && !strong_draw {
                return Ok(Action::Check);
            }

            // Balanced + Adaptive Bluff / C-Bet / Semi-Bluff logic:
            // Pot-odds indifference ratio `alpha = b / (1 + b)`, scaled by `bluff_scale` and
            // smoothly modulated by `joint_fold_prob` vs break-even fold equity `b / (1 + b)`!
            let alpha = bet_frac / (1.0 + bet_frac);
            let fold_edge = joint_fold_prob - alpha; // > 0 means pure bluffs print immediate EV!

            let bluff_prob = if station_present && v.street == Street::River {
                0.0
            } else if v.street == Street::River {
                // Polarized river bluffs: prefer nut blockers & missed draws, never pure air multiway.
                let base_river = if opp_count > 1 && !overfolder_spot {
                    0.06
                } else if hand.nut_blocker {
                    alpha * 1.15
                } else {
                    alpha * 0.65
                };
                let adapted = if fold_edge > 0.12 {
                    base_river + fold_edge * 1.6
                } else if fold_edge < -0.08 {
                    (base_river + fold_edge * 1.8).max(0.0)
                } else {
                    base_river
                };
                (adapted * self.config.bluff_scale).clamp(0.0, 0.85)
            } else {
                // Flop & Turn c-bets and semi-bluffs:
                let draw_boost = if combo_draw {
                    0.55
                } else if hand.nut_flush_draw || hand.straight_outs >= 2 {
                    0.38
                } else if hand.flush_draw || hand.straight_outs == 1 {
                    0.22
                } else if is_pfa
                    && v.street == Street::Flop
                    && texture.wetness < 0.30
                    && opp_count == 1
                {
                    // High-frequency dry-board range c-bet (especially with overcards/high board)
                    if texture.high_rank >= 12 || hand.overcards >= 1 {
                        0.42
                    } else {
                        0.28
                    }
                } else if is_pfa && opp_count == 1 && in_pos {
                    0.16
                } else {
                    0.04
                };
                let adapt_mult = if station_present {
                    if combo_draw || hand.nut_flush_draw {
                        0.65 // still semi-bluff high-equity draws for value/equity
                    } else {
                        0.05 // stop air c-betting into calling stations
                    }
                } else {
                    (joint_fold_prob / PRIOR_FOLD_POSTFLOP).clamp(0.35, 1.75)
                };
                (draw_boost * adapt_mult * self.config.bluff_scale).clamp(0.0, 0.85)
            };

            if roll_primary < bluff_prob {
                return Ok(raise_or_jam(
                    legal,
                    target_bet(bet_frac),
                    false,
                    Action::Check,
                ));
            }
            return Ok(Action::Check);
        }

        // Branch B: Facing a bet or raise (`to_call > 0`).
        let pot_before_bet = v.pot.saturating_sub(to_call).max(1);
        let bet_to_pot = to_call as f64 / pot_before_bet as f64;
        let pot_odds = to_call as f64 / (v.pot + to_call).max(1) as f64;

        let bettor_summary = last_bettor.map(|s| self.seat_summary(s));
        let bettor_aggr = bettor_summary.map_or(PRIOR_POSTFLOP_AGGR, |s| {
            if v.street == Street::River {
                s.river_aggression
            } else {
                s.postflop_aggression
            }
        });
        let bettor_fold = bettor_summary.map_or(PRIOR_FOLD_POSTFLOP, |s| {
            if v.street == Street::River {
                s.fold_to_river_bet
            } else {
                s.fold_to_postflop_bet
            }
        });

        // Adaptive equity discount & call margin:
        // - Passive bettors (`bettor_aggr` low) or multi-raise streets have narrow, strong ranges -> larger discount.
        // - Hyper-aggressive bettors (`bettor_aggr` high) bluff/value-bet wide -> smaller discount & wider bluff-catching!
        let base_discount = 0.10
            + 0.04 * (raises_this_street.saturating_sub(1) as f64)
            + (bet_to_pot - 0.65).clamp(0.0, 0.8) * 0.04;
        let aggr_shift = ((PRIOR_POSTFLOP_AGGR - bettor_aggr) * 0.36).clamp(-0.09, 0.10);
        let discount = (base_discount + aggr_shift).clamp(0.01, 0.26);
        let adjusted = equity - discount;

        let call_margin = (0.04 + ((PRIOR_POSTFLOP_AGGR - bettor_aggr) * 0.15)).clamp(-0.01, 0.09);

        // Implied-odds bonus for live draws on flop and turn when stacks remain behind.
        let deep_factor = ((effective.saturating_sub(to_call)) as f64
            / (v.pot + to_call).max(1) as f64)
            .clamp(0.0, 2.5)
            / 2.5;
        let draw_bonus = match v.street {
            Street::Flop => {
                let raw = if combo_draw {
                    0.12
                } else if hand.nut_flush_draw {
                    0.08
                } else if hand.flush_draw || hand.straight_outs >= 2 {
                    0.06
                } else if hand.straight_outs == 1 {
                    0.025
                } else {
                    0.0
                };
                raw * (0.4 + 0.6 * deep_factor)
            }
            Street::Turn => {
                let raw = if combo_draw {
                    0.06
                } else if hand.flush_draw || hand.straight_outs >= 2 {
                    0.035
                } else {
                    0.0
                };
                raw * (0.4 + 0.6 * deep_factor)
            }
            _ => 0.0,
        };

        // Check-Raise & Raise logic (value + board-texture semi-bluffs):
        let can_raise = legal.min_raise_to.is_some() || legal.short_all_in_to.is_some();
        if can_raise {
            let raise_frac = if texture.wetness >= 0.40 { 0.80 } else { 0.68 };
            let raise_size = ((v.pot + to_call) as f64 * raise_frac)
                .round()
                .max(bb as f64) as Chips;
            let mut raise_target = own.street_committed + to_call + raise_size;
            if spr <= 2.2 && adjusted >= 0.72 {
                raise_target = own.street_committed + own.stack;
            }

            // Lower value raise threshold slightly when check-raising wet boards to deny equity!
            let value_raise_thresh = if hero_checked_this_street && texture.wetness >= 0.35 {
                0.73
            } else if v.street == Street::River {
                0.81
            } else {
                0.77
            };

            if adjusted >= value_raise_thresh && hand.category >= 1 {
                return Ok(raise_or_jam(legal, raise_target, true, Action::Call));
            }

            // Semi-bluff check-raise / raise on Flop & Turn with strong draws when fold equity exists!
            if v.street != Street::River
                && raises_this_street == 1
                && opp_count <= 2
                && spr >= 2.0
                && bettor_fold >= 0.28
                && (combo_draw || hand.nut_flush_draw || (strong_draw && hero_checked_this_street))
            {
                let base_xr = if combo_draw {
                    0.48
                } else if hero_checked_this_street {
                    0.34
                } else {
                    0.22
                };
                let fold_mult = (bettor_fold / PRIOR_FOLD_POSTFLOP).clamp(0.5, 1.6);
                let xr_prob = (base_xr * fold_mult * self.config.bluff_scale).clamp(0.0, 0.65);
                if roll_primary < xr_prob {
                    return Ok(raise_or_jam(legal, raise_target, false, Action::Call));
                }
            }

            // Polarized river bluff-raise with nut blocker against frequent river folders.
            if v.street == Street::River
                && raises_this_street == 1
                && opp_count == 1
                && hand.nut_blocker
                && !hand.real_pair_or_better
                && bettor_fold > 0.56
                && bet_to_pot <= 0.75
            {
                let bluff_raise_prob =
                    ((bettor_fold - 0.50) * 0.75 * self.config.bluff_scale).clamp(0.0, 0.28);
                if roll_primary < bluff_raise_prob {
                    return Ok(raise_or_jam(legal, raise_target, false, Action::Call));
                }
            }
        }

        if adjusted + draw_bonus >= pot_odds + call_margin {
            Ok(Action::Call)
        } else if legal.check {
            Ok(Action::Check)
        } else {
            Ok(Action::Fold)
        }
    }
}
impl Agent for AdaptiveBot {
    fn decide(&mut self, v: &PlayerView) -> Result<Action, String> {
        self.choose(v)
    }
    fn start_hand(&mut self, number: usize) -> Result<(), String> {
        self.hand_index = number.saturating_sub(1);
        self.equity_cache = None;
        Ok(())
    }
    fn finish_hand(&mut self, v: &PlayerView) -> Result<(), String> {
        self.observe_hand(v);
        self.hands_seen += 1;
        self.hand_index = self.hands_seen;
        self.equity_cache = None;
        Ok(())
    }
}

/// Non-exploitative 6-max GTO-proxy opponent: uses [`AdaptiveBot`]'s position-aware preflop charts,
/// board-texture c-betting/check-raising, and deterministic mixed frequencies with adaptation
/// locked to `0.0`.
#[derive(Clone, Debug)]
pub struct GtoProxyBot(AdaptiveBot);
impl Default for GtoProxyBot {
    fn default() -> Self {
        Self::new(0)
    }
}
impl GtoProxyBot {
    pub const DESCRIPTION: &'static str = "Balanced 6-max GTO-proxy player. Uses position-aware preflop open, 3-bet, and defense ranges, board-texture-aware c-betting and check-raising, and pot-odds-balanced bluff/value frequencies without drifting into exploitable counter-adjustments.";

    pub fn new(seed: u64) -> Self {
        Self(AdaptiveBot::gto_proxy(seed))
    }
    pub fn with_config(mut config: AdaptiveConfig) -> Self {
        config.adaptation_strength = 0.0;
        Self(AdaptiveBot::new(config))
    }
    pub fn config(&self) -> &AdaptiveConfig {
        self.0.config()
    }
    pub fn set_hand_index(&mut self, hand_index: usize) {
        self.0.set_hand_index(hand_index);
    }
    pub fn describe() -> &'static str {
        Self::DESCRIPTION
    }
}
impl Agent for GtoProxyBot {
    fn decide(&mut self, v: &PlayerView) -> Result<Action, String> {
        self.0.decide(v)
    }
    fn start_hand(&mut self, number: usize) -> Result<(), String> {
        self.0.start_hand(number)
    }
    fn finish_hand(&mut self, v: &PlayerView) -> Result<(), String> {
        self.0.finish_hand(v)
    }
    fn stop_reason(&self) -> Option<&str> {
        self.0.stop_reason()
    }
}

/// Serializable opponent profile covering classic [`Style`]s, varied [`SeatBot`]s, and the stronger
/// [`AdaptiveBot`] / [`GtoProxyBot`] archetypes for catalog and CLI lineup wiring.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "config", rename_all = "snake_case")]
pub enum Archetype {
    Style(Style),
    Seat(SeatBot),
    AdaptiveBot(AdaptiveConfig),
    GtoProxy { seed: u64 },
}
impl From<Style> for Archetype {
    fn from(style: Style) -> Self {
        Self::Style(style)
    }
}
impl From<SeatBot> for Archetype {
    fn from(seat: SeatBot) -> Self {
        Self::Seat(seat)
    }
}
impl Archetype {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Style(s) | Self::Seat(SeatBot { style: s, .. }) => s.policy().name(),
            Self::AdaptiveBot(cfg) if cfg.adaptation_strength <= 0.0 => "gto_proxy",
            Self::AdaptiveBot(_) => "adaptive_bot",
            Self::GtoProxy { .. } => "gto_proxy",
        }
    }
    pub fn describe(&self) -> &'static str {
        match self {
            Self::Style(s) | Self::Seat(SeatBot { style: s, .. }) => s.describe(),
            Self::AdaptiveBot(cfg) => cfg.describe(),
            Self::GtoProxy { .. } => GtoProxyBot::DESCRIPTION,
        }
    }
    pub fn with_seed(self, seed: u64) -> Self {
        match self {
            Self::AdaptiveBot(mut cfg) => {
                cfg.seed = seed;
                Self::AdaptiveBot(cfg)
            }
            Self::GtoProxy { .. } => Self::GtoProxy { seed },
            other => other,
        }
    }
    fn with_seed_if_unset(self, fallback_seed: u64) -> Self {
        match self {
            Self::AdaptiveBot(mut cfg) if cfg.seed == 0 => {
                cfg.seed = fallback_seed;
                Self::AdaptiveBot(cfg)
            }
            Self::GtoProxy { seed: 0 } => Self::GtoProxy {
                seed: fallback_seed,
            },
            other => other,
        }
    }
    pub fn agent(&self) -> Box<dyn Agent> {
        match self {
            Self::Style(s) => s.agent(),
            Self::Seat(b) => b.agent(),
            Self::AdaptiveBot(cfg) => Box::new(AdaptiveBot::new(*cfg)),
            Self::GtoProxy { seed } => Box::new(GtoProxyBot::new(*seed)),
        }
    }
    pub fn validate(&self) -> Result<(), String> {
        match self {
            Self::Seat(b) if !(0.0..=0.5).contains(&b.mixing) => {
                Err("seat_bot.mixing must be between 0 and 0.5".into())
            }
            Self::AdaptiveBot(cfg) => cfg.validate(),
            _ => Ok(()),
        }
    }
    /// Parses a CLI archetype name (`tight`, `loose`, `aggressive`, `station`, `overfolder`,
    /// `solid`, `adaptive`, `adaptive_bot`, or `gto_proxy`), seeding parameterized bots with `seed`.
    pub fn parse_cli(name: &str, seed: u64) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "tight" => Ok(Self::Style(Style::Tight)),
            "loose" => Ok(Self::Style(Style::Loose)),
            "aggressive" => Ok(Self::Style(Style::Aggressive)),
            "station" => Ok(Self::Style(Style::Station)),
            "overfolder" => Ok(Self::Style(Style::Overfolder)),
            "solid" => Ok(Self::Style(Style::Solid)),
            "adaptive" => Ok(Self::Style(Style::Adaptive)),
            "adaptive_bot" => Ok(Self::AdaptiveBot(AdaptiveConfig::seeded(seed))),
            "gto_proxy" => Ok(Self::GtoProxy { seed }),
            other => Err(format!("unknown opponent archetype '{other}'")),
        }
    }
}

/// Serializable specification for a [`SwitchingBot`] seat in experiment manifests or CLI configs.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SwitchingSpec {
    pub first: Archetype,
    pub second: Archetype,
    #[serde(default)]
    pub config: SwitchConfig,
}
impl SwitchingSpec {
    pub fn new(
        first: impl Into<Archetype>,
        second: impl Into<Archetype>,
        config: SwitchConfig,
    ) -> Self {
        Self {
            first: first.into(),
            second: second.into(),
            config,
        }
    }
    pub fn abrupt(
        first: impl Into<Archetype>,
        second: impl Into<Archetype>,
        switch_hand: usize,
        seed: u64,
    ) -> Self {
        Self::new(first, second, SwitchConfig::abrupt(switch_hand, seed))
    }
    pub fn gradual(
        first: impl Into<Archetype>,
        second: impl Into<Archetype>,
        switch_hand: usize,
        transition_hands: usize,
        seed: u64,
    ) -> Self {
        Self::new(
            first,
            second,
            SwitchConfig::gradual(switch_hand, transition_hands, seed),
        )
    }
    pub fn station_to_overfolder(switch_hand: usize, seed: u64) -> Self {
        Self::abrupt(Style::Station, Style::Overfolder, switch_hand, seed)
    }
    pub fn overfolder_to_station(switch_hand: usize, seed: u64) -> Self {
        Self::abrupt(Style::Overfolder, Style::Station, switch_hand, seed)
    }
    pub fn tight_to_aggressive(switch_hand: usize, seed: u64) -> Self {
        Self::abrupt(Style::Tight, Style::Aggressive, switch_hand, seed)
    }
    pub fn aggressive_to_tight(switch_hand: usize, seed: u64) -> Self {
        Self::abrupt(Style::Aggressive, Style::Tight, switch_hand, seed)
    }
    /// Short catalog-friendly label, e.g. `"station->overfolder@40"` or `"tight->aggressive@40+20"`.
    pub fn label(&self) -> String {
        if self.config.transition_hands == 0 {
            format!(
                "{}->{}@{}",
                self.first.name(),
                self.second.name(),
                self.config.switch_hand
            )
        } else {
            format!(
                "{}->{}@{}+{}",
                self.first.name(),
                self.second.name(),
                self.config.switch_hand,
                self.config.transition_hands
            )
        }
    }
    pub fn describe(&self) -> String {
        if self.first == self.second {
            return format!(
                "Plays {} throughout the session ({})",
                self.first.name(),
                self.first.describe()
            );
        }
        if self.config.transition_hands == 0 {
            format!(
                "Plays {} for hands 1..={} ({}) and switches on hand {} to {} ({})",
                self.first.name(),
                self.config.switch_hand,
                self.first.describe(),
                self.config.switch_hand + 1,
                self.second.name(),
                self.second.describe()
            )
        } else {
            format!(
                "Plays {} for hands 1..={} ({}), then ramps linearly over {} hands to {} ({})",
                self.first.name(),
                self.config.switch_hand,
                self.first.describe(),
                self.config.transition_hands,
                self.second.name(),
                self.second.describe()
            )
        }
    }
    /// Resolves fallback seeds on `first` and `second` identically for live play and offline grading.
    pub fn resolved_archetypes(&self) -> (Archetype, Archetype) {
        (
            self.first
                .with_seed_if_unset(self.config.seed ^ 0xa11c_e001),
            self.second
                .with_seed_if_unset(self.config.seed ^ 0xb0b0_e002),
        )
    }
    pub fn build(&self) -> SwitchingBot {
        let (first, second) = self.resolved_archetypes();
        SwitchingBot::from_agents(first.agent(), second.agent(), self.config)
    }
    pub fn agent(&self) -> Box<dyn Agent> {
        Box::new(self.build())
    }
    pub fn validate(&self) -> Result<(), String> {
        self.first.validate()?;
        self.second.validate()?;
        self.config.validate()
    }
}

/// Unified seat specification supporting both static [`Archetype`] seats and mid-session
/// [`SwitchingSpec`] seats, ready for CLI and manifest lineups.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", content = "spec", rename_all = "snake_case")]
pub enum SeatSpec {
    Static(Archetype),
    Switching(SwitchingSpec),
}
impl SeatSpec {
    pub fn label(&self) -> String {
        match self {
            Self::Static(a) => a.name().to_owned(),
            Self::Switching(s) => s.label(),
        }
    }
    pub fn agent(&self) -> Box<dyn Agent> {
        match self {
            Self::Static(a) => a.agent(),
            Self::Switching(s) => s.agent(),
        }
    }
    pub fn validate(&self) -> Result<(), String> {
        match self {
            Self::Static(a) => a.validate(),
            Self::Switching(s) => s.validate(),
        }
    }
    /// Parses a CLI seat assignment (`SEAT:ARCHETYPE` or `SEAT:FIRST->SECOND@HAND[+TRANSITION]`),
    /// salting deterministic bot/switch seeds from `(session_seed, seat)`.
    pub fn parse_cli(text: &str, session_seed: u64) -> Result<(usize, Self), String> {
        let (seat_str, body) = text.split_once(':').ok_or_else(|| {
            format!(
                "invalid seat spec '{text}': expected SEAT:ARCHETYPE or SEAT:FIRST->SECOND@HAND[+TRANSITION]"
            )
        })?;
        let seat: usize = seat_str
            .trim()
            .parse()
            .map_err(|_| format!("invalid seat index in '{text}'"))?;
        let salt = session_seed ^ ((seat as u64) + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        if let Some((pair, schedule)) = body.split_once('@') {
            let (first_str, second_str) = pair.split_once("->").ok_or_else(|| {
                format!("invalid switching spec '{text}': expected FIRST->SECOND@HAND[+TRANSITION]")
            })?;
            let (switch_hand, transition_hands) = match schedule.split_once('+') {
                Some((hand_str, trans_str)) => (
                    hand_str
                        .trim()
                        .parse::<usize>()
                        .map_err(|_| format!("invalid switch hand in '{text}'"))?,
                    trans_str
                        .trim()
                        .parse::<usize>()
                        .map_err(|_| format!("invalid transition hands in '{text}'"))?,
                ),
                None => (
                    schedule
                        .trim()
                        .parse::<usize>()
                        .map_err(|_| format!("invalid switch hand in '{text}'"))?,
                    0,
                ),
            };
            let first = Archetype::parse_cli(first_str, salt ^ 0xa11c_e001)?;
            let second = Archetype::parse_cli(second_str, salt ^ 0xb0b0_e002)?;
            let spec = Self::Switching(SwitchingSpec::gradual(
                first,
                second,
                switch_hand,
                transition_hands,
                salt,
            ));
            spec.validate()?;
            Ok((seat, spec))
        } else {
            let spec = Self::Static(Archetype::parse_cli(body, salt)?);
            spec.validate()?;
            Ok((seat, spec))
        }
    }
}

/// Standard 5-opponent Phase 1 switching field (`station <-> overfolder`, `tight <-> aggressive`,
/// plus a stronger `AdaptiveBot` anchor), deterministically salted per slot from `seed`.
pub fn switching_field(switch_hand: usize, transition_hands: usize, seed: u64) -> [SeatSpec; 5] {
    let salt = |slot: u64| seed ^ slot.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    [
        SeatSpec::Switching(SwitchingSpec::new(
            Style::Station,
            Style::Overfolder,
            SwitchConfig::gradual(switch_hand, transition_hands, salt(1)),
        )),
        SeatSpec::Switching(SwitchingSpec::new(
            Style::Overfolder,
            Style::Station,
            SwitchConfig::gradual(switch_hand, transition_hands, salt(2)),
        )),
        SeatSpec::Switching(SwitchingSpec::new(
            Style::Tight,
            Style::Aggressive,
            SwitchConfig::gradual(switch_hand, transition_hands, salt(3)),
        )),
        SeatSpec::Static(Archetype::AdaptiveBot(AdaptiveConfig::seeded(salt(4)))),
        SeatSpec::Static(Archetype::GtoProxy { seed: salt(5) }),
    ]
}

/// Standard 5-opponent stronger Phase 2 6-max field mixing `AdaptiveBot`, `GtoProxyBot`, and
/// classic exploitable leaks, deterministically salted per slot from `seed`.
pub fn strong_field(seed: u64) -> [SeatSpec; 5] {
    let salt = |slot: u64| seed ^ slot.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    [
        SeatSpec::Static(Archetype::AdaptiveBot(AdaptiveConfig::seeded(salt(1)))),
        SeatSpec::Static(Archetype::GtoProxy { seed: salt(2) }),
        SeatSpec::Static(Archetype::AdaptiveBot(AdaptiveConfig {
            seed: salt(3),
            bluff_scale: 1.25,
            preflop_tightness: -3,
            ..AdaptiveConfig::default()
        })),
        SeatSpec::Static(Archetype::Style(Style::Station)),
        SeatSpec::Static(Archetype::Style(Style::Overfolder)),
    ]
}

fn infer_big_blind(v: &PlayerView) -> Chips {
    v.history
        .iter()
        .filter_map(|e| match e {
            Event::Blind { amount, .. } => Some(*amount),
            _ => None,
        })
        .max()
        .unwrap_or(2)
        .max(1)
}

fn seat_position(seats: usize, seat: usize, button: usize) -> Position6Max {
    let n = seats.max(2);
    let offset = (seat + n - button) % n;
    if n == 2 {
        return if offset == 0 {
            Position6Max::Button
        } else {
            Position6Max::BigBlind
        };
    }
    match (offset, n - offset) {
        (0, _) => Position6Max::Button,
        (1, _) => Position6Max::SmallBlind,
        (2, _) => Position6Max::BigBlind,
        (3, _) if n == 6 => Position6Max::Utg,
        (_, 1) => Position6Max::Cutoff,
        (_, 2) => Position6Max::Hijack,
        _ => Position6Max::Utg,
    }
}

fn is_in_position_postflop(v: &PlayerView) -> bool {
    let n = v.players.len().max(2);
    let order = |seat: usize| match (seat + n - v.button) % n {
        0 => n,
        offset => offset,
    };
    let my_order = order(v.seat);
    v.players
        .iter()
        .filter(|p| !p.folded && p.seat != v.seat)
        .all(|p| order(p.seat) < my_order)
}

/// Calibrated 0..=100 6-max preflop hand strength accounting for pocket pairs, high-card equity,
/// suitedness, connectedness, wheel-suited aces, and offsuit domination.
fn preflop_strength(hole: [Card; 2]) -> i16 {
    let (r1, r2) = (hole[0].rank(), hole[1].rank());
    let hi = r1.max(r2);
    let lo = r1.min(r2);
    if hi == lo {
        return match hi {
            14 => 100,
            13 => 98,
            12 => 95,
            11 => 91,
            10 => 86,
            9 => 80,
            8 => 75,
            7 => 70,
            6 => 65,
            5 => 61,
            4 => 57,
            3 => 54,
            _ => 51,
        };
    }
    let suited = hole[0].suit() == hole[1].suit();
    let hi_pts: i16 = match hi {
        14 => 38,
        13 => 31,
        12 => 26,
        11 => 22,
        10 => 19,
        9 => 15,
        8 => 12,
        7 => 10,
        6 => 8,
        5 => 7,
        _ => 5,
    };
    let mut pts = hi_pts + i16::from(lo) * 2;
    if suited {
        pts += 9;
    }
    if hi >= 10 && lo >= 10 {
        pts += 6;
    }
    if hi == 14 && lo >= 12 {
        pts += 6;
    }
    if hi == 14 && lo == 13 {
        pts += 2;
    }
    if hi == 14 && suited && lo <= 5 {
        pts += 8;
    }
    let gap = hi - lo;
    if lo >= 4 {
        pts += match gap {
            1 if suited => 9,
            1 => 7,
            2 if suited => 5,
            2 => 4,
            3 => 2,
            _ => 0,
        };
    }
    if !suited && lo <= 7 && gap >= 4 {
        pts -= 6;
    }
    pts.clamp(0, 99)
}

fn has_straight_mask(ranks: u16) -> bool {
    let mask = ranks | (((ranks >> 14) & 1) << 1);
    (1..=10).any(|low| ((mask >> low) & 0b11111) == 0b11111)
}

fn analyze_board(board: &[Card]) -> BoardTexture {
    let mut suits = [0u8; 4];
    let mut rank_counts = [0u8; 15];
    let mut mask = 0u16;
    let mut high_rank = 2u8;
    for &c in board {
        suits[c.suit() as usize] += 1;
        rank_counts[c.rank() as usize] += 1;
        mask |= 1u16 << c.rank();
        high_rank = high_rank.max(c.rank());
    }
    let max_suit = suits.into_iter().max().unwrap_or(0);
    let paired = rank_counts.iter().any(|&cnt| cnt >= 2);
    let flush_possible = max_suit >= 3;

    let ext_mask = mask | (((mask >> 14) & 1) << 1);
    let max_in_window = (1..=10)
        .map(|low| ((ext_mask >> low) & 0b11111).count_ones())
        .max()
        .unwrap_or(0);
    let has_adjacent = (1..=13).any(|r| ((ext_mask >> r) & 0b11) == 0b11);

    let mut wetness = 0.0f64;
    wetness += match (board.len(), max_suit) {
        (3, 3..) => 0.45,
        (3, 2) => 0.20,
        (4, 3..) => 0.40,
        (4, 2) => 0.15,
        (_, 4..) => 0.50,
        (_, 3) => 0.30,
        _ => 0.0,
    };
    wetness += match max_in_window {
        4.. => 0.40,
        3 => 0.22,
        2 if has_adjacent => 0.08,
        _ => 0.0,
    };
    if paired {
        wetness -= 0.08;
    }
    BoardTexture {
        wetness: wetness.clamp(0.0, 1.0),
        paired,
        flush_possible,
        high_rank,
    }
}

fn analyze_hand(
    hole: [Card; 2],
    board: &[Card],
    texture: &BoardTexture,
) -> Result<HandProfile, String> {
    let mut all = Vec::with_capacity(board.len() + 2);
    all.extend_from_slice(board);
    all.extend_from_slice(&hole);
    let category = if all.len() >= 5 {
        evaluate(&all)?.0[0]
    } else {
        0
    };

    // Distinguish a genuine hole-card pair from merely playing a pair sitting on the board.
    let mut board_ranks = [0u8; 15];
    let mut board_suits = [0u8; 4];
    let mut board_mask = 0u16;
    for &c in board {
        board_ranks[c.rank() as usize] += 1;
        board_suits[c.suit() as usize] += 1;
        board_mask |= 1u16 << c.rank();
    }
    let pocket_pair = hole[0].rank() == hole[1].rank();
    let pairs_board =
        board_ranks[hole[0].rank() as usize] > 0 || board_ranks[hole[1].rank() as usize] > 0;
    let real_pair_or_better = category >= 2 || (category == 1 && (pocket_pair || pairs_board));

    let mut all_suits = board_suits;
    let mut all_mask = board_mask;
    for c in hole {
        all_suits[c.suit() as usize] += 1;
        all_mask |= 1u16 << c.rank();
    }

    let mut flush_draw = false;
    let mut nut_flush_draw = false;
    if board.len() < 5 {
        for suit in 0..4u8 {
            if all_suits[suit as usize] == 4 && hole.iter().any(|c| c.suit() == suit) {
                flush_draw = true;
                let ace_on_board = board.iter().any(|c| c.suit() == suit && c.rank() == 14);
                let target_nut = if ace_on_board { 13 } else { 14 };
                if hole
                    .iter()
                    .any(|c| c.suit() == suit && c.rank() >= target_nut)
                {
                    nut_flush_draw = true;
                }
            }
        }
    }

    let straight_outs = if board.len() < 5 && !has_straight_mask(all_mask) {
        (2..=14u8)
            .filter(|&r| {
                has_straight_mask(all_mask | (1u16 << r))
                    && !has_straight_mask(board_mask | (1u16 << r))
            })
            .count()
    } else {
        0
    };

    let overcards = hole.iter().filter(|c| c.rank() > texture.high_rank).count();

    let mut nut_blocker = false;
    if board.len() == 5 && category < 5 {
        for suit in 0..4u8 {
            if board_suits[suit as usize] >= 3 {
                let ace_on_board = board.iter().any(|c| c.suit() == suit && c.rank() == 14);
                let top = if ace_on_board { 13 } else { 14 };
                if hole.iter().any(|c| c.suit() == suit && c.rank() >= top) {
                    nut_blocker = true;
                }
            }
        }
        if !nut_blocker && !texture.flush_possible {
            // Blocker to high straight when 3+ connected cards sit on the river.
            nut_blocker = (2..=14u8).any(|r| {
                hole.iter().any(|h| h.rank() == r && r >= 11)
                    && has_straight_mask(board_mask | (1u16 << r))
                    && !has_straight_mask(board_mask)
            });
        }
    }

    Ok(HandProfile {
        category,
        real_pair_or_better,
        flush_draw,
        nut_flush_draw,
        straight_outs,
        overcards,
        nut_blocker,
    })
}

/// Legal full raise nearest to `target`, falling back to a short all-in when `allow_short_jam` is
/// set, or `fallback` when raising is unavailable.
fn raise_or_jam(
    legal: &LegalActions,
    target: Chips,
    allow_short_jam: bool,
    fallback: Action,
) -> Action {
    if let (Some(min), Some(max)) = (legal.min_raise_to, legal.max_raise_to) {
        Action::RaiseTo(target.clamp(min, max))
    } else if allow_short_jam && let Some(all_in) = legal.short_all_in_to {
        Action::RaiseTo(all_in)
    } else {
        fallback
    }
}

/// Pure, deal-order-invariant uniform `[0.0, 1.0)` roll derived from `(seed, hand_index, view, channel)`.
fn spot_roll(seed: u64, hand_index: usize, v: &PlayerView, channel: u64) -> f64 {
    let mut hole = v.hole;
    hole.sort_by_key(|c| u8::from(*c));
    let mut h = seed
        ^ (hand_index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ channel.wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ (v.seat as u64).wrapping_mul(0x94d0_49bb_1331_11eb)
        ^ (v.button as u64).wrapping_mul(0x517c_c1b7_2722_0a95)
        ^ (v.history.len() as u64).wrapping_mul(0x100_0000_01b3);
    for c in hole.iter().chain(&v.board) {
        h = h
            .wrapping_mul(0x100_0000_01b3)
            .wrapping_add(u64::from(u8::from(*c)) + 1);
    }
    for e in &v.history {
        let tag = match e {
            Event::Blind { seat, amount } => (*seat as u64) << 32 ^ *amount,
            Event::Act { seat, action } => {
                let a = match action {
                    Action::Fold => 1,
                    Action::Check => 2,
                    Action::Call => 3,
                    Action::RaiseTo(n) => 4 ^ n.wrapping_mul(31),
                };
                (*seat as u64) << 40 ^ a
            }
            Event::Board { cards, .. } => cards.len() as u64 * 97,
            _ => 0,
        };
        h = h.wrapping_mul(0x100_0000_01b3).wrapping_add(tag);
    }
    Rng(h).below(1_000_000) as f64 / 1_000_000.0
}

#[cfg(test)]
mod variation_tests {
    use super::*;
    use crate::arena::{Record, Session};

    fn play(bots: &[Option<SeatBot>], hands: usize, seed: u64) -> Vec<Record> {
        let mut session = Session::new(bots.len(), seed).unwrap();
        session.reset_stacks = true;
        let mut agents: Vec<Box<dyn Agent>> = bots
            .iter()
            .map(|b| b.map_or_else(|| Style::Solid.agent(), |b| b.agent()))
            .collect();
        (0..hands)
            .map(|_| session.next_hand(&mut agents).unwrap().record)
            .collect()
    }

    const FIELD: [Style; 5] = [
        Style::Station,
        Style::Overfolder,
        Style::Solid,
        Style::Adaptive,
        Style::Tight,
    ];

    #[test]
    fn no_variation_is_the_original_field() {
        let bots = seat_bots(6, 0, 2, &FIELD, &Variation::default(), 9);
        let plain: Vec<Option<SeatBot>> = styles(6, 0, 2, &FIELD)
            .into_iter()
            .map(|s| s.map(SeatBot::plain))
            .collect();
        assert_eq!(bots, plain);
        // And plays exactly like `Style::agent`.
        let mut session = Session::new(6, 3).unwrap();
        let mut agents: Vec<Box<dyn Agent>> = vec![Style::Solid.agent()];
        agents.extend(FIELD.iter().map(|s| s.agent()));
        let original: Vec<Record> = (0..80)
            .map(|_| session.next_hand(&mut agents).unwrap().record)
            .collect();
        let mut session = Session::new(6, 3).unwrap();
        let mut agents: Vec<Box<dyn Agent>> = vec![Style::Solid.agent()];
        agents.extend(FIELD.iter().map(|s| SeatBot::plain(*s).agent()));
        let rebuilt: Vec<Record> = (0..80)
            .map(|_| session.next_hand(&mut agents).unwrap().record)
            .collect();
        assert_eq!(original, rebuilt);
    }

    #[test]
    fn variation_is_drawn_from_the_seed_and_replays() {
        let v = Variation {
            personalities: true,
            mixing: 0.15,
            random_field: true,
        };
        let a = seat_bots(6, 0, 0, &[], &v, 11);
        assert_eq!(a, seat_bots(6, 0, 0, &[], &v, 11), "same seed, same bots");
        assert_ne!(
            a,
            seat_bots(6, 0, 0, &[], &v, 12),
            "another seed, other bots"
        );
        // Personalities stay inside their ranges.
        for seed in 0..200 {
            for bot in seat_bots(6, 0, 0, &[], &v, seed).into_iter().flatten() {
                let t = bot.tweak;
                assert!((-4..=4).contains(&t.preflop));
                assert!((0.5..=1.5).contains(&t.call_share));
                assert!((0.0..=0.35).contains(&t.params.bluff));
                assert!((0.45..=1.0).contains(&t.params.bet));
            }
        }
        // A bot keeps its personality when the model moves to another seat.
        let at0 = seat_bots(6, 0, 0, &FIELD, &v, 5);
        let at3 = seat_bots(6, 3, 0, &FIELD, &v, 5);
        let mut first: Vec<SeatBot> = at0.into_iter().flatten().collect();
        let mut second: Vec<SeatBot> = at3.into_iter().flatten().collect();
        first.sort_by_key(|b| b.salt);
        second.sort_by_key(|b| b.salt);
        assert_eq!(first, second);
        // Two plays of the same seed are identical hand for hand.
        assert_eq!(play(&a, 60, 11), play(&a, 60, 11));
    }

    #[test]
    fn mixing_deviates_at_about_its_rate_and_never_illegally() {
        let plain = seat_bots(6, 0, 0, &FIELD, &Variation::default(), 4);
        let mixed = seat_bots(
            6,
            0,
            0,
            &FIELD,
            &Variation {
                mixing: 0.2,
                ..Variation::default()
            },
            4,
        );
        let (a, b) = (play(&plain, 150, 4), play(&mixed, 150, 4));
        // Every applied action was the policy's own (no fallbacks), and play differs.
        assert!(
            b.iter()
                .flat_map(|r| &r.decisions)
                .all(|d| d.error.is_none())
        );
        assert_ne!(a, b);
        // A mixing rate of zero is the inner policy exactly.
        let mut zero = Mixed {
            inner: Style::Tight.agent(),
            rate: 0.0,
            salt: 1,
        };
        for record in &a {
            let mut hand = crate::engine::Hand::new(
                record.rules.clone(),
                record.initial_stacks.clone(),
                record.button,
                record.seed,
            )
            .unwrap();
            for d in &record.decisions {
                let view = hand.view(d.seat).unwrap();
                assert_eq!(
                    zero.decide(&view).unwrap(),
                    Style::Tight.agent().decide(&view).unwrap()
                );
                hand.act(d.seat, d.applied).unwrap();
            }
        }
    }
}
