use crate::engine::{Action, Event, PlayerView, Street};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Hands kept in the recent-window HUD unless a caller asks for another size.
pub const DEFAULT_HUD_WINDOW: usize = 20;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    #[default]
    None,
    Notes,
    Stats,
    Both,
    /// Experimenter-written, accurate opponent descriptions; never updated by the model.
    Oracle,
}
impl Mode {
    /// A notebook is shown to the model at decision time.
    pub fn notes(self) -> bool {
        matches!(self, Self::Notes | Self::Both | Self::Oracle)
    }
    /// The model rewrites its notebook after each hand (one extra provider call).
    pub fn updates(self) -> bool {
        matches!(self, Self::Notes | Self::Both)
    }
    pub fn stats(self) -> bool {
        matches!(self, Self::Stats | Self::Both)
    }
}
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct SeatStats {
    pub dealt: u64,
    pub preflop_opportunities: u64,
    pub vpip: u64,
    pub pfr: u64,
    pub showdowns: u64,
    /// Postflop aggression, as a tracker shows it: bets and raises, and calls.
    pub postflop_bets_raises: u64,
    pub postflop_calls: u64,
    /// Postflop decisions made while facing another seat's bet, and how many were folds.
    pub faced_postflop_bets: u64,
    pub folded_to_postflop_bets: u64,
    /// The same on the river alone.
    pub faced_river_bets: u64,
    pub folded_to_river_bets: u64,
}
impl SeatStats {
    /// Adds another span of hands' counts to these counts.
    pub fn absorb(&mut self, other: &SeatStats) {
        self.dealt += other.dealt;
        self.preflop_opportunities += other.preflop_opportunities;
        self.vpip += other.vpip;
        self.pfr += other.pfr;
        self.showdowns += other.showdowns;
        self.postflop_bets_raises += other.postflop_bets_raises;
        self.postflop_calls += other.postflop_calls;
        self.faced_postflop_bets += other.faced_postflop_bets;
        self.folded_to_postflop_bets += other.folded_to_postflop_bets;
        self.faced_river_bets += other.faced_river_bets;
        self.folded_to_river_bets += other.folded_to_river_bets;
    }
}
/// Postflop and river counts that `SeatStats` does not split out. They live here, not in
/// `SeatStats`, so the legacy stats JSON keeps its shape.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct HudCounts {
    /// Postflop bets: `RaiseTo` made with no bet to face (an opening bet).
    pub postflop_bets: u64,
    /// Postflop raises: `RaiseTo` made while facing a bet.
    pub postflop_raises: u64,
    /// River decisions with no bet to face. Denominator of `river_bet_rate`.
    pub river_bet_opportunities: u64,
    /// River bets: `RaiseTo` made with no bet to face on the river.
    pub river_bets: u64,
    /// River decisions facing a bet. Denominator of `fold_to_river_bet_rate`.
    pub river_faced_bets: u64,
    /// River folds made while facing a bet.
    pub river_folds_to_bets: u64,
}
impl HudCounts {
    pub fn absorb(&mut self, other: &HudCounts) {
        self.postflop_bets += other.postflop_bets;
        self.postflop_raises += other.postflop_raises;
        self.river_bet_opportunities += other.river_bet_opportunities;
        self.river_bets += other.river_bets;
        self.river_faced_bets += other.river_faced_bets;
        self.river_folds_to_bets += other.river_folds_to_bets;
    }
    /// River bets over river decisions with no bet to face; `None` when the seat never had one.
    pub fn river_bet_rate(&self) -> Option<f64> {
        ratio(self.river_bets, self.river_bet_opportunities)
    }
    /// River folds over river decisions facing a bet; `None` when the seat never faced one.
    pub fn fold_to_river_bet_rate(&self) -> Option<f64> {
        ratio(self.river_folds_to_bets, self.river_faced_bets)
    }
}
fn ratio(numerator: u64, denominator: u64) -> Option<f64> {
    (denominator > 0).then(|| numerator as f64 / denominator as f64)
}
/// One completed hand's counts for one seat.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HandRecord {
    pub stats: SeatStats,
    pub hud: HudCounts,
}
impl HandRecord {
    pub fn absorb(&mut self, other: &HandRecord) {
        self.stats.absorb(&other.stats);
        self.hud.absorb(&other.hud);
    }
}
/// Session totals and a sliding window of the last `size` hands for every seat. It is kept
/// beside `Memory` (not inside it) so `Memory`'s public shape is unchanged.
#[derive(Clone, Debug)]
pub struct HudTracker {
    size: usize,
    session: Vec<HandRecord>,
    /// One bounded queue per seat; each entry is one hand.
    recent: Vec<VecDeque<HandRecord>>,
}
impl HudTracker {
    /// A tracker whose window covers `size` hands; zero is clamped to one.
    pub fn new(size: usize) -> Self {
        Self {
            size: size.max(1),
            session: Vec::new(),
            recent: Vec::new(),
        }
    }
    pub fn size(&self) -> usize {
        self.size
    }
    /// Records one completed hand, evicting each seat's oldest hand past the window size.
    pub fn observe(&mut self, v: &PlayerView) {
        let hand = hand_records(v);
        self.session.resize_with(hand.len(), HandRecord::default);
        self.recent.resize_with(hand.len(), VecDeque::new);
        for (seat, delta) in hand.iter().enumerate() {
            self.session[seat].absorb(delta);
            let queue = &mut self.recent[seat];
            queue.push_back(delta.clone());
            if queue.len() > self.size {
                queue.pop_front();
            }
        }
    }
    /// Cumulative counts for the whole session.
    pub fn session_summary(&self, seat: usize) -> HandRecord {
        self.session.get(seat).cloned().unwrap_or_default()
    }
    /// Counts over the hands currently in the window.
    pub fn recent_summary(&self, seat: usize) -> HandRecord {
        let mut total = HandRecord::default();
        for hand in self.recent.get(seat).into_iter().flatten() {
            total.absorb(hand);
        }
        total
    }
    /// Per-seat view in seat order: `{"session_total": ..., "recent_<size>": ...}`.
    pub fn tracker_json(&self) -> serde_json::Value {
        let label = format!("recent_{}", self.size);
        serde_json::Value::Array(
            (0..self.session.len())
                .map(|seat| {
                    serde_json::json!({
                        "session_total": summary_json(&self.session_summary(seat)),
                        (label.as_str()): summary_json(&self.recent_summary(seat)),
                    })
                })
                .collect(),
        )
    }
}
impl Default for HudTracker {
    fn default() -> Self {
        Self::new(DEFAULT_HUD_WINDOW)
    }
}
fn summary_json(record: &HandRecord) -> serde_json::Value {
    serde_json::json!({
        "stats": record.stats,
        "hud": record.hud,
        "river_bet_rate": record.hud.river_bet_rate(),
        "fold_to_river_bet_rate": record.hud.fold_to_river_bet_rate(),
    })
}
#[derive(Default)]
pub struct Memory {
    pub notebook: String,
    pub revision: u64,
    pub stats: Vec<SeatStats>,
    /// Per-opponent profiles for the structured notebook; `notebook` is rendered from them.
    pub profiles: std::collections::BTreeMap<usize, String>,
}
impl Memory {
    /// Applies per-seat profile edits. A profile longer than `per_seat` characters, or for a
    /// seat that is not a listed opponent, is ignored and that seat keeps its old profile; an
    /// empty profile deletes the seat's entry. Returns how many edits were ignored.
    pub fn apply_profiles(
        &mut self,
        opponents: &[usize],
        edits: &[(usize, String)],
        per_seat: usize,
    ) -> usize {
        let mut ignored = 0;
        let before = self.notebook.clone();
        for (seat, text) in edits {
            if !opponents.contains(seat) || text.chars().count() > per_seat {
                ignored += 1;
            } else if text.trim().is_empty() {
                self.profiles.remove(seat);
            } else {
                self.profiles.insert(*seat, text.trim().to_owned());
            }
        }
        self.notebook = self
            .profiles
            .iter()
            .map(|(seat, text)| format!("Seat {seat}: {text}"))
            .collect::<Vec<_>>()
            .join("\n");
        if self.notebook != before {
            self.revision += 1;
        }
        ignored
    }
    pub fn observe(&mut self, v: &PlayerView) {
        let hand = hand_records(v);
        self.stats.resize_with(hand.len(), SeatStats::default);
        for (total, delta) in self.stats.iter_mut().zip(&hand) {
            total.absorb(&delta.stats);
        }
    }
    pub fn update(&mut self, operation: &str, text: &str, cap: usize) -> Result<(), String> {
        match operation {
            // "keep" means keep: any text sent alongside it is ignored, not an error.
            "keep" => Ok(()),
            "replace" if text.chars().count() <= cap => {
                self.notebook = text.into();
                self.revision += 1;
                Ok(())
            }
            _ => Err("invalid or oversized notebook update".into()),
        }
    }
}
/// One completed hand's counts per seat; `dealt` is 1 for every seat.
fn hand_records(v: &PlayerView) -> Vec<HandRecord> {
    let mut hand = vec![HandRecord::default(); v.players.len()];
    let mut opportunity = vec![false; v.players.len()];
    let mut vpip = opportunity.clone();
    let mut pfr = opportunity.clone();
    let mut revealed = opportunity.clone();
    let mut preflop = true;
    let mut river = false;
    // The last seat to bet or raise on the current street.
    let mut bettor: Option<usize> = None;
    for e in &v.history {
        match e {
            Event::Board { street, .. } => {
                preflop = false;
                river = *street == Street::River;
                bettor = None;
            }
            Event::Act { seat, action } if !preflop => {
                let record = &mut hand[*seat];
                let (s, h) = (&mut record.stats, &mut record.hud);
                let facing = bettor.is_some_and(|b| b != *seat);
                let folded = *action == Action::Fold;
                s.faced_postflop_bets += u64::from(facing);
                s.folded_to_postflop_bets += u64::from(facing && folded);
                s.faced_river_bets += u64::from(facing && river);
                s.folded_to_river_bets += u64::from(facing && river && folded);
                if river && facing {
                    h.river_faced_bets += 1;
                    h.river_folds_to_bets += u64::from(folded);
                } else if river {
                    h.river_bet_opportunities += 1;
                }
                match action {
                    Action::RaiseTo(_) => {
                        s.postflop_bets_raises += 1;
                        if facing {
                            h.postflop_raises += 1;
                        } else {
                            h.postflop_bets += 1;
                        }
                        if river && !facing {
                            h.river_bets += 1;
                        }
                        bettor = Some(*seat);
                    }
                    Action::Call => s.postflop_calls += 1,
                    _ => {}
                }
            }
            Event::Act { seat, action } if preflop => {
                opportunity[*seat] = true;
                if matches!(action, Action::Call | Action::RaiseTo(_)) {
                    vpip[*seat] = true;
                }
                if matches!(action, Action::RaiseTo(_)) {
                    pfr[*seat] = true;
                }
            }
            Event::Reveal { seat, .. } => revealed[*seat] = true,
            _ => {}
        }
    }
    for (i, record) in hand.iter_mut().enumerate() {
        record.stats.dealt = 1;
        record.stats.preflop_opportunities = u64::from(opportunity[i]);
        record.stats.vpip = u64::from(vpip[i]);
        record.stats.pfr = u64::from(pfr[i]);
        record.stats.showdowns = u64::from(revealed[i]);
    }
    hand
}
pub fn completed(v: &PlayerView) -> bool {
    v.street == Street::Complete && v.legal.is_none()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        arena::{Agent, Scripted, play},
        engine::Rules,
    };

    #[test]
    fn stats_count_postflop_aggression_and_folds_to_bets_like_a_tracker() {
        // Seat 0 min-raises every street, seat 1 calls everything: seat 1 faces a bet on the
        // flop, turn and river and calls each; seat 0 bets each street and never faces one.
        let played = play(
            Rules::default(),
            vec![200; 2],
            0,
            7,
            &mut [
                Box::new(Scripted::Raiser) as Box<dyn Agent>,
                Box::new(Scripted::Caller),
            ],
        )
        .unwrap();
        let mut memory = Memory::default();
        memory.observe(played.private_views[0].last().unwrap());
        let (raiser, caller) = (&memory.stats[0], &memory.stats[1]);
        assert_eq!(raiser.postflop_bets_raises, 3);
        assert_eq!((raiser.faced_postflop_bets, raiser.postflop_calls), (0, 0));
        assert_eq!(caller.faced_postflop_bets, 3);
        assert_eq!(caller.postflop_calls, 3);
        assert_eq!(caller.folded_to_postflop_bets, 0);
        assert_eq!(
            (caller.faced_river_bets, caller.folded_to_river_bets),
            (1, 0)
        );
        // A folder facing a river bet counts there.
        let played = play(
            Rules::default(),
            vec![200; 2],
            1,
            7,
            &mut [
                Box::new(Scripted::Folder) as Box<dyn Agent>,
                Box::new(Scripted::Raiser),
            ],
        )
        .unwrap();
        let mut memory = Memory::default();
        memory.observe(played.private_views[0].last().unwrap());
        assert_eq!(memory.stats[0].dealt, 1);
    }
}
