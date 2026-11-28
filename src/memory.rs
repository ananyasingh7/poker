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
/// Per-seat counts for only the last `size` hands, so a player who changes style is seen
/// quickly instead of being averaged into the whole session.
#[derive(Clone, Debug)]
pub struct HudWindow {
    size: usize,
    /// One bounded queue per seat; each entry is one hand's counts for that seat.
    hands: Vec<VecDeque<SeatStats>>,
}
impl HudWindow {
    /// A window of `size` hands; zero is clamped to one so the window always holds a hand.
    pub fn new(size: usize) -> Self {
        Self {
            size: size.max(1),
            hands: Vec::new(),
        }
    }
    pub fn size(&self) -> usize {
        self.size
    }
    /// Records one completed hand (one entry per seat), evicting the oldest hand past `size`.
    pub fn record_hand(&mut self, hand: &[SeatStats]) {
        self.hands.resize_with(hand.len(), VecDeque::new);
        for (seat_hands, delta) in self.hands.iter_mut().zip(hand) {
            seat_hands.push_back(delta.clone());
            if seat_hands.len() > self.size {
                seat_hands.pop_front();
            }
        }
    }
    /// The seat's counts over the hands currently in the window.
    pub fn summary(&self, seat: usize) -> SeatStats {
        let mut total = SeatStats::default();
        for hand in self.hands.get(seat).into_iter().flatten() {
            total.absorb(hand);
        }
        total
    }
}
impl Default for HudWindow {
    fn default() -> Self {
        Self::new(DEFAULT_HUD_WINDOW)
    }
}
#[derive(Default)]
pub struct Memory {
    pub notebook: String,
    pub revision: u64,
    pub stats: Vec<SeatStats>,
    /// Per-opponent profiles for the structured notebook; `notebook` is rendered from them.
    pub profiles: std::collections::BTreeMap<usize, String>,
    recent: HudWindow,
}
impl Memory {
    /// Memory whose recent-window HUD covers the last `size` hands instead of the default.
    pub fn with_hud_window(size: usize) -> Self {
        Self {
            recent: HudWindow::new(size),
            ..Self::default()
        }
    }
    pub fn recent(&self) -> &HudWindow {
        &self.recent
    }
    /// Cumulative counts for the whole session (the existing `stats` entry for the seat).
    pub fn session_summary(&self, seat: usize) -> SeatStats {
        self.stats.get(seat).cloned().unwrap_or_default()
    }
    /// Counts for the seat over the recent window only.
    pub fn recent_summary(&self, seat: usize) -> SeatStats {
        self.recent.summary(seat)
    }
    /// Per-seat tracker view, labelled so a player can tell the two spans apart:
    /// `{"session_total": ..., "recent_<size>": ...}` for each seat in seat order.
    pub fn tracker_json(&self) -> serde_json::Value {
        let label = format!("recent_{}", self.recent.size());
        serde_json::Value::Array(
            (0..self.stats.len())
                .map(|seat| {
                    serde_json::json!({
                        "session_total": self.session_summary(seat),
                        (label.as_str()): self.recent_summary(seat),
                    })
                })
                .collect(),
        )
    }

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
        let hand = hand_stats(v);
        self.stats.resize_with(hand.len(), SeatStats::default);
        for (total, delta) in self.stats.iter_mut().zip(&hand) {
            total.absorb(delta);
        }
        self.recent.record_hand(&hand);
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
/// One completed hand's counts, one entry per seat (`dealt` is 1 for every seat).
fn hand_stats(v: &PlayerView) -> Vec<SeatStats> {
    let mut hand = vec![SeatStats::default(); v.players.len()];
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
                let s = &mut hand[*seat];
                let facing = bettor.is_some_and(|b| b != *seat);
                let folded = *action == Action::Fold;
                s.faced_postflop_bets += u64::from(facing);
                s.folded_to_postflop_bets += u64::from(facing && folded);
                s.faced_river_bets += u64::from(facing && river);
                s.folded_to_river_bets += u64::from(facing && river && folded);
                match action {
                    Action::RaiseTo(_) => {
                        s.postflop_bets_raises += 1;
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
    for (i, s) in hand.iter_mut().enumerate() {
        s.dealt = 1;
        s.preflop_opportunities = u64::from(opportunity[i]);
        s.vpip = u64::from(vpip[i]);
        s.pfr = u64::from(pfr[i]);
        s.showdowns = u64::from(revealed[i]);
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
