// ABOUTME: Integration tests for the sliding-window HUD tracker in src/memory.rs.
// ABOUTME: Covers exact rollover, split bet/raise and river counts, and zero-denominator rates.
use poker_lab::{
    arena::{Agent, Scripted, play},
    engine::{Action, PlayerView, Rules, Street},
    memory::{DEFAULT_HUD_WINDOW, HudCounts, HudTracker, Memory, SeatStats},
};

/// Calls every preflop decision, then folds to any postflop bet.
struct Overfolder;
impl Agent for Overfolder {
    fn decide(&mut self, view: &PlayerView) -> Result<Action, String> {
        let legal = view.legal.as_ref().ok_or("no decision available")?;
        if legal.check {
            return Ok(Action::Check);
        }
        if view.street == Street::Preflop {
            Ok(Action::Call)
        } else {
            Ok(legal.fallback())
        }
    }
}

/// Calls preflop and on every street, but folds facing a bet on the river.
struct RiverFolder;
impl Agent for RiverFolder {
    fn decide(&mut self, view: &PlayerView) -> Result<Action, String> {
        let legal = view.legal.as_ref().ok_or("no decision available")?;
        if legal.check {
            return Ok(Action::Check);
        }
        if view.street == Street::River {
            Ok(Action::Fold)
        } else {
            Ok(Action::Call)
        }
    }
}

/// Opens every street with a bet when nothing is faced, and calls when facing one.
struct Opener;
impl Agent for Opener {
    fn decide(&mut self, view: &PlayerView) -> Result<Action, String> {
        let legal = view.legal.as_ref().ok_or("no decision available")?;
        if legal.check {
            let bet = legal.min_raise_to.or(legal.short_all_in_to);
            return Ok(bet.map(Action::RaiseTo).unwrap_or(Action::Check));
        }
        Ok(Action::Call)
    }
}

/// Seat 0 is the test seat for `observe_hand`. The button sits at seat 1, so seat 0 acts first
/// after the flop and seat 1 always faces seat 0's bets.
fn observe_hand(tracker: &mut HudTracker, seat0: Box<dyn Agent>, seat1: Box<dyn Agent>, seed: u64) {
    let mut agents: [Box<dyn Agent>; 2] = [seat0, seat1];
    let played = play(Rules::default(), vec![200; 2], 1, seed, &mut agents).unwrap();
    tracker.observe(played.private_views[0].last().unwrap());
}

/// The opponent's expected counts after `callers` calling-station hands and `folders`
/// overfolder hands. A calling station faces three bets, calls all and reaches showdown;
/// an overfolder calls preflop, folds to the flop bet and never reaches showdown.
fn tally(callers: u64, folders: u64) -> SeatStats {
    SeatStats {
        dealt: callers + folders,
        preflop_opportunities: callers + folders,
        vpip: callers + folders,
        pfr: 0,
        showdowns: callers,
        postflop_bets_raises: 0,
        postflop_calls: 3 * callers,
        faced_postflop_bets: 3 * callers + folders,
        folded_to_postflop_bets: folders,
        faced_river_bets: callers,
        folded_to_river_bets: 0,
    }
}

fn caller_hand(tracker: &mut HudTracker, seed: u64) {
    observe_hand(
        tracker,
        Box::new(Scripted::Raiser),
        Box::new(Scripted::Caller),
        seed,
    );
}

fn folder_hand(tracker: &mut HudTracker, seed: u64) {
    observe_hand(
        tracker,
        Box::new(Scripted::Raiser),
        Box::new(Overfolder),
        seed,
    );
}

#[test]
fn one_hand_of_each_style_has_the_expected_counts() {
    let mut caller = HudTracker::default();
    caller_hand(&mut caller, 1);
    assert_eq!(caller.recent_summary(1).stats, tally(1, 0));

    let mut folder = HudTracker::default();
    folder_hand(&mut folder, 1);
    assert_eq!(folder.recent_summary(1).stats, tally(0, 1));
}

#[test]
fn tracker_session_totals_match_the_legacy_memory_stats() {
    let mut tracker = HudTracker::default();
    let mut memory = Memory::default();
    for seed in 1..=5 {
        let mut agents: [Box<dyn Agent>; 2] =
            [Box::new(Scripted::Raiser), Box::new(Overfolder)];
        let played = play(Rules::default(), vec![200; 2], 1, seed, &mut agents).unwrap();
        let view = played.private_views[0].last().unwrap();
        tracker.observe(view);
        memory.observe(view);
    }
    for seat in 0..2 {
        assert_eq!(tracker.session_summary(seat).stats, memory.stats[seat]);
    }
}

#[test]
fn recent_window_rolls_over_exactly_when_opponent_switches_after_twenty_hands() {
    let mut tracker = HudTracker::default();
    assert_eq!(tracker.size(), DEFAULT_HUD_WINDOW);
    assert_eq!(DEFAULT_HUD_WINDOW, 20);

    for seed in 1..=20 {
        caller_hand(&mut tracker, seed);
    }
    assert_eq!(tracker.recent_summary(1).stats, tally(20, 0));
    assert_eq!(tracker.session_summary(1).stats, tally(20, 0));

    // Hand 21: the window drops the oldest calling hand and admits one overfolder hand.
    folder_hand(&mut tracker, 21);
    assert_eq!(tracker.recent_summary(1).stats, tally(19, 1));
    assert_eq!(tracker.session_summary(1).stats, tally(20, 1));

    // Hand 30: the window holds hands 11-30, ten calling hands and ten folding hands.
    for seed in 22..=30 {
        folder_hand(&mut tracker, seed);
    }
    assert_eq!(tracker.recent_summary(1).stats, tally(10, 10));
    assert_eq!(tracker.session_summary(1).stats, tally(20, 10));

    // Hand 40: all twenty recent hands are overfolder hands; the session total keeps both.
    for seed in 31..=40 {
        folder_hand(&mut tracker, seed);
    }
    assert_eq!(tracker.recent_summary(1).stats, tally(0, 20));
    assert_eq!(tracker.session_summary(1).stats, tally(20, 20));
}

#[test]
fn window_size_is_configurable() {
    let mut tracker = HudTracker::new(5);
    assert_eq!(tracker.size(), 5);
    for seed in 1..=20 {
        caller_hand(&mut tracker, seed);
    }
    for seed in 21..=25 {
        folder_hand(&mut tracker, seed);
    }
    assert_eq!(tracker.recent_summary(1).stats, tally(0, 5));
    assert_eq!(tracker.session_summary(1).stats, tally(20, 5));
}

#[test]
fn postflop_bets_and_raises_are_split_and_river_rates_use_their_denominators() {
    // Seat 0 opens every street and calls the raise; seat 1 raises every bet it faces.
    let mut tracker = HudTracker::default();
    observe_hand(
        &mut tracker,
        Box::new(Opener),
        Box::new(Scripted::Raiser),
        7,
    );
    let opener = tracker.recent_summary(0);
    assert_eq!(
        opener.hud,
        HudCounts {
            postflop_bets: 3,
            postflop_raises: 0,
            river_bet_opportunities: 1,
            river_bets: 1,
            river_faced_bets: 1,
            river_folds_to_bets: 0,
        }
    );
    assert_eq!(opener.hud.river_bet_rate(), Some(1.0));
    assert_eq!(opener.hud.fold_to_river_bet_rate(), Some(0.0));

    let raiser = tracker.recent_summary(1);
    assert_eq!(
        raiser.hud,
        HudCounts {
            postflop_bets: 0,
            postflop_raises: 3,
            river_bet_opportunities: 0,
            river_bets: 0,
            river_faced_bets: 1,
            river_folds_to_bets: 0,
        }
    );
    // A seat that never had a river decision with no bet to face has no bet rate.
    assert_eq!(raiser.hud.river_bet_rate(), None);
    // The legacy aggression count still combines bets and raises.
    assert_eq!(raiser.stats.postflop_bets_raises, 3);
}

#[test]
fn river_fold_rate_counts_folds_facing_a_river_bet() {
    let mut tracker = HudTracker::default();
    observe_hand(
        &mut tracker,
        Box::new(Scripted::Raiser),
        Box::new(RiverFolder),
        7,
    );
    let folder = tracker.recent_summary(1);
    assert_eq!(folder.hud.river_faced_bets, 1);
    assert_eq!(folder.hud.river_folds_to_bets, 1);
    assert_eq!(folder.hud.fold_to_river_bet_rate(), Some(1.0));
    assert_eq!(folder.hud.river_bet_rate(), None);
}

#[test]
fn zero_denominators_give_no_rate_not_a_division_by_zero() {
    // An overfolder folds on the flop, so it never reaches a river decision at all.
    let mut tracker = HudTracker::default();
    folder_hand(&mut tracker, 3);
    let folder = tracker.recent_summary(1);
    assert_eq!(folder.hud, HudCounts::default());
    assert_eq!(folder.hud.river_bet_rate(), None);
    assert_eq!(folder.hud.fold_to_river_bet_rate(), None);

    // An empty window reports nothing at all.
    let empty = HudTracker::default();
    assert_eq!(empty.recent_summary(0), Default::default());
}

#[test]
fn tracker_json_labels_session_total_and_recent_window() {
    let mut tracker = HudTracker::new(20);
    for seed in 1..=3 {
        caller_hand(&mut tracker, seed);
    }
    let json = tracker.tracker_json();
    let opponent = &json[1];
    let keys: Vec<&str> = opponent
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(keys, vec!["recent_20", "session_total"]);
    assert_eq!(opponent["recent_20"]["stats"]["dealt"], 3);
    assert_eq!(opponent["session_total"]["stats"]["faced_postflop_bets"], 9);
    assert_eq!(opponent["session_total"]["hud"]["river_faced_bets"], 3);
    assert_eq!(opponent["session_total"]["fold_to_river_bet_rate"], 0.0);
}

#[test]
fn zero_window_is_clamped_to_one_hand() {
    let mut tracker = HudTracker::new(0);
    assert_eq!(tracker.size(), 1);
    for seed in 1..=2 {
        caller_hand(&mut tracker, seed);
    }
    assert_eq!(tracker.recent_summary(1).stats, tally(1, 0));
    assert_eq!(tracker.session_summary(1).stats, tally(2, 0));
}
