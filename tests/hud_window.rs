// ABOUTME: Integration tests for the sliding-window HUD tracker in src/memory.rs.
// ABOUTME: Checks exact rollover when an opponent switches from calling station to overfolder.
use poker_lab::{
    arena::{Agent, Scripted, play},
    engine::{Action, PlayerView, Rules, Street},
    memory::{DEFAULT_HUD_WINDOW, HudWindow, Memory, SeatStats},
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

/// Seat 0 raises every street and seat 1 is the opponent. The button sits at seat 1, so seat 0
/// acts first after the flop and seat 1 always faces each bet.
fn observe_hand(memory: &mut Memory, opponent: Box<dyn Agent>, seed: u64) {
    let mut agents: [Box<dyn Agent>; 2] = [Box::new(Scripted::Raiser), opponent];
    let played = play(Rules::default(), vec![200; 2], 1, seed, &mut agents).unwrap();
    memory.observe(played.private_views[0].last().unwrap());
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

#[test]
fn one_hand_of_each_style_has_the_expected_counts() {
    let mut caller = Memory::default();
    observe_hand(&mut caller, Box::new(Scripted::Caller), 1);
    assert_eq!(caller.recent_summary(1), tally(1, 0));

    let mut folder = Memory::default();
    observe_hand(&mut folder, Box::new(Overfolder), 1);
    assert_eq!(folder.recent_summary(1), tally(0, 1));
}

#[test]
fn recent_window_rolls_over_exactly_when_opponent_switches_after_twenty_hands() {
    let mut memory = Memory::default();
    assert_eq!(memory.recent().size(), DEFAULT_HUD_WINDOW);
    assert_eq!(DEFAULT_HUD_WINDOW, 20);

    for seed in 1..=20 {
        observe_hand(&mut memory, Box::new(Scripted::Caller), seed);
    }
    assert_eq!(memory.recent_summary(1), tally(20, 0));
    assert_eq!(memory.session_summary(1), tally(20, 0));

    // Hand 21: the window drops the oldest calling hand and admits one overfolder hand.
    observe_hand(&mut memory, Box::new(Overfolder), 21);
    assert_eq!(memory.recent_summary(1), tally(19, 1));
    assert_eq!(memory.session_summary(1), tally(20, 1));

    // Hand 30: the window holds hands 11-30, ten calling hands and ten folding hands.
    for seed in 22..=30 {
        observe_hand(&mut memory, Box::new(Overfolder), seed);
    }
    assert_eq!(memory.recent_summary(1), tally(10, 10));
    assert_eq!(memory.session_summary(1), tally(20, 10));

    // Hand 40: all twenty recent hands are overfolder hands; the session total keeps both.
    for seed in 31..=40 {
        observe_hand(&mut memory, Box::new(Overfolder), seed);
    }
    assert_eq!(memory.recent_summary(1), tally(0, 20));
    assert_eq!(memory.session_summary(1), tally(20, 20));
    assert_eq!(memory.recent_summary(1).showdowns, 0);
    assert_eq!(memory.recent_summary(1).folded_to_postflop_bets, 20);
}

#[test]
fn window_size_is_configurable() {
    let mut memory = Memory::with_hud_window(5);
    assert_eq!(memory.recent().size(), 5);
    for seed in 1..=20 {
        observe_hand(&mut memory, Box::new(Scripted::Caller), seed);
    }
    for seed in 21..=25 {
        observe_hand(&mut memory, Box::new(Overfolder), seed);
    }
    assert_eq!(memory.recent_summary(1), tally(0, 5));
    assert_eq!(memory.session_summary(1), tally(20, 5));
}

#[test]
fn tracker_json_labels_session_total_and_recent_window() {
    let mut memory = Memory::with_hud_window(20);
    for seed in 1..=3 {
        observe_hand(&mut memory, Box::new(Scripted::Caller), seed);
    }
    let tracker = memory.tracker_json();
    let opponent = &tracker[1];
    let keys: Vec<&str> = opponent
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(keys, vec!["recent_20", "session_total"]);
    assert_eq!(opponent["recent_20"]["dealt"], 3);
    assert_eq!(opponent["session_total"]["faced_postflop_bets"], 9);
}

#[test]
fn zero_window_is_clamped_to_one_hand() {
    let mut window = HudWindow::new(0);
    assert_eq!(window.size(), 1);
    let mut memory = Memory::with_hud_window(0);
    for seed in 1..=2 {
        observe_hand(&mut memory, Box::new(Scripted::Caller), seed);
    }
    assert_eq!(memory.recent_summary(1), tally(1, 0));
    window.record_hand(&[SeatStats::default()]);
    assert_eq!(window.summary(0), SeatStats::default());
}
