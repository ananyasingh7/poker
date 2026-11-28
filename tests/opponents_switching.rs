use poker_lab::{
    arena::{Agent, Record, Scripted, Session, play, replay},
    cards::{Card, Rng},
    engine::{Action, Chips, Event, Hand, LegalActions, PlayerView, PublicPlayer, Rules, Street},
    opponents::{
        AdaptiveBot, AdaptiveConfig, Archetype, CURRENT_FIELD, DEFAULT_SWITCH_HAND, GtoProxyBot,
        LONG_SWITCH_HAND, SeatSpec, Style, SwitchConfig, SwitchingBot, SwitchingSpec, strong_field,
        switching_field,
    },
};

fn card(code: &str) -> Card {
    let bytes = code.as_bytes();
    assert_eq!(bytes.len(), 2);
    let rank = match bytes[0] {
        b'2'..=b'9' => bytes[0] - b'2',
        b'T' => 8,
        b'J' => 9,
        b'Q' => 10,
        b'K' => 11,
        b'A' => 12,
        other => panic!("unknown rank {other}"),
    };
    let suit = match bytes[1] {
        b'c' => 0,
        b'd' => 1,
        b'h' => 2,
        b's' => 3,
        other => panic!("unknown suit {other}"),
    };
    Card::try_from(suit * 13 + rank).unwrap()
}

fn cards(codes: &[&str]) -> Vec<Card> {
    codes.iter().map(|s| card(s)).collect()
}

fn river_spot(hole: [&str; 2], board: [&str; 5], bet: Chips, pot_before_bet: Chips) -> PlayerView {
    let mut view = Hand::new(Rules::default(), vec![200; 2], 0, 1)
        .unwrap()
        .view(0)
        .unwrap();
    view.hole = [card(hole[0]), card(hole[1])];
    view.board = cards(&board);
    view.street = Street::River;
    view.pot = pot_before_bet + bet;
    view.history = vec![
        Event::Blind { seat: 0, amount: 1 },
        Event::Blind { seat: 1, amount: 2 },
        Event::Act {
            seat: 0,
            action: Action::Call,
        },
        Event::Act {
            seat: 1,
            action: Action::Check,
        },
        Event::Board {
            street: Street::River,
            cards: view.board.clone(),
        },
    ];
    if bet > 0 {
        view.history.push(Event::Act {
            seat: 1,
            action: Action::RaiseTo(bet),
        });
    }
    let legal = view.legal.as_mut().unwrap();
    legal.fold = true;
    legal.check = bet == 0;
    legal.call = (bet > 0).then_some(bet);
    legal.min_raise_to = Some(if bet == 0 { 2 } else { bet * 2 });
    legal.max_raise_to = Some(190);
    legal.short_all_in_to = None;
    view.players[0].stack = 190;
    view.players[0].street_committed = 0;
    view.players[1].stack = 190 - bet;
    view.players[1].street_committed = bet;
    view
}

#[test]
fn switching_bot_and_adaptive_bot_replay_deterministically_for_same_seed() {
    for &transition in &[0usize, 15usize] {
        let run_session = |seed: u64| -> Vec<Record> {
            let specs = switching_field(DEFAULT_SWITCH_HAND, transition, seed);
            let mut agents: Vec<Box<dyn Agent>> =
                vec![Box::new(AdaptiveBot::seeded(seed ^ 0xdead_beef))];
            agents.extend(specs.iter().map(SeatSpec::agent));
            let mut session = Session::new(6, seed).unwrap();
            (0..85)
                .map(|_| {
                    let played = session.next_hand(&mut agents).unwrap();
                    assert!(played.lifecycle_errors.is_empty());
                    assert!(played.record.decisions.iter().all(|d| d.error.is_none()));
                    replay(&played.record).unwrap();
                    played.record
                })
                .collect()
        };
        let first_run = run_session(2026);
        let second_run = run_session(2026);
        let other_seed = run_session(2027);
        assert_eq!(
            first_run, second_run,
            "identical seeds must replay bit-for-bit"
        );
        assert_ne!(
            first_run, other_seed,
            "different seeds must produce distinct sessions"
        );
    }

    // Also verify `strong_field` replay determinism.
    let run_strong = |seed: u64| -> Vec<Record> {
        let specs = strong_field(seed);
        let mut agents: Vec<Box<dyn Agent>> = vec![Box::new(GtoProxyBot::new(seed ^ 77))];
        agents.extend(specs.iter().map(SeatSpec::agent));
        let mut session = Session::new(6, seed).unwrap();
        (0..60)
            .map(|_| {
                let played = session.next_hand(&mut agents).unwrap();
                assert!(played.record.decisions.iter().all(|d| d.error.is_none()));
                replay(&played.record).unwrap();
                played.record
            })
            .collect()
    };
    assert_eq!(run_strong(99), run_strong(99));
}

#[test]
fn switching_bot_abrupt_diverges_sharply_at_switch_hand() {
    assert_eq!(SwitchConfig::default().switch_hand, 40);
    assert_eq!(SwitchConfig::default().transition_hands, 0);
    assert_eq!(SwitchConfig::at_60(7).switch_hand, LONG_SWITCH_HAND);

    // 1. Controlled river spot: one pair (`Kc Kd` on `2c 7d 9h Jc 3s`) facing a 20-chip river bet.
    // Station calls 100% of the time; Overfolder folds one pair 100% of the time.
    let view = river_spot(["Kc", "Kd"], ["2c", "7d", "9h", "Jc", "3s"], 20, 20);
    let mut bot = SwitchingBot::station_to_overfolder(40, 12345);
    let mut rev = SwitchingBot::overfolder_to_station(40, 12345);

    for number in 1..=80 {
        bot.start_hand(number).unwrap();
        rev.start_hand(number).unwrap();
        let a = bot.decide(&view).unwrap();
        let b = rev.decide(&view).unwrap();
        if number <= 40 {
            assert!(!bot.is_using_second());
            assert_eq!(bot.second_probability(), 0.0);
            assert_eq!(
                a,
                Action::Call,
                "hand {number} pre-switch must act as Station"
            );
            assert_eq!(
                b,
                Action::Fold,
                "hand {number} pre-switch must act as Overfolder"
            );
        } else {
            assert!(bot.is_using_second());
            assert_eq!(bot.second_probability(), 1.0);
            assert_eq!(
                a,
                Action::Fold,
                "hand {number} post-switch must act as Overfolder"
            );
            assert_eq!(
                b,
                Action::Call,
                "hand {number} post-switch must act as Station"
            );
        }
    }

    // 2. Full 6-max session behavioral divergence: `tight_to_aggressive` at hand 50 in a 100-hand
    // reset-stacks session vs pure Tight and pure Aggressive controls on the exact same deals.
    let mut session = Session::new(6, 777).unwrap();
    session.reset_stacks = true;
    let mut agents: Vec<Box<dyn Agent>> = vec![
        Box::new(SwitchingBot::tight_to_aggressive(50, 777)),
        Style::Station.agent(),
        Style::Loose.agent(),
        Style::Solid.agent(),
        Style::Overfolder.agent(),
        Style::Tight.agent(),
    ];
    let mut pre_raises = 0usize;
    let mut post_raises = 0usize;
    for h in 0..100 {
        let rec = session.next_hand(&mut agents).unwrap().record;
        let seat0_raises = rec
            .decisions
            .iter()
            .filter(|d| d.seat == 0 && matches!(d.applied, Action::RaiseTo(_)))
            .count();
        if h < 50 {
            pre_raises += seat0_raises;
        } else {
            post_raises += seat0_raises;
        }
    }
    assert!(
        post_raises > pre_raises * 2 + 10,
        "expected major aggression jump after switch_hand=50: pre_raises={pre_raises}, post_raises={post_raises}"
    );

    // 3. Direct `arena::play` loop (without `start_hand`) also advances `hand_index` via `finish_hand`.
    let mut direct_bot: Vec<Box<dyn Agent>> = vec![
        Box::new(SwitchingBot::station_to_overfolder(10, 55)),
        Box::new(Scripted::Raiser),
    ];
    for h in 0..20 {
        let played = play(
            Rules::default(),
            vec![200, 200],
            h % 2,
            1000 + h as u64,
            &mut direct_bot,
        )
        .unwrap();
        assert!(played.record.decisions.iter().all(|d| d.error.is_none()));
    }
}

#[test]
fn switching_bot_gradual_window_ramps_linearly_and_smoothly() {
    let cfg = SwitchConfig::gradual(40, 20, 9001);
    for h in 0..40 {
        assert_eq!(cfg.second_probability(h), 0.0);
        assert!(!cfg.selects_second(h));
    }
    let mut prev = 0.0;
    for h in 40..60 {
        let p = cfg.second_probability(h);
        assert!(
            p > prev && p < 1.0,
            "expected strict linear ramp at {h}: {prev} -> {p}"
        );
        prev = p;
    }
    // Midpoint symmetry check: average probability across the 20 transition hands is exact 0.5.
    let mean_prob: f64 = (40..60).map(|h| cfg.second_probability(h)).sum::<f64>() / 20.0;
    assert!((mean_prob - 0.5).abs() < 1e-12);
    for h in 60..100 {
        assert_eq!(cfg.second_probability(h), 1.0);
        assert!(cfg.selects_second(h));
    }

    // Across 400 seeds on the controlled one-pair river spot, measure empirical Overfolder fold rate
    // across pre-switch (`0..40`), early ramp (`40..50`), late ramp (`50..60`), and post-ramp (`60..80`).
    let view = river_spot(["Kc", "Kd"], ["2c", "7d", "9h", "Jc", "3s"], 20, 20);
    let fold_rate_over = |range: std::ops::Range<usize>| -> f64 {
        let mut folds = 0usize;
        let mut total = 0usize;
        for seed in 0..120u64 {
            let mut bot = SwitchingBot::new(
                Style::Station,
                Style::Overfolder,
                SwitchConfig::gradual(40, 20, seed),
            );
            for idx in range.clone() {
                bot.set_hand_index(idx);
                if bot.decide(&view).unwrap() == Action::Fold {
                    folds += 1;
                }
                total += 1;
            }
        }
        folds as f64 / total as f64
    };
    let pre = fold_rate_over(0..40);
    let early = fold_rate_over(40..50);
    let late = fold_rate_over(50..60);
    let post = fold_rate_over(60..80);
    assert_eq!(pre, 0.0);
    assert!(
        early > 0.15 && early < 0.40,
        "early gradual ramp should mix near ~26%: got {early:.3}"
    );
    assert!(
        late > 0.60 && late < 0.85,
        "late gradual ramp should mix near ~74%: got {late:.3}"
    );
    assert!(
        early < late,
        "ramp must increase monotonically: {early} vs {late}"
    );
    assert_eq!(post, 1.0);
}

#[test]
fn adaptive_bot_preflop_positions_board_textures_and_check_raises() {
    // 1. Position-aware RFI across all 1,326 two-card starting combinations in a 6-max unopened pot.
    // Button = seat 0 -> SB=1, BB=2, UTG=3, HJ=4, CO=5.
    let base_hand = Hand::new(Rules::default(), vec![200; 6], 0, 1).unwrap();
    let utg_template = base_hand.view(3).unwrap();

    let open_count_for_seat = |seat: usize| -> usize {
        let mut bot = AdaptiveBot::seeded(42);
        let mut opens = 0usize;
        for a in 0..52u8 {
            for b in (a + 1)..52u8 {
                let mut v = utg_template.clone();
                v.seat = seat;
                v.button = 0;
                v.hole = [Card::try_from(a).unwrap(), Card::try_from(b).unwrap()];
                // Keep legal identical to an unopened pot facing 2-chip BB.
                v.players = (0..6)
                    .map(|s| PublicPlayer {
                        seat: s,
                        stack: if s == 1 {
                            199
                        } else if s == 2 {
                            198
                        } else {
                            200
                        },
                        committed: if s == 1 {
                            1
                        } else if s == 2 {
                            2
                        } else {
                            0
                        },
                        street_committed: if s == 1 {
                            1
                        } else if s == 2 {
                            2
                        } else {
                            0
                        },
                        folded: false,
                    })
                    .collect();
                if matches!(bot.decide(&v).unwrap(), Action::RaiseTo(_)) {
                    opens += 1;
                }
            }
        }
        opens
    };

    let utg_opens = open_count_for_seat(3);
    let hj_opens = open_count_for_seat(4);
    let co_opens = open_count_for_seat(5);
    let btn_opens = open_count_for_seat(0);

    assert!(
        utg_opens < hj_opens && hj_opens < co_opens && co_opens < btn_opens,
        "expected strict positional RFI widening UTG < HJ < CO < BTN, got {utg_opens} < {hj_opens} < {co_opens} < {btn_opens}"
    );

    // 2. Deal-order invariance & call idempotence (`RiverGrader` compatibility).
    let mut bot = AdaptiveBot::seeded(31415);
    let v1 = river_spot(["Ac", "5c"], ["Kc", "9c", "2c", "7d", "3h"], 0, 24);
    let mut v2 = v1.clone();
    v2.hole = [v1.hole[1], v1.hole[0]];
    let act1 = bot.decide(&v1).unwrap();
    let act2 = bot.decide(&v2).unwrap();
    let act3 = bot.decide(&v1).unwrap();
    assert_eq!(
        act1, act2,
        "swapping hole-card deal order must not change action"
    );
    assert_eq!(
        act1, act3,
        "repeated decide calls on same view must be idempotent"
    );

    // 3. Board-texture-aware c-bet sizing: dry `Ks 7d 2c` uses smaller c-bet sizing than wet `Js Ts 9d`.
    let flop_cbet_view = |board: [&str; 3], hole: [&str; 2]| -> PlayerView {
        let mut v = Hand::new(Rules::default(), vec![200; 2], 0, 1)
            .unwrap()
            .view(0)
            .unwrap();
        v.street = Street::Flop;
        v.hole = [card(hole[0]), card(hole[1])];
        v.board = cards(&board);
        v.pot = 20;
        v.history = vec![
            Event::Blind { seat: 0, amount: 1 },
            Event::Blind { seat: 1, amount: 2 },
            Event::Act {
                seat: 0,
                action: Action::RaiseTo(6),
            },
            Event::Act {
                seat: 1,
                action: Action::Call,
            },
            Event::Board {
                street: Street::Flop,
                cards: v.board.clone(),
            },
            Event::Act {
                seat: 1,
                action: Action::Check,
            },
        ];
        v.players[0].stack = 190;
        v.players[0].street_committed = 0;
        v.players[1].stack = 190;
        v.players[1].street_committed = 0;
        v.legal = Some(LegalActions {
            fold: true,
            check: true,
            call: None,
            min_raise_to: Some(2),
            max_raise_to: Some(190),
            short_all_in_to: None,
        });
        v
    };
    let dry = bot
        .decide(&flop_cbet_view(["Ks", "7d", "2c"], ["Ah", "Kd"]))
        .unwrap();
    let wet = bot
        .decide(&flop_cbet_view(["Js", "Ts", "9d"], ["Ah", "Ad"]))
        .unwrap();
    match (dry, wet) {
        (Action::RaiseTo(dry_amt), Action::RaiseTo(wet_amt)) => {
            assert!(
                dry_amt < wet_amt,
                "expected smaller c-bet on dry K72r ({dry_amt}) than wet JT9ss ({wet_amt})"
            );
        }
        other => panic!("expected value c-bets on both boards, got {other:?}"),
    }

    // 4. OOP Check-Raising on a wet flop with both strong value (set) and combo draw (`As Qs` on `Js Ts 4d`).
    let flop_xr_view = |hole: [&str; 2], seed_tag: usize| -> Action {
        let mut xr_bot = AdaptiveBot::seeded(100 + seed_tag as u64);
        xr_bot.set_hand_index(seed_tag);
        let board_cards = cards(&["Js", "Ts", "4s"]);
        let mut v = Hand::new(Rules::default(), vec![200; 2], 0, 1)
            .unwrap()
            .view(1)
            .unwrap();
        v.seat = 1;
        v.button = 0;
        v.street = Street::Flop;
        v.hole = [card(hole[0]), card(hole[1])];
        v.board = board_cards.clone();
        v.pot = 22; // 14 preflop + 8 flop c-bet
        v.history = vec![
            Event::Blind { seat: 0, amount: 1 },
            Event::Blind { seat: 1, amount: 2 },
            Event::Act {
                seat: 0,
                action: Action::RaiseTo(6),
            },
            Event::Act {
                seat: 1,
                action: Action::Call,
            },
            Event::Board {
                street: Street::Flop,
                cards: board_cards,
            },
            Event::Act {
                seat: 1,
                action: Action::Check,
            },
            Event::Act {
                seat: 0,
                action: Action::RaiseTo(8),
            },
        ];
        v.players[1].stack = 194;
        v.players[1].street_committed = 0;
        v.players[0].stack = 186;
        v.players[0].street_committed = 8;
        v.legal = Some(LegalActions {
            fold: true,
            check: false,
            call: Some(8),
            min_raise_to: Some(16),
            max_raise_to: Some(194),
            short_all_in_to: None,
        });
        xr_bot.decide(&v).unwrap()
    };

    // Set of Tens (`Td Tc`) check-raises for value consistently.
    assert!(matches!(flop_xr_view(["Td", "Tc"], 1), Action::RaiseTo(_)));
    // Nut-flush + royal gutshot draw (`As Qh` on `Js Ts 4s`) mixes semi-bluff check-raises and calls!
    let semi_xr_count = (0..60)
        .filter(|&i| matches!(flop_xr_view(["As", "Qh"], i), Action::RaiseTo(_)))
        .count();
    assert!(
        (8..=50).contains(&semi_xr_count),
        "expected mixed semi-bluff check-raises with nut-flush+gutshot draw, got {semi_xr_count}/60"
    );
}

#[test]
fn adaptive_bot_adapts_to_opponent_aggression_and_fold_rates_via_player_view() {
    // Helper to synthesize completed hand summaries observed purely via `PlayerView`.
    let completed_hand = |opp_postflop_bet: bool, opp_response_to_hero_bet: Option<Action>| {
        let mut v = river_spot(["Kc", "Kd"], ["2c", "7d", "9h", "Jc", "3s"], 0, 20);
        v.street = Street::Complete;
        v.legal = None;
        let mut hist = vec![
            Event::Blind { seat: 0, amount: 1 },
            Event::Blind { seat: 1, amount: 2 },
            Event::Act {
                seat: 0,
                action: Action::RaiseTo(6),
            },
            Event::Act {
                seat: 1,
                action: Action::Call,
            },
            Event::Board {
                street: Street::Flop,
                cards: cards(&["2c", "7d", "9h"]),
            },
        ];
        if opp_postflop_bet {
            hist.push(Event::Act {
                seat: 1,
                action: Action::RaiseTo(8),
            });
            hist.push(Event::Act {
                seat: 0,
                action: Action::Call,
            });
        } else {
            hist.push(Event::Act {
                seat: 1,
                action: Action::Check,
            });
            hist.push(Event::Act {
                seat: 0,
                action: Action::Check,
            });
        }
        hist.push(Event::Board {
            street: Street::River,
            cards: cards(&["2c", "7d", "9h", "Jc", "3s"]),
        });
        if opp_postflop_bet {
            hist.push(Event::Act {
                seat: 1,
                action: Action::RaiseTo(16),
            });
            hist.push(Event::Act {
                seat: 0,
                action: Action::Fold,
            });
        } else if let Some(resp) = opp_response_to_hero_bet {
            hist.push(Event::Act {
                seat: 1,
                action: Action::Check,
            });
            hist.push(Event::Act {
                seat: 0,
                action: Action::RaiseTo(12),
            });
            hist.push(Event::Act {
                seat: 1,
                action: resp,
            });
        }
        v.history = hist;
        v
    };

    let mut vs_station = AdaptiveBot::seeded(500);
    let mut vs_overfolder = AdaptiveBot::seeded(500);
    let mut gto_vs_station = GtoProxyBot::new(500);
    let mut gto_vs_overfolder = GtoProxyBot::new(500);

    for _ in 0..20 {
        let station_hand = completed_hand(false, Some(Action::Call));
        let folder_hand = completed_hand(false, Some(Action::Fold));
        vs_station.finish_hand(&station_hand).unwrap();
        vs_overfolder.finish_hand(&folder_hand).unwrap();
        gto_vs_station.finish_hand(&station_hand).unwrap();
        gto_vs_overfolder.finish_hand(&folder_hand).unwrap();
    }

    assert!(vs_station.seat_summary(1).fold_to_river_bet < 0.20);
    assert!(vs_overfolder.seat_summary(1).fold_to_river_bet > 0.75);

    // 1. River bluff adaptation with missed King-high holding the nut-flush blocker (`Ks 4c` on `2s 7s 8h Jc As`):
    let bluff_spot = river_spot(["Ks", "4c"], ["2s", "7s", "8h", "Jc", "As"], 0, 24);
    let count_bluffs = |bot: &mut dyn Agent, n: usize| -> usize {
        (1..=n)
            .filter(|&h| {
                bot.start_hand(h + 30).unwrap();
                matches!(bot.decide(&bluff_spot).unwrap(), Action::RaiseTo(_))
            })
            .count()
    };

    let station_bluffs = count_bluffs(&mut vs_station, 80);
    let folder_bluffs = count_bluffs(&mut vs_overfolder, 80);
    let gto_a = count_bluffs(&mut gto_vs_station, 80);
    let gto_b = count_bluffs(&mut gto_vs_overfolder, 80);

    assert_eq!(
        station_bluffs, 0,
        "AdaptiveBot must stop river bluffing against a pure Calling Station"
    );
    assert!(
        folder_bluffs >= 45,
        "AdaptiveBot must bluff aggressively against a confirmed River Overfolder: got {folder_bluffs}/80"
    );
    assert_eq!(
        gto_a, gto_b,
        "GtoProxyBot must stay invariant to opponent leaks ({gto_a} vs {gto_b})"
    );
    assert!(
        (15..=60).contains(&gto_a),
        "GtoProxyBot should bluff at a balanced non-zero, non-100% rate: got {gto_a}/80"
    );

    // 2. Bluff-catching / fold adaptation against Maniac vs Passive Nit:
    let mut vs_maniac = AdaptiveBot::seeded(600);
    let mut vs_nit = AdaptiveBot::seeded(600);
    for _ in 0..22 {
        vs_maniac.finish_hand(&completed_hand(true, None)).unwrap();
        vs_nit
            .finish_hand(&completed_hand(false, Some(Action::Fold)))
            .unwrap();
    }
    assert!(
        vs_maniac.seat_summary(1).postflop_aggression
            > vs_nit.seat_summary(1).postflop_aggression + 0.40
    );

    // Marginal bluff-catcher (`2h 4c` bottom pair on `2c 7d 9h Jd Ks`) facing a pot-sized 24-chip bet:
    let catch_spot = river_spot(["2h", "4c"], ["2c", "7d", "9h", "Jd", "Ks"], 24, 24);
    vs_maniac.start_hand(30).unwrap();
    vs_nit.start_hand(30).unwrap();
    assert_eq!(
        vs_maniac.decide(&catch_spot).unwrap(),
        Action::Call,
        "AdaptiveBot should bluff-catch wider against a hyper-aggressive bettor"
    );
    assert_eq!(
        vs_nit.decide(&catch_spot).unwrap(),
        Action::Fold,
        "AdaptiveBot should fold marginal bluff-catchers when a passive nit bets big"
    );

    // 3. Sliding-window adaptation when an opponent switches mid-session (`window_hands = 12`):
    let mut windowed = AdaptiveBot::new(AdaptiveConfig {
        seed: 700,
        window_hands: 12,
        min_observations: 4,
        ..AdaptiveConfig::default()
    });
    for _ in 0..15 {
        windowed
            .finish_hand(&completed_hand(false, Some(Action::Call)))
            .unwrap();
    }
    assert!(windowed.seat_summary(1).fold_to_river_bet < 0.22);
    for _ in 0..15 {
        windowed
            .finish_hand(&completed_hand(false, Some(Action::Fold)))
            .unwrap();
    }
    assert!(
        windowed.seat_summary(1).fold_to_river_bet > 0.72,
        "sliding window must evict stale Station hands and detect new Overfolder regime"
    );
}

#[test]
fn adaptive_bot_wins_against_current_6max_scripted_field() {
    // Seat-rotated 6-max evaluation against CURRENT_FIELD (Station, Overfolder, Solid, Adaptive, Tight).
    let mut total_delta_chips: i64 = 0;
    let mut total_hands: usize = 0;

    for seed in 1..=12u64 {
        for hero_seat in 0..6usize {
            let mut session = Session::new(6, seed * 100 + hero_seat as u64).unwrap();
            let mut field_idx = 0usize;
            let mut agents: Vec<Box<dyn Agent>> = (0..6)
                .map(|seat| {
                    if seat == hero_seat {
                        Box::new(AdaptiveBot::seeded(seed))
                    } else {
                        let style = CURRENT_FIELD[field_idx % CURRENT_FIELD.len()];
                        field_idx += 1;
                        style.agent()
                    }
                })
                .collect();

            for _ in 0..35 {
                let played = session.next_hand(&mut agents).unwrap();
                assert!(played.record.decisions.iter().all(|d| d.error.is_none()));
                total_hands += 1;
            }
            let final_stack = session.stacks[hero_seat] as i64;
            let invested = 200 + session.rebuys[hero_seat] as i64;
            total_delta_chips += final_stack - invested;
        }
    }

    // `total_hands` = 12 * 6 * 35 = 2,520 hands (BB = 2 chips).
    let bb_per_100 = (total_delta_chips as f64 / 2.0) / (total_hands as f64 / 100.0);
    assert!(
        bb_per_100 > 5.0,
        "expected AdaptiveBot to solidly beat CURRENT_FIELD over 2,520 seat-rotated hands, got {bb_per_100:.2} bb/100"
    );
}

#[test]
fn legal_actions_and_configs_hold_across_all_edge_cases() {
    // 1. Config validation & serde round-trips for CLI/catalog readiness.
    let spec = SwitchingSpec::gradual(
        Style::Station,
        Archetype::AdaptiveBot(AdaptiveConfig::seeded(17)),
        DEFAULT_SWITCH_HAND,
        20,
        99,
    );
    assert_eq!(spec.label(), "station->adaptive_bot@40+20");
    assert!(spec.describe().contains("40"));
    let seat_spec = SeatSpec::Switching(spec);
    assert!(seat_spec.validate().is_ok());
    let json = serde_json::to_string(&seat_spec).unwrap();
    let decoded: SeatSpec = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, seat_spec);

    assert!(AdaptiveConfig::default().validate().is_ok());
    assert!(
        AdaptiveConfig {
            adaptation_strength: 1.5,
            ..AdaptiveConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        AdaptiveConfig {
            equity_samples: 0,
            ..AdaptiveConfig::default()
        }
        .validate()
        .is_err()
    );

    // 2. Randomized stress test across weird short stacks, all-ins, 2..=6 seats, and mixed bots.
    let stack_profiles: &[&[Chips]] = &[
        &[1, 2],
        &[2, 3, 5],
        &[1, 1, 200, 200],
        &[3, 7, 15, 40, 200],
        &[2, 4, 6, 12, 35, 200],
    ];
    for (idx, stacks) in stack_profiles.iter().enumerate() {
        for seed in 0..40u64 {
            let n = stacks.len();
            let mut agents: Vec<Box<dyn Agent>> = (0..n)
                .map(|s| -> Box<dyn Agent> {
                    match (s + idx) % 5 {
                        0 => Box::new(AdaptiveBot::seeded(seed + s as u64)),
                        1 => Box::new(GtoProxyBot::new(seed + 100 + s as u64)),
                        2 => Box::new(SwitchingBot::station_to_overfolder(5, seed)),
                        3 => Box::new(SwitchingBot::tight_to_aggressive(3, seed)),
                        _ => Box::new(Scripted::Random(Rng(seed ^ s as u64))),
                    }
                })
                .collect();
            let played = play(
                Rules::default(),
                stacks.to_vec(),
                (seed as usize) % n,
                seed + 5000,
                &mut agents,
            )
            .unwrap();
            assert!(
                played.record.decisions.iter().all(|d| d.error.is_none()),
                "illegal action or error on stacks={stacks:?} seed={seed}: {:?}",
                played.record.decisions
            );
            replay(&played.record).unwrap();
        }
    }

    // 3. Explicit synthetic `LegalActions` edge cases:
    // (a) Non-reopened TDA short all-in: facing a call where NO raise is legal at all.
    let mut locked = river_spot(["Ac", "Ad"], ["As", "Ah", "Kd", "Qc", "2s"], 6, 30);
    locked.legal = Some(LegalActions {
        fold: true,
        check: false,
        call: Some(6),
        min_raise_to: None,
        max_raise_to: None,
        short_all_in_to: None,
    });
    let mut bot = AdaptiveBot::seeded(1);
    let act = bot.decide(&locked).unwrap();
    assert_eq!(
        act,
        Action::Call,
        "quads with locked raises must legally Call"
    );
    assert!(locked.legal.as_ref().unwrap().accepts(act));

    // (b) Only `short_all_in_to` available with a monster hand.
    let mut short_jam = locked.clone();
    short_jam.players[0].stack = 9;
    short_jam.legal = Some(LegalActions {
        fold: true,
        check: false,
        call: Some(6),
        min_raise_to: None,
        max_raise_to: None,
        short_all_in_to: Some(9),
    });
    let act_jam = bot.decide(&short_jam).unwrap();
    assert_eq!(act_jam, Action::RaiseTo(9));
    assert!(short_jam.legal.as_ref().unwrap().accepts(act_jam));

    // (c) `check == true` with zero raise options (everyone else all-in or capped) and cleared history.
    let mut check_only = locked.clone();
    check_only.history.clear();
    check_only.legal = Some(LegalActions {
        fold: true,
        check: true,
        call: None,
        min_raise_to: None,
        max_raise_to: None,
        short_all_in_to: None,
    });
    let act_chk = bot.decide(&check_only).unwrap();
    assert_eq!(act_chk, Action::Check);

    // (d) `legal == None` returns an error cleanly for both `AdaptiveBot` and `SwitchingBot`.
    let mut not_acting = check_only;
    not_acting.legal = None;
    assert!(bot.decide(&not_acting).is_err());
    assert!(SwitchingBot::default_test_err(&not_acting));
}

trait SwitchingErrExt {
    fn default_test_err(v: &PlayerView) -> bool;
}
impl SwitchingErrExt for SwitchingBot {
    fn default_test_err(v: &PlayerView) -> bool {
        let mut b = SwitchingBot::new(Style::Station, Style::Overfolder, SwitchConfig::default());
        b.decide(v).is_err()
    }
}

#[test]
fn cli_seat_spec_parser_handles_static_abrupt_and_gradual_switching_specs() {
    let (seat, abrupt) = SeatSpec::parse_cli("1:station->overfolder@40", 777).unwrap();
    assert_eq!(seat, 1);
    assert_eq!(abrupt.label(), "station->overfolder@40");

    let (seat60, abrupt60) = SeatSpec::parse_cli("1:tight->aggressive@60", 777).unwrap();
    assert_eq!(seat60, 1);
    assert_eq!(abrupt60.label(), "tight->aggressive@60");

    let (seat_grad, gradual) = SeatSpec::parse_cli("5:tight->adaptive_bot@60+20", 777).unwrap();
    assert_eq!(seat_grad, 5);
    assert_eq!(gradual.label(), "tight->adaptive_bot@60+20");

    let (seat_static, gto) = SeatSpec::parse_cli("4:gto_proxy", 777).unwrap();
    assert_eq!(seat_static, 4);
    assert_eq!(gto.label(), "gto_proxy");

    // Deterministic seeding from (session_seed, seat).
    assert_eq!(
        SeatSpec::parse_cli("5:tight->adaptive_bot@60+20", 777).unwrap(),
        SeatSpec::parse_cli("5:tight->adaptive_bot@60+20", 777).unwrap()
    );
    assert_ne!(
        SeatSpec::parse_cli("5:tight->adaptive_bot@60+20", 777).unwrap(),
        SeatSpec::parse_cli("5:tight->adaptive_bot@60+20", 778).unwrap()
    );

    assert!(SeatSpec::parse_cli("bad_spec", 1).is_err());
    assert!(SeatSpec::parse_cli("x:station", 1).is_err());
    assert!(SeatSpec::parse_cli("1:station@40", 1).is_err());
    assert!(SeatSpec::parse_cli("1:station->unknown@40", 1).is_err());
    assert!(SeatSpec::parse_cli("1:station->overfolder@abc", 1).is_err());
    assert!(SeatSpec::parse_cli("1:station->overfolder@40+xyz", 1).is_err());
}

#[test]
fn analyze_grades_switching_and_adaptive_seat_specs_with_varied_field_across_120_hands() {
    use poker_lab::{
        analyze,
        openrouter::{Config, Opponents},
        opponents::Variation,
        river,
    };
    // 1. Full 120-hand 6-max Phase 1 study lineup (abrupt + gradual SwitchingBots + varied field):
    // verifies all 6 twenty-hand segments and exact river grading across pre- and post-switch hands.
    let mut config = Config {
        model: "test/model".into(),
        seats: 6,
        model_seat: 0,
        hands: 120,
        seed: 3_000_001,
        opponents: Opponents::Mixed,
        opponent_field: vec![
            Style::Station,
            Style::Loose,
            Style::Solid,
            Style::Adaptive,
            Style::Tight,
        ],
        opponent_variation: Variation {
            personalities: true,
            mixing: 0.1,
            random_field: false,
        },
        reset_stacks: true,
        ..Config::default()
    };
    config.seat_specs.insert(
        1,
        SeatSpec::Switching(SwitchingSpec::station_to_overfolder(40, 42)),
    );
    config.seat_specs.insert(
        2,
        SeatSpec::Switching(SwitchingSpec::gradual(
            Style::Tight,
            Style::Aggressive,
            60,
            20,
            99,
        )),
    );
    config.validate().unwrap();

    let specs = config.effective_seat_specs();
    assert!(specs[0].is_none());
    assert!(specs[1..].iter().all(Option::is_some));

    let mut agents: Vec<Box<dyn Agent>> = specs
        .iter()
        .map(|spec| {
            spec.as_ref()
                .map_or_else(|| Style::Solid.agent(), SeatSpec::agent)
        })
        .collect();
    let mut session = Session::new(6, config.seed).unwrap();
    session.reset_stacks = true;
    let records: Vec<Record> = (0..config.hands)
        .map(|_| session.next_hand(&mut agents).unwrap().record)
        .collect();

    let dir = std::env::temp_dir().join(format!(
        "poker-lab-switching-analyze-120-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    poker_lab::private_fs::create_dir(&dir).unwrap();
    let lines: Vec<String> = records
        .iter()
        .map(|r| serde_json::to_string(r).unwrap())
        .collect();
    std::fs::write(dir.join("evaluator.jsonl"), lines.join("\n") + "\n").unwrap();
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::json!({ "config": serde_json::to_value(&config).unwrap() }).to_string(),
    )
    .unwrap();

    let report = analyze::directory_graded(&dir, true, false).unwrap();
    assert_eq!(report["river_grade_errors"], serde_json::json!([]));
    let model = &report["model_style_by_condition"][0];
    assert!(model["river_graded"].as_u64().unwrap() > 0);
    let win_row = report["win_rates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["label"] == "test/model")
        .unwrap();
    assert_eq!(win_row["by_segment"].as_array().unwrap().len(), 6);
    let _ = std::fs::remove_dir_all(&dir);

    // 2. River + Turn grading (`--turn` and `--decisions --turn`) with `SwitchingBot`,
    // `AdaptiveBot`, and `GtoProxy` seats on a compact 3-player session so debug `cargo test` stays fast.
    let mut turn_cfg = Config {
        model: "test/model".into(),
        seats: 3,
        model_seat: 0,
        hands: 12,
        seed: 3_000_002,
        opponents: Opponents::Mixed,
        reset_stacks: true,
        ..Config::default()
    };
    turn_cfg.seat_specs.insert(
        1,
        SeatSpec::Switching(SwitchingSpec::gradual(
            Style::Station,
            Archetype::AdaptiveBot(AdaptiveConfig {
                seed: 77,
                equity_samples: 12,
                ..AdaptiveConfig::default()
            }),
            4,
            4,
            77,
        )),
    );
    turn_cfg
        .seat_specs
        .insert(2, SeatSpec::Static(Archetype::GtoProxy { seed: 123 }));
    turn_cfg.validate().unwrap();
    let turn_specs = turn_cfg.effective_seat_specs();
    let mut turn_agents: Vec<Box<dyn Agent>> = turn_specs
        .iter()
        .map(|spec| {
            spec.as_ref().map_or_else(
                || Box::new(Scripted::Caller) as Box<dyn Agent>,
                SeatSpec::agent,
            )
        })
        .collect();
    let mut turn_session = Session::new(3, turn_cfg.seed).unwrap();
    turn_session.reset_stacks = true;
    let turn_records: Vec<Record> = (0..turn_cfg.hands)
        .map(|_| turn_session.next_hand(&mut turn_agents).unwrap().record)
        .collect();

    let grades = river::grade_session_specs(&turn_records, &turn_specs, &[0], true).unwrap();
    assert!(grades.iter().any(|g| g.street == Street::River));
    assert!(grades.iter().any(|g| g.street == Street::Turn));
    assert!(grades.iter().all(|g| g.best_value + 1e-9 >= g.chosen_value));

    let turn_dir = std::env::temp_dir().join(format!(
        "poker-lab-switching-analyze-turn-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    poker_lab::private_fs::create_dir(&turn_dir).unwrap();
    let turn_lines: Vec<String> = turn_records
        .iter()
        .map(|r| serde_json::to_string(r).unwrap())
        .collect();
    std::fs::write(
        turn_dir.join("evaluator.jsonl"),
        turn_lines.join("\n") + "\n",
    )
    .unwrap();
    std::fs::write(
        turn_dir.join("manifest.json"),
        serde_json::json!({ "config": serde_json::to_value(&turn_cfg).unwrap() }).to_string(),
    )
    .unwrap();

    let turn_report = analyze::directory_graded(&turn_dir, true, true).unwrap();
    assert_eq!(turn_report["river_grade_errors"], serde_json::json!([]));
    let turn_model = &turn_report["model_style_by_condition"][0];
    assert!(turn_model["river_graded"].as_u64().unwrap() > 0);
    assert!(turn_model["turn_graded"].as_u64().unwrap() > 0);

    let rows = analyze::decisions_with_turn(&turn_dir, true).unwrap();
    assert!(rows.iter().any(|r| r["river"].is_object()));
    assert!(rows.iter().any(|r| r["turn"].is_object()));
    let _ = std::fs::remove_dir_all(&turn_dir);
}
