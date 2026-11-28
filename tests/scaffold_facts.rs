// ABOUTME: Unit and integration tests for Phase 2 neuro-symbolic poker facts in src/scaffold.rs.
// ABOUTME: Covers best_five, board_texture, blocker_cards, pricing_and_stacks, and PlayerView isolation.

use poker_lab::{
    cards::Card,
    engine::{Action, Event, Hand, LegalActions, PlayerView, PublicPlayer, Rules, Street},
    scaffold::{
        BestFive, BlockerCards, BoardTexture, PricingAndStacks, Scaffold, aids, best_five,
        blocker_cards, board_texture, features, pricing_and_stacks,
    },
};

fn card(text: &str) -> Card {
    let b = text.as_bytes();
    assert_eq!(b.len(), 2, "invalid card: {text}");
    let rank = b"23456789TJQKA"
        .iter()
        .position(|c| *c == b[0])
        .unwrap_or_else(|| panic!("invalid rank in {text}")) as u8;
    let suit = b"cdhs"
        .iter()
        .position(|c| *c == b[1])
        .unwrap_or_else(|| panic!("invalid suit in {text}")) as u8;
    Card::try_from(suit * 13 + rank).unwrap()
}

fn cards(list: &[&str]) -> Vec<Card> {
    list.iter().map(|s| card(s)).collect()
}

#[allow(clippy::too_many_arguments)]
fn make_view(
    street: Street,
    hole: [&str; 2],
    board: &[&str],
    pot: u64,
    seat: usize,
    button: usize,
    players: Vec<PublicPlayer>,
    legal: Option<LegalActions>,
    bb: u64,
) -> PlayerView {
    PlayerView {
        protocol: 1,
        seat,
        button,
        street,
        hole: [card(hole[0]), card(hole[1])],
        board: cards(board),
        pot,
        players,
        history: vec![
            Event::Blind {
                seat: (button + 1) % 2,
                amount: bb / 2,
            },
            Event::Blind {
                seat: button,
                amount: bb,
            },
        ],
        legal,
    }
}

#[test]
fn wheel_straight_and_steel_wheel_best_five() {
    // Classic A-2-3-4-5 wheel straight with higher side cards that must not confuse evaluation.
    let bf = best_five(
        [card("Ad"), card("5c")],
        &cards(&["2h", "3s", "4d", "Kh", "Qc"]),
    )
    .unwrap();
    assert_eq!(bf.category, "straight");
    assert!(bf.is_wheel);
    assert_eq!(bf.cards, ["5c", "4d", "3s", "2h", "Ad"]);
    assert_eq!(bf.primary_ranks, vec!["5"]);
    assert!(bf.kickers.is_empty());
    assert_eq!(bf.hole_cards_used, 2);
    assert!(!bf.board_plays);
    assert!(bf.description.contains("wheel A-2-3-4-5"));

    // Steel wheel (A-2-3-4-5 straight flush) beats an Ace-high flush of the same suit.
    let steel = best_five(
        [card("As"), card("5s")],
        &cards(&["2s", "3s", "4s", "Ks", "Qc"]),
    )
    .unwrap();
    assert_eq!(steel.category, "straight_flush");
    assert!(steel.is_wheel);
    assert_eq!(steel.cards, ["5s", "4s", "3s", "2s", "As"]);
    assert_eq!(steel.primary_ranks, vec!["5"]);
    assert!(steel.description.contains("steel wheel A-2-3-4-5"));

    // Six-high straight strictly beats wheel when A-2-3-4-5-6 are all present.
    let six_high = best_five(
        [card("Ad"), card("6h")],
        &cards(&["2c", "3d", "4h", "5s", "9c"]),
    )
    .unwrap();
    assert_eq!(six_high.category, "straight");
    assert!(!six_high.is_wheel);
    assert_eq!(six_high.cards, ["6h", "5s", "4h", "3d", "2c"]);
    assert_eq!(six_high.primary_ranks, vec!["6"]);
    assert_eq!(six_high.hole_cards_used, 1);
}

#[test]
fn broadway_straight_and_royal_flush_best_five() {
    let broadway = best_five(
        [card("As"), card("Kd")],
        &cards(&["Qc", "Jh", "Ts", "7d", "2c"]),
    )
    .unwrap();
    assert_eq!(broadway.category, "straight");
    assert!(!broadway.is_wheel);
    assert_eq!(broadway.cards, ["As", "Kd", "Qc", "Jh", "Ts"]);
    assert_eq!(broadway.primary_ranks, vec!["A"]);
    assert_eq!(broadway.hole_cards_used, 2);
    assert!(!broadway.board_plays);
    assert!(broadway.description.contains("broadway A-K-Q-J-T"));

    let royal = best_five(
        [card("Ad"), card("Kd")],
        &cards(&["Qd", "Jd", "Td", "9d", "2c"]),
    )
    .unwrap();
    assert_eq!(royal.category, "straight_flush");
    assert!(!royal.is_wheel);
    assert_eq!(royal.cards, ["Ad", "Kd", "Qd", "Jd", "Td"]);
    assert_eq!(royal.primary_ranks, vec!["A"]);
    assert!(royal.description.contains("royal flush"));
}

#[test]
fn split_and_board_plays_straights() {
    // 5-6-7-8-9 straight on the board; hero holds 9d 2s (board plays, 0 hole cards used).
    let board = cards(&["5c", "6d", "7h", "8s", "9c"]);
    let bf = best_five([card("9d"), card("2s")], &board).unwrap();
    assert_eq!(bf.category, "straight");
    assert!(bf.board_plays);
    assert_eq!(bf.hole_cards_used, 0);
    assert_eq!(bf.cards, ["9c", "8s", "7h", "6d", "5c"]);

    // Hero holds Tc 2s: improves board to T-high straight (1 hole card used, board does not play).
    let improved = best_five([card("Tc"), card("2s")], &board).unwrap();
    assert_eq!(improved.category, "straight");
    assert!(!improved.board_plays);
    assert_eq!(improved.hole_cards_used, 1);
    assert_eq!(improved.cards, ["Tc", "9c", "8s", "7h", "6d"]);
    assert_eq!(improved.primary_ranks, vec!["T"]);

    // Board texture lists completed straight plus open higher and lower windows.
    let tex = board_texture(&board).unwrap();
    let completed = tex
        .straight_windows
        .iter()
        .find(|w| w.window == "5-6-7-8-9")
        .unwrap();
    assert_eq!(completed.status, "completed");
    assert!(completed.missing_ranks.is_empty());
    assert_eq!(tex.straight_windows[0].window, "7-8-9-T-J");
    assert_eq!(tex.straight_windows[0].missing_ranks, vec!["T", "J"]);

    // Blockers on 5-6-7-8-9: J or T blocks top straight; 4 does NOT block any winning straight.
    let blk_t = blocker_cards([card("Td"), card("2c")], &board).unwrap();
    assert!(blk_t.blocks_top_straight);
    assert_eq!(blk_t.top_straight_window.as_deref(), Some("7-8-9-T-J"));
    assert_eq!(blk_t.top_straight_blocker_cards, vec!["Td"]);
    assert!(blk_t.blocks_one_card_straight);

    let blk_4 = blocker_cards([card("4d"), card("2c")], &board).unwrap();
    assert!(!blk_4.blocks_top_straight);
    assert!(!blk_4.blocks_one_card_straight);

    // Broadway completed on board: no open straight can beat it.
    let broadway_board = cards(&["Ts", "Jd", "Qh", "Kc", "As"]);
    let blk_broadway = blocker_cards([card("9c"), card("8d")], &broadway_board).unwrap();
    assert!(!blk_broadway.blocks_top_straight);
    assert!(blk_broadway.top_straight_window.is_none());
    assert!(!blk_broadway.blocks_one_card_straight);
}

#[test]
fn flushes_suit_textures_and_nut_flush_blockers() {
    // 6 spades available: best_five must pick the top 5 spades and exclude 3s.
    let flush_board = cards(&["As", "9s", "7s", "4s", "2c"]);
    let bf = best_five([card("Ks"), card("3s")], &flush_board).unwrap();
    assert_eq!(bf.category, "flush");
    assert_eq!(bf.cards, ["As", "Ks", "9s", "7s", "4s"]);
    assert_eq!(bf.primary_ranks, vec!["A"]);
    assert_eq!(bf.kickers, vec!["K", "9", "7", "4"]);
    assert_eq!(bf.hole_cards_used, 1);
    assert!(!bf.board_plays);

    // Four-flush river texture.
    let tex = board_texture(&flush_board).unwrap();
    assert_eq!(tex.suit_counts.s, 4);
    assert_eq!(tex.suit_counts.c, 1);
    assert_eq!(tex.suit_counts.flush_suit.as_deref(), Some("s"));
    assert_eq!(tex.suit_counts.texture, "four_flush");
    assert!(tex.suit_counts.four_to_a_flush);
    assert!(tex.suit_counts.flush_possible);
    assert!(!tex.suit_counts.flush_draw);
    assert!(!tex.suit_counts.monotone);
    assert!(!tex.suit_counts.rainbow);

    // Ace of spades is on the board -> King of spades IS the nut flush blocker!
    let blk_ks = blocker_cards([card("Ks"), card("2d")], &flush_board).unwrap();
    assert!(blk_ks.blocks_nut_flush);
    assert!(!blk_ks.blocks_second_nut_flush);
    assert!(blk_ks.blocks_ace_or_king_flush);
    assert_eq!(blk_ks.flush_blocker_cards, vec!["Ks"]);

    // 3-heart board without Ace of hearts: Ah blocks nut flush; Kh blocks second-nut + A/K flush.
    let three_hearts = cards(&["Qh", "9h", "4h", "2c", "7d"]);
    let blk_ah = blocker_cards([card("Ah"), card("3c")], &three_hearts).unwrap();
    assert!(blk_ah.blocks_nut_flush);
    assert!(!blk_ah.blocks_second_nut_flush);
    assert!(blk_ah.blocks_ace_or_king_flush);
    assert_eq!(blk_ah.flush_blocker_cards, vec!["Ah"]);

    let blk_kh = blocker_cards([card("Kh"), card("3c")], &three_hearts).unwrap();
    assert!(!blk_kh.blocks_nut_flush);
    assert!(blk_kh.blocks_second_nut_flush);
    assert!(blk_kh.blocks_ace_or_king_flush);
    assert_eq!(blk_kh.flush_blocker_cards, vec!["Kh"]);

    // Non-3-suited board: Ace of hearts is not a flush blocker on a 2-heart board.
    let two_hearts = cards(&["Qh", "9h", "4c", "2d", "7s"]);
    let blk_none = blocker_cards([card("Ah"), card("Kh")], &two_hearts).unwrap();
    assert!(!blk_none.blocks_nut_flush);
    assert!(!blk_none.blocks_second_nut_flush);
    assert!(!blk_none.blocks_ace_or_king_flush);
    assert!(blk_none.flush_blocker_cards.is_empty());

    // Monotone, rainbow, flush_draw, and no_flush textures.
    let mono_flop = board_texture(&cards(&["Ah", "9h", "4h"])).unwrap();
    assert!(mono_flop.suit_counts.monotone);
    assert!(mono_flop.suit_counts.flush_possible);
    assert!(mono_flop.suit_counts.flush_draw);
    assert_eq!(mono_flop.suit_counts.texture, "monotone");

    let rainbow_flop = board_texture(&cards(&["As", "Kd", "7c"])).unwrap();
    assert!(rainbow_flop.suit_counts.rainbow);
    assert!(!rainbow_flop.suit_counts.flush_draw);
    assert!(!rainbow_flop.suit_counts.flush_possible);
    assert_eq!(rainbow_flop.suit_counts.texture, "rainbow");
    assert!(rainbow_flop.straight_windows.is_empty());

    let two_tone_flop = board_texture(&cards(&["As", "Ks", "7c"])).unwrap();
    assert!(two_tone_flop.suit_counts.flush_draw);
    assert!(!two_tone_flop.suit_counts.flush_possible);
    assert_eq!(two_tone_flop.suit_counts.texture, "flush_draw");

    let dry_river = board_texture(&cards(&["As", "Ks", "7c", "7d", "2h"])).unwrap();
    assert!(!dry_river.suit_counts.flush_draw);
    assert!(!dry_river.suit_counts.flush_possible);
    assert!(!dry_river.suit_counts.rainbow);
    assert_eq!(dry_river.suit_counts.texture, "no_flush");
}

#[test]
fn paired_trips_full_house_quads_and_pair_blockers() {
    // Paired board with top-pair blocker and board-pair blocker.
    let paired_board = cards(&["Ks", "Kd", "9c", "4h", "2d"]);
    let tex_paired = board_texture(&paired_board).unwrap();
    assert!(tex_paired.paired_board);
    assert!(!tex_paired.trips_or_quads_on_board);

    let blk_k = blocker_cards([card("Kh"), card("Ac")], &paired_board).unwrap();
    assert!(blk_k.blocks_top_pair_or_set);
    assert_eq!(blk_k.top_pair_blocker_cards, vec!["Kh"]);
    assert!(blk_k.blocks_board_pair_or_trips);

    // Trips on board -> both paired_board and trips_or_quads_on_board are true.
    let trips_board = cards(&["8s", "8d", "8c", "9s", "9d"]);
    let tex_trips = board_texture(&trips_board).unwrap();
    assert!(tex_trips.paired_board);
    assert!(tex_trips.trips_or_quads_on_board);

    // Hero holds 9h 2c -> upgrades 88899 board full house to Nines full of Eights!
    let fh = best_five([card("9h"), card("2c")], &trips_board).unwrap();
    assert_eq!(fh.category, "full_house");
    assert_eq!(fh.primary_ranks, vec!["9", "8"]);
    assert_eq!(fh.description, "full_house, Nines full of Eights");
    assert_eq!(fh.hole_cards_used, 1);
    assert!(!fh.board_plays);

    // Quads on board with Ace kicker in hand.
    let quads_board = cards(&["7c", "7d", "7h", "7s", "4c"]);
    let tex_quads = board_texture(&quads_board).unwrap();
    assert!(tex_quads.paired_board);
    assert!(tex_quads.trips_or_quads_on_board);

    let quads = best_five([card("As"), card("2d")], &quads_board).unwrap();
    assert_eq!(quads.category, "four_of_a_kind");
    assert_eq!(quads.cards, ["7s", "7h", "7d", "7c", "As"]);
    assert_eq!(quads.primary_ranks, vec!["7"]);
    assert_eq!(quads.kickers, vec!["A"]);
    assert_eq!(quads.hole_cards_used, 1);
    assert!(!quads.board_plays);

    // Counterfeited pocket pair on a higher two-pair + Ace board -> board plays.
    let cf_board = cards(&["Ks", "Kd", "9c", "9s", "Ah"]);
    let cf = best_five([card("7c"), card("7d")], &cf_board).unwrap();
    assert_eq!(cf.category, "two_pair");
    assert!(cf.board_plays);
    assert_eq!(cf.hole_cards_used, 0);
    assert_eq!(cf.primary_ranks, vec!["K", "9"]);
    assert_eq!(cf.kickers, vec!["A"]);
}

#[test]
fn short_stack_all_in_effective_stacks_and_pricing() {
    // 4-handed flop (bb = 2):
    // Seat 0 (hero, button): 100 chips behind, 0 street_committed -> 50.0 bb total.
    // Seat 1 (SB): all-in this street for 14 chips (stack = 0, street_committed = 14) -> 7.0 bb eff.
    // Seat 2 (BB): 240 chips behind, 14 street_committed -> 127.0 bb total -> 50.0 bb eff vs hero.
    // Seat 3 (UTG): folded -> excluded from effective_bb_by_seat.
    let view = make_view(
        Street::Flop,
        ["Ah", "Kd"],
        &["Qs", "Jh", "2c"],
        40,
        0,
        0,
        vec![
            PublicPlayer {
                seat: 0,
                stack: 100,
                committed: 6,
                street_committed: 0,
                folded: false,
            },
            PublicPlayer {
                seat: 1,
                stack: 0,
                committed: 20,
                street_committed: 14,
                folded: false,
            },
            PublicPlayer {
                seat: 2,
                stack: 240,
                committed: 20,
                street_committed: 14,
                folded: false,
            },
            PublicPlayer {
                seat: 3,
                stack: 180,
                committed: 2,
                street_committed: 0,
                folded: true,
            },
        ],
        Some(LegalActions {
            fold: true,
            check: false,
            call: Some(14),
            min_raise_to: Some(28),
            max_raise_to: Some(100),
            short_all_in_to: None,
        }),
        2,
    );

    let ps = pricing_and_stacks(&view);
    assert_eq!(ps.call_price_bb, 7.0);
    assert_eq!(ps.effective_bb_by_seat.len(), 2);

    let s1 = &ps.effective_bb_by_seat[0];
    assert_eq!(s1.seat, 1);
    assert_eq!(s1.position, "small_blind");
    assert_eq!(s1.stack_bb, 0.0);
    assert_eq!(s1.effective_bb, 7.0);
    assert!(s1.all_in);

    let s2 = &ps.effective_bb_by_seat[1];
    assert_eq!(s2.seat, 2);
    assert_eq!(s2.position, "big_blind");
    assert_eq!(s2.stack_bb, 120.0);
    assert_eq!(s2.effective_bb, 50.0);
    assert!(!s2.all_in);

    // Pot before call = 40, call = 14 -> pot_after_call = 54.
    // half_pot_raise_to = 0 + 14 + 27 = 41; pot_sized_raise_to = 0 + 14 + 54 = 68.
    let bounds = ps.legal_raise_bounds.unwrap();
    assert_eq!(bounds.min_raise_to, 28);
    assert_eq!(bounds.max_raise_to, 100);
    assert_eq!(bounds.half_pot_raise_to, 41);
    assert_eq!(bounds.pot_sized_raise_to, 68);
    assert!(!bounds.short_all_in_only);

    // Every suggested raise amount must be strictly accepted by LegalActions.
    let legal = view.legal.as_ref().unwrap();
    for amount in [
        bounds.min_raise_to,
        bounds.max_raise_to,
        bounds.half_pot_raise_to,
        bounds.pot_sized_raise_to,
    ] {
        assert!(legal.accepts(Action::RaiseTo(amount)), "illegal {amount}");
    }
}

#[test]
fn legal_raise_bounds_all_modes_including_short_all_in_and_no_raise() {
    // 1. Short all-in only (below full min-raise): legal_raise_bounds reports short_all_in_only = true.
    let short_legal = LegalActions {
        fold: true,
        check: false,
        call: Some(10),
        min_raise_to: None,
        max_raise_to: None,
        short_all_in_to: Some(15),
    };
    let short_view = make_view(
        Street::Turn,
        ["Ac", "Kc"],
        &["Qc", "9d", "4h", "2s"],
        30,
        0,
        0,
        vec![
            PublicPlayer {
                seat: 0,
                stack: 15,
                committed: 10,
                street_committed: 0,
                folded: false,
            },
            PublicPlayer {
                seat: 1,
                stack: 100,
                committed: 20,
                street_committed: 10,
                folded: false,
            },
        ],
        Some(short_legal.clone()),
        2,
    );
    let ps_short = pricing_and_stacks(&short_view);
    let b_short = ps_short.legal_raise_bounds.unwrap();
    assert!(b_short.short_all_in_only);
    assert_eq!(b_short.min_raise_to, 15);
    assert_eq!(b_short.max_raise_to, 15);
    assert_eq!(b_short.half_pot_raise_to, 15);
    assert_eq!(b_short.pot_sized_raise_to, 15);
    assert!(short_legal.accepts(Action::RaiseTo(b_short.pot_sized_raise_to)));

    // 2. Facing an opponent all-in heads-up: raising is illegal -> legal_raise_bounds is None.
    let no_raise_view = make_view(
        Street::River,
        ["Ac", "Kc"],
        &["Qc", "9d", "4h", "2s", "3c"],
        120,
        0,
        0,
        vec![
            PublicPlayer {
                seat: 0,
                stack: 150,
                committed: 20,
                street_committed: 0,
                folded: false,
            },
            PublicPlayer {
                seat: 1,
                stack: 0,
                committed: 100,
                street_committed: 80,
                folded: false,
            },
        ],
        Some(LegalActions {
            fold: true,
            check: false,
            call: Some(80),
            min_raise_to: None,
            max_raise_to: None,
            short_all_in_to: None,
        }),
        2,
    );
    let ps_no_raise = pricing_and_stacks(&no_raise_view);
    assert_eq!(ps_no_raise.call_price_bb, 40.0);
    assert!(ps_no_raise.legal_raise_bounds.is_none());

    // 3. First to act postflop with check option (to_call = 0), pot = 20, clamped when short-stacked.
    let check_view = make_view(
        Street::Flop,
        ["As", "Ad"],
        &["7c", "4d", "2h"],
        20,
        0,
        1,
        vec![
            PublicPlayer {
                seat: 0,
                stack: 16,
                committed: 10,
                street_committed: 0,
                folded: false,
            },
            PublicPlayer {
                seat: 1,
                stack: 100,
                committed: 10,
                street_committed: 0,
                folded: false,
            },
        ],
        Some(LegalActions {
            fold: true,
            check: true,
            call: None,
            min_raise_to: Some(2),
            max_raise_to: Some(16),
            short_all_in_to: None,
        }),
        2,
    );
    let ps_check = pricing_and_stacks(&check_view);
    assert_eq!(ps_check.call_price_bb, 0.0);
    let b_check = ps_check.legal_raise_bounds.unwrap();
    assert_eq!(b_check.min_raise_to, 2);
    assert_eq!(b_check.max_raise_to, 16);
    assert_eq!(b_check.half_pot_raise_to, 10);
    // Full pot would be 20, clamped to max_raise_to = 16.
    assert_eq!(b_check.pot_sized_raise_to, 16);
}

#[test]
fn features_json_contract_and_strict_player_view_isolation() {
    // Play a live engine hand to the flop and verify JSON round-trip of all new typed structs
    // alongside every legacy field.
    let mut hand = Hand::new(Rules::default(), vec![200, 120, 60], 0, 42).unwrap();

    // Preflop: check that pricing_and_stacks is present while postflop-only facts are omitted.
    let pre_actor = hand.actor().unwrap();
    let pre_view = hand.view(pre_actor).unwrap();
    let pre_features = features(&pre_view);
    assert!(pre_features.get("pricing_and_stacks").is_some());
    assert!(pre_features.get("best_five").is_none());
    assert!(pre_features.get("board_texture").is_none());
    assert!(pre_features.get("blocker_cards").is_none());
    let pre_ps: PricingAndStacks =
        serde_json::from_value(pre_features["pricing_and_stacks"].clone()).unwrap();
    assert_eq!(pre_ps.effective_bb_by_seat.len(), 2);

    // Advance preflop by calling/checking until flop.
    while !hand.is_complete() {
        let actor = hand.actor().unwrap();
        let view = hand.view(actor).unwrap();
        if view.street == Street::Flop {
            break;
        }
        let legal = view.legal.unwrap();
        let action = if legal.check {
            Action::Check
        } else {
            Action::Call
        };
        hand.act(actor, action).unwrap();
    }

    let flop_actor = hand.actor().unwrap();
    let flop_view = hand.view(flop_actor).unwrap();
    assert_eq!(flop_view.street, Street::Flop);

    let f = aids(Scaffold::Features, &flop_view).unwrap();
    // Legacy fields preserved.
    for key in [
        "position",
        "in_position_postflop",
        "big_blind",
        "opponents_in_hand",
        "to_call",
        "pot_before_call",
        "pot_odds_required_equity",
        "stack_bb",
        "effective_stack_bb",
        "stack_to_pot_ratio",
        "raises_this_street",
        "last_raiser_this_street",
        "hand",
        "made_hand",
        "draws",
    ] {
        assert!(f.get(key).is_some(), "missing legacy key {key}");
    }

    // New neuro-symbolic fields deserialize cleanly into their typed structs.
    let bf: BestFive = serde_json::from_value(f["best_five"].clone()).unwrap();
    let bt: BoardTexture = serde_json::from_value(f["board_texture"].clone()).unwrap();
    let blk: BlockerCards = serde_json::from_value(f["blocker_cards"].clone()).unwrap();
    let ps: PricingAndStacks = serde_json::from_value(f["pricing_and_stacks"].clone()).unwrap();
    assert_eq!(bf.category, f["made_hand"].as_str().unwrap());
    assert_eq!(
        usize::from(bt.suit_counts.c + bt.suit_counts.d + bt.suit_counts.h + bt.suit_counts.s),
        flop_view.board.len()
    );
    assert_eq!(
        ps.effective_bb_by_seat.len(),
        f["opponents_in_hand"].as_u64().unwrap() as usize
    );
    // Sanity check: blocker cards can only reference hero's own hole cards.
    let own_cards = [flop_view.hole[0].to_string(), flop_view.hole[1].to_string()];
    for c in blk
        .flush_blocker_cards
        .iter()
        .chain(&blk.top_straight_blocker_cards)
        .chain(&blk.top_pair_blocker_cards)
    {
        assert!(own_cards.contains(c), "blocker {c} not in hero hole cards");
    }

    // Cumulative invariant: Equity and Advice include identical features.
    let e = aids(Scaffold::Equity, &flop_view).unwrap();
    let a = aids(Scaffold::Advice, &flop_view).unwrap();
    for key in f.as_object().unwrap().keys() {
        assert_eq!(e[key], f[key], "equity diverged on {key}");
        assert_eq!(a[key], f[key], "advice diverged on {key}");
    }
}
