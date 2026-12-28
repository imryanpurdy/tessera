use super::{CostModel, LoadDepth, ProbeHold, SpecLen, batch_chain, prune_batch_depths};
use tessera_engine_comm::{Reader, Writer};

/// A policy of `mode` with prices in microseconds.
fn policy(mode: usize, check: usize, row: usize) -> SpecLen {
    let base = SpecLen::fixed(3)
        .with_cost(CostModel::mtp())
        .with_mtp_seeds();
    base.tuned(&|_, n| match n {
        "draft_mode" => Some(mode),
        "price_check" => Some(check),
        "price_row" => Some(row),
        "price_draft" => Some(600),
        "price_redraft" => Some(500),
        "price_wide" => Some(90),
        "check_us" => Some(6_200),
        "row_us" => Some(450),
        _ => None,
    })
}

const SURE: f32 = -0.01;
const WEAK: f32 = -4.0;

#[test]
fn clocks_change_nothing() {
    for users in [1, 2, 4, 8] {
        let depths = vec![2; users];
        let lps: Vec<Vec<f32>> = (0..users)
            .map(|i| {
                if i % 2 == 0 {
                    vec![SURE; 2]
                } else {
                    vec![WEAK; 2]
                }
            })
            .collect();
        let next: Vec<usize> = (0..users).collect();
        let choose = |specs: &[SpecLen], load: &LoadDepth| {
            let hold = ProbeHold::None;
            (
                prune_batch_depths(specs, &depths, &lps, Some(load), hold),
                batch_chain(specs, &depths, &lps, &next, Some(load)),
                specs[0].more(Some(&lps[0]), 2),
                // Copied drafts and pauses ask for these.
                [1, 4, 16, 64].map(|rows| specs[0].verify_ms(rows)),
                [1, 3].map(|n| specs[0].draft_ms(n)),
            )
        };
        let mut specs = vec![policy(4, 5_600, 490); users];
        let mut load = LoadDepth::new(4);
        let want = choose(&specs, &load);
        // A clock that calls checks of more rows free.
        for _ in 0..50 {
            for rows in 1..=16 {
                load.observe((rows, 1.0));
                specs.iter_mut().for_each(|s| {
                    s.observe_verify(rows as usize, 1.0);
                    s.observe_draft(0.1);
                });
            }
        }
        assert_eq!(choose(&specs, &load), want, "{users} users");
        // Nor what a rank gets after such times.
        let mut w = Writer::default();
        specs[0].encode(&mut w);
        let got = SpecLen::decode(&mut Reader(&w.0)).expect("a policy");
        assert_eq!(got.verify_ms(4), specs[0].verify_ms(4));
        assert!((got.verify_ms(4) - 7.07).abs() < 1e-9);
    }
}

#[test]
fn ranks_get_the_prices() {
    for mode in [3, 4] {
        let sent = policy(mode, 5_600, 490);
        let mut w = Writer::default();
        sent.encode(&mut w);
        let got = SpecLen::decode(&mut Reader(&w.0)).expect("a policy");
        assert_eq!(got.weighs(), mode == 4);
        assert_eq!(got.worth, sent.worth);
        assert!(got.is_adaptive());
        // One word less is not a policy with prices.
        let cut = SpecLen::decode(&mut Reader(&w.0[..w.0.len() - 1]));
        assert!(cut.is_none(), "mode {mode}");
    }
}

#[test]
fn weak_drafts_go_first() {
    let specs = vec![policy(4, 5_600, 490); 4];
    let lps = [vec![SURE; 3], vec![WEAK; 3], vec![SURE; 3], vec![WEAK; 3]];
    let keep = prune_batch_depths(&specs, &[3; 4], &lps, None, ProbeHold::None);
    assert!(keep[0] > keep[1] && keep[2] > keep[3], "{keep:?}");
    let two: Vec<Vec<f32>> = lps.iter().map(|l| l[..1].to_vec()).collect();
    let go = batch_chain(&specs, &[1; 4], &two, &[0, 1, 2, 3], None);
    assert_eq!(go, [0, 2]);
}

#[test]
fn dear_rows_mean_fewer_drafts() {
    let kept = |row| {
        let specs = vec![policy(4, 5_600, row); 4];
        let lps = vec![vec![-0.3; 3]; 4];
        let keep = prune_batch_depths(&specs, &[3; 4], &lps, None, ProbeHold::None);
        keep.iter().sum::<usize>()
    };
    let (cheap, dear) = (kept(50), kept(20_000));
    assert!(cheap == 12 && dear == 0, "{cheap}, {dear}");
}

#[test]
fn padded_sizes_fill_up() {
    // Ten rows cost as twelve, so all twelve are checked.
    let specs = vec![policy(4, 5_600, 490); 4];
    let mut lps = vec![vec![SURE; 2]; 4];
    lps[3] = vec![-0.7; 2];
    let keep = prune_batch_depths(&specs, &[2; 4], &lps, None, ProbeHold::None);
    assert_eq!(keep, [2; 4]);
}

#[test]
fn slow_answers_draft_more() {
    let mut slow = policy(4, 5_600, 490);
    let mut fast = slow.clone();
    for _ in 0..200 {
        slow.note_drafts(&[3]);
        slow.note_check(1, 4, 1);
        fast.note_drafts(&[3]);
        fast.note_check(1, 4, 4);
    }
    let some = (-30..0).map(|i| vec![i as f32 / 10.0; 1]);
    let more = |s: &SpecLen| some.clone().filter(|lp| s.more(Some(lp), 1)).count();
    let (slow, fast) = (more(&slow), more(&fast));
    assert!(slow > fast, "{slow}, {fast}");
}

#[test]
fn modes_have_their_own_prices() {
    let near = |s: &SpecLen, rows, ms: f64| (s.verify_ms(rows) - ms).abs() < 1e-9;
    let (mut three, four) = (policy(3, 5_600, 490), policy(4, 5_600, 490));
    assert!(near(&three, 1, 6.2) && near(&four, 1, 5.6));
    assert!(near(&three, 4, 7.55) && near(&four, 4, 7.07));
    // Mode 3 still learns.
    for _ in 0..9 {
        three.observe_verify(4, 1.0);
    }
    assert!(three.verify_ms(4) < 2.0);
}
