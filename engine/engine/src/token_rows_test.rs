//! A drafter gets the target's rows, one token on.

use crate::testing::{host_settings, open_target, row};
use crate::{Engine, Hooks, PleConfig, PleRowFormat, PleStore, Row};
use tessera_lower::Knobs;
use tessera_models::mistral5::{Config, Moe, mtp_tap_layer, stepper_host_embed};
use tessera_testkit::{Noise, Scratch, weights};

/// Rows of a piece, with room left in its launch.
const PIECE: u32 = 200;

fn open(dir: &Scratch, lend: bool) -> Engine {
    let mut cfg = Config::mistral5_small();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (2, 512);
    cfg.stack.taps = vec![mtp_tap_layer(&cfg)];
    let (vocab, hidden) = (cfg.stack.vocab as usize, cfg.stack.hidden as usize);
    let path = dir.join("table.f32");
    let value = |i: usize| (i as f32 * 0.37).sin().to_le_bytes();
    std::fs::write(
        &path,
        (0..vocab * hidden).flat_map(value).collect::<Vec<u8>>(),
    )
    .unwrap();
    let table = PleConfig::direct(path, 0, PleRowFormat::F32, vocab, hidden, 64);
    let g = stepper_host_embed::<Moe>(&cfg);
    let mut e = open_target(&g, &weights(&g, &mut Noise(23)), 512, &host_settings());
    e.set_ple(PleStore::open(table).unwrap());
    let mut knobs = Knobs::default();
    knobs
        .parse(&format!("stage:lend={}", u8::from(lend)))
        .unwrap();
    e.set_knobs(&knobs);
    e
}

fn piece(slot: u32, from: u32, len: u32) -> Vec<Row> {
    let token = |i: u32| (i * 7 + slot * 3) % 60;
    (from..from + len).map(|i| row(slot, token(i), i)).collect()
}

/// A drafter's rows, for `rows` and one more token.
fn drafter(e: &mut Engine, rows: &[Row], last: u32, filled: usize) -> Vec<f32> {
    let next = rows[1..].iter().map(|r| r.token).chain([last]);
    let got = e.fill_ple_tokens(&next.collect::<Vec<_>>(), filled);
    let got = got.unwrap().expect("a table");
    assert_eq!(got.shape[0], filled);
    got.floats().unwrap().to_vec()
}

#[test]
fn drafter_shares_rows() {
    let dir = Scratch::new("token-rows");
    let [mut plain, mut lent] = [false, true].map(|lend| open(&dir, lend));
    let (long, more) = (piece(0, 0, PIECE), piece(0, PIECE, PIECE));
    let small = piece(1, 0, 5);
    for e in [&mut plain, &mut lent] {
        e.step_taps_only(&long).unwrap();
    }
    assert!(plain.sent.rows.is_none());
    let filled = lent.sent.rows.as_ref().expect("rows on loan").shape[0];
    assert!(filled >= PIECE as usize);
    let mut same = |rows: &[Row], last, filled, shared| {
        let had = lent.sent.rows.is_some();
        let [want, got] = [&mut plain, &mut lent].map(|e| drafter(e, rows, last, filled));
        assert_eq!(got, want);
        assert_eq!(had && lent.sent.rows.is_none(), shared);
    };
    // Others draft between the slices of the piece.
    same(&small, 9, 8, false);
    same(&more, 9, filled, false);
    same(&long, 9, 4 * filled, false);
    // Drafters round 200 rows up more than their target.
    same(&long, 11, 256, true);
    // Now nothing is left to share.
    same(&long, 12, filled, false);
    for e in [&mut plain, &mut lent] {
        e.step_taps_only(&more).unwrap();
        e.step_taps_only(&small).unwrap();
    }
    let mut same = |rows: &[Row], last| {
        let [want, got] = [&mut plain, &mut lent].map(|e| drafter(e, rows, last, filled));
        assert_eq!(got, want);
    };
    same(&more, 59);
    assert!(lent.sent.rows.is_none());
}

/// Taps do not change with what a loan held before.
#[test]
fn loans_match_taps() {
    let dir = Scratch::new("token-rows-taps");
    let [mut plain, mut lent] = [false, true].map(|lend| open(&dir, lend));
    for (slot, from, len) in [(0, 0, PIECE), (1, 0, 131), (0, PIECE, 17), (1, 131, 2)] {
        let rows = piece(slot, from, len);
        let taps = [&mut plain, &mut lent].map(|e| {
            let taps = e.step_taps_only(&rows).unwrap();
            taps.into_host(e.runner.as_ref(), e.taps.unwrap()).unwrap()
        });
        assert_eq!(taps[0], taps[1]);
    }
}
