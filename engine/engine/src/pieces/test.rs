//! Tests of prompt pieces that look inside the engine.

use crate::Engine;
use crate::testing::{open_target, toy_decoder};
use tessera_engine_hooks::Slicing;
use tessera_lower::Settings;

/// A shorter piece keeps its own time.
#[test]
fn times_by_launched_rows() {
    let (g, w) = toy_decoder(2, 4096, 0);
    let mut e = open_target(&g, &w, 4096, &Settings::default());
    let by = Slicing {
        ms: 30,
        ..Default::default()
    };
    let slices = |e: &mut Engine, rows| e.piece_slices(rows, by).unwrap();
    assert_eq!([2048, 1100].map(|n| slices(&mut e, n)), [7, 7]);
    e.time_piece(2048, 0.356);
    e.time_piece(1100, 0.1);
    // 1,900 rows launch as 2,048, and 1,100 as 1,280.
    let got = [2048, 1900, 1100, 600].map(|n| slices(&mut e, n));
    assert_eq!(got, [12, 12, 4, 7]);
}
