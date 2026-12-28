//! The reference order of additions for 1 to 64 rows.

use tessera_intel_relu2::testutil::lanes::{Product, four_cards};
use tessera_intel_relu2::testutil::order::{UNIT, UNITS, Unit, cases, row};
use tessera_intel_relu2::testutil::tile::stream;
use tessera_rules as _;

/// Bits of one output for inputs of many sizes.
fn sum(unit: Unit, x: &[f32], w: &[u8]) -> u32 {
    row(unit, x, w).to_bits()
}

/// A row of 1,024 inputs, two thirds of the pairs zero.
fn sparse() -> (Vec<f32>, Vec<u8>) {
    let mut draw = stream(5);
    let mut x = Vec::new();
    for _ in 0..512 {
        let live = draw().is_multiple_of(3);
        for _ in 0..2 {
            let v = draw();
            let bits = (v as u32 & 0x807f_0000) | ((104 + (v >> 40) as u32 % 24) << 23);
            x.push(if live { f32::from_bits(bits) } else { 0.0 });
        }
    }
    let mut w: Vec<u8> = (0..32 * 17).map(|_| (draw() >> 20) as u8).collect();
    w.iter_mut().step_by(17).for_each(|s| *s = 119 + *s % 10);
    (x, w)
}

#[test]
fn every_way_shows() {
    let (x, w) = sparse();
    let ours = sum(UNIT, &x, &w);
    let lines = (0..200).map(|i| {
        let mut w = w.clone();
        w.rotate_left(17 * (i % 32));
        UNITS.map(|unit| sum(unit, &x, &w))
    });
    let lines: Vec<_> = lines.collect();
    assert_eq!(
        lines[0][UNITS.iter().position(|u| *u == UNIT).expect("ours")],
        ours
    );
    for a in 0..UNITS.len() {
        for b in 0..a {
            let apart = lines.iter().any(|l| l[a] != l[b]);
            assert!(apart, "{:?} and {:?} look alike", UNITS[a], UNITS[b]);
        }
    }
}

/// Zeros of either sign do the same.
#[test]
fn zeros_change_nothing() {
    let (mut x, w) = sparse();
    let ours = sum(UNIT, &x, &w);
    x.iter_mut().filter(|v| **v == 0.0).for_each(|v| *v = -0.0);
    assert_eq!(sum(UNIT, &x, &w), ours);
}

/// Small shapes hold what the shared test promises.
#[test]
fn cases_hold_together() {
    let [up, down] = four_cards(70, true);
    for p in [Product { n: 32, ..up }, Product { n: 32, ..down }] {
        for case in cases(&p, UNIT) {
            assert_eq!(case.launches.len(), 16);
            for l in &case.launches {
                assert_eq!(l.want.len(), l.fed.ids.len() / 10 * p.outs(), "{}", l.what);
                let some = l.want.iter().any(|v| *v != 0.0);
                assert!(some && l.want.iter().all(|v| v.is_finite()), "{}", l.what);
            }
        }
    }
}
