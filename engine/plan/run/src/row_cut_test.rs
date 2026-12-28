//! Joined cuts name every logit from their bar up.

use crate::{Best, join_bars, join_cuts, pack_bars, pack_cuts};
use std::slice::from_ref;
use tessera_testkit::Noise;

/// The logits of `row` from `bar` up.
fn from_bar(row: &[f32], bar: f32) -> Best {
    let mut logits: Vec<(u32, f32)> = (0u32..).zip(row.iter().copied()).collect();
    logits.retain(|c| c.1 >= bar);
    Best { bar, logits }
}

/// The best `keep` logits of a rank's columns.
fn cut(part: &[f32], keep: usize) -> Option<Best> {
    let mut best = part.to_vec();
    best.sort_by(|a, b| b.total_cmp(a));
    Some(from_bar(part, best[keep - 1]))
}

/// Joins the cuts of three ranks, 40 columns each.
fn joined(ranks: &[Vec<Option<Best>>; 3]) -> Vec<Option<Best>> {
    let bars = join_bars(&ranks.each_ref().map(|r| pack_bars(r)), 2).unwrap();
    let parts = [0, 1, 2].map(|r| pack_cuts(&ranks[r], &bars, 40 * r as u32));
    join_cuts(&parts, &bars).unwrap()
}

/// Joined rows lack nothing that a rank left out.
#[test]
fn joined_cuts_complete() {
    let mut noise = Noise(7);
    for _ in 0..50 {
        let rows = [0, 1].map(|_| (0..120).map(|_| noise.draw()).collect::<Vec<f32>>());
        let part = |row: usize, rank: usize| &rows[row][40 * rank..][..40];
        let mut ranks = [0, 1, 2].map(|r| vec![cut(part(0, r), 5), cut(part(1, r), 1 + 4 * r)]);
        let got = joined(&ranks);
        for ((got, row), least) in got.iter().zip(&rows).zip([5, 1]) {
            let got = got.as_ref().expect("each rank cut the row");
            assert_eq!(*got, from_bar(row, got.bar));
            assert!(got.logits.len() >= least);
        }
        // One rank without a cut leaves the row whole.
        ranks[1][0] = None;
        let less = joined(&ranks);
        assert_eq!(less, [None, got[1].clone()]);
    }
}

/// Parts of another size are refused.
#[test]
fn joined_cuts_fit() {
    let own = [cut(&[3.0, 1.0, 2.0], 2)];
    let part = pack_bars(&own);
    assert_eq!(join_bars(&[], 1), None);
    assert_eq!(join_bars(&[part.clone(), Vec::new()], 1), None);
    let bars = join_bars(&[part], 1).unwrap();
    let whole = pack_cuts(&own, &bars, 0);
    assert_eq!(join_cuts(from_ref(&whole), &bars).unwrap(), own);
    for n in [0, 6, whole.len() - 8] {
        assert_eq!(join_cuts(&[whole[..n].to_vec()], &bars), None);
    }
    assert_eq!(join_cuts(&[[whole, vec![0; 4]].concat()], &bars), None);
}
