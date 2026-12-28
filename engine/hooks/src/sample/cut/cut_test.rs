//! Rows kept for reuse, borrowed masks and mixed logprobs.

use super::{Ask, RowRead, Sampler, Spare};
use crate::{Allowed, Request};
use std::borrow::Cow;
use tessera_run::Best;

/// The pool holds rows of one length within its bytes.
#[test]
fn spare_rows_bounded() {
    let mut spare = Spare::new(100 * size_of::<f32>());
    (0..5).for_each(|_| spare.give(vec![1.0; 40]));
    assert_eq!((spare.rows[&40].len(), spare.bytes), (2, 320));
    // Another length takes the room of the old one.
    spare.give(vec![2.0; 30]);
    assert_eq!((spare.rows.len(), spare.bytes), (1, 120));
    assert_eq!(spare.take(40), None);
    assert_eq!(spare.take(30), Some(vec![2.0; 30]));
    assert_eq!(spare.bytes, 0);
    spare.give(vec![0.0; 101]);
    spare.give(Vec::new());
    assert_eq!((spare.take(101), spare.take(0)), (None, None));
}

/// An ask reads the caller's mask in place.
#[test]
fn next_ask_borrows() {
    let sampler = Sampler::of(&Request::default());
    let mask = Allowed::Bits(vec![u32::MAX; 7_760]);
    let ask = sampler.next_ask(Some(&mask), 128);
    assert!(ask.masked() && ask.keep == 128);
    let Some(Cow::Borrowed(held)) = ask.allowed else {
        panic!("the mask was copied");
    };
    assert!(std::ptr::eq(held, &raw const mask));
    assert_eq!(sampler.next_ask(Some(&mask), 0), Ask::WHOLE);
}

/// A cut row leaves a gap, not a shift.
#[test]
fn mixed_rows_align() {
    let row = |top: usize| (0..8).map(move |i| if i == top { 9.0 } else { i as f32 / 8.0 });
    let whole = |top| RowRead::Full(row(top).collect::<Vec<f32>>().into());
    let best = Best {
        bar: 9.0,
        logits: vec![(5, 9.0)],
    };
    let mut rows = [whole(3), RowRead::Best(best), whole(6)];
    let mut sampler = Sampler::of(&Request::default());
    let (acc, bonus, lps) = sampler.verify_kept_lps(&[3, 5], &mut rows, 8, Some(1));
    assert_eq!((acc, bonus), (2, 6));
    let ids: Vec<_> = lps.iter().map(|l| l.as_ref().map(|l| l.token)).collect();
    assert_eq!(ids, [Some(3), None, Some(6)]);
    assert!(
        sampler
            .verify_kept_lps(&[3], &mut rows, 8, None)
            .2
            .is_empty()
    );
}
