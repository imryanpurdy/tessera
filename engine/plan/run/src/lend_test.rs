use crate::lend::{Loans, lends};
use tessera_lower::Knobs;
use tessera_mem::{Host, Tensor};

fn lend(loans: &Loans<Host>, floats: usize, opened: &mut usize) -> Tensor {
    let open = |bytes| {
        *opened += 1;
        Some(Host::new(bytes))
    };
    loans.lend(&[floats], open).unwrap()
}

fn fill(lent: &mut Tensor, value: f32) {
    lent.view_mut().as_f32_mut().unwrap().fill(value);
}

/// Blocks come back, and a small loan leaves large ones.
#[test]
fn blocks_come_back() {
    let (loans, mut opened) = (Loans::default(), 0);
    let mut large = lend(&loans, 300, &mut opened);
    fill(&mut large, 1.0);
    // Both are out at once, so each has its own.
    let mut small = lend(&loans, 60, &mut opened);
    fill(&mut small, 2.0);
    assert_eq!((large.len(), large.floats().unwrap()[299]), (300, 1.0));
    assert!(large.view().pinned() && large.shape == [300]);
    drop((large, small));
    let small = lend(&loans, 60, &mut opened);
    assert_eq!(small.floats().unwrap()[59], 2.0);
    let large = lend(&loans, 512, &mut opened);
    assert_eq!((large.floats().unwrap()[299], opened), (1.0, 2));
    assert!(loans.lend(&[600], |_| None::<Host>).is_none());
}

/// Loans change shape as far as their blocks go.
#[test]
fn loans_reframe() {
    let (loans, mut opened) = (Loans::default(), 0);
    let mut lent = lend(&loans, 96, &mut opened);
    let mut view = lent.view_mut();
    let floats = view.as_f32_mut().unwrap();
    floats
        .iter_mut()
        .zip(0u8..)
        .for_each(|(x, i)| *x = i.into());
    assert!(lent.reframe(16, vec![4, 16]) && lent.reframe(16, vec![6, 16]));
    assert_eq!((&lent.shape[..], lent.len()), (&[6, 16][..], 96));
    let want: Vec<f32> = (32..96).map(|i| i as f32).collect();
    assert_eq!(lent.floats().unwrap()[..64], want);
    assert!(!lent.reframe(0, vec![97]) && !lent.reframe(1, vec![6, 16]));
    fill(&mut lent, 5.0);
    drop(lent);
    // The next loan starts at the front again.
    let again = lend(&loans, 128, &mut opened);
    let ends = [0, 31, 32, 127].map(|i| again.floats().unwrap()[i]);
    assert_eq!((ends, opened), ([0.0, 31.0, 5.0, 5.0], 1));
    let mut plain = Tensor::f32(vec![4], vec![0.0; 4]);
    assert!(!plain.reframe(0, vec![4]) && !plain.view().pinned());
}

#[test]
fn knob_lends() {
    let mut knobs = Knobs::default();
    assert!(lends(&knobs, "0xe223") && !lends(&knobs, "sm_121"));
    knobs.parse("stage:lend=0").unwrap();
    assert!(!lends(&knobs, "0xe223"));
}
