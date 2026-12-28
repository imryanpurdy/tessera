use super::Error;
use super::ahead::{Ring, Turns};
use super::cards::{Clock, Slab};
use super::ze::{Handle, Owned};
use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::Arc;

unsafe extern "C" fn destroy(_: Handle) -> u32 {
    0
}

unsafe extern "C" fn free(_: Handle, _: *mut c_void) -> u32 {
    0
}

/// A card that passes marks when told.
#[derive(Default)]
struct Card(RefCell<Vec<*mut u64>>);

impl Card {
    fn pass(&self, marks: usize) {
        for word in self.0.borrow_mut().drain(..marks) {
            unsafe { *word = 7 };
        }
    }
}

impl Clock for Card {
    fn slab(&self) -> Result<Slab, Error> {
        let context = Arc::new(Owned::new(Handle::default(), destroy));
        Slab::alloc(&context, free, |bytes, out| {
            *out = vec![0u64; bytes / 8].leak().as_mut_ptr().cast();
            Ok(())
        })
    }

    fn read(&self, at: *mut u64) -> Result<(), Error> {
        self.0.borrow_mut().push(at);
        Ok(())
    }
}

fn mark(turns: &mut Turns, card: &Card, held: [usize; 2]) -> u64 {
    turns.mark(card, held).unwrap().expect("marks are left")
}

/// Bytes are free again once the card passed their mark.
#[test]
fn marks_free_uploads() {
    let (mut turns, card) = (Turns::default(), Card::default());
    assert_eq!(turns.ring.take(1), None);
    turns.ring.bytes = 1024;
    assert_eq!(turns.ring.take(300), Some(0));
    let first = mark(&mut turns, &card, [1, 2]);
    assert_eq!(turns.ring.take(256), Some(512));
    let second = mark(&mut turns, &card, [3, 2]);
    // A piece never spans the end.
    assert_eq!(turns.ring.take(512), None);
    let behind = [0, 1, 2, 3].map(|graph| turns.behind(graph));
    assert_eq!(behind, [Some(first), Some(second), Some(second), None]);
    card.pass(1);
    assert!(turns.passed(first) && !turns.passed(second));
    assert_eq!(turns.pass(first), [1, 2]);
    assert_eq!(turns.ring.take(512), Some(0));
    // Behind it lies the second mark's memory.
    assert_eq!(turns.ring.take(1), None);
    // The first mark's memory is gone from the second.
    assert_eq!(turns.behind(1), Some(second));
    assert_eq!(turns.behind(2), None);
    card.pass(1);
    assert_eq!(turns.pass(second), [2, 0]);
    assert_eq!(turns.ring.take(256), Some(512));
    // The end that the third upload skipped stays its own.
    assert_eq!(turns.ring.take(1), None);
}

/// A full wait frees all. Old marks stay passed.
#[test]
fn waits_free_everything() {
    let (mut turns, card) = (Turns::default(), Card::default());
    turns.ring.bytes = 1024;
    assert_eq!(turns.ring.take(700), Some(0));
    let old = mark(&mut turns, &card, [1, 1]);
    turns.clear();
    assert!(turns.passed(old) && turns.behind(0).is_none());
    assert_eq!(turns.pass(old), [0; 2]);
    // All of it, though the next place is not first.
    assert_eq!(turns.ring.take(1024), Some(0));
    assert_eq!(turns.ring.take(1), None);
    assert_eq!(turns.ring.take(1025), None);
    // Words come around. A new mark clears its own.
    card.pass(1);
    for _ in 0..4096 {
        let mark = mark(&mut turns, &card, [0; 2]);
        assert!(!turns.passed(mark));
        card.pass(1);
        assert!(turns.passed(mark));
        turns.pass(mark);
    }
}

/// No word is used again while its mark is out.
#[test]
fn marks_run_out() {
    let (mut turns, card) = (Turns::default(), Card::default());
    let out: Vec<u64> = (0..64).map(|_| mark(&mut turns, &card, [0; 2])).collect();
    let more = |turns: &mut Turns| turns.mark(&card, [0; 2]).unwrap();
    assert_eq!(more(&mut turns), None);
    // The card is not asked for a mark never given.
    assert_eq!(card.0.borrow().len(), 64);
    card.pass(1);
    assert_eq!(more(&mut turns), None, "the host has not looked yet");
    turns.pass(out[0]);
    assert_eq!(more(&mut turns), Some(out[63] + 1));
    assert_eq!(more(&mut turns), None);
    turns.clear();
    assert_eq!(more(&mut turns), Some(out[63] + 2));
}

/// Uploads of a piece's inputs that wait for all work.
fn waits(turns: &mut Turns, table: bool, lists: usize) -> usize {
    let mut uploads = vec![4; usize::from(table)];
    uploads.extend(vec![8192; lists]);
    uploads.push(2048 * 3072 * 4);
    let waited = uploads.into_iter().filter(|&bytes| {
        let full = turns.ring.take(bytes).is_none();
        if full {
            turns.clear();
            assert!(turns.ring.take(bytes).is_some());
        }
        full
    });
    waited.count()
}

/// A drafting server's next piece finds room while one runs.
#[test]
fn drafted_pieces_fit() {
    let row = 3072 * 4;
    // The prompt before ended with a piece of `last` rows.
    for last in (256..=2048).rev().step_by(8) {
        let (mut turns, card) = (Turns::default(), Card::default());
        turns.ring.bytes = Ring::fit(2048 * row) as u64;
        assert_eq!(turns.ring.take(last * row), Some(0));
        turns.clear();
        let mut waited = 0;
        for piece in 0..16 {
            // Every second piece begins a page of the cache.
            let table = piece % 2 == 0;
            waited += waits(&mut turns, table, 3);
            let border = mark(&mut turns, &card, [1, 0]);
            mark(&mut turns, &card, [1, 0]);
            // The host goes on once the card passed the border.
            card.pass(if piece == 0 { 1 } else { 3 });
            assert!(turns.passed(border));
            turns.pass(border);
            waited += waits(&mut turns, table, 12);
            mark(&mut turns, &card, [1, 0]);
        }
        assert_eq!(waited, 0, "behind a last piece of {last} rows");
    }
}

/// A ring that short pieces made grows for longer ones.
#[test]
fn small_rings_grow() {
    let (mut turns, card) = (Turns::default(), Card::default());
    turns.ring.bytes = Ring::fit(1 << 20) as u64;
    assert_eq!(turns.before(1 << 20), None);
    assert_eq!(turns.ring.take(1 << 20), Some(0));
    let first = mark(&mut turns, &card, [0; 2]);
    assert_eq!(turns.before(1 << 20), Some(first));
    // One such upload fits, but not a piece's.
    assert!((4 << 20) < turns.ring.bytes);
    assert_eq!(turns.before(4 << 20), None);
    // It grows a second time, and never becomes smaller.
    let more = [4, 24].map(|mib| {
        turns.clear();
        turns.ring.bytes = Ring::fit(mib << 20) as u64;
        mark(&mut turns, &card, [0; 2]);
        [mib - 1, mib, 2 * mib].map(|mib| turns.before(mib << 20).is_some())
    });
    assert_eq!(more, [[true, true, false]; 2]);
}

/// A card without a clock.
struct Lost;

impl Clock for Lost {
    fn slab(&self) -> Result<Slab, Error> {
        Card::default().slab()
    }

    fn read(&self, _: *mut u64) -> Result<(), Error> {
        Err(Error::Cuda("no stamp".into()))
    }
}

/// A mark that cannot be set is not out.
#[test]
fn failed_marks_hold_nothing() {
    let (mut turns, card) = (Turns::default(), Card::default());
    turns.ring.bytes = 1024;
    let first = mark(&mut turns, &card, [0; 2]);
    assert_eq!(turns.ring.take(1024), Some(0));
    assert!(turns.mark(&Lost, [1; 2]).is_err());
    card.pass(1);
    turns.pass(first);
    // Its upload is free only after a full wait.
    assert_eq!(turns.ring.take(1), None);
    turns.clear();
    assert_eq!(turns.ring.take(1), Some(0));
    assert_eq!(mark(&mut turns, &card, [0; 2]), first + 1);
}
