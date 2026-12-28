use super::BatchMtp;
use tessera_engine::testing::req;
use tessera_engine_hooks::{Error, Event, Reason, Row};
use tessera_kv::Error::{NoRoom, TierFull};
use tessera_speculate_cases::testing::{Pair, Shaped, sink, tight_paged};

/// Two answers without drafts, with a page each.
fn undrafted(run: impl FnOnce(BatchMtp<'_>)) {
    let (paged, _, ctx) = tight_paged(2, 2);
    let pair = Pair::new(2, ctx, "spec:exact_sampled=1").on(paged);
    let (mut target, mut drafter) = (pair.target(), pair.drafter());
    // Behind this wrapper the pool never grows.
    let mut fixed = Shaped::new(&mut target, vec![0]);
    let mut batch = BatchMtp::new(&mut fixed, &mut drafter, 2)
        .unwrap()
        .with_knobs(|k, n| match (k, n) {
            ("spec", "exact_sampled" | "store_plain" | "draft_users") => Some(1),
            ("spec", "late_rows") => Some(64),
            ("spec", "headroom_rows") => Some(0),
            _ => None,
        })
        .with_admit_headroom(0);
    assert!(batch.reuse());
    run(batch);
}

/// Whether rows are left for the drafter.
fn left(b: &BatchMtp<'_>) -> bool {
    (0..2).any(|slot| b.draft.late.waits(slot))
}

/// Left rows are written before an answer may pause.
#[test]
fn full_pool_writes() {
    undrafted(|mut batch| {
        let events = [1, 2].map(|first| {
            let (sink, events) = sink();
            batch.submit(req(&[first, 3, 5], 24), sink);
            events
        });
        // One answer alone could take both pages.
        let both = batch.core.max_ctx;
        let far = Row {
            slot: 0,
            token: 1,
            position: both as u32 - 1,
        };
        type Ask<'a> = &'a dyn Fn(&mut BatchMtp<'_>) -> Result<(), Error>;
        let failed: [(&str, bool, Ask<'_>); 4] = [
            ("rows", true, &|b| b.write_if_short(Err(Error::Rows))),
            ("tier", false, &|b| {
                b.write_if_short(Err(Error::Kept(TierFull)))
            }),
            ("round", false, &|b| b.ensure_pages(&[far])),
            ("slot", false, &|b| b.ensure_slot_pages(0, both, None)),
        ];
        for (what, stay, ask) in failed {
            while !left(&batch) {
                assert!(batch.step().unwrap());
            }
            let short = matches!(ask(&mut batch), Err(Error::Kept(NoRoom(_) | TierFull)));
            assert_eq!((left(&batch), short), (stay, !stay), "{what}");
        }
        drop(events);
    });
}

/// A slot given back takes its left rows along.
#[test]
fn ended_answer_drops() {
    undrafted(|mut batch| {
        let events = [1, 2].map(|first| {
            let (sink, events) = sink();
            batch.submit(req(&[first, 3, 5], 24), sink);
            events
        });
        while !left(&batch) {
            assert!(batch.step().unwrap());
        }
        let gone = batch.active.remove(0);
        batch.retire_slot(gone.seq.slot, gone.seq.history, gone.d.mtp_valid);
        assert!(!left(&batch));
        // The next answer gets the slot while the other runs.
        let (sink, next) = sink();
        batch.submit(req(&[4, 3, 5], 24), sink);
        while batch.step().unwrap() {}
        for events in [&events[1], &next] {
            let last = events.try_iter().last();
            assert!(matches!(last, Some(Event::Done(Reason::Length))));
        }
    });
}

/// The depth rule learns what a lone undrafted round costs.
#[test]
fn undrafted_rounds_give_times() {
    let pair = Pair::new(1, 64, "spec:exact_sampled=1");
    let (mut target, mut drafter) = (pair.target(), pair.drafter());
    let mut batch = BatchMtp::new(&mut target, &mut drafter, 3)
        .unwrap()
        .with_knobs(|k, n| match (k, n) {
            ("spec", "exact_sampled" | "store_plain" | "depth_fresh") => Some(1),
            _ => None,
        });
    assert!(batch.reuse());
    let mut timed = |from: usize, to: usize| {
        let (stored, peek) = batch.stores(from == 0, from > 0);
        assert_eq!(stored, from == 0);
        let round = (6.0, 1 + from, 1, peek, false);
        batch.time_split_round(batch.mark(), round, &[to], to > 0, Some(0.5));
        batch.draft.load.as_mut().unwrap().take().is_some()
    };
    // Only a depth that stays times a round.
    for (from, to) in [(0, 0), (0, 1), (1, 1), (1, 0)] {
        assert_eq!(timed(from, to), from == to, "{from} to {to} drafts");
    }
}
