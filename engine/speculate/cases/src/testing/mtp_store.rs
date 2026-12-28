//! Rounds that draft nothing store the state in their check.

use super::mtp_reuse::{cat, mtp_pair, paged_recipe};
use super::ranks;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, channel};
use tessera_engine::testing::{collect_ids, gen_ids, kept_k, req};
use tessera_engine::{Engine, Event, Recipe, Request};
use tessera_engine_hooks::{Error, Head, Hooks, Lanes, Pick, Row, TapsBuf, VerifyOut};
use tessera_speculate::{BatchMtp, MtpDrafter};

/// Counts the checks whose rows wait for a commit.
struct Peeks<'a> {
    inner: &'a mut Engine,
    seen: Arc<AtomicUsize>,
}

impl Hooks for Peeks<'_> {
    crate::fwd_hooks_common!(@base);
    crate::fwd_hooks_common! { @m
        fn lanes(&self) -> Option<&Lanes>;
        fn knob(&self, k: &str, n: &str) -> Option<usize>;
        fn vocab(&self) -> Option<usize>;
        fn warm_ple(&mut self, r: Vec<Row>);
        fn hint_next_ple_local(&mut self, r: Vec<Row>);
        fn hint_ple_linear(&mut self, r: Vec<Row>);
        fn hint_ple_discard(&mut self, r: Vec<Row>);
        fn fill_local(&mut self, r: &[Row]) -> Result<(), Error>;
        fn step_taps_only(&mut self, r: &[Row]) -> Result<TapsBuf, Error>;
        fn launch_local(&mut self, r: &[Row], p: &[u32], h: Head, t: bool, k: bool) -> Result<(Vec<u32>, Option<TapsBuf>), Error>;
        fn logits_local(&mut self, r: &[Row], p: &[u32], t: bool, k: bool) -> Result<(Vec<f32>, usize, Option<TapsBuf>), Error>;
    }

    fn step_verify_rows(
        &mut self,
        rows: &[Row],
        picks: &[Pick],
    ) -> Result<(VerifyOut, TapsBuf), Error> {
        self.seen.fetch_add(1, Ordering::Relaxed);
        self.inner.step_verify_rows(rows, picks)
    }
}

type Ran = ([usize; 2], [usize; 2]);

/// Two answers, one stopped by a token, then next turns.
struct Talk {
    first: [Request; 2],
    next: [Vec<u32>; 2],
    want: [Vec<u32>; 4],
}

impl Talk {
    fn new(base: &mut Engine) -> Self {
        let (a, b) = ([1u32, 3, 5], [4u32, 2, 6]);
        let long = gen_ids(base, req(&a, 10));
        let at = (2..long.len()).find(|&i| !long[..i].contains(&long[i]));
        let stop = long[at.expect("a token to stop at")];
        let stopping = || Request {
            stop: vec![stop],
            ..req(&a, 10)
        };
        let (ia, ib) = (gen_ids(base, stopping()), gen_ids(base, req(&b, 14)));
        let next = [cat(&cat(&b, &ib), &[9]), cat(&cat(&a, &ia), &[stop, 9])];
        let [nb, na] = next.each_ref().map(|p| gen_ids(base, req(p, 4)));
        Self {
            first: [req(&b, 14), stopping()],
            next,
            want: [ib, ia, nb, na],
        }
    }

    /// Rows both next turns kept, then paired rounds and peeks.
    fn run(&self, (t, d): (&mut Engine, &mut MtpDrafter), knobs: [usize; 2]) -> Ran {
        let seen = Arc::<AtomicUsize>::default();
        let mut hooks = Peeks {
            inner: t,
            seen: seen.clone(),
        };
        let mut b = batch(&mut hooks, d, knobs);
        let answers = self.first.each_ref().map(|r| {
            let ask = Request {
                stop: r.stop.clone(),
                ..req(&r.tokens, r.max_tokens)
            };
            submit(&mut b, ask)
        });
        let mut both = [0; 2];
        loop {
            let (two, before) = (b.active.len() == 2, seen.load(Ordering::Relaxed));
            if !b.step().unwrap() {
                break;
            }
            if two {
                both[0] += 1;
                both[1] += seen.load(Ordering::Relaxed) - before;
            }
        }
        for (rx, want) in answers.into_iter().zip(&self.want) {
            assert_eq!(&collect_ids(&rx.try_iter().collect::<Vec<_>>()), want);
        }
        let mut kept = [0; 2];
        for (i, prompt) in self.next.iter().enumerate() {
            let rx = submit(&mut b, req(prompt, 4));
            while b.step().unwrap() {}
            let events: Vec<_> = rx.try_iter().collect();
            assert_eq!(collect_ids(&events), self.want[2 + i], "turn {i}");
            kept[i] = kept_k(&events).unwrap_or(0);
        }
        (kept, both)
    }

    /// The second answer ends in a round of two.
    fn check(&self, (kept, [rounds, peeks]): Ran, store: usize, at: &str) {
        let [b, a] = self.next.each_ref().map(Vec::len);
        // The stop token's anchor is in the stored rows.
        assert_eq!(kept, [b - 2, a - 3 + store], "{at}, store {store}");
        assert!(rounds > 0, "{at}: never together");
        assert_eq!(peeks, (1 - store) * rounds, "{at}: checks waited");
    }
}

fn submit(b: &mut BatchMtp<'_>, ask: Request) -> Receiver<Event> {
    let (tx, rx) = channel();
    b.submit(ask, Box::new(move |e| tx.send(e).is_ok()));
    rx
}

/// Drafts for one stream. Else up to `late` rows wait.
fn batch<'a>(
    t: &'a mut Peeks<'_>,
    d: &'a mut MtpDrafter,
    [store, late]: [usize; 2],
) -> BatchMtp<'a> {
    let mut b = BatchMtp::new(t, d, 3).unwrap().with_prefill_chunk(6);
    assert!(b.reuse());
    b.with_knobs(move |k, n| match (k, n) {
        // Without headroom, a small paged pool holds both.
        ("spec", "depth_probe" | "suffix_max" | "headroom_rows") => Some(0),
        ("spec", "draft_users") => Some(1),
        ("spec", "store_plain" | "late_pages") => Some(store),
        ("spec", "late_rows") => Some(late),
        _ => None,
    })
}

/// Rounds of two never commit apart. Next turns match plain.
pub fn undrafted_rounds_store() {
    let mut base = mtp_pair(&Recipe::default(), None).0;
    let talk = Talk::new(&mut base);
    for knobs in [[0, 0], [1, 0], [1, 64]] {
        let store = knobs[0];
        for paged in [false, true] {
            let (mut t, mut d) = mtp_pair(&paged_recipe(paged), None);
            let got = talk.run((&mut t, &mut d), knobs);
            talk.check(got, store, &format!("paged {paged}, {knobs:?}"));
        }
        let lead = |(t, d): &mut (Engine, MtpDrafter)| {
            let got = talk.run((t, d), knobs);
            t.dismiss().unwrap();
            got
        };
        let follow = |(t, d): &mut (Engine, MtpDrafter)| {
            let mut hooks = Peeks {
                inner: t,
                seen: Arc::default(),
            };
            batch(&mut hooks, d, knobs).follow().unwrap();
        };
        let open = |_, s, c| mtp_pair(&Recipe::default(), Some([s, c]));
        talk.check(
            ranks(open, lead, follow).0,
            store,
            &format!("two ranks, {knobs:?}"),
        );
    }
}
