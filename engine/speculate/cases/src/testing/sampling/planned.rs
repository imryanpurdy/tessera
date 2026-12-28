//! Answers stay plain's wherever a draft is wrong.

use super::super::helpers::{open_mtp, open_mtp_pair, ranks, tight_paged};
use super::super::{ids_of, run_all};
use super::cut_ranks::prefixed;
use super::seeded::card;
use std::collections::VecDeque;
use tessera_engine::testing::{gen_ids, host_settings, open_target, req};
use tessera_engine::{Engine, Request, Sampling};
use tessera_engine_hooks::{Error, Head, Hooks, Kept, Lanes, Pick, Row, TapsBuf, VerifyOut};
use tessera_speculate::{BatchMtp, MtpDrafter};
use tessera_testkit::{Noise, weights};

pub(super) const SEEDS: (u64, u64) = (31, 37);
pub(super) const DEPTH: usize = 3;

/// Drafts follow the plain texts up to a chosen place.
pub(super) struct Planned<'a> {
    inner: &'a mut Engine,
    /// Prompt and plain answer by slot.
    texts: &'a [Vec<u32>],
    /// Checks so far.
    checks: usize,
    /// Ids of the coming draft steps, stream by stream.
    ids: VecDeque<u32>,
    /// Full checks by their number of right drafts.
    right: [usize; DEPTH + 1],
}

impl<'a> Planned<'a> {
    pub(super) fn new(inner: &'a mut Engine, texts: &'a [Vec<u32>]) -> Self {
        Self {
            inner,
            texts,
            checks: 0,
            ids: VecDeque::new(),
            right: [0; DEPTH + 1],
        }
    }

    /// Plans the drafts behind a check of `rows`.
    fn plan(&mut self, rows: &[Row]) {
        let mut drafts = Vec::new();
        for span in rows.chunk_by(|a, b| a.slot == b.slot) {
            let slot = span[0].slot as usize;
            let text = &self.texts[slot];
            let same = |r: &&Row| text.get(r.position as usize) == Some(&r.token);
            let right = span[1..].iter().take_while(same).count();
            if span.len() > DEPTH {
                self.right[right] += 1;
            }
            let anchor = span[0].position as usize + right + 1;
            // An answer's last token is never drafted.
            let last = text.len() - 1;
            let rest = &text[last.min(anchor + 1)..last];
            let mut next = rest[..rest.len().min(DEPTH)].to_vec();
            if let Some(id) = next.get_mut((self.checks + slot) % (DEPTH + 1)) {
                *id = 1 + u32::from(*id == 1);
            }
            drafts.push(next);
        }
        self.checks += 1;
        let step = |k| {
            drafts
                .iter()
                .filter_map(move |d: &Vec<u32>| d.get(k).copied())
        };
        self.ids = (0..DEPTH).flat_map(step).collect();
    }

    /// Puts planned ids in place of drafted ones.
    fn swap(&mut self, ids: &mut [u32]) {
        for (id, planned) in ids
            .iter_mut()
            .zip(std::iter::from_fn(|| self.ids.pop_front()))
        {
            *id = planned;
        }
    }
}

impl Hooks for Planned<'_> {
    crate::fwd_hooks_common!(@no_pick);
    crate::fwd_hooks_common! { @m
        fn grow_kept_local(&mut self, k: &mut Kept, r: &[Row]) -> Result<(), Error>;
        fn copy_kept_pages(&mut self, p: usize, c: &[tessera_engine::kv::PageCopy], s: Option<bool>) -> Result<(), Error>;
        fn copy_state_local(&mut self, slot: u32, snap: u32, save: bool) -> Result<bool, Error>;
        fn restore_state_local(&mut self, to: u32, from: u32, snap: u32) -> Result<bool, Error>;
        fn clear_state_snaps_local(&mut self, slot: u32, keep: &[u32]);
        fn snap_room(&self, n: usize) -> bool;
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

    fn pick_hidden_ext(
        &mut self,
        addr: Option<u64>,
        host: Option<&[f32]>,
        rows: usize,
        vocab: Option<usize>,
        lp: bool,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>), Error> {
        let (mut ids, lps) = self.inner.pick_hidden_ext(addr, host, rows, vocab, lp)?;
        self.swap(&mut ids);
        Ok((ids, lps))
    }

    fn pick_hidden_rows(
        &mut self,
        addrs: &[u64],
        vocab: Option<usize>,
        lp: bool,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>), Error> {
        let (mut ids, lps) = self.inner.pick_hidden_rows(addrs, vocab, lp)?;
        self.swap(&mut ids);
        Ok((ids, lps))
    }

    fn step_verify_rows(
        &mut self,
        rows: &[Row],
        picks: &[Pick],
    ) -> Result<(VerifyOut, TapsBuf), Error> {
        self.plan(rows);
        self.inner.step_verify_rows(rows, picks)
    }
}

fn batch<'a>(t: &'a mut Planned<'_>, d: &'a mut MtpDrafter) -> BatchMtp<'a> {
    let mut b = BatchMtp::new(t, d, DEPTH).unwrap();
    assert!(b.reuse());
    b.with_knobs(|k, n| match (k, n) {
        ("spec", "exact_sampled" | "store_plain" | "late_pages") => Some(1),
        ("spec", "depth_probe" | "suffix_max" | "headroom_rows") => Some(0),
        _ => None,
    })
}

type Pair = (Engine, MtpDrafter);

/// The answers, and the full checks by right drafts.
fn answers(
    (t, d): &mut Pair,
    texts: &[Vec<u32>],
    asks: Vec<Request>,
) -> (Vec<Vec<u32>>, [usize; DEPTH + 1]) {
    let mut hooks = Planned::new(t, texts);
    let got = run_all(&mut batch(&mut hooks, d), asks);
    (ids_of(&got), hooks.right)
}

/// Checks accept 0 to 3 drafts, and answers equal plain's.
fn planned_alike(sampled: bool) {
    let (paged, _, ctx) = tight_paged(64, 1);
    let (tg, mg) = prefixed(3, ctx);
    let (tw, mw) = (
        weights(&tg, &mut Noise(SEEDS.0)),
        weights(&mg, &mut Noise(SEEDS.1)),
    );
    let settings = host_settings();
    let ask = |i: u32| Request {
        sampling: match sampled {
            true => card(u64::from(i) + 1),
            false => Sampling::default(),
        },
        ..req(&[1 + i, 3, 5 + i, 2, 7], 28 - 4 * i as usize)
    };
    let mut plain = open_target(&tg, &tw, ctx, &settings);
    for users in [1, 3] {
        let want: Vec<_> = (0..users).map(|i| gen_ids(&mut plain, ask(i))).collect();
        let texts: Vec<_> = (0..users)
            .zip(&want)
            .map(|(i, ids)| [ask(i).tokens, ids.clone()].concat())
            .collect();
        let asks = || (0..users).map(ask).collect();
        let check = |(got, right): (Vec<Vec<u32>>, [usize; DEPTH + 1]), at: &str| {
            assert_eq!(got, want, "{at}, {users} users");
            assert!(
                right.iter().all(|&n| n > 0),
                "{at}, {users} users: {right:?}"
            );
        };
        let mut alone = (
            open_target(&tg, &tw, ctx, &settings),
            open_mtp(&mg, &mw, ctx, &settings),
        );
        check(answers(&mut alone, &texts, asks()), "one rank");
        let open = |_, sums, control| {
            let links = (Box::new(sums) as _, Box::new(control) as _);
            let graphs = (tg.clone(), mg.clone(), ctx);
            open_mtp_pair(graphs, (&paged, &settings), SEEDS, None, links)
        };
        let lead = |pair: &mut Pair| {
            let got = answers(pair, &texts, asks());
            pair.0.dismiss().unwrap();
            got
        };
        let follow = |(t, d): &mut Pair| {
            let mut hooks = Planned::new(t, &texts);
            batch(&mut hooks, d).follow().unwrap();
        };
        check(ranks(open, lead, follow).0, "two ranks");
    }
}

pub fn wrong_drafts_greedy() {
    planned_alike(false);
}

pub fn wrong_drafts_sampled() {
    planned_alike(true);
}
