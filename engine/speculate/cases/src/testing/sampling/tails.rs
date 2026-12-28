//! A finished answer keeps the rows a plain server keeps.

use super::super::helpers::{open_mtp, open_mtp_pair, ranks, tight_paged};
use super::cut_ranks::prefixed;
use super::planned::{DEPTH, Planned, SEEDS};
use super::seeded::card;
use std::sync::mpsc::channel;
use tessera_engine::testing::{
    answer, collect_ids, gen_ids, host_settings, kept_k, open_target, req,
};
use tessera_engine::{Batch, Engine, Event, Fair, Recipe, Request};
use tessera_engine_hooks::Hooks;
use tessera_graph::Graph;
use tessera_speculate::{BatchMtp, MtpDrafter};
use tessera_testkit::{Noise, weights};

const PROMPT: [u32; 5] = [1, 3, 5, 2, 7];
/// Tokens of the longest first answer.
const LONG: usize = 5;

/// A turn's tokens, and how many prompt rows were kept.
type Turn = (Vec<u32>, usize);

/// The first turn, drawn by `seed`.
fn drawn(seed: u64, max: usize) -> Request {
    Request {
        sampling: card(seed),
        ..req(&PROMPT, max)
    }
}

/// How a first answer ends, and what follows.
struct Talk {
    seed: u64,
    max: usize,
    stop: Vec<u32>,
    /// Holds stops back, which guides the answer.
    least: usize,
    next: Vec<u32>,
}

impl Talk {
    /// A short answer keeps the prompt for the next one.
    fn asks(&self) -> [Request; 3] {
        let first = Request {
            stop: self.stop.clone(),
            min_tokens: self.least,
            ..drawn(self.seed, self.max)
        };
        [req(&PROMPT, 1), first, req(&self.next, 2)]
    }

    /// All turns, one after the other.
    fn turns(&self, mut run: impl FnMut(Request) -> Vec<Event>) -> [Turn; 3] {
        self.asks().map(|ask| {
            let events = run(ask);
            (collect_ids(&events), kept_k(&events).unwrap_or(0))
        })
    }
}

/// Ends by stop, held stop and length, at each place.
fn talks(seed: u64, long: &[u32]) -> Vec<Talk> {
    let mut all = Vec::new();
    for at in 0..LONG {
        let (said, stop) = (&long[..at], long[at]);
        let other = |not: u32| (1..).find(|&t| t != not).expect("another token");
        let nexts = [
            [&PROMPT[..], said, &[stop, 9]].concat(),
            [&PROMPT[..], said, &[other(stop), 9]].concat(),
            [&PROMPT[..], &[other(long[0]), 9]].concat(),
        ];
        for next in nexts {
            let talk = |max, stop: &[u32], least| Talk {
                seed,
                max,
                stop: stop.to_vec(),
                least,
                next: next.clone(),
            };
            all.push(talk(2 * LONG, &[stop], 0));
            if at > 0 {
                all.push(talk(2 * LONG, &[stop], 1));
                all.push(talk(at, &[], 0));
            }
        }
    }
    all
}

fn batch<'a>(t: &'a mut Planned<'_>, d: &'a mut MtpDrafter, knobs: [usize; 2]) -> BatchMtp<'a> {
    let mut b = BatchMtp::new(t, d, DEPTH).unwrap();
    assert!(b.reuse());
    b.with_knobs(move |k, n| match (k, n) {
        ("spec", "exact_sampled" | "store_plain") => Some(1),
        ("spec", "depth_probe" | "suffix_max" | "headroom_rows") => Some(0),
        ("spec", "plain_tails") => Some(knobs[0]),
        // One row is too few for drafts, but prompts join.
        ("spec", "lone_rows") => Some(knobs[1]),
        ("spec", "join_rows") => Some(16 * knobs[1]),
        _ => None,
    })
}

/// The turns of a drafting server, each talk apart.
fn drafted(
    (t, d): &mut (Engine, MtpDrafter),
    texts: &[Vec<u32>],
    talks: &[Talk],
    knobs: [usize; 2],
) -> Vec<[Turn; 3]> {
    let one = |talk: &Talk| {
        let mut hooks = Planned::new(t, texts);
        let mut b = batch(&mut hooks, d, knobs);
        let turns = talk.turns(|ask| {
            let (tx, rx) = channel();
            b.submit(ask, Box::new(move |e| tx.send(e).is_ok()));
            while b.step().unwrap() {}
            rx.try_iter().collect()
        });
        drop(b);
        if t.rank().is_some() {
            t.dismiss().unwrap();
        }
        turns
    };
    talks.iter().map(one).collect()
}

/// The small pair, its talks and the plain server's turns.
struct Plain {
    graphs: (Graph, Graph),
    paged: Recipe,
    ctx: usize,
    /// Prompt and long answer of the only slot.
    texts: Vec<Vec<u32>>,
    talks: Vec<Talk>,
    want: Vec<[Turn; 3]>,
}

impl Plain {
    fn new() -> Self {
        let (paged, _, ctx) = tight_paged(64, 1);
        // One slot: only the last answer's rows are left.
        let graphs = prefixed(1, ctx);
        let weights = weights(&graphs.0, &mut Noise(SEEDS.0));
        let mut target = open_target(&graphs.0, &weights, ctx, &host_settings());
        // Each place needs a stop token of its own.
        let differ = |ids: &[u32]| (1..LONG).all(|at| !ids[..at].contains(&ids[at]));
        let (seed, long) = (1..100)
            .map(|seed| (seed, gen_ids(&mut target, drawn(seed, 2 * LONG))))
            .find(|(_, ids)| differ(ids))
            .expect("a text of different tokens");
        let talks = talks(seed, &long);
        let turns = |talk: &Talk| {
            let mut batch = Batch::new(&mut target, Box::new(Fair));
            batch.reuse();
            talk.turns(|ask| answer(&mut batch, ask))
        };
        Self {
            want: talks.iter().map(turns).collect(),
            texts: vec![[&PROMPT[..], &long].concat()],
            graphs,
            paged,
            ctx,
            talks,
        }
    }
}

/// Kept rows and next turns equal plain's, drafts or not.
pub fn tails_match_plain() {
    let plain = Plain::new();
    let (tg, mg) = &plain.graphs;
    let (tw, mw) = (
        weights(tg, &mut Noise(SEEDS.0)),
        weights(mg, &mut Noise(SEEDS.1)),
    );
    let settings = host_settings();
    let mut pair = (
        open_target(tg, &tw, plain.ctx, &settings),
        open_mtp(mg, &mw, plain.ctx, &settings),
    );
    for lone in [0, 1] {
        let got = drafted(&mut pair, &plain.texts, &plain.talks, [1, lone]);
        assert_eq!(got, plain.want, "rows {lone}");
        // Control: without the knob other rows stay, not other ids.
        let few = &plain.talks[..12];
        let off = drafted(&mut pair, &plain.texts, few, [0, lone]);
        let same = |of: fn(&Turn, &Turn) -> bool| {
            let turns = off.iter().zip(&plain.want);
            turns
                .flat_map(|(a, b)| a.iter().zip(b))
                .all(|(a, b)| of(a, b))
        };
        assert!(same(|a, b| a.0 == b.0), "ids without the knob, rows {lone}");
        assert!(!same(|a, b| a.1 == b.1), "nothing to repair, rows {lone}");
    }
}

/// So they do on two ranks with paged rows.
pub fn ranks_match_tails() {
    let plain = Plain::new();
    let (texts, talks) = (&plain.texts, &plain.talks);
    for lone in [0, 1] {
        let open = |_, sums, control| {
            let links = (Box::new(sums) as _, Box::new(control) as _);
            let (tg, mg) = plain.graphs.clone();
            let kind = (&plain.paged, &host_settings());
            open_mtp_pair((tg, mg, plain.ctx), kind, SEEDS, None, links)
        };
        let lead = |pair: &mut (Engine, MtpDrafter)| drafted(pair, texts, talks, [1, lone]);
        let follow = |(t, d): &mut (Engine, MtpDrafter)| {
            for _ in talks {
                let mut hooks = Planned::new(t, texts);
                batch(&mut hooks, d, [1, lone]).follow().unwrap();
            }
        };
        assert_eq!(ranks(open, lead, follow).0, plain.want, "rows {lone}");
    }
}
