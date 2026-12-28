//! Ranks that share kept prompts hold the same pages.

use super::super::drive::sink;
use super::super::helpers::{open_mtp_pair, ranks};
use super::cut_ranks::{SEEDS, pair, prefixed};
use std::sync::mpsc::channel;
use tessera_engine::testing::{collect_ids, gen_ids, host_settings, kept_k, open_target, req};
use tessera_engine::{Engine, Event, Graph, Recipe};
use tessera_speculate::{BatchMtp, MtpDrafter};
use tessera_testkit::{Noise, weights};

/// Rows per page, then per stream.
const PAGE: usize = 16;
const CONTEXT: usize = 4 * PAGE;
const STREAMS: usize = 3;
/// The pool holds two whole streams.
const POOL: usize = 8 * PAGE;

/// A prompt, its answer, and tokens until the client leaves.
struct Ask {
    text: Vec<u32>,
    max: usize,
    want: Vec<u32>,
    leaves: Option<usize>,
}

/// Turns of up to three prompts that repeat recent texts.
fn turns(graphs: &(Graph, Graph)) -> Vec<Vec<Ask>> {
    let float = weights(&graphs.0, &mut Noise(SEEDS.0));
    let mut plain = open_target(&graphs.0, &float, CONTEXT, &host_settings());
    let mut seed = 11u64;
    let mut draw = |n: usize| {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 33) as usize % n
    };
    let (mut said, mut all) = (vec![vec![9u32, 4, 7, 12, 5]], Vec::new());
    for _ in 0..12 {
        let mut turn = Vec::new();
        for _ in 0..=draw(STREAMS) {
            // The pool keeps no more than the last few.
            let old: &Vec<u32> = &said[said.len() - 1 - draw(said.len().min(STREAMS))];
            let begin = usize::from(draw(4) > 0) * (1 + draw(old.len().min(CONTEXT / 2)));
            let mut text = old[..begin].to_vec();
            text.extend((0..=draw(8)).map(|_| 8 + draw(100) as u32));
            let max = 6 + draw(16);
            let want = gen_ids(&mut plain, req(&text, max));
            let leaves = (draw(4) == 0).then(|| 1 + draw(3));
            turn.push(Ask {
                text,
                max,
                want,
                leaves,
            });
        }
        said.extend(turn.iter().map(|a: &Ask| [&a.text[..], &a.want].concat()));
        all.push(turn);
    }
    all
}

/// Every run's pages in one number, then each stream's pages.
type Held = (u64, [Vec<u32>; STREAMS]);

fn held(b: &BatchMtp<'_>) -> Held {
    let kept = b.core.kept.as_ref().expect("paged");
    let pages = |s: usize| kept.pages(s as u32).unwrap_or_default().to_vec();
    (kept.digest(), std::array::from_fn(pages))
}

/// How many runs answer, and how many are kept.
fn runs(b: &BatchMtp<'_>) -> (usize, usize) {
    let pool = b.core.kept.as_ref().expect("paged").totals().pool;
    (pool.live_runs, pool.kept_runs)
}

fn batch<'a>(t: &'a mut Engine, d: &'a mut MtpDrafter, late: usize) -> BatchMtp<'a> {
    let b = BatchMtp::new(t, d, 3).unwrap().with_prefill_chunk(20);
    let mut b = b.with_knobs(move |k, n| match (k, n) {
        ("spec", "exact_sampled") => Some(1),
        ("spec", "depth_probe" | "headroom_rows") => Some(0),
        ("spec", "late_pages") => Some(late),
        _ => None,
    });
    assert!(b.reuse());
    b
}

/// Both ranks' pages after each step, and shared prompts.
fn run(graphs: &(Graph, Graph), turns: &[Vec<Ask>], late: usize) -> ([Vec<Held>; 2], usize) {
    let mut recipe = Recipe {
        kept: &tessera_lower::kept::PAGED16,
        ..Recipe::default()
    };
    recipe.share_kept(POOL);
    let settings = host_settings();
    let open = |_: u32, sums, control| {
        let (tg, mg) = graphs.clone();
        let links = (Box::new(sums) as _, Box::new(control) as _);
        open_mtp_pair((tg, mg, CONTEXT), (&recipe, &settings), SEEDS, None, links)
    };
    let (more, stepped) = channel();
    let lead = |(t, d): &mut (Engine, MtpDrafter)| {
        let mut b = batch(t, d, late);
        let (mut seen, mut shared) = (Vec::new(), 0);
        let mut step = |b: &mut BatchMtp<'_>| {
            let ran = b.step().unwrap();
            if ran {
                seen.push(held(b));
                // The other rank leaves its loop to look.
                more.send(true).unwrap();
                b.core.target.told(&[]).unwrap();
            }
            ran
        };
        for turn in turns {
            let mut answers = Vec::new();
            for ask in turn {
                let ((mut to, rx), mut left) = (sink(), ask.leaves);
                let (live, kept) = runs(&b);
                b.submit(
                    req(&ask.text, ask.max),
                    Box::new(move |e: Event| {
                        if let (Event::Token(_), Some(n)) = (&e, &mut left) {
                            *n = n.saturating_sub(1);
                        }
                        to(e) && left != Some(0)
                    }),
                );
                step(&mut b);
                // A new run beside its source shares the source's pages.
                answers.push((rx, runs(&b) == (live + 1, kept)));
            }
            while step(&mut b) {}
            for (ask, (rx, beside)) in turn.iter().zip(answers) {
                let events: Vec<_> = rx.try_iter().collect();
                let got = collect_ids(&events);
                assert!(ask.want.starts_with(&got), "{got:?}, not {:?}", ask.want);
                assert!(ask.leaves.is_some() || got.len() == ask.want.len());
                let skip = kept_k(&events).unwrap_or(0);
                shared += usize::from(beside && !skip.is_multiple_of(PAGE));
            }
        }
        more.send(false).unwrap();
        drop(b);
        t.dismiss().unwrap();
        (seen, shared)
    };
    let follow = move |(t, d): &mut (Engine, MtpDrafter)| {
        let mut b = batch(t, d, late);
        let mut seen = Vec::new();
        loop {
            b.follow().unwrap();
            if !stepped.recv().unwrap() {
                break seen;
            }
            seen.push(held(&b));
        }
    };
    let ((lead, shared), follow) = ranks(open, lead, follow);
    ([lead, follow], shared)
}

/// Streams that took a page while they answered.
fn grown(steps: &[Held]) -> usize {
    let more = |(was, now): (&Vec<u32>, &Vec<u32>)| !was.is_empty() && now.len() > was.len();
    let pairs = steps.windows(2);
    pairs
        .map(|w| w[0].1.iter().zip(&w[1].1).filter(|&p| more(p)).count())
        .sum()
}

/// Every step leaves the same pages on every rank.
pub fn ranks_hold_same_pages() {
    let sizes = (STREAMS as u64, CONTEXT);
    // With recurrent states a prompt takes the kept one over.
    for (graphs, shares) in [
        (pair(sizes.0, sizes.1), true),
        (prefixed(sizes.0, sizes.1), false),
    ] {
        let turns = turns(&graphs);
        let runs = [0, 1].map(|late| {
            let ([lead, follow], shared) = run(&graphs, &turns, late);
            let grown = grown(&lead);
            eprintln!(
                "late_pages={late}: {} steps, {grown} pages taken while answering, \
                 {shared} prompts beside a kept one in the middle of a page",
                lead.len()
            );
            assert_eq!(lead.len(), follow.len());
            for (step, (a, b)) in lead.iter().zip(&follow).enumerate() {
                assert_eq!(a, b, "late_pages={late}, step {step}");
            }
            assert!(grown > 5 && if shares { shared > 3 } else { shared == 0 });
            lead
        });
        assert!(runs[0] == runs[1], "the vote's place moved a page");
    }
}
