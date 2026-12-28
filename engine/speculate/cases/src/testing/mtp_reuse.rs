//! Stateful MTP batch reuse parity.

use std::sync::mpsc::{Receiver, Sender, channel};

use super::{card, ids_of, ranks, run_all, submit_all};
use tessera_engine::comm::Sockets;
use tessera_engine::qwen4_exp::{Config, Moe, mtp_config, mtp_stepper, mtp_tap_layer, stepper};
use tessera_engine::testing::{
    collect_ids, float_weights, gen_ids, host_settings, kept_k, ple_table, req, two_place,
};
use tessera_engine::{
    Cancel, Engine, Event, PleStore, Recipe, Request, Sampling, Settings, Sink, qwen35,
};
use tessera_speculate::{BatchMtp, Drafter, MtpDrafter};

pub(super) fn paged_recipe(paged: bool) -> Recipe {
    let mut recipe = Recipe::default();
    if paged {
        recipe.kept = Engine::paged_layout();
    }
    recipe
}

/// Prompts with their max token counts.
type Asks = Vec<(Vec<u32>, usize)>;

pub(super) fn cat(a: &[u32], b: &[u32]) -> Vec<u32> {
    [a, b].concat()
}

/// `mtp_pair_on` the host.
pub(super) fn mtp_pair(recipe: &Recipe, links: Option<[Sockets; 2]>) -> (Engine, MtpDrafter) {
    mtp_pair_on(&host_settings(), recipe, links)
}

/// A tiny PLE target and MTP drafter, ranked over `links`.
fn mtp_pair_on(
    hs: &Settings,
    recipe: &Recipe,
    links: Option<[Sockets; 2]>,
) -> (Engine, MtpDrafter) {
    let mut c = Config::tiny();
    (c.stack.max_seqs, c.stack.max_context) = (3, 48);
    c.stack.taps = vec![mtp_tap_layer(&c)];
    let (g, mg) = (stepper::<Moe>(&c), mtp_stepper::<Moe>(&mtp_config(&c)));
    let (ts, ms) = (float_weights(&g, 5), float_weights(&mg, 7));
    let (mut e, mut d) = match links {
        Some([sums, ctl]) => {
            let [t, m] = Drafter::share_transport(Box::new(sums));
            let at = (recipe, hs);
            (
                Engine::open_ranked(g, 48, at, two_place(false), t, Box::new(ctl)).unwrap(),
                MtpDrafter::open_ranked(mg, 48, at, two_place(false), m).unwrap(),
            )
        }
        None => (
            Engine::open(g, 48, recipe, hs).unwrap(),
            MtpDrafter::open(mg, 48, recipe, hs).unwrap(),
        ),
    };
    e.load(&ts).unwrap();
    d.load(&ms).unwrap();
    e.set_ple(PleStore::open(ple_table().1).unwrap());
    (e, d)
}

fn batch<'a>(t: &'a mut Engine, d: &'a mut MtpDrafter, reuse: bool) -> BatchMtp<'a> {
    let mut b = BatchMtp::new(t, d, 3).unwrap().with_prefill_chunk(6);
    reuse.then(|| assert!(b.reuse()));
    b.with_knobs(|k, n| (k == "spec" && n == "depth_probe").then_some(0))
}

/// Runs `asks` in order. Returns kept rows per request.
fn run(b: &mut BatchMtp<'_>, asks: &[(Vec<u32>, usize)], want: &[Vec<u32>]) -> Vec<usize> {
    let mut out = Vec::new();
    for ((p, max), w) in asks.iter().zip(want) {
        let evs = run_all(b, vec![req(p, *max)]).remove(0);
        assert_eq!(&collect_ids(&evs), w, "{p:?}");
        out.push(kept_k(&evs).unwrap_or(0));
    }
    out
}

/// Answers each ask alone on a plain target.
fn answers(base: &mut Engine, asks: &[(Vec<u32>, usize)]) -> Vec<Vec<u32>> {
    asks.iter()
        .map(|(p, m)| gen_ids(base, req(p, *m)))
        .collect()
}

/// Turn two continues turn one. Returns asks and answers.
fn turns(base: &mut Engine, first: &[u32], max: usize) -> (Asks, Vec<Vec<u32>>) {
    let ids = gen_ids(base, req(first, max));
    let asks = vec![(first.to_vec(), max), (cat(&cat(first, &ids), &[9]), 4)];
    let want = answers(base, &asks);
    (asks, want)
}

/// Runs `asks` with and without reuse. Returns reuse kept rows.
fn both(recipe: &Recipe, asks: &[(Vec<u32>, usize)], want: &[Vec<u32>]) -> Vec<usize> {
    let [(k0, d0), (k1, d1)] = [false, true].map(|reuse| {
        let (mut t, mut d) = mtp_pair(recipe, None);
        let mut b = batch(&mut t, &mut d, reuse);
        let k = run(&mut b, asks, want);
        (k, b.digest())
    });
    assert!(k0.iter().all(|&k| k == 0), "{k0:?}");
    assert_eq!(d0, d1, "drafts diverge {asks:?}");
    k1
}

/// PLE `BatchMtp` reuse matches fresh tokens and drafts, ranked too.
pub fn ple_mtp_reuses() {
    let mut base = mtp_pair(&Recipe::default(), None).0;
    assert!(base.stateful() && base.exact_tail_reusable());
    let first = vec![1u32, 3, 5, 2, 7];
    let ids = gen_ids(&mut base, req(&first, 4));
    let doc: Vec<u32> = (0..13).map(|i| (i % 7) + 1).collect();
    let asks: Vec<_> = [
        first.clone(),
        cat(&cat(&first, &ids), &[9]),
        vec![1, 3, 11, 2, 7],
        cat(&doc, &[4, 5]),
        cat(&doc, &[6, 7]),
        cat(&doc[..7], &[9, 8, 7]),
        cat(&doc[..6], &[9, 8, 7]),
    ]
    .into_iter()
    .map(|p| (p, 4))
    .collect();
    let want = answers(&mut base, &asks);
    let full = vec![0, first.len() + ids.len() - 1, 0, 0, 12, 6, 0];
    for paged in [false, true] {
        let recipe = paged_recipe(paged);
        assert_eq!(both(&recipe, &asks, &want), full, "paged={paged}");
    }
    // Followers adopt the same rows. Rank hashes cover drafts.
    let lead = |(t, d): &mut (Engine, MtpDrafter)| {
        let mut b = batch(t, d, true);
        let got = run(&mut b, &asks, &want);
        drop(b);
        t.dismiss().unwrap();
        got
    };
    let follow = |(t, d): &mut (Engine, MtpDrafter)| batch(t, d, true).follow().unwrap();
    let open = |_, s, c| mtp_pair(&Recipe::default(), Some([s, c]));
    assert_eq!(ranks(open, lead, follow).0, full);
}

/// Only one answer alone drafts. Up to `late` rows wait.
fn alone(late: usize) -> impl Fn(&str, &str) -> Option<usize> + Copy {
    move |kernel, name| match (kernel, name) {
        ("spec", "draft_users") => Some(1),
        // Without headroom small paged pools admit several answers.
        ("spec", "depth_probe" | "headroom_rows") => Some(0),
        ("spec", "late_rows") => Some(late),
        _ => None,
    }
}

/// Rows left for later do not change answers or drafts.
pub fn late_rows_alike() {
    let asks: Asks = vec![
        (vec![1, 3, 5, 2, 7], 30),
        (vec![4, 2, 6], 16),
        (vec![9, 8, 7, 1], 24),
    ];
    let layouts = [false, true].map(paged_recipe);
    let runs = tessera_run_device::testing::runs();
    for (hs, recipe) in runs
        .iter()
        .flat_map(|hs| layouts.iter().map(move |r| (hs, r)))
    {
        let mut base = mtp_pair_on(hs, recipe, None).0;
        let want = answers(&mut base, &asks);
        let turn = |((p, _), ids): (&(Vec<u32>, usize), &Vec<u32>)| (cat(&cat(p, ids), &[9]), 4);
        let next: Asks = asks.iter().zip(&want).map(turn).collect();
        let then = answers(&mut base, &next);
        let turns = |late: usize| {
            let (mut t, mut d) = mtp_pair_on(hs, recipe, None);
            let mut b = batch(&mut t, &mut d, true).with_knobs(alone(late));
            let whole = submit_all(&mut b, super::asks(&asks[..2]));
            let ((tx, part), mut left) = (channel(), 8);
            let quit = move |e| {
                left -= usize::from(matches!(e, Event::Token(_)));
                tx.send(e).is_ok() && left > 0
            };
            b.submit(req(&asks[2].0, asks[2].1), Box::new(quit));
            while b.step().unwrap() {}
            for (rx, want) in whole.iter().zip(&want) {
                assert_eq!(&collect_ids(&rx.try_iter().collect::<Vec<_>>()), want);
            }
            let part = collect_ids(&part.try_iter().collect::<Vec<_>>());
            assert_eq!(part, want[2][..8]);
            let kept = run(&mut b, &next, &then);
            let digest = b.digest();
            drop(b);
            (kept, digest, d.launches())
        };
        let (kept, digest, each) = turns(0);
        let full = |i: usize| asks[i].0.len() + want[i].len() - 1;
        assert_eq!(kept[..2], [full(0), full(1)]);
        let mut fewer = each;
        for late in [7, 64] {
            let got = turns(late);
            eprintln!("{late} rows: {} launches, not {each}", got.2);
            assert_eq!(got.0, kept, "{late} rows");
            // Wider launches round otherwise on a card.
            assert!(got.1 == digest || hs.gpu().is_some(), "{late} rows");
            assert!(got.2 < fewer, "{} launches, {late} rows", got.2);
            fewer = got.2;
        }
    }
}

/// Ranks draft for one answer and stop for two.
pub fn ranks_draft_alone() {
    let mut base = mtp_pair(&Recipe::default(), None).0;
    let asks: Asks = vec![(vec![1, 3, 5, 2, 7], 30), (vec![4, 2, 6], 6)];
    let want = answers(&mut base, &asks);
    // Fixed depths, then depths by measured time.
    for (auto, late) in [(0, 0), (1, 0), (0, 64), (1, 5)] {
        let alone = |k: &str, n: &str| match (k, n) {
            ("spec", "depth_probe" | "depth_fresh") => Some(auto),
            _ => alone(late)(k, n),
        };
        let lead = |(t, d): &mut (Engine, MtpDrafter)| {
            let mut b = batch(t, d, true).with_knobs(alone);
            let got = submit_all(&mut b, super::asks(&asks));
            let mut drafts = [0; 3];
            while b.step().unwrap() {
                let made = b.active.iter().map(|s| s.seq.drafts.len());
                drafts[b.active.len()] += made.sum::<usize>();
            }
            drop(b);
            t.dismiss().unwrap();
            for (rx, want) in got.iter().zip(&want) {
                assert_eq!(&collect_ids(&rx.try_iter().collect::<Vec<_>>()), want);
            }
            drafts
        };
        let follow = |(t, d): &mut (Engine, MtpDrafter)| {
            let mut b = batch(t, d, true).with_knobs(alone);
            b.follow().unwrap();
        };
        let open = |_, s, c| mtp_pair(&Recipe::default(), Some([s, c]));
        let [_, one, two] = ranks(open, lead, follow).0;
        assert_eq!(two, 0, "{one} drafts alone, auto {auto}");
        assert!(auto == 1 || one > 3, "{one} drafts alone");
    }
}

/// Kept rows of each ask, one after the other.
fn kept_each(asks: &[Request], mut run: impl FnMut(Request, Sink)) -> Vec<usize> {
    let kept = |ask: &Request| {
        let (tx, rx) = channel();
        let mut again = req(&ask.tokens, ask.max_tokens);
        again.call = ask.call;
        run(again, Box::new(move |e| tx.send(e).is_ok()));
        kept_k(&rx.try_iter().collect::<Vec<_>>()).unwrap_or(0)
    };
    asks.iter().map(kept).collect()
}

/// A talk that waits for its tool keeps its slot.
pub fn ranks_keep_tool_slot() {
    let paged = paged_recipe(true);
    let mut base = mtp_pair(&Recipe::default(), None).0;
    let long: Vec<u32> = (0..20).map(|i| (i * 5 + 2) % 13 + 1).collect();
    let answer = gen_ids(&mut base, req(&long, 6));
    let rows = long.len() + answer.len() - 1;
    let mut asks = vec![req(&long, 6)];
    asks.extend((1..=4).map(|i| req(&[i, 3, i + 5], 2)));
    asks.push(req(&cat(&cat(&long, &answer), &[9]), 2));
    asks.iter_mut().for_each(|ask| ask.call = Some(answer[0]));
    for (tool, stays) in [(0, 0), (8, rows)] {
        let knobs = |k: &str, n: &str| match (k, n) {
            ("spec", "depth_probe" | "headroom_rows") => Some(0),
            ("batch", "tool_worth") => Some(tool),
            _ => None,
        };
        let lead = |(t, d): &mut (Engine, MtpDrafter)| {
            let mut b = batch(t, d, true).with_knobs(knobs);
            let kept = kept_each(&asks, |ask, sink| {
                b.submit(ask, sink);
                while b.step().unwrap() {}
            });
            drop(b);
            t.dismiss().unwrap();
            kept
        };
        let follow = |(t, d): &mut (Engine, MtpDrafter)| {
            // Rank 0 tells each rank how slots rank.
            batch(t, d, true).follow().unwrap();
        };
        let open = |_, s, c| mtp_pair(&paged, Some([s, c]));
        assert_eq!(ranks(open, lead, follow).0, [0, 0, 0, 0, 0, stays]);
        let mut plain = mtp_pair(&paged, None).0;
        let mut set = tessera_lower::Knobs::default();
        set.parse(&format!("batch:tool_worth={tool}")).unwrap();
        plain.set_knobs(&set);
        let mut b = tessera_engine::Batch::new(&mut plain, Box::new(tessera_engine::Fair));
        b.reuse();
        let kept = kept_each(&asks, |ask, sink| {
            b.submit(ask, sink);
            while b.step().unwrap() {}
        });
        assert_eq!(kept, [0, 0, 0, 0, 0, stays], "plain, tool {tool}");
    }
}

/// A sink that asks `stays` once token `at` is out.
fn until(tx: Sender<Event>, at: usize, stays: impl Fn() -> bool + Send + 'static) -> Sink {
    let mut seen = 0;
    Box::new(move |e| {
        let token = matches!(e, Event::Token(_));
        seen += usize::from(token);
        tx.send(e).unwrap();
        !token || seen != at || stays()
    })
}

/// Clients that hang up mid-round leave both ranks in step.
pub fn ranks_lose_clients() {
    let mut base = mtp_pair(&Recipe::default(), None).0;
    let long: Vec<u32> = (0..20).map(|i| (i * 5 + 2) % 13 + 1).collect();
    let asks: Asks = vec![(vec![1, 3, 5, 2, 7], 10), (vec![4, 2, 6], 6), (long, 6)];
    let want = answers(&mut base, &asks);
    let ask = |i: usize| req(&asks[i].0, asks[i].1);
    // A sink refuses a token, or a handle cancels.
    let mut lost: Vec<_> = (1..=4).map(|at| (1, true, at)).collect();
    lost.extend((1..=3).flat_map(|at| [(1, false, at), (2, false, at)]));
    // Drafts for one, with rows left for later, for all.
    for (users, late) in [(1, 0), (1, 5), (0, 0)] {
        let knobs = |k: &str, n: &str| match (k, n) {
            ("spec", "draft_users") => Some(users),
            ("spec", "late_rows") => Some(late),
            ("spec", "store_plain" | "late_pages") => Some(usize::from(late > 0)),
            ("spec", "plain_tails") => Some(usize::from(late > 0 || users == 0)),
            ("spec", "depth_probe") => Some(0),
            _ => None,
        };
        let lead = |(t, d): &mut (Engine, MtpDrafter)| {
            let mut b = batch(t, d, true).with_knobs(knobs);
            let mut drafts = [0; 3];
            for &(other, refuses, at) in &lost {
                let (cancel, [first, second]) = (Cancel::default(), [channel(), channel()]);
                let mut leaver = ask(other);
                leaver.cancel = Some(cancel.clone());
                let stay = move || refuses || (cancel.set(), true).1;
                b.submit(ask(0), until(first.0, at, stay));
                b.submit(leaver, until(second.0, at, move || !refuses));
                while b.step().unwrap() {
                    let made = b.active.iter().map(|s| s.seq.drafts.len());
                    drafts[b.active.len()] += made.sum::<usize>();
                }
                let ids = |rx: Receiver<_>| collect_ids(&rx.try_iter().collect::<Vec<_>>());
                assert_eq!(ids(first.1), want[0], "{other}, {refuses}, {at}");
                let (got, whole) = (ids(second.1), &want[other]);
                assert!(whole.starts_with(&got), "{other}, {refuses}, {at}: {got:?}");
                let cut = if refuses {
                    got.len() == at
                } else {
                    got.len() < whole.len()
                };
                assert!(cut, "{other}, {refuses}, {at}: {got:?}");
                if got.is_empty() {
                    continue;
                }
                // The next turn finds each row that plain keeps.
                let next = cat(&cat(&asks[other].0, &got), &[9]);
                let kept = kept_k(&run_all(&mut b, vec![req(&next, 2)])[0]);
                let plain = Some(next.len() - 2);
                assert!(kept >= plain, "{other}, {refuses}, {at}: {kept:?}");
            }
            drop(b);
            t.dismiss().unwrap();
            drafts
        };
        let follow = |(t, d): &mut (Engine, MtpDrafter)| {
            let mut b = batch(t, d, true).with_knobs(knobs);
            b.follow().unwrap();
        };
        let open = |_, s, c| mtp_pair(&Recipe::default(), Some([s, c]));
        let [_, one, two] = ranks(open, lead, follow).0;
        assert!(one > 0 && (two > 0) == (users == 0), "{one}, {two} drafts");
    }
}

/// A batch that starts prompts together. `few` drafts for one.
fn joining<'a>(t: &'a mut Engine, d: &'a mut MtpDrafter, few: bool) -> BatchMtp<'a> {
    let mut b = BatchMtp::new(t, d, 3).unwrap().with_prefill_chunk(6);
    assert!(b.reuse());
    b.with_knobs(move |k, n| match (k, n) {
        ("spec", "exact_sampled" | "prompt_order") => Some(1),
        ("spec", "join_rows") => Some(16),
        ("spec", "headroom_rows") => Some(0),
        ("spec", "draft_users" | "store_plain" | "late_pages") => Some(few.into()),
        ("spec", "late_rows") => Some(usize::from(few) * 128),
        _ => None,
    })
}

/// Prompts sent together begin alike on every rank.
pub fn ranks_begin_together() {
    let kept = [vec![1u32, 3, 5, 2, 7], vec![6u32, 1, 4, 9, 3]];
    let fresh = vec![4u32, 2, 6, 1, 7, 3, 9, 8, 5];
    let asks = [(&kept[0], None), (&fresh, Some(3)), (&kept[1], Some(5))];
    let mk = |(p, seed): (&Vec<u32>, Option<u64>)| Request {
        sampling: seed.map_or_else(Sampling::default, card),
        ..req(p, 9)
    };
    let mut base = mtp_pair(&Recipe::default(), None).0;
    let want = asks.map(|ask| gen_ids(&mut base, mk(ask)));
    for (paged, few) in [(false, false), (true, false), (true, true)] {
        let recipe = paged_recipe(paged);
        let lead = |(t, d): &mut (Engine, MtpDrafter)| {
            let mut b = joining(t, d, few);
            run_all(&mut b, kept.iter().map(|p| req(p, 2)).collect());
            let events = run_all(&mut b, asks.map(mk).into());
            drop(b);
            t.dismiss().unwrap();
            assert_eq!(ids_of(&events), want, "paged={paged} few={few}");
            let skips = events.iter().map(|e| kept_k(e).unwrap_or(0));
            assert_eq!(skips.collect::<Vec<_>>(), [4, 0, 4], "paged={paged}");
        };
        let follow = |(t, d): &mut (Engine, MtpDrafter)| joining(t, d, few).follow().unwrap();
        ranks(|_, s, c| mtp_pair(&recipe, Some([s, c])), lead, follow);
    }
}

/// Short answers keep prompts. Shared pools keep tails past drafts.
pub fn short_mtp_keeps() {
    let mut base = mtp_pair(&Recipe::default(), None).0;
    let mut shared = Recipe::default();
    shared.share_kept(32);
    let cases: [(Recipe, &[usize]); 3] = [
        (paged_recipe(false), &[1, 2, 3]),
        (paged_recipe(true), &[1, 2, 3]),
        (shared, &[1, 3, 4, 5]),
    ];
    for (recipe, maxes) in &cases {
        for &max in *maxes {
            let (asks, want) = turns(&mut base, &[1, 3, 5, 2, 7], max);
            let k = both(recipe, &asks, &want);
            assert_eq!(k, [0, 5 + max - 1], "{:?} max={max}", recipe.kept);
        }
    }
}

/// One lane ends while the other drafts. Both keep rows.
pub fn mixed_mtp_keeps() {
    let mut base = mtp_pair(&Recipe::default(), None).0;
    // Lane b ends during verify while lane a drafts.
    let (a, b) = (vec![1u32], vec![4u32]);
    let (ia, ib) = (
        gen_ids(&mut base, req(&a, 16)),
        gen_ids(&mut base, req(&b, 2)),
    );
    let next: Vec<_> = [cat(&cat(&a, &ia), &[9]), cat(&cat(&b, &ib), &[9])]
        .into_iter()
        .map(|p| (p, 4))
        .collect();
    let want = answers(&mut base, &next);
    let rows = [a.len() + ia.len() - 1, b.len() + ib.len() - 1];
    for paged in [false, true] {
        let recipe = paged_recipe(paged);
        let digests = [false, true].map(|reuse| {
            let (mut t, mut d) = mtp_pair(&recipe, None);
            let mut bt = batch(&mut t, &mut d, reuse);
            let got = run_all(&mut bt, vec![req(&a, 16), req(&b, 2)]);
            assert_eq!(ids_of(&got), [ia.clone(), ib.clone()]);
            // Sequential turns keep the digest order fixed.
            let k = run(&mut bt, &next, &want);
            assert_eq!(k, rows.map(|r| r * usize::from(reuse)), "paged={paged}");
            bt.digest()
        });
        assert_eq!(digests[0], digests[1], "drafts diverge, paged={paged}");
    }
}

/// `BatchMtp::new` rejects paged/dense layout mismatches between target and drafter.
pub fn paged_mismatch_err() {
    let mut c = qwen35::small();
    (c.stack.max_seqs, c.stack.max_context) = (2, 48);
    c.stack.taps = vec![qwen35::mtp_tap_layer(&c)];
    let (tg, mg) = (
        qwen35::stepper(&c),
        qwen35::mtp_stepper(&qwen35::mtp_config(&c)),
    );
    let (tw, mw) = (float_weights(&tg, 89), float_weights(&mg, 97));
    let (hs, dense) = (host_settings(), Recipe::default());
    let mut paged = Recipe::default();
    paged.share_kept(32);
    let open = |tr: &Recipe, mr: &Recipe| {
        let mut t = Engine::open(tg.clone(), 48, tr, &hs).unwrap();
        t.load(&tw).unwrap();
        let mut d = MtpDrafter::open(mg.clone(), 48, mr, &hs).unwrap();
        d.load(&mw).unwrap();
        (t, d)
    };
    for (tr, mr) in [(&paged, &dense), (&dense, &paged)] {
        let (mut t, mut d) = open(tr, mr);
        let refused = BatchMtp::new(&mut t, &mut d, 2);
        assert!(matches!(refused, Err(tessera_engine::Error::Rows)));
    }
    let (mut t_ok, mut d_ok) = open(&paged, &paged);
    assert!(BatchMtp::new(&mut t_ok, &mut d_ok, 2).is_ok());
}
