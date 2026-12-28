use super::BatchMtp;
use crate::MtpDrafter;
use std::sync::mpsc::Receiver;
use tessera_engine::testing::{collect_ids, float_weights, host_settings, loopback_links, req};
use tessera_engine::{Engine, Event};
use tessera_engine_hooks::guide::Prefix;
use tessera_lower::Knobs;
use tessera_models::mistral5::{Config, Moe, mtp_config, mtp_stepper, mtp_tap_layer, stepper};
use tessera_run::Transport;
use tessera_speculate_cases::testing::{Pair, Shaped, open_mtp_pair, sink, tight_paged};

/// Rows of a prompt piece, enough to pause in.
const CHUNK: usize = 130;
/// Pages of a pool with room for all.
const PAGES: usize = 20;
const KNOBS: &str = "spec:prefill_slices=8,scratch:pause_rows=1,\
     spec:prompt_order=1,spec:join_rows=16,spec:exact_sampled=1,spec:headroom_rows=0";

type Links = (Box<dyn Transport>, Box<dyn Transport>);

/// Runs `lead` on one rank's server with `pages` to share.
fn serve(links: Option<Links>, pages: usize, lead: impl FnOnce(&mut BatchMtp<'_>)) {
    let ctx = (3 * CHUNK).next_multiple_of(tight_paged(1, 1).1);
    let mut cfg = Config::mistral5_small();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (3, ctx as u64);
    cfg.stack.taps = vec![mtp_tap_layer(&cfg)];
    let (tg, mg) = (stepper::<Moe>(&cfg), mtp_stepper::<Moe>(&mtp_config(&cfg)));
    let (paged, s, seeds) = (tight_paged(PAGES, 1).0, host_settings(), (301, 307));
    let leads = links.as_ref().is_none_or(|(sums, _)| sums.rank() == 0);
    let (mut target, mut drafter) = if let Some(links) = links {
        open_mtp_pair((tg, mg, ctx), (&paged, &s), seeds, None, links)
    } else {
        let (tw, mw) = (float_weights(&tg, seeds.0), float_weights(&mg, seeds.1));
        let mut target = Engine::open(tg, ctx, &paged, &s).unwrap();
        target.load(&tw).unwrap();
        let mut drafter = MtpDrafter::open(mg, ctx, &paged, &s).unwrap();
        drafter.load(&mw).unwrap();
        (target, drafter)
    };
    let mut set = Knobs::default();
    KNOBS.split(',').for_each(|k| set.parse(k).unwrap());
    target.set_knobs(&set);
    let mut batch = BatchMtp::new(&mut target, &mut drafter, 2)
        .unwrap()
        .with_knobs(|kernel, name| set.get(kernel, name))
        .with_prefill_chunk(CHUNK);
    let kept = batch.core.kept.as_mut().unwrap();
    assert!(pages == PAGES || kept.shrink(pages));
    lead(&mut batch);
    drop(batch);
    if leads {
        target.dismiss().unwrap();
    }
}

/// Asks for `most` tokens behind a prompt of `len`.
fn ask(batch: &mut BatchMtp<'_>, len: usize, most: usize) -> Receiver<Event> {
    let tokens: Vec<u32> = (0..len).map(|i| ((i * 7 + len) % 60) as u32).collect();
    let (to, events) = sink();
    batch.submit(req(&tokens, most), to);
    events
}

/// The ranks' hash tells who waits, and in which order.
#[test]
fn hash_covers_order() {
    let pair = Pair::new(4, 640, "spec:exact_sampled=1");
    let (mut target, mut drafter) = (pair.target(), pair.drafter());
    let mut batch = BatchMtp::new(&mut target, &mut drafter, 2)
        .unwrap()
        .with_knobs(|k, n| match (k, n) {
            ("spec", "exact_sampled" | "prompt_order") => Some(1),
            _ => None,
        })
        .with_prefill_chunk(64);
    for first in 0..3 {
        let prompt: Vec<u32> = (0..300).map(|i| (i + first) % 13 + 1).collect();
        batch.submit(req(&prompt, 2), sink().0);
    }
    assert!(batch.step().unwrap());
    let before = batch.place_hash();
    batch.prefilling.swap(0, 1);
    assert_ne!(batch.place_hash(), before);
    batch.prefilling.swap(0, 1);
    assert_eq!(batch.place_hash(), before);
    batch.draft.starts.fed(9);
    assert_ne!(batch.place_hash(), before);
}

/// A failed round puts a paused prompt back in line.
#[test]
fn failed_round_ends_pause() {
    let ids = |e: Receiver<Event>| collect_ids(&e.try_iter().collect::<Vec<_>>());
    serve(None, PAGES, |batch| {
        let want = [(20, 30), (300, 4)].map(|(len, most)| {
            let events = ask(batch, len, most);
            while batch.step().unwrap() {}
            ids(events)
        });
        let first = ask(batch, 20, 30);
        (0..3).for_each(|_| assert!(batch.step().unwrap()));
        let slow = ask(batch, 300, 4);
        assert!(batch.step().unwrap() && batch.has_sliced());
        batch.abort_batch();
        assert!(!batch.has_sliced() && batch.has_paused());
        while batch.step().unwrap() {}
        assert_eq!([first, slow].map(ids), want);
    });
}

/// Whether a long prompt pauses beside an answer.
fn pauses(batch: &mut BatchMtp<'_>) -> bool {
    let _first = ask(batch, 20, 30);
    (0..3).for_each(|_| assert!(batch.step().unwrap()));
    let _slow = ask(batch, CHUNK + 20, 4);
    assert!(batch.step().unwrap());
    let paused = batch.has_sliced();
    while batch.step().unwrap() {}
    paused
}

/// The rank with the fullest pool decides for all.
#[test]
fn fuller_rank_decides() {
    // The other rank's pool: equal, tight, too tight to pause.
    let paused = [PAGES, 12, 6].map(|pages| {
        let [[s0, s1], [c0, c1]] = loopback_links();
        let other = std::thread::spawn(move || {
            let links: Links = (Box::new(s1), Box::new(c1));
            serve(Some(links), pages, |b| b.follow().unwrap());
        });
        let mut paused = false;
        let links: Links = (Box::new(s0), Box::new(c0));
        serve(Some(links), PAGES, |b| paused = pauses(b));
        other.join().unwrap();
        paused
    });
    assert_eq!(paused, [true, true, false]);
}

/// Launches of the first and second reading, and the answer.
type Readings = ([Vec<(u32, usize)>; 2], Vec<u32>);

/// One answer in steps of `cut`, paused if `pause`.
fn read_twice(pair: &Pair, cut: [usize; 2], pause: bool) -> Readings {
    let (mut target, mut drafter) = (pair.target(), pair.drafter());
    let mut seen = Shaped::new(&mut target, vec![0, 0]);
    let launches = seen.launches.clone();
    let mut batch = BatchMtp::new(&mut seen, &mut drafter, 2)
        .unwrap()
        .with_knobs(move |k, n| match (k, n) {
            ("spec", "step_rows") => Some(cut[0]),
            ("spec", "slot_rows") => Some(cut[1]),
            _ => None,
        })
        .with_prefill_chunk(64);
    let taken = || -> Vec<(u32, usize)> {
        let all = std::mem::take(&mut *launches.lock().unwrap());
        all.iter().map(|of| (of[0].position, of.len())).collect()
    };
    let events = ask(&mut batch, 150, 60);
    while batch.active.is_empty() {
        assert!(batch.step().unwrap());
    }
    let first = taken();
    while batch.active[0].seq.start < 150 + 40 {
        assert!(batch.step().unwrap());
    }
    if pause {
        let answer = batch.active.remove(0);
        batch.pause_active_seq(answer);
    }
    taken();
    assert!(batch.step().unwrap());
    while batch.active.is_empty() {
        assert!(batch.step().unwrap());
    }
    let second = taken();
    while batch.step().unwrap() {}
    let ids = collect_ids(&events.try_iter().collect::<Vec<_>>());
    ([first, second], ids)
}

/// A paused answer is read again in its own steps.
#[test]
fn paused_answer_keeps_steps() {
    let pair = Pair::new(2, 640, "spec:exact_sampled=1");
    let (_, want) = read_twice(&pair, [64, 8], false);
    let ([first, second], ids) = read_twice(&pair, [64, 8], true);
    assert_eq!(ids, want);
    let [first, second] = [first, second].map(|of| {
        let begun = of.partition_point(|&(at, _)| at < 150);
        (of[..begun].to_vec(), of[begun..].to_vec())
    });
    assert_eq!(second.0, first.0);
    assert!(second.1.len() >= 5 && second.1.iter().all(|&(_, n)| n <= 8));
    // Control: without the bound one launch holds both.
    let ([_, second], _) = read_twice(&pair, [0, 8], true);
    assert!(
        second
            .iter()
            .any(|&(at, n)| at < 150 && at as usize + n > 158)
    );
}

/// A second reading keeps the prompt's last rows apart too.
#[test]
fn second_reading_splits_alike() {
    let pair = Pair::new(2, 1024, "spec:exact_sampled=1");
    // It goes on from kept rows, or from 0.
    for keeps in [true, false] {
        let (mut target, mut drafter) = (pair.target(), pair.drafter());
        let mut batch = BatchMtp::new(&mut target, &mut drafter, 2)
            .unwrap()
            .with_knobs(|k, n| (k == "spec" && n == "step_rows").then_some(64))
            .with_prefill_chunk(512);
        if keeps {
            batch.reuse();
        }
        let _events = ask(&mut batch, 600, 60);
        while batch.active.first().is_none_or(|s| s.seq.start < 630) {
            assert!(batch.step().unwrap());
        }
        let mut answer = batch.active.remove(0);
        assert_eq!(answer.seq.begun, 0);
        answer.seq.begun = 7;
        batch.pause_active_seq(answer);
        batch.resume_paused().unwrap();
        let read = batch.prefilling.front().map(|p| (p.pos, p.start_pos));
        let kept = batch.active.first().map(|s| s.seq.begun);
        let want = if keeps {
            (None, Some(7))
        } else {
            (Some((0, 7)), None)
        };
        assert_eq!((read, kept), want);
        if keeps {
            // A late start would keep the last rows together.
            let next = |start| batch.prompt_piece((600, start, 512), true);
            assert!(next(0) < 88 && next(512) == 88, "{}", next(0));
        }
    }
}

/// A repeated request cuts its prompt as the first did.
#[test]
fn repeats_cut_alike() {
    let pair = Pair::new(2, 1024, "spec:exact_sampled=1");
    // Unbounded steps join the last rows to the piece.
    for (rows, start) in [(64, 0), (0, 512)] {
        let (mut target, mut drafter) = (pair.target(), pair.drafter());
        let mut batch = BatchMtp::new(&mut target, &mut drafter, 2)
            .unwrap()
            .with_knobs(|k, n| (k == "spec" && n == "step_rows").then_some(rows))
            .with_prefill_chunk(512);
        batch.reuse();
        for want in [(0, 0), (512, start)] {
            let tokens: Vec<u32> = (0..576).map(|i| i * 7 % 60).collect();
            let mut request = req(&tokens, 80);
            // Its first 70 tokens leave no kept state before them.
            let forced = (1..=70).map(|i| i % 60).collect();
            request.guide = Some(Box::new(Prefix(forced)));
            batch.submit(request, Box::new(|_| true));
            let admitted = batch.admit_coalesced().unwrap();
            batch.admit_all(admitted, false).unwrap();
            let p = batch.prefilling.front().unwrap();
            assert_eq!(
                (p.pos, p.start_pos, p.request.tokens.len()),
                (want.0, want.1, 646)
            );
            while batch.step().unwrap() {}
        }
    }
}

/// Another prompt's kept piece changes no cut.
#[test]
fn shared_starts_cut_alike() {
    let pair = Pair::new(2, 1024, "spec:exact_sampled=1");
    // Behind 63 rows or fewer a cold read cuts before 512.
    for (rest, from) in [(5, 0), (63, 0), (64, 512), (65, 512), (300, 512)] {
        let (mut target, mut drafter) = (pair.target(), pair.drafter());
        let mut batch = BatchMtp::new(&mut target, &mut drafter, 2)
            .unwrap()
            .with_knobs(|k, n| (k == "spec" && n == "step_rows").then_some(64))
            .with_prefill_chunk(512);
        batch.reuse();
        for (rest, end, from) in [(88, 1, 0), (rest, 2, from)] {
            // The drafter's last row needs one more equal token.
            let start = (0..513).map(|i| i * 7 % 60);
            let tokens: Vec<u32> = start.chain((1..rest).map(|i| (i + end) % 60)).collect();
            let n = tokens.len();
            batch.submit(req(&tokens, 2), Box::new(|_| true));
            let admitted = batch.admit_coalesced().unwrap();
            batch.admit_all(admitted, false).unwrap();
            let p = batch.prefilling.front().unwrap();
            assert_eq!((p.pos, p.start_pos), (from, 0), "{rest} rows");
            let cuts = |mut at: usize| {
                let mut out = Vec::new();
                while at < n {
                    at += batch.prompt_piece((n, 0, at), true);
                    out.push(at);
                }
                out
            };
            assert!(cuts(0).ends_with(&cuts(from)), "{rest} rows");
            while batch.step().unwrap() {}
        }
    }
}
