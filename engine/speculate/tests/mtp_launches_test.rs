//! Batched MTP launches sampled prompts as plain decode does.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use tessera_engine::testing::{collect_ids, gen_ids, host_settings, kept_k, open_target, req};
use tessera_engine::{Batch, Engine, Fair, Policy, Recipe, Request, Sampling, Seq};
use tessera_engine_hooks::Row;
use tessera_models::{dflash, mla, mtp};
use tessera_speculate::{BatchMtp, DualSelector, SlotDraft, SpecLen};
use tessera_speculate_cases::testing::{
    Pair, Shaped, card, mla_cfg, open_drafter, open_mtp, run_all, sink, target_spec,
};
use tessera_testkit::{Noise, weights};

/// Most prompt rows of one launch.
const CHUNK: usize = 2048;

/// Plain's policy, noting where each launch starts.
struct Starts(Arc<Mutex<Vec<usize>>>);

impl Policy for Starts {
    fn pick(&mut self, seqs: &[&Seq], budget: usize) -> Vec<Row> {
        let rows = Fair.pick(seqs, budget);
        let first = rows.first().map(|r| r.position as usize);
        self.0.lock().unwrap().extend(first);
        rows
    }
}

/// `answers` sampled answers sent together launch prompts as plain.
fn launches_as_plain(prompt_len: usize, answers: u64) {
    let pair = Pair::new(2, prompt_len + 16, "spec:exact_sampled=1");
    let prompt: Vec<u32> = (0..prompt_len as u32)
        .map(|i| (i * 7 + i / 5) % 13 + 1)
        .collect();
    let mk = |seed| Request {
        sampling: card(seed),
        ..req(&prompt, 8)
    };
    let (mut plain, starts) = (pair.target(), Arc::<Mutex<Vec<usize>>>::default());
    let mut batch = Batch::new(&mut plain, Box::new(Starts(starts.clone())));
    batch.budget(CHUNK);
    let mut want = Vec::new();
    for seed in 1..=answers {
        let (sink, events) = sink();
        batch.submit(mk(seed), sink);
        while batch.step().unwrap() {}
        want.push(collect_ids(&events.try_iter().collect::<Vec<_>>()));
    }
    drop(batch);
    let mut cuts = std::mem::take(&mut *starts.lock().unwrap());
    cuts.retain(|&at| at <= prompt_len);
    cuts.sort_unstable();
    cuts.dedup();
    let (mut target, mut drafter) = (pair.target(), pair.drafter());
    let mut run = |exact: usize| -> (Vec<Vec<u32>>, bool) {
        let on = move |k: &str, n: &str| ((k, n) == ("spec", "exact_sampled")).then_some(exact);
        let mut shaped = Shaped::new(&mut target, cuts.clone());
        let batch = BatchMtp::new(&mut shaped, &mut drafter, 3).unwrap();
        let mut batch = batch.with_knobs(on).with_prefill_chunk(CHUNK);
        let got = run_all(&mut batch, (1..=answers).map(mk).collect());
        drop(batch);
        let ids = got.iter().map(|events| collect_ids(events)).collect();
        (ids, shaped.moved)
    };
    assert_eq!(
        run(1),
        (want, false),
        "{prompt_len} rows, {answers} answers"
    );
    // Control: without the knob the last prompt row launches apart.
    assert!(run(0).1, "{prompt_len} rows never launch apart");
}

#[test]
fn short_prompt_launches() {
    launches_as_plain(8, 1);
}

/// Compares each slot's rows. The shared launch is wider.
#[test]
fn packed_prompt_launches() {
    launches_as_plain(8, 2);
}

/// Over one 2,048-row chunk.
#[test]
fn long_prompt_launches() {
    launches_as_plain(2120, 1);
}

/// One stream repeating its text verifies at most `lone_rows`.
#[test]
fn lone_stream_rows() {
    let pair = Pair::new(5, 160, "spec:exact_sampled=1").repeating();
    let prompt = [vec![1, 2], vec![0; 24]].concat();
    let want = gen_ids(&mut pair.target(), req(&prompt, 100));
    let (mut target, mut drafter) = (pair.target(), pair.drafter());
    let mut widest = |exact: usize, (lone, round): (usize, usize), streams: usize| {
        let knob = move |k: &str, n: &str| match (k, n) {
            ("spec", "exact_sampled") => Some(exact),
            ("spec", "lone_rows") => Some(lone),
            ("spec", "round_rows") => Some(round),
            ("spec", "suffix_max") => Some(31),
            _ => None,
        };
        let mut shaped = Shaped::new(&mut target, vec![0, prompt.len()]);
        let batch = BatchMtp::new(&mut shaped, &mut drafter, 3).unwrap();
        let mut batch = batch.with_knobs(knob);
        let asks = (0..streams).map(|_| req(&prompt, 100)).collect();
        for events in run_all(&mut batch, asks) {
            assert_eq!(collect_ids(&events), want, "{exact}, {lone}, {round} rows");
        }
        drop(batch);
        shaped.widest
    };
    for rows in [4, 16] {
        assert_eq!(widest(1, (rows, 0), 1), rows);
        assert_eq!(widest(1, (0, rows), 1), rows);
    }
    // Every stream of a round gets the same share.
    assert_eq!([2, 3, 5].map(|n| widest(1, (0, 16), n)), [16, 15, 15]);
    // Controls: no cap, no exact drawing, two streams.
    assert!(widest(1, (0, 0), 1) > 16);
    assert!(widest(0, (16, 16), 1) > 16);
    assert!(widest(1, (16, 0), 2) > 16);
}

/// `spec:max_k` caps the drafts of a check, and answers stay.
#[test]
fn capped_depth_rows() {
    let pair = Pair::new(2, 64, "spec:exact_sampled=1").repeating();
    let prompt = [1, 2, 3, 4];
    let want = gen_ids(&mut pair.target(), req(&prompt, 40));
    let (mut target, mut drafter) = (pair.target(), pair.drafter());
    let mut widest = |most: usize| {
        let knob = move |k: &str, n: &str| match (k, n) {
            ("spec", "max_k") => Some(most),
            ("spec", "depth_probe" | "suffix_max") => Some(0),
            _ => None,
        };
        let mut shaped = Shaped::new(&mut target, vec![0, prompt.len()]);
        let batch = BatchMtp::new(&mut shaped, &mut drafter, 3).unwrap();
        let mut batch = batch.with_knobs(knob);
        for events in run_all(&mut batch, vec![req(&prompt, 40)]) {
            assert_eq!(collect_ids(&events), want, "at most {most} drafts");
        }
        drop(batch);
        shaped.widest
    };
    // Zero leaves the depth the server started with.
    assert_eq!([1, 2, 3, 0].map(&mut widest), [2, 3, 4, 4]);
}

/// Streams after each step, and whether any of them drafts.
fn phases(
    pair: &Pair,
    seed: Option<u64>,
    (users, suffix): (usize, usize),
) -> (Vec<(usize, bool)>, usize) {
    let mk = |first: u32, n: usize| Request {
        sampling: seed.map_or_else(Sampling::default, card),
        ..req(&[first, 5, 3, 7], n)
    };
    let mut plain = pair.target();
    let want = [mk(1, 100), mk(2, 6)].map(|ask| gen_ids(&mut plain, ask));
    let knob = move |k: &str, n: &str| match (k, n) {
        ("spec", "exact_sampled") => Some(1),
        ("spec", "draft_users") => Some(users),
        ("spec", "suffix_max") => Some(suffix),
        ("spec", "lone_rows") => Some(16),
        ("spec", "depth_probe") => Some(0),
        _ => None,
    };
    let (mut target, mut drafter) = (pair.target(), pair.drafter());
    let mut shaped = Shaped::new(&mut target, vec![0, 4]);
    let batch = BatchMtp::new(&mut shaped, &mut drafter, 3).unwrap();
    let mut batch = batch.with_knobs(knob);
    let ((first, long), (second, short)) = (sink(), sink());
    batch.submit(mk(1, 100), first);
    let mut late = Some(second);
    let mut seen = Vec::new();
    for step in 1.. {
        if !batch.step().unwrap() {
            break;
        }
        let active = batch.active.iter().map(|s| &s.seq);
        let all: Vec<_> = active.map(|s| (s.room(128), s.drafts.len())).collect();
        // Near its end an answer has little room.
        if all.iter().any(|&(room, _)| room > 3) {
            seen.push((all.len(), all.iter().any(|&(_, n)| n > 0)));
        }
        if step == 3 {
            batch.submit(mk(2, 6), late.take().expect("one short answer"));
        }
    }
    drop(batch);
    for (events, want) in [long, short].into_iter().zip(want) {
        let got: Vec<_> = events.try_iter().collect();
        assert_eq!(collect_ids(&got), want, "{seed:?}, {users} users, {suffix}");
    }
    seen.dedup();
    (seen, shaped.widest)
}

/// Rounds of more streams than `spec:draft_users` draft nothing.
#[test]
fn few_users_draft() {
    let pair = || Pair::new(2, 128, "spec:exact_sampled=1");
    let (model, repeats) = (pair(), pair().repeating());
    let phase = [(1, true), (2, false), (1, true)].to_vec();
    for seed in [None, Some(5)] {
        // Three drafts and an anchor, never beside another row.
        assert_eq!(phases(&model, seed, (1, 0)), (phase.clone(), 4));
        assert_eq!(phases(&repeats, seed, (1, 31)).0, phase);
        // Control: any number of streams drafts.
        let (any, widest) = phases(&model, seed, (0, 0));
        assert_eq!((any, widest), (vec![(1, true), (2, true), (1, true)], 8));
    }
}

/// Fixed draft lengths, no suffix drafts and `spec:draft_users`.
fn fixed(users: usize) -> impl Fn(&str, &str) -> Option<usize> {
    move |k, n| match (k, n) {
        ("spec", "draft_users") => Some(users),
        ("spec", "depth_probe" | "suffix_max") => Some(0),
        _ => None,
    }
}

/// A starting answer counts the others for `spec:draft_users`.
#[test]
fn starts_count_users() {
    let pair = Pair::new(2, 64, "");
    // One launch for both prompts, or one after the other.
    for together in [true, false] {
        for (users, want) in [(1, 0), (0, 3)] {
            let (mut target, mut drafter) = (pair.target(), pair.drafter());
            let batch = BatchMtp::new(&mut target, &mut drafter, 3).unwrap();
            let mut batch = batch.with_knobs(fixed(users));
            batch.submit(req(&[1, 5, 3], 20), Box::new(|_| true));
            if !together {
                batch.step().unwrap();
            }
            batch.submit(req(&[2, 4, 6], 20), Box::new(|_| true));
            // The round's check would cut the drafts itself.
            let new = SlotDraft::admit_local(&mut batch, false).unwrap();
            SlotDraft::admit(&mut batch, new, false).unwrap();
            SlotDraft::interleave(&mut batch).unwrap();
            let started = &batch.active[usize::from(!together)..];
            let made: Vec<_> = started.iter().map(|s| s.seq.drafts.len()).collect();
            assert_eq!(made, vec![want; 1 + usize::from(together)], "{users} users");
        }
    }
}

/// Beside a DFlash peer MTP drafts obey `spec:draft_users` too.
#[test]
fn peer_counts_users() {
    let mut c = mla_cfg(false, 16);
    (c.stack.max_seqs, c.stack.max_context) = (2, 64);
    let spec = target_spec(c.stack.vocab, c.stack.hidden, c.stack.layers, false);
    // Its context fits one block, so every round picks MTP.
    let d = dflash::Config::toy(&spec, 4, 0, 2, 4);
    c.stack.taps = [d.tap_layers(), vec![mtp::tap_layer(&c)]].concat();
    let (tg, dg) = (mla::stepper::<mla::Moe>(&c), dflash::stepper::<()>(&d));
    let mg = mtp::stepper::<mla::Moe>(&mtp::config(&c, false));
    let (tw, dw) = (weights(&tg, &mut Noise(79)), weights(&dg, &mut Noise(83)));
    let (mw, s) = (weights(&mg, &mut Noise(89)), host_settings());
    // Drafts by position while the first answer runs alone.
    let run = |users: usize, company: bool| {
        let mut target = open_target(&tg, &tw, 64, &s);
        let mut peer = open_drafter(&dg, &dw, 4, 4, 0, &s);
        let mut drafter = open_mtp(&mg, &mw, 64, &s);
        let choice = DualSelector::new(SpecLen::fixed(3), SpecLen::fixed(2));
        let batch = BatchMtp::new_dual(&mut target, &mut peer, &mut drafter, 2, choice);
        let mut batch = batch.unwrap().with_knobs(fixed(users));
        let (mut alone, mut beside) = (BTreeMap::new(), 0);
        batch.submit(req(&[1, 5, 3], 40), Box::new(|_| true));
        for step in 1.. {
            if !batch.step().unwrap() {
                break;
            }
            match &batch.active[..] {
                // The round that ends the other answer still counts it.
                [one] if one.seq.drafts.is_empty() => {}
                [one] => _ = alone.insert(one.seq.start, one.seq.drafts.clone()),
                all => beside += all.iter().map(|s| s.seq.drafts.len()).sum::<usize>(),
            }
            if step == 3 && company {
                batch.submit(req(&[2, 4, 6], 8), Box::new(|_| true));
            }
        }
        (alone, beside)
    };
    let (alone, _) = run(0, false);
    assert!(run(0, true).1 > 0, "no drafts beside another answer");
    let (after, beside) = run(1, true);
    assert_eq!(beside, 0, "drafts beside another answer");
    // Rounds without drafts still fed the drafter its rows.
    let shared = after.iter().filter(|(at, _)| alone.contains_key(at));
    let pairs: Vec<_> = shared.map(|(at, made)| (at, made, &alone[at])).collect();
    assert!(pairs.len() > 8, "{pairs:?}");
    assert!(pairs.iter().all(|(_, a, b)| a == b), "{pairs:?}");
}

/// `len` ids that begin with `first`.
fn ids_from(first: u32, len: usize) -> Vec<u32> {
    let next = |i| (i * 7 + i / 5 + first) % 13 + 1;
    [first]
        .into_iter()
        .chain((1..len as u32).map(next))
        .collect()
}

/// Where `plain` launches cut `prompt`, as first row and rows.
fn plain_cuts(plain: &mut Engine, prompt: &[u32], chunk: usize) -> Vec<(usize, usize)> {
    let starts = Arc::<Mutex<Vec<usize>>>::default();
    let mut batch = Batch::new(plain, Box::new(Starts(starts.clone())));
    batch.budget(chunk);
    batch.reuse();
    let (sink, _events) = sink();
    batch.submit(req(prompt, 2), sink);
    while batch.step().unwrap() {}
    let starts = starts.lock().unwrap();
    let cuts = starts.windows(2).map(|w| (w[0], w[1] - w[0]));
    cuts.filter(|cut| cut.0 < prompt.len()).collect()
}

/// Launches until each of `users` asks has a token.
fn begun(users: usize, (join, order): (usize, usize)) -> Vec<usize> {
    let many = users > 4;
    // Of four, the long one ends in a wide launch.
    let (long, chunk) = if many { (330, 128) } else { (520, 256) };
    let paged = Recipe {
        kept: Engine::paged_layout(),
        ..Recipe::default()
    };
    let pair = Pair::new(users as u64, 576, "spec:exact_sampled=1").on(paged);
    let len = |i| match i {
        1 => long,
        _ if i % 2 == 0 => 34,
        _ => 20 + i,
    };
    let texts: Vec<_> = (0..users)
        .map(|i| ids_from(20 + i as u32, len(i)))
        .collect();
    let mk = |i: usize| Request {
        sampling: match i % 3 {
            0 => Sampling::default(),
            _ => card(i as u64),
        },
        ..req(&texts[i], 8)
    };
    let mut plain = pair.target();
    let want: Vec<_> = (0..users).map(|i| gen_ids(&mut plain, mk(i))).collect();
    let (mut target, mut drafter) = (pair.target(), pair.drafter());
    let mut shaped = Shaped::new(&mut target, vec![0]);
    let launches = shaped.launches.clone();
    let knob = move |k: &str, n: &str| match (k, n) {
        ("spec", "exact_sampled") => Some(1),
        ("spec", "join_rows") => Some(join),
        ("spec", "prompt_order") => Some(order),
        ("spec", "headroom_rows") => Some(0),
        // Many draft for one alone and leave rows for later.
        ("spec", "draft_users" | "store_plain" | "late_pages") => Some(many.into()),
        ("spec", "late_rows") => Some(usize::from(many) * 128),
        _ => None,
    };
    let batch = BatchMtp::new(&mut shaped, &mut drafter, 3).unwrap();
    let mut batch = batch.with_knobs(knob).with_prefill_chunk(chunk);
    assert!(batch.reuse());
    let kept = texts.iter().step_by(2);
    run_all(&mut batch, kept.map(|text| req(text, 2)).collect());
    launches.lock().unwrap().clear();
    let mut answers = Vec::new();
    for i in 0..users {
        let (sink, events) = sink();
        batch.submit(mk(i), sink);
        answers.push((Vec::new(), events));
    }
    let mut begun = vec![0; users];
    while batch.step().unwrap() {
        for ((got, events), begun) in answers.iter_mut().zip(&mut begun) {
            got.extend(events.try_iter());
            if *begun == 0 && !collect_ids(got).is_empty() {
                *begun = launches.lock().unwrap().len();
            }
        }
    }
    drop(batch);
    for (i, (got, _)) in answers.iter().enumerate() {
        assert_eq!(collect_ids(got), want[i], "ask {i} of {users}, join {join}");
        let skip = usize::from(i % 2 == 0) * (texts[i].len() - 1);
        assert_eq!(kept_k(got).unwrap_or(0), skip, "ask {i} of {users}");
    }
    let launches = launches.lock().unwrap();
    // A slot's first row tells whose prompt it has.
    let mut fed = BTreeMap::new();
    for part in launches
        .iter()
        .flat_map(|l| l.chunk_by(|a, b| a.slot == b.slot))
    {
        let (at, token) = (part[0].position as usize, part[0].token);
        let mine = |i: &usize| (at > 0) == i.is_multiple_of(2) && texts[*i][at] == token;
        let entry = fed.entry(part[0].slot);
        let (_, cuts) = entry.or_insert_with(|| ((0..users).find(mine).unwrap(), Vec::new()));
        cuts.push((at, part.len()));
    }
    assert_eq!(fed.len(), users);
    for (who, cuts) in fed.values() {
        let mut want = plain_cuts(&mut plain, &texts[*who], chunk);
        if who.is_multiple_of(2) {
            want.drain(..want.len() - 1);
        }
        assert!(cuts.starts_with(&want), "{cuts:?} for {want:?}");
    }
    // Rows that make a first token stay on decode kernels.
    for rows in launches.iter() {
        let ends = |r: &Row| r.position as usize + 1 == texts[fed[&r.slot].0].len();
        let alone = rows.iter().all(|r| r.slot == rows[0].slot);
        assert!(alone || rows.len() <= 16 || !rows.iter().any(ends));
    }
    begun
}

/// Four asks that arrive together get their first tokens together.
#[test]
fn asks_begin_together() {
    // Kept prompts share the first check.
    assert_eq!(begun(4, (16, 0)), [1, 7, 1, 9]);
    // Then short ones go before long ones.
    assert_eq!(begun(4, (16, 1)), [1, 9, 1, 3]);
}

/// Control: one after the other, a launch and check each.
#[test]
fn asks_begin_apart() {
    assert_eq!(begun(4, (0, 0)), [2, 8, 10, 14]);
}

/// So do sixteen. Without both knobs the last waits 52.
#[test]
fn many_begin_together() {
    let short = (0..7).flat_map(|i| [1, 3 + 2 * i]);
    let all: Vec<_> = [1, 21].into_iter().chain(short).collect();
    assert_eq!(begun(16, (16, 1)), all);
}

/// Runs `drive` on a batch with `order`, 32 a piece.
fn ordered(pair: &Pair, order: usize, drive: impl FnOnce(BatchMtp<'_>)) {
    let (mut target, mut drafter) = (pair.target(), pair.drafter());
    let batch = BatchMtp::new(&mut target, &mut drafter, 3).unwrap();
    let batch = batch.with_knobs(|k, n| match (k, n) {
        ("spec", "exact_sampled") => Some(1),
        ("spec", "prompt_order") => Some(order),
        ("spec", "join_rows") => Some(16),
        // Servers with ranks or pages never pack.
        ("spec", "pack_prefill") => Some(0),
        _ => None,
    });
    drive(batch.with_prefill_chunk(32));
}

/// Endless short prompts do not starve a long one.
#[test]
fn long_prompt_ends() {
    let pair = Pair::new(5, 320, "spec:exact_sampled=1");
    let (rows, short) = (200, 30);
    let long = ids_from(1, rows);
    let want = gen_ids(&mut pair.target(), req(&long, 4));
    for order in [1, 2] {
        ordered(&pair, order, |mut batch| {
            let (first, events) = sink();
            batch.submit(req(&long, 4), first);
            let (mut got, mut others, mut before) = (Vec::new(), Vec::new(), 0);
            while collect_ids(&got).is_empty() {
                for i in 0..2 {
                    let (next, waits) = sink();
                    batch.submit(req(&ids_from(2 + i, short), 1), next);
                    others.push(waits);
                }
                batch.step().unwrap();
                // Each short one answers with one token.
                let ids = others
                    .iter()
                    .map(|o| collect_ids(&o.try_iter().collect::<Vec<_>>()));
                before += ids.map(|ids| ids.len()).sum::<usize>();
                got.extend(events.try_iter());
            }
            eprintln!("order {order}: {before} short ones went first");
            // It ends once each slot could have run as much.
            assert!(before > 2 && (before - 4) * short <= 5 * rows);
            while collect_ids(&got).len() < 4 {
                batch.step().unwrap();
                got.extend(events.try_iter());
            }
            assert_eq!(collect_ids(&got), want);
        });
    }
}

/// A short prompt waits at most a piece per other.
#[test]
fn short_prompt_passes_queue() {
    let pair = Pair::new(5, 320, "spec:exact_sampled=1");
    let mut asks: Vec<_> = (1..5).map(|i| ids_from(i, 160)).collect();
    asks.push(ids_from(9, 20));
    let mut plain = pair.target();
    let want = asks.iter().map(|p| gen_ids(&mut plain, req(p, 4)));
    let want: Vec<_> = want.collect();
    // Rounds until its first token, sent after `early` rounds.
    let passes = |order: usize, early: usize| {
        let mut rounds = 0;
        ordered(&pair, order, |mut batch| {
            let put = |i: usize, batch: &mut BatchMtp<'_>| {
                let (to, events) = sink();
                batch.submit(req(&asks[i], 4), to);
                events
            };
            let mut events: Vec<_> = (0..4).map(|i| put(i, &mut batch)).collect();
            (0..early).for_each(|_| assert!(batch.step().unwrap()));
            events.push(put(4, &mut batch));
            let mut got = vec![Vec::new(); 5];
            while batch.step().unwrap() {
                rounds += usize::from(collect_ids(&got[4]).is_empty());
                for (got, events) in got.iter_mut().zip(&events) {
                    got.extend(events.try_iter());
                }
            }
            for (got, want) in got.iter().zip(&want) {
                assert_eq!(&collect_ids(got), want, "order {order}, after {early}");
            }
        });
        rounds
    };
    let waited: Vec<_> = (0..24).step_by(4).map(|early| passes(2, early)).collect();
    // By rows left it waits for whole prompts.
    let control = passes(1, 8);
    eprintln!("rounds until the first token: {waited:?}, by rows left {control}");
    assert!(waited.iter().all(|&rounds| rounds <= 5) && control > 5);
}

struct SubmitSpy(
    Box<dyn tessera_run::Run>,
    Arc<std::sync::atomic::AtomicUsize>,
);

impl tessera_run::Run for SubmitSpy {
    fn base(&self) -> &tessera_run::Base {
        self.0.base()
    }
    fn base_mut(&mut self) -> &mut tessera_run::Base {
        self.0.base_mut()
    }
    fn device(&self) -> String {
        self.0.device()
    }
    fn platform(&self) -> tessera_run::Platform {
        self.0.platform()
    }
    fn precision(&self) -> tessera_lower::Precision {
        self.0.precision()
    }
    fn replan(&mut self, p: &tessera_lower::Plan) -> Result<(), tessera_run::Error> {
        self.0.replan(p)
    }
    fn replan_shared(&mut self, p: Arc<tessera_lower::Plan>) -> Result<(), tessera_run::Error> {
        self.0.replan_shared(p)
    }
    fn read(&self, s: tessera_lower::Slot) -> Result<tessera_interp::Tensor, tessera_run::Error> {
        self.0.read(s)
    }
    fn ids(&self, s: tessera_lower::Slot) -> Result<Vec<u32>, tessera_run::Error> {
        self.0.ids(s)
    }
    fn repeat(&mut self, s: usize, n: usize) -> Result<f64, tessera_run::Error> {
        self.0.repeat(s, n)
    }
    fn write(
        &mut self,
        s: tessera_lower::Slot,
        v: tessera_engine::testing::View,
    ) -> Result<(), tessera_run::Error> {
        self.0.write(s, v)
    }
    fn submit(&mut self, s: std::ops::Range<usize>) -> Result<(), tessera_run::Error> {
        self.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.0.submit(s)
    }
    fn queue(&mut self, s: std::ops::Range<usize>) -> Result<(), tessera_run::Error> {
        self.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.0.queue(s)
    }
}

/// Deferred steady tokens flush on the next drafter submit.
#[test]
fn defer_draft_flush() {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    use tessera_engine::Event;
    use tessera_engine::testing::{set_test_arch, wrap_runner};
    use tessera_speculate::MtpSpeculate;

    let mut c = mla_cfg(false, 16);
    (c.stack.max_seqs, c.stack.max_context) = (2, 64);
    c.stack.taps = vec![mtp::tap_layer(&c)];
    let (tg, mg) = (
        mla::stepper::<mla::Moe>(&c),
        mtp::stepper::<mla::Moe>(&mtp::config(&c, false)),
    );
    let (tw, mw, s) = (
        weights(&tg, &mut Noise(79)),
        weights(&mg, &mut Noise(89)),
        host_settings(),
    );
    let prompt = [1u32, 2, 3, 4];
    let want = gen_ids(&mut open_target(&tg, &tw, 64, &s), req(&prompt, 12));

    let check = |batched: bool, stateful: bool| {
        let pair = stateful.then(|| Pair::new(2, 64, ""));
        let (mut target, mut drafter, expect) = match &pair {
            Some(p) => (
                p.target(),
                p.drafter(),
                gen_ids(&mut p.target(), req(&prompt, 12)),
            ),
            None => (
                open_target(&tg, &tw, 64, &s),
                open_mtp(&mg, &mw, 64, &s),
                want.clone(),
            ),
        };
        set_test_arch(&mut target, "0xe223");
        let target_submits = Arc::new(AtomicUsize::new(0));
        let ts_spy = target_submits.clone();
        wrap_runner(&mut target, |r| Box::new(SubmitSpy(r, ts_spy)));
        let pending = Arc::new(Mutex::new(None::<(usize, usize)>));
        let flushed = Arc::new(AtomicUsize::new(0));
        let (p_cb, f_cb, ts_cb) = (pending.clone(), flushed.clone(), target_submits.clone());
        target.attach_answers(
            Arc::new(move || {
                if let Some((at, emitted)) = p_cb.lock().unwrap().take() {
                    let now = ts_cb.load(Relaxed);
                    if now == at {
                        f_cb.fetch_add(1, Relaxed);
                    } else {
                        assert_eq!(now, at + 1, "waited past one submit");
                        assert!(stateful || emitted == 11, "unflushed draft at {emitted}");
                        f_cb.fetch_add(1, Relaxed);
                    }
                }
            }),
            Arc::new(|_| {}),
        );
        let mut defer = tessera_lower::Knobs::default();
        defer.parse("answers:defer=1").unwrap();
        target.set_knobs(&defer);
        assert!(target.defers_answers());

        let got = Arc::new(Mutex::new(Vec::<u32>::new()));
        let (g_cb, p_sink, ts_sink) = (got.clone(), pending.clone(), target_submits.clone());
        let mut on_event = move |e: Event| -> bool {
            match e {
                Event::Token(id) => {
                    let mut out = g_cb.lock().unwrap();
                    out.push(id);
                    if out.len() > 1 {
                        *p_sink.lock().unwrap() = Some((ts_sink.load(Relaxed), out.len()));
                    }
                }
                Event::Done(_) | Event::Error { .. } => *p_sink.lock().unwrap() = None,
                _ => {}
            }
            true
        };
        if batched {
            let mut batch = BatchMtp::new(&mut target, &mut drafter, 3).unwrap();
            batch.submit(req(&prompt, 12), Box::new(on_event));
            while batch.step().unwrap() {}
        } else {
            let mut spec = MtpSpeculate::new(&mut target, &mut drafter, 3).unwrap();
            spec.generate(req(&prompt, 12), &mut on_event).unwrap();
        }
        assert_eq!(*got.lock().unwrap(), expect);
        assert!(flushed.load(Relaxed) >= 2);
        assert!(pending.lock().unwrap().is_none());
    };
    check(true, false);
    check(false, false);
    check(true, true);
    check(false, true);
}
