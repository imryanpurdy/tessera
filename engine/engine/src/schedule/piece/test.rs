//! Tests of a pause that look inside the batch.

use crate::testing::{
    collect_ids, even_place, float_weights, host_settings, image, loopback_links, req,
};
use crate::{
    Allowed, Batch, Cancel, Engine, Event, Fair, Fault, Guide, Hooks, Policy, Recipe, Row, Seq,
};
use std::sync::mpsc::{Receiver, channel};
use tessera_engine_comm::{Sockets, Transport};
use tessera_kv::KvConfig;
use tessera_models::mistral5::{Config, Moe, stepper};

/// Rows of a prompt piece, two pages.
const PIECE: usize = 128;

/// A prompt's length and first token, and its answer's length.
type Ask = ((u32, u32), usize);

/// Every slice pauses.
const SHORT: &str = "spec:slice_ms=1";
/// Pieces run in one slice once their time is known.
const LONG: &str = "spec:slice_ms=10000";

/// The small model, `rows` in its pool, on `links`.
fn open(rows: usize, slice: &str, links: Option<[Sockets; 2]>) -> Engine {
    open_to(256, rows, slice, links)
}

/// The same with a context of `ctx`.
fn open_to(ctx: usize, rows: usize, slice: &str, links: Option<[Sockets; 2]>) -> Engine {
    let mut cfg = Config::mistral5_small();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (5, ctx as u64);
    let g = stepper::<Moe>(&cfg);
    let (w, mut recipe, set) = (float_weights(&g, 3), Recipe::default(), host_settings());
    recipe.share_kept(rows);
    let set_too = [
        "spec:prefill_slices=16",
        "scratch:pause_rows=1",
        "batch:alone=1",
    ];
    for knob in slice.split(' ').chain(set_too) {
        recipe.shape.parse(knob).unwrap();
    }
    let at = (&recipe, &set);
    let opened = match links {
        Some([sums, control]) => Engine::open_ranked(
            g,
            ctx,
            at,
            even_place(sums.ranks()),
            sums,
            Box::new(control),
        ),
        None => Engine::open(g, ctx, at.0, at.1),
    };
    let mut e = opened.unwrap();
    e.load(&w).unwrap();
    e
}

/// Runs `check` on the first of two ranks.
fn on_ranks(rows: usize, slice: &'static str, check: impl FnOnce(&mut Engine)) {
    let [[s0, s1], [c0, c1]] = loopback_links();
    let peer = move || open(rows, slice, Some([s1, c1])).follow().unwrap();
    let peer = std::thread::spawn(peer);
    let mut e = open(rows, slice, Some([s0, c0]));
    check(&mut e);
    e.dismiss().unwrap();
    peer.join().unwrap();
}

/// A batch that keeps the prompts it has read.
fn keeping(e: &mut Engine) -> Batch<'_> {
    let mut batch = Batch::new(e, Box::new(Fair));
    batch.budget(PIECE);
    batch.reuse();
    batch
}

fn ask(batch: &mut Batch<'_>, asked: Ask) -> Receiver<Event> {
    ask_until(batch, asked, None)
}

/// Asks for an answer that `cancel` may end.
fn ask_until(
    batch: &mut Batch<'_>,
    ((len, add), most): Ask,
    cancel: Option<&Cancel>,
) -> Receiver<Event> {
    let tokens: Vec<u32> = (0..len).map(|i| (i * 7 + add) % 60).collect();
    let mut request = req(&tokens, most);
    (request.logprobs, request.cancel) = (Some(20), cancel.cloned());
    let (to, events) = channel();
    batch.submit(request, Box::new(move |e| to.send(e).is_ok()));
    events
}

/// Token ids, and the odds of the first, printed exactly.
fn answer(events: impl IntoIterator<Item = Event>) -> (Vec<u32>, String) {
    let events: Vec<Event> = events.into_iter().collect();
    let odds = events.iter().find(|e| matches!(e, Event::Logprob(_)));
    (collect_ids(&events), format!("{odds:?}"))
}

/// Steps until `events` hold a token.
fn first_token(batch: &mut Batch<'_>, events: &Receiver<Event>) {
    while answer(events.try_iter()).0.is_empty() {
        assert!(batch.step().unwrap());
    }
}

/// The answer to `asked` with nobody else.
fn alone(batch: &mut Batch<'_>, asked: Ask) -> (Vec<u32>, String) {
    let events = ask(batch, asked);
    while batch.step().unwrap() {}
    answer(events.try_iter())
}

/// A growing answer takes a kept prompt's page meanwhile.
#[test]
fn pool_yields_in_pause() {
    on_ranks(3 * PIECE, SHORT, |e| yields_in_pause(&mut keeping(e)));
}

fn yields_in_pause(batch: &mut Batch<'_>) {
    let (brief, long) = (((60, 4), 7), ((200, 3), 2));
    let want = [brief, long].map(|asked| alone(batch, asked).0);
    // Newer prompts push both out and fill the pool.
    for add in 5..11 {
        alone(batch, ((60, add), 1));
    }
    let first = ask(batch, brief);
    let mut got = [Vec::new(), Vec::new()];
    while got[0].len() < 4 {
        assert!(batch.step().unwrap());
        got[0].extend(answer(first.try_iter()).0);
    }
    let second = ask(batch, long);
    let (mut thrown, mut ended) = (false, false);
    loop {
        let kept = |b: &Batch<'_>| b.totals().unwrap().pool.kept_runs;
        let (paused, runs, had) = (batch.piece.is_some(), kept(batch), got[0].len());
        if !batch.step().unwrap() {
            break;
        }
        got[0].extend(answer(first.try_iter()).0);
        got[1].extend(answer(second.try_iter()).0);
        if paused && batch.piece.is_some() {
            thrown |= kept(batch) < runs;
            ended |= had < 7 && got[0].len() == 7;
        }
    }
    assert!(thrown && ended, "{thrown} {ended}");
    assert_eq!(got, want);
}

/// A state from the last launch reaches every rank's store.
#[test]
fn stores_hold_states() {
    let stored = |links| {
        let mut e = open(4 * PIECE, SHORT, Some(links));
        let store = KvConfig::parse("ram:,size=16M,keep=all").unwrap();
        e.set_kv_store(&store).unwrap();
        e
    };
    let saves = |e: &Engine| e.kv_store_stats().unwrap().saves;
    let [[s0, s1], [c0, c1]] = loopback_links();
    let peer = std::thread::spawn(move || {
        let mut e = stored([s1, c1]);
        e.follow().unwrap();
        saves(&e)
    });
    let mut e = stored([s0, c0]);
    // Its caller leaves once the prompt's end is saved.
    let (mut batch, cancel) = (keeping(&mut e), Cancel::default());
    let first = ask_until(&mut batch, ((PIECE as u32, 1), 9), Some(&cancel));
    first_token(&mut batch, &first);
    cancel.set();
    while batch.step().unwrap() {}
    drop(batch);
    e.dismiss().unwrap();
    let pages = (PIECE / 64) as u64;
    assert!(saves(&e) > pages, "a state beside the pages");
    assert_eq!(peer.join().unwrap(), saves(&e));
}

/// A waiting note goes out before a picture.
#[test]
fn notes_precede_a_picture() {
    on_ranks(3 * PIECE, SHORT, |e| {
        e.clear_state_snaps(0, &[]);
        assert!(e.require_synced().is_err());
        e.set_slot_visual(0, Some(image(0, [1, 1], vec![1.0; 2])));
        assert!(e.has_slot_visual(0) && e.require_synced().is_ok());
    });
}

/// Feeds prompts only, so that answers stand still.
struct Prompts;

impl Policy for Prompts {
    fn pick(&mut self, seqs: &[&Seq], budget: usize) -> Vec<Row> {
        let prompt = |s: &&Seq| s.fed < s.prompt_len;
        let prompts: Vec<&Seq> = seqs.iter().copied().filter(prompt).collect();
        Fair.pick(&prompts, budget)
    }
}

const BRIEF: Ask = ((20, 1), 30);

/// An answer that `cancel` ends, beside a paused piece.
fn pause_beside(
    batch: &mut Batch<'_>,
    (long, cancel): (Ask, &Cancel),
    both: bool,
) -> [Receiver<Event>; 2] {
    let first = ask_until(batch, BRIEF, Some(cancel));
    first_token(batch, &first);
    let long = ask_until(batch, long, both.then_some(cancel));
    assert!(batch.step().unwrap() && batch.piece.is_some());
    [first, long]
}

/// Slices that run alone still send the notes.
#[test]
fn notes_without_answers() {
    on_ranks(8 * PIECE, SHORT, |e| {
        let long = ((200, 2), 1);
        let want = alone(&mut keeping(e), long);
        let mut batch = Batch::new(e, Box::new(Prompts));
        batch.budget(PIECE);
        batch.reuse();
        let cancel = Cancel::default();
        let [_first, slow] = pause_beside(&mut batch, (long, &cancel), false);
        cancel.set();
        assert!(batch.step().unwrap() && batch.active.len() == 1);
        while batch.step().unwrap() {}
        assert_eq!(answer(slow.try_iter()), want);
    });
}

/// A paused prompt leaves in the turn that queues notes.
#[test]
fn paused_prompt_leaves() {
    on_ranks(8 * PIECE, SHORT, |e| {
        let long = ((200, 5), 3);
        let want = alone(&mut keeping(e), long);
        let (mut batch, cancel) = (keeping(e), Cancel::default());
        let _gone = pause_beside(&mut batch, (long, &cancel), true);
        cancel.set();
        while batch.step().unwrap() {}
        assert!(batch.piece.is_none() && batch.active.is_empty());
        assert_eq!(alone(&mut batch, long), want);
    });
}

/// A piece of one slice takes the queued notes along.
#[test]
fn slice_takes_notes() {
    on_ranks(8 * PIECE, LONG, |e| {
        let (long, stays) = (((200, 2), 3), ((24, 9), 40));
        let mut batch = keeping(e);
        let want = [stays, long].map(|asked| alone(&mut batch, asked));
        drop(batch);
        let mut batch = keeping(e);
        let (first, cancel) = (ask(&mut batch, stays), Cancel::default());
        assert!(batch.step().unwrap());
        // The first piece runs by count and is timed.
        let [_gone, timed] = pause_beside(&mut batch, (((200, 5), 1), &cancel), false);
        first_token(&mut batch, &timed);
        let slow = ask(&mut batch, long);
        cancel.set();
        assert!(batch.step().unwrap());
        assert!(batch.piece.is_none() && batch.active.len() == 2);
        while batch.step().unwrap() {}
        assert_eq!([first, slow].map(|e| answer(e.try_iter())), want);
    });
}

/// A prompt that lost its saved layers starts again.
#[test]
fn lost_piece_restarts() {
    on_ranks(8 * PIECE, SHORT, |e| {
        let asks: [Ask; 2] = [BRIEF, ((200, 5), 3)];
        let want = asks.map(|asked| alone(&mut keeping(e), asked));
        let mut batch = keeping(e);
        let first = ask(&mut batch, asks[0]);
        (0..3).for_each(|_| assert!(batch.step().unwrap()));
        let slow = ask(&mut batch, asks[1]);
        assert!(batch.step().unwrap() && batch.piece.is_some());
        batch.engine.runner.clear_stash();
        assert!(batch.step().unwrap() && batch.piece.is_none());
        assert!(batch.engine.pieces.said.contains(&"lost"));
        while batch.step().unwrap() {}
        assert_eq!([first, slow].map(|e| answer(e.try_iter())), want);
    });
}

/// Ends a batch while a prompt's piece is paused.
fn end_in_a_pause(e: &mut Engine) {
    let mut batch = Batch::new(e, Box::new(Fair));
    batch.budget(PIECE);
    let first = ask(&mut batch, ((3, 1), 9));
    assert!(batch.step().unwrap());
    let second = ask(&mut batch, ((200, 2), 1));
    assert!(batch.step().unwrap() && batch.piece.is_some());
    drop((batch, first, second));
    assert!(e.pieces.paused.is_some());
}

#[test]
fn ended_batch_forgets() {
    let [[s0, s1], [c0, c1]] = loopback_links();
    let peer = std::thread::spawn(move || {
        let mut e = open(3 * PIECE, SHORT, Some([s1, c1]));
        let mut forgot = Vec::new();
        // A tune stops this rank for a look inside.
        while e.heed().unwrap().is_some() {
            forgot.push(e.pieces.paused.is_none());
        }
        forgot.push(e.pieces.paused.is_none());
        forgot
    });
    let mut e = open(3 * PIECE, SHORT, Some([s0, c0]));
    end_in_a_pause(&mut e);
    e.tune_ranks(b"1").unwrap();
    drop(Batch::new(&mut e, Box::new(Fair)));
    assert!(e.pieces.paused.is_none());
    e.tune_ranks(b"2").unwrap();
    end_in_a_pause(&mut e);
    // In service every launch would fail without its notes.
    let notes = e.pending_state_ops.take();
    assert!(e.fill_next(false).is_err() && e.pieces.paused.is_none());
    e.pending_state_ops = notes;
    end_in_a_pause(&mut e);
    e.dismiss().unwrap();
    assert!(e.pieces.paused.is_none());
    assert_eq!(peer.join().unwrap(), [false, true, true]);
}

/// A request needing a larger pool waits for the piece.
#[test]
fn pool_grows_after_pause() {
    let mut e = open(8 * PIECE, SHORT, None);
    let asks: [Ask; 3] = [((20, 1), 30), ((200, 2), 2), ((250, 5), 2)];
    let mut batch = keeping(&mut e);
    let want = asks.map(|asked| alone(&mut batch, asked));
    drop(batch);
    (e.min_pool_pages, e.max_pool_pages) = (4, 16);
    assert_eq!(e.resize_kv_pool(4).unwrap(), 4);
    let mut batch = keeping(&mut e);
    let size = |b: &Batch<'_>| b.totals().unwrap().pool.size;
    let first = ask(&mut batch, asks[0]);
    (0..3).for_each(|_| assert!(batch.step().unwrap()));
    let long = ask(&mut batch, asks[1]);
    assert!(batch.step().unwrap() && batch.piece.is_some());
    let (last, paused) = (ask(&mut batch, asks[2]), size(&batch));
    let mut turns = 0;
    while batch.piece.is_some() {
        assert_eq!((size(&batch), batch.waiting.len()), (paused, 1));
        assert!(batch.step().unwrap());
        turns += 1;
    }
    while batch.step().unwrap() {}
    assert!(turns > 1 && size(&batch) > paused, "{turns}");
    let got = [first, long, last].map(|events| answer(events.try_iter()));
    assert_eq!(got, want);
}

/// Forces so many tokens behind the first pick.
struct Name(usize, bool);

impl Guide for Name {
    fn allowed(&mut self) -> Result<Allowed, Fault> {
        Ok(Allowed::Any)
    }
    fn forced(&mut self) -> Vec<u32> {
        let n = if self.1 {
            std::mem::take(&mut self.0)
        } else {
            0
        };
        (0..n as u32).map(|i| i % 40 + 1).collect()
    }
    fn accept(&mut self, _: u32) -> Result<(), Fault> {
        self.1 = true;
        Ok(())
    }
}

/// Five answers with names, a step's and an answer's rows.
fn named(knob: &str) -> (Vec<Vec<u32>>, [usize; 2]) {
    let mut e = open(1280, knob, None);
    let mut batch = keeping(&mut e);
    let names = [0, 20, 3, 0, 9];
    let answers = (1..).zip(names).map(|(first, name)| {
        let (tx, rx) = channel();
        let mut r = req(&[first, 5, 3, 7], name + 6);
        r.guide = (name > 0).then(|| Box::new(Name(name, false)) as _);
        batch.submit(r, Box::new(move |e| tx.send(e).is_ok()));
        rx
    });
    let answers: Vec<Receiver<Event>> = answers.collect();
    let mut widest = [0; 2];
    loop {
        let begun = batch.active.len() == 5 && batch.active.iter().all(|s| !s.bulk());
        let fed = |b: &Batch<'_>| -> Vec<(u32, u64, usize)> {
            b.active.iter().map(|s| (s.slot, s.waited, s.fed)).collect()
        };
        let before = fed(&batch);
        if !batch.step().unwrap() {
            break;
        }
        for (slot, waited, at) in fed(&batch).into_iter().filter(|_| begun) {
            let was = before.iter().find(|b| b.0 == slot).expect("an old answer");
            assert!(at > was.2, "slot {slot} stood still");
            widest[0] = widest[0].max((waited - was.1) as usize);
            widest[1] = widest[1].max(at - was.2);
        }
    }
    let ids = |rx: Receiver<Event>| collect_ids(&rx.try_iter().collect::<Vec<_>>());
    (answers.into_iter().map(ids).collect(), widest)
}

/// Forced tokens past `spec:step_rows` wait, and answers stay.
#[test]
fn steps_stay_bounded() {
    let (want, widest) = named("spec:step_rows=0 spec:slot_rows=4");
    assert!(widest.iter().all(|&n| n > 8), "{widest:?} rows");
    let (ids, widest) = named("spec:step_rows=8");
    assert_eq!((&ids, widest[0]), (&want, 8));
    let (ids, widest) = named("spec:step_rows=64 spec:slot_rows=4");
    assert_eq!((ids, widest[1]), (want, 4));
    assert!(widest[0] > 8, "{widest:?} rows");
}

/// Launches that read all prompts, where each begins and ends.
fn readings(batch: &mut Batch<'_>) -> Vec<(u32, usize)> {
    let mut out = Vec::new();
    batch.admit().unwrap();
    while let Some((_, rows)) = batch.prompt_rows() {
        out.push((rows[0].position, rows.len()));
        assert!(batch.step().unwrap());
    }
    out
}

/// One answer, its prompt's launches, and those behind a pause.
fn read_twice(knob: &str, pause: bool) -> ([Vec<(u32, usize)>; 2], Vec<u32>) {
    let mut e = open(1280, knob, None);
    let mut batch = Batch::new(&mut e, Box::new(Fair));
    batch.budget(40);
    let events = ask(&mut batch, ((100, 3), 40));
    let first = readings(&mut batch);
    while batch.active[0].fed < 130 {
        assert!(batch.step().unwrap());
    }
    if pause {
        let answer = batch.active.remove(0);
        batch.pause(answer);
    }
    let second = readings(&mut batch);
    while batch.step().unwrap() {}
    ([first, second], answer(events.try_iter()).0)
}

/// A paused answer is read again in its own steps.
#[test]
fn paused_answer_keeps_steps() {
    let bound = "spec:step_rows=64 spec:slot_rows=8";
    let (_, want) = read_twice(bound, false);
    let ([first, second], ids) = read_twice(bound, true);
    assert_eq!(ids, want);
    assert_eq!(first, [(0, 40), (40, 40), (80, 20)]);
    let (prompt, answer) = second.split_at(first.len());
    assert_eq!(prompt, first);
    assert!(answer.len() >= 3 && answer.iter().all(|&(_, n)| n <= 8));
    // Control: without the bound one launch holds both.
    let ([_, second], _) = read_twice("spec:step_rows=0", true);
    assert!(second.contains(&(80, 40)), "{second:?}");
}

/// A second reading keeps the prompt's last rows apart too.
#[test]
fn second_reading_splits_alike() {
    let mut e = open_to(1024, 3072, "spec:step_rows=64", None);
    let mut batch = keeping(&mut e);
    batch.budget(512);
    let _events = ask(&mut batch, ((600, 3), 60));
    let first = readings(&mut batch);
    assert!(first.len() == 3 && first[1].0 == 512, "{first:?}");
    while batch.active[0].fed < 630 {
        assert!(batch.step().unwrap());
    }
    let answer = batch.active.remove(0);
    batch.pause(answer);
    batch.admit().unwrap();
    let again = &batch.active[0];
    assert!(again.fed > 88 && again.start_pos == 0, "{}", again.fed);
    assert_eq!(batch.cut_limit_at(again, 512), first[1].1);
}

/// A repeated request cuts its prompt as the first did.
#[test]
fn repeats_cut_alike() {
    // Unbounded steps join the last rows to the piece.
    for (rows, joined) in [(64, false), (0, true)] {
        let mut e = open_to(1024, 3072, &format!("spec:step_rows={rows}"), None);
        let mut batch = keeping(&mut e);
        batch.budget(512);
        let mut read = || {
            let tokens: Vec<u32> = (0..576).map(|i| i * 7 % 60).collect();
            let mut request = req(&tokens, 80);
            // Its first 70 tokens leave no kept state before them.
            request.guide = Some(Box::new(crate::guide::Prefix(
                (1..=70).map(|i| i % 60).collect(),
            )));
            batch.submit(request, Box::new(|_| true));
            let cuts = readings(&mut batch);
            while batch.step().unwrap() {}
            cuts
        };
        let (first, again) = (read(), read());
        match joined {
            // Forced tokens behind the prompt's end run as an answer's.
            true => assert_eq!(
                (&first[1..], &again[..]),
                (&[(512, 70)][..], &[(512, 134)][..])
            ),
            false => {
                assert_eq!(first, [(0, 512), (512, 70), (582, 64)]);
                assert_eq!(again, first[1..]);
            }
        }
    }
}

/// Another prompt's kept rows leave the cuts alone.
#[test]
fn shared_starts_cut_alike() {
    // Shared tokens, all tokens, forced ones, cold cuts.
    let asks = [
        ((512, 575, 0), vec![(0, 511), (511, 64)]),
        ((560, 660, 0), vec![(512, 84), (596, 64)]),
        ((600, 600, 20), vec![(512, 44), (556, 64)]),
    ];
    for ((same, n, forced), cold) in asks {
        let mut e = open_to(1024, 3072, "spec:step_rows=64", None);
        let mut batch = keeping(&mut e);
        batch.budget(512);
        let mut read = |same: u32, n: u32, forced: u32| {
            let other = |i: u32| (i * 7 + u32::from(i >= same)) % 60;
            let mut request = req(&(0..n).map(other).collect::<Vec<_>>(), 2 + forced as usize);
            if forced > 0 {
                let ids = (1..=forced).collect();
                request.guide = Some(Box::new(crate::guide::Prefix(ids)));
            }
            batch.submit(request, Box::new(|_| true));
            let cuts = readings(&mut batch);
            while batch.step().unwrap() {}
            cuts
        };
        read(600, 600, 0);
        assert_eq!(read(same, n, forced), cold, "{same} of {n}");
    }
}
