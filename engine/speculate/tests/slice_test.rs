//! Prompt pieces that pause between layers while others get answers.

mod common;

use common::{
    asks, collect_ids, float_weights, host_settings, kept_count, loopback_links, open_mtp_pair,
    ple_file, ple_table, sink, tight_paged,
};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};
use tessera_engine::{
    Batch, Cancel, Engine, Event, Fair, PleConfig, PleStore, Policy, Recipe, Request, Row, Seq,
    Settings, Sink,
};
use tessera_graph::Graph;
use tessera_lower::Knobs;
use tessera_models::mistral5::{
    Config, Moe, mtp_config, mtp_stepper, mtp_stepper_host_embed, mtp_tap_layer, stepper,
    stepper_host_embed,
};
use tessera_models::qwen4_exp;
use tessera_run::Transport;
use tessera_speculate::BatchMtp;
use tessera_speculate_draft::MtpDrafter;
use tessera_testkit::Scratch;

/// Rows of a prompt piece, enough to pause in.
const CHUNK: usize = 130;
const SEEDS: (u64, u64) = (301, 307);
const WHOLE: &str = "spec:prefill_slices=1,scratch:pause_rows=1";
const PAUSED: &str = "spec:prefill_slices=8,scratch:pause_rows=1";
const TIMED: &str = "spec:prefill_slices=8,spec:slice_ms=1,scratch:pause_rows=1,batch:alone=1";

type Links = (Box<dyn Transport>, Box<dyn Transport>);
/// A prompt and the most tokens of its answer.
type Ask = (Vec<u32>, usize);
/// Drives a server until its answers are done.
type Lead<'a> = &'a mut dyn FnMut(&mut dyn Server);

/// Either server, a step at a time.
trait Server {
    fn put(&mut self, request: Request, sink: Sink);
    fn turn(&mut self) -> bool;
    /// Hash of all drafts and tokens so far.
    fn digest(&self) -> u32 {
        0
    }
}

impl Server for Batch<'_> {
    fn put(&mut self, request: Request, sink: Sink) {
        self.submit(request, sink);
    }
    fn turn(&mut self) -> bool {
        self.step().unwrap()
    }
}

impl Server for BatchMtp<'_> {
    fn put(&mut self, request: Request, sink: Sink) {
        self.submit(request, sink);
    }
    fn turn(&mut self) -> bool {
        self.step().unwrap()
    }
    fn digest(&self) -> u32 {
        BatchMtp::digest(self)
    }
}

/// Target and MTP graphs with every layer kind, for three.
#[derive(Clone)]
struct Toy {
    graphs: (Graph, Graph, usize),
    paged: Recipe,
    settings: Settings,
    /// The token table sits on the host.
    table: Option<(PleConfig, Option<Arc<Scratch>>)>,
    drafts: bool,
    ranks: usize,
    reuse: bool,
}

impl Toy {
    fn new(drafts: bool, ranks: usize) -> Self {
        let page = tight_paged(1, 1).1;
        let ctx = (3 * CHUNK).next_multiple_of(page);
        let mut cfg = Config::mistral5_small();
        (cfg.stack.max_seqs, cfg.stack.max_context) = (3, ctx as u64);
        cfg.stack.taps = vec![mtp_tap_layer(&cfg)];
        let (mtp, table) = (mtp_config(&cfg), (ranks > 1).then(|| host_table(&cfg)));
        let (target, drafter) = match table {
            Some(_) => (
                stepper_host_embed::<Moe>(&cfg),
                mtp_stepper_host_embed::<Moe>(&mtp),
            ),
            None => (stepper::<Moe>(&cfg), mtp_stepper::<Moe>(&mtp)),
        };
        Self {
            graphs: (target, drafter, ctx),
            paged: tight_paged(12 * ctx / page, 1).0,
            settings: host_settings(),
            table: table.map(|(at, dir)| (at, Some(dir))),
            drafts,
            ranks,
            reuse: true,
        }
    }

    /// A plain server whose second layer reads the host's table.
    fn late_table() -> Self {
        let mut toy = Self::new(false, 1);
        let mut cfg = qwen4_exp::Config::tiny();
        (cfg.stack.vocab, cfg.stack.max_seqs) = (64, 3);
        cfg.stack.max_context = toy.graphs.2 as u64;
        let mtp = qwen4_exp::mtp_stepper::<qwen4_exp::Moe>(&qwen4_exp::mtp_config(&cfg));
        cfg.stack.taps = vec![qwen4_exp::mtp_tap_layer(&cfg)];
        toy.graphs.0 = qwen4_exp::stepper::<qwen4_exp::Moe>(&cfg);
        toy.graphs.1 = mtp;
        toy.table = Some((ple_table().1, None));
        toy
    }

    fn open(&self, links: Option<Links>) -> (Engine, MtpDrafter) {
        let ((tg, mg, ctx), at) = (self.graphs.clone(), (&self.paged, &self.settings));
        if let Some(links) = links {
            return open_mtp_pair((tg, mg, ctx), at, SEEDS, None, links);
        }
        let (tw, mw) = (float_weights(&tg, SEEDS.0), float_weights(&mg, SEEDS.1));
        let mut target = Engine::open(tg, ctx, at.0, at.1).unwrap();
        target.load(&tw).unwrap();
        let mut drafter = MtpDrafter::open(mg, ctx, at.0, at.1).unwrap();
        drafter.load(&mw).unwrap();
        (target, drafter)
    }

    /// Runs `lead` here or follows. Gives the drafter's launches.
    fn serve(&self, tuned: &str, links: Option<Links>, lead: Option<Lead<'_>>) -> u64 {
        let (mut target, mut drafter) = self.open(links);
        if let Some((table, _)) = &self.table {
            target.set_ple(PleStore::open(table.clone()).unwrap());
        }
        let set = knobs(tuned);
        target.set_knobs(&set);
        if !self.drafts {
            let Some(run) = lead else {
                target.follow().unwrap();
                return 0;
            };
            let mut batch = Batch::new(&mut target, Box::new(Fair));
            batch.budget(CHUNK);
            if self.reuse {
                batch.reuse();
            }
            run(&mut batch);
        } else {
            let mut batch = BatchMtp::new(&mut target, &mut drafter, 2)
                .unwrap()
                .with_knobs(|kernel, name| set.get(kernel, name))
                .with_prefill_chunk(CHUNK);
            if self.reuse {
                batch.reuse();
            }
            let Some(run) = lead else {
                batch.follow().unwrap();
                return 0;
            };
            run(&mut batch);
        }
        target.dismiss().unwrap();
        drafter.launches()
    }

    /// Runs `lead` on the only rank or on rank 0.
    fn run(&self, tuned: &str, mut lead: impl FnMut(&mut dyn Server)) -> u64 {
        if self.ranks == 1 {
            return self.serve(tuned, None, Some(&mut lead));
        }
        let [[s0, s1], [c0, c1]] = loopback_links();
        let (theirs, set) = (self.clone(), tuned.to_owned());
        let follower = std::thread::spawn(move || {
            theirs.serve(&set, Some((Box::new(s1), Box::new(c1))), None);
        });
        let made = self.serve(tuned, Some((Box::new(s0), Box::new(c0))), Some(&mut lead));
        follower.join().unwrap();
        made
    }
}

/// A token table in a file of its own.
fn host_table(cfg: &Config) -> (PleConfig, Arc<Scratch>) {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let (vocab, hidden) = (cfg.stack.vocab as usize, cfg.stack.hidden as usize);
    let value = |i: usize| (i as f32 * 0.37).sin();
    let rows: Vec<f32> = (0..vocab * hidden).map(value).collect();
    let dir = Scratch::new(&format!("slice-{id}"));
    (ple_file(&dir, &rows, vocab, hidden), Arc::new(dir))
}

/// Answers of prompts `at`, one after the other.
fn alone(server: &mut dyn Server, at: [usize; 2]) -> [Answer; 2] {
    at.map(|at| {
        let events = submit(server, asks(&prompts()).swap_remove(at));
        while server.turn() {}
        answer(events.try_iter().collect())
    })
}

fn knobs(text: &str) -> Knobs {
    let mut set = Knobs::default();
    text.split(',').for_each(|k| set.parse(k).unwrap());
    set
}

/// A short prompt with a long answer, then long prompts.
fn prompts() -> Vec<Ask> {
    let ramp = |len: u32, mul: u32, add: u32| (0..len).map(|i| (i * mul + add) % 60).collect();
    let long = 2 * CHUNK as u32 + 40;
    vec![
        (ramp(20, 3, 1), 30),
        (ramp(long, 5, 2), 6),
        (ramp(long - 9, 7, 4), 6),
    ]
}

fn submit(server: &mut dyn Server, mut request: Request) -> Receiver<Event> {
    request.logprobs = Some(20);
    submit_greedy(server, request)
}

fn submit_greedy(server: &mut dyn Server, request: Request) -> Receiver<Event> {
    let (to, events) = sink();
    server.put(request, to);
    events
}

/// Token ids, and the odds the prompt left, printed exactly.
type Answer = (Vec<u32>, String);

fn answer(events: Vec<Event>) -> Answer {
    let odds = events.iter().find(|e| matches!(e, Event::Logprob(_)));
    (collect_ids(&events), format!("{odds:?}"))
}

/// Tokens the first answer gets before the second starts.
fn beside(server: &mut dyn Server, want: &[Answer; 2], bits: bool) -> usize {
    let [ask, other] = [0, 1].map(|at| asks(&prompts()).swap_remove(at));
    let first = submit(server, ask);
    (0..3).for_each(|_| assert!(server.turn()));
    let second = submit(server, other);
    let mut got: [Vec<Event>; 2] = [first.try_iter().collect(), Vec::new()];
    let mut during = 0;
    while server.turn() {
        let new: Vec<Event> = first.try_iter().collect();
        got[1].extend(second.try_iter());
        if collect_ids(&got[1]).is_empty() {
            during += collect_ids(&new).len();
        }
        got[0].extend(new);
    }
    let ([(first, _), (second, odds)], [one, two]) = (got.map(answer), want);
    assert_eq!([&first, &second], [&one.0, &two.0]);
    // Rows riding in a prompt's launch may move its bits.
    assert!(!bits || odds == two.1, "{odds}\n{}", two.1);
    during
}

/// The first answer goes on between slices, and none changes.
fn check_beside(mut toy: Toy, more: usize) {
    // Repeated prompts run every piece again.
    toy.reuse = false;
    let (mut want, mut during) = (Default::default(), Vec::new());
    toy.run(WHOLE, |b| {
        want = alone(b, [0, 1]);
        during.push(beside(b, &want, toy.drafts));
    });
    toy.run(TIMED, |b| during.push(beside(b, &want, true)));
    assert!(during[1] >= during[0] + more, "{during:?}");
}

/// A prompt cancelled in any slice leaves nothing behind.
fn check_cancel(drafts: bool, ranks: usize) {
    let (toy, mut want) = (Toy::new(drafts, ranks), Default::default());
    toy.run(WHOLE, |b| want = alone(b, [0, 2]));
    toy.run(if drafts { PAUSED } else { TIMED }, |b| {
        for turns in [1, 3, 5] {
            let mut reqs = asks(&prompts()).into_iter();
            let first = submit(b, reqs.next().unwrap());
            (0..3).for_each(|_| assert!(b.turn()));
            let (mut gone, cancel) = (reqs.next().unwrap(), Cancel::default());
            gone.cancel = Some(cancel.clone());
            let _events = submit(b, gone);
            (0..turns).for_each(|_| assert!(b.turn()));
            cancel.set();
            let last = submit(b, reqs.next().unwrap());
            while b.turn() {}
            let got = [first, last].map(|events| answer(events.try_iter().collect()).0);
            assert_eq!(got, want.clone().map(|a| a.0), "after {turns}");
        }
    });
}

/// Short prompts asked in a pause answer as alone.
fn check_short(ranks: usize) {
    let (toy, mut want) = (Toy::new(true, ranks), Vec::new());
    let ramp = |len: u32, add: u32| (0..len).map(|i| (i * 11 + add) % 60).collect();
    let mut all = prompts();
    all.extend([(ramp(40, 5), 4), (ramp(40, 6), 1), (ramp(40, 7), 1)]);
    all.push((ramp(2 * CHUNK as u32 + 20, 8), 2));
    let ask = |at: usize| asks(&all).swap_remove(at);
    let starts = "spec:exact_sampled=1,spec:join_rows=16,spec:prompt_order=1";
    toy.run(&format!("{WHOLE},{starts}"), |b| {
        for at in 0..all.len() {
            let events = submit(b, ask(at));
            while b.turn() {}
            want.push(answer(events.try_iter().collect()));
        }
    });
    // The second time the first short prompt lacks one row.
    let rounds: [(usize, &[usize]); 3] = [(1, &[3]), (2, &[3]), (6, &[4, 5])];
    toy.run(&format!("{PAUSED},{starts}"), |b| {
        for (long, shorts) in rounds {
            let first = submit(b, ask(0));
            (0..3).for_each(|_| assert!(b.turn()));
            let slow = submit(b, ask(long));
            assert!(b.turn());
            let asked: Vec<_> = shorts.iter().map(|&at| submit(b, ask(at))).collect();
            // Prompts wait until the paused piece ends.
            assert!(b.turn());
            let mut got: Vec<Vec<Event>> = asked.iter().map(|e| e.try_iter().collect()).collect();
            assert!(got.iter().all(|got| collect_ids(got).is_empty()));
            while b.turn() {}
            for ((got, events), &short) in got.iter_mut().zip(&asked).zip(shorts) {
                got.extend(events.try_iter());
                assert_eq!(answer(std::mem::take(got)), want[short]);
            }
            let [first, slow] = [first, slow].map(|e| answer(e.try_iter().collect()));
            assert_eq!((first.0, &slow), (want[0].0.clone(), &want[long]));
        }
    });
}

/// Another answer's change between two slices.
#[derive(Clone, Copy, PartialEq)]
enum Other {
    Begins,
    Ends,
    Leaves,
}

/// Answers stay exact when another one changes in a pause.
fn check_other(drafts: bool, other: Other) {
    let (toy, mut want) = (Toy::new(drafts, 2), Vec::new());
    let mut all = prompts();
    all[2] = ((0..24).map(|i| (i * 11 + 5) % 60).collect(), 20);
    let ask = |at: usize| asks(&all).swap_remove(at);
    toy.run(WHOLE, |b| {
        for at in 0..3 {
            let events = submit(b, ask(at));
            while b.turn() {}
            want.push(answer(events.try_iter().collect()).0);
        }
    });
    toy.run(if drafts { PAUSED } else { TIMED }, |b| {
        // A kept prompt lacks only its last row.
        let kept = submit(b, ask(2));
        while b.turn() {}
        kept.try_iter().for_each(drop);
        let (mut first, cancel) = (ask(0), Cancel::default());
        first.cancel = Some(cancel.clone());
        if other == Other::Ends {
            (first.max_tokens, want[0]) = (4, want[0][..4].to_vec());
        }
        let first = submit(b, first);
        (0..3).for_each(|_| assert!(b.turn()));
        let long = submit(b, ask(1));
        let kept = (other == Other::Begins).then(|| submit(b, ask(2)));
        (0..2).for_each(|_| assert!(b.turn()));
        if other == Other::Leaves {
            cancel.set();
        }
        let mut turns = 0;
        while b.turn() {
            turns += 1;
        }
        // The first piece alone runs in four slices.
        assert!(turns > 4, "{turns}");
        let first = ids(&first);
        assert_eq!(first, want[0][..first.len()]);
        assert_eq!(first.len() < want[0].len(), other == Other::Leaves);
        assert_eq!(ids(&long), want[1]);
        assert!(kept.is_none_or(|events| ids(&events) == want[2]));
    });
}

fn ids(events: &Receiver<Event>) -> Vec<u32> {
    collect_ids(&events.try_iter().collect::<Vec<_>>())
}

/// Texts of `all`, one after the other.
fn texts(server: &mut dyn Server, all: &[Ask]) -> Vec<Vec<u32>> {
    let one = |ask| {
        let events = submit_greedy(server, ask);
        while server.turn() {}
        ids(&events)
    };
    asks(all).into_iter().map(one).collect()
}

/// Texts of `all`, the last sent three steps later.
fn crowd(server: &mut dyn Server, all: &[Ask]) -> (Vec<Vec<u32>>, usize) {
    let mut reqs = asks(all);
    let last = reqs.pop().expect("a last prompt");
    let first = reqs.into_iter().map(|ask| submit_greedy(server, ask));
    let mut to: Vec<_> = first.collect();
    (0..3).for_each(|_| assert!(server.turn()));
    let mut got: Vec<_> = to.iter().map(ids).collect();
    to.push(submit_greedy(server, last));
    got.push(Vec::new());
    // Tokens the first gets until the last starts.
    let mut during = 0;
    while server.turn() {
        let new: Vec<_> = to.iter().map(ids).collect();
        got.iter_mut()
            .zip(&new)
            .for_each(|(got, new)| got.extend(new));
        if got[all.len() - 1].is_empty() {
            during += new[0].len();
        }
    }
    (got, during)
}

/// Texts and kept rows of `all`, sent at once.
fn at_once(server: &mut dyn Server, all: &[Ask]) -> Vec<(Vec<u32>, usize)> {
    let to = asks(all).into_iter().map(|ask| submit_greedy(server, ask));
    let to: Vec<_> = to.collect();
    while server.turn() {}
    let read = |to: &Receiver<Event>| {
        let events: Vec<_> = to.try_iter().collect();
        (collect_ids(&events), kept_count(&events))
    };
    to.iter().map(read).collect()
}

/// Drafter rows wait while a prompt beside pauses.
fn check_left(ranks: usize, lates: &[usize]) {
    let toy = Toy::new(true, ranks);
    let [(short, _), (long, _), _] = <[_; 3]>::try_from(prompts()).unwrap();
    let other = short[..11].iter().map(|t| t + 1).collect();
    let first = [(short, 30), (other, 24), (long, 6)];
    let (mut want, mut next, mut then) = <(Vec<_>, Vec<_>, Vec<_>)>::default();
    let plain = Toy {
        drafts: false,
        ..toy.clone()
    };
    plain.run(WHOLE, |b| {
        want = texts(b, &first);
        let turn = |((p, _), ids): (&Ask, &Vec<u32>)| ([&p[..], ids, &[9]].concat(), 4);
        next = first.iter().zip(&want).map(turn).collect();
        let kept = next.iter().map(|(p, _)| p.len() - 2);
        then = texts(b, &next).into_iter().zip(kept).collect();
    });
    let mut runs = Vec::new();
    for late in lates {
        let tuned = format!("{PAUSED},spec:draft_users=1,spec:store_plain=1,spec:late_rows={late}");
        let mut seen = (0, 0);
        let made = toy.run(&tuned, |b| {
            let (got, during) = crowd(b, &first);
            assert_eq!(got, want, "{tuned}");
            assert_eq!(at_once(b, &next), then, "{tuned}");
            seen = (during, b.digest());
        });
        runs.push((seen, made));
    }
    eprintln!("tokens beside and digest, drafter launches: {runs:?}");
    // Two pieces ran in four slices each.
    assert!(runs.iter().all(|run| run.0.0 >= 8), "{runs:?}");
    // Same drafts, from fewer launches.
    let fewer = |two: &[((usize, u32), u64)]| two[0].0 == two[1].0 && two[0].1 > two[1].1;
    assert!(runs.windows(2).all(fewer), "{runs:?}");
}

/// Token rows on loan lead to the same drafts.
#[test]
fn loans_keep_drafts() {
    let toy = Toy::new(true, 2);
    // Drafts that no measured time decides.
    let fixed = format!("{PAUSED},spec:draft_mode=2,spec:batch_depth=2");
    let [off, on] = [0, 1].map(|lend| {
        let mut seen = Vec::new();
        toy.run(&format!("{fixed},stage:lend={lend}"), |b| {
            seen.push((crowd(b, &prompts()[..2]), b.digest()));
        });
        seen
    });
    assert_eq!(off, on);
}

/// First row of each answer, and whether more wait.
type Launch = Vec<(Row, bool)>;

/// `Fair`, noting what each launch fed.
#[derive(Clone, Default)]
struct Spy(Arc<Mutex<Vec<Launch>>>);

impl Policy for Spy {
    fn pick(&mut self, seqs: &[&Seq], budget: usize) -> Vec<Row> {
        Fair.pick(seqs, budget)
    }
    fn fed(&mut self, seqs: &[Seq], owners: &[usize]) {
        let first = |&at: &usize| Some((seqs[at].row(0)?, seqs[at].prefilling()));
        let launch = owners.iter().filter_map(first).collect();
        self.0.lock().unwrap().push(launch);
    }
}

/// Feeds prompts only, so that answers stand still.
struct Prompts;

impl Policy for Prompts {
    fn pick(&mut self, seqs: &[&Seq], budget: usize) -> Vec<Row> {
        let long = seqs.iter().copied().filter(|s| s.prefilling());
        Fair.pick(&long.collect::<Vec<_>>(), budget)
    }
}

/// Launches of every prompt, sent together or one by one.
fn spied(target: &mut Engine, tuned: &str, together: bool) -> Vec<Launch> {
    let spy = Spy::default();
    target.set_knobs(&knobs(tuned));
    let mut batch = Batch::new(target, Box::new(spy.clone()));
    batch.budget(CHUNK);
    batch.reuse();
    for ask in asks(&prompts()) {
        batch.submit(ask, sink().0);
        while !together && batch.turn() {}
    }
    while batch.turn() {}
    drop(batch);
    std::mem::take(&mut *spy.0.lock().unwrap())
}

/// Where each prompt's launches start, by its first token.
fn cuts(launches: &[Launch]) -> BTreeMap<u32, Vec<u32>> {
    let (mut prompt, mut out) = (BTreeMap::new(), BTreeMap::<u32, Vec<u32>>::new());
    for (row, more) in launches.iter().flatten() {
        if row.position == 0 {
            prompt.insert(row.slot, row.token);
        }
        let Some(&first) = prompt.get(&row.slot) else {
            continue;
        };
        out.entry(first).or_default().push(row.position);
        if !more {
            prompt.remove(&row.slot);
        }
    }
    out
}

#[test]
fn prompts_launch_as_alone() {
    let mut target = Toy::new(false, 1).open(None).0;
    let alone = cuts(&spied(&mut target, "batch:alone=1", false));
    let shared = |l: &Launch| l.len() > 1 && l.iter().any(|&(_, more)| more);
    let crowd = spied(&mut target, "batch:alone=1", true);
    assert!(!crowd.iter().any(shared), "{crowd:?}");
    assert_eq!((cuts(&crowd), alone.len()), (alone, 3));
    // Without the knob, prompts and answers share launches.
    let crowd = spied(&mut target, "batch:alone=0", true);
    assert!(crowd.iter().any(shared), "{crowd:?}");
}

/// Pieces run to their end, and the server then rests.
#[test]
fn pieces_end_unanswered() {
    let mut target = Toy::new(false, 1).open(None).0;
    target.set_knobs(&knobs(TIMED));
    let mut batch = Batch::new(&mut target, Box::new(Prompts));
    batch.budget(CHUNK);
    let asked = asks(&prompts()).into_iter();
    let events: Vec<_> = asked.map(|ask| submit(&mut batch, ask)).collect();
    assert!((0..100).any(|_| !batch.turn()));
    for events in events {
        assert_eq!(answer(events.try_iter().collect()).0.len(), 1);
    }
}

#[test]
fn plain_answers_between() {
    check_beside(Toy::new(false, 1), 4);
}

#[test]
fn plain_ranks_answer_between() {
    check_beside(Toy::new(false, 2), 4);
}

#[test]
fn drafts_answer_between() {
    check_beside(Toy::new(true, 1), 4);
}

#[test]
fn drafting_ranks_answer_between() {
    check_beside(Toy::new(true, 2), 4);
}

/// Answers feed the table's input again before layer two.
#[test]
fn table_outlives_pause() {
    check_beside(Toy::late_table(), 2);
}

#[test]
fn plain_begins_in_pause() {
    check_other(false, Other::Begins);
}

#[test]
fn plain_ends_in_pause() {
    check_other(false, Other::Ends);
}

#[test]
fn plain_leaves_in_pause() {
    check_other(false, Other::Leaves);
}

#[test]
fn drafting_begins_in_pause() {
    check_other(true, Other::Begins);
}

#[test]
fn drafting_ends_in_pause() {
    check_other(true, Other::Ends);
}

#[test]
fn drafting_leaves_in_pause() {
    check_other(true, Other::Leaves);
}

#[test]
fn short_prompt_in_pause() {
    check_short(1);
}

#[test]
fn ranks_short_in_pause() {
    check_short(2);
}

#[test]
fn plain_ranks_cancel_slice() {
    check_cancel(false, 2);
}

#[test]
fn drafting_ranks_cancel_slice() {
    check_cancel(true, 2);
}

#[test]
fn left_rows_wait_beside() {
    check_left(1, &[0, 5, 64]);
}

#[test]
fn ranks_rows_wait() {
    check_left(2, &[5]);
}
