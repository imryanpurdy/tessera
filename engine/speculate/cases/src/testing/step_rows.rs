//! Answer steps that hold a bounded count of rows.

use super::{Launches, Shaped, card, ranks, sink};
use std::collections::HashMap;
use tessera_engine::comm::Sockets;
use tessera_engine::testing::{collect_ids, float_weights, gen_ids, host_settings, req, two_place};
use tessera_engine::{Allowed, Engine, Event, Fault, Graph, Guide, Recipe, Request};
use tessera_models::mistral5::{self, Moe};
use tessera_speculate::{BatchMtp, Drafter, MtpDrafter};

/// Tokens of each prompt.
const PROMPT: usize = 4;
/// Rows that keep their bits in one step.
const CAP: usize = 64;
/// Those of one answer.
const OWN: usize = 16;

/// Forces names, each behind so many picks.
#[derive(Clone)]
struct Names(Vec<(usize, Vec<u32>)>);

impl Guide for Names {
    fn allowed(&mut self) -> Result<Allowed, Fault> {
        Ok(Allowed::Any)
    }

    fn forced(&mut self) -> Vec<u32> {
        match self.0.first() {
            Some((0, _)) => self.0.remove(0).1,
            _ => Vec::new(),
        }
    }

    fn accept(&mut self, _: u32) -> Result<(), Fault> {
        if let Some((picks, _)) = self.0.first_mut() {
            *picks -= 1;
        }
        Ok(())
    }

    fn fork(&self) -> Option<Box<dyn Guide>> {
        Some(Box::new(self.clone()))
    }
}

/// One answer: its first prompt token, names and draws.
#[derive(Clone, PartialEq, Eq, Hash)]
struct Ask {
    first: u32,
    /// Picks before each name, and its tokens.
    names: Vec<(usize, usize)>,
    seed: Option<u64>,
    picks: usize,
}

impl Ask {
    fn new(first: u32, names: &[(usize, usize)], seed: Option<u64>) -> Self {
        Self {
            first,
            names: names.to_vec(),
            seed,
            picks: 10,
        }
    }

    fn request(&self) -> Request {
        let ids = |n: usize| (0..n as u32).map(|i| (i * 7 + self.first) % 40 + 1);
        let named = self.names.iter().map(|&(at, n)| (at, ids(n).collect()));
        let forced: usize = self.names.iter().map(|&(_, n)| n).sum();
        let mut r = req(&[self.first, 5, 3, 7], self.picks + forced);
        if !self.names.is_empty() {
            r.guide = Some(Box::new(Names(named.collect())));
        }
        if let Some(seed) = self.seed {
            r.sampling = card(seed);
        }
        r
    }
}

/// The small model with `seqs` slots of `ctx` rows.
struct Model {
    graphs: (Graph, Graph),
    ctx: usize,
}

impl Model {
    fn new(seqs: u64, ctx: usize) -> Self {
        let mut c = mistral5::Config::mistral5_small();
        (c.stack.max_seqs, c.stack.max_context) = (seqs, ctx as u64);
        c.stack.taps = vec![mistral5::mtp_tap_layer(&c)];
        let drafts = mistral5::mtp_stepper::<Moe>(&mistral5::mtp_config(&c));
        Self {
            graphs: (mistral5::stepper::<Moe>(&c), drafts),
            ctx,
        }
    }

    fn open(&self, links: Option<[Sockets; 2]>) -> (Engine, MtpDrafter) {
        let ((tg, mg), ctx) = (self.graphs.clone(), self.ctx);
        let (tw, mw) = (float_weights(&tg, 5), float_weights(&mg, 7));
        let (recipe, set) = (Recipe::default(), host_settings());
        let at = (&recipe, &set);
        let (mut e, mut d) = match links {
            Some([sums, control]) => {
                let [t, m] = Drafter::share_transport(Box::new(sums));
                let control = Box::new(control);
                (
                    Engine::open_ranked(tg, ctx, at, two_place(false), t, control).unwrap(),
                    MtpDrafter::open_ranked(mg, ctx, at, two_place(false), m).unwrap(),
                )
            }
            None => (
                Engine::open(tg, ctx, at.0, at.1).unwrap(),
                MtpDrafter::open(mg, ctx, at.0, at.1).unwrap(),
            ),
        };
        e.load(&tw).unwrap();
        d.load(&mw).unwrap();
        (e, d)
    }
}

/// The served settings, where `mode` 1 never drafts.
fn knobs(cap: usize, mode: usize) -> impl Fn(&str, &str) -> Option<usize> {
    move |kernel, name| match (kernel, name) {
        ("spec", "step_rows") => Some(cap),
        ("spec", "slot_rows") => Some(OWN.min(cap / 2)),
        ("spec", "draft_mode") => Some(mode),
        ("spec", "exact_sampled" | "store_plain" | "plain_tails") => Some(1),
        ("spec", "late_rows") => Some(CAP),
        _ => None,
    }
}

/// Answers, each step's rows, and most of one answer.
type Served = (Vec<Vec<u32>>, Vec<[usize; 2]>);

/// Answers `asks` together, the ones with names last.
fn serve(batch: &mut BatchMtp<'_>, launches: &Launches, cap: usize, asks: &[Ask]) -> Served {
    let submit = |batch: &mut BatchMtp<'_>, ask: &Ask| {
        let (to, from) = sink();
        batch.submit(ask.request(), to);
        from
    };
    // Prompts without a guide start together in one step.
    let free = |ask: &Ask| ask.names.is_empty();
    let mut events: Vec<_> = asks
        .iter()
        .map(|ask| free(ask).then(|| submit(batch, ask)))
        .collect();
    if asks.iter().any(free) {
        assert!(batch.step().unwrap());
    }
    launches.lock().unwrap().clear();
    for (ask, events) in asks.iter().zip(&mut events) {
        events.get_or_insert_with(|| submit(batch, ask));
    }
    let mut steps = Vec::new();
    let at = |b: &BatchMtp<'_>| -> HashMap<u32, usize> {
        b.active.iter().map(|s| (s.seq.slot, s.seq.start)).collect()
    };
    let mut before = at(batch);
    while batch.step().unwrap() {
        let after = at(batch);
        let mut answered = false;
        for rows in launches.lock().unwrap().drain(..) {
            if rows.iter().all(|r| (r.position as usize) < PROMPT) {
                continue;
            }
            let own = rows.chunk_by(|a, b| a.slot == b.slot).map(<[_]>::len);
            steps.push([rows.len(), own.max().unwrap_or(0)]);
            answered = true;
        }
        // Nobody waits for another answer's forced tokens.
        for (slot, start) in before.iter().filter(|_| cap > 0 && answered) {
            let moved = after.get(slot).is_none_or(|now| now > start);
            assert!(moved, "slot {slot} stood still at {start}");
        }
        before = after;
    }
    let ids = |e: std::sync::mpsc::Receiver<_>| collect_ids(&e.try_iter().collect::<Vec<_>>());
    (events.into_iter().flatten().map(ids).collect(), steps)
}

/// The largest step, and the most rows of one answer.
fn widest(steps: &[[usize; 2]]) -> [usize; 2] {
    [0, 1].map(|i| steps.iter().map(|step| step[i]).max().unwrap_or(0))
}

/// Each ask's answer on a plain server, alone.
fn plain(engine: &mut Engine, asks: &[Ask]) -> Vec<Vec<u32>> {
    let mut known: HashMap<&Ask, Vec<u32>> = HashMap::new();
    let answer = |ask| {
        let ids = known.entry(ask);
        ids.or_insert_with(|| gen_ids(engine, ask.request()))
            .clone()
    };
    asks.iter().map(answer).collect()
}

/// `users` answers whose names begin in one step.
fn crowd(users: usize, named: usize, name: usize, seeded: bool) -> Vec<Ask> {
    let ask = |i: usize| {
        let seed = (seeded && i.is_multiple_of(2)).then_some(i as u64 % 4);
        let names = [(users - i, name)];
        let names = if i < users - named { &[][..] } else { &names };
        Ask::new(i as u32 % 4 + 1, names, seed)
    };
    (0..users).map(ask).collect()
}

/// Users, those with names, tokens a name, draft mode, sampled.
type Crowd = (usize, usize, usize, usize, bool);

/// Checks the steps of `crowds` with and without a bound.
fn fit_steps(model: &Model, crowds: &[Crowd]) {
    let (mut base, _) = model.open(None);
    let (mut t, mut d) = model.open(None);
    for &(users, named, name, mode, seeded) in crowds {
        let asks = crowd(users, named, name, seeded);
        let want = plain(&mut base, &asks);
        let [free, bound] = [0, CAP].map(|cap| {
            let mut target = Shaped::new(&mut t, vec![0, PROMPT]);
            let launches = target.launches.clone();
            let batch = BatchMtp::new(&mut target, &mut d, 3).unwrap();
            let mut batch = batch.with_knobs(knobs(cap, mode));
            let (got, steps) = serve(&mut batch, &launches, cap, &asks);
            assert_eq!(got, want, "{users} users, {named} x {name}, {cap} rows");
            eprintln!("{users} users, {named} x {name}, {cap} rows: {steps:?}");
            widest(&steps)
        });
        // Control: without the bound a step is larger.
        let lone = users > 1 && name > CAP;
        assert!(free[0] > CAP || free[1] > OWN || lone, "{free:?}");
        assert!(bound[0] <= CAP && bound[1] <= OWN, "{bound:?}");
        // Where all fit, a name takes its whole share.
        let fits = users + named * (OWN - 1) <= CAP;
        assert!(bound[1] == OWN || !fits, "{bound:?}");
    }
}

/// One name beside 31 and 63 answers.
pub fn crowds_fit_steps() {
    // Without a bound the context limits a step.
    let model = Model::new(64, 1_280);
    fit_steps(&model, &[(32, 1, 33, 0, true), (64, 1, 12, 0, false)]);
}

/// Four names at once, and a long one.
pub fn names_fit_steps() {
    let model = Model::new(33, 192);
    let long = [(1, 1, 80, 0, true), (33, 1, 80, 0, true)];
    let four = [false, true].map(|seeded| (4, 4, 16, 1, seeded));
    fit_steps(&model, &[four, long].concat());
}

/// Mixed crowds for small steps, drawn from `seed`.
fn mixed(seed: u64) -> Vec<Ask> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut draw = |n: u64| {
        state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(11);
        (state >> 33) % n
    };
    let users = draw(8) + 1;
    let mut ask = || {
        let names = (0..draw(3)).map(|_| (draw(3) as usize + 1, draw(14) as usize + 1));
        let names: Vec<_> = names.collect::<Vec<_>>();
        let seed = (draw(2) == 0).then(|| draw(9));
        Ask::new(draw(5) as u32 + 1, &names, seed)
    };
    (0..users).map(|_| ask()).collect()
}

/// Steps of 8 rows, 4 an answer, answer as plain.
pub fn small_steps_answer_alike() {
    let model = Model::new(8, 96);
    let (mut base, _) = model.open(None);
    let (mut t, mut d) = model.open(None);
    let mut target = Shaped::new(&mut t, vec![0, PROMPT]);
    let launches = target.launches.clone();
    let batch = BatchMtp::new(&mut target, &mut d, 3).unwrap();
    let mut batch = batch.with_knobs(knobs(8, 0));
    let mut full = [0; 2];
    for seed in 0..12 {
        let asks = mixed(seed);
        let want = plain(&mut base, &asks);
        let (got, steps) = serve(&mut batch, &launches, 8, &asks);
        assert_eq!(got, want, "crowd {seed}");
        let [most, own] = widest(&steps);
        assert!(most <= 8 && own <= 4, "crowd {seed}: {steps:?}");
        full[0] += steps.iter().filter(|step| step[0] == 8).count();
        full[1] += steps.iter().filter(|step| step[1] == 4).count();
    }
    assert!(full.iter().all(|&n| n > 12), "{full:?} full steps");
}

/// Both ranks cut the same steps and answer as plain.
pub fn ranks_cut_alike() {
    let model = Model::new(8, 96);
    let (mut base, _) = model.open(None);
    let crowds: Vec<Vec<Ask>> = (30..34).map(mixed).collect();
    let want: Vec<_> = crowds.iter().map(|asks| plain(&mut base, asks)).collect();
    for cap in [8, 0] {
        let lead = |(t, d): &mut (Engine, MtpDrafter)| {
            let mut target = Shaped::new(t, vec![0, PROMPT]);
            let launches = target.launches.clone();
            let batch = BatchMtp::new(&mut target, d, 3).unwrap();
            let mut batch = batch.with_knobs(knobs(cap, 0));
            let mut most = 0;
            for (asks, want) in crowds.iter().zip(&want) {
                let (got, steps) = serve(&mut batch, &launches, cap, asks);
                assert_eq!(&got, want, "{cap} rows");
                most = most.max(widest(&steps)[0]);
            }
            drop(batch);
            t.dismiss().unwrap();
            most
        };
        let follow = |(t, d): &mut (Engine, MtpDrafter)| {
            let mut target = Shaped::new(t, vec![0, PROMPT]);
            let launches = target.launches.clone();
            let batch = BatchMtp::new(&mut target, d, 3).unwrap();
            batch.with_knobs(knobs(cap, 0)).follow().unwrap();
            let rows = launches.lock().unwrap();
            let answers = rows
                .iter()
                .filter(|l| l.iter().any(|r| r.position as usize >= PROMPT));
            answers.map(Vec::len).max().unwrap_or(0)
        };
        let open = |_, sums, control| model.open(Some([sums, control]));
        let (led, followed) = ranks(open, lead, follow);
        assert_eq!(led, followed);
        assert_eq!(led > 8, cap == 0, "{led} rows");
    }
}

/// Token `i` of text `which`, no other text's.
fn token(which: usize, i: usize) -> u32 {
    ((i * 7 + which * 3) % 40) as u32 + 1
}

/// The first `n` tokens of a text.
fn text(which: usize, n: usize) -> Vec<u32> {
    (0..n).map(|i| token(which, i)).collect()
}

/// A drafting server that keeps finished answers' rows.
fn keeping((t, d): &mut (Engine, MtpDrafter), chunk: usize) -> BatchMtp<'_> {
    let mut set = tessera_lower::Knobs::default();
    set.parse("spec:last_rows=16").unwrap();
    t.set_knobs(&set);
    let batch = BatchMtp::new(t, d, 3).unwrap();
    let mut batch = batch.with_knobs(knobs(CAP, 0)).with_prefill_chunk(chunk);
    assert!(batch.reuse());
    batch
}

/// Cancels a prompt behind its first `rows`.
fn leave(batch: &mut BatchMtp<'_>, r: Request, rows: usize) {
    let cancel = tessera_engine_hooks::Cancel::default();
    let r = Request {
        cancel: Some(cancel.clone()),
        ..r
    };
    batch.submit(r, Box::new(|_| true));
    while batch.prefilling.front().is_none_or(|p| p.pos < rows) {
        assert!(batch.step().unwrap());
    }
    cancel.set();
    while batch.step().unwrap() {}
}

/// Both ranks use the same rows, and answer as cold.
pub fn ranks_go_on_alike() {
    let model = Model::new(3, 1_280);
    let (mut base, _) = model.open(None);
    let request = |which: usize, n: usize, names: usize| {
        let mut r = req(&text(which, n), 4 + names);
        if names > 0 {
            let forced = (0..names).map(|i| token(1, i)).collect();
            r.guide = Some(Box::new(Names(vec![(0, forced)])));
        }
        r.sampling = card(which as u64);
        r
    };
    // A cold read keeps the last 16 rows apart.
    let named = gen_ids(&mut base, request(0, 600, 20));
    let short = gen_ids(&mut base, request(1, 527, 0));
    let run = |batch: &mut BatchMtp<'_>, r: Request| {
        let (to, events) = sink();
        batch.submit(r, to);
        while batch.step().unwrap() {}
        let events: Vec<_> = events.try_iter().collect();
        let used = events.iter().find_map(|e| match e {
            Event::Kept(rows) => Some(*rows),
            _ => None,
        });
        (used.unwrap_or(0), collect_ids(&events))
    };
    let lead = |target: &mut (Engine, MtpDrafter)| {
        let mut batch = keeping(target, 512);
        run(&mut batch, request(0, 600, 0));
        let got = run(&mut batch, request(0, 600, 20));
        assert_eq!(got, (512, named.clone()), "with a forced start");
        leave(&mut batch, request(1, 700, 0), 512);
        let got = run(&mut batch, request(1, 527, 0));
        assert_eq!(got, (0, short.clone()), "behind a cancelled prompt");
        drop(batch);
        target.0.dismiss().unwrap();
    };
    let follow = |target: &mut (Engine, MtpDrafter)| keeping(target, 512).follow().unwrap();
    let open = |_, sums, control| model.open(Some([sums, control]));
    ranks(open, lead, follow);
}

/// A prompt behind one whose reader left reads as cold.
pub fn rows_left_are_sound() {
    let model = Model::new(3, 1_280);
    let ask = |after: bool| {
        let mut target = model.open(None);
        let mut batch = keeping(&mut target, 64);
        if after {
            leave(&mut batch, req(&text(0, 200), 6), 64);
        }
        let (to, events) = sink();
        let logprobs = Some(0);
        let turn = req(&text(0, 90), 6);
        batch.submit(Request { logprobs, ..turn }, to);
        while batch.step().unwrap() {}
        let (mut kept, mut said) = (0, Vec::new());
        for event in events.try_iter() {
            match event {
                Event::Kept(rows) => kept = rows,
                Event::Logprob(p) => said.push((p.token, p.logprob)),
                _ => {}
            }
        }
        (kept, said)
    };
    let (cold, behind) = (ask(false), ask(true));
    assert_eq!((cold.0, behind.0, cold.1.len()), (0, 64, 6));
    assert_eq!(behind.1, cold.1);
}
