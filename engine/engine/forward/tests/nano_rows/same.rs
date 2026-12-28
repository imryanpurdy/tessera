//! Judges every step of a launch against its rows alone.

// A step with other bits gets its rows' own values.

// So the steps after it start from equal inputs.

use super::blame::{Alone, Gap, beside, gap, places, stored};
use super::cases::{pieces, play, prompts, put, rows};
use super::model::Spec;
use super::ranks::{Fault, Launch, Nano, Out, RANKS, Seen, State, Watch, entry};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{DefaultHasher, Hash as _, Hasher as _};
use std::slice::from_ref;
use tessera_engine_hooks::Row;
use tessera_lower::Slot;

/// Prompts whose states the streams of a long case share.
const SOURCES: u32 = 4;
/// Knobs that must make steps of many rows differ.
const CONTROL: &str = "intel_xrows:max_m=16";

/// Where a write happens: rank, step and output.
type Place = (usize, (usize, usize), usize);

/// One kernel's results in one launch.
#[derive(Clone, Debug, Default)]
struct Mark {
    /// Writes compared, and those with other bits.
    writes: [usize; 2],
    /// Rows without a partner alone, in the worst write.
    lone: usize,
    gap: Gap,
    /// The first site that differs, and its one-row kernel.
    first: Option<String>,
}

/// Compares each write with the rows alone, and mends it.
struct Judge<'a> {
    ones: &'a [Alone],
    known: Vec<HashMap<String, usize>>,
    /// Which node's result each write is.
    keys: HashMap<Place, String>,
    filled: usize,
    /// The rank, step and input of a fault.
    spoilt: Option<((usize, usize), Slot, Fault)>,
    /// Rows that differed since then, but not before.
    hit: BTreeSet<usize>,
    /// Whether the faulty step ran, and wrote anything else.
    ran: bool,
    moved: bool,
    /// The kernel whose write showed the fault.
    by: String,
    /// Rows that differ without a fault.
    before: HashMap<Place, Vec<usize>>,
    /// Hashes of all writes without a fault, if wanted.
    raw: Option<HashMap<Place, u64>>,
    marks: BTreeMap<String, Mark>,
    /// Kernels with writes that no one-row step makes.
    unseen: BTreeSet<String>,
    /// Kept rows that differ without a fault.
    kept: Kept,
    /// Writes that an earlier run could compare.
    sure: BTreeSet<Place>,
}

/// Gap, differing rows, right write, one-row kernel, lone rows.
type Mended = (Gap, Vec<usize>, Vec<f32>, String, usize);

impl Judge<'_> {
    /// Notes what `step` wrote, or whether a fault moved it.
    fn note(&mut self, step: &Seen) {
        let place = (step.rank, step.at, step.output);
        let Some(raw) = &mut self.raw else { return };
        match self.spoilt {
            None => {
                raw.insert(place, hash(&step.floats));
            }
            Some((at, ..)) if at == (step.rank, step.at.1) => {
                self.moved |= raw.get(&place) != Some(&hash(&step.floats));
            }
            Some(_) => {}
        }
    }

    /// Notes rows that `name` wrote and that only now differ.
    fn hits(&mut self, name: &str, rows: impl Iterator<Item = usize>) {
        let had = self.hit.len();
        self.hit.extend(rows);
        if had == 0 && !self.hit.is_empty() {
            self.by = name.into();
        }
    }

    /// Rows of `step` that differ, and the right write.
    fn mend(&self, step: &Seen, sure: bool) -> Option<Mended> {
        let key = self.keys.get(&(step.rank, step.at, step.output))?;
        let (mut rows, mut lone) = (Vec::new(), 0);
        for (one, known) in self.ones.iter().zip(&self.known) {
            // A short stream alone never picks from a list.
            if known.contains_key(key) {
                let (one, known) = (from_ref(one), from_ref(known));
                rows.extend(beside(one, known, key, (step, self.filled), sure)?);
            } else {
                lone += 1;
            }
        }
        if rows.is_empty() {
            return None;
        }
        let (mut all, mut off) = (Gap::default(), Vec::new());
        let (mut whole, mut other) = (step.floats.clone(), String::new());
        for (row, alone, part) in rows {
            let Some(part) = part else { continue };
            let found = gap(step, alone, part);
            all = all.plus(found);
            if found.values == 0 {
                continue;
            }
            let width = alone.floats.len();
            // An owned value holds this rank's rows only.
            let held = step.floats.len() / width;
            let from = if held == self.filled {
                0
            } else {
                step.rank * held
            };
            let at = (row - from) * width;
            whole[at..at + width].copy_from_slice(&stored(&alone.floats, alone, step));
            off.push(row);
            other.clone_from(&alone.entry);
        }
        Some((all, off, whole, other, lone))
    }
}

impl Watch for Judge<'_> {
    fn spoils(&mut self, rank: usize, step: usize) -> Option<(Slot, Fault)> {
        let (at, slot, fault) = self.spoilt?;
        self.ran |= at == (rank, step);
        (at == (rank, step)).then_some((slot, fault))
    }

    /// Nothing differs before a fault, and one hit is enough.
    fn skips(&self) -> bool {
        self.spoilt.is_some() && (!self.ran || !self.hit.is_empty())
    }

    fn wrote(&mut self, step: Seen) -> Option<Vec<f32>> {
        self.note(&step);
        let name = format!("{} ({})", step.entry, step.rule);
        if !step.read {
            self.unseen
                .insert(format!("{name}, scratch that nobody reads"));
            return None;
        }
        let place = (step.rank, step.at, step.output);
        let sure = self.sure.contains(&place);
        let Some((all, off, whole, other, lone)) = self.mend(&step, sure) else {
            // Another quantity, or a kernel that is far off.
            let far = self.mend(&step, true).is_some();
            let note = if far { " with FAR VALUES" } else { "" };
            self.unseen.insert(format!("{name}{note}"));
            return None;
        };
        self.sure.insert(place);
        if self.spoilt.is_none() {
            self.before.insert(place, off.clone());
        } else {
            let known = self.before.get(&place).cloned().unwrap_or_default();
            self.hits(&name, off.iter().copied().filter(|r| !known.contains(r)));
        }
        let mark = self.marks.entry(name).or_default();
        mark.writes[0] += 1;
        mark.lone = mark.lone.max(lone);
        mark.gap = mark.gap.plus(all);
        if off.is_empty() {
            return None;
        }
        mark.writes[1] += 1;
        let first = || format!("{}, where one row runs {other}", step.site);
        mark.first.get_or_insert_with(first);
        Some(whole)
    }
}

/// A step's writes without their values.
struct Names(Vec<Seen>);

impl Watch for Names {
    fn wrote(&mut self, seen: Seen) -> Option<Vec<f32>> {
        self.0.push(Seen {
            floats: Vec::new(),
            ..seen
        });
        None
    }
}

/// Rows with other kept bytes, by rule.
type Kept = BTreeMap<String, BTreeSet<usize>>;

/// One hash per rank and kept buffer.
type Digest = Vec<Vec<u64>>;

fn hash(floats: &[f32]) -> u64 {
    let mut hasher = DefaultHasher::new();
    floats.iter().for_each(|x| x.to_bits().hash(&mut hasher));
    hasher.finish()
}

fn digest(state: &State) -> Digest {
    let of = |bytes: &Vec<u8>| {
        let mut hasher = DefaultHasher::new();
        bytes.hash(&mut hasher);
        hasher.finish()
    };
    let rank = |kept: &Vec<Vec<u8>>| kept.iter().map(of).collect();
    state.iter().map(rank).collect()
}

/// Streams with their own states, and each one's next row.
struct Streams {
    name: String,
    rows: Vec<Row>,
    starts: Vec<(u32, State)>,
}

impl Streams {
    /// Short prompts, all different.
    fn short(nano: &mut Nano, spec: &Spec) -> Self {
        let (setup, ends) = prompts(spec, spec.slots as u32);
        play(nano, &setup);
        let state = |(slot, &end): (usize, &u32)| {
            let slot = slot as u32;
            (slot, nano.state_upto(slot, end as usize + 1))
        };
        let starts = ends.iter().enumerate().map(state).collect();
        Self::new(spec, "13 to 16 keys", &ends, starts)
    }

    /// Contexts past the indexer's 2,048 listed keys.
    fn long(nano: &mut Nano, spec: &Spec) -> Self {
        let from = spec.context as u32 / 2 + 40;
        let state = |source: u32| {
            let end = from + source;
            play(nano, &pieces(&rows(spec, source, 0, end), 512));
            nano.state_upto(source, end as usize + 1)
        };
        let made: Vec<State> = (0..SOURCES).map(state).collect();
        let slots = 0..spec.slots as u32;
        let starts = slots
            .clone()
            .map(|s| (s, made[(s % SOURCES) as usize].clone()));
        let ends: Vec<u32> = slots.map(|s| from + s % SOURCES).collect();
        Self::new(spec, &format!("{from} keys"), &ends, starts.collect())
    }

    fn new(spec: &Spec, name: &str, ends: &[u32], starts: Vec<(u32, State)>) -> Self {
        let next = |(slot, &end): (usize, &u32)| rows(spec, slot as u32, end, end + 1);
        Self {
            name: name.into(),
            rows: ends.iter().enumerate().flat_map(next).collect(),
            starts,
        }
    }

    /// Kept bytes of the streams of `rows`, hashed.
    fn ends(nano: &Nano, rows: &[Row]) -> Vec<Digest> {
        let end = |r: &Row| digest(&nano.state_upto(r.slot, r.position as usize + 1));
        rows.iter().map(end).collect()
    }
}

/// Every stream's next row, launched alone.
struct Ones {
    /// The row's place in the launch, and its writes.
    seen: Vec<Alone>,
    outs: Vec<Out>,
    ends: Vec<Digest>,
}

impl Ones {
    fn new(nano: &mut Nano, from: &Streams) -> Self {
        let (mut seen, mut outs, mut ends) = (Vec::new(), Vec::new(), Vec::new());
        for (i, row) in from.rows.iter().enumerate() {
            put(nano, &from.starts[i..=i]);
            let mut writes = Vec::new();
            outs.push(nano.launch(&Launch::all(vec![*row], false), Some(&mut writes)));
            ends.extend(Streams::ends(nano, &[*row]));
            seen.push((i, writes));
        }
        Self { seen, outs, ends }
    }

    /// Puts the row of stream `i` at place `order[i]`.
    fn turned(&mut self, order: &[usize]) {
        for ((place, _), &to) in self.seen.iter_mut().zip(order) {
            *place = to;
        }
    }
}

/// Every other stream of `a`, the rest of `b`.
fn mixed(a: (Streams, Ones), b: (Streams, Ones)) -> (Streams, Ones) {
    fn turns<T>(a: Vec<T>, b: Vec<T>) -> Vec<T> {
        let both = a.into_iter().zip(b).enumerate();
        both.map(|(i, (a, b))| if i % 2 == 0 { a } else { b })
            .collect()
    }
    let from = Streams {
        name: format!("{} beside {}", a.0.name, b.0.name),
        rows: turns(a.0.rows, b.0.rows),
        starts: turns(a.0.starts, b.0.starts),
    };
    let ones = Ones {
        seen: turns(a.1.seen, b.1.seen),
        outs: turns(a.1.outs, b.1.outs),
        ends: turns(a.1.ends, b.1.ends),
    };
    (from, ones)
}

/// One launch of the first streams, forwards or backwards.
struct Case<'a> {
    from: &'a Streams,
    ones: &'a Ones,
    count: usize,
    launch: Launch,
}

impl<'a> Case<'a> {
    fn new(from: &'a Streams, ones: &'a Ones, count: usize) -> Self {
        let mut rows = vec![from.rows[0]; count];
        for (row, (place, _)) in from.rows.iter().zip(&ones.seen).take(count) {
            rows[*place] = *row;
        }
        let launch = Launch::all(rows, false);
        Self {
            from,
            ones,
            count,
            launch,
        }
    }

    /// Rows whose kept buffers end with other bytes, by rule.
    fn kept(&self, nano: &Nano) -> Kept {
        let ends = Streams::ends(nano, &self.from.rows[..self.count]);
        let (mut out, places) = (Kept::new(), self.ones.seen.iter().map(|s| s.0));
        for ((a, b), row) in ends.iter().zip(&self.ones.ends).zip(places) {
            for (a, b) in a.iter().zip(b) {
                let other = a.iter().zip(b).enumerate().filter(|(_, (a, b))| a != b);
                other.for_each(|(at, _)| {
                    out.entry(nano.kept_rule(at)).or_default().insert(row);
                });
            }
        }
        out
    }

    fn start(&self, nano: &mut Nano) {
        put(nano, &self.from.starts[..self.count]);
    }

    /// The launch as served: logits that differ, kept buffers.
    fn whole(&self, nano: &mut Nano) -> (Gap, Kept) {
        self.start(nano);
        let out = nano.launch(&self.launch, None);
        let mut all = Gap::default();
        let ones = self.ones.outs.iter().zip(&self.ones.seen);
        for (one, (place, _)) in ones.take(self.count) {
            all.add(&one.logits[0], &out.logits[*place]);
        }
        (all, self.kept(nano))
    }

    /// A judge for this launch. It runs once.
    fn judge(&self, nano: &mut Nano) -> Judge<'a> {
        self.start(nano);
        let mut names = Names(Vec::new());
        nano.watched(&self.launch, &mut names);
        let filled = nano.filled(&self.launch);
        assert!(filled >= self.count, "a row for every stream");
        let (pair, seen) = (nano.pair(&self.launch), &self.ones.seen[..self.count]);
        let place = |(key, i): (String, usize)| {
            let step = &names.0[i];
            ((step.rank, step.at, step.output), key)
        };
        Judge {
            ones: seen,
            known: seen.iter().map(|(_, one)| places(one, pair)).collect(),
            keys: places(&names.0, pair).into_iter().map(place).collect(),
            filled,
            spoilt: None,
            hit: BTreeSet::new(),
            ran: false,
            moved: false,
            by: String::new(),
            before: HashMap::new(),
            raw: None,
            marks: BTreeMap::new(),
            unseen: BTreeSet::new(),
            kept: Kept::new(),
            sure: BTreeSet::new(),
        }
    }

    /// Runs under `judge`. Returns the kept buffers that differ.
    fn judged(&self, nano: &mut Nano, judge: &mut Judge<'_>) -> Kept {
        self.start(nano);
        nano.watched(&self.launch, judge);
        self.kept(nano)
    }

    /// Prints what differs. Returns how many kernels do.
    fn report(&self, nano: &mut Nano) -> usize {
        let (logits, late) = self.whole(nano);
        let mut judge = self.judge(nano);
        let kept = self.judged(nano, &mut judge);
        let head = format!("ROWS | {:>2} rows, {}", self.count, self.from.name);
        let mut same = Vec::new();
        for (name, mark) in &judge.marks {
            let Mark {
                writes,
                gap,
                first,
                lone,
            } = mark;
            let part = format!("{name} ({} of {} rows)", self.count - lone, self.count);
            let name = if *lone > 0 { part } else { name.clone() };
            let Some(first) = first else {
                same.push(name);
                continue;
            };
            println!(
                "{head} | DIFFERS | {name}: {} of {} writes, {} of {} values, by up to {:.1e}, \
                 first at {first}",
                writes[1], writes[0], gap.values, gap.of, gap.relative
            );
        }
        for (rule, rows) in &kept {
            println!("{head} | DIFFERS | {rule}: kept rows of {rows:?}");
        }
        println!(
            "{head} | same    | {} kernels: {}",
            same.len(),
            same.join(", ")
        );
        let unseen: Vec<&str> = judge.unseen.iter().map(String::as_str).collect();
        println!("{head} | not compared in one row | {}", unseen.join(", "));
        println!(
            "{head} | the launch as a whole: {} of {} logits differ, {} rules with other kept bytes",
            logits.values,
            logits.of,
            late.len()
        );
        let whole = usize::from(logits.values > 0 || !late.is_empty());
        (judge.marks.len() - same.len() + kept.len()).max(whole)
    }

    /// Rank 0's first step of every kernel, in order.
    fn kernels(nano: &Nano) -> Vec<(String, usize)> {
        let plan = nano.runs[0].plan();
        let mut out = BTreeMap::new();
        for at in plan.forward() {
            let step = &plan.steps[at];
            if !step.kernel.crosses() && step.rule != "view" {
                out.entry(format!("{} ({})", entry(step), step.rule))
                    .or_insert(at);
            }
        }
        let mut out: Vec<(String, usize)> = out.into_iter().collect();
        out.sort_by_key(|(_, at)| *at);
        out
    }

    /// Plants one fault. Notes the rows that differ then.
    fn plant(&self, nano: &mut Nano, judge: &mut Judge<'_>, fault: ((usize, usize), Slot, Fault)) {
        (judge.spoilt, judge.ran, judge.moved) = (Some(fault), false, false);
        judge.hit.clear();
        self.start(nano);
        nano.watched(&self.launch, judge);
        assert!(judge.ran, "the faulty step runs");
        if !judge.hit.is_empty() {
            return;
        }
        for (rule, rows) in self.kept(nano) {
            let known = judge.kept.get(&rule).cloned().unwrap_or_default();
            judge.hits(&rule, rows.into_iter().filter(|r| !known.contains(r)));
        }
    }

    /// Plants faults in step `at` until one shows.
    fn tries(
        &self,
        nano: &mut Nano,
        judge: &mut Judge<'_>,
        (at, numbers): (usize, bool),
        until: impl Fn() -> bool,
    ) -> Result<String, Vec<String>> {
        let (all, mut tried) = (self.count, Vec::new());
        let (up, down) = (Fault::Moved(all, 1000.0), Fault::Moved(all, -1000.0));
        let whose = |nano: &Nano, rank: usize| nano.runs[rank].plan().steps.get(at).map(entry);
        // The last row's experts may live on another rank.
        for rank in 0..RANKS {
            if whose(nano, rank) != whose(nano, 0) {
                continue;
            }
            for (slot, float) in nano.inputs((rank, at), all) {
                let what = format!("rank {rank} {} x {}", slot.form.name(), slot.len / all);
                let faults: &[Fault] = match float {
                    true => &[Fault::Turned(all), up, down],
                    false if numbers => &[Fault::Copied(all)],
                    false => &[],
                };
                for &fault in faults {
                    if until() {
                        tried.push(format!("{what}, own write not tried in time"));
                        return Err(tried);
                    }
                    self.plant(nano, judge, ((rank, at), slot, fault));
                    // Two rows with the same numbers can meet.
                    let last = judge.hit.contains(&(all - 1));
                    if last && (judge.hit.len() == 1 || !float) {
                        return Ok(what);
                    }
                    let own = if judge.moved { "changed" } else { "the same" };
                    let rows = &judge.hit;
                    tried.push(format!("{what} {fault:?}, own write {own}, rows {rows:?}"));
                }
            }
        }
        Err(tried)
    }

    /// Plants faults in kernels without one. Returns those not noticed.
    fn faults(
        &self,
        nano: &mut Nano,
        (card, noticed): (bool, &mut BTreeMap<String, String>),
        until: impl Fn() -> bool,
    ) -> usize {
        let mut judge = self.judge(nano);
        judge.raw = Some(HashMap::new());
        judge.kept = self.judged(nano, &mut judge);
        let (head, mut missed) = (format!("FAULTS | {:>2} rows", self.count), 0);
        for (name, at) in Self::kernels(nano) {
            if noticed.contains_key(&name) {
                continue;
            }
            // On a card only the first row's numbers are safe.
            let safe = ["mxfp4_group", "hh_fours (", "_cast_", "_take"];
            let numbers = !card || safe.iter().any(|part| name.contains(part));
            let tried = match self.tries(nano, &mut judge, (at, numbers), &until) {
                Ok(input) => {
                    // The kernel that shows it had a wrong input too.
                    let by = std::mem::take(&mut judge.by);
                    println!("{head} | noticed | {name} | {input}, by {by}");
                    if by != name && by.contains(" (") {
                        noticed.entry(by).or_insert(format!("after {name}"));
                    }
                    noticed.insert(name, input);
                    continue;
                }
                Err(tried) => tried,
            };
            let planted = tried.iter().any(|t| t.contains("own write"));
            let kind = if planted {
                "NOT noticed"
            } else {
                "not planted"
            };
            let place = nano.place(at);
            println!("{head} | {kind} | {name} at {place} | {}", tried.join("; "));
            missed += usize::from(planted);
        }
        missed
    }
}

/// Streams of short or long contexts, and each row alone.
fn streams(nano: &mut Nano, spec: &Spec, long: bool) -> (Streams, Ones) {
    let from = match long {
        true => Streams::long(nano, spec),
        false => Streams::short(nano, spec),
    };
    let ones = Ones::new(nano, &from);
    println!("ROWS | {} rows alone on {RANKS} ranks", ones.seen.len());
    (from, ones)
}

fn open(spec: &Spec, knobs: &str, counts: &[usize]) -> (Nano, usize) {
    println!("\nROWS | knobs [{knobs}]");
    let most = counts.iter().copied().max().expect("a count");
    assert!(most <= spec.slots as usize, "a stream for every row");
    (Nano::open(spec, false, knobs), most)
}

/// Launches of `counts` rows, and a control on a card.
pub fn run(spec: &Spec, knobs: &str, counts: &[usize]) -> [usize; 2] {
    let (mut nano, most) = open(spec, knobs, counts);
    let (mut differ, mut control) = (0, 0);
    let mut made = Vec::new();
    for long in [false, true] {
        let (from, mut ones) = streams(&mut nano, spec, long);
        for &count in counts {
            differ += Case::new(&from, &ones, count).report(&mut nano);
        }
        // Every row now has another place and other neighbours.
        let back: Vec<usize> = (0..most).rev().collect();
        ones.turned(&back);
        let case = Case::new(&from, &ones, most);
        println!("ROWS | the same rows backwards");
        differ += case.report(&mut nano);
        if spec.card && !long {
            println!("CONTROL | {CONTROL} must differ:");
            nano.replan(&[CONTROL.into()]);
            control = case.report(&mut nano);
            nano.replan(&[]);
        }
        let forth: Vec<usize> = (0..most).collect();
        ones.turned(&forth);
        made.push((from, ones));
    }
    // Short streams keep their bits beside long ones.
    let (long, short) = (made.pop(), made.pop());
    let (from, ones) = mixed(short.expect("short ones"), long.expect("long ones"));
    for &count in counts.iter().step_by(2) {
        differ += Case::new(&from, &ones, count).report(&mut nano);
    }
    let other = (1..=most).filter(|&n| {
        let (logits, kept) = Case::new(&from, &ones, n).whole(&mut nano);
        logits.values > 0 || !kept.is_empty()
    });
    let other: Vec<usize> = other.collect();
    println!("ROWS | as a whole, 1 to {most} users | other bits at {other:?}");
    differ += other.len();
    println!("ROWS RESULT | {differ} differ, control {control}");
    [differ, control]
}

/// Faults in every kernel. Returns those not noticed.
pub fn faults(spec: &Spec, knobs: &str, counts: &[usize], late: impl Fn() -> bool) -> usize {
    let (mut nano, _) = open(spec, knobs, counts);
    let short = streams(&mut nano, spec, false);
    let long = streams(&mut nano, spec, true);
    let (from, ones) = mixed(short, long);
    let (mut noticed, mut missed) = (BTreeMap::new(), 0);
    for &count in counts {
        let case = Case::new(&from, &ones, count);
        missed += case.faults(&mut nano, (spec.card, &mut noticed), &late);
    }
    let of = noticed.len();
    println!("FAULTS RESULT | noticed in {of} kernels, NOT noticed in {missed}");
    missed
}
