//! Launch patterns that must give a row the same bits.

use super::blame::{Alone, Book, Culprit, Gap, Pair};
use super::blame::{alone, compare, file, first, state_gaps, trace};
use super::model::{SLOTS, Spec};
use super::ranks::{Launch, Nano, Out, Seen, State};
use std::time::Instant;
use tessera_engine_hooks::Row;
use tessera_graph::DType;

/// A start state and the launches to check from it.
#[derive(Clone, Debug)]
pub struct Case {
    pub name: String,
    pub setup: Vec<Launch>,
    pub launches: Vec<Launch>,
}

impl Case {
    /// Rows of its largest launch.
    pub fn most(&self) -> usize {
        let rows = self.launches.iter().map(|l| l.rows.len());
        rows.max().unwrap_or(0)
    }
}

/// The findings of one case.
#[derive(Clone, Debug)]
pub struct Verdict {
    pub name: String,
    pub hidden: Gap,
    pub logits: Gap,
    /// Kept buffers that ended with other bytes.
    pub kept: usize,
    pub culprit: Option<String>,
    /// The knob that turns the culprit's rule off.
    pub switch: Option<String>,
    pub seconds: f64,
}

impl Verdict {
    pub fn passed(&self) -> bool {
        self.hidden.values + self.logits.values + self.kept == 0
    }

    pub fn line(&self) -> String {
        let count = |g: &Gap| match g.of {
            0 => "-".into(),
            _ => format!("{}/{}", g.values, g.of),
        };
        let result = if self.passed() { "same" } else { "DIFFERS" };
        let culprit = self.culprit.as_deref().unwrap_or("");
        format!(
            "{:<46} | {result:<7} | hidden {:<15} logits {:<15} kept buffers {:<3} | {:>5.1} s | \
             {culprit}",
            self.name,
            count(&self.hidden),
            count(&self.logits),
            self.kept,
            self.seconds
        )
    }
}

/// Rule name starts, each with its off knob.
const SWITCHES: [(&str, &str); 13] = [
    ("intel_conv_tri", "intel_conv_tri:on=0"),
    ("intel_norm_slice", "intel_norm_slice:on=0"),
    ("intel_xrows", "intel_xrows:on=0"),
    ("intel_delta_hh", "intel_delta_hh:on=0"),
    ("intel_gdp_decay_beta", "intel_gdp_decay_beta:on=0"),
    ("intel_norm_gate", "intel_norm_gate:on=0"),
    ("intel_wide_residual", "intel_wide_residual:on=0"),
    ("intel_listed", "intel_listed_fp8:on=0"),
    ("dsa_pick", "dsa_pick:on=0"),
    ("intel_mxfp4", "intel_picked_mxfp4:on=0"),
    ("intel_route", "intel_route:on=0"),
    ("intel_clamped_relu2", "intel_clamped_relu2:on=0"),
    ("intel_conv", "intel_conv1d:bf16=0"),
];

/// Matmul entries of one chain, with the knobs against them.
const DIRECT: [(&str, &str); 2] = [
    ("mxfp8_tall", "intel_mm:mxfp8_direct_min_m=0"),
    ("bf16_tall", "intel_mm:bf16_direct_min_m=0"),
];

/// Generic rules with no other way to run their nodes.
const NEEDED: [&str; 14] = [
    "all_gather",
    "all_reduce",
    "allow",
    "append",
    "argmax",
    "cast",
    "gather",
    "gather_rows",
    "map",
    "mean",
    "reduce_scatter",
    "take",
    "view",
    "widen",
];

/// Turns the culprit's rule off: a knob, else a bar.
fn switch(culprit: &Culprit) -> Option<String> {
    let rule = culprit.rule.as_str();
    let has = |name: &&(&str, &str)| culprit.entry.contains(name.0);
    if let Some((_, knob)) = DIRECT.iter().find(has) {
        return Some((*knob).into());
    }
    let knob = SWITCHES.iter().find(|(name, _)| rule.starts_with(name));
    match knob {
        Some((_, knob)) => Some((*knob).into()),
        None if NEEDED.contains(&rule) => None,
        None => Some(format!("bar:{rule}")),
    }
}

fn token(spec: &Spec, slot: u32, position: u32) -> u32 {
    let mix = (u64::from(slot) * 7919 + u64::from(position) + 1) * 2_654_435_761;
    ((mix >> 7) % spec.vocab) as u32
}

/// Rows `from..to` of stream `slot`.
pub fn rows(spec: &Spec, slot: u32, from: u32, to: u32) -> Vec<Row> {
    let row = |position| Row {
        slot,
        token: token(spec, slot, position),
        position,
    };
    (from..to).map(row).collect()
}

/// `rows` as prompt pieces of `size` rows.
pub fn pieces(rows: &[Row], size: usize) -> Vec<Launch> {
    let pieces = rows.chunks(size).map(<[Row]>::to_vec);
    pieces.map(Launch::piece).collect()
}

/// `rows` as steps of `size` picking rows.
fn steps(rows: &[Row], size: usize, verify: bool) -> Vec<Launch> {
    let steps = rows.chunks(size).map(<[Row]>::to_vec);
    steps.map(|r| Launch::all(r, verify)).collect()
}

/// One user's prompt length before decoding.
pub fn prompt(spec: &Spec) -> u32 {
    if spec.small { 12 } else { 40 }
}

/// Eight or `size` tokens of one user, `size` a step.
fn one_user(spec: &Spec, slot: u32, size: usize, verify: bool) -> Case {
    let (p, tokens) = (prompt(spec), size.max(8) as u32);
    let mode = if verify { "a. verify" } else { "s. steps" };
    Case {
        name: format!("{mode} of {size} rows, one user in slot {slot}"),
        setup: pieces(&rows(spec, slot, 0, p), 64),
        launches: steps(&rows(spec, slot, p, p + tokens), size, verify),
    }
}

/// `each` draft rows. The first `kept` are right.
pub fn drafts(spec: &Spec, slot: u32, from: u32, [each, kept]: [u32; 2]) -> Launch {
    let mut launch = Launch::all(rows(spec, slot, from, from + each), true);
    for i in kept as usize..each as usize {
        let row = &mut launch.rows[i];
        row.token = (row.token + 1) % spec.vocab as u32;
        launch.keep[i] = false;
    }
    launch
}

/// Eight tokens of one user, verified with wrong drafts between.
fn wrong_drafts(spec: &Spec, size: u32, kept: u32) -> Case {
    let (p, end) = (prompt(spec), prompt(spec) + 8);
    let mut launches = Vec::new();
    let mut at = p;
    while at + size < end {
        launches.push(drafts(spec, 0, at, [size, kept]));
        at += kept;
    }
    launches.push(drafts(spec, 0, at, [end - at, end - at]));
    Case {
        name: format!("a. verify of {size} rows, {kept} kept, one user"),
        setup: pieces(&rows(spec, 0, 0, p), 64),
        launches,
    }
}

/// Prompts of several users, unequal but one padded size.
pub fn prompts(spec: &Spec, users: u32) -> (Vec<Launch>, Vec<u32>) {
    let ends: Vec<u32> = (0..users).map(|slot| 13 + slot % 4).collect();
    let prompt = |slot: u32| Launch::piece(rows(spec, slot, 0, ends[slot as usize]));
    ((0..users).map(prompt).collect(), ends)
}

/// Every user at once, `each` rows a user.
fn all_users(spec: &Spec, each: u32, verify: bool) -> Case {
    let (setup, ends) = prompts(spec, SLOTS as u32);
    let next = |(slot, &end): (usize, &u32)| rows(spec, slot as u32, end, end + each);
    let together: Vec<Row> = ends.iter().enumerate().flat_map(next).collect();
    let mode = if verify { "verify" } else { "step" };
    Case {
        name: format!("b. {SLOTS} users, one {mode} of {} rows", together.len()),
        setup,
        launches: vec![Launch::all(together, verify)],
    }
}

/// Four users with one to four right drafts each.
fn mixed_drafts(spec: &Spec) -> Case {
    let (setup, ends) = prompts(spec, 4);
    let join = |parts: Vec<Launch>| {
        let mut whole = Launch::all(Vec::new(), true);
        for part in parts {
            whole.rows.extend(part.rows);
            whole.keep.extend(part.keep);
        }
        whole.picks = (0..whole.rows.len() as u32).collect();
        whole
    };
    let users = || {
        ends.iter()
            .enumerate()
            .map(|(slot, &end)| (slot as u32, end))
    };
    let first = users().map(|(slot, end)| drafts(spec, slot, end, [4, slot + 1]));
    let rest = |(slot, end): (u32, u32)| drafts(spec, slot, end + slot + 1, [3 - slot; 2]);
    let launches = vec![join(first.collect()), join(users().map(rest).collect())];
    Case {
        name: "b. 4 users, verify of 16 rows, 1 to 4 kept".into(),
        setup,
        launches,
    }
}

/// A prompt in pieces of `size`, then a step.
fn prompt_pieces(spec: &Spec, size: usize) -> Case {
    let len = if spec.small { 70 } else { 130 };
    let mut launches = pieces(&rows(spec, 0, 0, len), size);
    launches.extend(steps(&rows(spec, 0, len, len + 1), 1, false));
    Case {
        name: format!("c. prompt of {len} in pieces of {size} rows"),
        setup: Vec::new(),
        launches,
    }
}

/// Steps past the indexer's 2,048 listed keys.
fn past_keep(spec: &Spec, size: usize, verify: bool) -> Case {
    let from = spec.context as u32 / 2 + 40;
    let mode = if verify { "verify" } else { "step" };
    Case {
        name: format!("d. {from} keys kept, {mode} of {size} rows"),
        setup: pieces(&rows(spec, 0, 0, from), 512),
        launches: steps(&rows(spec, 0, from, from + size as u32), size, verify),
    }
}

/// `all` rows of one user in steps of `size`.
fn forced(spec: &Spec, (from, all): (u32, u32), size: u32) -> Case {
    Case {
        name: format!("e. {from} keys, one user, {size} rows a step"),
        setup: pieces(&rows(spec, 0, 0, from), 512),
        launches: steps(&rows(spec, 0, from, from + all), size as usize, false),
    }
}

/// `size` rows of user 1 beside users with one row each.
fn crowded(spec: &Spec, from: Option<u32>, size: u32) -> Case {
    let users = spec.slots as u32 + 1 - size;
    let (mut setup, mut ends) = prompts(spec, users);
    if let Some(from) = from {
        setup.splice(1..2, pieces(&rows(spec, 1, 0, from), 512));
        ends[1] = from;
    }
    let next = |(slot, &end): (usize, &u32)| {
        let each = if slot == 1 { size } else { 1 };
        rows(spec, slot as u32, end, end + each)
    };
    let together = ends.iter().enumerate().flat_map(next).collect();
    let keys = ends[1];
    Case {
        name: format!("e. {keys} keys, {size} rows beside {} users", users - 1),
        setup,
        launches: vec![Launch::all(together, false)],
    }
}

/// Steps with `sizes` rows of one user, alone and in company.
pub fn one_slot(spec: &Spec, sizes: &[u32]) -> Vec<(u32, Case)> {
    let all = sizes.iter().copied().max().expect("a size");
    let long = spec.context as u32 / 2 + 40;
    let mut out = Vec::new();
    for from in [prompt(spec), long] {
        out.extend(sizes.iter().map(|&n| (n, forced(spec, (from, all), n))));
    }
    let shared = sizes.iter().filter(|&&n| u64::from(n) < spec.slots);
    for &n in shared.filter(|&&n| n >= 4) {
        out.extend([None, Some(long)].map(|from| (n, crowded(spec, from, n))));
    }
    out
}

/// The cases of a plain or a drafting server.
pub fn cases(spec: &Spec, tapped: bool) -> Vec<Case> {
    let mut out = Vec::new();
    match tapped {
        true => {
            out.extend([1, 2, 3, 4, 5, 8, 16].map(|size| one_user(spec, 0, size, true)));
            out.extend([(2, 1), (4, 1), (4, 2), (5, 3)].map(|(n, k)| wrong_drafts(spec, n, k)));
            out.extend([2, 4].map(|size| one_user(spec, 3, size, true)));
            out.push(mixed_drafts(spec));
        }
        false => out.extend([2, 3, 4, 5, 8, 16].map(|size| one_user(spec, 0, size, false))),
    }
    out.push(all_users(spec, 1, false));
    out.push(all_users(spec, 4, tapped));
    out.extend([64, 33, 17, 2].map(|size| prompt_pieces(spec, size)));
    out.push(past_keep(spec, 4, tapped));
    if !tapped {
        out.push(past_keep(spec, 64, false));
    }
    out
}

pub fn streams(launches: &[Launch]) -> Vec<u32> {
    let rows = launches.iter().flat_map(|l| &l.rows);
    let mut all: Vec<u32> = rows.map(|r| r.slot).collect();
    all.sort_unstable();
    all.dedup();
    all
}

pub fn states(nano: &Nano, slots: &[u32]) -> Vec<(u32, State)> {
    slots.iter().map(|&s| (s, nano.state(s))).collect()
}

pub fn put(nano: &mut Nano, states: &[(u32, State)]) {
    for (slot, state) in states {
        nano.restore(*slot, state);
    }
}

pub fn play(nano: &mut Nano, launches: &[Launch]) -> Book {
    let mut book = Book::new();
    for launch in launches {
        let out = nano.launch(launch, None);
        file(&mut book, launch, out);
    }
    book
}

/// Rows run one by one: their start, outputs and end.
pub struct Reference {
    rows: Vec<Row>,
    start: Vec<(u32, State)>,
    book: Book,
    end: Vec<(u32, State)>,
}

/// Runs the rows of `case` alone, unless `last` did.
fn reference(nano: &mut Nano, case: &Case, last: &mut Option<Reference>) {
    let ones = alone(&case.launches);
    let before = case.setup.iter().flat_map(|l| &l.rows);
    let after = ones.iter().flat_map(|l| &l.rows);
    let rows: Vec<Row> = before.chain(after).copied().collect();
    if last.as_ref().is_some_and(|r| r.rows == rows) {
        return;
    }
    let slots = streams(&case.launches);
    nano.clear(&slots);
    play(nano, &case.setup);
    let start = states(nano, &slots);
    let book = play(nano, &ones);
    let end = states(nano, &slots);
    *last = Some(Reference {
        rows,
        start,
        book,
        end,
    });
}

/// Runs `case` against its rows one by one.
pub fn check(nano: &mut Nano, case: &Case, last: &mut Option<Reference>) -> Verdict {
    let clock = Instant::now();
    reference(nano, case, last);
    let want = last.as_ref().expect("a reference");
    put(nano, &want.start);
    let got = play(nano, &case.launches);
    let gaps = compare(&want.book, &got);
    let kept = |(slot, state): &(u32, State)| state_gaps(state, &nano.state(*slot)).len();
    let mut verdict = Verdict {
        name: case.name.clone(),
        hidden: gaps[0],
        logits: gaps[1],
        kept: want.end.iter().map(kept).sum(),
        culprit: None,
        switch: None,
        seconds: 0.0,
    };
    if !verdict.passed() {
        let found = blame(nano, case, &want.start);
        verdict.switch = found.as_ref().and_then(|(_, c)| switch(c));
        verdict.culprit = Some(match found {
            Some((at, c)) => format!("launch {} of {}: {c}", at + 1, case.launches.len()),
            None => "none with steps run one at a time: a hazard between steps".into(),
        });
    }
    verdict.seconds = clock.elapsed().as_secs_f64();
    verdict
}

/// The first launch that differs, and its culprit.
fn blame(nano: &mut Nano, case: &Case, start: &[(u32, State)]) -> Option<(usize, Culprit)> {
    put(nano, start);
    for (at, launch) in case.launches.iter().enumerate() {
        let before = states(nano, &streams(std::slice::from_ref(launch)));
        if let Some(found) = trace(nano, launch, &before) {
            return Some((at, found));
        }
    }
    None
}

/// One launch of the plain graph, to repeat with taps.
pub struct Untapped {
    launch: Launch,
    start: State,
    out: Out,
    end: State,
    seen: Alone,
}

/// Records a decode step and prompt ends without taps.
pub fn untapped(nano: &mut Nano, spec: &Spec, most: usize) -> Vec<Untapped> {
    nano.clear(&[0]);
    let p = prompt(spec);
    play(nano, &pieces(&rows(spec, 0, 0, p), 64));
    let start = nano.state(0);
    let run = |n: u32| {
        let launch = Launch::piece(rows(spec, 0, p, p + n));
        nano.restore(0, &start);
        let out = nano.launch(&launch, None);
        let end = nano.state(0);
        nano.restore(0, &start);
        let mut seen = Vec::new();
        nano.launch(&launch, Some(&mut seen));
        seen.retain(|s| s.rank == 0);
        let start = start.clone();
        Untapped {
            launch,
            start,
            out,
            end,
            seen: (0, seen),
        }
    };
    let sizes = [1, 17, 33, 64].into_iter();
    sizes.filter(|&n| n as usize <= most).map(run).collect()
}

/// Whether `step` comes after the last block.
fn in_tail(step: &Seen) -> bool {
    step.site.starts_with("tail")
}

/// The steps up to the head. Taps cut it otherwise.
fn body(seen: &[Seen]) -> Vec<Seen> {
    let before = |s: &&Seen| !s.site.contains(":head");
    seen.iter().take_while(before).cloned().collect()
}

/// How two tails compute the logits, and from what.
fn heads(plain: &[Seen], tapped: &[Seen], hidden: usize) -> String {
    let line = |s: &Seen| format!("{} writes {} {}", s.entry, s.floats.len(), s.form);
    let lines = |seen: &[Seen]| {
        let from = seen.iter().skip_while(|s| !s.site.contains(":head"));
        from.take(3).map(line).collect::<Vec<_>>().join(", ")
    };
    let input = |seen: &[Seen]| {
        let own = |s: &&Seen| in_tail(s) && s.floats.len() == hidden;
        let step = seen.iter().rfind(own)?;
        let bits = |x: &f32| DType::Bf16.round(*x).to_bits();
        Some(step.floats.iter().map(bits).collect::<Vec<u32>>())
    };
    let inputs = match (input(plain), input(tapped)) {
        (Some(a), Some(b)) => {
            let other = a.iter().zip(&b).filter(|(x, y)| x != y).count();
            format!("{other} of {hidden} head inputs differ")
        }
        _ => "head inputs not found".into(),
    };
    let (plain, tapped) = (lines(plain), lines(tapped));
    format!("all blocks agree, {inputs}. Head: {plain}. With taps: {tapped}")
}

/// Repeats `want` with taps. Every bit must stay.
pub fn tapped(nano: &mut Nano, want: &Untapped) -> Verdict {
    let clock = Instant::now();
    nano.restore(0, &want.start);
    let out = nano.launch(&want.launch, None);
    let mut books = [Book::new(), Book::new()];
    let hidden = Vec::new();
    let logits = want.out.logits.clone();
    file(&mut books[0], &want.launch, Out { hidden, logits });
    file(&mut books[1], &want.launch, out);
    let gaps = compare(&books[0], &books[1]);
    let mut verdict = Verdict {
        name: format!("t. tap against none, {} rows", want.launch.rows.len()),
        hidden: gaps[0],
        logits: gaps[1],
        kept: state_gaps(&want.end, &nano.state(0)).len(),
        culprit: None,
        switch: None,
        seconds: 0.0,
    };
    if !verdict.passed() {
        nano.restore(0, &want.start);
        let mut seen = Vec::new();
        nano.launch(&want.launch, Some(&mut seen));
        seen.retain(|s| s.rank == 0);
        let plain = &want.seen.1;
        let found = first(&[(0, body(plain))], &body(&seen), 1, Pair::Rows);
        let none = || heads(plain, &seen, nano.hidden);
        verdict.culprit = Some(found.map_or_else(none, |c| c.to_string()));
    }
    verdict.seconds = clock.elapsed().as_secs_f64();
    verdict
}
