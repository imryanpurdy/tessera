//! Compares many-row launches with one-row launches, bit by bit.

pub mod blame;
mod cases;
mod commits;
pub mod model;
pub mod ranks;
pub mod rules;
pub mod same;

use cases::{Case, Untapped, Verdict, cases, check, tapped, untapped};
use model::Spec;
use ranks::Nano;
use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Instant;

/// Culprits to turn off one after another.
const ROUNDS: u64 = 2;
/// Latest start of a case, in seconds. Reruns stop earlier.
const LIMIT: u64 = 240;
/// The shapes the drafting server runs with.
const SERVED: &str = "";

/// A failing case, its graph and its knobs.
type Failed = (bool, String, Case);

/// The part of the cases to run.
pub struct Scope {
    /// Most rows of a launch.
    pub most: usize,
    /// Whether to run the graph without taps too.
    pub plain: bool,
    /// Parts of case names, unless `NANO_CASES` has some.
    pub names: &'static str,
    pub start: Instant,
}

impl Scope {
    fn takes(&self, name: &str) -> bool {
        let own = text("NANO_CASES");
        let parts = if own.is_empty() { self.names } else { &own };
        parts.split(',').any(|part| name.contains(part.trim()))
    }

    /// Whether `share` quarters of the time are over.
    fn late(&self, share: u64) -> bool {
        let limit = number("NANO_SECONDS", LIMIT);
        self.start.elapsed().as_secs() * 4 >= limit * share
    }
}

/// `NANO_KNOBS` or the server's shapes, then `NANO_OFF`.
#[allow(clippy::disallowed_methods, reason = "a switch set by hand")]
pub fn knobs() -> String {
    let own = std::env::var("NANO_KNOBS").unwrap_or_else(|_| SERVED.into());
    let all = format!("{own},{}", text("NANO_OFF"));
    all.trim_matches(',').to_owned()
}

/// The environment's number `name`, or `default`.
pub fn number(name: &str, default: u64) -> u64 {
    text(name).trim().parse().unwrap_or(default)
}

/// The environment's `name`, or nothing.
#[allow(clippy::disallowed_methods, reason = "a switch set by hand")]
pub fn text(name: &str) -> String {
    std::env::var(name).unwrap_or_default()
}

/// The findings of a run so far.
#[derive(Default)]
struct Ran {
    /// Whether the graph has taps, a case and its result.
    cases: Vec<(bool, Case, Verdict)>,
    before: Vec<Untapped>,
    taps: Vec<Verdict>,
    /// Cases left out when the time was up.
    late: usize,
    /// Graphs that a panic stopped.
    stopped: Vec<String>,
}

impl Ran {
    fn verdicts(&self) -> impl Iterator<Item = (bool, &Verdict)> {
        let taps = self.taps.iter().map(|v| (true, v));
        taps.chain(self.cases.iter().map(|(drafts, _, v)| (*drafts, v)))
    }

    /// Whether every case ran and was the same.
    fn passed(&self) -> bool {
        let same = self.verdicts().all(|(_, v)| v.passed());
        same && self.stopped.is_empty() && self.late == 0
    }

    /// One line: how many cases differ, and the first.
    fn result(&self) -> String {
        let bad: Vec<_> = self.verdicts().filter(|(_, v)| !v.passed()).collect();
        let first = bad.first().map(|(drafts, v)| {
            let culprit = v.culprit.as_deref().unwrap_or("no culprit");
            format!(" | first: {culprit} | in {}, {}", graph(*drafts), v.name)
        });
        format!(
            "NANO RESULT | {} of {} cases differ, {} not run, {} graphs stopped{}",
            bad.len(),
            self.verdicts().count(),
            self.late,
            self.stopped.len(),
            first.unwrap_or_default()
        )
    }
}

fn graph(drafts: bool) -> &'static str {
    if drafts { "drafting" } else { "plain" }
}

/// Runs the cases in `scope` on one graph.
fn check_all(nano: &mut Nano, spec: &Spec, scope: &Scope, ran: &mut Ran) {
    let mut last = None;
    for case in cases(spec, nano.tapped) {
        if case.most() > scope.most || !scope.takes(&case.name) {
            continue;
        }
        if scope.late(4) {
            ran.late += 1;
            continue;
        }
        let verdict = check(nano, &case, &mut last);
        show(nano.tapped, "", &verdict);
        ran.cases.push((nano.tapped, case, verdict));
    }
    if nano.tapped {
        commit_all(nano, spec, scope, ran);
    }
}

/// Commits a few checks with and without waves.
fn commit_all(nano: &mut Nano, spec: &Spec, scope: &Scope, ran: &mut Ran) {
    for case in commits::cases(spec) {
        if case.most() > scope.most || !scope.takes(&case.name) {
            continue;
        }
        if scope.late(4) {
            ran.late += 1;
            continue;
        }
        let verdict = commits::check(nano, &case);
        show(true, "", &verdict);
        ran.taps.push(verdict);
    }
}

fn show(drafts: bool, knobs: &str, verdict: &Verdict) {
    let graph = graph(drafts);
    println!("NANO | {graph:<8} | {knobs} | {}", verdict.line());
}

/// Runs `cases` with `knobs`. Returns those worth another switch.
fn again(
    (spec, scope): (&Spec, &Scope),
    drafts: bool,
    knobs: &str,
    cases: &[Case],
) -> Vec<(Failed, String)> {
    let (mut nano, mut last) = (Nano::open(spec, drafts, knobs), None);
    let mut out = Vec::new();
    for case in cases.iter().take_while(|_| !scope.late(4)) {
        let verdict = check(&mut nano, case, &mut last);
        show(drafts, knobs, &verdict);
        // A rule that is off stays off.
        let next = verdict.switch.filter(|s| !knobs.contains(s.as_str()));
        if let Some(switch) = next {
            out.push(((drafts, knobs.to_owned(), case.clone()), switch));
        }
    }
    out
}

/// Turns each culprit's rule off, until a case passes.
fn without(spec: &Spec, mut failed: Vec<(Failed, String)>, scope: &Scope) {
    for _ in 0..number("NANO_ROUNDS", ROUNDS) {
        let mut groups: BTreeMap<(bool, String), Vec<Case>> = BTreeMap::new();
        for ((drafts, knobs, case), switch) in failed.drain(..) {
            let knobs = format!("{knobs},{switch}");
            let knobs = knobs.trim_start_matches(',').to_owned();
            groups.entry((drafts, knobs)).or_default().push(case);
        }
        for ((drafts, knobs), cases) in groups {
            if scope.late(3) {
                println!(
                    "NANO | time is up, {} cases not rerun with {knobs}",
                    cases.len()
                );
                continue;
            }
            // Some nodes may have no other rule.
            let run = AssertUnwindSafe(|| again((spec, scope), drafts, &knobs, &cases));
            match catch_unwind(run) {
                Ok(next) => failed.extend(next),
                Err(_) => println!("NANO | cannot run with {knobs}, see above"),
            }
        }
    }
}

/// Opens a graph, compares taps, then runs its cases.
fn one_graph(spec: &Spec, knobs: &str, scope: &Scope, drafts: bool, ran: &mut Ran) {
    let mut nano = Nano::open(spec, drafts, knobs);
    if !drafts && scope.takes("t. tap") {
        ran.before = untapped(&mut nano, spec, scope.most);
    }
    for want in ran.before.iter().filter(|_| drafts) {
        let verdict = tapped(&mut nano, want);
        show(true, "", &verdict);
        ran.taps.push(verdict);
    }
    check_all(&mut nano, spec, scope, ran);
    let [lower, bind, run, _] = nano.took;
    let graph = graph(drafts);
    println!("NANO | {graph}: lowering {lower:.1} s, binding {bind:.1} s, launches {run:.1} s");
}

/// Rows of the steps that give one user other bits.
pub fn one_slot(spec: &Spec, knobs: &str, sizes: &[u32]) -> Vec<u32> {
    println!("\nNANO | knobs [{knobs}]");
    let (mut nano, mut last) = (Nano::open(spec, false, knobs), None);
    let mut other = Vec::new();
    for (size, case) in cases::one_slot(spec, sizes) {
        let verdict = check(&mut nano, &case, &mut last);
        show(false, "", &verdict);
        if !verdict.passed() {
            other.push(size);
        }
    }
    println!("NANO | rows a step with other bits: {other:?}");
    other
}

/// Runs the cases in `scope`. Fails with the result line.
pub fn run(spec: &Spec, knobs: &str, scope: &Scope) -> Result<(), String> {
    println!("\nNANO | knobs [{knobs}]");
    let mut ran = Ran::default();
    for drafts in [false, true].into_iter().filter(|&d| d || scope.plain) {
        if scope.late(3) {
            let graph = graph(drafts);
            ran.stopped
                .push(format!("{graph} graph not opened, the time was up"));
            continue;
        }
        // A panic must not lose what ran before it.
        let go = AssertUnwindSafe(|| one_graph(spec, knobs, scope, drafts, &mut ran));
        if catch_unwind(go).is_err() {
            let graph = graph(drafts);
            ran.stopped
                .push(format!("{graph} graph stopped, see above"));
        }
        println!("NANO | {:.1} s so far", scope.start.elapsed().as_secs_f64());
    }
    println!("\nNANO | table, knobs [{knobs}]");
    ran.cases.iter().for_each(|(d, _, v)| show(*d, "", v));
    ran.taps.iter().for_each(|v| show(true, "", v));
    ran.stopped.iter().for_each(|s| println!("NANO | {s}"));
    println!("\n{}", ran.result());
    println!("\nNANO | each case that differs, without the culprit's rule");
    let switched = ran.cases.iter().filter_map(|(drafts, case, verdict)| {
        let failed = (*drafts, knobs.to_owned(), case.clone());
        verdict.switch.clone().map(|switch| (failed, switch))
    });
    without(spec, switched.collect(), scope);
    let seconds = scope.start.elapsed().as_secs_f64();
    println!("NANO | done at {seconds:.1} s");
    match ran.passed() {
        true => Ok(()),
        false => Err(ran.result()),
    }
}
