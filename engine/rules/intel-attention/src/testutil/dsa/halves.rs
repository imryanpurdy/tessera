//! Card times of the scoring and the picking launches apart.

use super::Spec;
use super::card::{picking, ready};
use super::parity::Data;
use super::times::spec;
use super::turns::{LONG, SHORT, some};
use crate::testutil::timed::{head, line, turns};
use std::time::{Duration, Instant};
use tessera_interp::Tensor;
use tessera_lower::{Arg, Kernel, KernelRef, Launch, Needs, Plan, Settings, Source, Step};
use tessera_run_device::Run;

const ROWS: [usize; 4] = [1, 16, 128, 512];
/// Latest start of a launch. Killing one resets its card.
const LIMIT: Duration = Duration::from_secs(60);
/// A slice launches its scores, then its picks.
const PAIR: usize = 2;

/// A pick's scoring launches alone.
#[derive(Debug)]
struct Scoring(KernelRef);

impl Kernel for Scoring {
    fn name(&self) -> &'static str {
        self.0.name()
    }
    fn source(&self) -> Source {
        self.0.source()
    }
    fn needs(&self) -> Needs {
        self.0.needs()
    }
    fn launches(&self, step: &Step) -> Vec<Launch> {
        self.0.launches(step).into_iter().step_by(PAIR).collect()
    }
}

/// `plan` without the launches that pick.
fn scoring(mut plan: Plan) -> Plan {
    let at = picking(&plan);
    let step = &mut plan.steps[at];
    step.kernel = KernelRef::new(Scoring(step.kernel.clone()));
    plan
}

/// Launches of a whole pick, and those that score.
pub fn halves_split() -> [usize; 2] {
    let s = spec(512, LONG[0][1]);
    let launches = |p: &Plan| p.steps[picking(p)].launches();
    let [whole, half] = [s.plan("probe=0"), scoring(s.plan("probe=0"))].map(|p| launches(&p));
    // The last argument is the mode.
    let scores = |l: &Launch| l.args.last() == Some(&Arg::count(0));
    assert!(half.iter().all(scores), "a launch that picks");
    assert_eq!(half.len(), whole.iter().filter(|l| scores(l)).count());
    [whole.len(), half.len()]
}

fn halved(s: &Spec, d: &Data, settings: &Settings) -> [f64; 3] {
    let mut inputs: Vec<Tensor> = Vec::new();
    let mut arms: Vec<Box<dyn Run>> = Vec::new();
    for plan in ["probe=0", ""].map(|knobs| s.plan(knobs)) {
        arms.push(ready(s, d, plan, settings).0);
    }
    let (run, given) = ready(s, d, scoring(s.plan("probe=0")), settings);
    arms.push(run);
    inputs.extend(given);
    let us = turns(&mut arms, &inputs, &["dsa_pick"]);
    std::array::from_fn(|i| us[i])
}

/// Prints what scoring takes of the whole pick.
pub fn card_halves(settings: &Settings) {
    let clock = Instant::now();
    head("dsa_pick", &ROWS);
    for [live, width] in SHORT.into_iter().chain(LONG) {
        let mut us = [[f64::NAN; ROWS.len()]; 3];
        for (at, rows) in ROWS.into_iter().enumerate() {
            // Sixteen users would hold too many keys here.
            let crowded = rows == 16 && width > 131_072;
            if crowded || clock.elapsed() > LIMIT {
                continue;
            }
            let s = spec(rows, width);
            let seen = halved(&s, &some(&s, live), settings);
            us.iter_mut().zip(seen).for_each(|(us, seen)| us[at] = seen);
        }
        for (name, us) in ["probe=0", "as served", "scoring alone"].iter().zip(&us) {
            line(&format!("{live} keys, {name}"), us);
        }
    }
    println!("finished after {:?}", clock.elapsed());
}
