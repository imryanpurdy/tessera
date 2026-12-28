//! Commits in one wave, against step by step.

use super::blame::{Gap, state_gaps};
use super::cases::{
    Case, Verdict, drafts, pieces, play, prompt, prompts, put, rows, states, streams,
};
use super::model::{SLOTS, Spec};
use super::ranks::{Launch, Nano};
use std::time::Instant;

/// Knobs of both ways.
const WAYS: [&str; 2] = ["intel_waves:commits=1", "intel_waves:commits=0"];
/// Commits to time each way.
const TIMES: usize = 50;

/// Checks of one and of all users, then their commits.
pub fn cases(spec: &Spec) -> Vec<Case> {
    let p = prompt(spec);
    let mut out: Vec<Case> = [4, 1]
        .map(|kept| Case {
            name: format!("k. commit of 4 rows, {kept} kept, one user"),
            setup: pieces(&rows(spec, 0, 0, p), 64),
            launches: vec![drafts(spec, 0, p, [4, kept])],
        })
        .into();
    let (setup, ends) = prompts(spec, SLOTS as u32);
    let next = |(slot, &end): (usize, &u32)| rows(spec, slot as u32, end, end + 4);
    let all = ends.iter().enumerate().flat_map(next).collect();
    out.push(Case {
        name: format!("b. {SLOTS} users, commit of {} rows", 4 * SLOTS),
        setup,
        launches: vec![Launch::all(all, true)],
    });
    out
}

/// Commits `case` both ways and compares the kept bytes.
pub fn check(nano: &mut Nano, case: &Case) -> Verdict {
    let clock = Instant::now();
    let slots = streams(&case.launches);
    nano.clear(&slots);
    play(nano, &case.setup);
    let start = states(nano, &slots);
    let [one, other] = WAYS.map(|way| {
        nano.tune(Some(way));
        put(nano, &start);
        play(nano, &case.launches);
        let end = states(nano, &slots);
        (end, nano.commit_time(TIMES))
    });
    nano.tune(None);
    println!(
        "NANO | {}: {:.0} us in one wave, {:.0} us one by one",
        case.name, one.1, other.1
    );
    let gap = |(a, b): (&(u32, _), &(u32, _))| state_gaps(&a.1, &b.1).len();
    Verdict {
        name: case.name.clone(),
        hidden: Gap::default(),
        logits: Gap::default(),
        kept: one.0.iter().zip(&other.0).map(gap).sum(),
        culprit: None,
        switch: None,
        seconds: clock.elapsed().as_secs_f64(),
    }
}
