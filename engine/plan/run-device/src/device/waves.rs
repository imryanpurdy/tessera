//! Regroups independent steps so concurrent launches overlap more.

use std::ops::Range;
use tessera_lower::{Arg, Plan, Slot, Step};
use tessera_steps::hazard::{Waves, overlaps};

/// Bytes of weights each step reads, or zero below `least`.
pub(super) fn loads(plan: &Plan, steps: &[&Step], least: usize) -> Vec<usize> {
    let mut weights: Vec<Slot> = plan.weights.iter().map(|w| w.slot).collect();
    weights.sort_unstable_by_key(|w| (w.buffer, w.offset));
    let loaded = |read: &&Slot| {
        let key = (read.buffer, read.offset);
        let after = weights.partition_point(|w| (w.buffer, w.offset) <= key);
        after > 0 && overlaps(weights[after - 1], **read)
    };
    let bytes = |step: &&Step| step.reads.iter().filter(loaded).map(Slot::bytes).sum();
    let some = |&bytes: &usize| bytes >= least;
    let all = steps.iter().map(bytes);
    all.map(|b| Some(b).filter(some).unwrap_or(0)).collect()
}

/// Order of `steps` by wave, marking each wave's first step.
pub(super) fn regroup(
    waves: &Waves,
    (steps, weights): (&[&Step], &[usize]),
    held: &dyn Fn(usize) -> bool,
    joins: &[&str],
) -> (Vec<usize>, Vec<bool>) {
    let (mut order, mut cuts) = (Vec::with_capacity(steps.len()), Vec::new());
    let mut from = 0usize;
    for at in 0..=steps.len() {
        // Other steps stay on their side of these.
        if at < steps.len() && !alone(steps[at]) && !held(at) {
            continue;
        }
        // A joined step stays right behind the sum it reads.
        let sum = (from.checked_sub(1).map(|k| steps[k])).filter(|s| s.kernel.crosses());
        let joined = |k: &usize| {
            let reads = |sum: &Step| steps[*k].reads.iter().any(|&r| overlaps(r, sum.write));
            joins.contains(&steps[*k].kernel.name()) && sum.is_some_and(reads)
        };
        let lead = (from..at).find(joined).map(|k| k - from);
        let out = (&mut order, &mut cuts);
        span(waves, (steps, weights), from..at, lead, out);
        if at < steps.len() {
            order.push(at);
            cuts.push(true);
        }
        from = at + 1;
    }
    (order, cuts)
}

/// Places one free span, light steps beside heavy ones.
fn span(
    waves: &Waves,
    (steps, weights): (&[&Step], &[usize]),
    range: Range<usize>,
    lead: Option<usize>,
    (out, cuts): (&mut Vec<usize>, &mut Vec<bool>),
) {
    let (base, n) = (range.start, range.len());
    let before: Vec<Vec<usize>> = (0..n)
        .map(|i| {
            let clash = |&j: &usize| waves.clash(steps[base + j], steps[base + i]);
            (0..i).filter(clash).collect()
        })
        .collect();
    let mut first = vec![0usize; n];
    for i in 0..n {
        let after = before[i].iter().map(|&j| first[j] + 1);
        first[i] = after.max().unwrap_or(0);
    }
    let Some(depth) = first.iter().max().map(|m| m + 1) else {
        return;
    };
    let mut last = vec![depth - 1; n];
    for i in (0..n).rev() {
        for &j in &before[i] {
            last[j] = last[j].min(last[i] - 1);
        }
    }
    // The sum may run this one, so it goes first.
    let lead = lead.filter(|&i| first[i] == 0);
    if let Some(i) = lead {
        last[i] = 0;
    }
    let weight = |i: usize| weights[base + i];
    let mut heavy = vec![0usize; depth];
    for i in (0..n).filter(|&i| first[i] == last[i]) {
        heavy[first[i]] = heavy[first[i]].max(weight(i));
    }
    let mut place = first;
    for i in 0..n {
        let after = before[i].iter().map(|&j| place[j] + 1);
        let low = after.fold(place[i], usize::max);
        // The heaviest wave in reach, the earliest of equals.
        let best = (low..=last[i]).rev().max_by_key(|&w| heavy[w]);
        place[i] = best.unwrap_or(low);
        heavy[place[i]] = heavy[place[i]].max(weight(i));
    }
    // Light steps lead, so they overlap a heavy first launch.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| (place[i], lead != Some(i), weight(i), i));
    let mut wave = usize::MAX;
    for i in order {
        out.push(base + i);
        cuts.push(std::mem::replace(&mut wave, place[i]) != place[i]);
    }
}

/// Whether `step` must run alone, whatever its slots say.
fn alone(step: &Step) -> bool {
    step.kernel.crosses()
        || step.kernel.staged().is_some()
        || step.kernel.resident().is_some()
        // Hazards only see declared slots.
        || undeclared(step)
}

/// Whether `step` launches with a buffer it never declares.
fn undeclared(step: &Step) -> bool {
    let known: Vec<_> = (step.reads.iter().copied())
        .chain([step.write])
        .chain(step.also.iter().copied())
        .chain(step.table)
        .chain(step.index_table)
        .collect();
    let hidden = |arg: &Arg| match arg {
        // Host mirrors never name device memory a launch writes.
        Arg::Buffer(slot, _) => !known.iter().any(|&k| overlaps(k, *slot)),
        _ => false,
    };
    let launches = step.launches();
    launches.iter().flat_map(|l| &l.args).any(hidden)
}
