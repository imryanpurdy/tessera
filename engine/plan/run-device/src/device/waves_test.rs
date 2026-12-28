//! Regrouped steps must compute the plan order's results.

use super::waves::{loads, regroup};
use crate::tiny_test::{loaded, make_plan, step_of};
use tessera_engine_settings::Backend;
use tessera_lower::{Arg, ByBackend, Kernel, KernelRef, Launch, Plan, Shape, Slot, Source, Step};
use tessera_steps::hazard::{Waves, overlaps};

/// The steps a sum may run itself.
const JOINS: &[&str] = &["join"];

/// Crosses cards, joins sums, or launches an undeclared buffer.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Toy {
    crosses: bool,
    joins: bool,
    hidden: bool,
}

impl Kernel for Toy {
    fn name(&self) -> &'static str {
        if self.joins { JOINS[0] } else { "toy" }
    }
    fn source(&self) -> Source {
        Source::Fixed {
            entry: "toy",
            text: ByBackend::only(Backend::Cuda, "mock"),
        }
    }
    fn launches(&self, step: &Step) -> Vec<Launch> {
        let hidden = self.hidden.then_some(Slot::floats(1, 4));
        let slots = [step.write].into_iter().chain(hidden);
        vec![Launch {
            args: slots.map(|s| Arg::at(s, 0)).collect(),
            shape: Shape::Line(1),
        }]
    }
    fn crosses(&self) -> bool {
        self.crosses
    }
}

fn step(toy: Toy, reads: &[(usize, usize)], write: (usize, usize)) -> Step {
    let slot = |&(at, len): &(usize, usize)| Slot {
        offset: at * 4,
        ..Slot::floats(0, len)
    };
    let reads = reads.iter().map(slot).collect();
    step_of(0, KernelRef::new(toy), reads, slot(&write))
}

/// Steps by wave, as a capture of `plan` launches them.
fn waves_of(plan: &Plan, held: &[bool], joins: &[&str]) -> Vec<Vec<usize>> {
    let steps: Vec<&Step> = plan.steps.iter().collect();
    // Weights place steps where a test has some.
    let weights = match plan.weights.is_empty() {
        true => steps.iter().map(|s| s.bytes()).collect(),
        false => loads(plan, &steps, 64),
    };
    let mut waves = Waves::new(plan, true);
    let (order, cuts) = regroup(&waves, (&steps, &weights), &|i| held[i], joins);
    let moved: Vec<&Step> = order.iter().map(|&i| steps[i]).collect();
    waves.cut(cuts);
    let mut out: Vec<Vec<usize>> = Vec::new();
    for (at, &i) in order.iter().enumerate() {
        if waves.before(&moved, at, false) || out.is_empty() {
            out.push(Vec::new());
        }
        out.last_mut().expect("a wave").push(i);
    }
    out
}

/// Runs steps on integers. Every read and order matters.
fn run(steps: &[Step], order: impl IntoIterator<Item = usize>, kept: bool) -> Vec<u64> {
    let mut mem: Vec<u64> = (0..64).map(|i| i * 7 + 1).collect();
    let cells = |s: Slot| s.offset / 4..s.offset / 4 + s.len;
    for i in order {
        let s = &steps[i];
        let mut h = i as u64 + 1;
        for c in s.reads.iter().flat_map(|&r| cells(r)) {
            h = (h ^ mem[c]).wrapping_mul(0x0100_0000_01b3).rotate_left(17);
        }
        for c in cells(s.write) {
            h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(1);
            mem[c] = h;
        }
        // Reading kept state may also advance it.
        for c in s.reads.iter().flat_map(|&r| cells(r)).filter(|_| kept) {
            mem[c] = mem[c].rotate_left(9) ^ h;
        }
    }
    mem
}

/// A random plan, its held steps, whether it keeps state.
fn random(next: &mut dyn FnMut(usize) -> usize) -> (Plan, Vec<bool>, bool) {
    let steps: Vec<Step> = (0..4 + next(28))
        .map(|_| {
            let toy = Toy {
                crosses: next(8) == 0,
                joins: next(3) == 0,
                hidden: next(12) == 0,
            };
            let reads: Vec<_> = (0..1 + next(3)).map(|_| (next(60), 1 + next(4))).collect();
            step(toy, &reads, (next(60), 1 + next(4)))
        })
        .collect();
    let held = steps.iter().map(|_| next(10) == 0).collect();
    let kept = next(3) == 0;
    let mut plan = make_plan(vec![256; 2], steps);
    plan.kept = Vec::from_iter(kept.then_some((0, Slot::floats(0, 8))));
    (plan, held, kept)
}

/// How many sums a step reading them follows directly.
fn led(plan: &Plan, order: &[usize]) -> usize {
    let reads = |w: &&[usize]| {
        let (sum, next) = (&plan.steps[w[0]], &plan.steps[w[1]]);
        let hit = |&r: &Slot| overlaps(r, sum.write);
        sum.kernel.crosses() && next.kernel.name() == JOINS[0] && next.reads.iter().any(hit)
    };
    order.windows(2).filter(reads).count()
}

#[test]
fn regrouping_keeps_results() {
    let mut seed = 0x1234_5678_9abc_def1u64;
    let mut next = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as usize % n
    };
    let (mut merged, mut broke, mut lead) = (0, 0, [0; 2]);
    for _ in 0..400 {
        let (plan, held, kept) = random(&mut next);
        let (steps, n) = (&plan.steps, plan.steps.len());
        let found = waves_of(&plan, &held, JOINS);
        lead[0] += led(&plan, &waves_of(&plan, &held, &[]).concat());
        lead[1] += led(&plan, &found.concat());
        for (i, s) in steps.iter().enumerate() {
            let toy = s.kernel.crosses() || s.kernel.launches(s)[0].args.len() > 1;
            assert!(!(held[i] || toy) || found.contains(&vec![i]), "{i} shares");
        }
        let want = run(steps, 0..n, kept);
        assert_eq!(run(steps, found.concat(), kept), want);
        // Members of a wave may finish in any order.
        let turned = found.iter().flat_map(|w| w.iter().rev().copied());
        assert_eq!(run(steps, turned, kept), want);
        merged += n - found.len();
        broke += usize::from(run(steps, (0..n).rev(), kept) != want);
    }
    assert!(merged > 200 && broke > 300, "{merged} {broke}");
    assert!(lead[1] > lead[0] + lead[0] / 4, "{lead:?}");
}

/// Keys, their cache, router, route, reader, experts, two more.
fn layer() -> Plan {
    let slot = |buffer, offset, len| Slot {
        offset,
        ..Slot::floats(buffer, len)
    };
    let one = |at: usize| slot(0, at * 4, 1);
    let (weight, cache) = (|at, len| slot(1, at, len), slot(2, 0, 4096));
    let steps = [
        (vec![weight(0, 64)], one(0)),
        (vec![one(0)], cache),
        (vec![weight(256, 32)], one(1)),
        (vec![one(1), weight(384, 2)], one(2)),
        (vec![cache], one(3)),
        (vec![one(2), weight(512, 512)], one(4)),
        (vec![one(3)], one(5)),
        (vec![one(4), one(5)], one(6)),
    ];
    let toy = |(reads, to)| step_of(0, KernelRef::new(Toy::default()), reads, to);
    let mut plan = make_plan(vec![64, 4096, 16384], steps.map(toy).into());
    let all = [(0, 64), (256, 32), (384, 2), (512, 512)];
    plan.weights = all.map(|(at, len)| loaded(0, weight(at, len))).into();
    plan
}

/// Weights place its steps, or else whole slots do.
#[test]
fn weights_place_steps() {
    let mut plan = layer();
    let waves = |plan: &Plan| waves_of(plan, &[false; 8], &[]).join(&9);
    assert_eq!(waves(&plan), [2, 0, 9, 1, 3, 9, 4, 5, 9, 6, 9, 7]);
    plan.weights.clear();
    assert_eq!(waves(&plan), [0, 9, 2, 1, 9, 3, 4, 9, 6, 5, 9, 7]);
}
