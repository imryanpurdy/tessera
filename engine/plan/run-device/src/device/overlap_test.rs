use super::Runner;
use super::overlap::{commits, overlaps};
use crate::tiny_test::{TinyDevice, loaded, lock_ctx, make_plan, step_of};
use std::ffi::OsStr;
use std::ops::Range;
use tessera_engine_settings::{Backend, Settings};
use tessera_lower::kernels::AllReduce;
use tessera_lower::{
    Arg, ByBackend, Kernel, KernelRef, Knobs, Launch, Load, Plan, Shape, Slot, Source, Step,
};
use tessera_mem::DType;
use tessera_run::{Error, Run, SplitSum, Sum};
use tessera_steps::hazard::COMM_LANE;

#[test]
fn few_rows_overlap() {
    let mut k = Knobs::default();
    let all = |k: &Knobs, chip: &str| [0, 1, 64, 65].map(|rows| overlaps(k, chip, rows, None));
    assert_eq!(all(&k, "0xe223"), [false, true, true, false]);
    assert_eq!(all(&k, "0xe20b"), [false; 4]);
    assert!(!overlaps(&k, "0xe223", 1, Some(OsStr::new("1"))));
    k.parse("intel_waves:on=0").unwrap();
    assert_eq!(all(&k, "0xe223"), [false; 4]);
}

#[test]
fn commits_overlap() {
    let mut k = Knobs::default();
    assert!(commits(&k, "0xe223", None));
    assert!(!commits(&k, "0xe20b", None));
    assert!(!commits(&k, "0xe223", Some(OsStr::new("1"))));
    k.parse("intel_waves:commits=0").unwrap();
    assert!(!commits(&k, "0xe223", None));
}

/// Launches its number of groups.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Numbered(usize);

impl Kernel for Numbered {
    fn name(&self) -> &'static str {
        "numbered"
    }
    fn source(&self) -> Source {
        Source::Fixed {
            entry: "numbered",
            text: ByBackend::only(Backend::Cuda, "mock"),
        }
    }
    fn launches(&self, step: &Step) -> Vec<Launch> {
        let slots = step.reads.iter().chain([&step.write]);
        vec![Launch {
            args: slots.map(|&s| Arg::at(s, 0)).collect(),
            shape: Shape::Line(self.0 * 256),
        }]
    }
    /// The fifth reads a weight of 4 MB.
    fn load(&self, _: usize) -> Option<Load> {
        let reads = vec![[16.0, BIG as f64][usize::from(self.0 == 5)]];
        Some(Load {
            reads,
            ..Load::default()
        })
    }
}

const BIG: usize = 4 << 20;

/// Notes each sum among the launches.
struct Noted(&'static TinyDevice);

impl Sum for Noted {
    fn sum(&mut self, _: u64, _: u64, _: usize, _: DType) -> Result<(), Error> {
        self.0.state().events.push("sum".into());
        Ok(())
    }
    fn supports_split_sum(&self, _: usize, _: DType, _: bool) -> bool {
        true
    }
    fn sum_send(&mut self, _: SplitSum) -> Result<bool, Error> {
        self.0.state().events.push("sum_send".into());
        Ok(true)
    }
    fn sum_wait(&mut self, _: SplitSum) -> Result<bool, Error> {
        self.0.state().events.push("sum_wait".into());
        Ok(true)
    }
}

/// A sum on `lane`. Steps 2 and 4 are free.
fn plan(lane: u8) -> Plan {
    let slot = |b| Slot::floats(b, 4);
    let step = |n, from: &[u32], to| {
        let reads = from.iter().map(|&b| slot(b)).collect();
        step_of(0, KernelRef::new(Numbered(n)), reads, slot(to))
    };
    let (len, wire, bf16) = (4, DType::F32, false);
    let sum = KernelRef::new(AllReduce { len, wire, bf16 });
    let steps = vec![
        step(1, &[0], 1),
        step_of(lane, sum, vec![slot(1)], slot(2)),
        step(2, &[0], 3),
        step(3, &[3], 4),
        step(4, &[0], 5),
        step(5, &[2, 4, 5], 6),
    ];
    Plan {
        batch_rows: Some(4),
        ..make_plan(vec![16; 7], steps)
    }
}

/// Events of a capture of all of `plan`.
fn recorded(plan: Plan, knobs: &str, chip: &str) -> Vec<String> {
    recorded_in(0..6, plan, knobs, chip)
}

/// Events of a capture of `steps` under `knobs` on `chip`.
fn recorded_in(steps: Range<usize>, plan: Plan, knobs: &str, chip: &str) -> Vec<String> {
    let (_guard, ctx) = lock_ctx();
    let mut r = Runner::<TinyDevice>::new(plan, &Settings::default()).unwrap();
    let mut k = Knobs::default();
    let each = knobs.split_whitespace();
    each.for_each(|knob| k.parse(knob).unwrap());
    r.knobs(&k, chip);
    ctx.state().events.clear();
    let mut grid = Noted(ctx);
    let graph = r.capture_steps((0, 0, 0), &steps, true, Some(&mut grid), false);
    assert!(graph.is_ok(), "the capture failed");
    assert!(!ctx.state().relaxed, "later captures would overlap");
    std::mem::take(&mut ctx.state().events)
}

/// The list of `plan`, its sum whole or split.
fn waves(split: bool) -> Vec<&'static str> {
    let grid = |e| ["concurrent false", e, "concurrent true", "barrier"];
    let mut list = vec!["concurrent true", "launch 1", "barrier"];
    list.extend(grid(if split { "sum_send" } else { "sum" }));
    list.extend(["launch 2", "launch 4", "barrier", "launch 3", "barrier"]);
    if split {
        list.extend(grid("sum_wait"));
    }
    // A step after a wait closes its own wave.
    list.extend(["launch 5", "barrier", "barrier"]);
    list.truncate(list.len() - usize::from(!split));
    list.push("concurrent false");
    list
}

#[test]
fn captures_order_waves() {
    let off = "intel_waves:on=0";
    assert_eq!(recorded(plan(0), "", "0xe223"), waves(false));
    assert_eq!(recorded(plan(0), off, "0xe223"), ["sum"]);
    assert_eq!(recorded(plan(0), "", "0xe20b"), ["sum"]);
    // Free steps fall between the send and the wait.
    let split = || plan(COMM_LANE);
    assert_eq!(recorded(split(), "", "0xe223"), waves(true));
    assert_eq!(recorded(split(), off, "0xe223"), ["sum_send", "sum_wait"]);
}

/// Overlapped captures keep an exchange whole if another follows.
#[test]
fn followed_exchanges_stay_whole() {
    let sums = |knobs| {
        let mut plan = plan(COMM_LANE);
        let last = plan.steps[1].kernel.clone();
        let [from, to] = [5, 6].map(|b| Slot::floats(b, 4));
        plan.steps[5] = step_of(COMM_LANE, last, vec![from], to);
        let mut events = recorded(plan, knobs, "0xe223");
        events.retain(|e| e.starts_with("sum"));
        events
    };
    assert_eq!(sums(""), ["sum"; 2]);
    assert_eq!(sums("intel_waves:on=0"), ["sum_send", "sum_wait", "sum"]);
}

/// Weights are read behind a wave, or before a sum.
#[test]
fn waves_read_early() {
    let at_rows = |rows: u64, knobs: &str, chip: &str| {
        let mut plan = plan(0);
        plan.batch_rows = Some(rows);
        let weight = Slot::floats(plan.buffers.len() as u32, BIG / 4);
        plan.buffers.push(BIG);
        plan.weights.push(loaded(0, weight));
        plan.steps[5].reads.push(weight);
        recorded(plan, knobs, chip)
    };
    let run = |knobs: &str| at_rows(4, knobs, "0xe223");
    let mut list = waves(false);
    // One sum is too few, as in drafts' steps.
    assert_eq!(run(""), list);
    // The first wave is one group, so it ends soon.
    let on = "intel_prefetch:sums=1";
    assert_eq!(run(&format!("{on} intel_prefetch:on=0")), list);
    let wide = |rows| at_rows(rows, on, "0xe223");
    assert_eq!(wide(25), list);
    list.insert(3, "launch 256");
    assert_eq!([1, 4, 24].map(wide), [(); 3].map(|()| list.clone()));
    list.insert(2, "launch 256");
    assert_eq!(run(&format!("{on} intel_prefetch:groups=1")), list);
    // Other backends cannot build its text.
    let [off, on] = [0, 1].map(|n| {
        let knobs = format!("intel_waves:on=1 {on} intel_prefetch:on={n}");
        at_rows(4, &knobs, "sm_120")
    });
    assert!(on == off && off.len() > 1, "{on:?}");
}

/// A step, then its commit on spread lanes.
fn committed(rows: u64) -> Plan {
    let slot = |b| Slot::floats(b, 4);
    let store = |n: usize| {
        let kernel = KernelRef::new(Numbered(n));
        step_of(n as u8 % 4, kernel, vec![slot(0)], slot(n as u32))
    };
    Plan {
        batch_rows: Some(rows),
        commits: 3,
        ..make_plan(vec![16; 5], (1..=4).map(store).collect())
    }
}

#[test]
fn commits_share_wave() {
    let run = |rows, knobs| {
        let plan = committed(rows);
        let steps = plan.commit();
        recorded_in(steps, plan, knobs, "0xe223")
    };
    let mut joined = vec!["concurrent true"];
    joined.extend(["launch 2", "launch 3", "launch 4", "barrier"]);
    joined.push("concurrent false");
    assert_eq!(run(4, ""), joined);
    assert_eq!(run(65, ""), joined);
    let apart = run(4, "intel_waves:commits=0");
    assert_eq!(apart.iter().filter(|e| *e == "barrier").count(), 3);
    assert!(run(65, "intel_waves:commits=0").is_empty());
}
