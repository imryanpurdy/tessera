use super::Runner;
use super::fuse_ar::{bind_args, direct_slot};
use crate::tiny_test::{TinyDevice, lock_ctx, make_plan, step_of};
use tessera_engine_settings::{Backend, Settings};
use tessera_gpukit::launch::Bound;
use tessera_lower::form::BF16_FORM;
use tessera_lower::kernels::AllReduce;
use tessera_lower::{
    Arg, ByBackend, Extent, Kernel, KernelRef, Knobs, Launch, Plan, Shape, Slot, Source, Step,
};
use tessera_mem::DType;
use tessera_run::{Error, Run, Sum, WideSum};

fn ptr(b: Bound<'_>) -> u64 {
    let Bound::Pointer(p) = b else {
        panic!("expected Pointer")
    };
    p
}

#[test]
fn direct_binds() {
    // Three-slot direct schedule avoids consecutive and wrap-around reuse.
    for count in [2usize, 3, 4, 5, 17, 278] {
        let sched: Vec<usize> = (0..count).map(|i| direct_slot(i, count)).collect();
        assert!(sched.windows(2).all(|w| w[0] != w[1]), "count {count}");
        assert_ne!(sched[count - 1], sched[0]);
        assert!(sched.iter().all(|&s| s < 3), "count {count}");
    }
    let other = Slot::floats(2, 64);
    let target = Slot {
        form: BF16_FORM,
        offset: 64,
        ..Slot::floats(1, 128)
    };
    let zero = Extent::Fixed(0);
    let args = [
        Arg::Buffer(other, zero),
        Arg::Buffer(target, Extent::Fixed(16)),
        Arg::Mx4Kn(other),
        Arg::Mx4Cs(other),
    ];
    let face = Some((target, 0x8000_0000));
    let scale = |s: Slot| (s.buffer as u64 + 1) * 0x1000;
    let base = |s: Slot| s.buffer as u64;
    let kn = |kind, s: Slot| match kind {
        tessera_steps::mx4_kn::Mx4Kind::Kn => (s.buffer as u64 + 1) * 0x9000,
        tessera_steps::mx4_kn::Mx4Kind::Cs => 0,
    };
    let bound = bind_args(&args, face, scale, base, kn).unwrap();
    let ptrs: Vec<u64> = bound.bound().map(ptr).collect();
    assert_eq!(ptrs, vec![0x3000, 0x8000_0000 + 32, 0x1_b000, 0]);
    assert!(bind_args(&[Arg::Mx4Kn(other)], None, scale, base, |_, _| 0).is_err());
}

/// A step of this name on this many groups.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Named(&'static str, usize);

impl Kernel for Named {
    fn name(&self) -> &'static str {
        self.0
    }
    fn source(&self) -> Source {
        Source::Fixed {
            entry: self.0,
            text: ByBackend::only(Backend::Cuda, "mock"),
        }
    }
    fn launches(&self, step: &Step) -> Vec<Launch> {
        let slots = step.reads.iter().chain([&step.write]).chain(&step.also);
        let mut args: Vec<Arg> = slots.map(|&s| Arg::at(s, 0)).collect();
        args.extend([1, 3, 8].map(Arg::count));
        args.extend([0.5f32, 0.25, 1e-5].map(|v| Arg::value(&v)));
        args.extend([1, 0xff].map(Arg::count));
        let shape = Shape::Line(self.1 * 256);
        vec![Launch { args, shape }]
    }
}

/// Notes each sum. Takes joined ones when it holds `true`.
struct Joins(&'static TinyDevice, bool);

impl Sum for Joins {
    fn sum(&mut self, _: u64, _: u64, _: usize, _: DType) -> Result<(), Error> {
        Ok(())
    }
    fn sum_bf16(&mut self, _: u64, _: u64, _: usize, _: DType) -> Result<bool, Error> {
        self.0.state().events.push("sum".into());
        Ok(true)
    }
    fn sum_wide(&mut self, a: WideSum) -> Result<bool, Error> {
        assert_eq!((a.rows, a.streams, a.width), (1, 3, 8));
        if self.1 {
            self.0.state().events.push(format!("joined {}", a.more));
        }
        Ok(self.1)
    }
}

/// A sum, a free step, then the sum's reader.
fn wide_plan(out: u32, more: usize, joins: &'static [&'static str]) -> Plan {
    let at = |b, len| Slot {
        form: BF16_FORM,
        ..Slot::floats(b, len)
    };
    let step = |k, n, reads, to| step_of(0, KernelRef::new(Named(k, n)), reads, to);
    let (len, wire, bf16) = (8 + more, DType::Bf16, true);
    let sum = KernelRef::new(AllReduce { len, wire, bf16 });
    let reads = vec![at(2, 24), at(1, 8), at(3, 3), at(3, 3), at(3, 3), at(4, 8)];
    let wide = step("intel_wide_write_read_norm", 5, reads, at(out, 8));
    let steps = vec![
        step("part", 1, vec![at(5, 8)], at(0, len)),
        step_of(0, sum, vec![at(0, len)], at(1, len)),
        step("free", 2, vec![at(5, 8)], at(6, 8)),
        Step {
            also: vec![at(8, 24)],
            ..wide
        },
    ];
    Plan {
        batch_rows: Some(1),
        joins,
        ..make_plan(vec![64; 9], steps)
    }
}

/// The sums and launches of a capture, without its barriers.
fn captured((out, more): (u32, usize), joins: &'static [&'static str], takes: bool) -> Vec<String> {
    let (_guard, ctx) = lock_ctx();
    let plan = wide_plan(out, more, joins);
    let mut r = Runner::<TinyDevice>::new(plan, &Settings::default()).unwrap();
    // The plan decides, not this chip's setting.
    r.knobs(&Knobs::default(), "0xe223");
    ctx.state().events.clear();
    let mut grid = Joins(ctx, takes);
    let graph = r.capture_steps((0, 0, 0), &(0..4), true, Some(&mut grid), false);
    assert!(graph.is_ok(), "the capture failed");
    let events = std::mem::take(&mut ctx.state().events);
    let kept = |e: &String| !e.starts_with("concurrent") && e != "barrier";
    events.into_iter().filter(kept).collect()
}

/// The plan decides whether a sum runs its reader.
#[test]
fn sums_run_steps() {
    let (on, off): (&[&str], &[&str]) = (&["intel_wide_write_read_norm"], &[]);
    let plain = ["launch 1", "sum", "launch 2", "launch 5"];
    let apart = ["launch 1", "sum", "launch 5", "launch 2"];
    for (more, joined) in [(0, "joined 0"), (4, "joined 4")] {
        let ran = ["launch 1", joined, "launch 2"];
        assert_eq!(captured((7, more), on, true), ran);
        assert_eq!(captured((7, more), off, true), plain);
        // Declined, or an output over the sum's input.
        assert_eq!(captured((7, more), on, false), apart);
        assert_eq!(captured((0, more), on, true), apart);
    }
}
