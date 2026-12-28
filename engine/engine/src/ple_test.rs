use crate::testing::{float_weights, host_settings, row, wrap_runner};
use crate::{Allowed, Engine, Recipe, Row, Steps};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering::Relaxed},
};
use tessera_lower::{Plan, Precision, Slot};
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
use tessera_run::{Base, Error, Run};
use tessera_trace::Norm;

struct WriteSpy {
    inner: Box<dyn Run>,
    bytes: Arc<AtomicUsize>,
}

impl Run for WriteSpy {
    fn base(&self) -> &Base {
        self.inner.base()
    }
    fn base_mut(&mut self) -> &mut Base {
        self.inner.base_mut()
    }
    fn replan(&mut self, plan: &Plan) -> Result<(), Error> {
        self.inner.replan(plan)
    }
    fn replan_shared(&mut self, plan: Arc<Plan>) -> Result<(), Error> {
        self.inner.replan_shared(plan)
    }
    fn submit(&mut self, steps: std::ops::Range<usize>) -> Result<(), Error> {
        self.inner.submit(steps)
    }
    fn repeat(&mut self, step: usize, times: usize) -> Result<f64, Error> {
        self.inner.repeat(step, times)
    }
    fn device(&self) -> String {
        self.inner.device()
    }
    fn platform(&self) -> tessera_gpukit::Platform {
        self.inner.platform()
    }
    fn precision(&self) -> Precision {
        self.inner.precision()
    }
    fn write(&mut self, slot: Slot, src: tessera_mem::View) -> Result<(), Error> {
        self.bytes.fetch_add(slot.bytes(), Relaxed);
        self.inner.write(slot, src)
    }
    fn write_at(&mut self, slot: Slot, off: usize, bytes: &[u8]) -> Result<(), Error> {
        self.bytes.fetch_add(bytes.len(), Relaxed);
        self.inner.write_at(slot, off, bytes)
    }
}

/// The engine, and its uploaded bytes so far.
fn open_masked(
    g: &tessera_graph::Graph,
    w: &[tessera_lower::Weight],
    arch: &str,
    skip: bool,
) -> (Engine, Arc<AtomicUsize>) {
    let mut recipe = Recipe::default();
    let skip = u64::from(skip);
    recipe.shape.set("allow_feed:skip_ones", skip).unwrap();
    let mut eng = Engine::open(g.clone(), 64, &recipe, &host_settings()).unwrap();
    eng.load(w).unwrap();
    eng.device.platform.arch = arch.into();
    let sent = Arc::<AtomicUsize>::default();
    let bytes = sent.clone();
    wrap_runner(&mut eng, |inner| Box::new(WriteSpy { inner, bytes }));
    (eng, sent)
}

#[test]
fn allow_ones_skip() {
    let mut cfg = Config::toy(64, 64);
    (cfg.stack.steps, cfg.stack.vocab) = (Steps::Masked, 64);
    let g = stepper::<Norm, Swiglu>(&cfg);
    let w = float_weights(&g, 53);
    let (mut base, b_base) = open_masked(&g, &w, "0xe223", false);
    let (mut non_xe, b_non) = open_masked(&g, &w, "sm_90", true);
    let (mut fast, b_fast) = open_masked(&g, &w, "0xe223", true);
    assert!(!base.allow_skip_on() && !non_xe.allow_skip_on() && fast.allow_skip_on());

    let allow_port = fast.graph.entries[fast.full]
        .inputs
        .iter()
        .position(|p| p.role == tessera_graph::Role::Allowed)
        .unwrap();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    // Bit-exact logits across 1, 16, 24, 32, 48, 64 rows.
    for &n in &[1usize, 16, 24, 32, 48, 64] {
        let rows: Vec<Row> = (0..n)
            .map(|i| row(i as u32, ((i * 7 + 3) % 64) as u32, 0))
            .collect();
        let (bl, nl, fl) = (
            base.last_logits(&rows).unwrap().0,
            non_xe.last_logits(&rows).unwrap().0,
            fast.last_logits(&rows).unwrap().0,
        );
        assert_eq!(bits(&fl), bits(&bl), "n={n} xe2 parity");
        assert_eq!(bits(&nl), bits(&bl), "n={n} non-xe2 parity");
    }
    // Step 1 fills ones and step 2 skips Role::Allowed.
    let (r2a, r2b) = ([row(0, 3, 1), row(1, 9, 1)], [row(0, 4, 2), row(1, 8, 2)]);
    let (r2c, r2d) = ([row(0, 6, 3), row(1, 5, 3)], [row(0, 2, 4), row(1, 7, 4)]);
    let r1 = [row(0, 5, 5)];
    let (r2e, r2f) = ([row(0, 1, 6), row(1, 2, 6)], [row(0, 3, 7), row(1, 4, 7)]);
    for b in [&b_base, &b_non, &b_fast] {
        b.store(0, Relaxed);
    }
    let (b1, n1, f1) = (
        base.last_logits(&r2a).unwrap().0,
        non_xe.last_logits(&r2a).unwrap().0,
        fast.last_logits(&r2a).unwrap().0,
    );
    assert!(bits(&f1) == bits(&b1) && bits(&n1) == bits(&b1));
    let allow_bytes = fast.runner.plan().inputs[allow_port].bytes();
    let (s1_base, s1_non, s1_fast) = (
        b_base.swap(0, Relaxed),
        b_non.swap(0, Relaxed),
        b_fast.swap(0, Relaxed),
    );
    let (b2, n2, f2) = (
        base.last_logits(&r2b).unwrap().0,
        non_xe.last_logits(&r2b).unwrap().0,
        fast.last_logits(&r2b).unwrap().0,
    );
    assert!(bits(&f2) == bits(&b2) && bits(&n2) == bits(&b2));
    assert_eq!(b_base.swap(0, Relaxed), s1_base);
    assert_eq!(b_non.swap(0, Relaxed), s1_non);
    assert_eq!(b_fast.swap(0, Relaxed) + allow_bytes, s1_fast);
    // Guided mask invalidates cache so next step refills ones.
    let guided = [
        Allowed::Bits(vec![1 << 7, 0]),
        Allowed::Bits(vec![0, 1 << 3]),
    ];
    assert_eq!(fast.last_guided(&r2c, &guided).unwrap(), vec![7, 35]);
    assert_eq!(base.last_guided(&r2c, &guided).unwrap(), vec![7, 35]);
    b_fast.store(0, Relaxed);
    assert_eq!(
        bits(&fast.last_logits(&r2d).unwrap().0),
        bits(&base.last_logits(&r2d).unwrap().0)
    );
    assert_eq!(b_fast.swap(0, Relaxed), s1_fast);
    // Plan switch and load_weight both invalidate the cached target.
    assert_eq!(
        bits(&fast.last_logits(&r1).unwrap().0),
        bits(&base.last_logits(&r1).unwrap().0)
    );
    b_fast.store(0, Relaxed);
    assert_eq!(
        bits(&fast.last_logits(&r2e).unwrap().0),
        bits(&base.last_logits(&r2e).unwrap().0)
    );
    assert_eq!(b_fast.swap(0, Relaxed), s1_fast);
    fast.load_weight(0, &w[0]).unwrap();
    b_fast.store(0, Relaxed);
    assert_eq!(
        bits(&fast.last_logits(&r2f).unwrap().0),
        bits(&base.last_logits(&r2f).unwrap().0)
    );
    assert_eq!(b_fast.swap(0, Relaxed), s1_fast);
}

/// The answers of changing sizes, some with real masks.
fn masked_steps(eng: &mut Engine) -> Vec<Vec<u32>> {
    let mut at = 0;
    let mut step = |rows: usize, guided: bool| {
        at += 1;
        let rows: Vec<Row> = (0..rows as u32)
            .map(|i| row(i, (i * 7 + at) % 64, at - 1))
            .collect();
        if !guided {
            let logits = eng.last_logits(&rows).unwrap().0;
            return logits.iter().map(|x| x.to_bits()).collect();
        }
        // Each row may only pick one token, most differ.
        let allowed: Vec<_> = (0..rows.len())
            .map(|i| match i % 3 {
                0 => Allowed::Bits(vec![1 << (i + 7), 0]),
                1 => Allowed::Bits(vec![0, 1 << (i + 3)]),
                _ => Allowed::Any,
            })
            .collect();
        eng.last_guided(&rows, &allowed).unwrap()
    };
    // Real masks lie where the next sizes put their ones.
    let sizes = [(8, true), (2, false), (4, true), (4, false), (4, false)];
    let more = [(1, true), (8, false), (3, false), (3, true), (8, true)];
    let steps = sizes.iter().chain(&more).chain(&sizes);
    steps.map(|&(rows, guided)| step(rows, guided)).collect()
}

/// New ones replace old masks. Real masks still win.
#[test]
fn ones_follow_masks() {
    let mut cfg = Config::toy(64, 64);
    (cfg.stack.steps, cfg.stack.vocab) = (Steps::Masked, 64);
    let g = stepper::<Norm, Swiglu>(&cfg);
    let w = float_weights(&g, 53);
    let run = |arch, skip| {
        let (mut eng, bytes) = open_masked(&g, &w, arch, skip);
        let answers = masked_steps(&mut eng);
        (answers, bytes.load(Relaxed))
    };
    let plain = run("0xe223", false);
    let sent = run("0xe223", true);
    assert_eq!(sent.0, plain.0);
    assert!(sent.1 < plain.1);
    // Other chips send all masks.
    assert_eq!(run("sm_90", true), plain);
}
