//! Row equality and launch times on a card.

use std::time::{Duration, Instant};

use tessera_graph::DimName::{Ffn, Hidden, Rows};
use tessera_graph::{Dim, DimName, Graph, Role};
use tessera_intel_linear::testutil::{check_ze_limits, intel_gpu};
use tessera_lower::form::named;
use tessera_lower::{Backend, Compute, Device, Pins, Plan, Source, lower};
use tessera_mem::Tensor;
use tessera_run_device::{Run, open};
use tessera_testkit::graphs::{floats, with_bf16_x};
use tessera_trace::{EntryKind, Linear, Model, Weights, declare};

use super::card_joins::owned;
use super::host::{Case, Cell, cells};
use super::{NEAR, b70, chip_tile, have_tool};
use crate::tile::Tile;

/// Every timed matrix, outputs by inputs.
const MATRICES: [(&str, [usize; 2]); 12] = [
    ("mxfp8", [2304, 3072]),
    ("mxfp8", [3072, 3072]),
    ("mxfp8", [1152, 3072]),
    ("mxfp8", [1024, 3072]),
    ("mxfp8", [768, 3072]),
    ("mxfp8", [3072, 1024]),
    ("mxfp8", [3072, 384]),
    ("mxfp8", [3072, 192]),
    ("bf16", [512, 3072]),
    ("mxfp8", [65_536, 3072]),
    ("mxfp8", [32_768, 3072]),
    ("int4_g32", [65_536, 3072]),
];
/// Launches that cover the same sixteen rows.
const CUTS: [&[usize]; 7] = [
    &[8; 2],
    &[5, 5, 5, 1],
    &[4; 4],
    &[3, 3, 3, 3, 3, 1],
    &[2; 8],
    &[1; 16],
    &[9, 7],
];
const TIMED: [usize; 8] = [1, 2, 3, 4, 5, 8, 12, 16];
/// Matrices whose geometry is timed too.
const TUNED: [[usize; 2]; 8] = [
    [2304, 3072],
    [3072, 3072],
    [1152, 3072],
    [1024, 3072],
    [768, 3072],
    [3072, 1024],
    [3072, 384],
    [65_536, 3072],
];
const TUNED_ROWS: [usize; 3] = [1, 4, 16];
/// Ways to read and unpack a head's weights.
const HEADS: [(&str, &[&str]); 3] = [
    ("own text", &[]),
    (
        "shared, step by step",
        &["intel_xrows:short=0", "intel_xrows:one_max_n=65536"],
    ),
    ("shared", &["intel_xrows:one_max_n=65536"]),
];
pub(super) const OFF: &str = "intel_xrows:on=0";
/// Floats read before each timed launch, past every cache.
pub(super) const COLD: [usize; 2] = [16_384, 2048];
const COLD_ROWS: DimName = DimName::named("ColdRows");
const COLD_WIDTH: DimName = DimName::named("ColdWidth");
/// Launches fill this time first, to raise the clock.
pub(super) const WARM: Duration = Duration::from_millis(40);
pub(super) const SAMPLES: usize = 15;
/// Latest start of a timing.
const BUDGET: Duration = Duration::from_secs(90);
/// Rows of weights drawn before they repeat.
const DRAWN: usize = 257;

#[derive(Weights)]
struct Layer {
    #[shape(Hidden, Ffn)]
    w: Linear,
}

pub(super) struct Seed(pub(super) u32);

impl Seed {
    pub(super) fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    /// A float of any mantissa, its exponent from `low`.
    fn float(&mut self, low: u32, span: u32) -> u32 {
        (self.next() & 0x807F_FFFF) | ((low + self.next() % span) << 23)
    }

    /// One block of 32 weights as stored.
    fn block(&mut self, form: &str, to: &mut Vec<u8>) {
        match form {
            "mxfp8" => {
                to.push(121 + (self.next() % 5) as u8);
                for _ in 0..32 {
                    let code = (self.next() >> 11) as u8;
                    // A NaN code becomes the largest value.
                    to.push(if code & 0x7F == 0x7F { code ^ 1 } else { code });
                }
            }
            "int4_g32" => {
                let scale = 0x2C00 | (self.next() >> 8 & 0x3FF) as u16;
                to.extend(scale.to_le_bytes());
                to.extend((0..16).map(|_| (self.next() >> 11) as u8));
            }
            _ => {
                for _ in 0..32 {
                    to.extend(((self.float(110, 14) >> 16) as u16).to_le_bytes());
                }
            }
        }
    }
}

/// Stored weights, repeating their first `DRAWN` rows.
pub(super) fn weights(form: &str, [n, k]: [usize; 2]) -> Vec<u8> {
    let (mut seed, mut drawn) = (Seed(0x14A7_BEEF), Vec::new());
    let rows = n.min(DRAWN);
    for _ in 0..rows * k / 32 {
        seed.block(form, &mut drawn);
    }
    let bytes = drawn.len() / rows * n;
    let mut all = drawn.repeat(n.div_ceil(rows));
    all.truncate(bytes);
    all
}

/// The middle of some timings.
pub(super) fn median(mut took: Vec<f64>) -> f64 {
    took.sort_by(f64::total_cmp);
    took.get(took.len() / 2).copied().unwrap_or(f64::NAN)
}

/// Sixteen input rows, as bf16 or f32 bytes.
pub(super) fn inputs(k: usize, bf16: bool) -> Vec<u8> {
    let (mut seed, mut out) = (Seed(0x5EED_2901), Vec::new());
    for _ in 0..16 * k {
        let bits = seed.float(112, 18).to_le_bytes();
        out.extend_from_slice(if bf16 { &bits[2..] } else { &bits });
    }
    out
}

/// A long read, then the matmul with cold caches.
fn graph([n, k]: [usize; 2], bf16: bool) -> Graph {
    let fixed = [
        (Hidden, k),
        (Ffn, n),
        (COLD_ROWS, COLD[0]),
        (COLD_WIDTH, COLD[1]),
    ];
    let mut dims = vec![Dim::bounded(Rows, 16)];
    dims.extend(fixed.map(|(name, size)| Dim::fixed(name, size as u64)));
    let m = Model::new(dims);
    let layer: Layer = declare(&m);
    let ports = [floats([Rows, Hidden]), floats([COLD_ROWS, COLD_WIDTH])];
    let [x, cold] = m.entry(EntryKind::Forward, ports);
    let read = cold.mean(1);
    let product = x.matmul(&layer.w);
    let g = m.finish([(Role::Taps, &read), (Role::Logits, &product)]);
    if bf16 { with_bf16_x(g) } else { g }
}

/// One matrix and the device for its plans.
struct Job {
    dev: Device,
    graph: Graph,
    form: &'static str,
    shape: [usize; 2],
    bf16: bool,
}

impl Job {
    fn new(dev: &Device, (form, shape): (&'static str, [usize; 2]), bf16: bool) -> Self {
        let mut pins = Pins::all(named(form).expect("form"));
        if bf16 {
            let half = named("bf16").expect("bf16");
            pins = pins.activations(half).outputs(half);
        }
        Self {
            dev: dev.clone().pinned(pins),
            graph: graph(shape, bf16),
            form,
            shape,
            bf16,
        }
    }

    fn name(&self) -> String {
        let ([n, k], xy) = (self.shape, if self.bf16 { "bf16" } else { "f32" });
        format!("{} {n}x{k} {xy}", self.form)
    }

    /// The model runs heads in f32, the others in bf16.
    fn timed(&self) -> bool {
        self.bf16 || self.shape[0] >= 32_768
    }

    /// The read, then `intel_xrows` or what `specs` leave.
    fn plan(&self, m: usize, specs: &[String]) -> Plan {
        let mut dev = self.dev.clone();
        for spec in specs {
            dev.knobs.parse(spec).expect("a knob");
        }
        let plan = lower(&self.graph, 0, &[(Rows, m as u64)], &dev).expect("lower");
        let rules: Vec<_> = plan.steps.iter().map(|s| s.rule).collect();
        let off = specs.iter().any(|s| s == OFF);
        let want = if off { "intel_gemv" } else { "intel_xrows" };
        assert_eq!(rules, ["mean", want], "{} m={m}", self.name());
        plan
    }
}

/// The host program's view of the first three tiles.
fn emulate((form, [n, k]): (&'static str, [usize; 2]), bf16: bool) -> Vec<Cell> {
    let tile = chip_tile(form, [n, k], [bf16; 2], &[]);
    let case = Case {
        tile,
        n: n.min(3 * tile.rows),
        k,
        mode: 0,
        scale: NEAR,
        front: false,
    };
    let w = weights(form, [case.n, k]);
    cells(&case, &[&w, &inputs(k, bf16)]).expect("the host program")
}

/// Knobs for one geometry, whatever the matrix.
pub(super) fn geometry([rows, spread]: [usize; 2]) -> Vec<String> {
    let set = |name: &str, value| format!("intel_xrows:{name}={value}");
    vec![
        set("tile_wide", rows),
        set("tile_mid", rows),
        set("tile_thin", rows),
        set("spread", spread),
        set("one", 0),
    ]
}

/// Distinct tiles, the default first, with their knobs.
fn variants(shape: [usize; 2]) -> Vec<(Tile, Vec<String>)> {
    let base = chip_tile("mxfp8", shape, [true; 2], &[]);
    let grid = [[8, 1], [16, 1], [8, 0], [16, 0]];
    let mut specs: Vec<_> = grid.into_iter().map(geometry).collect();
    // The same threads over other strip counts.
    for strips in [4, 8, 16] {
        let mut knobs = geometry([base.rows, 1]);
        knobs.extend(
            ["strip_steps=1".into(), format!("strips={strips}")]
                .map(|s: String| format!("intel_xrows:{s}")),
        );
        specs.push(knobs);
    }
    let mut found = vec![(base, Vec::new())];
    for specs in specs {
        let read: Vec<_> = specs.iter().map(String::as_str).collect();
        let tile = chip_tile("mxfp8", shape, [true; 2], &read);
        if found.iter().all(|(t, _)| *t != tile) {
            found.push((tile, specs));
        }
    }
    found
}

/// A job whose weights and inputs sit on the card.
struct Bench {
    job: Job,
    x: Vec<u8>,
    runner: Box<dyn Run>,
}

impl Bench {
    /// A runner with `job`'s weights and first kernels.
    fn open(job: Job, open: &dyn Fn(Plan) -> Box<dyn Run>) -> Self {
        let mut runner = open(job.plan(16, &[]));
        let w = weights(job.form, job.shape);
        runner.load_packed(0, &w).expect("weights");
        let x = inputs(job.shape[1], job.bf16);
        // The runner opened with the one `intel_xrows` text.
        let sizes = if job.timed() { &TIMED[..] } else { &TIMED[..1] };
        let mut bench = Self { job, x, runner };
        bench.build(sizes, &[vec![OFF.to_string()]]);
        bench
    }

    /// One line of times, both kernels.
    fn times(&mut self) {
        let name = self.job.name();
        let sides = [vec![OFF.to_string()], Vec::new()];
        let both = |m| sides.each_ref().map(|specs| self.micros(m, specs));
        let line = TIMED.map(both).map(|[a, b]| format!("{a:6.1} /{b:6.1}"));
        println!("time  {name:<27} {}", line.join("  "));
    }

    /// Other geometries of the same matmul, a line each.
    fn sweep(&mut self) {
        let name = self.job.name();
        let tiles = variants(self.job.shape);
        let specs: Vec<_> = tiles.iter().map(|(_, specs)| specs.clone()).collect();
        self.build(&TUNED_ROWS, &specs);
        for (tile, specs) in &tiles {
            let took = TUNED_ROWS.map(|m| format!("{:6.1}", self.micros(m, specs)));
            let Tile { rows, team, .. } = tile;
            println!(
                "knob  {name:<27} tile {rows:>2} team {team:>2} strips {:>2} even {}: \
                 {} at rows {TUNED_ROWS:?}{}",
                tile.split,
                u8::from(tile.spread),
                took.join(" "),
                if specs.is_empty() { " (default)" } else { "" }
            );
        }
    }

    /// The matmul's outputs for 16 rows, cut into launches.
    fn outputs(&mut self, cut: &[usize], specs: &[String]) -> Vec<f32> {
        let (mut all, mut held) = (Vec::new(), None);
        for &m in cut {
            if held.as_ref().is_none_or(|(last, _)| *last != m) {
                let plan = self.job.plan(m, specs);
                self.runner.replan(&plan).expect("replan");
                held = Some((m, plan));
            }
            let (_, plan) = held.as_ref().expect("a plan");
            self.feed(plan, all.len() / self.job.shape[0]);
            self.runner.submit(1..2).expect("launch");
            let out = self.runner.read(plan.outputs[1].slot).expect("outputs");
            all.extend_from_slice(out.floats().expect("floats"));
        }
        all
    }

    /// Feeds the rows `plan` takes, from row `from` on.
    fn feed(&mut self, plan: &Plan, from: usize) {
        let (slot, k) = (plan.inputs[0], self.job.shape[1]);
        let (dtype, m) = (slot.form.dtype(), slot.len / k);
        let row = k * dtype.bytes();
        let bytes = &self.x[from * row..(from + m) * row];
        let x = Tensor::from_bytes(vec![m, k], dtype, bytes);
        let both = [x.view(), x.view()];
        self.runner.feed_skip(&both, &[false, true]).expect("feed");
    }

    /// Median microseconds between the card's stamps around a launch.
    fn micros(&mut self, m: usize, specs: &[String]) -> f64 {
        let plan = self.job.plan(m, specs);
        self.runner.replan(&plan).expect("replan");
        self.feed(&plan, 0);
        let name = plan.steps[1].kernel.name();
        self.runner.profiling(true);
        let (began, mut took) = (Instant::now(), Vec::new());
        while took.len() < SAMPLES {
            let warm = began.elapsed() >= WARM;
            self.runner.submit(0..2).expect("launch");
            let spent = self.runner.take_profile().expect("a profile").spent;
            let step = spent.iter().find(|(key, _)| key.starts_with(name));
            if warm {
                took.push(step.expect("the matmul's time").1.seconds * 1e6);
            }
        }
        self.runner.profiling(false);
        median(took)
    }

    /// Compiles what every launch size needs, side by side.
    fn build(&mut self, sizes: &[usize], specs: &[Vec<String>]) {
        let mut jobs = Vec::new();
        for spec in specs {
            for &m in sizes {
                let plan = self.job.plan(m, spec);
                self.runner.gather(&plan, &mut jobs);
            }
        }
        self.runner.build(jobs).expect("kernels");
    }

    /// Outputs that change with the launch size. Prints the rest.
    fn bits(&mut self, host: &[Cell]) -> usize {
        let whole = self.outputs(&[16], &[]);
        let mut moved = 0;
        for cut in CUTS {
            let got = self.outputs(cut, &[]);
            assert_eq!(got.len(), whole.len(), "{} {cut:?}", self.job.name());
            let bad = got
                .iter()
                .zip(&whole)
                .filter(|(a, b)| a.to_bits() != b.to_bits());
            let bad = bad.count();
            if bad > 0 {
                println!("MOVED {} in launches of {cut:?}: {bad}", self.job.name());
            }
            moved += bad;
        }
        let n = self.job.shape[0];
        let gemv = self.outputs(&[1], &[OFF.to_string()]);
        let gemv = Gap::between(&whole[..n], &gemv);
        let (gap, worst) = against_host(&whole, n, host);
        let (name, count) = (self.job.name(), whole.len());
        println!(
            "bits  {name:<27} {count:>7} outputs, {moved} moved | host program: {gap}; \
             {worst:.2} of the error bound | intel_gemv, 1 row: {gemv}"
        );
        // Equal bits alone would also pass for zeros.
        if worst > 1.0 || gemv.scaled > 0.01 {
            println!("CHECK {name}: the values are off, not only their last bits");
        }
        moved
    }
}

/// Differing values, and the largest gap two ways.
#[derive(Default)]
struct Gap {
    values: usize,
    differ: usize,
    /// Against the value itself.
    relative: f64,
    /// Against the largest value.
    scaled: f64,
}

impl Gap {
    fn between(got: &[f32], want: &[f32]) -> Self {
        let top = want.iter().fold(0.0, |t: f64, v| t.max(f64::from(v.abs())));
        let mut gap = Self {
            values: want.len(),
            ..Self::default()
        };
        for (a, b) in got.iter().zip(want) {
            let off = distance(*a, f64::from(*b));
            gap.differ += usize::from(a.to_bits() != b.to_bits());
            gap.scaled = gap.scaled.max(off / top);
            if off > 0.0 {
                gap.relative = gap.relative.max(off / f64::from(b.abs()));
            }
        }
        gap
    }
}

impl std::fmt::Display for Gap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} of {} differ, at most {:.1e} of the value, {:.1e} of the largest",
            self.differ, self.values, self.relative, self.scaled
        )
    }
}

/// How far apart two values are, NaN infinitely.
fn distance(a: f32, b: f64) -> f64 {
    let off = (f64::from(a) - b).abs();
    if off.is_nan() { f64::INFINITY } else { off }
}

/// The card beside the host program, then its exact error.
fn against_host(card: &[f32], n: usize, host: &[Cell]) -> (Gap, f64) {
    // The program writes 16 rows of each output in turn.
    let got: Vec<f32> = (0..host.len()).map(|i| card[i % 16 * n + i / 16]).collect();
    let want: Vec<f32> = host.iter().map(|c| c[0] as f32).collect();
    let off = |(v, c): (&f32, &Cell)| distance(*v, c[1]) / c[2];
    let worst = got.iter().zip(host).map(off).fold(0.0, f64::max);
    (Gap::between(&got, &want), worst)
}

/// Every matrix in bf16, the timed ones, then in f32.
fn jobs(dev: &Device) -> Vec<Job> {
    let all = |bf16| MATRICES.map(|matrix| Job::new(dev, matrix, bf16));
    [true, false].into_iter().flat_map(all).collect()
}

/// Each job's host result, computed side by side.
fn emulated(jobs: &[Job]) -> Vec<Vec<Cell>> {
    if !have_tool("clang") {
        return vec![Vec::new(); jobs.len()];
    }
    let cases: Vec<_> = jobs.iter().map(|j| ((j.form, j.shape), j.bf16)).collect();
    std::thread::scope(|s| {
        let start = |(matrix, bf16)| s.spawn(move || emulate(matrix, bf16));
        let runs: Vec<_> = cases.into_iter().map(start).collect();
        let done = runs.into_iter().map(|r| r.join().expect("host run"));
        done.collect()
    })
}

/// Plans, packed sizes, variants and host results without a card.
pub fn card_rehearsal() {
    let jobs = jobs(&b70());
    for (job, host) in jobs.iter().zip(emulated(&jobs)) {
        for m in TIMED.into_iter().chain([7, 9]) {
            job.plan(m, &[OFF.to_string()]);
            let plan = job.plan(m, &[]);
            let stored = plan.weights[0].slot.form.bytes(job.shape[0] * job.shape[1]);
            if m == 1 {
                let w = weights(job.form, job.shape);
                assert_eq!(w.len(), stored, "{}", job.name());
            }
        }
        let close = |c: &Cell| (c[0] - c[1]).abs() <= c[2];
        assert!(host.iter().all(close), "{} leaves its bound", job.name());
        println!("{}: {} host outputs in bound", job.name(), host.len());
    }
    let tiles = TUNED.into_iter().flat_map(variants);
    let texts: std::collections::BTreeSet<_> = tiles.map(|(tile, _)| tile.text()).collect();
    println!("{} texts of other geometries", texts.len());
    let texts: Vec<_> = texts.into_iter().collect();
    if !have_tool("ocloc") {
        return;
    }
    std::thread::scope(|s| {
        for part in texts.chunks(texts.len().div_ceil(6)) {
            s.spawn(move || {
                for (text, entry) in part {
                    check_ze_limits(text, entry);
                }
            });
        }
    });
}

/// Equal bits for every launch size, then times.
pub fn card_parity() {
    let (settings, plat) = intel_gpu();
    let dev = Device::default().on(plat).with_compute(Compute::Bf16);
    let moved = measure(&dev, &|plan| open(plan, &settings).expect("runner"));
    assert_eq!(moved, 0, "bits follow the launch size");
}

/// Times of other tiles, teams, strips and grids.
pub fn card_geometry() {
    let (settings, plat) = intel_gpu();
    let dev = Device::default().on(plat).with_compute(Compute::Bf16);
    sweep(&dev, &|plan| open(plan, &settings).expect("runner"));
}

pub(super) fn sweep(dev: &Device, open: &dyn Fn(Plan) -> Box<dyn Run>) {
    let began = Instant::now();
    for shape in TUNED {
        if began.elapsed() < BUDGET {
            Bench::open(Job::new(dev, ("mxfp8", shape), true), open).sweep();
        }
    }
    println!("{:.0} s", began.elapsed().as_secs_f64());
}

/// The full and the half head, as in the model.
fn heads(dev: &Device) -> [Job; 2] {
    [65_536, 32_768].map(|n| Job::new(dev, ("mxfp8", [n, 3072]), false))
}

/// Each way of a head gets the text it names.
pub fn heads_plan() {
    let heads = heads(&b70());
    for (i, (name, specs)) in HEADS.into_iter().enumerate() {
        let plans = heads.each_ref().map(|job| job.plan(16, &owned(specs)));
        let kernel = &plans[0].steps[1].kernel;
        let entry = kernel.entry();
        println!("{name}: {entry}");
        assert_eq!(kernel.identity(), plans[1].steps[1].kernel.identity());
        assert_eq!(entry.starts_with("intel_xone"), i > 0, "{name}");
        if let (Source::Fixed { text, .. }, true) = (kernel.source(), have_tool("ocloc")) {
            check_ze_limits(text[Backend::Intel], &format!("{entry}-{i}"));
        }
    }
}

/// Heads in every way, bit for bit.
pub fn card_heads() {
    let (settings, plat) = intel_gpu();
    let dev = Device::default().on(plat).with_compute(Compute::Bf16);
    let mut moved = 0;
    for job in heads(&dev) {
        let mut bench = Bench::open(job, &|plan| open(plan, &settings).expect("runner"));
        bench.build(&TUNED_ROWS, &HEADS.map(|(_, specs)| owned(specs)));
        let want = bench.outputs(&[16], &[]);
        for (name, specs) in HEADS {
            let specs = owned(specs);
            let took = TUNED_ROWS.map(|m| format!("{:6.1}", bench.micros(m, &specs)));
            let got = bench.outputs(&[16], &specs);
            let pairs = got.iter().zip(&want);
            let off = pairs.filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            println!(
                "head  {} {name:<22} {} us at rows {TUNED_ROWS:?}, {off} of {} differ",
                bench.job.name(),
                took.join(" "),
                want.len()
            );
            moved += off;
        }
    }
    assert_eq!(moved, 0, "another way moved bits");
}

/// Runs every job on what `open` gives. Counts moved outputs.
pub(super) fn measure(dev: &Device, open: &dyn Fn(Plan) -> Box<dyn Run>) -> usize {
    let began = Instant::now();
    let jobs = jobs(dev);
    let hosts = emulated(&jobs);
    println!("time  us a launch at rows {TIMED:?}, intel_gemv / intel_xrows");
    println!("time  median of {SAMPLES} between the card's own stamps, weights cold");
    let mut moved = 0;
    for (job, host) in jobs.into_iter().zip(hosts) {
        let mut bench = Bench::open(job, open);
        moved += bench.bits(&host);
        if bench.job.timed() && began.elapsed() < BUDGET {
            bench.times();
        }
    }
    let took = began.elapsed().as_secs_f64();
    println!("{moved} outputs moved, {took:.0} s");
    moved
}
