//! Bits and card times of the tall tiles.

use std::collections::BTreeMap;
use std::time::Instant;

use super::{b70_platform, intel_gpu};
use tessera_gpukit::LowerPlatform;
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, DimExpr, Graph, Op, PathSeg, Role};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Compute, Device, Pins, Plan, Settings, Step, lower};
use tessera_run_device::{Run, open};
use tessera_testkit::Noise;
use tessera_trace::{EntryKind, Model, Port, TensorType};

mod codes;
pub use codes::{codes_on_card, pairs_complete};

/// Outputs and depths. The last weight only fills the cache.
const SIZES: [[usize; 2]; 16] = [
    [2304, 3072],
    [1152, 3072],
    [256, 3072],
    [768, 3072],
    [512, 3072],
    [384, 3072],
    [128, 3072],
    [3072, 3072],
    [4096, 3072],
    [3072, 4096],
    [3072, 1536],
    [3072, 1024],
    [3072, 768],
    [3072, 384],
    [3072, 192],
    [8192, 3072],
];
const SHOWN: usize = SIZES.len() - 1;
const DEPTHS: [usize; 7] = [4096, 3072, 1536, 1024, 768, 384, 192];
const MOST: usize = 2048;
/// A path: its name, then its knobs.
type Path = (&'static str, &'static [&'static str]);
const ORIGINAL: Path = ("original", &[STAGED[0], STAGED[1], "split_k_max_m=64"]);
const SPLIT: Path = ("split", &[STAGED[0], STAGED[1], "split_k_max_m=2048"]);
/// The original tiles as one chain over K.
const CHAIN: Path = ("chain", &[STAGED[0], STAGED[1], "split_k_max=1"]);
/// The tiles of one size, or the fastest for MXFP8.
macro_rules! tall {
    ($name:literal, $tile:literal, $wide:literal) => {
        (
            $name,
            &[
                "mxfp8_direct_min_m=17",
                "bf16_direct_min_m=17",
                concat!("mxfp8_direct_tile=", $tile),
                concat!("bf16_direct_tile=", $wide),
            ],
        )
    };
}
/// The choice of the chip's table.
const FASTEST: Path = tall!("fastest", 3, 1);
/// Threads of 64, 32 and 16 rows alone.
const TILES: [Path; 3] = [
    tall!("64 rows", 0, 0),
    tall!("32 rows", 1, 1),
    tall!("16 rows", 2, 2),
];
const STAGED: [&str; 2] = ["mxfp8_direct_min_m=0", "bf16_direct_min_m=0"];

pub fn floats(shape: [DimExpr; 2]) -> TensorType {
    TensorType::new(shape.to_vec(), DType::F32)
}

/// Each size on a weight of its own.
fn graph() -> Graph {
    let size = |d: usize| DimExpr::Const(d as u64);
    let m = Model::new(vec![Dim::bounded(Rows, MOST as u64)]);
    let xs = m.entry(
        EntryKind::Forward,
        DEPTHS.map(|k| Port {
            role: Role::Tokens,
            ty: floats([Rows.into(), size(k)]),
        }),
    );
    let outs = SIZES.map(|[n, k]| {
        let w = m.weight(
            &[PathSeg::Field(format!("w{n}x{k}"))],
            floats([size(n), size(k)]),
        );
        let x = DEPTHS.iter().position(|d| *d == k).expect("a depth");
        xs[x].matmul_rows(&w)
    });
    narrow(m.finish(outs.each_ref().map(|t| (Role::Logits, t))))
}

/// Takes the inputs of `g` in bf16.
fn narrow(mut g: Graph) -> Graph {
    let inputs = g.entries[0].inputs.iter_mut().map(|i| &mut i.ty);
    inputs.for_each(|ty| ty.dtype = DType::Bf16);
    let nodes = g.nodes.iter_mut();
    let nodes = nodes.filter(|n| matches!(n.op, Op::Input { .. }));
    nodes.for_each(|n| n.ty.dtype = DType::Bf16);
    g
}

/// Random MXFP8 rows. `wild` adds NaN codes and large scales.
fn codes(noise: &mut Noise, [n, k]: [usize; 2], wild: bool) -> Vec<u8> {
    let mut bytes = vec![0u8; n * k / 32 * 33];
    for four in bytes.chunks_mut(4) {
        four.copy_from_slice(&noise.word().to_ne_bytes()[..four.len()]);
    }
    for (c, row) in bytes.chunks_mut(k / 32 * 33).enumerate() {
        let odd = wild && c % 5 == 2;
        let base = 100 + row[0] % 28;
        for (b, block) in row.chunks_mut(33).enumerate() {
            let large = odd && b == c % (k / 32);
            let large = large.then_some(135 + (c % 100) as u8);
            block[0] = large.unwrap_or(base + (block[0] & 3));
            let nans = block[1..].iter_mut().filter(|q| **q & 127 == 127);
            nans.filter(|_| !odd).for_each(|q| *q ^= 1);
        }
    }
    bytes
}

/// A weight form, with outputs in bf16 or f32.
type Forms = (&'static str, bool);

fn plan(g: &Graph, plat: &LowerPlatform, rows: usize, (form, bf16): Forms, knobs: &[&str]) -> Plan {
    let mut pins = Pins::all(named(form).unwrap()).activations(BF16_FORM);
    if bf16 {
        pins = pins.outputs(BF16_FORM);
    }
    let dev = Device::default().on(plat.clone()).pinned(pins);
    let mut dev = dev.with_compute(Compute::Bf16);
    for knob in knobs {
        dev.knobs.parse(&format!("intel_mm:{knob}")).expect("knob");
    }
    lower(g, 0, &[(Rows, rows as u64)], &dev).expect("plan")
}

/// The matmul of one size, then its reduce.
fn steps_of(plan: &Plan, size: [usize; 2]) -> Vec<&Step> {
    let of_size = |s: &Step| s.kernel.sizes().ends_with(&size);
    let at = plan.steps.iter().position(of_size).expect("a matmul");
    let next = plan.steps.get(at + 1);
    let sum = next.filter(|s| s.kernel.name() == "intel_mm_reduce");
    [&plan.steps[at]].into_iter().chain(sum).collect()
}

/// Each path plans its own kernels at every row count.
pub fn tall_card_plans() {
    let (g, plat) = (graph(), LowerPlatform::from(b70_platform()));
    let forms = [("mxfp8", false), ("mxfp8", true), ("bf16", true)];
    for (rows, forms) in ROWS.into_iter().flat_map(|rows| forms.map(|f| (rows, f))) {
        let steps = |path: Path| {
            let plan = plan(&g, &plat, rows, forms, path.1);
            let found = SIZES.map(|size| {
                let steps = steps_of(&plan, size);
                (steps[0].kernel.name(), steps.len())
            });
            let all: usize = found.iter().map(|f| f.1).sum();
            assert_eq!(all, plan.steps.len(), "{rows} rows {path:?}");
            found
        };
        let [tall, old] = match forms.0 {
            "bf16" => ["intel_mm_bf16_tall", "intel_mm_bf16"],
            _ => ["intel_mm_mxfp8_tall", "intel_mm_mxfp8"],
        };
        for path in [FASTEST].into_iter().chain(TILES) {
            assert_eq!(steps(path), [(tall, 1); SIZES.len()], "{rows} rows");
        }
        let staged = [(old, 1); SIZES.len()];
        assert_eq!(steps(CHAIN), staged, "{rows} rows");
        let [original, split] = [steps(ORIGINAL), steps(SPLIT)];
        // BF16 products of few columns have a kernel of their own.
        let known = |name| name == old || forms.0 == "bf16" && name != tall;
        assert!(original.iter().chain(&split).all(|s| known(s.0)));
        assert!(rows > 64 || original == split, "{rows} rows");
        assert!(rows <= 64 || original == staged, "{rows} rows");
    }
}

const BITS: [usize; 6] = [17, 33, 64, 100, 512, 2048];
const ROWS: [usize; 8] = [17, 32, 64, 128, 256, 512, 1024, 2048];

/// A runner with random weights and inputs of any length.
pub(super) struct Card {
    g: Graph,
    plat: LowerPlatform,
    form: &'static str,
    pub run: Box<dyn Run>,
    xs: [Tensor; DEPTHS.len()],
    noise: Noise,
}

impl Card {
    pub fn new(settings: &Settings, plat: LowerPlatform, form: &'static str) -> Self {
        let (g, mut noise) = (graph(), Noise(0x5eed));
        let xs = DEPTHS.map(|k| noise.scaled(&[MOST, k], true, 1.0));
        let run = open(plan(&g, &plat, 17, (form, false), CHAIN.1), settings).expect("runner");
        let mut card = Self {
            g,
            plat,
            form,
            run,
            xs,
            noise,
        };
        card.weigh(false);
        card
    }

    /// New random weights, `wild` as for [`codes`].
    pub fn weigh(&mut self, wild: bool) {
        for l in self.run.plan().weights.clone() {
            let size = SIZES[l.weight as usize];
            let bytes = if self.form == "bf16" {
                self.noise.scaled(&size, true, 0.1).bytes().to_vec()
            } else {
                codes(&mut self.noise, size, wild)
            };
            let sent = self.run.upload_weight(l.weight, l.slot, &bytes);
            sent.expect("a weight");
        }
    }

    pub fn plan(&self, rows: usize, bf16: bool, path: Path) -> Plan {
        plan(&self.g, &self.plat, rows, (self.form, bf16), path.1)
    }

    /// Takes up a plan for `rows` and feeds it.
    pub fn load(&mut self, plan: &Plan, rows: usize) {
        self.run.replan(plan).expect("replan");
        self.feed(rows);
    }

    fn feed(&mut self, rows: usize) {
        let xs = self.xs.each_ref().map(|x| {
            let row = x.bytes().len() / MOST;
            let shape = vec![rows, row / 2];
            Tensor::from_bytes(shape, DType::Bf16, &x.bytes()[..rows * row])
        });
        let views = xs.each_ref().map(Tensor::view);
        self.run.feed(&views).expect("inputs");
    }

    fn outs(&mut self, rows: usize, bf16: bool, path: Path) -> Vec<Vec<f32>> {
        let plan = self.plan(rows, bf16, path);
        self.outs_of(&plan, rows)
    }

    /// Every output of one pass over `plan`.
    pub fn outs_of(&mut self, plan: &Plan, rows: usize) -> Vec<Vec<f32>> {
        self.outs_after(plan, rows, plan.steps.len())
    }

    /// Every output after the first `steps` steps of `plan`.
    pub fn outs_after(&mut self, plan: &Plan, rows: usize, steps: usize) -> Vec<Vec<f32>> {
        self.run.replan(plan).expect("replan");
        let slots = self.run.plan().outputs.clone();
        // A place left out must not show an older result.
        for o in &slots {
            let spoiled = vec![0x5a; o.slot.form.bytes(o.slot.len)];
            let sent = self.run.held_mut().upload(o.slot, &spoiled);
            sent.expect("an output");
        }
        self.feed(rows);
        self.run.submit(0..steps).expect("launch");
        let read = |o: tessera_lower::Output| self.run.read(o.slot).expect("an output");
        let read = slots.into_iter().map(read);
        read.map(|t| t.view().to_f32().expect("floats")).collect()
    }
}

/// Prints each size whose bits differ, over the shared rows.
fn differing(what: &str, want: &[Vec<f32>], got: &[Vec<f32>]) -> usize {
    let mut sizes = 0;
    for ((want, got), [n, k]) in want.iter().zip(got).zip(SIZES) {
        let (mut count, mut worst) = (0usize, 0f32);
        for (a, b) in want.iter().zip(got) {
            if a.to_bits() != b.to_bits() && !(a.is_nan() && b.is_nan()) {
                let off = (a - b).abs() / a.abs().max(b.abs());
                worst = if off.is_nan() {
                    f32::INFINITY
                } else {
                    worst.max(off)
                };
                count += 1;
            }
        }
        if count > 0 {
            let all = want.len().min(got.len());
            println!("{what} {n}x{k}: {count} of {all} differ, worst relative {worst:.1e}");
            sizes += 1;
        }
    }
    sizes
}

/// A path against one original chain. Returns the failures.
fn bits(card: &mut Card, all: &[usize], new: Path) -> usize {
    let mut bad = 0;
    for (bf16, form) in [(false, "f32"), (true, "bf16")] {
        let most = all.iter().copied().max().expect("rows");
        let whole = card.outs(most, bf16, new);
        for &rows in all {
            let [want, got] = [CHAIN, new].map(|k| card.outs(rows, bf16, k));
            let mut off = differing(&format!("FAIL {rows} rows {form}"), &want, &got);
            let what = format!("FAIL {rows} against {most} rows {form}");
            off += differing(&what, &whole, &got);
            let values = || want.iter().flatten();
            let finite = 100 * values().filter(|y| y.is_finite()).count() / values().count();
            println!("{rows} rows {form}: {off} sizes differ, {finite} % of the values finite");
            // Mostly NaN would compare nothing.
            bad += off + usize::from(finite < 75);
            if rows <= 64 {
                let split = card.outs(rows, bf16, ORIGINAL);
                let what = format!("info {rows} rows {form}, today's split");
                let seen = differing(&what, &split, &got);
                // Another order of the sum must show in f32.
                if !bf16 && seen == 0 {
                    println!("FAIL {rows} rows: the comparison misses another order");
                    bad += 1;
                }
            }
        }
    }
    bad
}

/// Card microseconds of one size, its reduce included.
fn cost(plan: &Plan, spent: &BTreeMap<String, f64>, size: [usize; 2]) -> f64 {
    let us = |step: &Step| {
        let sizes: Vec<_> = step.kernel.sizes().iter().map(|s| s.to_string()).collect();
        let name = format!("{} {} ", step.kernel.name(), sizes.join("x"));
        let row = spent.iter().find(|(key, _)| key.starts_with(&name));
        *row.expect("a timed step").1
    };
    steps_of(plan, size).into_iter().map(us).sum()
}

/// Card microseconds of each size.
type Times = [f64; SIZES.len()];

/// One pass over the plan a card has taken up.
fn pass(card: &mut Card, plan: &Plan) -> Times {
    card.run.submit(0..plan.steps.len()).expect("launch");
    let spent = card.run.take_profile().expect("a profile").spent;
    let spent = spent.into_iter();
    let us = spent.map(|(key, t)| (key, 1e6 * t.seconds / t.count as f64));
    let us = us.collect();
    SIZES.map(|size| cost(plan, &us, size))
}

/// The median of each size over `seen`.
fn middle(seen: &[Times]) -> Times {
    std::array::from_fn(|i| {
        let mut us: Vec<f64> = seen.iter().map(|pass| pass[i]).collect();
        us.sort_by(f64::total_cmp);
        us[us.len() / 2]
    })
}

/// Median card times of each size over some passes.
fn medians(card: &mut Card, plan: &Plan, rows: usize, passes: usize) -> Times {
    card.load(plan, rows);
    // A single pass stays cold.
    let start = Instant::now();
    while passes > 1 && start.elapsed().as_millis() < 20 {
        pass(card, plan);
    }
    let seen: Vec<_> = (0..passes).map(|_| pass(card, plan)).collect();
    middle(&seen)
}

/// Prints microseconds a launch, one column per name.
fn print_times(names: &[&str], all: &[usize], us: &[Vec<Times>]) {
    println!("median us per launch by card timestamps, weights from memory");
    let names: String = names.iter().map(|name| format!(" {name:>10}")).collect();
    println!("{:>9} {:>5}{names}", "N x K", "rows");
    for (i, [n, k]) in SIZES[..SHOWN].iter().enumerate() {
        for (rows, us) in all.iter().zip(us) {
            let row = us.iter().map(|column| format!(" {:>10.1}", column[i]));
            println!(
                "{:>9} {rows:>5}{}",
                format!("{n}x{k}"),
                row.collect::<String>()
            );
        }
    }
    let all = us.iter().flatten().flatten();
    let slowest = all.fold(0.0, |a: f64, b| a.max(*b));
    assert!(slowest < 5e5, "a launch took {slowest} us");
}

fn times(card: &mut Card, all: &[usize], paths: &[Path]) {
    card.run.profiling(true);
    println!("a split counts its reduce, original at {MOST} rows is one cold launch");
    let mut of = |rows: usize, path: Path| {
        // The original path takes long at 2,048 rows.
        let once = path == ORIGINAL && rows == MOST;
        let plan = card.plan(rows, true, path);
        medians(card, &plan, rows, if once { 1 } else { 11 })
    };
    let us: Vec<Vec<_>> = all
        .iter()
        .map(|rows| paths.iter().map(|path| of(*rows, *path)).collect())
        .collect();
    let names: Vec<_> = paths.iter().map(|path| path.0).collect();
    print_times(&names, all, &us);
}

/// Compares the bits of new paths, then times all paths.
fn on_card(form: &'static str, new: &[Path], sizes: &[usize], timed: &[usize], paths: &[Path]) {
    let (settings, plat) = intel_gpu();
    let start = Instant::now();
    let mut card = Card::new(&settings, plat, form);
    println!("{form} weights");
    let compare = |card: &mut Card, sizes: &[usize]| -> usize {
        let one = |path: &Path| {
            println!("{}:", path.0);
            bits(card, sizes, *path)
        };
        new.iter().map(one).sum()
    };
    let mut bad = compare(&mut card, sizes);
    if form == "mxfp8" {
        card.weigh(true);
        println!("NaN codes and scales past the fast decode");
        bad += compare(&mut card, &[33, 128]);
        card.weigh(false);
    }
    println!("bits compared after {:.0} s", start.elapsed().as_secs_f64());
    times(&mut card, timed, paths);
    println!("finished after {:.0} s", start.elapsed().as_secs_f64());
    assert_eq!(bad, 0, "sizes that differ, listed above");
}

/// Bits of every tile, and times beside the staged ones.
pub fn tiles_on_card() {
    let new = [FASTEST, TILES[0], TILES[1], TILES[2]];
    let mut paths = vec![ORIGINAL, SPLIT];
    paths.extend(new);
    on_card("mxfp8", &new, &BITS, &ROWS, &paths);
}

/// The same for BF16 weights.
pub fn routers_on_card() {
    let mut paths = vec![ORIGINAL];
    paths.extend(TILES);
    on_card("bf16", &TILES, &BITS, &[17, 64, 128, 512, 2048], &paths);
}
