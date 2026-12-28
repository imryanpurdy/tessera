//! Joined launches beside the separate ones on a card.

use std::ops::Range;
use std::time::Instant;

use tessera_graph::DType;
use tessera_intel_linear::testutil::intel_gpu;
use tessera_lower::{Compute, Device, Plan, Selected, Step};
use tessera_mem::Tensor;
use tessera_run_device::{Run, open};

use super::card::{SAMPLES, WARM, geometry, inputs, median, weights};
use super::joins::{APART, NETS, Net, pick, traced};

const TIMED: [usize; 5] = [1, 2, 4, 8, 16];
/// Launch sizes whose rows must keep the bits of sixteen.
const SIZES: [usize; 5] = [1, 2, 3, 5, 8];
/// Tile heights and even grids.
type Geometry = [usize; 2];
/// Geometries timed for the widest group and for the sum.
const TILES: [Geometry; 4] = [[16, 1], [16, 0], [8, 1], [8, 0]];

/// Ways to run the joined launches, all with equal bits.
const WAYS: [(&str, &[&str]); 2] = [
    ("step by step", &["intel_xrows:short=0"]),
    ("own text", &["intel_xrows:one=0"]),
];

/// Outputs of matrices whose pages alone matter, never loaded.
pub(super) const FAR_ROWS: usize = 262_144;

/// Launch groups with their operands on the card.
pub(super) struct Bench<'a> {
    nets: Vec<Net>,
    dev: &'a Device,
    xs: Vec<Vec<u8>>,
    pub(super) runner: Box<dyn Run>,
    /// Weight megabytes the groups read.
    pub(super) size: f64,
}

/// Launches of the groups themselves, by step.
pub(super) fn launches(plan: &Plan) -> impl Iterator<Item = (usize, &Step)> {
    plan.steps
        .iter()
        .enumerate()
        .filter(|(_, s)| s.rule != "mean")
}

/// Gives the groups `m` rows of each input.
pub(super) fn feed(runner: &mut dyn Run, widths: &[usize], m: usize, xs: &[Vec<u8>]) {
    let row =
        |(x, k): (&Vec<u8>, &usize)| Tensor::from_bytes(vec![m, *k], DType::Bf16, &x[..m * k * 2]);
    let mut fed: Vec<_> = xs.iter().zip(widths).map(row).collect();
    fed.push(Tensor::from_bytes(vec![1, 1], DType::Bf16, &[0; 2]));
    let views: Vec<_> = fed.iter().map(Tensor::view).collect();
    let skip: Vec<_> = (1..=views.len()).map(|i| i == views.len()).collect();
    runner.feed_skip(&views, &skip).expect("feed");
}

fn read(specs: &[String]) -> Vec<&str> {
    specs.iter().map(String::as_str).collect()
}

pub(super) fn owned(specs: &[&str]) -> Vec<String> {
    specs.iter().map(|s| s.to_string()).collect()
}

impl<'a> Bench<'a> {
    /// `nets` in turn, independent launches at once if `overlap`.
    pub(super) fn open(
        nets: Vec<Net>,
        dev: &'a Device,
        overlap: bool,
        open: &dyn Fn(Plan) -> Box<dyn Run>,
    ) -> Self {
        let mut runner = open(traced(&pick(&nets, dev, 16, &[])));
        // Captures overlap launches only on a named chip.
        if overlap {
            runner.knobs(&dev.knobs, &dev.platform.arch);
        }
        let mut size = 0;
        for (i, (form, shape)) in nets.iter().flat_map(Net::stored).enumerate() {
            if shape[0] == FAR_ROWS {
                continue;
            }
            let w = weights(form, shape);
            runner.load_packed(i as u32, &w).expect("weights");
            size += w.len();
        }
        let xs = nets.iter().flat_map(Net::widths);
        let xs = xs.map(|k| inputs(k, true)).collect();
        Self {
            nets,
            dev,
            xs,
            runner,
            size: size as f64 * 1e-6,
        }
    }

    pub(super) fn pick(&self, m: usize, specs: &[&str]) -> Selected {
        pick(&self.nets, self.dev, m as u64, specs)
    }

    /// Compiles what these launch sizes need.
    pub(super) fn build(&mut self, sizes: &[usize], specs: &[Vec<String>]) {
        let sides = specs
            .iter()
            .flat_map(|s| sizes.iter().map(move |m| (*m, read(s))));
        let picked: Vec<_> = sides.map(|(m, specs)| self.pick(m, &specs)).collect();
        self.compile(&picked);
    }

    /// Compiles every kernel of these launches, side by side.
    pub(super) fn compile(&mut self, picked: &[Selected]) {
        let mut jobs = Vec::new();
        for picked in picked {
            self.runner.gather(&traced(picked), &mut jobs);
        }
        self.runner.build(jobs).expect("kernels");
    }

    /// Replans for `m` rows and feeds the groups.
    pub(super) fn ready(&mut self, m: usize, specs: &[&str]) -> Plan {
        let plan = traced(&self.pick(m, specs));
        self.start(m, plan)
    }

    /// Makes `plan` the next to run, its `m` rows fed.
    pub(super) fn start(&mut self, m: usize, mut plan: Plan) -> Plan {
        plan.id = Plan::fresh();
        self.runner.replan(&plan).expect("replan");
        let widths: Vec<_> = self.nets.iter().flat_map(Net::widths).collect();
        feed(&mut *self.runner, &widths, m, &self.xs);
        plan
    }

    /// Stored outputs, by their matrix.
    fn outputs(&mut self, m: usize, specs: &[&str]) -> Vec<Vec<f32>> {
        let plan = self.ready(m, specs);
        let place = |w: &tessera_lower::Slot| {
            let same =
                |l: &tessera_lower::Loaded| (l.slot.buffer, l.slot.offset) == (w.buffer, w.offset);
            plan.weights.iter().position(same)
        };
        let mut found = Vec::new();
        for (at, step) in launches(&plan) {
            self.runner.submit(at..at + 1).expect("launch");
            let outs = std::iter::once(&step.write).chain(&step.also);
            for (i, out) in outs.enumerate() {
                let got = self.runner.read(*out).expect("outputs");
                // Output `i` of a joined launch belongs to weight `i`.
                let weight = step.reads.get(1 + i).and_then(place);
                found.push((weight, got.floats().expect("floats").to_vec()));
            }
        }
        if matches!(self.nets[0], Net::Shared(..)) {
            found.sort_by_key(|f| f.0);
        } else {
            // The last launch alone writes the group's output.
            found.drain(..found.len() - 1);
        }
        found.into_iter().map(|f| f.1).collect()
    }

    /// Median microseconds of the group, captured like a step.
    fn micros(&mut self, m: usize, specs: &[&str]) -> f64 {
        let plan = self.ready(m, specs);
        let at: Vec<_> = launches(&plan).map(|(at, _)| at).collect();
        let group = at[0]..at[0] + at.len();
        assert_eq!(group.clone().collect::<Vec<_>>(), at, "a split group");
        self.captured(group)[0]
    }

    /// Median microseconds of launches with cold caches, then again.
    pub(super) fn captured(&mut self, group: Range<usize>) -> [f64; 2] {
        let (began, mut took) = (Instant::now(), [Vec::new(), Vec::new()]);
        while took[0].len() < SAMPLES {
            let warm = began.elapsed() >= WARM;
            self.runner.submit(0..group.start).expect("the cold read");
            for took in &mut took {
                let spent = self.runner.clocked(group.clone()).expect("launch");
                if warm {
                    took.push(spent.unwrap_or(f64::NAN) * 1e6);
                }
            }
        }
        took.map(median)
    }

    /// Outputs that joining or the launch size changes.
    fn bits(&mut self, tag: &str) -> usize {
        let whole = self.outputs(16, &[]);
        let mut off = differing(&whole, &self.outputs(16, &APART), [16, 16]);
        for m in SIZES {
            off += differing(&self.outputs(m, &[]), &whole, [m, 16]);
        }
        for (way, specs) in WAYS {
            for m in [16, 1, 5] {
                let moved = differing(&self.outputs(m, specs), &whole, [m, 16]);
                if moved > 0 {
                    println!("MOVED {tag}, {way}, {m} rows: {moved}");
                }
                off += moved;
            }
        }
        let count: usize = whole.iter().map(Vec::len).sum();
        let filled = whole.iter().flatten().filter(|v| **v != 0.0).count();
        println!("bits  {tag:<14} {count} outputs, {filled} not zero, {off} differ");
        // Equal bits alone would also pass for zeros.
        off + usize::from(filled < count / 4)
    }

    fn times(&mut self, tag: &str) {
        let size = self.size;
        let line = TIMED.map(|m| {
            let [a, b] = [&APART[..], &[]].map(|specs| self.micros(m, specs));
            format!(
                "{a:6.1} /{b:6.1} ({:3.0} /{:3.0})",
                size / a * 1e3,
                size / b * 1e3
            )
        });
        println!("join  {tag:<14} {size:5.2} MB  {}", line.join("  "));
        for (way, specs) in WAYS {
            let line = TIMED.map(|m| format!("{:6.1}", self.micros(m, specs)));
            println!("join  {tag:<14} {way:<24} {}", line.join(" "));
        }
    }

    fn variants(&mut self, tag: &str) {
        let specs: Vec<_> = TILES.iter().map(|t| geometry(*t)).collect();
        self.build(&TIMED, &specs);
        for ([rows, even], specs) in TILES.iter().zip(&specs) {
            let took = [1, 4, 16].map(|m| format!("{:6.1}", self.micros(m, &read(specs))));
            println!(
                "knob  {tag:<14} tile {rows:>2} even {even}: {} at rows 1, 4, 16",
                took.join(" ")
            );
        }
    }
}

fn differing(a: &[Vec<f32>], b: &[Vec<f32>], rows: [usize; 2]) -> usize {
    assert_eq!(a.len(), b.len(), "outputs of the group");
    let mut off = 0;
    for (a, b) in a.iter().zip(b) {
        let n = a.len() / rows[0];
        assert_eq!(n * rows[1], b.len(), "columns of an output");
        let both = a.iter().zip(b).take(n * rows[0].min(rows[1]));
        off += both.filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    }
    off
}

/// Equal bits from joined and separate launches, then times.
pub fn joins_parity() {
    let (settings, plat) = intel_gpu();
    let dev = Device::default().on(plat).with_compute(Compute::Bf16);
    let start = |plan| open(plan, &settings).expect("runner");
    assert_eq!(measure(&dev, &start), 0, "a joined launch moved bits");
}

/// Runs every group both ways. Counts outputs that differ.
pub(super) fn measure(dev: &Device, open: &dyn Fn(Plan) -> Box<dyn Run>) -> usize {
    println!("join  us of a captured group at rows {TIMED:?}: separate / joined (GB/s)");
    let mut wrong = 0;
    for (tag, net, rule) in &NETS {
        let mut bench = Bench::open(vec![*net], dev, true, open);
        let ways = [&[][..], &APART].into_iter().chain(WAYS.map(|w| w.1));
        let specs: Vec<_> = ways.map(owned).collect();
        let sizes: Vec<_> = TIMED.into_iter().chain(SIZES).collect();
        bench.build(&sizes, &specs);
        wrong += bench.bits(tag);
        bench.times(tag);
        if *rule == "intel_xsum" || tag == &NETS[0].0 {
            bench.variants(tag);
        }
    }
    wrong
}
