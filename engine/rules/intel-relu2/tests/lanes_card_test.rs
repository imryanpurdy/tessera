//! Bits and times of the lanes kernels on a card.

use std::collections::BTreeSet;

use tessera_gpukit::testing;
use tessera_graph::DType;
use tessera_intel_relu2::testutil::lanes::{Data, Product, TOP, four_cards, same_bits};
use tessera_interp::{Tensor, run};
use tessera_lower::{Backend, Pick, Plan, Settings, Slot};
use tessera_rules as _;
use tessera_run::Run;
use tessera_run_device::open;

/// Token rows of a launch, and the most of them.
const ROWS: [usize; 9] = [1, 2, 3, 4, 8, 16, 32, 48, MOST];
const MOST: usize = 64;
/// Seconds that raise the clock, then launches that count.
const WARM: f64 = 0.05;
const SAMPLES: usize = 25;
/// Steps of the timed plan that are not the product.
const AROUND: [&str; 2] = ["mean", "view"];

/// Which experts the picks of a launch read.
#[derive(Clone, Copy)]
enum Picks {
    /// Scattered, with this many rows to an expert.
    Far(usize),
    /// Neighbours in memory.
    Near,
    /// One expert for every pick.
    Same,
    /// Experts of other cards only.
    Gone,
}

impl Picks {
    fn ids(self, toks: usize, count: usize) -> Vec<u32> {
        let id = |i: usize| match self {
            Self::Far(share) => (i / TOP / share * TOP + i % TOP) * 181 % count,
            Self::Near => (100 + i) % count,
            Self::Same => 100 % count,
            Self::Gone => count,
        };
        (0..toks * TOP).map(|i| id(i) as u32).collect()
    }
}

/// A product whose weights stay on the card.
struct Bench {
    run: Box<dyn Run>,
    product: Product,
}

impl Bench {
    fn open(product: Product, d: &Data) -> Self {
        let settings = Settings {
            backend: Pick::Gpu(Backend::Intel),
            ..Settings::default()
        };
        let plan = product.cold_plan(d.ids.len() / TOP, None);
        let mut run = open(plan, &settings).expect("a runner");
        run.load_packed(0, &d.w).expect("weights");
        Self { run, product }
    }

    /// Builds the kernels of all these launches at once.
    fn build(&mut self, rows: &[usize], knobs: &[String]) {
        let mut jobs = Vec::new();
        for knob in knobs {
            for &toks in rows {
                let plan = self.product.cold_plan(toks, Some(knob));
                self.run.gather(&plan, &mut jobs);
            }
        }
        self.run.build(jobs).expect("kernels");
    }

    /// Feeds `toks` rows, except for the long read.
    fn take(&mut self, knobs: Option<&str>, d: &Data, ids: Vec<u32>) -> Plan {
        let plan = self.product.cold_plan(ids.len() / TOP, knobs);
        self.run.replan(&plan).expect("a plan");
        let mut fed = inputs(self.product, d, ids);
        fed.push(Tensor::f32(vec![1], vec![0.0]));
        let views: Vec<_> = fed.iter().map(Tensor::view).collect();
        let mut skip = vec![false; fed.len()];
        skip[fed.len() - 1] = true;
        self.run.feed_skip(&views, &skip).expect("inputs");
        plan
    }

    /// A launch's outputs over the first token rows of `d`.
    fn outputs(&mut self, toks: usize, knobs: Option<&str>, d: &Data) -> Vec<f32> {
        let plan = self.take(knobs, d, d.ids[..toks * TOP].to_vec());
        self.run.submit(0..plan.steps.len()).expect("a launch");
        let got = self.run.read(plan.outputs[1].slot).expect("outputs");
        got.view().to_f32().expect("floats")
    }

    /// Compares every row with the host's sums.
    fn agrees(&mut self, toks: usize, knobs: Option<&str>, d: &Data, want: &[f32]) {
        let p = self.product;
        let got = self.outputs(toks, knobs, d);
        same_bits(
            &got,
            &want[..toks * p.outs()],
            &format!("{p:?} at {toks} rows"),
        );
    }

    /// Median microseconds on a warm card with cold caches.
    fn time(&mut self, toks: usize, knobs: Option<&str>, d: &Data, picks: Picks) -> f64 {
        let ids = picks.ids(toks, self.product.count);
        let plan = self.take(knobs, d, ids);
        let around = plan.steps.iter().filter(|s| AROUND.contains(&s.rule));
        let around: Vec<_> = around.map(|s| s.kernel.name()).collect();
        self.run.profiling(true);
        let (mut busy, mut took) = (0.0, Vec::new());
        while took.len() < SAMPLES {
            self.run.submit(0..plan.steps.len()).expect("a launch");
            let spent = self.run.take_profile().expect("a profile").spent;
            let (mut ours, mut all) = (0.0, 0.0);
            for (key, step) in &spent {
                let other = around.iter().any(|name| key.starts_with(name));
                ours += if other { 0.0 } else { step.seconds };
                all += step.seconds;
            }
            if busy > WARM {
                took.push(ours * 1e6);
            }
            busy += all;
        }
        self.run.profiling(false);
        took.sort_unstable_by(f64::total_cmp);
        took[SAMPLES / 2]
    }
}

/// Tensors of the first token rows of `d`, picking `ids`.
fn inputs(p: Product, d: &Data, ids: Vec<u32>) -> Vec<Tensor> {
    let toks = ids.len() / TOP;
    let real = |shape: Vec<usize>, from: &[f32]| {
        let vals = from[..shape.iter().product()].to_vec();
        let wide = Tensor::f32(shape.clone(), vals);
        if !p.bf16 {
            return wide;
        }
        let high = wide.bytes().chunks(4).flat_map(|b| [b[2], b[3]]);
        Tensor::from_bytes(shape, DType::Bf16, &high.collect::<Vec<u8>>())
    };
    let ids = Tensor::u32(vec![toks, TOP], ids);
    match p.mix {
        true => vec![
            real(vec![toks, TOP, p.k], &d.x),
            ids,
            real(vec![toks, TOP], &d.gates),
        ],
        false => vec![real(vec![toks, p.k], &d.x), ids],
    }
}

#[test]
fn inputs_fit_the_graph() {
    for (bf16, near) in [(false, 1e-5), (true, 0.02)] {
        for p in four_cards(4, bf16) {
            let p = Product { n: 64, ..p };
            let d = p.data(3, 5, false);
            let fed = inputs(p, &d, d.ids.clone());
            let slots = p.cold_plan(3, None).inputs;
            let fits = |(s, t): (&Slot, &Tensor)| s.len == t.len() && s.form.dtype() == t.dtype();
            assert!(slots.len() == fed.len() + 1 && slots.iter().zip(&fed).all(fits));
            // The interpreter multiplies in f32 only.
            let wide = |t: &Tensor| match t.dtype() {
                DType::Bf16 => Tensor::f32(t.shape.clone(), t.view().to_f32().expect("floats")),
                _ => t.clone(),
            };
            let fed: Vec<_> = fed.iter().map(wide).collect();
            let w = Tensor::f32(vec![p.count, p.n, p.k], p.weights(&d));
            let got = run(&p.graph(false), &[w], 0, &fed);
            let got = got.expect("the interpreter").remove(0);
            let (got, want) = (got.view().to_f32().expect("floats"), p.expected(&d));
            let most = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let far = got.iter().zip(&want).map(|(a, b)| (a - b).abs());
            let far = far.fold(0.0, f32::max) / most;
            assert!(got.len() == want.len() && far < near, "{p:?}: {far}");
        }
    }
}

fn side(p: Product) -> &'static str {
    if p.mix { "down" } else { "up" }
}

/// Whether to use the card. Prints when not.
fn on_card() -> bool {
    let asked = testing::intel_requested();
    match asked {
        true => testing::require_gpu(),
        false => println!("skipped without a card"),
    }
    asked
}

#[test]
fn experts_on_card() {
    if !on_card() {
        return;
    }
    for bf16 in [false, true] {
        for p in four_cards(64, bf16) {
            let d = p.data(MOST, 77, !bf16);
            let (want, mut bench) = (p.expected(&d), Bench::open(p, &d));
            for toks in ROWS {
                bench.agrees(toks, None, &d, &want);
            }
        }
        println!("bf16 {bf16}: every row has the host's bits");
    }
}

/// Token rows `from` to `to` of `d`, without the weights.
fn part(p: Product, d: &Data, from: usize, to: usize) -> Data {
    let x = p.x_rows() * p.k;
    Data {
        x: d.x[from * x..to * x].to_vec(),
        w: Vec::new(),
        ids: d.ids[from * TOP..to * TOP].to_vec(),
        gates: d.gates[from * TOP..to * TOP].to_vec(),
    }
}

/// Every expert of a whole matrix, in launches as served.
#[test]
fn every_expert_on_card() {
    if !on_card() {
        return;
    }
    for p in four_cards(512, true) {
        let toks = p.count.div_ceil(TOP);
        let mut d = p.data(toks, 80, false);
        // An odd step apart: all experts, then some again.
        d.ids = (0..toks * TOP)
            .map(|i| (i * 181 % p.count) as u32)
            .collect();
        assert_eq!(d.ids.iter().collect::<BTreeSet<_>>().len(), p.count);
        let (want, wide) = (p.expected(&d), p.outs());
        let mut bench = Bench::open(p, &d);
        for from in (0..toks).step_by(16) {
            let to = toks.min(from + 16);
            let mine = part(p, &d, from, to);
            let want = &want[from * wide..to * wide];
            bench.agrees(to - from, None, &mine, want);
            // Two experts swapped, in the first and last row.
            let mut wrong = mine.clone();
            let last = wrong.ids.len() - 1;
            wrong.ids.swap(0, last);
            let got = bench.outputs(to - from, None, &wrong);
            let rows = got.chunks(p.n).zip(want.chunks(p.n));
            let apart: Vec<_> = rows.map(|(a, b)| a != b).collect();
            let seen = apart.iter().filter(|row| **row).count();
            assert!(
                apart[0] && apart[apart.len() - 1] && seen == 2,
                "{p:?}: {seen} rows"
            );
        }
        println!("{}: all {} experts have the host's bits", side(p), p.count);
    }
}

/// Knobs that cut the work in other ways.
fn variants(p: Product) -> [Vec<String>; 2] {
    let knob = |text: String| format!("intel_picked_mxfp4:{text}");
    let fine = "lane_mix_split=2 intel_picked_mxfp4:lane_fine_rows";
    let splits = match p.mix {
        true => vec![
            "lane_mix_split=1".into(),
            format!("{fine}=65536"),
            format!("{fine}=1"),
        ],
        false => [2, 3, 6]
            .map(|split| format!("lane_up_split={split}"))
            .to_vec(),
    };
    let nears = [1, 2, 4, 8].map(|near| format!("lane_near={near}"));
    [splits, nears.to_vec()].map(|all| all.into_iter().map(knob).collect())
}

#[test]
fn variants_differ() {
    for p in four_cards(512, true) {
        for knobs in variants(p) {
            let text = |knob: &String| p.lanes_in(&p.cold_plan(4, Some(knob)));
            let texts: BTreeSet<_> = knobs.iter().map(text).collect();
            assert_eq!(texts.len(), knobs.len(), "{knobs:?}");
        }
    }
}

/// Times that tell reading, page walks and waiting apart.
#[test]
fn expert_costs_on_card() {
    if !on_card() {
        return;
    }
    for p in four_cards(512, true) {
        let (d, side) = (p.data(MOST, 79, false), side(p));
        let mut bench = Bench::open(p, &d);
        println!("{side}: rows, us with no, one, near, far experts, 2 and 4 rows to one");
        for toks in ROWS {
            let cases = [
                Picks::Gone,
                Picks::Same,
                Picks::Near,
                Picks::Far(1),
                Picks::Far(2),
                Picks::Far(4),
            ];
            let took = cases.map(|c| format!("{:7.1}", bench.time(toks, None, &d, c)));
            println!("{side}: {toks:2} {}", took.join(" "));
        }
        let [splits, nears] = variants(p);
        bench.build(&ROWS, &[&splits[..], &nears[..]].concat());
        for (what, knobs) in [("splits", &splits), ("tiles together", &nears)] {
            println!("{side}: rows, us for {what} {}", knobs.join(" | "));
            for toks in ROWS {
                let us = |knob: &String| bench.time(toks, Some(knob), &d, Picks::Far(1));
                let took: Vec<_> = knobs.iter().map(us).map(|us| format!("{us:7.1}")).collect();
                println!("{side}: {toks:2} {}", took.join(" "));
            }
        }
    }
}
