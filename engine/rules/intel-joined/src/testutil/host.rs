//! Host runs of the joined writes against the plain graph.

use tessera_graph::Dim;
use tessera_graph::DimName::{HeadDim, Rows};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{F32_FORM, FP8_FORM};
use tessera_lower::{Device, Kernel, KernelRef, Launch, Plan, Shape, Source, Step, View};
use tessera_run_device::testing::host;
use tessera_run_device::{Run, open};
use tessera_testkit::Noise;
use tessera_trace::{EntryKind, Model, Role};

use super::{DType, Graph, SERVED_FORMS, attention, joined, normed, pinned, plan, port};

/// Values of one row's keys, values, and index key.
const WIDTHS: [usize; 3] = [256, 256, 128];

fn round_bf16(v: f32) -> f32 {
    let bits = v.to_bits();
    f32::from_bits((bits + 0x7fff + (bits >> 16 & 1)) & 0xffff_0000)
}

/// The nearest FP8 value, ties to the even code.
fn round_fp8(v: f32) -> f32 {
    let value = |code: u32| match (code >> 3, (code & 7) as f32) {
        (0, frac) => frac * 2f32.powi(-9),
        (exp, frac) => (1.0 + frac / 8.0) * 2f32.powi(exp as i32 - 7),
    };
    let away = |code: &u32| ((value(*code) - v.abs()).abs(), code & 1);
    let near = |a: &u32, b: &u32| away(a).partial_cmp(&away(b)).expect("finite");
    value((0..0x7f).min_by(near).expect("codes")).copysign(v)
}

/// The rows of one launch.
#[derive(Clone)]
struct Batch {
    floats: [Vec<f32>; 4],
    slots: Vec<u32>,
    positions: Vec<u32>,
}

impl Batch {
    fn new(at: &[(u32, u32)], noise: &mut Noise) -> Self {
        let widths = [512, WIDTHS[0], WIDTHS[1], WIDTHS[2]];
        let mut draw =
            |n: usize| -> Vec<f32> { (0..n * at.len()).map(|_| noise.draw() * 3.0).collect() };
        Self {
            floats: widths.map(&mut draw),
            slots: at.iter().map(|a| a.0).collect(),
            positions: at.iter().map(|a| a.1).collect(),
        }
    }

    /// `rows` rows of slot 0.
    fn line(rows: usize, noise: &mut Noise) -> Self {
        let at: Vec<(u32, u32)> = (0..rows as u32).map(|p| (0, p)).collect();
        Self::new(&at, noise)
    }

    /// The same rows as bf16 values.
    fn rounded(mut self) -> Self {
        let values = self.floats.iter_mut().flatten();
        values.for_each(|v| *v = round_bf16(*v));
        self
    }

    /// Row `r` alone.
    fn row(&self, r: usize) -> Self {
        let n = self.slots.len();
        let cut = |v: &Vec<f32>| v[v.len() / n * r..v.len() / n * (r + 1)].to_vec();
        Self {
            floats: self.floats.each_ref().map(cut),
            slots: vec![self.slots[r]],
            positions: vec![self.positions[r]],
        }
    }

    fn inputs(&self) -> Vec<Tensor> {
        let n = self.slots.len();
        let [q, k, v, idx] = self.floats.clone();
        vec![
            Tensor::f32(vec![n, 4, 128], q),
            Tensor::f32(vec![n, 256], k),
            Tensor::f32(vec![n, 256], v),
            Tensor::f32(vec![n, 128], idx),
            Tensor::u32(vec![n], self.slots.clone()),
            Tensor::u32(vec![n], self.positions.clone()),
        ]
    }
}

/// The index key's norm as bf16, then two halving matmuls.
fn weights(noise: &mut Noise) -> [Tensor; 4] {
    let mut line = |mid: f32| {
        let one = |_| round_bf16(mid + noise.draw() * 0.4);
        Tensor::f32(vec![128], (0..128).map(one).collect())
    };
    let half = |i: usize| if i.is_multiple_of(257) { 0.5 } else { 0.0 };
    let square = Tensor::f32(vec![256, 256], (0..256 * 256).map(half).collect());
    [line(0.9), line(0.05), square.clone(), square]
}

/// Runs `batches` in turn and returns every output's bits.
fn run_all(g: &Graph, dev: &Device, batches: &[Batch], weights: &[Tensor; 4]) -> Vec<Vec<u32>> {
    let plans = batches.iter().map(|b| plan(g, dev, b.slots.len()));
    run_plans(plans.collect(), batches, weights)
}

/// Runs each of `plans` on its batch.
fn run_plans(plans: Vec<Plan>, batches: &[Batch], weights: &[Tensor; 4]) -> Vec<Vec<u32>> {
    let mut runner: Option<Box<dyn Run>> = None;
    let mut out = Vec::new();
    for (plan, b) in plans.into_iter().zip(batches) {
        match runner.as_mut() {
            Some(r) => r.replan(&plan).expect("replan"),
            None => {
                let mut first = open(plan, &host()).expect("open");
                for (i, w) in weights.iter().enumerate() {
                    first.load(i as u32, w.view()).expect("load");
                }
                runner = Some(first);
            }
        }
        let inputs = b.inputs();
        let views: Vec<View> = inputs.iter().map(Tensor::view).collect();
        let got = runner.as_mut().expect("runner").run(&views).expect("run");
        let floats = |t: &Tensor| t.floats().expect("floats").to_vec();
        let bits = |t: &Tensor| floats(t).into_iter().map(f32::to_bits).collect();
        out.extend(got.iter().map(bits));
    }
    out
}

/// `rows` places over `seqs` slots, the last one twice.
fn places(rows: u32, seqs: u32, from: u32) -> Vec<(u32, u32)> {
    let mut at: Vec<(u32, u32)> = (0..rows).map(|r| (r % seqs, from + r / seqs)).collect();
    if let [.., before, last] = at.as_mut_slice() {
        *before = *last;
    }
    at
}

/// Whether `rule` writes kept rows.
fn writes(rule: &str) -> bool {
    rule == "append" || rule.ends_with("_write")
}

/// The rules of `g` that write kept rows.
fn writers(g: &Graph, dev: &Device, rows: usize) -> Vec<&'static str> {
    let rules = plan(g, dev, rows).steps.into_iter().map(|s| s.rule);
    rules.filter(|r| writes(r)).collect()
}

/// Joined plans must leave the bits of plain launches.
pub fn joined_match_plain() {
    // F32 rows alone show the order of a norm's sums.
    let cases = [
        ("dense", 3, SERVED_FORMS),
        ("paged16", 1, SERVED_FORMS),
        ("paged16", 3, SERVED_FORMS),
        ("paged16", 3, [F32_FORM, FP8_FORM]),
        ("paged16", 3, [F32_FORM, F32_FORM]),
    ];
    for (layout, seqs, forms) in cases {
        let g = attention(u64::from(seqs), false);
        let base = pinned(Device::guess(&host()), layout, forms);
        let [on, off] = [true, false].map(|on| joined(base.clone(), on));
        for rows in [1u32, 2, 4, 5, 8, 16] {
            let mut noise = Noise(100 + u64::from(rows));
            let weights = weights(&mut noise);
            let lines = rows.div_ceil(seqs);
            let batches =
                [0, lines, 2 * lines].map(|from| Batch::new(&places(rows, seqs, from), &mut noise));
            let rules = [&on, &off].map(|dev| writers(&g, dev, rows as usize));
            assert_eq!(rules[0], ["intel_key_write", "intel_kv_write"]);
            assert_eq!(rules[1], ["append"; 3]);
            let got = run_all(&g, &on, &batches, &weights);
            let want = run_all(&g, &off, &batches, &weights);
            assert!(got == want, "{layout} {forms:?}: {rows} rows differ");
            // A changed value in one key must show.
            let mut bent = batches.clone();
            *bent[2].floats[1].last_mut().expect("keys") += 1.0;
            let bent = run_all(&g, &on, &bent, &weights);
            assert!(bent != want, "{layout}: {rows} rows hide a change");
        }
    }
}

/// A write whose launch ends before its last row.
#[derive(Debug)]
struct Short {
    write: KernelRef,
    rows: usize,
}

impl Kernel for Short {
    fn name(&self) -> &'static str {
        self.write.name()
    }

    fn source(&self) -> Source {
        self.write.source()
    }

    fn launches(&self, step: &Step) -> Vec<Launch> {
        let mut launches = self.write.launches(step);
        for launch in &mut launches {
            let Shape::Line(threads) = launch.shape else {
                panic!("{} runs over a line", self.write.name());
            };
            launch.shape = Shape::Line(threads / self.rows * (self.rows - 1));
        }
        launches
    }
}

/// A row yields to an equal next row alone.
pub fn equal_rows_yield() {
    const ROWS: usize = 9;
    let g = attention(1, false);
    let base = pinned(Device::guess(&host()), "paged16", SERVED_FORMS);
    // Row 8 repeats the row before it, then row 5.
    for (twin, wrote) in [(ROWS - 2, false), (5, true)] {
        let mut at: Vec<(u32, u32)> = (0..ROWS as u32).map(|p| (0, p)).collect();
        at[ROWS - 1] = at[twin];
        let mut noise = Noise(70 + twin as u64);
        let weights = weights(&mut noise);
        let batch = Batch::new(&at, &mut noise);
        // Row 8 never runs, so its twin's write stays visible.
        let [ours, plain] = [true, false].map(|on| {
            let mut plan = plan(&g, &joined(base.clone(), on), ROWS);
            for step in plan.steps.iter_mut().filter(|s| writes(s.rule)) {
                let write = step.kernel.clone();
                step.kernel = KernelRef::new(Short { write, rows: ROWS });
            }
            run_plans(vec![plan], std::slice::from_ref(&batch), &weights)
        });
        for (which, width) in WIDTHS.iter().enumerate() {
            let row = &ours[which][twin * width..][..*width];
            let any = row.iter().any(|b| f32::from_bits(*b) != 0.0);
            assert_eq!(any, wrote, "output {which}, row {twin}");
        }
        assert!(ours == plain, "row {twin}");
    }
}

/// The index key's norm alone.
fn norm_graph() -> Graph {
    let m = Model::new(vec![Dim::fixed(HeadDim, 128), Dim::bounded(Rows, 64)]);
    let row = port(Role::Tokens, &[128], DType::F32);
    let ins = m.entry_many(EntryKind::Forward, &[row]);
    m.finish([(Role::Logits, &normed(&m, &ins[0].scale(0.5), HeadDim))])
}

/// Kept rows equal the graph's nodes run one by one.
pub fn kept_match_nodes() {
    let g = attention(1, false);
    let base = pinned(Device::guess(&host()), "paged16", SERVED_FORMS);
    let dev = joined(base, true);
    for rows in [1usize, 2, 4, 5, 8, 16] {
        let mut noise = Noise(7 + rows as u64);
        let weights = weights(&mut noise);
        let batch = Batch::line(rows, &mut noise).rounded();
        let got = run_all(&g, &dev, std::slice::from_ref(&batch), &weights);
        let row = [batch.inputs().remove(3)];
        let normed = run(&norm_graph(), &weights[..2], 0, &row).expect("norm");
        let normed = normed[0].floats().expect("floats").to_vec();
        let half = |v: &Vec<f32>| -> Vec<f32> { v.iter().map(|x| x * 0.5).collect() };
        let raw = [half(&batch.floats[1]), half(&batch.floats[2]), normed];
        for (which, raw) in raw.iter().enumerate() {
            // Row 0 gathers the whole slot.
            let kept = &got[which][..rows * WIDTHS[which]];
            let stored = |v: &f32| round_fp8(round_bf16(*v)).to_bits();
            let want: Vec<u32> = raw.iter().map(stored).collect();
            assert!(kept == want, "output {which}, {rows} rows");
        }
        // Skipping the bf16 step must show in the index key.
        let once = raw[2].iter().map(|v| round_fp8(*v).to_bits());
        let off = got[2].iter().zip(once).filter(|(a, b)| **a != *b).count();
        assert!(rows < 4 || off > raw[2].len() / 200, "{rows} rows: {off}");
    }
}

/// One launch of many rows equals many launches of one.
pub fn rows_stand_alone() {
    let g = attention(1, false);
    let base = pinned(Device::guess(&host()), "paged16", SERVED_FORMS);
    let dev = joined(base, true);
    for rows in [2usize, 4, 5, 8, 16, 33, 64] {
        let mut noise = Noise(40 + rows as u64);
        let weights = weights(&mut noise);
        let batch = Batch::line(rows, &mut noise);
        let singles: Vec<Batch> = (0..rows).map(|r| batch.row(r)).collect();
        let whole = run_all(&g, &dev, std::slice::from_ref(&batch), &weights);
        let single = run_all(&g, &dev, &singles, &weights);
        for (which, width) in WIDTHS.iter().enumerate() {
            let last = &single[(rows - 1) * 4 + which];
            let same = whole[which][..rows * width] == last[..rows * width];
            assert!(same, "output {which}, {rows} rows");
        }
    }
}
