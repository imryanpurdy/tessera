//! Card times of FP8 listed attention, checked against the CPU.

use super::listed_fp8_gate::{B70, Site, device, graph};
use super::timed::{
    KEYS, ROWS, demote, head, hold, line, may_leave, micros, places, sizes_held, turns, users,
};
use crate::LISTED_WIDTH as WIDTH;
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{Bf16, DType, E4M3, Role};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, FP8_FORM};
use tessera_lower::{Arg, Device, Pins, Plan, Settings, Step, kept, lower};
use tessera_run_device::{Run, open};
use tessera_testkit::Noise;

const PICKS: usize = 2048;
/// Keys per page of the paged layout.
const PAGE: usize = 64;
const SCALE: f32 = 0.0625;
/// Largest gap of a full list. Lost bits give more.
const BOUND: f32 = 1e-5;
/// Few keys leave the last weight bits more visible.
const EARLY_BOUND: f32 = 4e-5;
/// Keys of the short contexts.
const SHORT: usize = 4096;
/// Prompt forms by knob, then the generic kernel.
const PROMPTS: [&str; 4] = ["tiles=1", "tiles=2", "tiles=0", "on=0"];
/// Decode rows for ordered split timing and parity.
const ORD_ROWS: [usize; 7] = [1, 16, 17, 24, 32, 51, 64];
/// Baseline and ordered split arms on the card.
const ORD_ARMS: [&str; 4] = ["order=0", "order=1", "order=1 splits=8", "order=1 splits=4"];

/// One launch: four heads a decode row, sixteen in prompts.
struct Shot {
    seqs: usize,
    rows: usize,
    heads: usize,
    live: usize,
    width: usize,
    /// Pages of one slot.
    span: usize,
    slots: Vec<u32>,
    positions: Vec<u32>,
    q: Vec<f32>,
    ids: Vec<u32>,
    /// The list ranks scores, as when serving.
    ranked: bool,
    /// Every third page lies in the host pool.
    hosted: bool,
}

/// How a reference weighs the listed values.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Weights {
    Whole,
    /// Two Bf16 parts, like the DPAS form.
    Parts,
    /// The low part is lost.
    High,
    /// The last listed key is lost.
    Short,
}

impl Weights {
    fn of(self, w: f32) -> f32 {
        let high = f32::from(Bf16::from(w));
        match self {
            Self::Parts => high + f32::from(Bf16::from(w - high)),
            Self::High => high,
            _ => w,
        }
    }
}

/// Bf16 bytes of floats.
fn narrow(values: impl Iterator<Item = f32>) -> Vec<u8> {
    values.flat_map(|x| Bf16::from(x).0.to_le_bytes()).collect()
}

/// One user's FP8 codes, sizes from 1/8 to 1.
fn codes(noise: &mut Noise, count: usize) -> Vec<u8> {
    let one = |b: u8| b & 0x87 | (4 + (b >> 3 & 15) % 3) << 3;
    let words = (0..count.div_ceil(4)).map(|_| noise.word());
    let bytes = words.flat_map(|w| w.to_le_bytes().map(one));
    bytes.take(count).collect()
}

/// A sorted list spread over the keys a row sees.
fn list(noise: &mut Noise, seen: usize) -> Vec<u32> {
    let at = |p: usize| (p * seen / PICKS) as u32;
    let one = |p: usize| at(p) + noise.word() % (at(p + 1) - at(p));
    (0..PICKS).map(one).collect()
}

/// Every key a short row sees, then the whole width.
fn padded(noise: &mut Noise, seen: usize) -> Vec<u32> {
    if seen >= PICKS {
        return list(noise, seen);
    }
    let mut ids: Vec<u32> = (0..seen as u32).collect();
    ids.resize(PICKS, SHORT as u32);
    ids
}

impl Shot {
    /// Rows from the first key on, around a list's length.
    fn early(rows: usize, ranked: bool, hosted: bool) -> Self {
        const AT: [u32; 11] = [0, 1, 15, 16, 63, 64, 127, 2046, 2047, 2048, 2049];
        let at = |r: usize| (r * 1021 % SHORT) as u32;
        let at = |r: usize| AT.get(r).copied().unwrap_or_else(|| at(r));
        let positions: Vec<u32> = (0..rows).map(at).collect();
        let mut noise = Noise(rows as u64);
        let ids = positions.iter().map(|at| *at as usize + 1);
        let ids = ids.flat_map(|seen| padded(&mut noise, seen)).collect();
        Self {
            positions,
            ids,
            ranked,
            hosted,
            ..Self::new(rows, [SHORT; 2])
        }
    }

    fn new(rows: usize, [live, width]: [usize; 2]) -> Self {
        let mut noise = Noise(rows as u64 + live as u64);
        let heads = if rows > 64 { 16 } else { 4 };
        let [slots, positions] = places(rows, live);
        // Sixteen rows in turn share a list.
        let mut ids = Vec::with_capacity(rows * PICKS);
        let mut last = Vec::new();
        for (r, at) in positions.iter().enumerate() {
            if r % 16 == 0 || users(rows) > 1 {
                last = list(&mut noise, *at as usize + 1);
            }
            ids.extend_from_slice(&last);
        }
        let q = (0..rows * heads * WIDTH).map(|_| f32::from(Bf16::from(noise.draw())));
        Self {
            seqs: users(rows),
            rows,
            heads,
            live,
            width,
            span: width / PAGE,
            slots,
            positions,
            q: q.collect(),
            ids,
            ranked: false,
            hosted: false,
        }
    }

    /// Some of the rows alone, over the same pools.
    fn rows(&self, from: usize, rows: usize) -> Self {
        let run = self.heads * WIDTH;
        Self {
            rows,
            slots: self.slots[from..][..rows].to_vec(),
            positions: self.positions[from..][..rows].to_vec(),
            q: self.q[from * run..][..rows * run].to_vec(),
            ids: self.ids[from * PICKS..][..rows * PICKS].to_vec(),
            ..*self
        }
    }

    fn site(&self) -> Site {
        Site {
            seqs: self.seqs,
            rows: self.rows,
            context: self.width,
            heads: self.heads,
            kv_heads: 1,
            picks: Some(PICKS),
            ranked: self.ranked,
            scale: SCALE,
        }
    }

    /// Four-head decode launch at `live` keys.
    fn ordered(rows: usize, [live, width]: [usize; 2], ranked: bool) -> Self {
        let mut noise = Noise(rows as u64 + live as u64);
        let seqs = if width <= SHORT {
            rows.min(32)
        } else {
            rows.min(16)
        };
        let each = rows.div_ceil(seqs);
        let slots: Vec<u32> = (0..rows).map(|r| (r % seqs) as u32).collect();
        let positions: Vec<u32> = (0..rows).map(|r| (live - each + r / seqs) as u32).collect();
        let ids = positions
            .iter()
            .flat_map(|at| padded(&mut noise, *at as usize + 1))
            .collect();
        let q = (0..rows * 4 * WIDTH).map(|_| f32::from(Bf16::from(noise.draw())));
        Self {
            seqs,
            rows,
            heads: 4,
            live,
            width,
            span: width / PAGE,
            slots,
            positions,
            q: q.collect(),
            ids,
            ranked,
            hosted: false,
        }
    }

    fn plan(&self, knob: &str) -> Plan {
        let all: Vec<String> = knob
            .split_whitespace()
            .map(|k| format!("intel_listed_fp8:{k},chip=0xe223"))
            .collect();
        self.plan_on(&device(
            B70[0],
            B70[1],
            "fp8",
            DType::Bf16,
            true,
            &all.join(" "),
        ))
    }

    fn plan_on(&self, dev: &Device) -> Plan {
        let mut g = graph(&self.site(), true, DType::Bf16);
        // Logits would be raised to f32.
        let outputs = g.entries.iter_mut().flat_map(|e| &mut e.outputs);
        outputs.for_each(|o| o.role = Role::Taps);
        let sizes = [(Seqs, self.seqs), (Rows, self.rows), (Context, self.width)];
        lower(&g, 0, &sizes.map(|(d, n)| (d, n as u64)), dev).unwrap()
    }

    /// The base page behind a slot's page.
    fn source(&self, slot: usize, page: usize) -> usize {
        (page + slot * 37) % self.span
    }

    /// A pool of reversed pages, from one user's keys.
    fn pool(&self, base: &[u8]) -> Vec<u8> {
        let bytes = PAGE * WIDTH;
        let pages = self.seqs * self.span;
        let mut out = Vec::with_capacity(pages * bytes);
        for at in (0..pages).rev() {
            let from = self.source(at / self.span, at % self.span) * bytes;
            out.extend_from_slice(&base[from..from + bytes]);
        }
        out
    }

    fn table(&self) -> Vec<u8> {
        let pages = (self.seqs * self.span) as u32;
        (0..pages).rev().flat_map(|p| p.to_le_bytes()).collect()
    }

    /// Floats of key `at` of a slot.
    fn key<'a>(&self, base: &'a [u8], slot: usize, at: usize) -> impl Iterator<Item = f32> + 'a {
        let row = self.source(slot, at / PAGE) * PAGE + at % PAGE;
        let codes = &base[row * WIDTH..][..WIDTH];
        codes.iter().map(|b| f32::from(E4M3(*b)))
    }

    /// The step's inputs. Appended rows repeat the pool.
    fn inputs(&self, base: &[Vec<u8>; 2]) -> [Tensor; 6] {
        let own = |b: &[u8]| {
            let places = self.slots.iter().zip(&self.positions);
            let keys = places.flat_map(|(s, p)| self.key(b, *s as usize, *p as usize));
            Tensor::from_bytes(vec![self.rows, 1, WIDTH], DType::Bf16, &narrow(keys))
        };
        let q = narrow(self.q.iter().copied());
        let ids = |v: &[u32]| Tensor::u32(vec![self.rows], v.to_vec());
        [
            Tensor::from_bytes(vec![self.rows, self.heads, WIDTH], DType::Bf16, &q),
            own(&base[0]),
            own(&base[1]),
            ids(&self.slots),
            ids(&self.positions),
            match self.ranked {
                true => Tensor::f32(vec![self.rows, self.width], self.scores()),
                false => Tensor::u32(vec![self.rows, PICKS], self.ids.clone()),
            },
        ]
    }

    /// Scores that rank every listed key first.
    fn scores(&self) -> Vec<f32> {
        let mut scores = vec![0.0; self.rows * self.width];
        let rows = scores.chunks_mut(self.width);
        for (row, ids) in rows.zip(self.ids.chunks(PICKS)) {
            let listed = ids.iter().filter(|i| (**i as usize) < self.width);
            listed.for_each(|i| row[*i as usize] = 1.0);
        }
        scores
    }

    /// One row's output in f32 arithmetic.
    fn reference(&self, base: &[Vec<u8>; 2], row: usize, how: Weights) -> Vec<f32> {
        let slot = self.slots[row] as usize;
        let ids = &self.ids[row * PICKS..][..PICKS];
        let live = ids.partition_point(|i| *i <= self.positions[row]);
        let ids = &ids[..live - usize::from(how == Weights::Short)];
        let rows = |b: &[u8]| -> Vec<f32> {
            let keys = ids.iter().flat_map(|i| self.key(b, slot, *i as usize));
            keys.collect()
        };
        let (k, v) = (rows(&base[0]), rows(&base[1]));
        let mut out = Vec::with_capacity(self.heads * WIDTH);
        for q in self.q[row * self.heads * WIDTH..][..self.heads * WIDTH].chunks(WIDTH) {
            let dot = |k: &[f32]| q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * SCALE;
            let scores: Vec<f32> = k.chunks(WIDTH).map(dot).collect();
            let peak = scores.iter().copied().fold(f32::MIN, f32::max);
            let weights: Vec<f32> = scores.iter().map(|s| (s - peak).exp()).collect();
            let mut sum = vec![0f32; WIDTH];
            for (w, v) in weights.iter().zip(v.chunks(WIDTH)) {
                let w = how.of(*w);
                sum.iter_mut().zip(v).for_each(|(s, v)| *s += w * v);
            }
            let mass: f32 = weights.iter().sum();
            out.extend(sum.iter().map(|s| s / mass));
        }
        out
    }

    /// Largest gap of `rows`, past the rounding of Bf16.
    fn gap(&self, base: &[Vec<u8>; 2], got: &[f32], rows: &[usize]) -> f32 {
        let run = self.heads * WIDTH;
        let check = |row: usize| {
            let want = self.reference(base, row, Weights::Whole);
            let far = got[row * run..][..run].iter().zip(&want);
            let far = far.map(|(g, w)| (g - w).abs() - w.abs() / 256.0);
            far.fold(
                0f32,
                |m, x| if x.is_nan() { f32::INFINITY } else { m.max(x) },
            )
        };
        std::thread::scope(|t| {
            let most = |part: &[usize]| part.iter().map(|r| check(*r)).fold(0f32, f32::max);
            let parts = rows.chunks(rows.len().div_ceil(16));
            let all: Vec<_> = parts.map(|p| t.spawn(move || most(p))).collect();
            let all = all.into_iter().map(|h| h.join().expect("a reference"));
            all.fold(0f32, f32::max)
        })
    }

    /// The first, middle and last row.
    fn some(&self) -> [usize; 3] {
        [0, self.rows / 2, self.rows - 1]
    }

    /// Runs once. Gives the gap of every row.
    fn off(&self, base: &[Vec<u8>; 2], plan: Plan, settings: &Settings) -> f32 {
        let mut run = self.ready(base, plan, settings);
        let inputs = self.inputs(base);
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let out = run.run(&views).expect("a run").remove(0);
        let rows: Vec<usize> = (0..self.rows).collect();
        self.gap(base, &out.view().to_f32().expect("floats"), &rows)
    }

    /// A runner whose pools hold every user's keys.
    fn ready(&self, base: &[Vec<u8>; 2], plan: Plan, settings: &Settings) -> Box<dyn Run> {
        let step = attend(&plan);
        let pools = [step.reads[1], step.reads[2]];
        let tables = [plan.table, plan.index_table];
        let mut run = open(plan, settings).unwrap();
        hold(&mut *run, self.live);
        for (slot, base) in pools.into_iter().zip(base) {
            run.held_mut().upload(slot, &self.pool(base)).unwrap();
        }
        if self.hosted {
            demote(&mut *run, &pools, &self.table(), PAGE);
            return run;
        }
        for t in tables.into_iter().flatten() {
            run.held_mut().upload(t, &self.table()).unwrap();
        }
        run
    }
}

/// The step that reads the listed keys.
fn attend(plan: &Plan) -> &Step {
    let named = |s: &&Step| s.kernel.name().contains("listed");
    plan.steps.iter().find(named).expect("listed attention")
}

/// Every form at one context, the served one elsewhere.
fn knobs(rows: usize, live: usize) -> &'static [&'static str] {
    match (rows > 64, live == KEYS[1][0]) {
        (_, false) => &PROMPTS[..1],
        (true, true) => &PROMPTS,
        (false, true) => &["tiles=1", "on=0"],
    }
}

/// Rows keep every bit when they run alone.
fn rows_agree(base: &[Vec<u8>; 2], keys: [usize; 2], settings: &Settings) {
    rows_agree_shot(&Shot::new(64, keys), base, settings, PROMPTS[0]);
}

/// Rows of `all` keep bits under `knob`.
fn rows_agree_shot(all: &Shot, base: &[Vec<u8>; 2], settings: &Settings, knob: &str) {
    let bits = |shot: &Shot| -> Vec<u32> {
        let mut run = shot.ready(base, shot.plan(knob), settings);
        let inputs = shot.inputs(base);
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let out = run.run(&views).expect("a run").remove(0);
        let out = out.view().to_f32().expect("floats");
        out.iter().map(|x| x.to_bits()).collect()
    };
    let want = bits(all);
    let run = all.heads * WIDTH;
    for (from, rows) in [(0, 1), (5, 4), (20, 16), (16, 32)] {
        let got = bits(&all.rows(from, rows));
        let same = got[..] == want[from * run..][..rows * run];
        assert!(same, "{rows} rows from {from} change bits, {knob}");
    }
}

/// The same pools and reference, against the host's kernels.
pub fn listed_on_host() {
    let pins = Pins {
        kept: FP8_FORM,
        ..Pins::all(BF16_FORM)
    };
    let mut dev = Device::default().pinned(pins);
    dev.kept = kept::named("paged").expect("a paged layout");
    let mut noise = Noise(5);
    let base = [(); 2].map(|()| codes(&mut noise, SHORT * WIDTH));
    let host = Settings::default();
    for rows in [4, 16] {
        let shot = Shot::new(rows, [4000, SHORT]);
        let far = shot.off(&base, shot.plan_on(&dev), &host);
        assert!(far < BOUND, "{rows} rows: off by {far:e}");
    }
    for (rows, ranked) in [(16, false), (16, true), (65, true)] {
        let shot = Shot::early(rows, ranked, false);
        let far = shot.off(&base, shot.plan_on(&dev), &host);
        assert!(far < BOUND, "{rows} early rows: off by {far:e}");
    }
}

/// The bounds pass the DPAS form, but no lost part.
pub fn listed_bounds() {
    let mut noise = Noise(4);
    let base = [(); 2].map(|()| codes(&mut noise, SHORT * WIDTH));
    let far = |shot: &Shot, rows: &[usize], how: Weights| {
        let run = shot.heads * WIDTH;
        let mut got = vec![0.0; shot.rows * run];
        for row in rows {
            let all = shot.reference(&base, *row, how);
            let all = all.into_iter().map(|x| f32::from(Bf16::from(x)));
            got[row * run..][..run]
                .iter_mut()
                .zip(all)
                .for_each(|(g, x)| *g = x);
        }
        shot.gap(&base, &got, rows)
    };
    let full = Shot::new(65, [SHORT; 2]);
    for (how, passes) in [
        (Weights::Parts, true),
        (Weights::High, false),
        (Weights::Short, false),
    ] {
        let gap = far(&full, &full.some(), how);
        println!("{how:?}: off by {gap:e}");
        assert_eq!(gap < BOUND, passes, "{how:?}: {gap:e}");
    }
    let early = Shot::early(65, true, false);
    let rows: Vec<usize> = (0..65).collect();
    let gap = far(&early, &rows, Weights::Parts);
    println!("early rows: off by {gap:e}");
    assert!(gap < EARLY_BOUND / 2.0, "{gap:e}");
}

/// Launches of early rows: users, drafts, then every prompt form.
const EARLY: [(usize, &str); 7] = [
    (16, "tiles=1"),
    (64, "tiles=1"),
    (16, "order=1"),
    (64, "order=1"),
    (128, "tiles=1"),
    (128, "tiles=2"),
    (128, "tiles=0"),
];

/// Rows with fewer visible keys than picks.
pub fn early_on_card(settings: &Settings, hosted: bool) {
    let mut noise = Noise(6);
    let base = [(); 2].map(|()| codes(&mut noise, SHORT * WIDTH));
    let mut faults = Vec::new();
    for (rows, knob) in EARLY {
        for ranked in [false, true] {
            let shot = Shot::early(rows, ranked, hosted);
            let far = shot.off(&base, shot.plan(knob), settings);
            let what = format!("{rows} rows {knob}, ranked {ranked}, hosted {hosted}");
            println!("{what}: off by {far:.1e}");
            if far >= EARLY_BOUND {
                faults.push(format!("{what}: {far:e}"));
            }
        }
    }
    assert!(faults.is_empty(), "{faults:#?}");
}

/// Checks that early rows run and their pages may leave.
fn early_plans() {
    for (rows, knob) in EARLY {
        for ranked in [false, true] {
            let plan = Shot::early(rows, ranked, true).plan(knob);
            sizes_held(&plan, SHORT);
            let step = attend(&plan);
            assert!(step.kernel.name().starts_with("intel_listed_fp8"));
            let lists = Arg::count(1 + usize::from(ranked));
            assert_eq!(step.launches()[0].args[18], lists, "{rows} rows {knob}");
            assert!(may_leave(&plan, step.reads[1], PAGE) && may_leave(&plan, step.reads[2], PAGE));
        }
    }
}

/// Checks ordered split plans for card rows.
fn ordered_plans() {
    for (keys, ranked) in [([160, SHORT], true), ([32_768, 32_768], false)] {
        for rows in ORD_ROWS {
            for knob in ORD_ARMS {
                let plan = Shot::ordered(rows, keys, ranked).plan(knob);
                sizes_held(&plan, keys[0]);
                let name = attend(&plan).kernel.name();
                assert!(
                    name.starts_with("intel_listed_fp8_split"),
                    "{rows} rows {knob}: {name}"
                );
            }
        }
    }
}

/// The kernels of each case, by launch.
pub fn listed_plans() {
    early_plans();
    ordered_plans();
    for keys in KEYS {
        for rows in ROWS {
            for knob in knobs(rows, keys[0]) {
                let plan = Shot::new(rows.min(128), keys).plan(knob);
                sizes_held(&plan, keys[0]);
                let want = match (*knob, rows > 64) {
                    ("on=0", _) => "listed",
                    ("tiles=0", _) => "intel_listed_fp8_fill",
                    (_, true) => "intel_listed_fp8_tiles",
                    (_, false) => "intel_listed_fp8_split",
                };
                let name = attend(&plan).kernel.name();
                assert!(name.starts_with(want), "{rows} rows {knob}: {name}");
            }
        }
    }
}

/// Times ordered splits at 1 to 64 rows.
pub fn ordered_on_card(settings: &Settings) {
    let mut faults = Vec::new();
    for (label, keys, ranked, bound) in [
        ("ordered 160 keys (window)", [160, SHORT], true, EARLY_BOUND),
        (
            "ordered 32768 keys (listed)",
            [32_768, 32_768],
            false,
            BOUND,
        ),
    ] {
        let mut noise = Noise(keys[0] as u64 + 17);
        let base = [(); 2].map(|()| codes(&mut noise, keys[1] * WIDTH));
        let mut times = vec![Vec::new(); ORD_ARMS.len()];
        let mut gaps = vec![Vec::new(); ORD_ARMS.len()];
        head(label, &ORD_ROWS);
        for rows in ORD_ROWS {
            let shot = Shot::ordered(rows, keys, ranked);
            let inputs = shot.inputs(&base);
            let mut arms: Vec<_> = ORD_ARMS
                .iter()
                .map(|k| shot.ready(&base, shot.plan(k), settings))
                .collect();
            let us = turns(&mut arms, &inputs, &["intel_listed"]);
            for (i, run) in arms.iter().enumerate() {
                let out = run.read(run.plan().outputs[0].slot).expect("an output");
                let got = out.view().to_f32().expect("floats");
                let far = shot.gap(&base, &got, &shot.some());
                times[i].push(us[i]);
                gaps[i].push(f64::from(far) * 1e6);
                if far >= bound {
                    faults.push(format!("{label} {rows}r {}: {far:e}", ORD_ARMS[i]));
                }
            }
        }
        for (i, knob) in ORD_ARMS.iter().enumerate() {
            line(knob, &times[i]);
            line("  gap to the CPU, millionths", &gaps[i]);
        }
        let all = Shot::ordered(64, keys, ranked);
        for knob in &ORD_ARMS[1..] {
            rows_agree_shot(&all, &base, settings, knob);
        }
    }
    assert!(faults.is_empty(), "{faults:#?}");
}

/// Microseconds of one launch, and the gap of three rows.
fn timed(shot: &Shot, base: &[Vec<u8>; 2], knob: &str, settings: &Settings) -> [f64; 2] {
    let mut run = shot.ready(base, shot.plan(knob), settings);
    let us = micros(&mut *run, &shot.inputs(base), &["intel_listed", "listed"]);
    let out = run.plan().outputs[0].slot;
    let got = run.read(out).expect("an output");
    let got = got.view().to_f32().expect("floats");
    [us, f64::from(shot.gap(base, &got, &shot.some()))]
}

/// Times each form at every size, and checks three rows.
pub fn listed_on_card(settings: &Settings) {
    let mut faults = Vec::new();
    for keys in KEYS {
        let mut noise = Noise(keys[0] as u64);
        let base = [(); 2].map(|()| codes(&mut noise, keys[1] * WIDTH));
        for (what, sizes) in [("listed attention, 4 heads", 0..4), ("16 heads", 4..9)] {
            head(what, &ROWS[sizes.clone()]);
            for knob in knobs(ROWS[sizes.start], keys[0]) {
                let rows = ROWS[sizes.clone()].iter();
                let seen = rows.map(|r| timed(&Shot::new(*r, keys), &base, knob, settings));
                let seen: Vec<[f64; 2]> = seen.collect();
                let of = |i: usize| -> Vec<f64> { seen.iter().map(|s| s[i]).collect() };
                line(&format!("{} keys {knob}", keys[0]), &of(0));
                let gaps: Vec<f64> = of(1).iter().map(|g| g * 1e6).collect();
                line("  gap to the CPU, millionths", &gaps);
                // The shared kernel is no work of this rule.
                if *knob != "on=0" && of(1).iter().any(|g| *g >= f64::from(BOUND)) {
                    faults.push(format!("{} keys {knob}, {what}", keys[0]));
                }
            }
        }
        if keys == KEYS[1] {
            rows_agree(&base, keys, settings);
        }
    }
    assert!(faults.is_empty(), "{faults:#?}");
}
