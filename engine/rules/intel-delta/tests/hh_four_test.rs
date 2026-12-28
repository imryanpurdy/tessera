//! Gates and card tests for additions of four rows.

use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Instant;

use tessera_gpukit::testing;
use tessera_intel_delta::testutil::{hh_decode, hh_exact, hh_four, intel_settings, report_card};
use tessera_interp::Tensor;
use tessera_lower::Plan;
use tessera_rules as _;
use tessera_run::Run;
use tessera_run_device::open;
use tessera_testkit::x_pair_of;

/// Rows of one launch on the card.
const CARD: [usize; 4] = [64, 65, 512, 2048];

/// Rows, and CUDA's modelled errors: state, unrounded answers.
const CARRIED: [(usize, [f64; 2]); 4] = [
    (65, [1.41e-7, 1.53e-7]),
    (512, [2.78e-7, 2.85e-7]),
    (2048, [4.56e-7, 4.40e-7]),
    (4096, [6.24e-7, 4.94e-7]),
];

/// Rows of the card's launch with mixed slots.
const RAGGED: usize = 150;

/// A label, its kernel's name and its knob.
type Arm = (&'static str, &'static str, &'static str);

const DECODE: Arm = ("decode", "intel_delta_hh_decode", "intel_delta_hh:run=0");
const FOURS: Arm = ("fours", "intel_delta_hh_fours_run", "intel_delta_hh:run=1");

/// A label, rows, and each row's slot of sixteen.
type Share = (&'static str, usize, fn(usize) -> usize);

/// How prompts and streams share a launch when served.
const SHARES: [Share; 10] = [
    ("one prompt", 2048, |_| 0),
    ("one prompt in slot 5", 2048, |_| 5),
    ("a prompt and 15 streams", 2048, |r| {
        // Slot 9 has the prompt, the others four rows each.
        let stream = r.saturating_sub(1988) / 4;
        if r < 1988 {
            9
        } else {
            stream + usize::from(stream >= 9)
        }
    }),
    ("two prompts", 2048, |r| r / 1024 * 7),
    ("three prompts", 2048, |r| r / 683 * 5),
    ("four prompts", 2048, |r| r / 512 * 3),
    ("sixteen prompts", 2048, |r| r / 128),
    ("sixteen streams", 64, |r| r / 4),
    ("a short prompt", 512, |_| 3),
    ("one prompt, twice the rows", 4096, |_| 0),
];

/// Recurrences in a row of the second timed plan.
const LAYERS: u32 = 8;

/// Seconds after which the mixtures' test starts nothing new.
const CLOCK: u64 = 180;

/// Whole passes to time, after two that warm up.
const PASSES: usize = 11;

#[test]
fn fours_gates() {
    hh_four::lower_gate();
    hh_four::ocloc_gate();
}

#[test]
fn fade_errors() {
    hh_four::fade_gate();
}

#[test]
fn short_slots_agree() {
    hh_exact::agree_gate();
}

#[test]
fn list_words() {
    hh_exact::list_gate();
}

#[test]
fn shared_walks() {
    hh_exact::shared_gate();
}

#[test]
fn fours_errors() {
    hh_exact::errors_gate(3);
}

#[test]
fn fours_errors_two() {
    hh_exact::errors_gate(2);
}

/// All rows' inputs: row 0 alone, the rest one chain.
struct Feed {
    floats: [Vec<f32>; 5],
    /// Slots, then positions.
    ids: [Vec<u32>; 2],
    label: &'static str,
}

impl Feed {
    fn new(rows: usize) -> Self {
        let (q, k, v, d, r, ..) = hh_decode::hh_card_inputs(rows, 8101);
        Self {
            floats: [q, k, v, d, r],
            ids: [
                (0..rows).map(|r| u32::from(r > 0)).collect(),
                (0..rows as u32).map(|r| r.saturating_sub(1)).collect(),
            ],
            label: "",
        }
    }

    /// Mixed slots, repeated positions, and restarts.
    fn ragged(rows: usize) -> Self {
        let mut feed = Self::new(rows);
        feed.ids = hh_four::ragged(rows).into();
        feed.label = " ragged";
        feed
    }

    /// One chain with small gates and each head's own decay.
    fn standing(rows: usize) -> Self {
        let mut feed = Self::new(rows);
        let decays = [-6.68e-7f32, -4.41e-4, -1.17e-3, -1e-2, -0.2, -9.0];
        feed.floats[3] = decays.repeat(rows);
        feed.floats[4].iter_mut().for_each(|g| *g *= 0.05);
        feed.ids = [vec![1; rows], (0..rows as u32).collect()];
        feed.label = " standing";
        feed
    }

    /// Each row twice: for slot 1, then for slot 3.
    fn doubled(&self) -> Self {
        let rows = self.ids[0].len();
        let twice = |vals: &Vec<f32>| -> Vec<f32> {
            let row = |c: &[f32]| c.repeat(2);
            vals.chunks(vals.len() / rows).flat_map(row).collect()
        };
        Self {
            floats: self.floats.each_ref().map(twice),
            ids: [
                [1, 3].repeat(rows),
                self.ids[1].iter().flat_map(|&p| [p, p]).collect(),
            ],
            label: " doubled",
        }
    }

    /// Rows `at`, with gates in the plan's form.
    fn rows(&self, at: Range<usize>, gates: bool) -> Vec<Tensor> {
        let n = at.len();
        let shapes = [
            vec![n, 3, 128],
            vec![n, 3, 3, 128],
            vec![n, 6, 3, 64],
            vec![n, 6],
            vec![n, 6, 3],
        ];
        let mut ins = Vec::new();
        for (i, (shape, vals)) in shapes.into_iter().zip(&self.floats).enumerate() {
            let width: usize = shape[1..].iter().product();
            let cut = vals[at.start * width..at.end * width].to_vec();
            ins.push(x_pair_of(shape, cut, i < 3 || gates).1);
        }
        for vals in &self.ids {
            ins.push(Tensor::u32(vec![n], vals[at.clone()].to_vec()));
        }
        ins
    }
}

/// Each arm's plan holds its own kernel.
#[test]
fn card_plans() {
    for rows in CARD.into_iter().chain([RAGGED]) {
        for (tag, name, knob) in [DECODE, FOURS] {
            let plan = hh_four::card_plan(rows, knob);
            let took = plan.steps.iter().any(|s| s.kernel.name() == name);
            assert!(took, "{tag} at {rows} rows");
        }
    }
    let (_, name, knob) = FOURS;
    for (rows, _) in CARRIED {
        hh_four::answers_gate(rows, knob, name);
        let plan = hh_four::card_plan(rows, knob);
        assert!(hh_exact::gathered(&plan).is_some(), "{rows} rows");
    }
    for (label, rows, _) in SHARES {
        let plan = hh_four::card_slots(16, rows, knob, LAYERS);
        let walks = plan.steps.iter().filter(|s| s.kernel.name() == name);
        assert_eq!(walks.count(), LAYERS as usize, "{label}");
    }
}

/// Rows by four must start on 16 bytes.
#[test]
fn list_starts() {
    let plan = hh_four::card_plan(512, FOURS.2);
    let mut steps = plan.steps.iter();
    let list = steps.find(|s| s.kernel.name() == "intel_delta_hh_fours");
    let starts = |buffer: usize, at: usize| {
        let mut step = list.expect("the list").clone();
        let slot = step.reads.get_mut(buffer).unwrap_or(&mut step.write);
        slot.offset = at;
        catch_unwind(AssertUnwindSafe(|| step.launches())).is_ok()
    };
    for buffer in 0..3 {
        assert!(starts(buffer, 48), "buffer {buffer} on 16 bytes");
        assert!(!starts(buffer, 56), "buffer {buffer} between them");
    }
}

/// The steps of the rule that holds kernel `name`.
fn steps_of(plan: &Plan, name: &str) -> Option<Vec<(usize, String)>> {
    let mut steps = plan.steps.iter();
    let rule = steps.find(|s| s.kernel.name() == name)?.rule;
    let steps = plan.steps.iter().enumerate();
    let own = steps.filter(|(_, s)| s.rule == rule);
    Some(own.map(|(i, s)| (i, s.kernel.name().into())).collect())
}

/// Feeds all rows, `piece` a launch: answers, then the state.
fn fed(plan: Plan, feed: &Feed, piece: usize) -> ([Vec<u8>; 2], Box<dyn Run>) {
    let (kept, gates) = (plan.kept[0].1, plan.inputs[3].form.name() == "bf16");
    let mut dev = open(plan, &intel_settings()).unwrap();
    let mut out = Vec::new();
    for start in (0..feed.ids[0].len()).step_by(piece) {
        let ins = feed.rows(start..start + piece, gates);
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        out.extend_from_slice(dev.run(&views).unwrap().remove(0).bytes());
    }
    let mut state = vec![0u8; kept.bytes()];
    dev.held().download(kept, 0, &mut state).unwrap();
    ([out, state], dev)
}

/// Answers and state, with the rule's times printed.
fn card_run(feed: &Feed, piece: usize, (tag, name, knob): Arm) -> [Vec<u8>; 2] {
    let rows = feed.ids[0].len();
    let plan = hh_four::card_plan(piece, knob);
    // Every launch of the rule counts, the gathering too.
    let took = steps_of(&plan, name).expect("its kernel");
    let (bits, mut dev) = fed(plan, feed, piece);
    let (mut secs, mut parts) = (0.0, Vec::new());
    for (step, name) in took {
        dev.repeat(step, 5).unwrap();
        let one = dev.repeat(step, 50).unwrap();
        parts.push(format!("{name} {:.0}", one * 1e6));
        secs += one;
    }
    let told = format!("hh {tag}{} rows={rows}", feed.label);
    println!("{told}, us repeated: {}", parts.join(", "));
    report_card(&told, bits[0].len() * 9, secs);
    bits
}

/// Each kernel's median microseconds a launch, in whole passes.
fn whole_passes(dev: &mut dyn Run, ins: &[Tensor], names: &[String]) -> Vec<f64> {
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    let mut took = vec![Vec::new(); names.len()];
    dev.profiling(true);
    for pass in 0..PASSES + 2 {
        dev.run(&views).unwrap();
        let spent = dev.take_profile().expect("a profile").spent;
        for (name, all) in names.iter().zip(&mut took).filter(|_| pass >= 2) {
            let own = |n: &str| n.split(' ').next() == Some(name.as_str());
            let own = spent.iter().filter(|(n, _)| own(n)).map(|(_, s)| s);
            let (secs, count) = own.fold((0.0, 0), |a, s| (a.0 + s.seconds, a.1 + s.count));
            all.push(secs * 1e6 / count as f64);
        }
    }
    dev.profiling(false);
    let middle = |mut all: Vec<f64>| {
        all.sort_by(f64::total_cmp);
        all[PASSES / 2]
    };
    took.into_iter().map(middle).collect()
}

/// Each share of a launch: its time and bits.
#[test]
fn walks_on_card() {
    if !testing::intel_requested() {
        println!("skipped without a card");
        return;
    }
    testing::require_gpu();
    let (mut wrong, mut late, begun) = (Vec::new(), Vec::new(), Instant::now());
    for (label, rows, slot) in SHARES {
        if begun.elapsed().as_secs() > CLOCK {
            late.push(label);
            continue;
        }
        let mut feed = Feed::standing(rows);
        let mut next = [0u32; 16];
        for r in 0..rows {
            let s = slot(r);
            (feed.ids[0][r], feed.ids[1][r]) = (s as u32, next[s]);
            next[s] += 1;
        }
        // Cores share the walks anew in each pass.
        let mut passes = (0..2).map(|_| share_pass(&feed, label));
        if passes.next() != passes.next() {
            wrong.push(label);
        }
    }
    assert!(wrong.is_empty(), "other bits: {wrong:?}");
    assert!(late.is_empty(), "no time left for {late:?}");
}

/// Times one share, then returns its answers and states.
fn share_pass(feed: &Feed, label: &str) -> Vec<Vec<u8>> {
    let (rows, (tag, name, knob)) = (feed.ids[0].len(), FOURS);
    let plan = hh_four::card_slots(16, rows, knob, LAYERS);
    let gates = plan.inputs[3].form.name() == "bf16";
    let states: Vec<_> = plan.kept.iter().map(|k| k.1).collect();
    let own = steps_of(&plan, name).expect("its kernel");
    let mut names: Vec<String> = own.into_iter().map(|(_, name)| name).collect();
    names.sort();
    names.dedup();
    let mut dev = open(plan, &intel_settings()).unwrap();
    let ins = feed.rows(0..rows, gates);
    let times = whole_passes(&mut *dev, &ins, &names);
    let shown = names.iter().zip(times).map(|(n, t)| format!(" {n} {t:.0}"));
    let shown: String = shown.collect();
    println!("hh walks, {label}, rows={rows} {tag}, us each:{shown}");
    // A walk left out shows in the state.
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    let outs = dev.run(&views).unwrap();
    let mut all: Vec<Vec<u8>> = outs.iter().map(|o| o.bytes().to_vec()).collect();
    for kept in states {
        let mut state = vec![0u8; kept.bytes()];
        dev.held().download(kept, 0, &mut state).unwrap();
        all.push(state);
    }
    all
}

/// Little-endian floats of downloaded bytes.
fn floats(bytes: &[u8]) -> Vec<f32> {
    let word = |b: &[u8]| f32::from_le_bytes(b.try_into().unwrap());
    bytes.chunks(4).map(word).collect()
}

/// The feed's recurrence in F64, on the vectors as gathered.
fn card_exact(feed: &Feed) -> Vec<hh_exact::Exact> {
    let rows = feed.ids[0].len();
    let plan = hh_four::card_plan(rows, FOURS.2);
    let slot = hh_exact::gathered(&plan).expect("the gathered inputs");
    let half = plan.inputs[3].form.name() == "bf16";
    let mut dev = open(plan, &intel_settings()).unwrap();
    let ins = feed.rows(0..rows, half);
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    dev.run(&views).unwrap();
    let mut bytes = vec![0u8; slot.bytes()];
    dev.held().download(slot, 0, &mut bytes).unwrap();
    let seen = |i: usize, half: bool| {
        let vals = feed.floats[i].clone();
        x_pair_of(vec![vals.len()], vals, half).0
    };
    let (values, decays, gates) = (seen(2, true), seen(3, half), seen(4, half));
    let chain = hh_exact::Chain {
        chunks: &floats(&bytes),
        values: values.floats().unwrap(),
        decays: decays.floats().unwrap(),
        gates: gates.floats().unwrap(),
    };
    hh_exact::card_exact(chain, rows)
}

/// Answers before their rounding: rounded once, they are `served`?
fn unrounded(feed: &Feed, (_, _, knob): Arm, served: &[Vec<u8>; 2]) -> (Vec<f32>, bool) {
    let rows = feed.ids[0].len();
    let ([full, state], _) = fed(hh_four::card_plan_f32(rows, knob), feed, rows);
    let full = floats(&full);
    let once = x_pair_of(vec![full.len()], full.clone(), true).0;
    let same = once.bytes() == served[0] && state == served[1];
    (full, same)
}

/// Rows by four: few rows, time, error, shared launches.
#[test]
fn fours_on_card() {
    if !testing::intel_requested() {
        println!("skipped without a card");
        return;
    }
    testing::require_gpu();
    // Slots with few rows keep the decode kernel's bits.
    let feed = Feed::ragged(RAGGED);
    let want = card_run(&feed, RAGGED, DECODE);
    assert!(card_run(&feed, RAGGED, FOURS) == want, "few rows a slot");
    let mut wrong = Vec::new();
    for (rows, cuda) in CARRIED {
        let feed = Feed::standing(rows);
        let exact = card_exact(&feed);
        for arm in [DECODE, FOURS] {
            let served = card_run(&feed, rows, arm);
            let (full, same) = unrounded(&feed, arm, &served);
            if !same {
                wrong.push(format!("{} rows={rows}: other answers", arm.0));
            }
            let errors = hh_exact::card_errors(&exact, &floats(&served[1]), &full);
            for (what, (errors, cuda)) in ["state", "answers"].iter().zip(errors.iter().zip(cuda)) {
                let shown: Vec<String> = errors.iter().map(|e| format!("{e:.1e}")).collect();
                let share = errors.iter().fold(0.0, |a: f64, b| a.max(*b)) / cuda;
                let told = format!("hh {} rows={rows}: {what} errors {shown:?}", arm.0);
                println!("{told}, {share:.2} of CUDA's worst");
                // Each head apart: `max` would drop a NaN.
                let within = errors.iter().all(|e| *e <= cuda);
                if !within && arm.0 == FOURS.0 {
                    wrong.push(told);
                }
            }
        }
        if rows <= 2048 {
            company(&feed, FOURS);
        }
    }
    assert!(
        wrong.is_empty(),
        "worse than CUDA, or other bits: {wrong:?}"
    );
}

/// A slot's bits stay when another shares the launch.
fn company(feed: &Feed, arm: Arm) {
    let rows = feed.ids[0].len();
    let alone = card_run(feed, rows, arm);
    let both = card_run(&feed.doubled(), 2 * rows, arm);
    let row = alone[0].len() / rows;
    for (r, want) in alone[0].chunks(row).enumerate() {
        let got = &both[0][2 * r * row..][..2 * row];
        assert!(got == [want, want].concat(), "{}: row {r} of {rows}", arm.0);
    }
    let slot = alone[1].len() / 4;
    for s in [1, 3] {
        let got = &both[1][s * slot..][..slot];
        let same = got == &alone[1][slot..2 * slot];
        assert!(same, "{}: slot {s}, {rows} rows", arm.0);
    }
}
