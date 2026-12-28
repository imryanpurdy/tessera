//! Bits and times of the prompts' tile kernel on cards.

use std::collections::BTreeSet;
use std::f64::consts::TAU;

use tessera_gpukit::testing;
use tessera_graph::DType;
use tessera_intel_relu2::testutil::live::lined;
use tessera_intel_relu2::testutil::prefill::picked_graph;
use tessera_intel_relu2::testutil::tile::{
    Fed, Side, TOP, both_graph, every_mid, four_cards, last_text, mid_outputs, sheets_graph, steps,
    stream, tile_plan, try_plan,
};
use tessera_interp::{Tensor, run};
use tessera_lower::{Backend, Pick, Plan, Settings};
use tessera_rules as _;
use tessera_run::Run;
use tessera_run_device::open;

/// Token rows of a launch, and the most of them.
const ROWS: [usize; 6] = [64, 256, 512, 1024, 2048, MOST];
const MOST: usize = 4096;

/// Weights that take turns, so none is still cached.
const SHEETS: usize = 3;

/// Seconds of work that raise the clock, then timed turns.
const WARM: f64 = 0.03;
const TURNS: usize = 5;

/// Ways to cut the work, the older kernel first.
const CUTS: [(&str, &str); 3] = [
    ("older", "tile=0"),
    ("tile", "tile=1"),
    ("32", "tile=1 tile_rows=32"),
];

/// Ways to compute both products, the older kernel first.
const BOTH: [(&str, &str); 3] = [("older", "tile=0"), ("two", "tile=1"), ("one", "tile=2")];

/// Both products with the second's experts in lines, from 17 rows.
const LINED: [&str; 2] = [
    "tile=2 live_max_rows=16 line_near=1",
    "tile=2 live_max_rows=16 line_near=0",
];

/// The knobs of one cut in full, from 17 rows on.
fn knobs(short: &str) -> String {
    let each = ["min_rows=161"].into_iter().chain(short.split_whitespace());
    let full: Vec<_> = each
        .map(|k| match k.starts_with("live") {
            true => format!("intel_picked_mxfp4:{k}"),
            false => format!("intel_picked_mxfp4:pf_{k}"),
        })
        .collect();
    full.join(" ")
}

/// How the picks of a launch spread over the experts.
#[derive(Clone, Copy, Debug)]
enum Spread {
    /// Ten experts a token, as uneven as in text.
    Uneven,
    /// The same, as in a model's middle layers.
    Middle,
    /// The same number of rows for every expert.
    Even,
}

impl Spread {
    fn ids(self, toks: usize, count: usize) -> Vec<u32> {
        let mut draw = stream(11);
        let mut unit = || (draw() % (1 << 24)) as f64 / f64::from(1 << 24) + 1e-9;
        let spread = if matches!(self, Self::Middle) {
            2.5
        } else {
            1.0
        };
        // How much each expert is used, normal in logarithms.
        let use_of: Vec<f64> = (0..count)
            .map(|_| (spread * (-2.0 * unit().ln()).sqrt() * (TAU * unit()).cos()).exp())
            .collect();
        let mut ids = Vec::with_capacity(toks * TOP);
        for tok in 0..toks {
            if matches!(self, Self::Even) {
                ids.extend((0..TOP).map(|i| ((tok * TOP + i) * 181 % count) as u32));
                continue;
            }
            // The largest of weight-biased random keys, no expert twice.
            let mut keys: Vec<(f64, u32)> = (use_of.iter().zip(0..))
                .map(|(u, id)| (-unit().ln() / u, id))
                .collect();
            keys.select_nth_unstable_by(TOP, |a, b| a.0.total_cmp(&b.0));
            ids.extend(keys[..TOP].iter().map(|k| k.1));
        }
        ids
    }
}

/// A plan, with the second product's experts maybe in lines.
fn plan_of(graph: &tessera_graph::Graph, rows: usize, short: &str, lines: bool) -> Plan {
    let forms: &[_] = if lines {
        &[("*then*", "mxfp4_lines")]
    } else {
        &[]
    };
    try_plan(graph, rows, &knobs(short), forms).expect("a plan")
}

/// One side whose weights stay on the card.
struct Bench {
    run: Box<dyn Run>,
    side: Side,
    sheets: usize,
    graph: tessera_graph::Graph,
    lines: bool,
}

impl Bench {
    fn open(side: Side, rows: usize, sheets: Vec<Vec<u8>>) -> Self {
        let graph = sheets_graph(&side, rows, sheets.len());
        Self::load(side, graph, rows, &sheets, sheets.len(), false)
    }

    /// Both products. The first half of `sheets` is `up`'s.
    fn both(sides: &[Side; 2], toks: usize, mut sheets: Vec<Vec<u8>>) -> Self {
        let pairs = sheets.len() / 2;
        let graph = both_graph(sides, toks, pairs);
        let [up, down] = sides;
        if down.lines {
            for w in &mut sheets[pairs..] {
                *w = lined([down.n, down.k], w);
            }
        }
        Self::load(*up, graph, toks, &sheets, pairs, down.lines)
    }

    fn load(
        side: Side,
        graph: tessera_graph::Graph,
        rows: usize,
        weights: &[Vec<u8>],
        sheets: usize,
        lines: bool,
    ) -> Self {
        let settings = Settings {
            backend: Pick::Gpu(Backend::Intel),
            ..Settings::default()
        };
        let first = if lines { LINED[0] } else { "tile=0" };
        let plan = plan_of(&graph, rows, first, lines);
        let mut run = open(plan, &settings).expect("a runner");
        for (at, w) in (0..).zip(weights) {
            run.load_packed(at, w).expect("weights");
        }
        Self {
            run,
            side,
            sheets,
            graph,
            lines,
        }
    }

    /// Takes up a launch size and its inputs.
    fn take(&mut self, short: &str, x: &[u8], ids: &[u32]) -> Plan {
        let rows = ids.len() / self.side.repeat();
        let plan = plan_of(&self.graph, rows, short, self.lines);
        self.run.replan(&plan).expect("a plan");
        let fed = tensors(&self.side, x, ids);
        self.run
            .feed_skip(&[fed[0].view(), fed[1].view()], &[false; 2])
            .expect("inputs");
        plan
    }

    /// The outputs of one launch, sheet by sheet.
    fn outputs(&mut self, short: &str, x: &[u8], ids: &[u32]) -> Vec<Vec<u16>> {
        let plan = self.take(short, x, ids);
        self.run.submit(0..plan.steps.len()).expect("a launch");
        let read = |slot| {
            let got = self.run.read(slot).expect("outputs");
            halves(&got)
        };
        plan.outputs.iter().map(|o| o.slot).map(read).collect()
    }

    /// Median microseconds of one launch, and of one grouping.
    fn time(&mut self, short: &str, x: &[u8], ids: &[u32]) -> [f64; 2] {
        let plan = self.take(short, x, ids);
        self.run.profiling(true);
        let (mut took, mut busy) = ([Vec::new(), Vec::new()], 0.0);
        while took[0].len() < TURNS {
            self.run.submit(0..plan.steps.len()).expect("a launch");
            let spent = self.run.take_profile().expect("a profile").spent;
            let sum = |group: bool| -> f64 {
                let ours = |key: &&String| key.contains("intel_mxfp4");
                let keys = spent.keys().filter(ours);
                let keys = keys.filter(|key| key.contains("intel_mxfp4_group") == group);
                keys.map(|key| spent[key].seconds).sum()
            };
            let [ours, group] = [false, true].map(sum);
            if busy > WARM {
                took[0].push(ours * 1e6 / self.sheets as f64);
                took[1].push(group * 1e6);
            }
            busy += ours + group;
        }
        self.run.profiling(false);
        took.map(|mut t| {
            t.sort_unstable_by(f64::total_cmp);
            t[TURNS / 2]
        })
    }
}

/// The inputs of a launch in the graph's shapes.
fn tensors(side: &Side, x: &[u8], ids: &[u32]) -> [Tensor; 2] {
    let rows = ids.len() / side.repeat();
    let mut dims = vec![rows, side.k];
    if !side.up {
        dims.insert(1, 1);
    }
    let x = Tensor::from_bytes(dims, DType::Bf16, &x[..2 * rows * side.k]);
    [x, Tensor::u32(vec![rows, side.repeat()], ids.to_vec())]
}

/// The BF16 bits of an output that a read widened.
fn halves(got: &Tensor) -> Vec<u16> {
    let wide = got.view().to_f32().expect("floats");
    wide.iter().map(|v| (v.to_bits() >> 16) as u16).collect()
}

fn name(side: &Side) -> &'static str {
    if side.up { "up" } else { "down" }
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

fn bytes(x: &[u16]) -> Vec<u8> {
    x.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Random inputs. Seven in eight of `down` are zero.
fn inputs(side: &Side, rows: usize) -> Vec<u16> {
    let mut draw = stream(3);
    let real = |word: u64| {
        let v = ((word % 255) as f32 - 127.0) / 64.0;
        if side.up || word >> 20 & 7 == 0 {
            v
        } else {
            0.0
        }
    };
    (0..rows * side.k)
        .map(|_| (real(draw()).to_bits() >> 16) as u16)
        .collect()
}

/// Prints differences. Counts values more than `units` apart.
fn differ(got: &[u16], want: &[u16], n: usize, units: u16, what: &str) -> usize {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let set = got.iter().filter(|v| **v & 0x7fff != 0).count();
    let apart = |i: &usize| got[*i].abs_diff(want[*i]);
    let near = (0..got.len()).filter(|i| (1..=units).contains(&apart(i)));
    let far: Vec<_> = (0..got.len()).filter(|i| apart(i) > units).collect();
    println!(
        "{what}: {} of {} differ, {} by up to {units}, {set} are not zero",
        far.len(),
        got.len(),
        near.count()
    );
    let mut rows: Vec<_> = far.iter().map(|i| i / n).collect();
    rows.dedup();
    if !far.is_empty() {
        println!("  {} rows: {:?}", rows.len(), &rows[..rows.len().min(20)]);
    }
    for &i in far.iter().take(10) {
        let (row, col) = (i / n, i % n);
        let [g, w] = [got[i], want[i]].map(|v| f32::from_bits(u32::from(v) << 16));
        println!(
            "  row {row} output {col}: {g} ({:04x}), not {w} ({:04x})",
            got[i], want[i]
        );
    }
    far.len()
}

/// The new bits are the host's and the older kernel's.
#[test]
fn tile_bits_on_card() {
    if !on_card() {
        return;
    }
    let mut bad = 0;
    for side in four_cards(64) {
        let most = 1024 / side.repeat() * side.repeat();
        let fed = side.even(most, 9);
        let (want, x) = (side.expected(&fed), bytes(&fed.x));
        let wild = bytes(&side.wild(most, 9).x);
        let mut bench = Bench::open(side, most / side.repeat(), vec![fed.w]);
        for rows in [170, 330, most] {
            let ids = &fed.ids[..rows];
            let old = bench.outputs("tile=0", &wild, ids).remove(0);
            for (cut, short) in CUTS {
                let what = format!("{} {rows} rows, {cut}", name(&side));
                let new = bench.outputs(short, &wild, ids).remove(0);
                bad += differ(&new, &old, side.n, 0, &format!("{what} and older"));
                let got = bench.outputs(short, &x, ids).remove(0);
                // Only the tanh of `up` may differ from the host's.
                let (want, units) = (&want[..rows * side.n], u16::from(side.up));
                bad += differ(&got, want, side.n, units, &format!("{what} and host"));
            }
        }
    }
    let side = Side {
        n: 128,
        stride: 128,
        k: 256,
        ..four_cards(2)[0]
    };
    let Fed { x, w, ids } = every_mid(&side);
    let x = bytes(&x);
    let mut bench = Bench::open(side, ids.len() / TOP, vec![w]);
    let [old, new] = [CUTS[0], CUTS[1]].map(|(_, short)| bench.outputs(short, &x, &ids).remove(0));
    let what = "all 65,536 mid values";
    bad += differ(&new, &old, side.n, 0, &format!("{what}, tile and older"));
    let want = mid_outputs(&side);
    for (got, cut) in [(&old, "older"), (&new, "tile")] {
        bad += differ(got, &want, side.n, 1, &format!("{what}, {cut} and host"));
    }
    for side in four_cards(512) {
        let ids = Spread::Uneven.ids(2048, side.count);
        let Fed { x, w, .. } = side.wild(ids.len(), 5);
        let x = bytes(&x);
        let mut bench = Bench::open(side, ids.len() / side.repeat(), vec![w]);
        let old = bench.outputs("tile=0", &x, &ids).remove(0);
        for (cut, short) in &CUTS[1..] {
            let new = bench.outputs(short, &x, &ids).remove(0);
            let what = format!("{} 2,048 token rows, {cut} and older", name(&side));
            bad += differ(&new, &old, side.n, 0, &what);
        }
    }
    assert_eq!(bad, 0, "values differ");
}

/// Both products in one launch give the older kernel's bits.
#[test]
fn both_bits_on_card() {
    if !on_card() {
        return;
    }
    let mut bad = 0;
    let sides = four_cards(512);
    let [up, down] = &sides;
    let picks = Spread::Uneven.ids(2048, up.count);
    let Fed { x, w, .. } = up.wild(picks.len(), 5);
    let x = bytes(&x);
    let mut bench = Bench::both(&sides, 2048, vec![w, down.weights(6)]);
    for toks in [17, 64, 512, 2048] {
        let ids = &picks[..toks * TOP];
        let old = bench.outputs("tile=0", &x, ids).remove(0);
        for (cut, short) in &BOTH[1..] {
            let got = bench.outputs(short, &x, ids).remove(0);
            let what = format!("both, {toks} token rows, {cut} and older");
            bad += differ(&got, &old, down.n, 0, &what);
        }
    }
    assert_eq!(bad, 0, "values differ");
}

/// Leaves `ever` in 1,000 outputs that inputs can make live.
fn sparse(up: &Side, mut w: Vec<u8>, ever: u64) -> Vec<u8> {
    let mut draw = stream(77);
    for line in w.chunks_mut(up.k / 32 * 17) {
        if draw() % 1000 >= ever {
            let codes = line.iter_mut().enumerate().filter(|(i, _)| i % 17 != 0);
            codes.for_each(|(_, byte)| *byte |= 0x88);
        }
    }
    w
}

/// Token rows of a timed launch with experts in lines.
const STEPS: [usize; 8] = [32, 64, 128, 256, 512, 1024, 2048, MOST];

/// How the picks of timed launches spread.
const SPREADS: [Spread; 2] = [Spread::Uneven, Spread::Middle];

/// Outputs in 1,000 that ever live. Half live now.
const EVER: [u64; 3] = [1000, 620, 400];

/// Experts in lines give the bits of today's order.
#[test]
fn lines_bits_on_card() {
    if !on_card() {
        return;
    }
    let mut bad = 0;
    let [up, down] = four_cards(512);
    let lines = Side {
        lines: true,
        ..down
    };
    let picks = Spread::Uneven.ids(2048, up.count);
    for (ever, strange) in [(1000, false), (400, false), (280, false), (400, true)] {
        let fed = match strange {
            true => up.strange(picks.len(), 5),
            false => up.wild(picks.len(), 5),
        };
        let mut x = bytes(&fed.x);
        if ever < 1000 {
            // Without signs whole outputs stay dead.
            x.iter_mut().skip(1).step_by(2).for_each(|b| *b &= 0x7f);
        }
        let sheets = vec![sparse(&up, fed.w, ever), down.weights(6)];
        let mut old = Bench::both(&[up, down], 2048, sheets.clone());
        let mut new = Bench::both(&[up, lines], 2048, sheets);
        for toks in [17, 65, 512, 2048] {
            let ids = &picks[..toks * TOP];
            let want = old.outputs("tile=2", &x, ids).remove(0);
            for short in LINED {
                let got = new.outputs(short, &x, ids).remove(0);
                let what = format!("{short}, {ever} ever, strange {strange}, {toks} token rows");
                bad += differ(&got, &want, down.n, 0, &what);
            }
        }
    }
    assert_eq!(bad, 0, "values differ");
}

/// Microseconds of both products, `down` in rows or lines, cold.
#[test]
fn lines_times_on_card() {
    if !on_card() {
        return;
    }
    let [up, down] = four_cards(512);
    let lines = Side {
        lines: true,
        ..down
    };
    let x: Vec<_> = (inputs(&up, MOST).iter()).map(|v| v & 0x7fff).collect();
    let x = bytes(&x);
    for ever in EVER {
        let ups = cold(&up).into_iter().map(|w| sparse(&up, w, ever));
        let sheets: Vec<_> = ups.chain(cold(&down)).collect();
        let mut took = Vec::new();
        for (second, ways) in [(down, &["tile=2"][..]), (lines, &LINED)] {
            let mut bench = Bench::both(&[up, second], MOST, sheets.clone());
            for short in ways {
                took.push(SPREADS.map(|spread| {
                    let ids = spread.ids(MOST, up.count);
                    STEPS.map(|toks| bench.time(short, &x, &ids[..toks * TOP])[0])
                }));
            }
        }
        println!("{ever} in 1,000 outputs ever live, us: rows, then lines near and not near");
        for (i, spread) in SPREADS.iter().enumerate() {
            for (j, toks) in STEPS.iter().enumerate() {
                let line: String = took.iter().map(|t| format!("{:8.0}", t[i][j])).collect();
                println!("both {spread:?} {toks:4}: {line}");
            }
        }
    }
}

/// Infinities and NaNs in inputs leave all other bits alone.
#[test]
fn strange_bits_on_card() {
    if !on_card() {
        return;
    }
    let mut bad = 0;
    let mut check = |bench: &mut Bench, fed: &Fed, ways: &[(&str, &str)], what: &str| {
        let x = bytes(&fed.x);
        let old = bench.outputs(ways[0].1, &x, &fed.ids).remove(0);
        for (cut, short) in &ways[1..] {
            let new = bench.outputs(short, &x, &fed.ids).remove(0);
            let nan = |v: u16| v & 0x7fff > 0x7f80;
            let nans = new.iter().filter(|v| nan(**v)).count();
            let apart = new.iter().zip(&old).filter(|(a, b)| a != b);
            let (payload, other): (Vec<_>, Vec<_>) = apart.partition(|(a, b)| nan(**a) && nan(**b));
            let [payload, other] = [payload, other].map(|v| v.len());
            println!(
                "{what}, strange inputs, {cut}: {other} values differ, {nans} NaNs, {payload} of them in other bits"
            );
            // Hidden values are never NaNs, so both products bring none.
            bad += other + if what == "down" { 0 } else { nans };
        }
    };
    let sides = four_cards(64);
    for side in sides {
        let fed = side.strange(1020, 9);
        let mut bench = Bench::open(side, 1020 / side.repeat(), vec![fed.w.clone()]);
        check(&mut bench, &fed, &CUTS, name(&side));
    }
    let fed = sides[0].strange(1020, 9);
    let sheets = vec![fed.w.clone(), sides[1].weights(6)];
    let mut bench = Bench::both(&sides, 1020 / TOP, sheets);
    check(&mut bench, &fed, &BOTH, "both");
    assert_eq!(bad, 0, "values differ");
}

/// Every expert of a whole matrix gives the host's sums.
#[test]
fn every_expert_on_card() {
    if !on_card() {
        return;
    }
    let mut bad = 0;
    let sides = four_cards(512);
    let picks = sides[0].count.next_multiple_of(TOP);
    // An odd step apart: all experts, then some again.
    let ids: Vec<_> = (0..picks).map(|i| (i * 181 % 512) as u32).collect();
    assert_eq!(ids.iter().collect::<BTreeSet<_>>().len(), 512);
    let mut wrong = ids.clone();
    wrong.swap(3, picks - 1);
    for side in sides {
        let mut fed = side.even(picks, 9);
        fed.ids.clone_from(&ids);
        let (want, x) = (side.expected(&fed), bytes(&fed.x));
        let mut bench = Bench::open(side, picks / side.repeat(), vec![fed.w]);
        // Only the tanh of `up` may differ from the host's.
        let units = u16::from(side.up);
        for (cut, short) in &CUTS[..] {
            let what = format!("{}, all experts, {cut} and host", name(&side));
            let got = bench.outputs(short, &x, &ids).remove(0);
            bad += differ(&got, &want, side.n, units, &what);
            // Two experts swapped must show in their rows only.
            let got = bench.outputs(short, &x, &wrong).remove(0);
            let rows = got.chunks(side.n).zip(want.chunks(side.n));
            let far = |(a, b): (&[u16], &[u16])| a.iter().zip(b).any(|(a, b)| a.abs_diff(*b) > 1);
            let apart: Vec<_> = rows
                .map(far)
                .enumerate()
                .filter(|r| r.1)
                .map(|r| r.0)
                .collect();
            assert_eq!(apart, [3, picks - 1], "{what}: swapped experts");
        }
    }
    assert_eq!(bad, 0, "values differ");
}

/// Weights that no other launch of a turn reads.
fn cold(side: &Side) -> Vec<Vec<u8>> {
    let mut sheets = vec![side.weights(1); SHEETS];
    for (at, w) in sheets.iter_mut().enumerate() {
        w.rotate_left(at * 17 * 4096);
    }
    sheets
}

/// Microseconds of both products, all weights cold.
#[test]
fn both_times_on_card() {
    if !on_card() {
        return;
    }
    let sides = four_cards(512);
    let sheets = sides.iter().flat_map(cold).collect();
    let mut bench = Bench::both(&sides, MOST, sheets);
    let x = bytes(&inputs(&sides[0], MOST));
    for spread in [Spread::Uneven, Spread::Middle] {
        let ids = spread.ids(MOST, sides[0].count);
        let head = BOTH.map(|(cut, _)| format!("{cut:>15}")).join("");
        println!("both {spread:?}, us:{head}");
        for toks in ROWS {
            let ids = &ids[..toks * TOP];
            let took = BOTH.map(|(_, short)| bench.time(short, &x, ids));
            let each = took.map(|[us, _]| format!("{us:15.0}")).join("");
            println!("both {spread:?} {toks:4}:{each}");
        }
    }
}

/// Microseconds a launch, all weights cold.
fn times(side: Side) {
    if !on_card() {
        return;
    }
    let rows = MOST * TOP / side.repeat();
    let mut bench = Bench::open(side, rows, cold(&side));
    let x = bytes(&inputs(&side, rows));
    let who = name(&side);
    for spread in [Spread::Uneven, Spread::Even] {
        let ids = spread.ids(MOST, side.count);
        let head = CUTS.map(|(cut, _)| format!("{cut:>15}")).join("");
        println!("{who} {spread:?}, us:{head}  grouping");
        for toks in ROWS {
            let ids = &ids[..toks * TOP];
            let took = CUTS.map(|(_, short)| bench.time(short, &x, ids));
            let each = took.map(|[us, _]| format!("{us:15.0}")).join("");
            println!("{who} {spread:?} {toks:4}:{each} {:9.0}", took[1][1]);
        }
    }
}

/// `up` keeps its kernel up to 64 rows, whatever comes behind.
#[test]
fn few_rows_keep_their_kernel() {
    let sides = four_cards(512);
    let graph = sheets_graph(&sides[0], 65, 1);
    for (toks, few) in [(1, true), (16, true), (17, true), (64, true), (65, false)] {
        let names = steps(&tile_plan(&graph, toks, ""));
        let kept = names == ["intel_mxfp4_up_lanes"];
        assert_eq!(kept, few, "{toks} rows: {names:?}");
    }
    // The limit counts picks, so 65 ends the kernel early.
    let early = "intel_picked_mxfp4:pf_min_rows=65";
    for (toks, few) in [(6, true), (7, false)] {
        let names = steps(&tile_plan(&graph, toks, early));
        assert_eq!(names == ["intel_mxfp4_up_lanes"], few, "{toks} rows");
    }
}

#[test]
fn up_times_on_card() {
    times(four_cards(512)[0]);
}

#[test]
fn down_times_on_card() {
    times(four_cards(512)[1]);
}

/// The interpreter reads the inputs as the expected bits do.
#[test]
fn inputs_fit_the_graph() {
    for side in four_cards(4) {
        let side = Side {
            n: 64,
            stride: 64,
            ..side
        };
        let fed = side.even(40, 9);
        let toks = fed.ids.len() / side.repeat();
        // A shorter launch gives only its own rows, in bf16.
        let graph = sheets_graph(&side, toks, 1);
        for rows in [1, toks] {
            let slot = tile_plan(&graph, rows, "").outputs[0].slot;
            assert_eq!(slot.len, rows * side.repeat() * side.n);
            assert_eq!(slot.form.dtype(), DType::Bf16);
        }
        let [count, n, k, top] = [side.count, side.n, side.k, side.repeat()].map(|v| v as u64);
        // The interpreter multiplies in f32 only.
        let graph = picked_graph(count, n, k, top, false, false, side.up.then_some(16.0));
        let [x, ids] = tensors(&side, &bytes(&fed.x), &fed.ids);
        let x = Tensor::f32(x.shape.clone(), x.view().to_f32().expect("floats"));
        let w = Tensor::f32(vec![side.count, side.n, side.k], side.values(&fed.w));
        let got = run(&graph, &[w], 0, &[x, ids]).expect("the interpreter");
        let got = got[0].view().to_f32().expect("floats");
        let want = side.expected(&fed);
        assert_eq!(got.len(), want.len());
        for (i, (got, want)) in got.iter().zip(want).enumerate() {
            let want = f32::from_bits(u32::from(want) << 16);
            // Half a unit of the sum, through the epilogue.
            assert!(
                (got - want).abs() <= want.abs() / 32.0 + 1e-3,
                "{i}: {got}, {want}"
            );
        }
        println!("{}: {} values", name(&side), got.len());
    }
}

/// Each way to compute both products has its own steps.
#[test]
fn ways_differ() {
    let graph = both_graph(&four_cards(512), 512, SHEETS);
    let mut texts = BTreeSet::new();
    for (cut, short) in BOTH {
        let plan = tile_plan(&graph, 512, &knobs(short));
        let kernels = if short.contains("tile=2") { 1 } else { 2 };
        assert_eq!(plan.steps.len(), 1 + kernels * SHEETS, "{cut}");
        assert!(texts.insert(last_text(&plan)), "{cut}");
    }
}

/// Each cut has a text of its own.
#[test]
fn cuts_differ() {
    for side in four_cards(512) {
        let rows = 512 * TOP / side.repeat();
        let graph = sheets_graph(&side, rows, SHEETS);
        let mut texts = BTreeSet::new();
        for (cut, short) in CUTS {
            let plan = tile_plan(&graph, rows, &knobs(short));
            let ours = ["intel_mxfp4_tile", "intel_mxfp4_pf"][usize::from(cut == "older")];
            let mut want = vec!["intel_mxfp4_group"];
            want.extend([ours; SHEETS]);
            assert_eq!(steps(&plan), want, "{cut}");
            assert!(texts.insert(last_text(&plan)), "{cut}");
        }
    }
}

/// Every float through the chip's rounding and the epilogue.
#[cfg(feature = "intel")]
mod floats {
    use tessera_gpukit::device::Device;
    use tessera_gpukit::intel::Context;
    use tessera_gpukit::launch::{KernelArgs, Launch};

    use super::{CUTS, four_cards, knobs, last_text, on_card, sheets_graph, tile_plan};

    /// Counts floats of eight kinds and keeps one of each.
    const ALL: &str = r#"
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
kernel void all_floats(global uint *out) {
    local ushort done[T_CELLS];
    for (uint i = (uint)get_local_id(0); i < T_CELLS; i += 256u) {
        done[i] = f2bf(mx4_finish(bf2f((ushort)(T_LEAST + i))));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    uint at = (uint)get_global_id(0);
    uint n[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    uint one[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    for (uint i = 0u; i < 1024u; i++) {
        uint bits = at * 1024u + i;
        float s = as_float(bits);
        uint ours = f2bf(s), chip = intel_convert_bfloat16_as_ushort(s);
        uint up = T_DONE(s) & 0xffffu, was = f2bf(mx4_finish(s));
        bool nan = (bits & 0x7fffffffu) > 0x7f800000u;
        bool lost = nan && (ours & 0x7fffu) <= 0x7f80u;
        // Sums hold quiet NaNs with nothing in the low half.
        bool made = nan && (bits & 0x40ffffu) == 0x400000u;
        bool is[8] = {
            !nan && chip != ours, nan && chip != ((bits >> 16u) | 0x40u), made && chip != ours,
            up != was && !lost, up > 0x4380u, lost, up != was && lost, nan};
        T_ALL for (uint k = 0u; k < 8u; k++) {
            n[k] += is[k] ? 1u : 0u;
            one[k] = is[k] ? bits : one[k];
        }
    }
    T_ALL for (uint k = 0u; k < 8u; k++) {
        atomic_add(out + k, n[k]);
        atomic_max(out + 8u + k, one[k]);
    }
    if (at < 8u) {
        uint odd[8] = {0u, 0x80000000u, 0x80000001u, 0x7f800000u,
                       0x7fc00000u, 0xffc00000u, 0x7f800001u, 0x7fffffffu};
        float s = as_float(odd[at]);
        out[16u + 4u * at] = odd[at];
        out[17u + 4u * at] = intel_convert_bfloat16_as_ushort(s);
        out[18u + 4u * at] = f2bf(s);
        out[19u + 4u * at] = T_DONE(s);
    }
}
"#;

    const KINDS: [&str; 8] = [
        "numbers that the chip rounds in another way",
        "NaNs that the chip does not cut to their quiet high half",
        "NaNs of sums that get other bits",
        "sums that get another hidden value",
        "sums whose hidden value is none from 0 to 256",
        "NaNs that the integer rounding turns into numbers",
        "of these with another hidden value",
        "NaNs in all",
    ];

    /// Chip and integers round every number alike, NaNs stay NaNs.
    #[test]
    fn floats_on_card() {
        if !on_card() {
            return;
        }
        let graph = sheets_graph(&four_cards(8)[0], 64, 1);
        let text = last_text(&tile_plan(&graph, 64, &knobs(CUTS[1].1)));
        let ctx = Context::open().expect("a card");
        let kernel = ctx.compile(&format!("{text}{ALL}"), "all_floats");
        let kernel = kernel.expect("a kernel");
        let mut raw = [0u8; 4 * 48];
        let out = ctx.alloc(raw.len()).expect("memory");
        ctx.zero(out, raw.len()).expect("zeros");
        let mut args = KernelArgs::new();
        args.device_ptr(out);
        // 2^14 groups of 256 lanes take 1,024 floats each.
        let ran = ctx.launch(&kernel, (1 << 14, 1, 1), (256, 1, 1), 0, &mut args);
        ran.expect("a launch");
        ctx.finish().expect("an end");
        ctx.download(out, &mut raw).expect("counts");
        let words = raw.as_chunks::<4>().0.iter();
        let words: Vec<u32> = words.map(|b| u32::from_le_bytes(*b)).collect();
        for (kind, (n, one)) in KINDS.iter().zip(words[..8].iter().zip(&words[8..16])) {
            println!("{n:10} {kind}, one is {one:08x}");
        }
        println!("float: by the chip, by integers, hidden value");
        for row in words[16..].as_chunks::<4>().0 {
            println!(
                "{:08x}: {:04x} {:04x} {:04x}",
                row[0], row[1], row[2], row[3]
            );
        }
        assert_eq!(words[..5], [0; 5], "floats round apart");
        assert_eq!(words[7], 2 * ((1 << 23) - 1), "not all floats seen");
    }
}
