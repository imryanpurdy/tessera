//! Multi-chunk 17..64 row lowering, ocloc, parity and card checks.

use std::time::Instant;

use tessera_graph::DimName::{Ffn, Hidden, Rows};
use tessera_graph::{DType, Dim, Graph, Role};
use tessera_intel_linear::testutil::{b70_platform, intel_gpu};
use tessera_lower::form::named;
use tessera_lower::{Compute, Device, Pins, Plan, lower};
use tessera_mem::Tensor;
use tessera_run_device::{Run, open};
use tessera_testkit::graphs::floats;
use tessera_trace::{EntryKind, Linear, Model, Weights, declare};

use super::card::{COLD, SAMPLES, Seed, WARM, median, weights};
use super::card_joins::{Bench, feed, launches};
use super::host::run_rows;
use super::joins::{GROUPS, Net, differing, launched, mat, pick, traced};
use super::{b70, compile_par, have_tool, picked};
use crate::tile::{Entry, Kind, Tile, chip_tune, strips};

/// Every row count checked on CPU parity.
const PARITY_ROWS: [usize; 13] = [1, 15, 16, 17, 20, 24, 31, 32, 33, 48, 51, 63, 64];
/// Row counts checked and timed on the card.
const CARD_ROWS: [usize; 8] = [1, 16, 17, 24, 32, 48, 51, 64];
/// Keeps steps above 16 rows on the tall kernels.
const USUAL: &str = "intel_xrows:max_m=16";
/// Unpacks the shared text's weights step by step.
const LONG: &str = "intel_xrows:short=0";

/// Weighted dense body groups of the Nano model.
pub(super) const NANO_BODY: [(&str, usize, Net); 10] = [
    ("gdp.qkv", 32, Net::Shared(GROUPS[0].0, 3072)),
    ("gdp.wo", 32, Net::Shared(&[("mxfp8", 3072)], 384)),
    (
        "mqa+idx",
        8,
        Net::Shared(
            &[
                ("mxfp8", 128),
                ("mxfp8", 256),
                ("mxfp8", 256),
                ("mxfp8", 1024),
            ],
            3072,
        ),
    ),
    ("mqa.wo", 8, Net::Shared(&[("mxfp8", 3072)], 1024)),
    ("moe.down", 28, Net::Shared(&[("mxfp8", 768)], 3072)),
    ("moe.w1", 28, Net::Clamped([1024, 3072])),
    ("dense.w1", 4, Net::Clamped([3072, 3072])),
    ("dense.w2", 4, Net::Shared(&[("mxfp8", 3072)], 3072)),
    ("moe.xsum", 28, Net::Added([1024, 192], 3072)),
    ("router", 28, Net::Shared(&[("bf16", 512)], 3072)),
];

/// `rows` input vectors of width `k`, bf16 or f32.
pub(super) fn wide_inputs(rows: usize, k: usize, bf16: bool, seed_val: u32) -> Vec<u8> {
    let (mut seed, mut out) = (Seed(seed_val), Vec::with_capacity(rows * k * 4));
    for _ in 0..rows * k {
        let bits = ((seed.next() & 0x807F_FFFF) | ((112 + seed.next() % 18) << 23)).to_le_bytes();
        out.extend_from_slice(if bf16 { &bits[2..] } else { &bits });
    }
    out
}

/// MXFP8 weights with extreme scales, subnormals and zeros.
pub(super) fn edge_weights(n: usize, k: usize) -> Vec<u8> {
    let (mut seed, mut out) = (Seed(0xE123_4567), Vec::new());
    for _ in 0..n {
        for j in 0..k / 32 {
            let scale = match j % 4 {
                0 => 0u8,
                1 => 18,
                2 => 127,
                _ => 186,
            };
            out.push(scale);
            for _ in 0..32 {
                let r = seed.next() >> 8;
                let mut v = r as u8;
                if (r >> 8) % 9 == 0 {
                    v &= 0x87;
                }
                if (r >> 8) % 9 == 1 {
                    v = (v & 0x80) | 0x7E;
                }
                if v & 0x7F == 0x7F {
                    v ^= 1;
                }
                out.push(v);
            }
        }
    }
    out
}

/// Scales `x` down by 2^-8 so clamped values stay active.
pub(super) fn damp_inputs(x: &mut [u8], bf16: bool) {
    let bytes = if bf16 { 2 } else { 4 };
    for chunk in x.chunks_exact_mut(bytes) {
        chunk[bytes - 1] = chunk[bytes - 1].saturating_sub(4);
    }
}

/// Reference outputs for 64 rows via the 1..16 baseline kernel.
pub(super) fn base_ref(
    tile1: &Tile,
    mats: &[crate::tile::Mat],
    ws: &[Vec<u8>],
    xs: &[Vec<u8>],
) -> Vec<f64> {
    let x_elem = if tile1.x_bf16 { 2 } else { 4 };
    let outs = tile1.tiles(mats).len();
    let mut parts: Vec<Vec<f64>> = (0..outs).map(|_| Vec::new()).collect();
    for chunk in 0..4 {
        let mut given: Vec<&[u8]> = ws.iter().map(Vec::as_slice).collect();
        for (x, m) in xs.iter().zip(mats) {
            let row = m.k * x_elem;
            given.push(&x[chunk * 16 * row..(chunk + 1) * 16 * row]);
        }
        let got = run_rows(tile1, mats, &[16], &given, &[]).expect("baseline 16-row run");
        let mut at = 0;
        for (i, mat) in mats.iter().take(outs).enumerate() {
            let len = 16 * mat.n;
            parts[i].extend_from_slice(&got[at..at + len]);
            at += len;
        }
    }
    parts.into_iter().flatten().collect()
}

struct RowJob<'a> {
    full: &'a [[usize; 2]],
    entry: Entry,
    kinds: [Kind; 2],
    mats: &'a [crate::tile::Mat],
    xy: [bool; 2],
    specs: &'a [&'a str],
}

/// Checks `PARITY_ROWS` bit for bit.
fn check_rows(tag: &str, job: &RowJob<'_>, ws: &[Vec<u8>], xs: &[Vec<u8>]) {
    let tune = chip_tune(job.specs);
    let tile1 = Tile::new(&tune, job.entry, job.kinds, job.full, job.xy, 1);
    let want = base_ref(&tile1, job.mats, ws, xs);
    let x_elem = if job.xy[0] { 2 } else { 4 };
    let outs = tile1.tiles(job.mats).len();
    // Group row counts by compiled text, one compile each.
    let runs: [&[usize]; 4] = [
        &[1, 15, 16],
        &[17, 20, 24, 31, 32],
        &[33, 48],
        &[51, 63, 64],
    ];
    for group in runs {
        let max_m = *group.last().expect("row");
        let tile = Tile::new(&tune, job.entry, job.kinds, job.full, job.xy, max_m);
        let mut given: Vec<&[u8]> = ws.iter().map(Vec::as_slice).collect();
        for (x, mat) in xs.iter().zip(job.mats) {
            given.push(&x[..max_m * mat.k * x_elem]);
        }
        let got = run_rows(&tile, job.mats, group, &given, &[])
            .unwrap_or_else(|e| panic!("{tag} {group:?} failed: {e}"));
        let mut cursor = 0;
        for &m in group {
            let mut off = 0;
            let mut at_want = 0;
            for mat in job.mats.iter().take(outs) {
                let len = m * mat.n;
                off += differing(&got[cursor..cursor + len], &want[at_want..at_want + len]);
                cursor += len;
                at_want += 64 * mat.n;
            }
            assert_eq!(off, 0, "{tag} m={m} moved {off} bits vs 1..16 baseline");
        }
    }
}

fn tile_for(
    form: &str,
    full: [usize; 2],
    xy: [bool; 2],
    entry: Entry,
    specs: &[&str],
    m: usize,
) -> Tile {
    let kind = Kind::of(form, full[1]).expect("kind");
    Tile::new(&chip_tune(specs), entry, [kind; 2], &[full], xy, m)
}

type SingleCase = (
    &'static str,
    &'static str,
    [usize; 2],
    usize,
    [bool; 2],
    Entry,
);

fn check_single(
    (tag, form, full, n, xy, entry): SingleCase,
    w: Vec<u8>,
    x: Vec<u8>,
    specs: &[&str],
) {
    let m_desc = [mat((form, n), full[1])];
    let kind = Kind::of(form, full[1]).expect("kind");
    let job = RowJob {
        full: &[full],
        entry,
        kinds: [kind; 2],
        mats: &m_desc,
        xy,
        specs,
    };
    check_rows(tag, &job, &[w], &[x]);
}

/// Shared `one=1` single, clamped and router parity 1..64.
pub fn wide_one_hold() {
    if !have_tool("clang") {
        return;
    }
    let one = ["intel_xrows:one=1"];
    let plain = Entry::Single { clamp: None };
    std::thread::scope(|s| {
        s.spawn(|| {
            for (tag, form, full, n, xy) in [
                ("gdp.wo", "mxfp8", [3072, 384], 22, [true, true]),
                ("moe.down", "mxfp8", [768, 3072], 38, [true, true]),
                ("odd.k", "mxfp8", [3072, 192], 22, [true, false]),
            ] {
                let w = weights(form, [n, full[1]]);
                let x = wide_inputs(64, full[1], xy[0], 0x5EED_1001);
                check_single((tag, form, full, n, xy, plain), w, x, &one);
            }
        });
        let wr = weights("bf16", [22, 3072]);
        let xr = wide_inputs(64, 3072, true, 0x5EED_1001);
        check_single(
            ("router", "bf16", [512, 3072], 22, [true, true], plain),
            wr,
            xr,
            &one,
        );
        // Fused clamped squared ReLU in `one=1`.
        for round in [true, false] {
            let (n, k) = (22, 1024);
            let w = weights("mxfp8", [n, k]);
            let mut x = wide_inputs(64, k, true, 0x5EED_2002);
            damp_inputs(&mut x, true);
            let entry = Entry::Single { clamp: Some(round) };
            check_single(
                ("clamped", "mxfp8", [1024, k], n, [true, true], entry),
                w,
                x,
                &one,
            );
        }
    });
}

/// Joined QKV and MoE sum parity 1..64 (`one=1` and `one=0`).
pub fn wide_join_hold() {
    if !have_tool("clang") {
        return;
    }
    let modes: [&[&str]; 2] = [&["intel_xrows:one=1"], &[]];
    // Joined GDP QKV+gate in `one=1` and `one=0`.
    let k = 384;
    let parts = [("mxfp8", 14), ("mxfp8", 18), ("mxfp8", 22), ("mxfp8", 10)];
    let full = [[384, k], [1152, k], [2304, k], [768, k]];
    let mats: Vec<_> = parts.iter().map(|p| mat(*p, k)).collect();
    let ws: Vec<_> = parts.iter().map(|p| weights(p.0, [p.1, k])).collect();
    let x = wide_inputs(64, k, true, 0x5EED_3003);
    let xs: Vec<_> = parts.iter().map(|_| x.clone()).collect();
    let entry = Entry::Parts {
        count: parts.len(),
        second: 0,
    };
    let kind = Kind::of("mxfp8", k).expect("kind");
    for specs in modes {
        let job = RowJob {
            full: &full,
            entry,
            kinds: [kind; 2],
            mats: &mats,
            xy: [true, true],
            specs,
        };
        check_rows("gdp.xjoin", &job, &ws, &xs);
    }
    // MoE `intel_xsum` (even + odd K) in `one=1` and `one=0`.
    let (ks, n) = ([1024, 192], 22);
    let smats = ks.map(|k| mat(("mxfp8", n), k));
    let sws = ks.map(|k| weights("mxfp8", [n, k]));
    let sxs = [
        wide_inputs(64, ks[0], true, 0x5EED_4004),
        wide_inputs(64, ks[1], true, 0x5EED_4005),
    ];
    let skinds = ks.map(|k| Kind::of("mxfp8", k).expect("kind"));
    let sfull = ks.map(|k| [3072, k]);
    for specs in modes {
        let entry = Entry::Sum {
            strips: strips(&chip_tune(specs), ks[1]),
            round: true,
        };
        let job = RowJob {
            full: &sfull,
            entry,
            kinds: skinds,
            mats: &smats,
            xy: [true, true],
            specs,
        };
        check_rows("moe.xsum", &job, &sws, &sxs);
    }
}

/// LM Head, scale extremes, Int4 and negative controls 1..64.
pub fn wide_head_hold() {
    if !have_tool("clang") {
        return;
    }
    let entry = Entry::Single { clamp: None };
    // LM Head F32/F32 and scale extremes in `single` (`one=0`).
    let we = edge_weights(38, 3072);
    let xh = wide_inputs(64, 3072, false, 0x5EED_5005);
    check_single(
        (
            "lm.head.edges",
            "mxfp8",
            [65_536, 3072],
            38,
            [false, false],
            entry,
        ),
        we,
        xh,
        &[],
    );
    // Int4 in `single` (`one=0`).
    let wi = weights("int4_g32", [22, 384]);
    let xi = wide_inputs(64, 384, true, 0x5EED_6006);
    check_single(
        (
            "int4.wide",
            "int4_g32",
            [65_536, 384],
            22,
            [true, false],
            entry,
        ),
        wi,
        xi,
        &[],
    );
    // Negative controls: strip reorder and OOB row read must fail.
    let (n, k) = (22, 384);
    let m_desc = [mat(("mxfp8", n), k)];
    let w = weights("mxfp8", [n, k]);
    let x = wide_inputs(33, k, true, 0x5EED_7007);
    let tile = tile_for(
        "mxfp8",
        [3072, k],
        [true, false],
        Entry::Single { clamp: None },
        &["intel_xrows:one=1"],
        33,
    );
    let run = |edits: &[(&str, &str)]| run_rows(&tile, &m_desc, &[33], &[&w, &x], edits);
    let good = run(&[]).expect("a clean run");
    let turned = run(&[("base_sg + t", "base_sg + take - 1u - t")]).expect("a run");
    assert!(differing(&turned, &good) > 0, "strip order went unseen");
    let past = run(&[("min(row_base + lane, m - 1u)", "(row_base + lane)")]);
    assert!(past.is_err(), "a read past the rows went unseen");
}

fn wide_tiles() -> Vec<Tile> {
    let mut tiles = Vec::new();
    let (moves, long) = (["intel_xrows:one=1"], ["intel_xrows:one=1", LONG]);
    let plain = Entry::Single { clamp: None };
    for m in [17, 33, 49] {
        for specs in [&moves[..], &long] {
            for xy in [[true, true], [true, false], [false, false]] {
                tiles.push(tile_for("mxfp8", [2304, 3072], xy, plain, specs, m));
            }
        }
        for (form, shape, xy) in [
            ("mxfp8", [65_536, 3072], [false, false]),
            ("mxfp8", [65_536, 192], [false, false]),
            ("mxfp8", [65_536, 3072], [true, true]),
            ("bf16", [512, 3072], [true, true]),
            ("bf16", [3072, 3072], [true, true]),
            ("int4_g32", [65_536, 3072], [false, false]),
            ("int4_g32", [65_536, 3072], [true, false]),
        ] {
            tiles.push(tile_for(form, shape, xy, plain, &[], m));
        }
        tiles.push(tile_for(
            "mxfp8",
            [1024, 3072],
            [true, true],
            Entry::Single { clamp: Some(true) },
            &[],
            m,
        ));
        let tune = chip_tune(&[]);
        tiles.push(Tile::new(
            &tune,
            Entry::Parts {
                count: 2,
                second: 2,
            },
            [Kind::Mxfp8, Kind::Bf16],
            &[[768, 3072], [512, 3072]],
            [true, true],
            m,
        ));
        tiles.push(Tile::new(
            &tune,
            Entry::Sum {
                strips: strips(&tune, 192),
                round: true,
            },
            [Kind::Mxfp8, Kind::Mxfp8Odd],
            &[[3072, 1024], [3072, 192]],
            [true, true],
            m,
        ));
    }
    tiles
}

/// Every text for more than 16 rows fits without scratch.
pub fn wide_texts_compile() {
    compile_par(&wide_tiles());
}

/// The matmul of `m` own rows in a step of `rows`.
fn share_graph(m: usize, [n, k]: [usize; 2]) -> Graph {
    let own = tessera_graph::DimName::named("OwnRows");
    let fixed = [(own, m), (Hidden, k), (Ffn, n)];
    let mut dims = vec![Dim::bounded(Rows, 4096)];
    dims.extend(fixed.map(|(name, size)| Dim::fixed(name, size as u64)));
    let model = Model::new(dims);
    let layer: HeadLayer = declare(&model);
    let ports = [floats([own, Hidden]), floats([Rows, Hidden])];
    let [x, all] = model.entry(EntryKind::Forward, ports);
    let read = all.mean(1);
    let product = x.matmul(&layer.w);
    model.finish([(Role::Taps, &read), (Role::Logits, &product)])
}

/// Shares of steps above 64 rows keep their usual kernels.
pub fn wide_steps_whole() {
    let kernels = |m: usize, rows: u64, (form, shape): (&str, [usize; 2]), wide: bool| {
        let pins = Pins::all(named(form).expect("a form"));
        let mut dev = b70().pinned(pins);
        if !wide {
            dev.knobs.parse(USUAL).expect("a knob");
        }
        let plan = lower(&share_graph(m, shape), 0, &[(Rows, rows)], &dev).expect("a plan");
        let of = |s: &tessera_lower::Step| (s.rule, s.kernel.entry().to_string());
        plan.steps.iter().map(of).collect::<Vec<_>>()
    };
    let leaves = |steps: &[(&str, String)]| steps.iter().any(|(r, _)| *r == "intel_xrows");
    for case in [
        ("mxfp8", [2304, 3072]),
        ("mxfp8", [768, 3072]),
        ("bf16", [512, 3072]),
        ("bf16", [4, 3072]),
    ] {
        // Four cards share 65 to 256 rows, 17 to 64 each.
        for (m, rows) in [(17, 65), (24, 96), (32, 128), (48, 192), (64, 256)] {
            let [now, usual] = [true, false].map(|wide| kernels(m, rows, case, wide));
            assert!(!leaves(&now), "{case:?} {m} of {rows}: {now:?}");
            assert_eq!(now, usual, "{case:?} {m} of {rows}");
        }
        // Few rows leave in any step, more in whole ones.
        for (m, rows) in [(1, 2048), (16, 96), (16, 64), (24, 24), (24, 64), (64, 64)] {
            let steps = kernels(m, rows, case, true);
            assert!(leaves(&steps), "{case:?} {m} of {rows}: {steps:?}");
        }
    }
}

/// Up to 64 rows leave on one chip, joined as before.
pub fn wide_plans_lower() {
    let dev = b70();
    let mut usual = b70();
    usual.knobs.parse(USUAL).expect("a knob");
    let mut other = b70_platform();
    other.arch = "0xe20b".into();
    let mut other = Device::default().on(other).with_compute(Compute::Bf16);
    other.knobs.parse("intel_xrows:on=1").expect("a knob");
    for (m, leaves) in [(16, true), (17, false), (32, false)] {
        for (chip, dev) in [("0xe223", &usual), ("0xe20b", &other)] {
            let rule = picked("mxfp8", [2304, 3072], m, true, dev).0;
            assert_eq!(rule == "intel_xrows", leaves, "{chip} m={m}");
        }
    }
    for (form, shape, x_bf16) in [
        ("mxfp8", [2304, 3072], true),
        ("mxfp8", [3072, 384], true),
        ("mxfp8", [3072, 1024], true),
        ("mxfp8", [768, 3072], true),
        ("mxfp8", [65_536, 3072], false),
        ("bf16", [512, 3072], true),
    ] {
        for m in PARITY_ROWS {
            let (rule, entry, _) = picked(form, shape, m as u64, x_bf16, &dev);
            assert_eq!(rule, "intel_xrows", "{form} {shape:?} m={m}");
            let tag = format!("_m{}", m.div_ceil(16));
            assert_eq!(entry.contains(&tag), m > 16, "{entry} at m={m}");
        }
    }
    assert_eq!(picked("mxfp8", [2304, 3072], 65, true, &dev).0, "intel_mm");
    for (tag, _, net) in NANO_BODY {
        let want = match net {
            Net::Shared(g, _) if g.len() > 1 => "intel_xjoin",
            Net::Added(..) => "intel_xsum",
            _ => "intel_xrows",
        };
        for m in CARD_ROWS {
            assert_eq!(
                launched(&net.plan(&dev, m as u64, &[])),
                [want],
                "{tag} m={m}"
            );
            let plan = traced(&pick(&[net], &dev, m as u64, &[]));
            assert_eq!(launches(&plan).count(), 1, "{tag} m={m}");
        }
    }
    // Another row count keeps the head's stored weights.
    let head = |dev: &Device, m: usize| {
        let dev = dev
            .clone()
            .pinned(Pins::all(named("mxfp8").expect("mxfp8")));
        lower(&head_graph([65_536, 3072]), 0, &[(Rows, m as u64)], &dev).expect("a head")
    };
    let one = head(&dev, 1);
    for m in CARD_ROWS {
        let (plan, tall) = (head(&dev, m), head(&usual, m));
        let rules: Vec<_> = plan.steps.iter().map(|s| s.rule).collect();
        assert_eq!(rules, ["mean", "intel_xrows"], "head m={m}");
        assert_eq!(tall.steps[1].rule == "intel_mm", m > 16, "head m={m}");
        assert_eq!(
            (&plan.weights, &plan.kept),
            (&one.weights, &one.kept),
            "head m={m}"
        );
    }
}

#[derive(Weights)]
struct HeadLayer {
    #[shape(Hidden, Ffn)]
    w: Linear,
}

pub(super) fn head_graph([n, k]: [usize; 2]) -> Graph {
    let fixed = [
        (Hidden, k),
        (Ffn, n),
        (tessera_graph::DimName::named("ColdRows"), COLD[0]),
        (tessera_graph::DimName::named("ColdWidth"), COLD[1]),
    ];
    let mut dims = vec![Dim::bounded(Rows, 64)];
    dims.extend(fixed.map(|(name, size)| Dim::fixed(name, size as u64)));
    let m = Model::new(dims);
    let layer: HeadLayer = declare(&m);
    let ports = [
        floats([Rows, Hidden]),
        floats([
            tessera_graph::DimName::named("ColdRows"),
            tessera_graph::DimName::named("ColdWidth"),
        ]),
    ];
    let [x, cold] = m.entry(EntryKind::Forward, ports);
    let read = cold.mean(1);
    let product = x.matmul(&layer.w);
    m.finish([(Role::Taps, &read), (Role::Logits, &product)])
}

/// Runs `net` at `m` rows with 64-row inputs `xs`.
pub(super) fn run_net_outputs(
    runner: &mut dyn Run,
    net: Net,
    dev: &Device,
    xs: &[Vec<u8>],
    m: usize,
    specs: &[&str],
) -> Vec<Vec<f32>> {
    let mut plan = traced(&pick(&[net], dev, m as u64, specs));
    plan.id = Plan::fresh();
    runner.replan(&plan).expect("replan");
    feed(runner, &net.widths(), m, xs);
    let mut outs = Vec::new();
    for (at, step) in launches(&plan) {
        runner.submit(at..at + 1).expect("launch");
        for out in std::iter::once(&step.write).chain(&step.also) {
            outs.push(
                runner
                    .read(*out)
                    .expect("read")
                    .floats()
                    .expect("f32")
                    .to_vec(),
            );
        }
    }
    outs
}

pub(super) fn net_ref_64(
    runner: &mut dyn Run,
    net: Net,
    dev: &Device,
    xs: &[Vec<u8>],
) -> Vec<Vec<f32>> {
    let widths = net.widths();
    let mut all: Vec<Vec<f32>> = Vec::new();
    for chunk in 0..4 {
        let sliced: Vec<Vec<u8>> = xs
            .iter()
            .zip(&widths)
            .map(|(x, k)| x[chunk * 16 * k * 2..(chunk + 1) * 16 * k * 2].to_vec())
            .collect();
        let got = run_net_outputs(runner, net, dev, &sliced, 16, &[]);
        if all.is_empty() {
            all = got;
        } else {
            for (dst, src) in all.iter_mut().zip(got) {
                dst.extend_from_slice(&src);
            }
        }
    }
    all
}

pub(super) fn time_net(
    runner: &mut dyn Run,
    net: Net,
    dev: &Device,
    xs: &[Vec<u8>],
    m: usize,
    specs: &[&str],
) -> f64 {
    let mut plan = traced(&pick(&[net], dev, m as u64, specs));
    plan.id = Plan::fresh();
    runner.replan(&plan).expect("replan");
    feed(runner, &net.widths(), m, xs);
    let at: Vec<_> = launches(&plan).map(|(at, _)| at).collect();
    let group = at[0]..at[0] + at.len();
    assert_eq!(group.clone().collect::<Vec<_>>(), at, "split group");
    let (began, mut took) = (Instant::now(), Vec::new());
    while took.len() < SAMPLES {
        let warm = began.elapsed() >= WARM;
        runner.submit(0..group.start).expect("cold");
        let spent = runner.clocked(group.clone()).expect("clock");
        if warm {
            took.push(spent.unwrap_or(f64::NAN) * 1e6);
        }
    }
    median(took)
}

pub(super) fn diff_bits(a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len(), "output length mismatch");
    a.iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
}

pub(super) fn diff_outs(got: &[Vec<f32>], want: &[Vec<f32>], m: usize) -> usize {
    got.iter()
        .zip(want)
        .map(|(g, w)| {
            let len = if w.len() == g.len() {
                g.len()
            } else {
                m * (w.len() / 64)
            };
            diff_bits(g, &w[..len])
        })
        .sum()
}

/// Equal bits on a card up to 64 rows, then times.
pub fn wide_on_card() {
    let (settings, plat) = intel_gpu();
    let dev = Device::default().on(plat).with_compute(Compute::Bf16);
    let mut moved = 0;
    println!("wide  us a launch at rows {CARD_ROWS:?}, the tall kernels / these");
    for (name, count, net) in NANO_BODY {
        let mut bench = Bench::open(vec![net], &dev, true, &|p| open(p, &settings).expect("run"));
        let xs: Vec<Vec<u8>> = (net.widths().into_iter().enumerate())
            .map(|(i, k)| wide_inputs(64, k, true, 0x5EED_8000 + i as u32))
            .collect();
        let want = net_ref_64(&mut *bench.runner, net, &dev, &xs);
        let total: usize = want.iter().map(Vec::len).sum();
        let filled = want.iter().flatten().filter(|v| **v != 0.0).count();
        assert!(filled >= total / 4, "{name}: mostly zeros");
        for m in CARD_ROWS {
            let got = run_net_outputs(&mut *bench.runner, net, &dev, &xs, m, &[]);
            moved += diff_outs(&got, &want, m);
        }
        let line = CARD_ROWS.map(|m| {
            let took = [&[USUAL][..], &[]]
                .map(|specs| time_net(&mut *bench.runner, net, &dev, &xs, m, specs));
            format!("{:5.1}/{:5.1}", took[0], took[1])
        });
        println!("wide  {name:<9} {count:>2}x | {}", line.join(" "));
    }
    moved += card_head(&dev, &|p| open(p, &settings).expect("runner"));
    assert_eq!(moved, 0, "the row count moved bits");
}

pub(super) fn run_head_once(
    runner: &mut dyn Run,
    g: &Graph,
    dev: &Device,
    x: &[u8],
    m: usize,
) -> Vec<f32> {
    let mut plan = lower(g, 0, &[(Rows, m as u64)], dev).expect("head m");
    plan.id = Plan::fresh();
    runner.replan(&plan).expect("replan");
    let t = Tensor::from_bytes(vec![m, 3072], DType::F32, &x[..m * 3072 * 4]);
    let both = [t.view(), t.view()];
    runner.feed_skip(&both, &[false, true]).expect("feed");
    runner.submit(1..2).expect("head");
    runner
        .read(plan.outputs[1].slot)
        .expect("out")
        .floats()
        .expect("f32")
        .to_vec()
}

pub(super) fn time_head(runner: &mut dyn Run, g: &Graph, dev: &Device, x: &[u8], m: usize) -> f64 {
    let mut plan = lower(g, 0, &[(Rows, m as u64)], dev).expect("head m");
    plan.id = Plan::fresh();
    runner.replan(&plan).expect("replan");
    let t = Tensor::from_bytes(vec![m, 3072], DType::F32, &x[..m * 3072 * 4]);
    let both = [t.view(), t.view()];
    runner.feed_skip(&both, &[false, true]).expect("feed");
    let end = plan.steps.len();
    let (began, mut took) = (Instant::now(), Vec::new());
    while took.len() < SAMPLES {
        let warm = began.elapsed() >= WARM;
        runner.submit(0..1).expect("cold");
        let spent = runner.clocked(1..end).expect("head");
        if warm {
            took.push(spent.unwrap_or(f64::NAN) * 1e6);
        }
    }
    median(took)
}

/// The head's differing outputs, its times printed.
fn card_head(dev: &Device, start: &dyn Fn(Plan) -> Box<dyn Run>) -> usize {
    let (n, k) = (65_536, 3072);
    let g = head_graph([n, k]);
    let dev = dev
        .clone()
        .pinned(Pins::all(named("mxfp8").expect("mxfp8")));
    let mut usual = dev.clone();
    usual.knobs.parse(USUAL).expect("a knob");
    let mut runner = start(lower(&g, 0, &[(Rows, 16)], &dev).expect("a head"));
    runner
        .load_packed(0, &weights("mxfp8", [n, k]))
        .expect("weights");
    let x = wide_inputs(64, k, false, 0x5EED_9999);
    let mut want = Vec::with_capacity(64 * n);
    for chunk in 0..4 {
        let rows = &x[chunk * 16 * k * 4..];
        want.extend_from_slice(&run_head_once(&mut *runner, &g, &dev, rows, 16));
    }
    let filled = want.iter().filter(|v| **v != 0.0).count();
    assert!(filled >= want.len() / 4, "head: mostly zeros");
    let mut moved = 0;
    for m in CARD_ROWS {
        let got = run_head_once(&mut *runner, &g, &dev, &x, m);
        moved += diff_bits(&got, &want[..m * n]);
    }
    let line = CARD_ROWS.map(|m| {
        let took = [&usual, &dev].map(|dev| time_head(&mut *runner, &g, dev, &x, m));
        format!("{:5.1}/{:5.1}", took[0], took[1])
    });
    println!("wide  head       1x | {}", line.join(" "));
    moved
}
