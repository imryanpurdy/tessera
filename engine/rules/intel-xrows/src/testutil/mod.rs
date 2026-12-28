//! Lowering, compiler and host parity checks for the rows kernel.

mod card;
mod card_joins;
mod host;
mod joins;
mod ways;
mod wide;

use std::collections::BTreeSet;
use std::ops::Range;

use tessera_device::epilogue::{EPI_ADD, EPI_BIAS, EPI_BIAS_ADD};
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, Dim};
use tessera_intel_linear::testutil::{b70_platform, check_ze_limits};
use tessera_lower::form::named;
use tessera_lower::{Compute, Device, Pins, Shape, Source, lower};
use tessera_testkit::graphs::{linear, linear_then, with_bf16_x};

use crate::tile::{Entry, Kind, Tile, busiest, chip_tune, even_width};
pub use card::{card_geometry, card_heads, card_parity, card_rehearsal, heads_plan};
pub use card_joins::joins_parity;
use host::{Case, Found, run};
pub use joins::{
    clamps_keep_bits, geometry_keeps_bits, join_controls_fail, join_texts_compile, joins_by_knob,
    parts_keep_bits, sums_keep_bits,
};
pub use ways::*;
pub use wide::{
    wide_head_hold, wide_join_hold, wide_on_card, wide_one_hold, wide_plans_lower,
    wide_steps_whole, wide_texts_compile,
};

/// Block scales near one, as packed weights store them.
const NEAR: &str = "121u + next_u32() % 5u";
/// The zero scale, then both ends of the exact range.
const ENDS: &str = "j % 4u == 0u ? 0u : j % 4u == 1u ? 18u : j % 4u == 2u ? 127u : 186u";

/// MXFP8 matrices of the measured model, outputs by inputs.
const SIZES: [[usize; 2]; 12] = [
    [65_536, 3072],
    [3072, 3072],
    [2304, 3072],
    [1152, 3072],
    [1024, 3072],
    [768, 3072],
    [384, 3072],
    [256, 3072],
    [128, 3072],
    [3072, 1024],
    [3072, 384],
    [3072, 192],
];

fn have_tool(tool: &str) -> bool {
    let found = std::process::Command::new(tool).arg("--version").output();
    if found.is_err() {
        eprintln!("{tool} is unavailable, so its checks are skipped");
    }
    found.is_ok()
}

/// Groups of the busiest core, by the driver's batches.
pub fn grids_spread() {
    for (groups, team, line, even) in [
        (288, 4, 16, 9),
        (288, 6, 16, 9),
        (192, 6, 8, 6),
        (144, 12, 8, 5),
        (128, 12, 4, 4),
        (96, 12, 4, 3),
        (4096, 12, 128, 128),
        (5, 12, 1, 1),
        (67, 4, 4, 4),
    ] {
        let width = even_width(groups, team);
        assert_eq!(groups % width, 0, "{groups} groups lose some");
        let busiest = [groups, width].map(|w| busiest(groups, w, team));
        assert_eq!(busiest, [line, even], "{groups} groups of {team}");
    }
}

/// The tile the card gets for one matrix, under `specs`.
fn chip_tile(form: &str, shape: [usize; 2], xy: [bool; 2], specs: &[&str]) -> Tile {
    let kind = Kind::of(form, shape[1]).expect("a storage of the kernel");
    let entry = Entry::Single { clamp: None };
    Tile::new(&chip_tune(specs), entry, [kind; 2], &[shape], xy, 1)
}

fn case(form: &'static str, shape: [usize; 2], xy: [bool; 2]) -> Case {
    Case {
        tile: chip_tile(form, shape, xy, &[]),
        n: shape[0],
        k: shape[1],
        mode: 0,
        scale: NEAR,
        front: false,
    }
}

/// Holds `case` to its bound and to equal bits.
fn holds(case: &Case) -> Found {
    let found = run(case, &[]).expect("the host program");
    let Tile {
        kinds: [kind, _],
        rows,
        split,
        team,
        ..
    } = case.tile;
    eprintln!(
        "{kind:?} {}x{} r{rows}s{split}t{team}: {} outputs, {} moved, error {:.3} of the bound",
        case.n, case.k, found.outputs, found.moved, found.worst
    );
    assert!(found.outputs > 0, "{case:?} checked nothing");
    assert_eq!(found.moved, 0, "{case:?}: bits follow the row count");
    assert!(found.worst <= 1.0, "{case:?}: {} of the bound", found.worst);
    found
}

/// Measured matrices, in both activation storages.
pub fn sizes_hold(which: Range<usize>) {
    if !have_tool("clang") {
        return;
    }
    let sizes = SIZES.into_iter().enumerate();
    for (i, shape) in sizes.skip(which.start).take(which.len()) {
        let wide = i % 2 == 0;
        holds(&case("mxfp8", shape, [true, wide]));
        holds(&case("mxfp8", shape, [false, !wide]));
    }
}

/// Tails of N, odd step counts, scale extremes and epilogues.
pub fn edges_hold() {
    if !have_tool("clang") {
        return;
    }
    for shape in [[2, 64], [6, 192], [130, 448], [2050, 320], [514, 960]] {
        for front in [false, true] {
            let base = case("mxfp8", shape, [true, false]);
            holds(&Case { front, ..base });
        }
    }
    for shape in [[33, 256], [2050, 192]] {
        for xy in [[true, false], [false, true]] {
            let base = case("mxfp8", shape, xy);
            holds(&Case {
                scale: ENDS,
                ..base
            });
        }
    }
    for mode in [EPI_ADD, EPI_BIAS, EPI_BIAS_ADD] {
        for xy in [[true, true], [false, false]] {
            let base = case("mxfp8", [600, 512], xy);
            holds(&Case { mode, ..base });
        }
    }
}

/// Other tile heights, strip counts and teams.
pub fn knobs_hold() {
    if !have_tool("clang") {
        return;
    }
    for (rows, split, team) in [(16, 6, 3), (24, 3, 3), (16, 2, 1), (8, 6, 4)] {
        for form in ["mxfp8", "int4_g32", "bf16"] {
            let mut base = case(form, [66, 384], [true, false]);
            (base.tile.rows, base.tile.split) = (rows, split);
            base.tile.team = team;
            holds(&base);
        }
        let mut base = case("mxfp8", [66, 192], [false, false]);
        (base.tile.rows, base.tile.team) = (rows, team);
        holds(&base);
    }
}

/// Bf16 and int4 matrices, tails included.
pub fn forms_hold() {
    if !have_tool("clang") {
        return;
    }
    for shape in [[512, 3072], [18, 3072], [6, 3072], [2054, 192]] {
        holds(&case("bf16", shape, [true, true]));
        holds(&case("bf16", shape, [false, false]));
    }
    for shape in [[65_536, 3072], [262_144, 768], [2054, 192], [6, 64]] {
        holds(&case("int4_g32", shape, [true, false]));
        holds(&case("int4_g32", shape, [false, true]));
    }
}

/// Broken kernels must fail their checks.
pub fn controls_fail() {
    if !have_tool("clang") {
        return;
    }
    let base = case("mxfp8", [130, 448], [true, false]);
    // An order that follows `m` keeps only the bound.
    let order = run(
        &base,
        &[(
            "= sum_strips(part, r, 0u, SPLIT)",
            "= (m > 4u ? sum_strips(part, r, 1u, SPLIT - 1u) + sum_strips(part, r, 0u, 1u) \
             : sum_strips(part, r, 0u, SPLIT))",
        )],
    );
    let order = order.expect("the reordered sum");
    assert!(order.moved > 0, "a row-dependent order went unseen");
    assert!(order.worst <= 1.0, "a reordered sum stays in bound");
    // One byte off reads the neighbour's weight.
    let shifted = run(&base, &[("+ 1u + (i >> 1)", "+ 2u + (i >> 1)")]).expect("shifted bytes");
    assert!(shifted.worst > 1.0, "shifted weights went unseen");
    // A word past the last row, then a tile.
    for past in [
        ("lane, odd) + 64u)", "lane, odd) + 68u)"),
        ("row - ((row - n + 2u) & ~1u)", "row"),
    ] {
        let ran = run(&base, &[past]);
        assert!(ran.is_err(), "a read past the end went unseen: {past:?}");
    }
}

/// Compiles `tiles` in parallel with up to 2 workers.
pub(super) fn compile_par(tiles: &[Tile]) {
    if !have_tool("ocloc") {
        return;
    }
    let texts: Vec<_> = tiles
        .iter()
        .map(Tile::text)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let step = texts.len().div_ceil(2).max(1);
    std::thread::scope(|s| {
        for chunk in texts.chunks(step) {
            s.spawn(move || {
                for &(text, entry) in chunk {
                    check_ze_limits(text, entry);
                }
            });
        }
    });
}

/// Compiles each text once. All fit 128 registers without scratch.
fn compile_all(tiles: &[Tile]) {
    if !have_tool("ocloc") {
        return;
    }
    let texts: BTreeSet<_> = tiles.iter().map(Tile::text).collect();
    for (text, entry) in texts {
        check_ze_limits(text, entry);
    }
}

/// The specialized texts for one storage of `x`.
pub fn texts_compile(x_bf16: bool) {
    let mut tiles = Vec::new();
    let mut gate = |form, shapes: &[[usize; 2]], y_bf16| {
        let tile = |shape: &[usize; 2]| chip_tile(form, *shape, [x_bf16, y_bf16], &[]);
        tiles.extend(shapes.iter().map(tile));
    };
    gate("mxfp8", &SIZES, x_bf16);
    let shapes = [[512, 3072], [18, 3072], [3072, 3072]];
    gate("bf16", &shapes, x_bf16);
    let shapes = [[65_536, 3072], [262_144, 768], [1024, 1024], [256, 3072]];
    gate("int4_g32", &shapes, x_bf16);
    // The other output storage changes the last store alone.
    gate("mxfp8", &[[3072, 3072], [2304, 3072], [128, 3072]], !x_bf16);
    for form in ["int4_g32", "bf16"] {
        gate(form, &[[3072, 3072]], !x_bf16);
    }
    // The tallest tile a knob can ask for fits too.
    let specs = ["intel_xrows:strips=16", "intel_xrows:strip_steps=1"];
    if !x_bf16 {
        let tall = |form| chip_tile(form, [3072; 2], [false, true], &specs);
        tiles.extend(["mxfp8", "int4_g32", "bf16"].map(tall));
    }
    compile_all(&tiles);
}

/// The rule, entry and groups one launch lowers to.
fn picked(
    form: &'static str,
    [n, k]: [usize; 2],
    m: u64,
    x_bf16: bool,
    dev: &Device,
) -> (String, String, usize) {
    let base = linear(&[Dim::bounded(Rows, 64)], k as u64, n as u64);
    let g = if x_bf16 { with_bf16_x(base) } else { base };
    let bf16 = named("bf16").expect("bf16");
    let mut pins = Pins::all(named(form).expect("form"));
    if x_bf16 {
        pins = pins.activations(bf16).outputs(bf16);
    }
    let plan = lower(&g, 0, &[(Rows, m)], &dev.clone().pinned(pins)).expect("lower");
    let step = plan
        .steps
        .iter()
        .find(|s| s.rule.starts_with("intel_"))
        .unwrap_or_else(|| {
            let rules: Vec<_> = plan.steps.iter().map(|s| s.rule).collect();
            panic!("{form} {n}x{k} m={m} lowers to {rules:?}")
        });
    let entry = match step.kernel.source() {
        Source::Fixed { .. } => step.kernel.source().entry().to_string(),
        _ => String::new(),
    };
    let Shape::Grid { across, .. } = step.launches()[0].shape else {
        panic!("not a grid");
    };
    (step.rule.to_string(), entry, across)
}

fn b70() -> Device {
    Device::default()
        .on(b70_platform())
        .with_compute(Compute::Bf16)
}

/// One text and grid up to 16 rows, `intel_mm` above 64.
pub fn rows_share_text() {
    let dev = b70();
    for (form, shapes) in [
        ("mxfp8", &SIZES[..]),
        ("bf16", &[[512, 3072], [18, 3072], [6, 3072]]),
        ("int4_g32", &[[65_536, 3072], [262_144, 768]]),
    ] {
        for &shape in shapes {
            for x_bf16 in [true, false] {
                let one = picked(form, shape, 1, x_bf16, &dev);
                assert_eq!(one.0, "intel_xrows", "{form} {shape:?}");
                for m in 2..=16 {
                    assert_eq!(picked(form, shape, m, x_bf16, &dev), one, "{shape:?} m={m}");
                }
            }
        }
    }
    assert_eq!(picked("mxfp8", [2304, 3072], 65, true, &dev).0, "intel_mm");
}

/// Four outputs a row keep one rule throughout.
pub fn few_outputs_share_rule() {
    let narrow = "intel_mm_bf16_narrow";
    let rule = |m, x_bf16, dev: &Device| picked("bf16", [4, 3072], m, x_bf16, dev).0;
    // Wins wherever it still proposes.
    let wide = |dev: Device| dev.favoring(narrow);
    let mut other = b70_platform();
    other.arch = "0xe20b".into();
    let mut other = Device::default().on(other).with_compute(Compute::Bf16);
    other.knobs.parse("intel_xrows:on=1").expect("a knob");
    let other = wide(other);
    let mut tall = b70();
    tall.knobs.parse("intel_xrows:max_m=16").expect("a knob");
    let tall = wide(tall);
    for x_bf16 in [true, false] {
        for m in [1, 16, 17, 24, 32, 33, 48, 64] {
            assert_eq!(rule(m, x_bf16, &wide(b70())), "intel_xrows", "m={m}");
        }
        for m in [17, 24, 32, 33, 48, 64] {
            assert_eq!(rule(m, x_bf16, &tall), narrow, "m={m}");
            assert_eq!(rule(m, x_bf16, &other), narrow, "other chip, m={m}");
        }
    }
}

/// Row-scoped knobs act on all launches or none.
pub fn scopes_share_rule() {
    let shape = [2304, 3072];
    let mut acted = std::collections::BTreeSet::new();
    let knobs = tessera_lower::knobs();
    let knobs = knobs.iter().filter(|k| k.kernel == "intel_xrows");
    // Tile knobs act on the shapes' own texts.
    for (knob, own) in knobs.flat_map(|k| [(k, false), (k, k.name != "one")]) {
        let mut base = b70();
        if own {
            base.knobs.parse("intel_xrows:one=0").expect("a knob");
        }
        let plain = picked("mxfp8", shape, 1, true, &base);
        for value in [knob.least, knob.most] {
            for rows in ["1..1", "2..16"] {
                let spec = format!("intel_xrows:{}={value},rows={rows}", knob.name);
                let mut dev = base.clone();
                dev.knobs.parse(&spec).expect("a scoped knob");
                let one = picked("mxfp8", shape, 1, true, &dev);
                if one != plain {
                    acted.insert((knob.name, rows));
                }
                for m in [2, 4, 16] {
                    let more = picked("mxfp8", shape, m, true, &dev);
                    assert_eq!(more.0, one.0, "{spec} m={m}");
                    assert!(one.0 != "intel_xrows" || more == one, "{spec} m={m}");
                }
            }
        }
    }
    // Scopes that hold one row reach every launch, others none.
    let acts = |knob| acted.contains(&(knob, "1..1"));
    assert!(["on", "one", "tile_mid"].into_iter().all(acts), "{acted:?}");
    assert!(acted.iter().all(|(_, rows)| *rows == "1..1"), "{acted:?}");
}

/// Knob, chip, compute mode and odd outputs return `intel_gemv`.
pub fn switches_restore_gemv() {
    let shape = [2304, 3072];
    let mut off = b70();
    off.knobs.parse("intel_xrows:on=0").expect("knob");
    let mut tall = b70();
    tall.knobs.parse("intel_xrows:min_n=3072").expect("knob");
    let mut other = b70_platform();
    other.arch = "0xe20b".into();
    let other = Device::default().on(other).with_compute(Compute::Bf16);
    let exact = b70().with_compute(Compute::Exact);
    for (tag, dev) in [
        ("off", &off),
        ("tall", &tall),
        ("other", &other),
        ("exact", &exact),
    ] {
        for m in [1, 5, 16] {
            assert_eq!(
                picked("mxfp8", shape, m, true, dev).0,
                "intel_gemv",
                "{tag} m={m}"
            );
        }
    }
    for shape in [[2303, 3072], [7, 192]] {
        assert_eq!(picked("mxfp8", shape, 5, true, &b70()).0, "intel_gemv");
    }
    assert_eq!(picked("mxfp8", shape, 5, true, &b70()).0, "intel_xrows");
    assert_eq!(picked("mxfp8", [3072; 2], 5, true, &tall).0, "intel_xrows");
}

/// Small shapes, where cost estimates tie, keep one rule too.
pub fn ties_share_rule() {
    let dev = b70();
    for form in ["mxfp8", "bf16", "int4_g32"] {
        for shape in [
            [2, 64],
            [18, 256],
            [64, 1024],
            [768, 256],
            [1536, 2048],
            [8192, 1024],
        ] {
            for (m, x_bf16) in [(1, true), (2, true), (16, true), (1, false), (16, false)] {
                let rule = picked(form, shape, m, x_bf16, &dev).0;
                assert_eq!(rule, "intel_xrows", "{form} {shape:?} m={m}");
            }
        }
    }
}

/// Child entry: reports the rule under the parent's environment.
pub fn kill_probe() {
    let got = picked("mxfp8", [2304, 3072], 5, true, &b70()).0;
    println!("probe-rule={got}");
}

/// The kill switch, read by a fresh process.
#[allow(clippy::disallowed_methods, reason = "spawns this test binary")]
pub fn kill_switch(probe: &str) {
    let exe = std::env::current_exe().expect("test binary");
    for (value, want) in [
        ("1", "intel_gemv"),
        ("0", "intel_xrows"),
        ("768x3072,2304x3072", "intel_gemv"),
        ("768x3072", "intel_xrows"),
    ] {
        let out = std::process::Command::new(&exe)
            .args([probe, "--exact", "--nocapture"])
            .env("TESSERA_DISABLE_INTEL_XROWS", value)
            .output()
            .expect("probe");
        let said = String::from_utf8_lossy(&out.stdout).into_owned();
        assert!(
            said.contains(&format!("probe-rule={want}")),
            "{value}: {said}"
        );
    }
}

/// Fused epilogues lower with the product.
pub fn epilogues_fuse() {
    let rows = [Dim::bounded(Rows, 16)];
    let g = linear_then(&rows, [512, 1024], |_, p| p.act(Act::Silu));
    let pins = Pins::all(named("mxfp8").expect("mxfp8"));
    let plan = lower(&g, 0, &[(Rows, 5)], &b70().pinned(pins)).expect("lower");
    let rules: Vec<_> = plan.steps.iter().map(|s| s.rule).collect();
    assert!(rules.contains(&"intel_xrows"), "{rules:?}");
}
