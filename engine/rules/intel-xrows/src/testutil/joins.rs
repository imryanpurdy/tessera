//! Joined launches against the separate ones, bit for bit.

use tessera_device::epilogue::EPI_ADD;
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, Op, PathSeg, Port, Role, TensorType};
use tessera_intel_linear::testutil::b70_platform;
use tessera_lower::form::named;
use tessera_lower::{Compute, Device, Pins, Plan, Selected, assign, select};
use tessera_trace::{EntryKind, Linear, Model, Tensor, Weights};

use super::card::{COLD, inputs, weights};
use super::host::{Case, cells, joined};
use super::{b70, case, chip_tile, compile_all, have_tool};
use crate::tile::{Entry, Kind, Mat, Tile, chip_tune, strips};

/// A stored matrix in the model's layout, by outputs.
pub(super) type Stored = (&'static str, usize);

/// Matrices that share an input in the measured model.
pub(super) const GROUPS: [(&[Stored], usize); 5] = [
    (
        &[
            ("mxfp8", 384),
            ("mxfp8", 1152),
            ("mxfp8", 2304),
            ("mxfp8", 768),
        ],
        3072,
    ),
    (
        &[
            ("bf16", 4),
            ("mxfp8", 128),
            ("mxfp8", 256),
            ("mxfp8", 256),
            ("mxfp8", 1024),
        ],
        3072,
    ),
    (&[("mxfp8", 768), ("bf16", 512)], 3072),
    (&[("mxfp8", 64), ("mxfp8", 130)], 192),
    (&[("int4_g32", 96), ("bf16", 34), ("int4_g32", 256)], 1024),
];
pub(super) const SIDES: [[bool; 2]; 3] = [[true, true], [true, false], [false, true]];

/// The joined tile the card gets for `group`, under `specs`.
pub(super) fn join_tile(group: &[Stored], k: usize, xy: [bool; 2], specs: &[&str]) -> Tile {
    let kinds: Vec<_> = group
        .iter()
        .map(|g| Kind::of(g.0, k).expect("a kind"))
        .collect();
    let main = kinds.iter().copied().find(|k| *k != Kind::Bf16);
    let main = main.expect("a matrix that is not bf16");
    let second = (kinds.iter().enumerate())
        .filter(|(_, k)| **k != main)
        .map(|(i, _)| 1 << i)
        .sum();
    let entry = Entry::Parts {
        count: group.len(),
        second,
    };
    let shapes: Vec<_> = group.iter().map(|g| [g.1, k]).collect();
    let other = if second == 0 { main } else { Kind::Bf16 };
    Tile::new(&chip_tune(specs), entry, [main, other], &shapes, xy, 1)
}

pub(super) fn sum_tile(ks: [usize; 2], xy: [bool; 2], round: bool, specs: &[&str]) -> Tile {
    let kinds = ks.map(|k| Kind::of("mxfp8", k).expect("a kind"));
    let tune = chip_tune(specs);
    let strips = strips(&tune, ks[1]);
    let entry = Entry::Sum { strips, round };
    Tile::new(&tune, entry, kinds, &ks.map(|k| [3072, k]), xy, 1)
}

pub(super) fn mat((form, n): Stored, k: usize) -> Mat {
    let form = named(form).expect("a form");
    Mat { n, k, form }
}

/// Bits of one launch's stored outputs, row by row.
pub(super) fn alone(case: &Case, given: &[&[u8]]) -> Vec<f64> {
    let cells = cells(case, given).expect("the separate launch");
    assert_eq!(cells.len(), 16 * case.n, "{case:?} left outputs out");
    let at = |i: usize| cells[i % case.n * 16 + i / case.n][0];
    (0..cells.len()).map(at).collect()
}

/// `n` outputs of a matrix in its full tile.
pub(super) fn part((form, full): Stored, n: usize, k: usize, xy: [bool; 2]) -> Case {
    Case {
        n,
        tile: chip_tile(form, [full, k], xy, &[]),
        ..case(form, [n, k], xy)
    }
}

pub(super) fn differing(a: &[f64], b: &[f64]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count()
}

/// `group` cut to whole tiles, tails and part tiles.
pub(super) fn cut(group: &[Stored], tile: usize) -> Vec<Stored> {
    let rows = [2 * tile, tile + 6, 2, 3 * tile - 2, tile];
    let cut = |(i, g): (usize, &Stored)| (g.0, g.1.min(rows[i]));
    group.iter().enumerate().map(cut).collect()
}

/// Every joined part has the separate launch's bits.
pub fn parts_keep_bits(groups: std::ops::Range<usize>) {
    if !have_tool("clang") {
        return;
    }
    for (group, k) in GROUPS[groups].iter().copied() {
        for xy in SIDES {
            let tile = join_tile(group, k, xy, &[]);
            let small = cut(group, tile.rows);
            let mats: Vec<_> = small.iter().map(|g| mat(*g, k)).collect();
            // A shared input reaches the kernel once per part.
            let x = inputs(k, xy[0]);
            let ws: Vec<_> = small.iter().map(|g| weights(g.0, [g.1, k])).collect();
            let mut given: Vec<&[u8]> = ws.iter().map(Vec::as_slice).collect();
            given.extend(small.iter().map(|_| x.as_slice()));
            let (found, all) = joined(&tile, &mats, &given, &[]).expect("the joined launch");
            assert_eq!(found.moved, 0, "{tile:?}: bits follow the row count");
            let (mut from, mut off) = (0, 0);
            for ((g, whole), w) in small.iter().zip(group).zip(&ws) {
                let want = alone(&part(*whole, g.1, k, xy), &[w, &x]);
                off += differing(&all[from..from + want.len()], &want);
                from += want.len();
            }
            eprintln!(
                "{} parts of K {k}, r{}s{}t{}: {from} outputs, {off} differ from separate launches",
                group.len(),
                tile.rows,
                tile.split,
                tile.team
            );
            assert_eq!(from, all.len());
            assert_eq!(off, 0, "{group:?} {xy:?}: joining moved bits");
        }
    }
}

/// A joined sum has the separate launches' bits.
pub fn sums_keep_bits(sums: &[[usize; 2]]) {
    if !have_tool("clang") {
        return;
    }
    for ks in sums.iter().copied() {
        for xy in SIDES {
            // A bf16 output is what the first launch stores.
            let tile = sum_tile(ks, xy, xy[1], &[]);
            let n = 2 * tile.rows + 6;
            let ws = ks.map(|k| weights("mxfp8", [n, k]));
            // Two inputs of their own.
            let xs = [inputs(ks[0], xy[0]), inputs(ks[1] + 64, xy[0])];
            let skipped = xs[1].len() / (ks[1] + 64) * 64;
            let xs = [&xs[0][..], &xs[1][skipped..]];
            let first = alone(&part(("mxfp8", 3072), n, ks[1], xy), &[&ws[1], xs[1]]);
            let stored: Vec<u8> = (first.iter())
                .flat_map(|v| {
                    let bits = (*v as f32).to_le_bytes();
                    if xy[1] {
                        bits[2..].to_vec()
                    } else {
                        bits.to_vec()
                    }
                })
                .collect();
            let base = part(("mxfp8", 3072), n, ks[0], xy);
            let add = Case {
                mode: EPI_ADD,
                ..base
            };
            let want = alone(&add, &[&ws[0], xs[0], &stored]);
            let mats = ks.map(|k| mat(("mxfp8", n), k));
            let given = [&ws[0][..], &ws[1], xs[0], xs[1]];
            let (found, all) = joined(&tile, &mats, &given, &[]).expect("the joined sum");
            let off = differing(&all, &want);
            eprintln!(
                "sum of K {ks:?}, r{}s{}+{}t{}: {} outputs, {off} differ from separate launches",
                tile.rows,
                tile.split,
                tile.columns() - tile.split,
                tile.team,
                all.len()
            );
            assert_eq!([found.moved, off as u64], [0, 0], "{ks:?} {xy:?}");
        }
    }
}

/// Tile heights and threads per group never move a bit.
pub fn geometry_keeps_bits() {
    if !have_tool("clang") {
        return;
    }
    for (form, k) in [
        ("mxfp8", 3072),
        ("mxfp8", 192),
        ("int4_g32", 1024),
        ("bf16", 768),
    ] {
        let n = 38;
        let (w, x) = (weights(form, [n, k]), inputs(k, true));
        let base = case(form, [n, k], [true, false]);
        let want = alone(&base, &[&w, &x]);
        for (rows, team) in [(4, 1), (8, 2), (16, 6), (24, 5), (16, 12), (8, 16)] {
            let mut other = base;
            (other.tile.rows, other.tile.team) = (rows, team);
            let got = alone(&other, &[&w, &x]);
            assert_eq!(differing(&got, &want), 0, "{form} K {k} r{rows}t{team}");
        }
        // The strip count is what does.
        let mut fewer = base;
        fewer.tile.split = if k == 192 { 1 } else { 2 };
        let got = alone(&fewer, &[&w, &x]);
        assert!(
            differing(&got, &want) > 0,
            "{form} K {k}: strips went unseen"
        );
    }
}

/// `16 * tanh(x / 16)`, its positive part squared.
fn clamp(v: f32) -> f32 {
    let positive = (16.0 * (v * 0.0625).tanh()).max(0.0);
    positive * positive
}

/// Rounds to the nearest bf16, ties to even.
fn to_bf16(v: f32) -> f32 {
    let bits = v.to_bits();
    f32::from_bits((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF_0000)
}

/// A fused clamp has the bits of the clamp launch.
pub fn clamps_keep_bits() {
    if !have_tool("clang") {
        return;
    }
    let (n, k) = (22, 1024);
    let w = weights("mxfp8", [n, k]);
    for xy in SIDES {
        let mut x = inputs(k, xy[0]);
        // 2^-8 of each input keeps the clamp off its limit.
        let bytes = if xy[0] { 2 } else { 4 };
        for value in x.chunks_exact_mut(bytes) {
            value[bytes - 1] -= 4;
        }
        let plain = alone(&part(("mxfp8", 1024), n, k, [xy[0], false]), &[&w, &x]);
        for round in [true, false] {
            let mut fused = part(("mxfp8", 1024), n, k, xy);
            fused.tile.entry = Entry::Single { clamp: Some(round) };
            let got = alone(&fused, &[&w, &x]);
            let want: Vec<f64> = (plain.iter())
                .map(|v| {
                    let v = if round { to_bf16(*v as f32) } else { *v as f32 };
                    let v = clamp(v);
                    f64::from(if xy[1] { to_bf16(v) } else { v })
                })
                .collect();
            let inner = want.iter().filter(|v| **v > 0.0 && **v < 250.0).count();
            assert!(inner > 20, "{inner} values inside the clamp");
            assert_eq!(differing(&got, &want), 0, "{xy:?} rounded {round}");
        }
    }
}

/// Broken joins must differ from the separate launches.
pub fn join_controls_fail() {
    if !have_tool("clang") {
        return;
    }
    let (group, k): (&[Stored], _) = (&[("mxfp8", 24), ("mxfp8", 40)], 1024);
    let tile = join_tile(group, k, [true, true], &[]);
    let mats: Vec<_> = group.iter().map(|g| mat(*g, k)).collect();
    let ws: Vec<_> = group.iter().map(|g| weights(g.0, [g.1, k])).collect();
    let x = inputs(k, true);
    let given = [&ws[0][..], &ws[1], &x, &x];
    let run = |edits: &[(&str, &str)]| joined(&tile, &mats, &given, edits);
    let (_, right) = run(&[]).expect("the joined launch");
    // The second matrix a group late, or the first.
    let late = run(&[(
        "first = (group - at##P) * TILE;",
        "first = (group - at##P + 1u) * TILE;",
    )]);
    let same = run(&[("p.w = w##P;", "p.w = w0;")]);
    for (tag, wrong) in [("late", late), ("same", same)] {
        let missed = wrong.is_ok_and(|(_, out)| differing(&out, &right) == 0);
        assert!(!missed, "a {tag} part went unseen");
    }
    let tile = sum_tile([192, 1024], [true, true], true, &[]);
    let ks = [192, 1024];
    let mats = ks.map(|k| mat(("mxfp8", 40), k));
    let ws = ks.map(|k| weights("mxfp8", [40, k]));
    let xs = ks.map(|k| inputs(k, true));
    let given = [&ws[0][..], &ws[1], &xs[0], &xs[1]];
    let run = |edits: &[(&str, &str)]| joined(&tile, &mats, &given, edits).expect("the sum");
    let right = run(&[]).1;
    // The rounding between the two launches must count.
    let exact = run(&[("mid_round(other, MID_BF16)", "other")]).1;
    assert!(
        differing(&exact, &right) > 0,
        "a skipped rounding went unseen"
    );
}

/// Every joined text fits 128 registers without scratch.
pub fn join_texts_compile() {
    let mut tiles = Vec::new();
    for xy in SIDES.into_iter().chain([[false, false]]) {
        // Mixed storages change the first loads or last stores.
        let same = xy[0] == xy[1];
        let few = |all: usize| if same { all } else { 1 };
        for (group, k) in &GROUPS[..few(GROUPS.len())] {
            tiles.push(join_tile(group, *k, xy, &[]));
        }
        for ks in &[[192, 1024], [768, 4096]][..few(2)] {
            tiles.push(sum_tile(*ks, xy, xy[1], &[]));
        }
        for shape in &[[1024, 3072], [3072, 3072]][..few(2)] {
            let mut tile = chip_tile("mxfp8", *shape, xy, &[]);
            for round in [true, false] {
                tile.entry = Entry::Single { clamp: Some(round) };
                tiles.push(tile);
            }
        }
    }
    compile_all(&tiles);
}

/// Inputs of a launch group, then what the group computes.
#[derive(Clone, Copy)]
pub(super) enum Net {
    /// One input, an output per matrix.
    Shared(&'static [Stored], usize),
    /// Two inputs, their products added.
    Added([usize; 2], usize),
    /// A product into a clamped squared ReLU.
    Clamped([usize; 2]),
}

/// The groups of the measured model, with their joined rule.
pub(super) const NETS: [(&str, Net, &str); 5] = [
    ("recurrence", Net::Shared(GROUPS[0].0, 3072), "intel_xjoin"),
    ("attention", Net::Shared(GROUPS[1].0, 3072), "intel_xjoin"),
    ("routed", Net::Shared(GROUPS[2].0, 3072), "intel_xjoin"),
    ("latent sum", Net::Added([192, 1024], 3072), "intel_xsum"),
    ("shared expert", Net::Clamped([1024, 3072]), "intel_xrows"),
];

impl Net {
    pub(super) fn stored(&self) -> Vec<(&'static str, [usize; 2])> {
        match self {
            Net::Shared(group, k) => group.iter().map(|g| (g.0, [g.1, *k])).collect(),
            Net::Added(ks, n) => ks.iter().map(|k| ("mxfp8", [*n, *k])).collect(),
            Net::Clamped(shape) => vec![("mxfp8", *shape)],
        }
    }

    /// Widths of the graph's inputs.
    pub(super) fn widths(&self) -> Vec<usize> {
        match self {
            Net::Shared(_, k) | Net::Clamped([_, k]) => vec![*k],
            Net::Added(ks, _) => ks.to_vec(),
        }
    }

    /// The group's outputs from its own weights and inputs.
    fn trace(&self, ws: &[Linear], xs: &[Tensor]) -> Vec<Tensor> {
        match self {
            Net::Shared(..) => ws.iter().map(|w| xs[0].matmul(w)).collect(),
            Net::Added(..) => vec![xs[0].matmul(&ws[0]).add(&xs[1].matmul(&ws[1]))],
            Net::Clamped(_) => {
                let soft = xs[0].matmul(&ws[0]).scale(1.0 / 16.0).act(Act::Tanh);
                let part = soft.scale(16.0).act(Act::Relu);
                vec![part.mul(&part)]
            }
        }
    }

    /// The plan with every value in bf16, under `specs`.
    pub(super) fn plan(&self, dev: &Device, m: u64, specs: &[&str]) -> Plan {
        traced(&pick(&[*self], dev, m, specs))
    }
}

/// Weights bind in the order of their names.
fn weight_name(i: usize) -> String {
    format!("w{i:03}")
}

/// A long read, every group in turn, then their readers.
fn graph(nets: &[Net]) -> Graph {
    let size = |n: usize| DimExpr::Const(n as u64);
    let m = Model::new(vec![Dim::bounded(Rows, 128)]);
    let weight = |(i, (_, [n, k])): (usize, (&str, [usize; 2]))| {
        let mut path = vec![PathSeg::Field(weight_name(i))];
        Linear::declare(&m, &mut path, &[size(k), size(n)])
    };
    let stored = nets.iter().flat_map(Net::stored);
    let ws: Vec<_> = stored.enumerate().map(weight).collect();
    let port = |shape: Vec<DimExpr>| Port {
        role: Role::Logits,
        ty: TensorType::new(shape, DType::F32),
    };
    let widths = nets.iter().flat_map(Net::widths);
    let mut ports: Vec<_> = widths.map(|k| port(vec![Rows.into(), size(k)])).collect();
    ports.push(port(COLD.map(size).to_vec()));
    let xs = m.entry_many(EntryKind::Forward, &ports);
    let cold = xs[xs.len() - 1].mean(1);
    let (mut ws, mut xs, mut outs) = (&ws[..], &xs[..], Vec::new());
    for net in nets {
        let (own, other) = ws.split_at(net.stored().len());
        let (fed, later) = xs.split_at(net.widths().len());
        outs.extend(net.trace(own, fed));
        (ws, xs) = (other, later);
    }
    let read: Vec<_> = outs.iter().map(|o| o.mean(1)).collect();
    let read: Vec<_> = (std::iter::once(&cold).chain(&read))
        .map(|r| (Role::Taps, r))
        .collect();
    m.finish_many(&read)
}

/// Launches of `nets` with every value in bf16, under `specs`.
pub(super) fn pick(nets: &[Net], dev: &Device, m: u64, specs: &[&str]) -> Selected {
    let half = named("bf16").expect("bf16");
    let mut pins = Pins::all(half).activations(half).outputs(half);
    for (i, (form, _)) in nets.iter().flat_map(Net::stored).enumerate() {
        pins = pins.pin(&weight_name(i), named(form).expect("a form"));
    }
    let mut dev = dev.clone().pinned(pins);
    for spec in specs {
        dev.knobs.parse(spec).expect("a knob");
    }
    let mut g = graph(nets);
    for port in 0..nets.iter().flat_map(Net::widths).count() {
        g = with_bf16_port(g, port as u32);
    }
    select(&g, 0, &[(Rows, m)], &dev).expect("lower")
}

/// The traced order keeps a group's launches side by side.
pub(super) fn traced(picked: &Selected) -> Plan {
    let order: Vec<_> = (0..picked.ops.len()).collect();
    assign(picked, &order)
}

/// Entry 0's input `port` as bf16.
fn with_bf16_port(mut g: Graph, port: u32) -> Graph {
    g.entries[0].inputs[port as usize].ty.dtype = DType::Bf16;
    let of = |n: &tessera_graph::Node| matches!(n.op, Op::Input { port: p, .. } if p == port);
    for n in g.nodes.iter_mut().filter(|n| of(n)) {
        n.ty.dtype = DType::Bf16;
    }
    g
}

/// Rules of a plan's launches, the readers left out.
pub(super) fn launched(plan: &Plan) -> Vec<&'static str> {
    let rules = plan.steps.iter().map(|s| s.rule);
    rules.filter(|r| *r != "mean").collect()
}

pub(super) const APART: [&str; 3] = ["intel_xjoin:on=0", "intel_xsum:on=0", "intel_xrows:clamp=0"];

/// Joined up to 16 rows, apart by knob and elsewhere.
pub fn joins_by_knob() {
    let mut other = b70_platform();
    other.arch = "0xe20b".into();
    let other = Device::default().on(other).with_compute(Compute::Bf16);
    for (tag, net, rule) in &NETS {
        for m in (1..=17).chain([33, 64]) {
            assert_eq!(launched(&net.plan(&b70(), m, &[])), [*rule], "{tag} m={m}");
        }
        let apart = net.plan(&b70(), 4, &APART);
        let apart = launched(&apart);
        assert!(apart.len() > 1, "{tag}: {apart:?}");
        assert!(!apart.contains(&"intel_xjoin") && !apart.contains(&"intel_xsum"));
        for (dev, m) in [(&other, 4), (&b70(), 65)] {
            let rules = net.plan(dev, m, &[]);
            let ours = launched(&rules).iter().any(|r| r.starts_with("intel_x"));
            assert!(!ours, "{tag} m={m}: {:?}", launched(&rules));
        }
    }
}
