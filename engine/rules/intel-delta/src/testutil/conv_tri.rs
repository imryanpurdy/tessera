//! Lowering, commit-twin, ocloc, parity, and row-invariance tests for `intel_conv_tri`.

use std::fmt::Write as _;
use std::process::Command;

use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{HeadDim, Heads, Hidden, KvHeads, Rows, Seqs};
use tessera_graph::{
    Act, Conv, DType, Delta, Dim, DimExpr, Entry, EntryKind, Graph, NodeId, Op, Output, PathSeg,
    Port, Role, Row, Shape as GShape, Stage, TensorType, View, Weight,
};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{
    Arg, Compute, Device, Keeping, Knobs, PEEK, Pins, Plan, Recipe, Site, Slot, lower,
};
use tessera_testkit::graphs::push_node;
use tessera_testkit::max_abs_diff;

use crate::common::{GDP_FUSE_KILL, gdp_fuse_allowed};
use crate::conv_tri::{ENTRY, conv_tri_flags, conv_tri_source};
use crate::testutil::{
    CL_SHIM, HOST_RT, b70_platform, check_ze_limits, f2bf, other_platform, round_bf16, run_host_cl,
    ze_fields,
};

const RULE: &str = "intel_conv_tri";
const GUARD_MAGIC: u32 = 0x5a5a_a5a5;
const PROJ_NAMES: [&str; 3] = ["w_proj0", "w_proj1", "w_proj2"];
const CONV_NAMES: [&str; 3] = ["conv_w0", "conv_w1", "conv_w2"];

/// Nano TP4 Q/K/V conv widths for card parity and timing.
pub const CARD_WIDTHS: [u64; 3] = [768, 2304, 1152];

/// Odd, even, and boundary launch sizes checked on card.
pub const CARD_MS: [usize; 8] = [1, 2, 3, 4, 5, 8, 16, 64];

/// Row counts whose launches must look alike.
const INVAR_MS: [u64; 13] = [1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 32, 33, 64];

/// Rounds `x` to BF16 bits via round-to-nearest-even.
pub fn ct_bf_bits(x: f32) -> u16 {
    f2bf(x)
}

/// Rounds `x` through BF16 storage precision.
pub fn ct_bf_round(x: f32) -> f32 {
    round_bf16(x)
}

fn nd(g: &mut Graph, op: Op, args: Vec<NodeId>, shape: Vec<DimExpr>, dt: DType) -> NodeId {
    push_node(g, op, args, TensorType::new(shape, dt))
}

fn add_wt(g: &mut Graph, name: &str, shape: Vec<DimExpr>, dt: DType) -> NodeId {
    let (idx, ty) = (g.weights.len() as u32, TensorType::new(shape, dt));
    g.weights.push(Weight {
        path: vec![PathSeg::Field(name.into())],
        ty: ty.clone(),
    });
    push_node(g, Op::Weight(idx), vec![], ty)
}

fn add_in(g: &mut Graph, ps: &mut Vec<Port>, role: Role, sh: Vec<DimExpr>, dt: DType) -> NodeId {
    let (port, ty) = (ps.len() as u32, TensorType::new(sh, dt));
    ps.push(Port {
        role,
        ty: ty.clone(),
    });
    push_node(g, Op::Input { entry: 0, port }, vec![], ty)
}

fn rsh_nd(g: &mut Graph, x: NodeId, sh: Vec<DimExpr>, dt: DType) -> NodeId {
    nd(
        g,
        Op::View(View::Reshape(GShape(sh.clone()))),
        vec![x],
        sh,
        dt,
    )
}

fn add_arms(
    g: &mut Graph,
    xs: [NodeId; 3],
    meta: [NodeId; 2],
    widths: [u64; 3],
    dts: [DType; 2],
    q_rsh: Option<Vec<DimExpr>>,
) -> [NodeId; 3] {
    let (r, c, silu) = (
        DimExpr::from(Rows),
        DimExpr::Const,
        Op::Row(Row(vec![Stage::Act(Act::Silu)])),
    );
    let mut out = [NodeId(0); 3];
    for (i, &w) in widths.iter().enumerate() {
        let wn = add_wt(g, CONV_NAMES[i], vec![c(w), c(4)], dts[1]);
        g.kept.push(TensorType::new(
            vec![DimExpr::from(Seqs), c(3), c(w)],
            DType::F32,
        ));
        let sh = vec![r.clone(), c(w)];
        let conv = Op::Conv(Conv {
            dilation: 1,
            state: Some(i as u32),
            tree: false,
        });
        let cv = nd(
            g,
            conv,
            vec![xs[i], wn, meta[0], meta[1]],
            sh.clone(),
            dts[0],
        );
        let mut s = nd(g, silu.clone(), vec![cv], sh, dts[0]);
        if i == 0
            && let Some(qsh) = q_rsh.clone()
        {
            s = rsh_nd(g, s, qsh, dts[0]);
        }
        out[i] = s;
    }
    out
}

fn finish_entry(g: &mut Graph, inputs: Vec<Port>, node: NodeId) {
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs,
        outputs: vec![Output {
            role: Role::Logits,
            node,
        }],
    });
}

fn tri_graph(seqs: u64, widths: [u64; 3], io_bf: bool, w_bf: bool, rsh_q: bool) -> Graph {
    let (dt, wt) = (
        if io_bf { DType::Bf16 } else { DType::F32 },
        if w_bf { DType::Bf16 } else { DType::F32 },
    );
    let mut g = Graph::new(vec![Dim::bounded(Rows, 70_000), Dim::fixed(Seqs, seqs)]);
    let (r, c, mut ps) = (DimExpr::from(Rows), DimExpr::Const, Vec::with_capacity(5));
    let xs = widths.map(|w| add_in(&mut g, &mut ps, Role::Tokens, vec![r.clone(), c(w)], dt));
    let sl = add_in(&mut g, &mut ps, Role::Slots, vec![r.clone()], DType::U32);
    let po = add_in(
        &mut g,
        &mut ps,
        Role::Positions,
        vec![r.clone()],
        DType::U32,
    );
    let q_rsh = rsh_q.then(|| vec![r.clone(), c(widths[0] / 4), c(4)]);
    let outs = add_arms(&mut g, xs, [sl, po], widths, [dt, wt], q_rsh);
    let o0 = if rsh_q {
        rsh_nd(&mut g, outs[0], vec![r.clone(), c(widths[0])], dt)
    } else {
        outs[0]
    };
    let (w01, cat) = (widths[0] + widths[1], Op::View(View::Concat));
    let c01 = nd(
        &mut g,
        cat.clone(),
        vec![o0, outs[1]],
        vec![r.clone(), c(w01)],
        dt,
    );
    let all = nd(
        &mut g,
        cat,
        vec![c01, outs[2]],
        vec![r, c(w01 + widths[2])],
        dt,
    );
    finish_entry(&mut g, ps, all);
    g
}

/// Builds a card-testable three-branch ConvRows plus SiLU graph.
pub fn ct_card_graph(seqs: u64, widths: [u64; 3], io_bf16: bool, w_bf16: bool) -> Graph {
    tri_graph(seqs, widths, io_bf16, w_bf16, true)
}

fn lower_with(
    plat: &Platform,
    g: &Graph,
    dims: &[(tessera_graph::DimName, u64)],
    pins: Pins,
    knob: Option<&str>,
) -> Plan {
    let mut knobs = Knobs::default();
    for s in knob.into_iter().flat_map(str::split_whitespace) {
        knobs.parse(s).unwrap_or_else(|e| panic!("knob {s}: {e}"));
    }
    let recipe = Recipe {
        pins,
        shape: knobs,
        ..Recipe::default()
    };
    let dev = Device::default()
        .on(plat.clone())
        .with(&recipe)
        .with_compute(Compute::Bf16);
    lower(g, 0, dims, &dev).expect("lower")
}

fn lower_tri(
    plat: &Platform,
    g: &Graph,
    dims: &[(tessera_graph::DimName, u64)],
    io_bf: bool,
    w_bf: bool,
    knob: Option<&str>,
) -> Plan {
    let (f, wf) = (
        if io_bf { BF16_FORM } else { F32_FORM },
        if w_bf { BF16_FORM } else { F32_FORM },
    );
    let mut pins = Pins::default().activations(f).outputs(f);
    for name in CONV_NAMES {
        pins = pins.pin(name, wf);
    }
    lower_with(plat, g, dims, pins, knob)
}

/// Lowers `g` on B70 for card parity and readability checks.
pub fn ct_card_plan(g: &Graph, rows: u64, io_bf16: bool, w_bf16: bool) -> Plan {
    lower_tri(&b70_platform(), g, &[(Rows, rows)], io_bf16, w_bf16, None)
}

/// The served forms' plan at `rows`, with an optional knob.
pub fn ct_card_plan_with(g: &Graph, rows: u64, knob: Option<&str>) -> Plan {
    lower_tri(&b70_platform(), g, &[(Rows, rows)], true, false, knob)
}

fn plan_rules(plan: &Plan) -> Vec<String> {
    plan.steps.iter().map(|s| s.rule.to_string()).collect()
}

fn gdp_prod_graph(seqs: u64) -> Graph {
    const H: u64 = 6;
    const DK: u64 = 128;
    const DV: u64 = 64;
    const HH: u64 = 3;
    let dims = vec![
        Dim::bounded(Rows, 8192),
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Heads, H),
        Dim::fixed(KvHeads, H),
        Dim::fixed(HeadDim, DK),
        Dim::fixed(Hidden, DV),
    ];
    let (mut g, dt, c) = (Graph::new(dims), DType::F32, DimExpr::Const);
    let [r, h, dk, dv] = [Rows, Heads, HeadDim, Hidden].map(DimExpr::from);
    let (hh, kd, mut ps) = (c(HH), c(3072), Vec::with_capacity(5));
    let specs = [
        (Role::Tokens, vec![r.clone(), kd.clone()], dt),
        (Role::Tokens, vec![r.clone(), h.clone()], dt),
        (Role::Tokens, vec![r.clone(), h.clone(), hh.clone()], dt),
        (Role::Slots, vec![r.clone()], DType::U32),
        (Role::Positions, vec![r.clone()], DType::U32),
    ];
    let [x_in, decay, rate, sl, po] = specs.map(|(ro, sh, d)| add_in(&mut g, &mut ps, ro, sh, d));
    let widths = [H * DK, H * HH * DK, H * HH * DV];
    let mut projs = [NodeId(0); 3];
    for (i, &w) in widths.iter().enumerate() {
        let wt = add_wt(&mut g, PROJ_NAMES[i], vec![c(w), kd.clone()], dt);
        let sh = vec![r.clone(), c(w)];
        projs[i] = nd(&mut g, Op::Matmul, vec![x_in, wt], sh, dt);
    }
    let qsh = vec![r.clone(), h.clone(), dk.clone()];
    let arms = add_arms(&mut g, projs, [sl, po], widths, [dt; 2], Some(qsh.clone()));
    let (ksh, vsh) = (
        vec![r.clone(), h.clone(), hh.clone(), dk],
        vec![r.clone(), h.clone(), hh, dv.clone()],
    );
    let (k_r, v_r) = (
        rsh_nd(&mut g, arms[1], ksh.clone(), dt),
        rsh_nd(&mut g, arms[2], vsh, dt),
    );
    let rms = Op::Row(Row(vec![Stage::Rms {
        eps: 1e-6 / (DK as f32),
    }]));
    let q_n = nd(&mut g, rms.clone(), vec![arms[0]], qsh, dt);
    let k_rms = nd(&mut g, rms, vec![k_r], ksh.clone(), dt);
    let sc = Op::Row(Row(vec![Stage::Scale((DK as f32).sqrt().recip())]));
    let k_n = nd(&mut g, sc, vec![k_rms], ksh, dt);
    g.kept
        .push(TensorType::new([Seqs, Heads, HeadDim, Hidden], dt));
    let dop = Delta {
        scale: (DK as f32).recip(),
        state: Some(3),
        tree: false,
        householder: HH as u32,
    };
    let args = vec![q_n, k_n, v_r, decay, rate, sl, po];
    let out = nd(&mut g, Op::Delta(dop), args, vec![r, h, dv], dt);
    finish_entry(&mut g, ps, out);
    g
}

fn prod_pins(act_bf: bool, mm_bf: bool, w_bf: bool) -> (Pins, u16) {
    let af = if act_bf { BF16_FORM } else { F32_FORM };
    let mf = if mm_bf { BF16_FORM } else { F32_FORM };
    let wf = if w_bf { BF16_FORM } else { F32_FORM };
    let mut pins = Pins::default()
        .activations(af)
        .outputs(af)
        .site(Site::Matmul, mf);
    for i in 0..3 {
        pins = pins.pin(PROJ_NAMES[i], BF16_FORM).pin(CONV_NAMES[i], wf);
    }
    let mut bits = 0u16;
    for s in 0..3u16 {
        bits |= (u16::from(mm_bf) << s)
            | (u16::from(w_bf) << (3 + s))
            | (u16::from(act_bf) << (6 + s))
            | (u16::from(act_bf) << (9 + s));
    }
    (pins, bits)
}

fn no_fallback_conv(plan: &Plan) -> bool {
    !plan
        .steps
        .iter()
        .any(|s| matches!(s.rule, "intel_conv1d" | "conv" | "conv_span"))
}

/// Audits decode and prompt lowering invariance on GDP graphs.
pub fn ct_prod_invar() {
    let (b70, arc) = (b70_platform(), arc_b70_platform());
    let modes = [
        ("bf16_wf32", true, true, false),
        ("bf16_wbf16", true, true, true),
        ("f32_wf32", false, false, false),
        ("mmf32_actbf16", true, false, false),
        ("mmbf16_actf32", false, true, false),
    ];
    for seqs in [1u64, 4] {
        let g = gdp_prod_graph(seqs);
        for &(tag, act_bf, mm_bf, w_bf) in &modes {
            let (pins, want_bits) = prod_pins(act_bf, mm_bf, w_bf);
            let want_fl = Arg::count(conv_tri_flags(want_bits, Keeping::Stores));
            for plat in [&b70, &arc] {
                let mut first = None;
                for rows in INVAR_MS {
                    let p = lower_with(plat, &g, &[(Rows, rows)], pins.clone(), None);
                    let hits: Vec<_> = p.steps.iter().filter(|s| s.rule == RULE).collect();
                    assert!(hits.len() == 1 && no_fallback_conv(&p), "{tag} m={rows}");
                    let st = hits[0];
                    let ls = st.launches();
                    assert_eq!(st.kernel.entry().as_ref(), ENTRY);
                    assert!(ls.len() == 1 && ls[0].args[22] == want_fl, "{tag} m={rows}");
                    let mut cov = st.covers.clone();
                    cov.sort_unstable();
                    let rfs: Vec<_> = st.reads.iter().take(6).map(|r| r.form.name()).collect();
                    let afs: Vec<_> = st.also.iter().map(|a| a.form.name()).collect();
                    let sig = (rfs, st.write.form.name(), afs, cov);
                    if let Some(w) = &first {
                        assert_eq!(&sig, w, "{tag} s={seqs}: flipped at m={rows}");
                    } else {
                        first = Some(sig);
                    }
                }
            }
        }
    }
    let g4 = gdp_prod_graph(4);
    let def_bf = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    let (pk_f, cm_f) = (
        Arg::count(conv_tri_flags(0x0fff, Keeping::Peeks)),
        Arg::count(conv_tri_flags(0x0fff, Keeping::Commits)),
    );
    for rows in INVAR_MS {
        let p = lower_with(&arc, &g4, &[(Rows, rows), (PEEK, 1)], def_bf.clone(), None);
        let h: Vec<_> = p.steps.iter().filter(|s| s.rule == RULE).collect();
        assert!(h.len() == 2 && no_fallback_conv(&p), "peek m={rows}");
        let (l0, l1) = (h[0].launches(), h[1].launches());
        assert_eq!((l0.len(), l1.len()), (1, 1), "peek launches m={rows}");
        assert!(h.iter().all(|s| s.kernel.entry().as_ref() == ENTRY));
        assert_eq!([&l0[0].args[22], &l1[0].args[22]], [&pk_f, &cm_f]);
    }
}

fn slot_survives(plan: &Plan, slot: Slot) -> bool {
    let end = |s: &Slot| s.offset + s.bytes();
    let after = plan.steps.iter().skip_while(|s| s.rule != RULE).skip(1);
    let mut wr = after.flat_map(|s| s.also.iter().chain([&s.write]));
    wr.all(|w| w.buffer != slot.buffer || end(w) <= slot.offset || end(&slot) <= w.offset)
}

/// Checks every card case lowers cleanly and preserves outputs.
pub fn ct_cases_readable() {
    for (io_bf, w_bf) in [(false, false), (true, false), (true, true)] {
        let g = ct_card_graph(4, CARD_WIDTHS, io_bf, w_bf);
        for rows in CARD_MS {
            let p = ct_card_plan(&g, rows as u64, io_bf, w_bf);
            let n = p.steps.iter().filter(|s| s.rule == RULE).count();
            assert!(n == 1 && no_fallback_conv(&p), "m={rows}");
            assert!((p.kept.len(), p.outputs.len()) == (3, 1));
            assert!(p.kept.iter().all(|&(_, ks)| slot_survives(&p, ks)));
            let tri = p.steps.iter().find(|s| s.rule == RULE).unwrap();
            assert_eq!(tri.kernel.entry().as_ref(), ENTRY, "entry m={rows}");
            assert!(
                [tri.write, tri.also[0], tri.also[1]]
                    .iter()
                    .all(|s| s.bytes() > 0)
            );
        }
    }
}

fn arc_b70_platform() -> Platform {
    let mut p = b70_platform();
    p.name = "Intel(R) Arc(TM) Pro B70 Graphics".into();
    p
}

/// Checks B70 selection, commit-twin args, and generic fallbacks.
pub fn ct_lower_gate() {
    let (b70, arc, other) = (b70_platform(), arc_b70_platform(), other_platform());
    for plat in [&b70, &arc] {
        for &widths in &[[3072u64, 9216, 4608], CARD_WIDTHS] {
            for (io_bf, w_bf) in [(false, false), (false, true), (true, false), (true, true)] {
                let g = tri_graph(4, widths, io_bf, w_bf, true);
                for rows in [1u64, 4, 16, 64] {
                    let p = lower_tri(plat, &g, &[(Rows, rows)], io_bf, w_bf, None);
                    let st: Vec<_> = p.steps.iter().filter(|s| s.rule == RULE).collect();
                    assert_eq!(st.len(), 1, "w={widths:?} r={rows}: {:?}", plan_rules(&p));
                    assert_eq!(
                        (
                            st[0].kernel.entry().as_ref(),
                            st[0].launches().len(),
                            st[0].launches()[0].args.len()
                        ),
                        (ENTRY, 1, 23)
                    );
                    assert!(no_fallback_conv(&p));
                }
            }
        }
    }
    for rows in [4u64, 64] {
        let g = tri_graph(4, CARD_WIDTHS, true, false, true);
        let pk = lower_tri(&b70, &g, &[(Rows, rows), (PEEK, 1)], true, false, None);
        let ps: Vec<_> = pk.steps.iter().filter(|s| s.rule == RULE).collect();
        assert_eq!(ps.len(), 2, "PEEK twin r={rows}: {:?}", plan_rules(&pk));
        let (pa, ca) = (&ps[0].launches()[0].args, &ps[1].launches()[0].args);
        assert!(pa[11] != pa[12] && pa[11] != pa[13] && pa[12] != pa[13]);
        assert!(ca[12] == ca[11] && ca[13] == ca[11]);
        assert!((0..3).all(|i| ca[14 + i] == ca[8 + i]) && ca[14] != ca[15] && ca[14] != ca[16]);
    }
    let (g_off, g_many) = (
        tri_graph(2, [64, 128, 96], false, false, false),
        tri_graph(65_536, [16, 16, 16], false, false, false),
    );
    let off = |pl: &Platform, g: &Graph, r: u64, k| lower_tri(pl, g, &[(Rows, r)], false, false, k);
    let has = |p: &Plan, e: &str| p.steps.iter().any(|s| s.kernel.entry().as_ref() == e);
    // Prompts keep the three launches apart.
    assert!(!has(&off(&b70, &g_off, 65, None), ENTRY));
    assert!(has(&off(&b70, &g_off, 64, None), ENTRY));
    for p in [
        off(&other, &g_off, 4, None),
        off(&other, &g_off, 256, None),
        off(&b70, &g_off, 4, Some("intel_conv_tri:on=0")),
        off(&b70, &g_off, 256, Some("intel_conv_tri:on=0")),
        off(&b70, &g_off, 65, None),
        off(&b70, &g_off, 65_537, None),
        off(&b70, &g_many, 4, None),
    ] {
        assert!(!p.steps.iter().any(|s| s.rule == RULE));
    }
    let exe = std::env::current_exe().expect("current test exe");
    let st = Command::new(exe)
        .args(["--exact", "ct_kill_probe", "--nocapture"])
        .env(GDP_FUSE_KILL, "1")
        .status()
        .expect("spawn kill probe");
    assert!(st.success(), "kill probe failed: {st}");
}

/// Child-process probe verifying `TESSERA_DISABLE_INTEL_GDP_FUSE=1`.
pub fn ct_kill_probe() {
    if gdp_fuse_allowed() {
        return;
    }
    let g = tri_graph(2, [64, 128, 96], false, false, false);
    for r in [4u64, 256] {
        let plan = lower_tri(&b70_platform(), &g, &[(Rows, r)], false, false, None);
        assert!(
            !plan.steps.iter().any(|s| s.rule == RULE),
            "{:?}",
            plan_rules(&plan)
        );
    }
}

/// Checks B70 `ocloc` zero-spill and SLM bound.
pub fn ct_check_slm(src: &str, tag: &str, cap: usize) {
    check_ze_limits(src, tag);
    let tmp = std::path::PathBuf::from(format!("/tmp/tessera-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let (od, sf) = (tmp.join("bin"), tmp.join("k.cl"));
    std::fs::create_dir_all(&od).expect("mkdir slm dir");
    std::fs::write(&sf, src).expect("write cl");
    if let Ok(res) = Command::new("ocloc")
        .args(["compile", "-device", "0xe223", "-options", "", "-file"])
        .arg(&sf)
        .arg("-out_dir")
        .arg(&od)
        .output()
    {
        assert!(res.status.success(), "{tag}: ocloc slm check failed");
        let bin = std::fs::read_dir(&od)
            .expect("list out_dir")
            .filter_map(|e| Some(e.ok()?.path()))
            .find(|p| p.extension().is_some_and(|e| e == "bin"))
            .expect("missing .bin");
        if let Ok(elf) = Command::new("readelf")
            .args(["-p", ".ze_info"])
            .arg(&bin)
            .output()
        {
            let slms = ze_fields(&String::from_utf8_lossy(&elf.stdout), "slm_size:");
            assert!(
                slms.iter().all(|&v| v <= cap),
                "{tag}: slm {slms:?} > {cap}"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

/// Verifies `ocloc -device 0xe223` zero-spill and SLM bounds.
pub fn ct_ocloc_gate() {
    ct_check_slm(conv_tri_source(), "conv_tri", 0);
}

struct Lcg(u64);

impl Lcg {
    fn vec(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
                lo + (((self.0 >> 40) as u32) as f32 / ((1u32 << 24) as f32)) * (hi - lo)
            })
            .collect()
    }
}

#[derive(Clone, Copy)]
struct TriSpec {
    seqs: usize,
    rows: usize,
    widths: [usize; 3],
    io_bits: u16,
    keeping: Keeping,
}

struct TriData {
    spec: TriSpec,
    x: [Vec<f32>; 3],
    w: [Vec<f32>; 3],
    st: [Vec<f32>; 3],
    slots: Vec<u32>,
    positions: Vec<u32>,
}

fn build_data(spec: TriSpec, slots: Vec<u32>, positions: Vec<u32>, seed: u64) -> TriData {
    let mut rng = Lcg(seed);
    TriData {
        spec,
        x: spec.widths.map(|w| rng.vec(spec.rows * w, -1.2, 1.2)),
        w: spec.widths.map(|w| rng.vec(w * 4, -0.6, 0.6)),
        st: spec.widths.map(|w| rng.vec(spec.seqs * 3 * w, -1.0, 1.0)),
        slots,
        positions,
    }
}

fn bit_set(bits: u16, pos: u16) -> bool {
    ((bits >> pos) & 1) != 0
}

fn ref_arm(data: &TriData, arm: usize) -> (Vec<f32>, Vec<f32>) {
    let (sp, w, a) = (data.spec, data.spec.widths[arm], arm as u16);
    let b = |off| bit_set(sp.io_bits, off + a);
    let (x_bf, w_bf, o_bf, m_bf) = (b(0), b(3), b(6), b(9));
    let (out_w, keep_w) = (sp.keeping != Keeping::Commits, sp.keeping != Keeping::Peeks);
    let (mut st, mut out) = (data.st[arm].clone(), vec![0.0f32; sp.rows * w]);
    let (mut prev, mut last) = (vec![u32::MAX; sp.seqs], vec![0.0f32; sp.seqs * w]);
    for r in 0..sp.rows {
        let s = data.slots[r] as usize;
        if s >= sp.seqs {
            continue;
        }
        let (pos, sb) = (data.positions[r], s * 3 * w);
        let is_dup = pos == prev[s];
        prev[s] = pos;
        if !is_dup {
            if pos == 0 {
                st[sb..sb + 3 * w].fill(0.0);
            }
            for c in 0..w {
                let rx = data.x[arm][r * w + c];
                let xv = if x_bf { round_bf16(rx) } else { rx };
                let tw = [0, 1, 2, 3].map(|k| {
                    let v = data.w[arm][c * 4 + k];
                    if w_bf { round_bf16(v) } else { v }
                });
                let (h0, h1, h2) = (st[sb + c], st[sb + w + c], st[sb + 2 * w + c]);
                if out_w {
                    let mut acc = h0 * tw[0] + h1 * tw[1] + h2 * tw[2] + xv * tw[3];
                    if m_bf {
                        acc = round_bf16(acc);
                    }
                    last[s * w + c] = acc / (1.0 + (-acc).exp());
                }
                (st[sb + c], st[sb + w + c], st[sb + 2 * w + c]) = (h1, h2, xv);
            }
        }
        if out_w {
            for c in 0..w {
                let y = last[s * w + c];
                out[r * w + c] = if o_bf { round_bf16(y) } else { y };
            }
        }
    }
    (out, if keep_w { st } else { data.st[arm].clone() })
}

fn ref_tri(data: &TriData) -> ([Vec<f32>; 3], [Vec<f32>; 3]) {
    let [(o0, s0), (o1, s1), (o2, s2)] = [0, 1, 2].map(|a| ref_arm(data, a));
    ([o0, o1, o2], [s0, s1, s2])
}

pub(super) fn emit_fbuf(out: &mut String, name: &str, vals: &[f32], bf16: bool) {
    let ty = if bf16 { "ushort" } else { "float" };
    let _ = writeln!(out, "static const {ty} {name}[{}]={{", vals.len().max(1));
    for row in vals.chunks(if bf16 { 16 } else { 10 }) {
        for &x in row {
            let _ = if bf16 {
                write!(out, "0x{:04x}u,", f2bf(x))
            } else {
                write!(out, "{x:.9e}f,")
            };
        }
        out.push('\n');
    }
    let _ = writeln!(out, "{}}};", if vals.is_empty() { "0\n" } else { "" });
}

fn emit_u32(out: &mut String, name: &str, vals: &[u32]) {
    let _ = writeln!(out, "static const uint {name}[{}]={{", vals.len().max(1));
    for row in vals.chunks(20) {
        for &x in row {
            let _ = write!(out, "{x}u,");
        }
        out.push('\n');
    }
    let _ = writeln!(out, "{}}};", if vals.is_empty() { "0\n" } else { "" });
}

pub(super) fn driver_header() -> String {
    format!(
        "{HOST_RT}
static ushort ct_f2bf_h(float x) {{ uint b; memcpy(&b,&x,4); return (ushort)((b+0x7fffu+((b>>16u)&1u))>>16u); }}
extern void {ENTRY}(
    const void*,const void*,const void*,const void*,const void*,const void*,
    const uint*,const uint*,const float*,const float*,const float*,
    void*,void*,void*,float*,float*,float*,
    uint,uint,uint,uint,uint,uint);
static const void *g_x[3],*g_w[3];
static const uint *g_sl,*g_po;
static const float *g_s[3];
static void *g_o[3];
static float *g_k[3];
static uint g_seqs,g_wn[3],g_rows,g_flags;
static void thunk_ct(void) {{
    {ENTRY}(g_x[0],g_w[0],g_x[1],g_w[1],g_x[2],g_w[2],g_sl,g_po,
        g_s[0],g_s[1],g_s[2],g_o[0],g_o[1],g_o[2],g_k[0],g_k[1],g_k[2],
        g_seqs,g_wn[0],g_wn[1],g_wn[2],g_rows,g_flags);
}}
static void launch_ct(
    const void *x[3],const void *w[3],const uint *sl,const uint *po,
    const float *s[3],void *o[3],float *k[3],
    uint seqs,const uint wn[3],uint rows,uint flags) {{
    for(int a=0;a<3;a++){{ g_x[a]=x[a]; g_w[a]=w[a]; g_s[a]=s[a]; g_o[a]=o[a]; g_k[a]=k[a]; g_wn[a]=wn[a]; }}
    g_sl=sl; g_po=po; g_seqs=seqs; g_rows=rows; g_flags=flags;
    run_grid((((wn[0]+wn[1]+wn[2])>>2u)+63u)/64u, seqs, 64, thunk_ct);
}}
static int check_step(
    const void *x[3],const void *w[3],const uint *sl,const uint *po,
    float *k[3],float *sn[3],const float *ro[3],const float *rs[3],
    uint seqs,const uint wn[3],const uint obf[3],uint rows,uint fl,
    uint flags,float tol) {{
    uint gm=0x{GUARD_MAGIC:08x}u, is_c=flags&1u, is_pk=(flags>>1u)&1u, exp_f=(flags>>2u)&1u;
    size_t sb[3], sln[3], ol[3], ob[3]; uchar *os[3]; void *oa[3]; const float *ss[3]={{k[0],k[1],k[2]}};
    for(int a=0;a<3;a++){{
        sln[a]=(size_t)seqs*3ULL*wn[a]; sb[a]=sln[a]*4ULL; ol[a]=(size_t)rows*wn[a];
        ob[a]=ol[a]*(obf[a]?2ULL:4ULL); os[a]=(uchar*)malloc(ob[a]+16ULL);
        memset(os[a],0x3c,ob[a]+16ULL); memcpy(sn[a],k[a],sb[a]);
        for(int g=0;g<4;g++) memcpy(os[a]+ob[a]+(size_t)g*4ULL,&gm,4);
    }}
    oa[0]=os[0]; oa[1]=is_c?os[0]:os[1]; oa[2]=is_c?os[0]:os[2];
    launch_ct(x,w,sl,po,ss,oa,k,seqs,wn,rows,fl);
    int fail=0;
    for(int a=0;a<3;a++) for(int g=0;g<4;g++){{
        uint u,v; memcpy(&u,os[a]+ob[a]+(size_t)g*4ULL,4); memcpy(&v,((uchar*)k[a])+sb[a]+(size_t)g*4ULL,4);
        if(u!=gm||v!=gm) fail=1;
    }}
    if(is_c){{ for(size_t i=0;i<ob[0];i++) if(os[0][i]!=0x3cu) fail=2; }}
    else {{
        float md=0.0f;
        for(int a=0;a<3;a++) for(size_t i=0;i<ol[a];i++){{
            float got=obf[a]?idl_bf2f_h(((ushort*)os[a])[i]):((float*)os[a])[i];
            float d=fabsf(got-ro[a][i]); if(d>md) md=d;
        }}
        if(exp_f?(md<=tol):(md>tol)){{ fprintf(stderr,\"md=%g exp=%u\\n\",md,exp_f); fail=3; }}
    }}
    if(is_pk) for(int a=0;a<3;a++) if(memcmp(k[a],sn[a],sb[a])) fail=4;
    if(rs) for(int a=0;a<3;a++) for(size_t i=0;i<sln[a];i++) if(fabsf(k[a][i]-rs[a][i])>tol) fail=5;
    for(int a=0;a<3;a++) free(os[a]);
    return fail;
}}
"
    )
}

pub(super) fn cl_units() -> Vec<(&'static str, String)> {
    vec![("conv_tri", format!("{CL_SHIM}\n{}", conv_tri_source()))]
}

/// One sequential step checked by the host-C OpenCL driver.
pub struct CtInterpStep {
    pub rows: usize,
    pub keeping: Keeping,
    pub x: [Vec<f32>; 3],
    pub slots: Vec<u32>,
    pub positions: Vec<u32>,
    pub want_out: [Vec<f32>; 3],
    pub want_st: Option<[Vec<f32>; 3]>,
    pub tol: f32,
    pub expect_fail: bool,
}

/// Multi-step sequence sharing live kept state across launches.
pub struct CtInterpSeq {
    pub seqs: usize,
    pub widths: [usize; 3],
    pub io_bits: u16,
    pub w: [Vec<f32>; 3],
    pub init_st: Option<[Vec<f32>; 3]>,
    pub steps: Vec<CtInterpStep>,
}

fn emit_seq(drv: &mut String, sid: usize, seq: &CtInterpSeq) {
    let p = format!("is{sid}");
    for a in 0..3 {
        let wb = bit_set(seq.io_bits, 3 + a as u16);
        emit_fbuf(drv, &format!("{p}_w{a}"), &seq.w[a], wb);
        if let Some(st) = &seq.init_st {
            emit_fbuf(drv, &format!("{p}_i{a}"), &st[a], false);
        }
    }
    for (k, st) in seq.steps.iter().enumerate() {
        for a in 0..3 {
            let xb = bit_set(seq.io_bits, a as u16);
            emit_fbuf(drv, &format!("{p}_{k}_x{a}"), &st.x[a], xb);
            emit_fbuf(drv, &format!("{p}_{k}_ro{a}"), &st.want_out[a], false);
            if let Some(rs) = &st.want_st {
                emit_fbuf(drv, &format!("{p}_{k}_rs{a}"), &rs[a], false);
            }
        }
        emit_u32(drv, &format!("{p}_{k}_sl"), &st.slots);
        emit_u32(drv, &format!("{p}_{k}_po"), &st.positions);
    }
    let obf = [0, 1, 2].map(|a| u32::from(bit_set(seq.io_bits, 6 + a as u16)));
    let sb = seq.widths.map(|w| seq.seqs * 3 * w * 4);
    let init = if seq.init_st.is_some() {
        format!(
            "const float *is[3]={{{p}_i0,{p}_i1,{p}_i2}}; for(int a=0;a<3;a++) memcpy(ks[a],is[a],sb[a]);"
        )
    } else {
        String::new()
    };
    let (w, s) = (seq.widths, sb);
    let _ = writeln!(
        drv,
        "static int run_{p}(void) {{
    uint gm=0x{GUARD_MAGIC:08x}u, wn[3]={{{}u,{}u,{}u}}, obf[3]={{{}u,{}u,{}u}};
    size_t sb[3]={{{}ULL,{}ULL,{}ULL}}; const void *ws[3]={{{p}_w0,{p}_w1,{p}_w2}};
    float *ks[3],*sn[3]; int fail=0;
    for(int a=0;a<3;a++){{ ks[a]=(float*)calloc(sb[a]+16ULL,1); sn[a]=(float*)malloc(sb[a]);
        for(int g=0;g<4;g++) memcpy(((uchar*)ks[a])+sb[a]+(size_t)g*4ULL,&gm,4); }}
    {init}",
        w[0], w[1], w[2], obf[0], obf[1], obf[2], s[0], s[1], s[2],
    );
    for (k, st) in seq.steps.iter().enumerate() {
        let fl = conv_tri_flags(seq.io_bits, st.keeping);
        let mf = u32::from(st.keeping == Keeping::Commits)
            | (u32::from(st.keeping == Keeping::Peeks) << 1)
            | (u32::from(st.expect_fail) << 2);
        let rs_d = if st.want_st.is_some() {
            format!("const float *rs[3]={{{p}_{k}_rs0,{p}_{k}_rs1,{p}_{k}_rs2}};")
        } else {
            String::new()
        };
        let rs_a = if st.want_st.is_some() { "rs" } else { "NULL" };
        let _ = writeln!(
            drv,
            "    {{ const void *xs[3]={{{p}_{k}_x0,{p}_{k}_x1,{p}_{k}_x2}};
      const float *ro[3]={{{p}_{k}_ro0,{p}_{k}_ro1,{p}_{k}_ro2}}; {rs_d}
      if(check_step(xs,ws,{p}_{k}_sl,{p}_{k}_po,ks,sn,ro,{rs_a},{}u,wn,obf,{}u,{fl}u,{mf}u,{:.9e}f)) fail=1+{k}; }}",
            seq.seqs, st.rows, st.tol,
        );
    }
    drv.push_str("    for(int a=0;a<3;a++){ free(ks[a]); free(sn[a]); }\n    return fail;\n}\n");
}

/// Runs real `intel_conv_tri` OpenCL kernel against `tessera_interp` sequences.
pub fn ct_check_interp(seqs: &[CtInterpSeq]) {
    let mut drv = driver_header();
    for (i, s) in seqs.iter().enumerate() {
        emit_seq(&mut drv, i, s);
    }
    drv.push_str("int main(void) {\n");
    for i in 0..seqs.len() {
        let _ = writeln!(drv, "    if (run_is{i}()) return 1;");
    }
    drv.push_str("    return 0;\n}\n");
    run_host_cl("ct_interp", &cl_units(), &drv);
}

fn parity_seq(spec: TriSpec, sl: &[u32], po: &[u32], seed: u64, tol: f32) -> CtInterpSeq {
    let d = build_data(spec, sl.to_vec(), po.to_vec(), seed);
    let (ro, rs) = ref_tri(&d);
    let step = CtInterpStep {
        rows: spec.rows,
        keeping: spec.keeping,
        x: d.x,
        slots: d.slots,
        positions: d.positions,
        want_out: ro,
        want_st: Some(rs),
        tol,
        expect_fail: false,
    };
    CtInterpSeq {
        seqs: spec.seqs,
        widths: spec.widths,
        io_bits: spec.io_bits,
        w: d.w,
        init_st: Some(d.st),
        steps: vec![step],
    }
}

/// Runs host-C parity across modes, dtypes, resets, dups.
pub fn ct_parity_gate() {
    let mk = |r, w, b, k| TriSpec {
        seqs: 3,
        rows: r,
        widths: w,
        io_bits: b,
        keeping: k,
    };
    let (sl0, po0) = (&[0u32, 2, 0, 0, 2, 0][..], &[4u32, 0, 4, 0, 0, 1][..]);
    let (sl1, po1) = (&[1u32, 0, 1, 2, 0][..], &[2u32, 0, 3, 5, 1][..]);
    let (sl2, po2) = (&[0u32, 1, 0, 2, 1][..], &[3u32, 1, 4, 0, 1][..]);
    let cases = [
        (mk(6, [64, 192, 96], 0, Keeping::Stores), sl0, po0, 13, 1e-4),
        (
            mk(5, [76, 132, 84], 0x0fff, Keeping::Stores),
            sl1,
            po1,
            29,
            1e-2,
        ),
        (
            mk(5, [64, 128, 96], 0x01c7, Keeping::Peeks),
            sl2,
            po2,
            47,
            1e-2,
        ),
        (
            mk(6, [64, 192, 96], 0, Keeping::Commits),
            sl0,
            po0,
            13,
            1e-4,
        ),
    ];
    let mut seqs: Vec<_> = cases
        .into_iter()
        .map(|(s, sl, po, sd, t)| parity_seq(s, sl, po, sd, t))
        .collect();
    let mut bad = build_data(
        mk(6, [64, 192, 96], 0, Keeping::Stores),
        sl0.into(),
        po0.into(),
        13,
    );
    let (go, _) = ref_tri(&bad);
    bad.x[2][0] += 3.0;
    assert!(max_abs_diff(&go[2], &ref_tri(&bad).0[2]) > 1e-2);
    let neg = CtInterpStep {
        rows: 6,
        keeping: Keeping::Stores,
        x: bad.x,
        slots: bad.slots,
        positions: bad.positions,
        want_out: go,
        want_st: None,
        tol: 1e-4,
        expect_fail: true,
    };
    seqs.push(CtInterpSeq {
        seqs: 3,
        widths: [64, 192, 96],
        io_bits: 0,
        w: bad.w,
        init_st: Some(bad.st),
        steps: vec![neg],
    });
    ct_check_interp(&seqs);
}

/// Runs a driver against `intel_conv_tri` on CPU.
pub fn ct_run_host(tag: &str, drv: &str) {
    run_host_cl(tag, &cl_units(), &format!("{}{drv}", driver_header()));
}
