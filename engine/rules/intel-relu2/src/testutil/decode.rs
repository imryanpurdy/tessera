//! Lowering gates of picked MXFP4 products for few rows.

use std::process::Command;

use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::Rows;
use tessera_graph::{
    DType, Dim, DimExpr, Entry, EntryKind, Graph, NodeId, Op, Order, Output, Port, Role, Select,
    Shape as GShape, TensorType, View,
};
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Compute, Device, Pins, Plan, Recipe, Scoped, Site, Source, lower};

use crate::common::MXFP4_KILL;
use crate::flight::UP_ENTRY;
use crate::testutil::base::{b70_platform, other_platform, with_knobs, xe2_platform};
use crate::testutil::group::{StepSig, add_relu2, add_ty, add_weight, make_moe, sig_of};

/// Knob for the same text at every row count.
pub(super) const SAME: &str = "intel_lined_mxfp4:lane_fine_rows=65536";

#[derive(Clone, Copy)]
pub(super) struct GraphCfg {
    count: u64,
    n: u64,
    k: u64,
    top_k: u64,
    x_bf16: bool,
    relu2: bool,
    clamp: f32,
    ep4: bool,
}

impl GraphCfg {
    pub(super) fn new(dims: [u64; 4], x_bf16: bool, relu2: bool, clamp: f32) -> Self {
        let [count, n, k, top_k] = dims;
        Self {
            count,
            n,
            k,
            top_k,
            x_bf16,
            relu2,
            clamp,
            ep4: false,
        }
    }
}

/// Builds a picked MXFP4 graph with optional clamped ReLU^2.
pub(super) fn dec_graph(cfg: GraphCfg) -> Graph {
    let r = DimExpr::from(Rows);
    let [ex, tk, h, f] = [cfg.count, cfg.top_k, cfg.k, cfg.n].map(DimExpr::Const);
    let dt = if cfg.x_bf16 { DType::Bf16 } else { DType::F32 };
    let mut g = Graph::new(vec![Dim::bounded(Rows, 512)]);
    let x = add_ty(
        &mut g,
        Op::Input { entry: 0, port: 0 },
        vec![],
        &[&r, &h],
        dt,
    );
    let ids = add_ty(
        &mut g,
        Op::Input { entry: 0, port: 1 },
        vec![],
        &[&r, &tk],
        DType::U32,
    );
    let w = add_weight(&mut g, "w_up", &[&ex, &f, &h], cfg.ep4);
    let one = DimExpr::Const(1);
    let rs = View::Reshape(GShape(vec![r.clone(), one.clone(), h.clone()]));
    let xr = add_ty(&mut g, Op::View(rs), vec![x], &[&r, &one, &h], dt);
    let ev = View::Expand {
        axis: 1,
        to: tk.clone(),
    };
    let x_in = add_ty(&mut g, Op::View(ev), vec![xr], &[&r, &tk, &h], dt);
    let gat = Op::Select(Select::Gather);
    let wp = add_ty(&mut g, gat, vec![w, ids], &[&r, &tk, &f, &h], DType::F32);
    let mut cur = add_ty(
        &mut g,
        Op::Matmul,
        vec![x_in, wp],
        &[&r, &tk, &f],
        DType::F32,
    );
    if cfg.relu2 {
        cur = add_relu2(&mut g, cur, &[&r, &tk, &f], cfg.clamp);
    }
    let inputs = vec![
        Port {
            role: Role::Logits,
            ty: TensorType::new(vec![r.clone(), h], dt),
        },
        Port {
            role: Role::Picks,
            ty: TensorType::new(vec![r, tk], DType::U32),
        },
    ];
    let outputs = vec![Output {
        role: Role::Logits,
        node: cur,
    }];
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs,
        outputs,
    });
    g
}

pub(super) fn lower_dec(
    p: &Platform,
    cfg: GraphCfg,
    toks: u64,
    yb: bool,
    cp: Compute,
    kn: Option<&str>,
) -> Plan {
    lower_dec_at(p, (&dec_graph(cfg), cfg), toks, yb, cp, kn)
}

/// Lowers a graph that holds the product of `cfg`.
pub(super) fn lower_dec_at(
    p: &Platform,
    (g, cfg): (&Graph, GraphCfg),
    toks: u64,
    yb: bool,
    cp: Compute,
    kn: Option<&str>,
) -> Plan {
    let mx4 = named("mxfp4").expect("mxfp4");
    let xf = if cfg.x_bf16 { BF16_FORM } else { F32_FORM };
    let yf = if yb { BF16_FORM } else { F32_FORM };
    let pins = Pins::all(mx4).activations(xf).outputs(yf);
    let mut dev = Device::default()
        .on(p.clone())
        .pinned(pins)
        .with_compute(cp);
    if cfg.ep4 {
        dev = dev.ranked(vec![0; 4]).as_rank(1);
    }
    let dev = with_knobs(dev, kn.unwrap_or_default());
    lower(g, 0, &[(Rows, toks)], &dev).expect("lower")
}

fn dec_entry(plan: &Plan) -> Option<String> {
    let s = plan.steps.iter().find(|s| s.rule == "intel_mxfp4_dec")?;
    Some(s.kernel.entry().to_string())
}

/// Checks B70 selection, shapes, fallback chips, and knob gates.
pub fn lower_gate() {
    let b70 = b70_platform();
    let entry = |chip: &Platform, cfg, toks, cp, knobs| {
        dec_entry(&lower_dec(chip, cfg, toks, true, cp, knobs))
    };
    let mut ep4 = GraphCfg::new([512, 4096, 768, 10], true, true, 16.0);
    ep4.ep4 = true;
    let shapes = [
        ("tp1", GraphCfg::new([512, 4096, 768, 10], true, true, 16.0)),
        ("tp4", GraphCfg::new([512, 1024, 768, 10], true, true, 16.0)),
        ("ep4", ep4),
    ];
    for (tag, cfg) in shapes {
        for toks in [1u64, 4, 16, 17, 64] {
            let got = entry(&b70, cfg, toks, Compute::Bf16, None);
            assert_eq!(got.as_deref(), Some(UP_ENTRY), "{tag} t={toks}");
        }
    }
    for (r2, cl) in [(false, 0.0), (true, 0.0), (true, 16.0)] {
        for (xb, yb) in [(false, false), (true, false), (false, true), (true, true)] {
            let cfg = GraphCfg::new([64, 256, 768, 4], xb, r2, cl);
            let p = lower_dec(&b70, cfg, 2, yb, Compute::Bf16, None);
            assert_eq!(dec_entry(&p).as_deref(), Some(UP_ENTRY));
        }
    }
    // Eight runs of inputs do not split in three.
    let odd = GraphCfg::new([64, 128, 1024, 4], true, true, 16.0);
    let halves = Some("intel_lined_mxfp4:lane_up_split=2");
    for (knobs, want) in [(None, None), (halves, Some(UP_ENTRY))] {
        let got = entry(&b70, odd, 2, Compute::Bf16, knobs);
        assert_eq!(got.as_deref(), want);
    }

    // Site::Matmul=F32 with BF16 activations keeps mid_bf16=false.
    let mx4 = named("mxfp4").expect("mxfp4");
    let g_mid = dec_graph(shapes[0].1);
    for (mm, want) in [(true, false), (false, true)] {
        let base = Pins::all(mx4).activations(BF16_FORM);
        let pins = if mm {
            base.site(Site::Matmul, F32_FORM)
        } else {
            base.outputs(BF16_FORM)
        };
        let dev = Device::default()
            .on(b70.clone())
            .pinned(pins)
            .with_compute(Compute::Bf16);
        let dev = with_knobs(dev, "");
        let plan = lower(&g_mid, 0, &[(Rows, 1)], &dev).expect("lower mid");
        let step = plan
            .steps
            .iter()
            .find(|s| s.rule == "intel_mxfp4_dec")
            .expect("dec");
        let Source::Fixed { text, .. } = step.kernel.source() else {
            panic!("fixed")
        };
        assert_eq!(
            text.0.iter().any(|t| t.contains("#define MID_BF16 1")),
            want
        );
    }

    let up = shapes[1].1;
    for (toks, want) in [(17, Some(UP_ENTRY)), (64, Some(UP_ENTRY)), (65, None)] {
        let got = entry(&b70, up, toks, Compute::Exact, None);
        assert_eq!(got.as_deref(), want, "exact t={toks}");
    }
    let off = Some("intel_lined_mxfp4:on=0");
    for (chip, toks, knobs) in [
        (&b70, 65u64, None),
        (&other_platform(), 1, None),
        (&xe2_platform("0x56a0"), 1, None),
        (&b70, 1, off),
    ] {
        assert_eq!(entry(chip, up, toks, Compute::Bf16, knobs), None);
    }
    moe_row_inv();
}

fn cover_sig(plan: &Plan, target: NodeId) -> StepSig {
    sig_of(
        plan.steps
            .iter()
            .rfind(|s| s.covers.contains(&target))
            .expect("cover"),
    )
}

fn moe_pins(
    den: &'static dyn tessera_lower::form::Load,
    act: &'static dyn tessera_lower::form::Load,
) -> Pins {
    let mx4 = named("mxfp4").expect("mxfp4");
    Pins::default()
        .pin("down_proj", den)
        .pin("router", BF16_FORM)
        .pin("up_proj", den)
        .pin("w_up", mx4)
        .pin("w_dn", mx4)
        .activations(act)
        .outputs(act)
}

/// Checks odd and even row-count lowering invariance on realistic MoE.
fn moe_row_inv() {
    let (b70, mx8) = (b70_platform(), named("mxfp8").expect("mxfp8"));
    let few = [1u64, 2, 3, 4, 5, 6, 7, 8, 15, 16, 17, 32, 33, 64];
    let many = [65u64, 66, 100, 128];
    // Bits: 1=ep 2=exp 4=rank 8=rt32 16=f32 32=mm32 64=mx8 128=bf16.
    let cases: &[(&str, [u64; 4], u8)] = &[
        ("tp4_bf_ex", [1024, 768, 768, 10], 4),
        ("tp4_mx8_ex", [1024, 768, 768, 10], 68),
        ("tp4_mmf32_ex", [1024, 768, 768, 10], 36),
        ("tp4_rtf32_ex", [1024, 768, 768, 10], 12),
        ("tp4_f32_ex", [1024, 768, 768, 10], 20),
        ("tp4_bf_comp", [1024, 768, 768, 10], 132),
        ("tp4_mmf32_bf", [1024, 768, 768, 10], 164),
        ("tp4_exp_ex", [1024, 768, 768, 10], 2),
        ("ep4_bf_ex", [4096, 768, 768, 10], 5),
        ("ep4_mmf32_ex", [4096, 768, 768, 10], 37),
        ("ep4_bf_comp", [4096, 768, 768, 10], 133),
        ("nar_dn_ex", [1024, 768, 64, 10], 0),
    ];
    for &(tag, dims, f) in cases {
        let (ep, exp, rnk) = (f & 1 != 0, f & 2 != 0, f & 4 != 0);
        let act = if f & 16 != 0 { F32_FORM } else { BF16_FORM };
        let den = if f & 64 != 0 { mx8 } else { BF16_FORM };
        let cp = if f & 128 != 0 {
            Compute::Bf16
        } else {
            Compute::Exact
        };
        let (g, [up, sq, dn, mx]) = make_moe(dims, ep, exp, rnk);
        let mut pins = moe_pins(den, act);
        if f & 32 != 0 {
            pins = pins.site(Site::Matmul, F32_FORM);
        }
        if f & 8 != 0 {
            pins = pins.site(Site::Router, F32_FORM);
        }
        let mut dev = Device::default()
            .on(b70.clone())
            .pinned(pins)
            .with_compute(cp);
        if rnk {
            dev = dev.ranked(vec![0; 4]).as_rank(1);
        }
        let dev = with_knobs(dev, SAME);
        let (mut base_d, mut base_p) = (None, None);
        let prompts = many.iter().filter(|_| cp == Compute::Bf16);
        for &m in few.iter().chain(prompts) {
            let plan = lower(&g, 0, &[(Rows, m)], &dev).expect("lower moe");
            assert_ne!(plan.order(), Order::Any, "{tag} m={m}");
            let snap = [up, sq, dn, mx].map(|n| cover_sig(&plan, n));
            let pf = m >= 65;
            if pf {
                assert_eq!(snap[1].0, "intel_mxfp4_pf", "{tag} m={m}");
            } else {
                let want = [
                    "intel_mxfp4_dec",
                    "intel_mxfp4_dec",
                    "intel_mxfp4_dmix",
                    "intel_mxfp4_dmix",
                ];
                assert_eq!(snap.each_ref().map(|s| s.0.as_str()), want, "{tag} m={m}");
            }
            let slot = if pf { &mut base_p } else { &mut base_d };
            assert_eq!(slot.get_or_insert_with(|| snap.clone()), &snap, "{tag} {m}");
        }
        if let (Some(d), Some(p)) = (&base_d, &base_p) {
            // Numbers of one kernel's own cut start with these.
            let cut = |d: &&String| ["L_", "T_", "P_"].iter().any(|p| d[8..].starts_with(p));
            let [d, p] = [d, p].map(|s| s[1].2.iter().filter(|d| !cut(d)).collect::<Vec<_>>());
            assert_eq!(d, p, "{tag} dec/pf rounding defs");
        }
    }

    // Scoped Compute::Exact under global Compute::Bf16 keeps decode rules.
    let (g, [_, sq, _, mx]) = make_moe([1024, 768, 768, 10], false, false, false);
    let pins = moe_pins(BF16_FORM, BF16_FORM);
    for (gl, lc, pf) in [
        (Compute::Bf16, Compute::Exact, false),
        (Compute::Exact, Compute::Bf16, true),
    ] {
        let sc = vec![Scoped {
            at: "*".into(),
            compute: Some(lc),
            ..Scoped::default()
        }];
        let rec = Recipe {
            pins: pins.clone(),
            compute: gl,
            scoped: sc,
            ..Recipe::default()
        };
        let dev = with_knobs(Device::default().on(b70.clone()).with(&rec), SAME);
        let mut base = None;
        let prompts = many.iter().filter(|_| pf);
        for &m in few.iter().chain(prompts) {
            let plan = lower(&g, 0, &[(Rows, m)], &dev).expect("scoped");
            let pair = (cover_sig(&plan, sq), cover_sig(&plan, mx));
            if m >= 65 {
                assert_eq!(
                    (pair.0.0.as_str(), plan.order()),
                    ("intel_mxfp4_pf", Order::PerConfig)
                );
            } else {
                assert_eq!(
                    [pair.0.0.as_str(), pair.1.0.as_str()],
                    ["intel_mxfp4_dec", "intel_mxfp4_dmix"]
                );
                assert_eq!(base.get_or_insert_with(|| pair.clone()), &pair, "m={m}");
            }
        }
    }
}

/// Spawns child probe to verify runtime kill switch disables rule.
pub fn kill_gate() {
    let cfg = GraphCfg::new([512, 4096, 768, 10], true, true, 16.0);
    let plan = lower_dec(&b70_platform(), cfg, 1, true, Compute::Bf16, None);
    assert_eq!(dec_entry(&plan).as_deref(), Some(UP_ENTRY));
    let mut cmd = Command::new(std::env::current_exe().expect("exe"));
    let out = cmd
        .args(["--exact", "dec_kill_probe", "--nocapture"])
        .env(MXFP4_KILL, "1")
        .output()
        .expect("spawn");
    assert!(
        out.status.success(),
        "kill probe: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Verifies decode lowering obeys the runtime kill switch env var.
#[allow(
    clippy::disallowed_methods,
    reason = "reads MXFP4 kill switch guarded by kill_gate"
)]
pub fn kill_probe() {
    let killed = std::env::var_os(MXFP4_KILL).as_deref() == Some(std::ffi::OsStr::new("1"));
    let cfg = GraphCfg::new([512, 4096, 768, 10], true, true, 16.0);
    let p = lower_dec(&b70_platform(), cfg, 1, true, Compute::Bf16, None);
    assert_eq!(dec_entry(&p).as_deref(), (!killed).then_some(UP_ENTRY));
}
