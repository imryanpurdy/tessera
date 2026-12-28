//! Lowering gates of picked MXFP4 down products with their mix.

use std::process::Command;

use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::Rows;
use tessera_graph::{
    DType, Dim, DimExpr, Graph, Op, Order, PathSeg, Placement, Port, Role, Select, TensorType,
    View, Weight,
};
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Arg, Compute, Device, Knobs, Pins, Plan, Recipe, Scoped, Site, lower};
use tessera_testkit::graphs::{push_node, push_picked_entry};

use super::base::{b70_platform, other_platform, with_knobs};
use super::decode::SAME;
use super::group::{add_ty, sig_of, step_defs};
use crate::common::MXFP4_KILL;
use crate::flight::MIX_ENTRY;

/// Rule name registered by `down_mix`.
const RULE: &str = "intel_mxfp4_dmix";

pub(super) fn dmix_graph(dims: [u64; 6], bf16: bool, ep: bool) -> Graph {
    dmix_graph_at(dims, bf16, ep, None)
}

fn dmix_graph_at(dims: [u64; 6], bf16: bool, ep: bool, fixed_m: Option<u64>) -> Graph {
    let [ex, kt, n, k, stride, off] = dims;
    let dt = if bf16 { DType::Bf16 } else { DType::F32 };
    let dims_g = if fixed_m.is_some() {
        vec![]
    } else {
        vec![Dim::bounded(Rows, 2048)]
    };
    let mut g = Graph::new(dims_g);
    let r = fixed_m.map_or_else(|| DimExpr::from(Rows), DimExpr::Const);
    let [tk, nd, kd, exd, sd] = [kt, n, k, ex, stride].map(DimExpr::Const);
    let x = add_ty(
        &mut g,
        Op::Input { entry: 0, port: 0 },
        vec![],
        &[&r, &tk, &kd],
        dt,
    );
    let ids = add_ty(
        &mut g,
        Op::Input { entry: 0, port: 1 },
        vec![],
        &[&r, &tk],
        DType::U32,
    );
    let gw = add_ty(
        &mut g,
        Op::Input { entry: 0, port: 2 },
        vec![],
        &[&r, &tk],
        dt,
    );
    let mut w_ty = TensorType::new(vec![exd.clone(), sd, kd.clone()], dt);
    if ep {
        w_ty.placement = Placement::Split { axis: 0, groups: 0 };
    }
    g.weights.push(Weight {
        path: vec![PathSeg::Field("w".into())],
        ty: w_ty.clone(),
    });
    let mut w = push_node(&mut g, Op::Weight(0), vec![], w_ty);
    if stride != n || off != 0 {
        let sl = View::Slice {
            axis: 1,
            start: DimExpr::Const(off),
            len: nd.clone(),
        };
        w = add_ty(&mut g, Op::View(sl), vec![w], &[&exd, &nd, &kd], dt);
    }
    let gat = Op::Select(Select::Gather);
    let wp = add_ty(&mut g, gat, vec![w, ids], &[&r, &tk, &nd, &kd], dt);
    let dn = add_ty(&mut g, Op::Matmul, vec![x, wp], &[&r, &tk, &nd], dt);
    let out = add_ty(&mut g, Op::Mix(1), vec![dn, gw], &[&r, &nd], dt);
    let xp = Port {
        role: Role::Logits,
        ty: TensorType::new(vec![r.clone(), tk.clone(), kd], dt),
    };
    let ip = Port {
        role: Role::Tokens,
        ty: TensorType::new(vec![r.clone(), tk.clone()], DType::U32),
    };
    push_picked_entry(&mut g, xp, ip, out);
    g.entries[0].inputs.push(Port {
        role: Role::Logits,
        ty: TensorType::new(vec![r, tk], dt),
    });
    g
}

fn lower_dmix(
    p: &Platform,
    g: &Graph,
    t: u64,
    bf: bool,
    ep: Option<(usize, u32)>,
    kn: Option<&str>,
) -> Plan {
    lower_dmix_at(p, g, t, bf, Compute::Exact, ep, kn)
}

pub(super) fn lower_dmix_at(
    p: &Platform,
    g: &Graph,
    t: u64,
    bf: bool,
    cp: Compute,
    ep: Option<(usize, u32)>,
    kn: Option<&str>,
) -> Plan {
    let mx4 = named("mxfp4").expect("mxfp4");
    let form = if bf { BF16_FORM } else { F32_FORM };
    let pins = Pins::default()
        .pin("w", mx4)
        .activations(form)
        .outputs(form);
    let dev = Device::default()
        .on(p.clone())
        .pinned(pins)
        .with_compute(cp);
    let mut dev = with_knobs(dev, kn.unwrap_or_default());
    if let Some((ranks, rank)) = ep {
        dev = dev.ranked(vec![0; ranks]).as_rank(rank);
    }
    lower(g, 0, &[(Rows, t)], &dev).expect("lower")
}

fn plan_rules(plan: &Plan) -> Vec<String> {
    plan.steps.iter().map(|s| s.rule.to_string()).collect()
}

fn dmix_entry(p: &Plan) -> Option<String> {
    Some(
        p.steps
            .iter()
            .find(|s| s.rule == RULE)?
            .kernel
            .entry()
            .to_string(),
    )
}

/// Checks B70 selection, invariance, regressions, and fallbacks.
pub fn dmix_lowering_gate() {
    let (b70, other) = (b70_platform(), other_platform());
    for bf in [true, false] {
        let g = dmix_graph([512, 10, 768, 4096, 768, 0], bf, false);
        for t in [1u64, 4, 16, 17, 64] {
            let p = lower_dmix(&b70, &g, t, bf, None, None);
            assert_eq!(dmix_entry(&p).as_deref(), Some(MIX_ENTRY));
            assert!(!p.steps.iter().any(|s| s.rule == "picked"));
        }
        let pf = lower_dmix_at(&b70, &g, 65, bf, Compute::Bf16, None, None);
        assert!(dmix_entry(&pf).is_none() && pf.steps.iter().any(|s| s.rule == "intel_mxfp4_pf"));
    }
    let tp4 = dmix_graph([512, 10, 768, 1024, 768, 0], true, false);
    let ep4 = dmix_graph([512, 10, 768, 4096, 768, 0], true, true);
    for (g, ep) in [(&tp4, None), (&ep4, Some((4, 1)))] {
        for t in [1u64, 16, 64] {
            let p = lower_dmix(&b70, g, t, true, ep, None);
            assert_eq!(dmix_entry(&p).as_deref(), Some(MIX_ENTRY));
        }
    }
    for dims in [
        [64u64, 4, 64, 1024, 64, 0],
        [64, 4, 64, 512, 64, 0],
        [64, 4, 128, 1024, 128, 0],
    ] {
        let g = dmix_graph(dims, true, false);
        let p = lower_dmix(&b70, &g, 2, true, None, None);
        assert_eq!(dmix_entry(&p).as_deref(), Some(MIX_ENTRY));
    }
    let gb = dmix_graph([512, 10, 768, 4096, 768, 0], true, false);
    // Three blocks of inputs are no whole run.
    let short = dmix_graph([64, 4, 64, 96, 64, 0], true, false);
    for p in [
        lower_dmix(&other, &gb, 1, true, None, None),
        lower_dmix(&b70, &gb, 1, true, None, Some("intel_lined_mxfp4:on=0")),
        lower_dmix(&b70, &gb, 65, true, None, None),
        lower_dmix(&b70, &short, 1, true, None, None),
    ] {
        let r = plan_rules(&p);
        assert!(
            !r.iter().any(|x| x == RULE) && r.iter().any(|x| x == "picked"),
            "{r:?}"
        );
    }
    dmix_row_invar();
}

/// Checks odd/even row invariance, scoped compute, and fixed-row knobs.
fn dmix_row_invar() {
    let (b70, mx4) = (b70_platform(), named("mxfp4").expect("mxfp4"));
    let few = [1u64, 2, 3, 4, 5, 6, 7, 8, 15, 16, 17, 32, 33, 64];
    let many = [65u64, 66, 100, 128];
    // Bits: 1=bf16 2=ep4 4=mm32 8=comp_bf16.
    let cfgs: &[(&str, [u64; 4], u8)] = &[
        ("tp4_bf_ex", [512, 10, 768, 1024], 1),
        ("tp4_f32_ex", [512, 10, 768, 1024], 0),
        ("tp4_mmf32", [512, 10, 768, 1024], 5),
        ("tp4_bf_cp", [512, 10, 768, 1024], 9),
        ("ep4_bf_ex", [512, 10, 768, 4096], 3),
        ("ep4_mmf32", [512, 10, 768, 4096], 7),
        ("ep4_bf_cp", [512, 10, 768, 4096], 11),
        ("nar_bf_ex", [64, 10, 64, 1024], 1),
        ("nar_f32_ex", [64, 10, 64, 1024], 0),
    ];
    for &(tag, [ex, kt, n, k], fl) in cfgs {
        let (bf, ep) = (fl & 1 != 0, fl & 2 != 0);
        let cp = if fl & 8 != 0 {
            Compute::Bf16
        } else {
            Compute::Exact
        };
        let g = dmix_graph([ex, kt, n, k, n, 0], bf, ep);
        let form = if bf { BF16_FORM } else { F32_FORM };
        let mut pins = Pins::default()
            .pin("w", mx4)
            .activations(form)
            .outputs(form);
        if fl & 4 != 0 {
            pins = pins.site(Site::Matmul, F32_FORM);
        }
        let mut dev = Device::default()
            .on(b70.clone())
            .pinned(pins)
            .with_compute(cp);
        if ep {
            dev = dev.ranked(vec![0; 4]).as_rank(1);
        }
        let dev = with_knobs(dev, SAME);
        let (mut ds, mut ps) = (None, None);
        let prompts = many.iter().filter(|_| cp == Compute::Bf16);
        for &m in few.iter().chain(prompts) {
            let plan = lower(&g, 0, &[(Rows, m)], &dev).expect("invar");
            assert_ne!(plan.order(), Order::Any, "{tag} m={m}");
            let pf = m >= 65;
            let rule = if pf { "intel_mxfp4_pf" } else { RULE };
            let sig = sig_of(plan.steps.iter().find(|s| s.rule == rule).expect("step"));
            if !pf {
                assert_eq!(sig.1, MIX_ENTRY, "{tag} m={m}");
            }
            let slot = if pf { &mut ps } else { &mut ds };
            assert_eq!(slot.get_or_insert_with(|| sig.clone()), &sig, "{tag} m={m}");
        }
    }

    // Scoped Compute::Exact under global Compute::Bf16 keeps down_mix.
    let g = dmix_graph([512, 10, 768, 1024, 768, 0], true, false);
    let pins = Pins::default()
        .pin("w", mx4)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    for (gl, lc, pf) in [
        (Compute::Bf16, Compute::Exact, false),
        (Compute::Exact, Compute::Bf16, true),
    ] {
        let sc = vec![Scoped {
            at: "*".into(),
            compute: Some(lc),
            ..Scoped::default()
        }];
        let dev = Device::default().on(b70.clone()).with(&Recipe {
            pins: pins.clone(),
            compute: gl,
            scoped: sc,
            ..Recipe::default()
        });
        let dev = with_knobs(dev, "");
        let prompts = many.iter().filter(|_| pf);
        for &m in few.iter().chain(prompts) {
            let plan = lower(&g, 0, &[(Rows, m)], &dev).expect("scoped");
            let want = if m >= 65 { "intel_mxfp4_pf" } else { RULE };
            assert!(plan.steps.iter().any(|s| s.rule == want), "scoped m={m}");
            assert_eq!(plan.order(), Order::PerConfig, "scoped m={m}");
        }
    }

    // Fixed-dim graph resolves row knobs by token count.
    let g_fix = dmix_graph_at([512, 10, 768, 1024, 768, 0], true, false, Some(2));
    for (spec, on) in [
        ("intel_lined_mxfp4:on=0,rows=16..64", true),
        ("intel_lined_mxfp4:on=0,rows=1..8", false),
    ] {
        let mut shape = Knobs::default();
        shape.parse(spec).expect("row knob");
        let rec = Recipe {
            pins: pins.clone(),
            shape,
            ..Recipe::default()
        };
        let dev = Device::default()
            .on(b70.clone())
            .with(&rec)
            .with_compute(Compute::Exact);
        let dev = with_knobs(dev, "");
        let plan = lower(&g_fix, 0, &[], &dev).expect("fixed");
        assert_eq!(plan.steps.iter().any(|s| s.rule == RULE), on, "{spec}");
    }
}

/// Spawns a child with `TESSERA_DISABLE_INTEL_MXFP4=1` to verify fallback.
pub fn dmix_kill_gate() {
    let g = dmix_graph([512, 10, 768, 4096, 768, 0], true, false);
    assert!(
        lower_dmix(&b70_platform(), &g, 1, true, None, None)
            .steps
            .iter()
            .any(|s| s.rule == RULE)
    );
    let mut cmd = Command::new(std::env::current_exe().expect("exe"));
    let st = cmd
        .env(MXFP4_KILL, "1")
        .args(["--exact", "dmix_kill_probe"])
        .status()
        .expect("spawn");
    assert!(st.success(), "kill probe exited {st}");
}

/// Child probe asserting `TESSERA_DISABLE_INTEL_MXFP4=1` stays on generic.
#[allow(
    clippy::disallowed_methods,
    reason = "reads the MXFP4 kill switch guarded by dmix_kill_gate"
)]
pub fn dmix_kill_probe() {
    let killed = std::env::var_os(MXFP4_KILL).as_deref() == Some(std::ffi::OsStr::new("1"));
    let g = dmix_graph([512, 10, 768, 4096, 768, 0], true, false);
    let r = plan_rules(&lower_dmix(&b70_platform(), &g, 1, true, None, None));
    assert_eq!(r.iter().any(|x| x == RULE), !killed, "{r:?}");
    if killed {
        assert!(r.iter().any(|x| x == "picked"), "{r:?}");
    }
}

/// Verifies launch arguments and the numbers in the text.
pub fn dmix_abi_gate() {
    let g = dmix_graph([512, 10, 768, 4096, 800, 16], true, true);
    let plan = lower_dmix(&b70_platform(), &g, 4, true, Some((4, 1)), None);
    let step = plan.steps.iter().find(|s| s.rule == RULE).expect("dmix");
    assert!((step.reads.len(), step.also.is_empty()) == (4, true));
    let launches = step.kernel.launches(step);
    assert_eq!((launches.len(), launches[0].args.len()), (1, 5));
    let buffer = |a: &Arg| matches!(a, Arg::Buffer(..));
    assert!(launches[0].args.iter().all(buffer));
    let defs = step_defs(step);
    for (name, value) in [
        ("N", 768),
        ("K", 4096),
        ("COUNT", 128),
        ("STRIDE", 800),
        ("OFFSET", 16),
        ("REPEAT", 1),
        ("FIRST", 128),
        ("TOP", 10),
    ] {
        let want = format!("#define L_{name} {value}u");
        assert!(defs.contains(&want), "{want}: {defs:?}");
    }
    assert_eq!(&*step.kernel.entry(), MIX_ENTRY);
}
