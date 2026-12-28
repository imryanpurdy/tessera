//! Lowering, ocloc, and host-CPU parity gates for GDP gates.

use std::fmt::Write;
use std::process::Command;

use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{Rows, Seqs};
use tessera_graph::{
    Act, Conv, DType, Delta, Dim, DimExpr, Entry, EntryKind, Graph, Node, NodeId, Op, Output,
    PathSeg, Port, Role, Row, Shape as GShape, Stage, TensorType, View, Weight,
};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Compute, Device, Pins, Plan, lower};

use crate::common::GDP_FUSE_KILL;
use crate::gdp_gates::{ENTRY_BF16, ENTRY_F32, GDP_TILE_M, gdp_text};
use crate::testutil::{
    CARD_ROWS, CL_SHIM, GdpGateIn, GdpGateSpec, HOST_RT, INVAR_ROWS, b70_platform, check_ze_limits,
    f2bf, gen_vec, other_platform, ref_gdp_decay_beta, ref_gdp_flags, round_bf16, run_host_cl,
    slot_readable, step_sig,
};

/// Graph parameters for GDP decay+beta lowering gates.
#[derive(Clone, Copy, Default)]
struct GateGraphCfg {
    k: u64,
    n_decay: u64,
    hh: u64,
    decay_lower: Option<f32>,
    row_bias: bool,
    x_bf16: bool,
    expose_mul: bool,
    share_dmm: bool,
}

impl GateGraphCfg {
    fn base(k: u64, n_decay: u64, x_bf16: bool) -> Self {
        Self {
            k,
            n_decay,
            hh: 3,
            x_bf16,
            ..Self::default()
        }
    }
}

pub(super) fn gate_spec(d: [usize; 4], lb: Option<f32>, x_bf: bool, out_bf: bool) -> GdpGateSpec {
    GdpGateSpec {
        rows: d[0],
        k: d[1],
        n_decay: d[2],
        n_beta: d[3],
        decay_lower: lb,
        x_bf16: x_bf,
        bias_bf16: out_bf,
        a_bf16: out_bf,
        decay_bf16: out_bf,
        beta_bf16: out_bf,
    }
}

fn push_nd(g: &mut Graph, op: Op, args: Vec<NodeId>, shape: Vec<DimExpr>, dt: DType) -> NodeId {
    let id = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        op,
        args,
        ty: TensorType::new(shape, dt),
        numerics: None,
    });
    id
}

fn push_wt(g: &mut Graph, name: &str, shape: Vec<DimExpr>, dt: DType) -> NodeId {
    let idx = g.weights.len() as u32;
    g.weights.push(Weight {
        path: vec![PathSeg::Field(name.into())],
        ty: TensorType::new(shape.clone(), dt),
    });
    push_nd(g, Op::Weight(idx), vec![], shape, dt)
}

fn bcast_vec(g: &mut Graph, v: NodeId, rows: &DimExpr, n: &DimExpr, dt: DType) -> NodeId {
    let one = DimExpr::Const(1);
    let rsh = push_nd(
        g,
        Op::View(View::Reshape(GShape(vec![one.clone(), n.clone()]))),
        vec![v],
        vec![one, n.clone()],
        dt,
    );
    push_nd(
        g,
        Op::View(View::Expand {
            axis: 0,
            to: rows.clone(),
        }),
        vec![rsh],
        vec![rows.clone(), n.clone()],
        dt,
    )
}

fn push_st(g: &mut Graph, st: Stage, args: Vec<NodeId>, sh: Vec<DimExpr>) -> NodeId {
    push_nd(g, Op::Row(Row(vec![st])), args, sh, DType::F32)
}

fn push_rsh(g: &mut Graph, x: NodeId, sh: Vec<DimExpr>) -> NodeId {
    push_nd(
        g,
        Op::View(View::Reshape(GShape(sh.clone()))),
        vec![x],
        sh,
        DType::F32,
    )
}

/// Builds a Mistral 5 GDP decay + beta subgraph.
fn build_gdp_graph(cfg: GateGraphCfg) -> Graph {
    let (r, c) = (DimExpr::from(Rows), DimExpr::Const);
    let (k, nd, hh, nb) = (c(cfg.k), c(cfg.n_decay), c(cfg.hh), c(cfg.n_decay * cfg.hh));
    let x_dt = if cfg.x_bf16 { DType::Bf16 } else { DType::F32 };
    let mut g = Graph::new(vec![Dim::bounded(Rows, 4096)]);
    let x_sh = vec![r.clone(), k.clone()];
    let x = push_nd(
        &mut g,
        Op::Input { entry: 0, port: 0 },
        vec![],
        x_sh.clone(),
        x_dt,
    );
    let w_beta = push_wt(&mut g, "w_beta", vec![nb.clone(), k.clone()], DType::F32);
    let w_decay = push_wt(&mut g, "w_decay", vec![nd.clone(), k.clone()], DType::F32);
    let dt_bias = push_wt(&mut g, "dt_bias", vec![nd.clone()], DType::F32);
    let a_log = push_wt(&mut g, "a_log", vec![nd.clone()], DType::F32);
    let b_sh = vec![r.clone(), nb];
    let b_mm = push_nd(
        &mut g,
        Op::Matmul,
        vec![x, w_beta],
        b_sh.clone(),
        DType::F32,
    );
    let b_sig = push_st(&mut g, Stage::Act(Act::Sigmoid), vec![b_mm], b_sh);
    let beta = push_rsh(&mut g, b_sig, vec![r.clone(), nd.clone(), hh.clone()]);
    let a_exp = push_st(&mut g, Stage::Act(Act::Exp), vec![a_log], vec![nd.clone()]);
    let a_neg = push_st(&mut g, Stage::Scale(-1.0), vec![a_exp], vec![nd.clone()]);
    let a_bc = bcast_vec(&mut g, a_neg, &r, &nd, DType::F32);
    let d_sh = vec![r.clone(), nd.clone()];
    let d_mm = push_nd(
        &mut g,
        Op::Matmul,
        vec![x, w_decay],
        d_sh.clone(),
        DType::F32,
    );
    let b_bc = if cfg.row_bias {
        let rsh = push_rsh(&mut g, dt_bias, vec![r.clone(), c(1)]);
        let exp = Op::View(View::Expand {
            axis: 1,
            to: nd.clone(),
        });
        push_nd(&mut g, exp, vec![rsh], d_sh.clone(), DType::F32)
    } else {
        bcast_vec(&mut g, dt_bias, &r, &nd, DType::F32)
    };
    let d_add = push_st(&mut g, Stage::Add, vec![d_mm, b_bc], d_sh.clone());
    let d_sp = push_st(&mut g, Stage::Act(Act::Softplus), vec![d_add], d_sh.clone());
    let mut decay = push_st(&mut g, Stage::Mul, vec![d_sp, a_bc], d_sh.clone());
    let inner_mul = decay;
    if let Some(lb) = cfg.decay_lower {
        let s1 = push_st(&mut g, Stage::Shift(-lb), vec![decay], d_sh.clone());
        let rl = push_st(&mut g, Stage::Act(Act::Relu), vec![s1], d_sh.clone());
        decay = push_st(&mut g, Stage::Shift(lb), vec![rl], d_sh.clone());
    }
    let beta_out = push_st(&mut g, Stage::Scale(1.0), vec![beta], vec![r, nd, hh]);
    let out_of = |node| Output {
        role: Role::Logits,
        node,
    };
    let mut outputs = vec![out_of(decay), out_of(beta_out)];
    if cfg.expose_mul {
        outputs.push(out_of(inner_mul));
    }
    if cfg.share_dmm {
        outputs.push(out_of(push_st(&mut g, Stage::Scale(2.0), vec![d_mm], d_sh)));
    }
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![Port {
            role: Role::Logits,
            ty: TensorType::new(x_sh, x_dt),
        }],
        outputs,
    });
    g
}

/// Builds a Mistral-5 GDP producer-and-consumer graph.
pub(crate) fn full_gdp_graph(heads: u64, lb: Option<f32>, gate_rsh: bool, bcast: bool) -> Graph {
    let (hid, dk, dv, hh, win) = (3072u64, 128u64, 64u64, 3u64, 4u64);
    let (r, c) = (DimExpr::from(Rows), DimExpr::Const);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 4096), Dim::fixed(Seqs, 4)]);
    let inp =
        |g: &mut Graph, p, sh, dt| push_nd(g, Op::Input { entry: 0, port: p }, vec![], sh, dt);
    let h_raw = inp(&mut g, 0, vec![r.clone(), c(hid)], DType::F32);
    let slots = inp(&mut g, 1, vec![r.clone()], DType::U32);
    let pos = inp(&mut g, 2, vec![r.clone()], DType::U32);
    let wt2 = |g: &mut Graph, nm, a, b| push_wt(g, nm, vec![c(a), c(b)], DType::F32);
    let wt1 = |g: &mut Graph, nm, a| push_wt(g, nm, vec![c(a)], DType::F32);
    let nw = wt1(&mut g, "attn_norm", hid);
    let h_sh = vec![r.clone(), c(hid)];
    let h_in = push_st(
        &mut g,
        Stage::RmsNorm { eps: 1e-5 },
        vec![h_raw, nw],
        h_sh.clone(),
    );
    let mm = |g: &mut Graph, x, w, n| {
        push_nd(g, Op::Matmul, vec![x, w], vec![r.clone(), c(n)], DType::F32)
    };
    let [wq, wk, wv, wog, wb, wd, qt, kt, vt, wo] = [
        ("wq", heads * dk, hid),
        ("wk", heads * hh * dk, hid),
        ("wv", heads * hh * dv, hid),
        ("wo_gate", heads * dv, hid),
        ("w_beta", heads * hh, hid),
        ("w_decay", heads, hid),
        ("q_conv1d", heads * dk, win),
        ("k_conv1d", heads * hh * dk, win),
        ("v_conv1d", heads * hh * dv, win),
        ("wo", hid, heads * dv),
    ]
    .map(|(n, a, b)| wt2(&mut g, n, a, b));
    let [a_log, dt_bias, o_norm] = [("a_log", heads), ("dt_bias", heads), ("o_norm", heads * dv)]
        .map(|(n, a)| wt1(&mut g, n, a));
    for w in [heads * dk, heads * hh * dk, heads * hh * dv] {
        g.kept.push(TensorType::new(
            vec![DimExpr::from(Seqs), c(win - 1), c(w)],
            DType::F32,
        ));
    }
    g.kept.push(TensorType::new(
        vec![DimExpr::from(Seqs), c(heads), c(dk), c(dv)],
        DType::F32,
    ));
    let conv = |g: &mut Graph, x_in, wp, t, w, ki, out_sh| {
        let sh = vec![r.clone(), c(w)];
        let proj = push_nd(g, Op::Matmul, vec![x_in, wp], sh.clone(), DType::F32);
        let op = Op::Conv(Conv {
            dilation: 1,
            state: Some(ki),
            tree: false,
        });
        let cv = push_nd(g, op, vec![proj, t, slots, pos], sh.clone(), DType::F32);
        let sl = push_st(g, Stage::Act(Act::Silu), vec![cv], sh);
        push_rsh(g, sl, out_sh)
    };
    let q_sh = vec![r.clone(), c(heads), c(dk)];
    let k_sh = vec![r.clone(), c(heads), c(hh), c(dk)];
    let v_sh = vec![r.clone(), c(heads), c(hh), c(dv)];
    let q_r = conv(&mut g, h_in, wq, qt, heads * dk, 0, q_sh.clone());
    let k_r = conv(&mut g, h_in, wk, kt, heads * hh * dk, 1, k_sh.clone());
    let v_r = conv(&mut g, h_in, wv, vt, heads * hh * dv, 2, v_sh);
    let g_m = mm(&mut g, h_in, wog, heads * dv);
    let b_mm = mm(&mut g, h_in, wb, heads * hh);
    let b_sig = push_st(
        &mut g,
        Stage::Act(Act::Sigmoid),
        vec![b_mm],
        vec![r.clone(), c(heads * hh)],
    );
    let rate = push_rsh(&mut g, b_sig, vec![r.clone(), c(heads), c(hh)]);
    let d_m = mm(&mut g, h_in, wd, heads);
    let eps = 1e-6 / dk as f32;
    let q_rms = push_st(&mut g, Stage::Rms { eps }, vec![q_r], q_sh);
    let k_rms = push_st(&mut g, Stage::Rms { eps }, vec![k_r], k_sh.clone());
    let k_sc = push_st(
        &mut g,
        Stage::Scale((dk as f32).sqrt().recip()),
        vec![k_rms],
        k_sh,
    );
    let a_exp = push_st(&mut g, Stage::Act(Act::Exp), vec![a_log], vec![c(heads)]);
    let a_neg = push_st(&mut g, Stage::Scale(-1.0), vec![a_exp], vec![c(heads)]);
    let (db_op, an_op) = if bcast {
        (
            bcast_vec(&mut g, dt_bias, &r, &c(heads), DType::F32),
            bcast_vec(&mut g, a_neg, &r, &c(heads), DType::F32),
        )
    } else {
        (dt_bias, a_neg)
    };
    let d_sh = vec![r.clone(), c(heads)];
    let d_add = push_st(&mut g, Stage::Add, vec![d_m, db_op], d_sh.clone());
    let d_sp = push_st(&mut g, Stage::Act(Act::Softplus), vec![d_add], d_sh.clone());
    let mut decay = push_st(&mut g, Stage::Mul, vec![d_sp, an_op], d_sh.clone());
    if let Some(low) = lb {
        let s1 = push_st(&mut g, Stage::Shift(-low), vec![decay], d_sh.clone());
        let rl = push_st(&mut g, Stage::Act(Act::Relu), vec![s1], d_sh.clone());
        decay = push_st(&mut g, Stage::Shift(low), vec![rl], d_sh);
    }
    let op = Op::Delta(Delta {
        scale: (dk as f32).recip(),
        state: Some(3),
        tree: false,
        householder: hh as u32,
    });
    let delta = push_nd(
        &mut g,
        op,
        vec![q_rms, k_sc, v_r, decay, rate, slots, pos],
        vec![r.clone(), c(heads), c(dv)],
        DType::F32,
    );
    let (hd_sh, hdv_sh) = (
        vec![r.clone(), c(heads), c(dv)],
        vec![r.clone(), c(heads * dv)],
    );
    let (d_mul, g_in, g_sh) = if gate_rsh {
        (delta, push_rsh(&mut g, g_m, hd_sh.clone()), hd_sh.clone())
    } else {
        (push_rsh(&mut g, delta, hdv_sh.clone()), g_m, hdv_sh.clone())
    };
    let gate = push_st(&mut g, Stage::Act(Act::Silu), vec![g_in], g_sh.clone());
    let gated = push_st(&mut g, Stage::Mul, vec![d_mul, gate], g_sh);
    let g_rms = if gate_rsh {
        gated
    } else {
        push_rsh(&mut g, gated, hd_sh.clone())
    };
    let normed = push_st(&mut g, Stage::Rms { eps: 1e-5 }, vec![g_rms], hd_sh);
    let flat = push_rsh(&mut g, normed, hdv_sh.clone());
    let scaled = push_st(&mut g, Stage::Mul, vec![flat, o_norm], hdv_sh);
    let out = mm(&mut g, scaled, wo, hid);
    let port = |role, sh, dt| Port {
        role,
        ty: TensorType::new(sh, dt),
    };
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: vec![
            port(Role::Tokens, h_sh, DType::F32),
            port(Role::Slots, vec![r.clone()], DType::U32),
            port(Role::Positions, vec![r], DType::U32),
        ],
        outputs: vec![Output {
            role: Role::Logits,
            node: out,
        }],
    });
    g
}

fn lower_gdp(
    plat: &Platform,
    cfg: GateGraphCfg,
    rows: u64,
    out_bf16: bool,
    compute: Compute,
    knob: Option<&str>,
) -> Plan {
    let g = build_gdp_graph(cfg);
    let x_form = if cfg.x_bf16 { BF16_FORM } else { F32_FORM };
    let y_form = if out_bf16 { BF16_FORM } else { F32_FORM };
    let pins = Pins::all(BF16_FORM).activations(x_form).outputs(y_form);
    let mut dev = Device::default()
        .on(plat.clone())
        .pinned(pins)
        .with_compute(compute);
    for spec in knob.unwrap_or_default().split_whitespace() {
        dev.knobs
            .parse(spec)
            .unwrap_or_else(|e| panic!("knob {spec}: {e}"));
    }
    lower(&g, 0, &[(Rows, rows)], &dev).expect("lower gdp plan")
}

fn gdp_entry(plan: &Plan) -> Option<String> {
    plan.steps
        .iter()
        .find(|s| s.rule == "intel_gdp_decay_beta")
        .map(|s| s.kernel.entry().to_string())
}

/// Verifies B70 TP1/TP4 lowering, F32/BF16 X, clamps, and fallbacks.
pub fn lower_gate() {
    let b70 = b70_platform();
    for (n_decay, tag) in [(24u64, "tp1"), (6, "tp4")] {
        for x_bf16 in [false, true] {
            let want = if x_bf16 { ENTRY_BF16 } else { ENTRY_F32 };
            for decay_lower in [None, Some(-20.0f32)] {
                let cfg = GateGraphCfg {
                    decay_lower,
                    ..GateGraphCfg::base(3072, n_decay, x_bf16)
                };
                for rows in [1u64, 4, 16, 64] {
                    let p = lower_gdp(&b70, cfg, rows, false, Compute::Bf16, None);
                    let rules: Vec<&str> = p.steps.iter().map(|s| s.rule).collect();
                    assert_eq!(
                        gdp_entry(&p).as_deref(),
                        Some(want),
                        "{tag} x={x_bf16} m={rows} {rules:?}"
                    );
                    let st = p
                        .steps
                        .iter()
                        .find(|s| s.rule == "intel_gdp_decay_beta")
                        .unwrap();
                    assert_eq!(st.also.len(), 1, "beta must be emitted via .also");
                }
            }
        }
    }

    let base = GateGraphCfg {
        decay_lower: Some(-20.0),
        ..GateGraphCfg::base(3072, 6, true)
    };
    assert_eq!(
        gdp_entry(&lower_gdp(&b70, base, 4, true, Compute::Bf16, None)).as_deref(),
        Some(ENTRY_BF16)
    );
    // Exposing inner_mul keeps the lower clamp separate (bit 10 clear).
    let exp_cfg = GateGraphCfg {
        expose_mul: true,
        ..base
    };
    let exp_p = lower_gdp(&b70, exp_cfg, 4, false, Compute::Bf16, None);
    let exp_st = exp_p
        .steps
        .iter()
        .find(|s| s.rule == "intel_gdp_decay_beta")
        .expect("unclamped gdp");
    let exp_la = exp_st.launches();
    let exp_fl = match &exp_la[0].args[12] {
        tessera_lower::Arg::Value(v) => u32::from_le_bytes(v[..4].try_into().unwrap()),
        _ => panic!("expected gdp flags"),
    };
    assert_eq!((exp_fl >> 10) & 1, 0, "exposed mul must not fuse clamp");
    assert!(
        exp_p.steps.len()
            > lower_gdp(&b70, base, 4, false, Compute::Bf16, None)
                .steps
                .len()
    );

    let off_cases = [
        (
            &b70,
            GateGraphCfg {
                share_dmm: true,
                decay_lower: None,
                ..base
            },
            4u64,
            Compute::Bf16,
            None,
        ),
        (&b70, base, 4097, Compute::Bf16, None),
        (&b70, base, 4, Compute::Exact, None),
        (
            &b70,
            GateGraphCfg {
                row_bias: true,
                ..base
            },
            6,
            Compute::Bf16,
            None,
        ),
        (&other_platform(), base, 1, Compute::Bf16, None),
        (
            &b70,
            base,
            1,
            Compute::Bf16,
            Some("intel_gdp_decay_beta:on=0"),
        ),
    ];
    for (plat, cfg, rows, comp, knob) in off_cases {
        assert_eq!(
            gdp_entry(&lower_gdp(plat, cfg, rows, false, comp, knob)),
            None
        );
    }
}

/// Verifies odd and even row-count lowering invariance across 1..=64.
pub fn invar_gate() {
    let b70 = b70_platform();
    let cfgs = [
        (6u64, None, false, true, true),
        (6, Some(-20.0), false, true, false),
        (6, None, true, true, false),
        (6, None, false, false, false),
        (4, None, false, true, true),
        (24, None, false, true, true),
    ];
    for (heads, lb, bcast, act_bf, vec_f32) in cfgs {
        let g = full_gdp_graph(heads, lb, true, bcast);
        let af = if act_bf { BF16_FORM } else { F32_FORM };
        let mut pins = Pins::all(BF16_FORM).activations(af).outputs(af);
        if vec_f32 {
            pins = pins
                .pin("dt_bias", F32_FORM)
                .pin("a_log", F32_FORM)
                .pin("o_norm", F32_FORM);
        }
        let dev = Device::default()
            .on(b70.clone())
            .pinned(pins)
            .with_compute(Compute::Bf16);
        let mut first = String::new();
        for (idx, &m) in INVAR_ROWS.iter().enumerate() {
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            assert!(
                gdp_entry(&plan).is_some(),
                "gdp missing h={heads} lb={lb:?} bc={bcast} bf={act_bf} vf={vec_f32} m={m}: {:?}",
                plan.steps.iter().map(|s| s.rule).collect::<Vec<_>>()
            );
            let sig = step_sig(&plan, "intel_gdp_decay_beta", true, Some((0, m as u32)));
            if idx == 0 {
                first = sig;
            } else {
                assert_eq!(sig, first, "gdp flip h={heads} lb={lb:?} bf={act_bf} m={m}");
            }
        }
    }
    // F32 weight behind BF16 broadcast view stays unfused.
    let g_narrow = full_gdp_graph(6, None, true, true);
    let pins_narrow = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM)
        .pin("dt_bias", F32_FORM);
    let dev_narrow = Device::default()
        .on(b70)
        .pinned(pins_narrow)
        .with_compute(Compute::Bf16);
    for m in [1u64, 2, 3, 4, 16, 64] {
        assert_eq!(
            gdp_entry(&lower(&g_narrow, 0, &[(Rows, m)], &dev_narrow).unwrap()),
            None
        );
    }
}

/// Checks card plans lower to `intel_gdp_decay_beta` and stay readable.
pub fn cases_readable() {
    for bf16 in [true, false] {
        let want_dt = if bf16 { DType::Bf16 } else { DType::F32 };
        let want_ent = if bf16 { ENTRY_BF16 } else { ENTRY_F32 };
        for &rows in &CARD_ROWS {
            let plan = gdp_card_plan(rows as u64, bf16);
            assert_eq!(plan.inputs[0].form.dtype(), want_dt);
            let step = plan
                .steps
                .iter()
                .find(|s| s.rule == "intel_gdp_decay_beta")
                .expect("gdp");
            assert_eq!(step.kernel.entry().as_ref(), want_ent);
            assert!(
                slot_readable(&plan, step.write)
                    && step.also.len() == 1
                    && slot_readable(&plan, step.also[0])
            );
        }
    }
}

/// Builds a Nano TP4 card graph (`k=3072, n_decay=6, hh=3`).
pub fn gdp_card_graph(x_bf16: bool) -> Graph {
    build_gdp_graph(GateGraphCfg::base(3072, 6, x_bf16))
}

/// Lowers the Nano TP4 card graph at `rows`.
pub fn gdp_card_plan(rows: u64, bf16: bool) -> Plan {
    gdp_plan_on(&b70_platform(), rows, bf16, None)
}

/// As `gdp_card_plan`, for one platform and knob.
pub fn gdp_plan_on(plat: &Platform, rows: u64, bf16: bool, knob: Option<&str>) -> Plan {
    let cfg = GateGraphCfg::base(3072, 6, bf16);
    lower_gdp(plat, cfg, rows, bf16, Compute::Bf16, knob)
}

/// Generates deterministic Nano TP4 inputs and weights for `rows`.
pub fn gdp_card_data(rows: usize) -> (Vec<f32>, [Vec<f32>; 4]) {
    let (k, nd, nb) = (3072usize, 6usize, 18usize);
    (
        gen_vec(rows * k, 0.08, 901),
        [
            gen_vec(nb * k, 0.12, 902),
            gen_vec(nd * k, 0.12, 903),
            gen_vec(nd, 1.5, 904),
            gen_vec(nd, 0.4, 905),
        ],
    )
}

/// Builds a compact GDP graph and inputs for `tessera_interp` checks.
pub fn gdp_interp_case() -> (Graph, Vec<f32>, [Vec<f32>; 4]) {
    let (rows, k, nd, hh) = (2usize, 64usize, 6usize, 3usize);
    let cfg = GateGraphCfg {
        decay_lower: Some(-20.0),
        ..GateGraphCfg::base(k as u64, nd as u64, false)
    };
    let mut wd = vec![0.0f32; nd * k];
    for (c, &t) in [-18.0f32, -16.0, -15.0, -10.0, 0.0, 21.0]
        .iter()
        .enumerate()
    {
        for j in 0..k {
            wd[c * k + j] = round_bf16(t / (k as f32));
        }
    }
    let wb: Vec<f32> = gen_vec(nd * hh * k, 0.15, 611)
        .into_iter()
        .map(round_bf16)
        .collect();
    (
        build_gdp_graph(cfg),
        vec![1.0; rows * k],
        [wb, wd, vec![0.0; nd], vec![0.0, 0.1, -0.2, 0.5, 0.2, 0.3]],
    )
}

/// Checks host-C `gdp_gates.kernel` directly against `tessera_interp`.
pub fn check_interp(x: &[f32], ws: &[Vec<f32>; 4], want_d: &[f32], want_b: &[f32]) {
    let spec = gate_spec([2, 64, 6, 18], Some(-20.0), false, false);
    let inp = GdpGateIn {
        spec,
        x,
        w_decay: &ws[1],
        dt_bias: &ws[2],
        a_log: &ws[3],
        w_beta: &ws[0],
    };
    let r = ref_gdp_decay_beta(&inp);
    for (&g, &w) in r.decay.iter().zip(want_d) {
        assert!(
            (g - w).abs() <= 1e-5 * w.abs() + 1e-11,
            "decay drift: {g} vs {w}"
        );
    }
    for (&g, &w) in r.beta.iter().zip(want_b) {
        assert!((g - w).abs() <= 1e-5, "beta drift: {g} vs {w}");
    }
    assert_eq!((1.0f32 + (-18.0f32).exp()).ln(), 0.0);
    let (old10, ex10) = ((1.0f32 + (-10.0f32).exp()).ln(), (-10.0f32).exp().ln_1p());
    assert!((ex10 - old10).abs() / ex10 > 1e-4);
    let mut drv = gdp_drv_hdr();
    emit_gdp_case(&mut drv, "c0", &inp, 0, None);
    drv.push_str("int main(void) { return run_c0(); }\n");
    run_host_cl(
        "gdp_interp",
        &[("gdp_f32", format!("{CL_SHIM}\n{}", gdp_text(false, "")))],
        &drv,
    );
}

/// Spawns child probe confirming `TESSERA_DISABLE_INTEL_GDP_FUSE=1`.
pub fn kill_gate() {
    assert_eq!(
        gdp_entry(&gdp_card_plan(1, true)).as_deref(),
        Some(ENTRY_BF16)
    );
    let status = Command::new(std::env::current_exe().expect("test exe"))
        .args(["--exact", "gdp_kill_probe", "--nocapture"])
        .env(GDP_FUSE_KILL, "1")
        .status()
        .expect("spawn gdp kill probe");
    assert!(status.success(), "gdp kill probe exited with {status}");
}

/// Child probe verifying `TESSERA_DISABLE_INTEL_GDP_FUSE` env var.
#[allow(
    clippy::disallowed_methods,
    reason = "reads kill switch verified by kill_gate"
)]
pub fn kill_probe() {
    let killed = std::env::var_os(GDP_FUSE_KILL).as_deref() == Some(std::ffi::OsStr::new("1"));
    assert_eq!(
        gdp_entry(&gdp_card_plan(1, true)).as_deref(),
        (!killed).then_some(ENTRY_BF16)
    );
}

/// Offline `ocloc -device 0xe223` zero-spill check on both entries.
pub fn ocloc_gate() {
    check_ze_limits(gdp_text(false, ""), "gdp_f32");
    check_ze_limits(gdp_text(true, ""), "gdp_bf16");
}

pub(super) fn emit_fbuf(dst: &mut String, name: &str, vals: &[f32], bf16: bool) {
    let ty = if bf16 { "ushort" } else { "uint" };
    let _ = write!(dst, "static const {ty} {name}[{}] = {{", vals.len().max(1));
    if vals.is_empty() {
        dst.push_str("0u};\n");
        return;
    }
    for (i, &v) in vals.iter().enumerate() {
        if i > 0 {
            dst.push(if i % 16 == 0 { '\n' } else { ' ' });
        }
        let bits = if bf16 {
            u32::from(f2bf(v))
        } else {
            v.to_bits()
        };
        let sep = if i + 1 < vals.len() { "," } else { "" };
        let _ = write!(dst, "{bits}u{sep}");
    }
    dst.push_str("};\n");
}

pub(super) fn build_flags(sp: GdpGateSpec, extra_flags: u32) -> u32 {
    extra_flags
        | u32::from(sp.x_bf16)
        | (u32::from(sp.bias_bf16) << 1)
        | (u32::from(sp.a_bf16) << 2)
        | (u32::from(sp.decay_bf16) << 3)
        | (u32::from(sp.beta_bf16) << 4)
        | (u32::from(sp.decay_lower.is_some()) << 10)
}

pub(super) fn gdp_units() -> Vec<(&'static str, String)> {
    vec![
        ("gdp_f32", format!("{CL_SHIM}\n{}", gdp_text(false, ""))),
        ("gdp_bf16", format!("{CL_SHIM}\n{}", gdp_text(true, ""))),
    ]
}

pub(super) fn gdp_drv_hdr() -> String {
    format!(
        "{HOST_RT}
extern void {ENTRY_F32}(const float *, const ushort *, const void *, const void *, const ushort *, void *, void *, uint, uint, uint, uint, float, uint);
extern void {ENTRY_BF16}(const ushort *, const ushort *, const void *, const void *, const ushort *, void *, void *, uint, uint, uint, uint, float, uint);
"
    )
}

/// Emits one host-C parity check function `run_{p}` into `drv`.
fn emit_gdp_case(
    drv: &mut String,
    p: &str,
    inp: &GdpGateIn<'_>,
    extra_flags: u32,
    ref_override: Option<(&[f32], &[f32])>,
) {
    let sp = inp.spec;
    let owned;
    let ((ref_d, ref_b), expect_fail) = match ref_override {
        Some(pair) => (pair, true),
        None => {
            owned = ref_gdp_flags(inp, extra_flags);
            ((owned.decay.as_slice(), owned.beta.as_slice()), false)
        }
    };
    let (flags, entry) = (
        build_flags(sp, extra_flags),
        if sp.x_bf16 { ENTRY_BF16 } else { ENTRY_F32 },
    );
    let sel = |c, a, b| if c { a } else { b };
    emit_fbuf(drv, &format!("{p}_x"), inp.x, sp.x_bf16);
    emit_fbuf(drv, &format!("{p}_wd"), inp.w_decay, true);
    emit_fbuf(drv, &format!("{p}_wb"), inp.w_beta, true);
    emit_fbuf(drv, &format!("{p}_db"), inp.dt_bias, sp.bias_bf16);
    emit_fbuf(drv, &format!("{p}_al"), inp.a_log, sp.a_bf16);
    emit_fbuf(drv, &format!("{p}_rd"), ref_d, false);
    emit_fbuf(drv, &format!("{p}_rb"), ref_b, false);
    let (nd_len, nb_len) = (sp.rows * sp.n_decay, sp.rows * sp.n_beta);
    let (d_ty, b_ty) = (
        sel(sp.decay_bf16, "ushort", "float"),
        sel(sp.beta_bf16, "ushort", "float"),
    );
    let x_pre = sel(sp.x_bf16, "", "(const float *)");
    let (rd_a, rd_b) = (
        sel(sp.decay_bf16, "idl_bf2f_h(", ""),
        sel(sp.decay_bf16, ")", ""),
    );
    let (rb_a, rb_b) = (
        sel(sp.beta_bf16, "idl_bf2f_h(", ""),
        sel(sp.beta_bf16, ")", ""),
    );
    let bf_tol = "fmaxf(1e-4f, fabsf(rv) * 0.02f)";
    let d_tol = sel(
        sp.decay_bf16,
        bf_tol,
        "fmaxf(1e-11f, fabsf(rv) * 2e-5f + (fabsf(rv) > 1e-4f ? 1e-4f : 0.0f))",
    );
    let b_tol = sel(sp.beta_bf16, bf_tol, "1e-4f");
    let (lb_bits, g0, g1) = (
        sp.decay_lower.unwrap_or(0.0).to_bits(),
        sp.n_decay + sp.n_beta,
        sp.rows.div_ceil(GDP_TILE_M),
    );
    let _ = writeln!(
        drv,
        r#"static {d_ty} {p}_yd[{nd_len}]; static {b_ty} {p}_yb[{nb_len}]; static float {p}_lb;
static void {p}_fn(void) {{ {entry}({x_pre}{p}_x, {p}_wd, {p}_db, {p}_al, {p}_wb, {p}_yd, {p}_yb, {rows}u, {nd}u, {nb}u, {k}u, {p}_lb, {flags}u); }}
static int run_{p}(void) {{
    uint lbb = {lb_bits}u; memcpy(&{p}_lb, &lbb, 4);
    memset({p}_yd, 0xA5, sizeof({p}_yd)); memset({p}_yb, 0xA5, sizeof({p}_yb));
    run_grid({g0}u, {g1}u, 128, {p}_fn);
    const float *rd = (const float *){p}_rd, *rb = (const float *){p}_rb;
    int bad = 0; float max_abs = 0.0f;
    for (size_t i = 0; i < {nd_len}; i++) {{ float gv = {rd_a}{p}_yd[i]{rd_b}, rv = rd[i], d = fabsf(gv - rv); if (d > max_abs) max_abs = d; if (isnan(gv) || d > {d_tol}) bad++; }}
    for (size_t i = 0; i < {nb_len}; i++) {{ float gv = {rb_a}{p}_yb[i]{rb_b}, rv = rb[i], d = fabsf(gv - rv); if (d > max_abs) max_abs = d; if (isnan(gv) || d > {b_tol}) bad++; }}
    if ({want_fail}) {{ if (bad == 0) {{ fprintf(stderr, "{p} neg passed: %g\n", max_abs); return 1; }} return 0; }}
    if (bad != 0) {{ fprintf(stderr, "{p} fail: bad=%d max=%g\n", bad, max_abs); return 1; }}
    return 0;
}}"#,
        rows = sp.rows,
        nd = sp.n_decay,
        nb = sp.n_beta,
        k = sp.k,
        want_fail = i32::from(expect_fail),
    );
}

/// Host-C parity across TP1/TP4, k=3072, rows=1/4/17, and extreme logits.
pub fn parity_main() {
    let mut drv = gdp_drv_hdr();
    let cases = [
        ("c0", 1usize, 3072usize, 6usize, 18usize, None, true, false),
        ("c1", 4, 3072, 6, 18, Some(-20.0f32), false, false),
        ("c2", 4, 3072, 24, 72, None, true, false),
        ("c3", 17, 3072, 6, 18, Some(-20.0f32), true, true),
    ];
    for (p, rows, k, nd, nb, lb, x_bf, out_bf) in cases {
        let x = gen_vec(rows * k, 0.08, 100 + rows as u64);
        let wd = gen_vec(nd * k, 0.12, 200 + nd as u64);
        let wb = gen_vec(nb * k, 0.12, 300 + nb as u64);
        let db = gen_vec(nd, 1.5, 400 + nd as u64);
        let al = gen_vec(nd, 0.4, 500 + nd as u64);
        let spec = gate_spec([rows, k, nd, nb], lb, x_bf, out_bf);
        let inp = GdpGateIn {
            spec,
            x: &x,
            w_decay: &wd,
            dt_bias: &db,
            a_log: &al,
            w_beta: &wb,
        };
        emit_gdp_case(&mut drv, p, &inp, 0, None);
    }

    // Extreme logits (+-30, -18, -10) and all BF16 intermediate flags.
    let (k, x) = (64usize, vec![1.0f32; 128]);
    let (mut wd, mut wb) = (vec![0.0f32; 6 * k], vec![0.0f32; 6 * k]);
    for (c, &t) in [-30.0f32, -18.0, -10.0, 0.0, 21.0, 30.0].iter().enumerate() {
        for j in 0..k {
            wd[c * k + j] = t / (k as f32);
            wb[c * k + j] = t / (k as f32);
        }
    }
    let (db, al) = (vec![0.0f32; 6], vec![0.0f32, 0.1, -0.2, 0.5, 0.2, 0.3]);
    let spec = GdpGateSpec {
        bias_bf16: true,
        a_bf16: true,
        ..gate_spec([2, k, 6, 6], Some(-20.0), false, false)
    };
    let ext_in = GdpGateIn {
        spec,
        x: &x,
        w_decay: &wd,
        dt_bias: &db,
        a_log: &al,
        w_beta: &wb,
    };
    emit_gdp_case(&mut drv, "c4", &ext_in, 0, None);
    emit_gdp_case(&mut drv, "c5", &ext_in, 0x3be0, None);
    drv.push_str(
        "int main(void) { return run_c0()||run_c1()||run_c2()||run_c3()||run_c4()||run_c5(); }\n",
    );
    run_host_cl("gdp_main", &gdp_units(), &drv);
}

/// Bit-exact row invariance (m=1,2,4,5,8,16) and negative controls.
pub fn parity_invar() {
    let (k, n_decay, n_beta) = (256usize, 6usize, 18usize);
    let (wd, wb) = (
        gen_vec(n_decay * k, 0.15, 701),
        gen_vec(n_beta * k, 0.15, 702),
    );
    let (db, al, x2) = (
        gen_vec(n_decay, 1.0, 703),
        gen_vec(n_decay, 0.3, 704),
        gen_vec(2 * k, 0.2, 705),
    );
    let spec = gate_spec([2, k, n_decay, n_beta], Some(-20.0), false, false);
    let good_in = GdpGateIn {
        spec,
        x: &x2,
        w_decay: &wd,
        dt_bias: &db,
        a_log: &al,
        w_beta: &wb,
    };
    let good = ref_gdp_decay_beta(&good_in);
    let (mut bad_wd, mut bad_wb) = (wd.clone(), wb.clone());
    bad_wd[0] += 4.0;
    bad_wb[0] += 4.0;
    let mut drv = gdp_drv_hdr();
    let negs = [
        (
            "n0",
            GdpGateIn {
                w_decay: &bad_wd,
                ..good_in
            },
        ),
        (
            "n1",
            GdpGateIn {
                w_beta: &bad_wb,
                ..good_in
            },
        ),
    ];
    for (p, inp) in negs {
        emit_gdp_case(&mut drv, p, &inp, 0, Some((&good.decay, &good.beta)));
    }

    // Bit-exact memcmp row invariance across m=1,2,4,5,8,16.
    let (tracked, dist) = (gen_vec(k, 0.25, 801), gen_vec(16 * k, 0.25, 802));
    emit_fbuf(&mut drv, "iv_wd", &wd, true);
    emit_fbuf(&mut drv, "iv_wb", &wb, true);
    emit_fbuf(&mut drv, "iv_db", &db, false);
    emit_fbuf(&mut drv, "iv_al", &al, false);
    let (lb_bits, g0, max_x, max_d, max_b) = (
        (-20.0f32).to_bits(),
        n_decay + n_beta,
        16 * k,
        16 * n_decay,
        16 * n_beta,
    );
    for (idx, (x_bf16, out_bf16)) in [(false, false), (true, false), (true, true)]
        .into_iter()
        .enumerate()
    {
        let p = format!("iv{idx}");
        let sp = GdpGateSpec {
            bias_bf16: false,
            a_bf16: false,
            ..gate_spec([16, k, n_decay, n_beta], Some(-20.0), x_bf16, out_bf16)
        };
        let (flags, entry) = (
            build_flags(sp, 0),
            if x_bf16 { ENTRY_BF16 } else { ENTRY_F32 },
        );
        emit_fbuf(&mut drv, &format!("{p}_trk"), &tracked, x_bf16);
        emit_fbuf(&mut drv, &format!("{p}_dist"), &dist, x_bf16);
        let (x_ety, y_ety) = (
            if x_bf16 { "ushort" } else { "uint" },
            if out_bf16 { "ushort" } else { "uint" },
        );
        let x_pre = if x_bf16 { "" } else { "(const float *)" };
        let _ = writeln!(
            drv,
            r#"static {x_ety} {p}_x[{max_x}]; static {y_ety} {p}_yd[{max_d}], {p}_yb[{max_b}], {p}_bd[{n_decay}], {p}_bb[{n_beta}];
static uint {p}_m; static float {p}_lb;
static void {p}_fn(void) {{ {entry}({x_pre}{p}_x, iv_wd, iv_db, iv_al, iv_wb, {p}_yd, {p}_yb, {p}_m, {n_decay}u, {n_beta}u, {k}u, {p}_lb, {flags}u); }}
static void {p}_go(uint m, uint sl, int pert) {{
    memcpy({p}_x, {p}_dist, (size_t)m * {k}u * sizeof({x_ety}));
    memcpy({p}_x + (size_t)sl * {k}u, {p}_trk, {k}u * sizeof({x_ety}));
    if (pert) {p}_x[(size_t)sl * {k}u] ^= (sizeof({x_ety}) == 2 ? 0x3f80u : 0x3f800000u);
    {p}_m = m; run_grid({g0}u, (m + 3u) / 4u, 128, {p}_fn);
}}
static int run_{p}(void) {{
    uint lbb = {lb_bits}u; memcpy(&{p}_lb, &lbb, 4);
    {p}_go(1u, 0u, 0);
    memcpy({p}_bd, {p}_yd, {n_decay}u * sizeof({y_ety})); memcpy({p}_bb, {p}_yb, {n_beta}u * sizeof({y_ety}));
    const uint ms[7] = {{2u, 3u, 4u, 5u, 5u, 8u, 16u}}, sls[7] = {{1u, 2u, 2u, 3u, 4u, 5u, 11u}};
    for (int i = 0; i < 7; i++) {{
        {p}_go(ms[i], sls[i], 0);
        if (memcmp({p}_bd, {p}_yd + (size_t)sls[i] * {n_decay}u, {n_decay}u * sizeof({y_ety})) != 0 ||
            memcmp({p}_bb, {p}_yb + (size_t)sls[i] * {n_beta}u, {n_beta}u * sizeof({y_ety})) != 0) return 1;
    }}
    {p}_go(5u, 3u, 1);
    if (memcmp({p}_bd, {p}_yd + 3u * {n_decay}u, {n_decay}u * sizeof({y_ety})) == 0 &&
        memcmp({p}_bb, {p}_yb + 3u * {n_beta}u, {n_beta}u * sizeof({y_ety})) == 0) return 1;
    return 0;
}}"#
        );
    }
    drv.push_str(
        "int main(void) { return run_n0()||run_n1()||run_iv0()||run_iv1()||run_iv2(); }\n",
    );
    run_host_cl("gdp_invar", &gdp_units(), &drv);
}
