//! End-to-end B70 lowering audit across Mistral 5 Nano blocks.

use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, DimExpr, Entry, EntryKind, Graph, Node, NodeId, Op, Output, PathSeg, Port,
    Role, Row, Select, Shape, Stage, TensorType, View, Weight,
};
use tessera_intel_kernels as _;
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Compute, Device, Limits, Pins, lower};
use tessera_rules as _;
use tessera_testkit::graphs::{PostGateNorm, post_gate_norm};

fn xe2(arch: &str) -> Platform {
    let limits = Limits {
        lanes: 32,
        group_bytes: 64 * 1024,
        ..Limits::assumed()
    };
    Platform::new(Asked {
        arch: arch.into(),
        backend: "intel",
        bandwidth: 608e9,
        driver: String::new(),
        integrated: false,
        limits,
        memory: 30 << 30,
        name: format!("Xe2 ({arch})"),
        units: 32,
    })
}

fn push(g: &mut Graph, op: Op, args: &[NodeId], sh: &[DimExpr], dt: DType) -> NodeId {
    let id = NodeId(g.nodes.len() as u32);
    let ty = TensorType::new(sh.to_vec(), dt);
    g.nodes.push(Node {
        op,
        args: args.to_vec(),
        ty,
        numerics: None,
    });
    id
}

fn stg(g: &mut Graph, st: Stage, args: &[NodeId], sh: &[DimExpr], dt: DType) -> NodeId {
    push(g, Op::Row(Row(vec![st])), args, sh, dt)
}

fn inp(g: &mut Graph, port: u32, sh: &[DimExpr], dt: DType) -> NodeId {
    push(g, Op::Input { entry: 0, port }, &[], sh, dt)
}

fn wt(g: &mut Graph, tag: &str, sh: &[DimExpr], dt: DType) -> NodeId {
    let idx = g.weights.len() as u32;
    let ty = TensorType::new(sh.to_vec(), dt);
    g.weights.push(Weight {
        path: vec![PathSeg::Field(tag.into())],
        ty,
    });
    push(g, Op::Weight(idx), &[], sh, dt)
}

fn port(role: Role, sh: &[DimExpr], dt: DType) -> Port {
    Port {
        role,
        ty: TensorType::new(sh.to_vec(), dt),
    }
}

fn out(role: Role, node: NodeId) -> Output {
    Output { role, node }
}

fn clamp_chain(g: &mut Graph, x: NodeId, sh: &[DimExpr], dt: DType) -> NodeId {
    let s0 = stg(g, Stage::Scale(1.0 / 16.0), &[x], sh, dt);
    let th = stg(g, Stage::Act(Act::Tanh), &[s0], sh, dt);
    let s1 = stg(g, Stage::Scale(16.0), &[th], sh, dt);
    let rl = stg(g, Stage::Act(Act::Relu), &[s1], sh, dt);
    stg(g, Stage::Mul, &[rl, rl], sh, dt)
}

fn expand_to(g: &mut Graph, src: NodeId, dst: &[DimExpr], dt: DType) -> NodeId {
    let len = g.nodes[src.0 as usize].ty.shape.0[0].clone();
    let ax0 = dst.len() - 1 - usize::from(dst.last() != Some(&len));
    let mut sh = vec![DimExpr::Const(1); dst.len()];
    sh[ax0] = len;
    let mut cur = push(
        g,
        Op::View(View::Reshape(Shape(sh.clone()))),
        &[src],
        &sh,
        dt,
    );
    for (ax, d) in dst.iter().enumerate() {
        if sh[ax] != *d {
            sh[ax] = d.clone();
            let ex = View::Expand {
                axis: ax as u32,
                to: d.clone(),
            };
            cur = push(g, Op::View(ex), &[cur], &sh, dt);
        }
    }
    cur
}

fn plan_tags(g: &Graph, rows: u64, dev: &Device) -> Vec<(String, String)> {
    lower(g, 0, &[(Rows, rows)], dev)
        .expect("lower block")
        .steps
        .iter()
        .map(|s| (s.rule.to_string(), s.kernel.name().to_string()))
        .collect()
}

fn has_tag(tags: &[(String, String)], want: &str) -> bool {
    tags.iter().any(|(r, k)| r == want || k == want)
}

/// Builds a Mistral 5 MXFP4 MoE up-clamped-relu2 and down-mix block.
fn moe_graph(dt: DType) -> Graph {
    let r = DimExpr::from(Rows);
    let [ex, tk, h, f, one] = [512u64, 10, 768, 1024, 1].map(DimExpr::Const);
    let [s_rh, s_rt, s_r1h, s_rth, s_rtf] = [
        vec![r.clone(), h.clone()],
        vec![r.clone(), tk.clone()],
        vec![r.clone(), one, h.clone()],
        vec![r.clone(), tk.clone(), h.clone()],
        vec![r.clone(), tk.clone(), f.clone()],
    ];
    let mut g = Graph::new(vec![Dim::bounded(Rows, 64)]);
    let (x, ids, gw) = (
        inp(&mut g, 0, &s_rh, dt),
        inp(&mut g, 1, &s_rt, DType::U32),
        inp(&mut g, 2, &s_rt, dt),
    );
    let wu = wt(&mut g, "w_up", &[ex.clone(), f.clone(), h.clone()], dt);
    let wd = wt(&mut g, "w_dn", &[ex, h.clone(), f.clone()], dt);
    let rsh = View::Reshape(Shape(s_r1h.clone()));
    let x1 = push(&mut g, Op::View(rsh), &[x], &s_r1h, dt);
    let ex1 = View::Expand {
        axis: 1,
        to: tk.clone(),
    };
    let xe = push(&mut g, Op::View(ex1), &[x1], &s_rth, dt);
    let gu = [r.clone(), tk.clone(), f.clone(), h.clone()];
    let wup = push(&mut g, Op::Select(Select::Gather), &[wu, ids], &gu, dt);
    let up = push(&mut g, Op::Matmul, &[xe, wup], &s_rtf, dt);
    let sq = clamp_chain(&mut g, up, &s_rtf, dt);
    let gd = [r, tk, h, f];
    let wdp = push(&mut g, Op::Select(Select::Gather), &[wd, ids], &gd, dt);
    let dn = push(&mut g, Op::Matmul, &[sq, wdp], &s_rth, dt);
    let y = push(&mut g, Op::Mix(1), &[dn, gw], &s_rh, dt);
    let inputs = vec![
        port(Role::Logits, &s_rh, dt),
        port(Role::Picks, &s_rt, DType::U32),
        port(Role::Tokens, &s_rt, dt),
    ];
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs,
        outputs: vec![out(Role::Logits, y)],
    });
    g
}

/// Norms one or two readouts, after a write if `writes`.
fn wide_graph(writes: bool, norms: usize, dt: DType) -> Graph {
    let r = DimExpr::from(Rows);
    let [s, d, one] = [3u64, 3072, 1].map(DimExpr::Const);
    let [full, row, s1] = [
        vec![r.clone(), s.clone(), d.clone()],
        vec![r.clone(), d.clone()],
        vec![s.clone()],
    ];
    let mut g = Graph::new(vec![Dim::bounded(Rows, 64)]);
    let st = inp(&mut g, 0, &full, dt);
    let mut inputs = vec![port(Role::Logits, &full, dt)];
    let cur = if writes {
        let up = inp(&mut g, 1, &row, dt);
        inputs.push(port(Role::Tokens, &row, dt));
        let (wl, rl) = (wt(&mut g, "wl", &s1, dt), wt(&mut g, "rl", &s1, dt));
        let ws = stg(&mut g, Stage::Act(Act::Sigmoid), &[wl], &s1, dt);
        let w2 = stg(&mut g, Stage::Scale(2.0), &[ws], &s1, dt);
        let we = expand_to(&mut g, w2, &full, dt);
        let rn = stg(&mut g, Stage::Scale(-1.0), &[rl], &s1, dt);
        let rs = stg(&mut g, Stage::Act(Act::Sigmoid), &[rn], &s1, dt);
        let rf = stg(&mut g, Stage::Scale(-0.1), &[rs], &s1, dt);
        let rk = stg(&mut g, Stage::Shift(1.0), &[rf], &s1, dt);
        let re = expand_to(&mut g, rk, &full, dt);
        let r1d = [r.clone(), one, d.clone()];
        let u1 = push(
            &mut g,
            Op::View(View::Reshape(Shape(r1d.to_vec()))),
            &[up],
            &r1d,
            dt,
        );
        let ex = View::Expand {
            axis: 1,
            to: s.clone(),
        };
        let ue = push(&mut g, Op::View(ex), &[u1], &full, dt);
        let k0 = stg(&mut g, Stage::Mul, &[st, re], &full, dt);
        let u0 = stg(&mut g, Stage::Mul, &[ue, we], &full, dt);
        stg(&mut g, Stage::Add, &[k0, u0], &full, dt)
    } else {
        st
    };
    let rd = |g: &mut Graph, tag: &str, eps: f32| {
        let lw = wt(g, tag, &s1, dt);
        let sg = stg(g, Stage::Act(Act::Sigmoid), &[lw], &s1, dt);
        let wv = expand_to(g, sg, &[r.clone(), s.clone()], dt);
        let mx = push(g, Op::Mix(1), &[cur, wv], &row, dt);
        let gn = wt(g, &format!("{tag}_g"), std::slice::from_ref(&d), dt);
        let bg = expand_to(g, gn, &row, dt);
        stg(g, Stage::RmsNorm { eps }, &[mx, bg], &row, dt)
    };
    let mut outputs = vec![out(Role::Logits, rd(&mut g, "ra", 1e-5))];
    if norms == 2 {
        outputs.push(out(Role::Candidates, rd(&mut g, "rb", 2e-5)));
    }
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs,
        outputs,
    });
    g
}

/// Builds a 512-expert `Score` router matching Mistral 5 Nano.
fn route_graph(dt: DType) -> Graph {
    let [r, w, k] = [DimExpr::from(Rows), DimExpr::Const(512), DimExpr::Const(10)];
    let (rw, rk, f32) = (vec![r.clone(), w.clone()], vec![r, k.clone()], DType::F32);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 64)]);
    let lg = inp(&mut g, 0, &rw, dt);
    let sc = stg(&mut g, Stage::Act(Act::Sigmoid), &[lg], &rw, f32);
    let bias = wt(&mut g, "router_bias", &[w], f32);
    let keys = stg(&mut g, Stage::Add, &[sc, bias], &rw, f32);
    let ids = push(
        &mut g,
        Op::Select(Select::TopK { k }),
        &[keys],
        &rk,
        DType::U32,
    );
    let tk = push(&mut g, Op::Select(Select::Take), &[sc, ids], &rk, f32);
    let un = stg(&mut g, Stage::UnitSum, &[tk], &rk, f32);
    let gt = stg(&mut g, Stage::Scale(3.16), &[un], &rk, f32);
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![port(Role::Logits, &rw, dt)],
        outputs: vec![out(Role::Logits, gt), out(Role::Picks, ids)],
    });
    g
}

/// Builds a standalone clamped squared-ReLU graph.
fn clamp_graph(dt: DType) -> Graph {
    let sh = vec![DimExpr::from(Rows), DimExpr::Const(1024)];
    let mut g = Graph::new(vec![Dim::bounded(Rows, 64)]);
    let x = inp(&mut g, 0, &sh, dt);
    let sq = clamp_chain(&mut g, x, &sh, dt);
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![port(Role::Logits, &sh, dt)],
        outputs: vec![out(Role::Logits, sq)],
    });
    g
}

/// Leaves plain experts to the larger kernels.
const PLAIN: &str = "intel_picked_mxfp4:on=0";

/// Checks Mistral 5 Intel rules fire on B70 only.
#[test]
fn mistral5_plan_audit() {
    let (b70, other) = (xe2("0xe223"), xe2("0xe20b"));
    let mx4 = named("mxfp4").expect("mxfp4 form");
    let wide = [
        (false, 1, "intel_wide_read_norm"),
        (true, 1, "intel_wide_write_read_norm"),
        (true, 2, "intel_wide_write_read_norm2"),
    ];
    let moe_kernels = ["intel_mxfp4_up_lanes", "intel_mxfp4_mix_lanes"];
    for (bf16, dt) in [(false, DType::F32), (true, DType::Bf16)] {
        let form = if bf16 { BF16_FORM } else { F32_FORM };
        let mp = Pins::all(mx4).activations(form).outputs(form);
        let ip = Pins::default().activations(form).outputs(form);
        let mut b70_m = Device::default()
            .on(b70.clone())
            .pinned(mp.clone())
            .with_compute(Compute::Bf16);
        b70_m.knobs.parse(PLAIN).expect("a knob");
        let oth_m = Device::default()
            .on(other.clone())
            .pinned(mp)
            .with_compute(Compute::Bf16);
        let b70_i = Device::default().on(b70.clone()).pinned(ip.clone());
        let oth_i = Device::default().on(other.clone()).pinned(ip);
        let stored = Pins::all(form).activations(form).outputs(form);
        let b70_w = b70_i.clone().pinned(stored.clone());
        let oth_w = oth_i.clone().pinned(stored);
        let (g_moe, g_rt, g_cr) = (moe_graph(dt), route_graph(dt), clamp_graph(dt));
        let g_ng = post_gate_norm(&PostGateNorm {
            heads: 6,
            head_dim: 64,
            groups: 6,
            act: Act::Silu,
            eps: 1e-6,
            has_d: false,
            bf16,
            max_rows: 64,
        });
        // A write joins its norms where all is BF16.
        let g_w = wide.map(|(writes, norms, name)| (wide_graph(writes, norms, dt), name));
        let g_w = &g_w[..if bf16 { 3 } else { 1 }];
        for m in [1u64, 4, 16, 24, 64] {
            let (mt, mo) = (plan_tags(&g_moe, m, &b70_m), plan_tags(&g_moe, m, &oth_m));
            for name in moe_kernels {
                assert!(
                    has_tag(&mt, name),
                    "bf16={bf16} m={m} missed {name}: {mt:?}"
                );
                assert!(!has_tag(&mo, name), "other picked {name}: {mo:?}");
            }
            for (g, name) in g_w {
                let (wt, wo) = (plan_tags(g, m, &b70_w), plan_tags(g, m, &oth_w));
                assert!(
                    has_tag(&wt, name),
                    "bf16={bf16} m={m} missed {name}: {wt:?}"
                );
                assert!(
                    !has_tag(&wo, "intel_wide_residual"),
                    "other wide {name}: {wo:?}"
                );
            }
            for (g, want) in [
                (&g_rt, "intel_route"),
                (&g_cr, "intel_clamped_relu2"),
                (&g_ng, "intel_norm_gate"),
            ] {
                let (bt, ot) = (plan_tags(g, m, &b70_i), plan_tags(g, m, &oth_i));
                assert!(
                    has_tag(&bt, want),
                    "bf16={bf16} m={m} missed {want}: {bt:?}"
                );
                assert!(!has_tag(&ot, want), "other picked {want}: {ot:?}");
            }
        }
    }
}

/// Prompts take the kernels that group the picks by expert.
#[test]
fn mistral5_prompt_experts() {
    let mx4 = named("mxfp4").expect("mxfp4 form");
    let apart = vec!["intel_mxfp4_pf", "intel_mxfp4_pf"];
    for (form, dt, want) in [
        (F32_FORM, DType::F32, apart),
        (BF16_FORM, DType::Bf16, vec!["intel_mxfp4_pair"]),
    ] {
        let mut g = moe_graph(dt);
        g.dims[0] = Dim::bounded(Rows, 4096);
        let mut dev = Device::default()
            .on(Platform::preset("intel", "0xe223").expect("the chip"))
            .pinned(Pins::all(mx4).activations(form).outputs(form))
            .with_compute(Compute::Bf16);
        dev.knobs.parse(PLAIN).expect("a knob");
        for rows in [65, 512, 2048, 4096] {
            let tags = plan_tags(&g, rows, &dev);
            let ours = |(_, kernel): &&(String, String)| {
                ["_pf", "_tile", "_pair"]
                    .iter()
                    .any(|end| kernel.ends_with(end))
            };
            let got: Vec<_> = tags.iter().filter(ours).map(|tag| &tag.1).collect();
            assert_eq!(got, want, "{dt:?}, {rows} rows: {tags:?}");
            assert!(has_tag(&tags, "intel_mxfp4_group"), "{tags:?}");
        }
    }
}
