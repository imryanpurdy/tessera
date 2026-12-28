//! Invariance, card-plan, and host eval audits for route, cr2, norm_slice.

use std::fmt::Write as _;
use std::path::Path;

use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, DimExpr, Graph, NodeId, Op, Role, Select, Stage, TensorType, View,
};
use tessera_lower::{Backend, Source, lower};

use crate::clamped_relu2::cr2_source;
use crate::route::{RouteSpec, pack_flags, route_text};
use crate::route_row::ENTRY_ROW;
use crate::testutil::audit::{
    AUDIT_ROWS, add_entry, add_in, add_ty, add_wt, b70_dev, bcast_repl, card_plan, decode_bytes,
    emit_bytes_arr, f32_ty, float_ty, outputs_survive, owned_ty, stage_op, write_host_main,
};
use crate::testutil::{CL_SHIM, HOST_RT, run_host_cl};

const RT_SCALE: f32 = 3.16;

/// Builds a router graph with a bias on its scores.
pub fn rt_graph_f32(hidden: u64, width: u64, k: u32, in_bf16: bool) -> Graph {
    let rd = DimExpr::from(Rows);
    let wd = DimExpr::Const(width);
    let kd = DimExpr::Const(u64::from(k));
    let mut g = Graph::new(vec![Dim::bounded(Rows, 256)]);
    let x_w = if hidden == 0 {
        wd.clone()
    } else {
        DimExpr::Const(hidden)
    };
    let in_ty = float_ty(vec![rd.clone(), x_w.clone()], in_bf16);
    let rw = vec![rd.clone(), wd.clone()];
    let rk = vec![rd, kd.clone()];
    let x = add_in(&mut g, 0, in_ty.clone());
    let logits = if hidden == 0 {
        x
    } else {
        let w = add_wt(&mut g, "router", vec![wd.clone(), x_w]);
        add_ty(&mut g, Op::Matmul, vec![x, w], f32_ty(rw.clone()))
    };
    let act = Stage::Act(Act::Sigmoid);
    let scores = stage_op(&mut g, act, vec![logits], f32_ty(rw.clone()));
    let bias = add_wt(&mut g, "router_bias", vec![wd]);
    let keys = stage_op(&mut g, Stage::Add, vec![scores, bias], f32_ty(rw));
    let id_ty = TensorType::new(rk.clone(), DType::U32);
    let ids = add_ty(
        &mut g,
        Op::Select(Select::TopK { k: kd }),
        vec![keys],
        id_ty,
    );
    let tk = add_ty(
        &mut g,
        Op::Select(Select::Take),
        vec![scores, ids],
        f32_ty(rk.clone()),
    );
    let un = stage_op(&mut g, Stage::UnitSum, vec![tk], f32_ty(rk.clone()));
    let gt = stage_op(&mut g, Stage::Scale(RT_SCALE), vec![un], f32_ty(rk));
    add_entry(
        &mut g,
        vec![(Role::Logits, in_ty)],
        vec![(Role::Logits, gt), (Role::Picks, ids)],
    );
    g
}

/// Builds separate score-activation and routing-tail graphs for BF16 interp.
pub fn rt_split_graphs(width: u64, k: u32) -> (Graph, Graph) {
    let rd = DimExpr::from(Rows);
    let wd = DimExpr::Const(width);
    let kd = DimExpr::Const(u64::from(k));
    let rw = vec![rd.clone(), wd.clone()];
    let rk = vec![rd, kd.clone()];
    let mut gs = Graph::new(vec![Dim::bounded(Rows, 256)]);
    let lg = add_ty(
        &mut gs,
        Op::Input { entry: 0, port: 0 },
        vec![],
        f32_ty(rw.clone()),
    );
    let act = Stage::Act(Act::Sigmoid);
    let sc = stage_op(&mut gs, act, vec![lg], f32_ty(rw.clone()));
    add_entry(
        &mut gs,
        vec![(Role::Logits, f32_ty(rw.clone()))],
        vec![(Role::Logits, sc)],
    );

    let mut gt = Graph::new(vec![Dim::bounded(Rows, 256)]);
    let sc_in = add_in(&mut gt, 0, f32_ty(rw.clone()));
    let bias = add_wt(&mut gt, "router_bias", vec![wd]);
    let keys = stage_op(&mut gt, Stage::Add, vec![sc_in, bias], f32_ty(rw.clone()));
    let id_ty = TensorType::new(rk.clone(), DType::U32);
    let ids = add_ty(
        &mut gt,
        Op::Select(Select::TopK { k: kd }),
        vec![keys],
        id_ty,
    );
    let tk = add_ty(
        &mut gt,
        Op::Select(Select::Take),
        vec![sc_in, ids],
        f32_ty(rk.clone()),
    );
    let un = stage_op(&mut gt, Stage::UnitSum, vec![tk], f32_ty(rk.clone()));
    let g_out = stage_op(&mut gt, Stage::Scale(RT_SCALE), vec![un], f32_ty(rk));
    add_entry(
        &mut gt,
        vec![(Role::Logits, f32_ty(rw))],
        vec![(Role::Logits, g_out), (Role::Picks, ids)],
    );
    (gs, gt)
}

/// Checks router card plans fuse and keep outputs.
pub fn rt_cases_readable() {
    let g = rt_graph_f32(3072, 512, 10, true);
    for rows in [1u64, 2, 3, 4, 5, 8, 16] {
        let p = card_plan(&g, rows, true, true, None);
        assert!(outputs_survive(&p, "intel_route"), "rt rows={rows}");
        let step = p
            .steps
            .iter()
            .find(|s| s.rule == "intel_route")
            .expect("rt step");
        assert_eq!(&*step.kernel.entry(), ENTRY_ROW, "rt rows={rows}");
        assert_eq!(step.reads[0].form.name(), "bf16");
        assert_eq!(step.write.form.name(), "bf16");
    }
}

/// Runs host-C `intel_route_512` and returns `(ids, gates)`.
pub fn rt_host_eval(
    tag: &str,
    [rows, width, k]: [usize; 3],
    [in_bf16, mid_bf16, out_bf16]: [bool; 3],
    logits: &[f32],
    bias: &[f32],
) -> (Vec<u32>, Vec<f32>) {
    let out_path =
        Path::new("/tmp").join(format!("tessera-rt-aud-{tag}-{}.bin", std::process::id()));
    let _ = std::fs::remove_file(&out_path);
    let spec = RouteSpec {
        rows,
        width,
        k,
        first: 0,
        in_bf16,
        bias_bf16: false,
        out_bf16,
        mid_bf16,
        unit_bf16: false,
        route_scale: RT_SCALE,
        one_thread: false,
    };
    let flags = pack_flags(&spec);
    let text = route_text(in_bf16, false, out_bf16);
    let unit = format!("{CL_SHIM}\n{text}");
    let mut drv = String::from(HOST_RT);
    let ity = if in_bf16 {
        "const ushort*"
    } else {
        "const float*"
    };
    let oty = if out_bf16 { "ushort*" } else { "float*" };
    let _ = writeln!(
        drv,
        "extern void intel_route_512({ity},const float*,{oty},uint*,float,uint,uint,uint,uint,uint);"
    );
    emit_bytes_arr(&mut drv, "g_in", logits, in_bf16);
    emit_bytes_arr(&mut drv, "g_b", bias, false);
    let n = rows * k;
    let gb = n * if out_bf16 { 2 } else { 4 };
    let _ = writeln!(drv, "static uchar g_g[{gb}];\nstatic uint g_id[{n}];");
    let call = format!(
        "intel_route_512(({ity})g_in,(const float*)g_b,({oty})g_g,g_id,{RT_SCALE:.8e}f,{rows}u,{width}u,{k}u,0u,{flags}u);"
    );
    write_host_main(
        &mut drv,
        &[(call.as_str(), rows, 1, 64)],
        &out_path,
        &[("g_id", n * 4), ("g_g", gb)],
    );
    run_host_cl(tag, &[(tag, unit)], &drv);
    let raw = std::fs::read(&out_path).expect("read rt host");
    let _ = std::fs::remove_file(&out_path);
    let id_b = n * 4;
    let ids = raw[..id_b]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let gates = decode_bytes(&raw[id_b..id_b + gb], out_bf16);
    (ids, gates)
}

/// Builds a clamped squared-ReLU graph with optional matmul producer.
pub fn cr2_graph_f32(cols: u64, cap: f32, with_mm: bool, in_bf16: bool) -> Graph {
    let (rd, cd) = (DimExpr::from(Rows), DimExpr::Const(cols));
    let mut g = Graph::new(vec![Dim::bounded(Rows, 2048)]);
    let x_w = if with_mm {
        DimExpr::Const(768)
    } else {
        cd.clone()
    };
    let in_ty = float_ty(vec![rd.clone(), x_w.clone()], in_bf16);
    let ty = f32_ty(vec![rd, cd.clone()]);
    let x = add_in(&mut g, 0, in_ty.clone());
    let x_in = if with_mm {
        let w = add_wt(&mut g, "w_up", vec![cd, x_w]);
        add_ty(&mut g, Op::Matmul, vec![x, w], ty.clone())
    } else {
        x
    };
    let s0 = stage_op(&mut g, Stage::Scale(cap.recip()), vec![x_in], ty.clone());
    let th = stage_op(&mut g, Stage::Act(Act::Tanh), vec![s0], ty.clone());
    let s1 = stage_op(&mut g, Stage::Scale(cap), vec![th], ty.clone());
    let rl = stage_op(&mut g, Stage::Act(Act::Relu), vec![s1], ty.clone());
    let sq = stage_op(&mut g, Stage::Mul, vec![rl, rl], ty);
    add_entry(
        &mut g,
        vec![(Role::Logits, in_ty)],
        vec![(Role::Logits, sq)],
    );
    g
}

/// Every row count clamps, up to 64 rows inside the matmul.
pub fn cr2_invar_audit() {
    let g = cr2_graph_f32(1024, 16.0, true, true);
    let square = NodeId(g.nodes.len() as u32 - 1);
    for &rows in &AUDIT_ROWS {
        let p = card_plan(&g, rows, true, true, None);
        let by = |rule: &str| p.steps.iter().find(|s| s.rule == rule);
        if by("intel_clamped_relu2").is_none() {
            // Up to 64 rows the matmul's own launch squares.
            let joined = by("intel_xrows").is_some_and(|s| s.covers.contains(&square));
            assert!(joined && rows <= 64, "cr2 missing at rows={rows}");
        }
    }
}

/// Checks clamped_relu2 card plans fuse and keep outputs.
pub fn cr2_cases_readable() {
    for bf16 in [false, true] {
        let g = cr2_graph_f32(1024, 16.0, false, bf16);
        for rows in [1u64, 16, 512] {
            let p = card_plan(&g, rows, bf16, false, None);
            assert!(
                outputs_survive(&p, "intel_clamped_relu2"),
                "cr2 bf16={bf16} rows={rows}"
            );
            let step = p
                .steps
                .iter()
                .find(|s| s.rule == "intel_clamped_relu2")
                .expect("cr2 step");
            if let Source::Fixed { text, .. } = step.kernel.source() {
                let src = text.0[Backend::Intel as usize];
                assert_eq!(src.contains("#define IK_X_BF16 1"), bf16, "cr2 x_bf16");
                assert_eq!(src.contains("#define IK_Y_BF16 1"), bf16, "cr2 y_bf16");
            }
        }
    }
}

/// Runs host-C `intel_clamped_relu2` and returns f32 outputs.
pub fn cr2_host_eval(tag: &str, cap: f32, x_bf16: bool, y_bf16: bool, inp: &[f32]) -> Vec<f32> {
    let out_path =
        Path::new("/tmp").join(format!("tessera-cr2-aud-{tag}-{}.bin", std::process::id()));
    let _ = std::fs::remove_file(&out_path);
    let len = inp.len();
    let gx = len.div_ceil(4).div_ceil(256).max(1);
    let unit = format!("{CL_SHIM}\n{}", cr2_source(x_bf16, y_bf16));
    let mut drv = String::from(HOST_RT);
    let xty = if x_bf16 {
        "const ushort*"
    } else {
        "const float*"
    };
    let yty = if y_bf16 { "ushort*" } else { "float*" };
    let yb = len * if y_bf16 { 2 } else { 4 };
    let _ = writeln!(
        drv,
        "extern void intel_clamped_relu2({xty},{yty},uint,uint);"
    );
    emit_bytes_arr(&mut drv, "g_x", inp, x_bf16);
    let _ = writeln!(drv, "static uchar g_y[{yb}];");
    let call = format!(
        "intel_clamped_relu2(({xty})g_x,({yty})g_y,{len}u,{}u);",
        cap.to_bits()
    );
    write_host_main(
        &mut drv,
        &[(call.as_str(), gx, 1, 256)],
        &out_path,
        &[("g_y", yb)],
    );
    run_host_cl(tag, &[(tag, unit)], &drv);
    let raw = std::fs::read(&out_path).expect("read cr2 host");
    let _ = std::fs::remove_file(&out_path);
    decode_bytes(&raw[..yb], y_bf16)
}

/// Builds a full-row RMSNorm plus trailing slice graph.
pub fn ns_graph_f32(width: u64, start: u64, out_len: u64, with_mm: bool, in_bf16: bool) -> Graph {
    let (rd, wd, od) = (
        DimExpr::from(Rows),
        DimExpr::Const(width),
        DimExpr::Const(out_len),
    );
    let rw = vec![rd.clone(), wd.clone()];
    let ro = vec![rd, od.clone()];
    let in_ty = float_ty(rw.clone(), in_bf16);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 2048)]);
    let x = add_in(&mut g, 0, in_ty.clone());
    let x_in = if with_mm {
        let w = add_wt(&mut g, "pre_mm", vec![wd.clone(), wd.clone()]);
        add_ty(&mut g, Op::Matmul, vec![x, w], f32_ty(rw.clone()))
    } else {
        x
    };
    let gain = add_wt(&mut g, "norm_g", vec![wd.clone()]);
    let nm = stage_op(
        &mut g,
        Stage::RmsNorm { eps: 1e-6 },
        vec![x_in, gain],
        f32_ty(rw.clone()),
    );
    let sl_op = Op::View(View::Slice {
        axis: 1,
        start: DimExpr::Const(start),
        len: od.clone(),
    });
    let sl = add_ty(&mut g, sl_op, vec![nm], f32_ty(ro));
    let out = if with_mm {
        let w2 = add_wt(&mut g, "post_mm", vec![wd, od]);
        add_ty(&mut g, Op::Matmul, vec![sl, w2], f32_ty(rw))
    } else {
        sl
    };
    add_entry(
        &mut g,
        vec![(Role::Logits, in_ty)],
        vec![(Role::Logits, out)],
    );
    g
}

/// Checks odd/even and 4-rank SplitMul norm_slice lowering.
pub fn ns_invar_audit() {
    let g = ns_graph_f32(768, 192, 192, true, true);
    for &rows in &AUDIT_ROWS {
        let p = card_plan(&g, rows, true, true, None);
        assert!(
            p.steps.iter().any(|s| s.rule == "intel_norm_slice"),
            "norm_slice missing at rows={rows}"
        );
    }
    let (rd, wd, od) = (
        DimExpr::from(Rows),
        DimExpr::Const(768),
        DimExpr::Const(192),
    );
    let rw = vec![rd.clone(), wd.clone()];
    let ro = vec![rd, od.clone()];
    // 4-rank owned RmsNorm with F32 gain fuses cleanly.
    let mut gr = Graph::new(vec![Dim::bounded(Rows, 2048)]);
    let xr = add_ty(
        &mut gr,
        Op::Input { entry: 0, port: 0 },
        vec![],
        owned_ty(rw.clone()),
    );
    let gn = add_wt(&mut gr, "rms_g", vec![wd.clone()]);
    let nm = stage_op(
        &mut gr,
        Stage::RmsNorm { eps: 1e-6 },
        vec![xr, gn],
        owned_ty(rw.clone()),
    );
    let sl_op = Op::View(View::Slice {
        axis: 1,
        start: DimExpr::Const(384),
        len: od,
    });
    let sr = add_ty(&mut gr, sl_op.clone(), vec![nm], owned_ty(ro.clone()));
    add_entry(
        &mut gr,
        vec![(Role::Logits, owned_ty(rw.clone()))],
        vec![(Role::Logits, sr)],
    );
    let dev_r = b70_dev(true, false, None)
        .ranked(vec![0, 0, 0, 0])
        .as_rank(2);
    let pr = lower(&gr, 0, &[(Rows, 2048)], &dev_r).expect("lower 4-rank rms");
    assert_eq!(
        pr.steps.iter().map(|s| s.rule).collect::<Vec<_>>(),
        ["intel_norm_slice"]
    );

    // 4-rank owned SplitMul peels sliced gain broadcast.
    let mut g4 = Graph::new(vec![Dim::bounded(Rows, 2048)]);
    let x = add_ty(
        &mut g4,
        Op::Input { entry: 0, port: 0 },
        vec![],
        owned_ty(rw.clone()),
    );
    let gain = add_wt(&mut g4, "split_g", vec![wd]);
    let bg = bcast_repl(&mut g4, gain, rw.clone());
    let rms = stage_op(
        &mut g4,
        Stage::Rms { eps: 1e-6 },
        vec![x],
        owned_ty(rw.clone()),
    );
    let mul = stage_op(&mut g4, Stage::Mul, vec![rms, bg], owned_ty(rw.clone()));
    let sl = add_ty(&mut g4, sl_op, vec![mul], owned_ty(ro));
    add_entry(
        &mut g4,
        vec![(Role::Logits, owned_ty(rw))],
        vec![(Role::Logits, sl)],
    );
    let dev = b70_dev(true, true, None)
        .ranked(vec![0, 0, 0, 0])
        .as_rank(2);
    let p4 = lower(&g4, 0, &[(Rows, 2048)], &dev).expect("lower 4-rank ns");
    let names: Vec<&str> = p4.steps.iter().map(|s| s.rule).collect();
    assert_eq!(names, ["intel_norm_slice"], "4-rank SplitMul: {names:?}");
}

/// Checks all four TP4 norm_slice card plans survive.
pub fn ns_cases_readable() {
    for start in [0u64, 192, 384, 576] {
        let g = ns_graph_f32(768, start, 192, false, true);
        for rows in [1u64, 16, 512] {
            let p = card_plan(&g, rows, true, false, None);
            assert!(
                outputs_survive(&p, "intel_norm_slice"),
                "ns start={start} rows={rows}"
            );
            let step = p
                .steps
                .iter()
                .find(|s| s.rule == "intel_norm_slice")
                .expect("ns step");
            assert_eq!(&*step.kernel.entry(), "intel_norm_slice_bf16");
            assert_eq!(step.reads[0].form.name(), "bf16");
            assert_eq!(step.write.form.name(), "bf16");
        }
    }
}
