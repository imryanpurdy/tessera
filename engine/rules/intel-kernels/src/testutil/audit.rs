//! Wide-residual plan audits, a host run, and shared helpers.

use std::fmt::Write as _;
use std::path::Path;

use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, DimExpr, Entry, EntryKind, Graph, Node, NodeId, Op, Output, PathSeg,
    Placement, Port, Role, Row, Shape, Stage, TensorType, View, Weight,
};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Compute, Device, Pins, Plan, Slot, lower};

use crate::testutil::{CL_SHIM, HOST_RT, b70_platform, bf2f, f2bf, run_host_cl};
use crate::wide_row::{ENTRY_ROW, row_text};

pub(crate) const WR_SCALE: f32 = 2.0;
pub(crate) const WR_FORGET: f32 = 0.1;
pub(crate) const WR_EPS_A: f32 = 1e-5;
pub(crate) const WR_EPS_B: f32 = 2e-5;

/// Odd and even batch sizes spanning GEMV and GEMM cutovers.
pub(crate) const AUDIT_ROWS: [u64; 15] = [1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 17, 32, 33, 41, 64];

pub(crate) fn add_ty(g: &mut Graph, op: Op, args: Vec<NodeId>, ty: TensorType) -> NodeId {
    let id = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        op,
        args,
        ty,
        numerics: None,
    });
    id
}

pub(crate) fn float_ty(sh: Vec<DimExpr>, bf16: bool) -> TensorType {
    TensorType::new(sh, if bf16 { DType::Bf16 } else { DType::F32 })
}

pub(crate) fn f32_ty(sh: Vec<DimExpr>) -> TensorType {
    TensorType::new(sh, DType::F32)
}

pub(crate) fn owned_ty(sh: Vec<DimExpr>) -> TensorType {
    TensorType {
        placement: Placement::Owned { axis: 0 },
        ..f32_ty(sh)
    }
}

/// BF16 rows of one rank, as a step before hands them over.
fn owned_rows(sh: Vec<DimExpr>) -> TensorType {
    TensorType {
        dtype: DType::Bf16,
        ..owned_ty(sh)
    }
}

pub(crate) fn add_in(g: &mut Graph, port: u32, ty: TensorType) -> NodeId {
    add_ty(g, Op::Input { entry: 0, port }, vec![], ty)
}

pub(crate) fn stage_op(g: &mut Graph, st: Stage, args: Vec<NodeId>, ty: TensorType) -> NodeId {
    add_ty(g, Op::Row(Row(vec![st])), args, ty)
}

pub(crate) fn add_wt(g: &mut Graph, name: &str, sh: Vec<DimExpr>) -> NodeId {
    let idx = g.weights.len() as u32;
    let ty = f32_ty(sh);
    g.weights.push(Weight {
        path: vec![PathSeg::Field(name.into())],
        ty: ty.clone(),
    });
    add_ty(g, Op::Weight(idx), vec![], ty)
}

pub(crate) fn add_entry(g: &mut Graph, ins: Vec<(Role, TensorType)>, outs: Vec<(Role, NodeId)>) {
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: ins
            .into_iter()
            .map(|(role, ty)| Port { role, ty })
            .collect(),
        outputs: outs
            .into_iter()
            .map(|(role, node)| Output { role, node })
            .collect(),
    });
}

pub(crate) fn bcast_repl(g: &mut Graph, v: NodeId, dst: Vec<DimExpr>) -> NodeId {
    let rank = dst.len();
    let v_len = g.nodes[v.0 as usize].ty.shape.0[0].clone();
    let ax_v = if dst.last() == Some(&v_len) {
        rank - 1
    } else {
        rank - 2
    };
    let mut sh = vec![DimExpr::Const(1); rank];
    sh[ax_v] = v_len;
    let rsh = Op::View(View::Reshape(Shape(sh.clone())));
    let mut cur = add_ty(g, rsh, vec![v], f32_ty(sh.clone()));
    for (ax, d) in dst.iter().enumerate() {
        if sh[ax] != *d {
            sh[ax] = d.clone();
            let ex = Op::View(View::Expand {
                axis: ax as u32,
                to: d.clone(),
            });
            cur = add_ty(g, ex, vec![cur], f32_ty(sh.clone()));
        }
    }
    cur
}

pub(crate) fn emit_bytes_arr(dst: &mut String, name: &str, vals: &[f32], bf16: bool) {
    let align = "__attribute__((aligned(16)))";
    let _ = write!(dst, "static const uchar {align} {name}[] = {{");
    let mut first = true;
    for &v in vals {
        let bytes: &[u8] = if bf16 {
            &f2bf(v).to_le_bytes()
        } else {
            &v.to_le_bytes()
        };
        for &b in bytes {
            if !first {
                dst.push(',');
            }
            first = false;
            let _ = write!(dst, "{b}u");
        }
    }
    dst.push_str("};\n");
}

pub(crate) fn decode_bytes(raw: &[u8], bf16: bool) -> Vec<f32> {
    if bf16 {
        raw.as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf2f(u16::from_le_bytes(*c)))
            .collect()
    } else {
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }
}

pub(crate) fn write_host_main(
    drv: &mut String,
    calls: &[(&str, usize, usize, usize)],
    out_path: &Path,
    dumps: &[(&str, usize)],
) {
    for (i, (call, _, _, _)) in calls.iter().enumerate() {
        let _ = writeln!(drv, "static void run_fn_{i}(void) {{ {call} }}");
    }
    drv.push_str("int main(void) {\n");
    for (i, (_, gx, gy, nt)) in calls.iter().enumerate() {
        let _ = writeln!(drv, "  run_grid({gx}u, {gy}u, {nt}, run_fn_{i});");
    }
    let _ = writeln!(
        drv,
        "  FILE *fp = fopen(\"{}\", \"wb\"); if (!fp) return 2;",
        out_path.display()
    );
    for (idx, (sym, bytes)) in dumps.iter().enumerate() {
        if *bytes > 0 {
            let code = idx + 3;
            let _ = writeln!(
                drv,
                "  if (fwrite({sym}, 1, {bytes}, fp) != {bytes}) return {code};"
            );
        }
    }
    drv.push_str("  fclose(fp); return 0;\n}\n");
}

/// Deterministic pseudo-random test vector scaled to `[-scale, scale]`.
pub fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut x = (seed ^ 0x243f_6a88_85a3_08d3).max(1);
    let mut vals = Vec::with_capacity(len);
    for _ in 0..len {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let frac = ((x >> 40) as f32) * (1.0f32 / ((1u32 << 24) as f32));
        vals.push((frac * 2.0 - 1.0) * scale);
    }
    vals
}

/// Maximum absolute difference between two equal-length float slices.
pub fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "slice length mismatch");
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// Asserts two float slices match within `tol` with no NaNs.
pub fn check_close(got: &[f32], want: &[f32], tol: f32, tag: &str) {
    assert_eq!(got.len(), want.len(), "{tag}: len mismatch");
    let mut worst = (0usize, 0.0f32);
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(!g.is_nan() && !w.is_nan(), "{tag}: NaN at {i}");
        let d = (g - w).abs();
        if d > worst.1 {
            worst = (i, d);
        }
    }
    assert!(
        worst.1 <= tol,
        "{tag}: max_abs={} > {tol} at {} (got={} want={})",
        worst.1,
        worst.0,
        got[worst.0],
        want[worst.0]
    );
}

/// Asserts two float slices match within `max_ulps` BF16 ULPs.
pub fn check_bf16_ulps(got: &[f32], want: &[f32], max_ulps: u32, tag: &str) {
    assert_eq!(got.len(), want.len(), "{tag}: len mismatch");
    let ord = |b: u16| -> i32 {
        if (b & 0x8000) != 0 {
            -i32::from(b & 0x7fff)
        } else {
            i32::from(b)
        }
    };
    let mut worst = (0usize, 0u32);
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(!g.is_nan() && !w.is_nan(), "{tag}: NaN at {i}");
        let d = (ord(f2bf(g)) - ord(f2bf(w))).unsigned_abs();
        if d > worst.1 {
            worst = (i, d);
        }
    }
    assert!(
        worst.1 <= max_ulps,
        "{tag}: max_ulp={} > {max_ulps} at {} (got={} want={})",
        worst.1,
        worst.0,
        got[worst.0],
        want[worst.0]
    );
}

/// Builds a synthetic B70 lowering device with pinned forms.
pub(crate) fn b70_dev(bf16: bool, w_bf16: bool, knob: Option<&str>) -> Device {
    let form = if bf16 { BF16_FORM } else { F32_FORM };
    let wf = if w_bf16 { BF16_FORM } else { F32_FORM };
    let pins = Pins::all(wf).activations(form).outputs(form);
    let mut dev = Device::default()
        .on(b70_platform())
        .pinned(pins)
        .with_compute(Compute::Bf16);
    // These graphs pick experts, not tokens from a head.
    dev.knobs.parse("pick:exact=0").expect("pick knob");
    if let Some(k) = knob {
        dev.knobs
            .parse(k)
            .unwrap_or_else(|e| panic!("knob {k}: {e}"));
    }
    dev
}

/// Lowers `g` on B70 at `rows` with optional knob override.
pub fn card_plan(g: &Graph, rows: u64, bf16: bool, w_bf16: bool, knob: Option<&str>) -> Plan {
    let dev = b70_dev(bf16, w_bf16, knob);
    lower(g, 0, &[(Rows, rows)], &dev).expect("lower card plan")
}

/// Checks that `rule` runs and its output slots stay intact.
pub(crate) fn outputs_survive(plan: &Plan, rule: &str) -> bool {
    let Some(idx) = plan.steps.iter().position(|s| s.rule == rule) else {
        return false;
    };
    let step = &plan.steps[idx];
    let slots: Vec<Slot> = std::iter::once(step.write)
        .chain(step.also.iter().copied())
        .collect();
    let end = |s: &Slot| s.offset + s.bytes();
    let after = &plan.steps[idx + 1..];
    for target in &slots {
        let mut writes = after.iter().flat_map(|s| s.also.iter().chain([&s.write]));
        let intact = writes.all(|w| {
            w.buffer != target.buffer || end(w) <= target.offset || end(target) <= w.offset
        });
        if !intact {
            return false;
        }
    }
    true
}

fn wr_write_node(
    g: &mut Graph,
    streams_in: NodeId,
    upd: NodeId,
    tag: &str,
    dims: [DimExpr; 3],
    owned: bool,
    extra_rsh: bool,
) -> NodeId {
    let [rd, sd, dd] = dims;
    let full = vec![rd.clone(), sd.clone(), dd.clone()];
    let fty = if owned {
        owned_ty(full.clone())
    } else {
        f32_ty(full.clone())
    };
    let s1 = f32_ty(vec![sd.clone()]);
    let wl = add_wt(g, &format!("{tag}_wl"), vec![sd.clone()]);
    let rl = add_wt(g, &format!("{tag}_rl"), vec![sd.clone()]);
    let ws = stage_op(g, Stage::Act(Act::Sigmoid), vec![wl], s1.clone());
    let w2 = stage_op(g, Stage::Scale(WR_SCALE), vec![ws], s1.clone());
    let mid = vec![rd.clone(), sd.clone(), DimExpr::Const(1)];
    let mut we = bcast_repl(g, w2, mid.clone());
    if extra_rsh {
        let rsh = Op::View(View::Reshape(Shape(mid.clone())));
        we = add_ty(g, rsh, vec![we], f32_ty(mid.clone()));
    }
    let ex2 = Op::View(View::Expand {
        axis: 2,
        to: dd.clone(),
    });
    we = add_ty(g, ex2.clone(), vec![we], f32_ty(full.clone()));
    let rn = stage_op(g, Stage::Scale(-1.0), vec![rl], s1.clone());
    let rs = stage_op(g, Stage::Act(Act::Sigmoid), vec![rn], s1.clone());
    let rf = stage_op(g, Stage::Scale(-WR_FORGET), vec![rs], s1.clone());
    let rk = stage_op(g, Stage::Shift(1.0), vec![rf], s1);
    let re = bcast_repl(g, rk, mid);
    let re = add_ty(g, ex2, vec![re], f32_ty(full));
    let u_sh = vec![rd, DimExpr::Const(1), dd];
    let uty = if owned {
        owned_ty(u_sh.clone())
    } else {
        f32_ty(u_sh.clone())
    };
    let u1 = add_ty(g, Op::View(View::Reshape(Shape(u_sh))), vec![upd], uty);
    let u_ex = Op::View(View::Expand { axis: 1, to: sd });
    let ue = add_ty(g, u_ex, vec![u1], fty.clone());
    let k0 = stage_op(g, Stage::Mul, vec![streams_in, re], fty.clone());
    let u0 = stage_op(g, Stage::Mul, vec![ue, we], fty.clone());
    stage_op(g, Stage::Add, vec![k0, u0], fty)
}

fn wr_read_node(
    g: &mut Graph,
    streams_in: NodeId,
    tag: &str,
    dims: [DimExpr; 3],
    eps: f32,
    owned: bool,
    shared_bg: Option<NodeId>,
) -> NodeId {
    let [rd, sd, dd] = dims;
    let r_sh = vec![rd.clone(), dd.clone()];
    let rty = if owned {
        owned_ty(r_sh.clone())
    } else {
        f32_ty(r_sh.clone())
    };
    let rl = add_wt(g, &format!("{tag}_rl"), vec![sd.clone()]);
    let sig = stage_op(
        g,
        Stage::Act(Act::Sigmoid),
        vec![rl],
        f32_ty(vec![sd.clone()]),
    );
    let wt = bcast_repl(g, sig, vec![rd, sd]);
    let mx = add_ty(g, Op::Mix(1), vec![streams_in, wt], rty.clone());
    let bg = shared_bg.unwrap_or_else(|| {
        let gn = add_wt(g, &format!("{tag}_g"), vec![dd]);
        bcast_repl(g, gn, r_sh)
    });
    stage_op(g, Stage::RmsNorm { eps }, vec![mx, bg], rty)
}

/// Builds a BF16 write before one norm or two.
pub fn wr_graph(dim: u64, two_reads: bool, emit: bool, with_mm: bool) -> Graph {
    let (rd, sd, dd) = (DimExpr::from(Rows), DimExpr::Const(3), DimExpr::Const(dim));
    let full = vec![rd.clone(), sd.clone(), dd.clone()];
    let row = vec![rd.clone(), dd.clone()];
    let s_ty = float_ty(full, true);
    let u_ty = float_ty(row.clone(), true);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 2048)]);
    let s_in = add_in(&mut g, 0, s_ty.clone());
    let u_in = add_in(&mut g, 1, u_ty.clone());
    let u_use = if with_mm {
        let w = add_wt(&mut g, "up_mm", vec![dd.clone(), dd.clone()]);
        add_ty(&mut g, Op::Matmul, vec![u_in, w], f32_ty(row))
    } else {
        u_in
    };
    let dims = [rd, sd, dd];
    let cur = wr_write_node(&mut g, s_in, u_use, "w", dims.clone(), false, false);
    let na = wr_read_node(&mut g, cur, "a", dims.clone(), WR_EPS_A, false, None);
    let mut outs = vec![(Role::Logits, na)];
    if two_reads {
        let nb = wr_read_node(&mut g, cur, "b", dims, WR_EPS_B, false, None);
        outs.push((Role::Candidates, nb));
    }
    if emit {
        outs.push((Role::Picks, cur));
    }
    add_entry(
        &mut g,
        vec![(Role::Logits, s_ty), (Role::Tokens, u_ty)],
        outs,
    );
    g
}

/// Builds one readout of given streams and its norm.
pub(crate) fn wr_read_graph(dim: u64, in_bf16: bool) -> Graph {
    let dims = [DimExpr::from(Rows), DimExpr::Const(3), DimExpr::Const(dim)];
    let ty = float_ty(dims.to_vec(), in_bf16);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 64)]);
    let streams = add_in(&mut g, 0, ty.clone());
    let norm = wr_read_node(&mut g, streams, "a", dims, WR_EPS_A, false, None);
    add_entry(&mut g, vec![(Role::Logits, ty)], vec![(Role::Logits, norm)]);
    g
}

/// Builds split write and read graphs for BF16 interp.
pub fn wr_split_graphs(dim: u64) -> (Graph, Graph) {
    let (rd, sd, dd) = (DimExpr::from(Rows), DimExpr::Const(3), DimExpr::Const(dim));
    let full = vec![rd.clone(), sd.clone(), dd.clone()];
    let row = vec![rd.clone(), dd.clone()];
    let dims = [rd, sd, dd];
    let mut gw = Graph::new(vec![Dim::bounded(Rows, 2048)]);
    let s0 = add_in(&mut gw, 0, f32_ty(full.clone()));
    let u0 = add_in(&mut gw, 1, f32_ty(row.clone()));
    let out_w = wr_write_node(&mut gw, s0, u0, "w", dims.clone(), false, false);
    add_entry(
        &mut gw,
        vec![
            (Role::Logits, f32_ty(full.clone())),
            (Role::Tokens, f32_ty(row)),
        ],
        vec![(Role::Picks, out_w)],
    );
    let mut gr = Graph::new(vec![Dim::bounded(Rows, 2048)]);
    let s1 = add_in(&mut gr, 0, f32_ty(full.clone()));
    let na = wr_read_node(&mut gr, s1, "a", dims.clone(), WR_EPS_A, false, None);
    let nb = wr_read_node(&mut gr, s1, "b", dims, WR_EPS_B, false, None);
    add_entry(
        &mut gr,
        vec![(Role::Logits, f32_ty(full))],
        vec![(Role::Logits, na), (Role::Candidates, nb)],
    );
    (gw, gr)
}

/// Audits 4-rank owned prompt sharding and its cost.
pub fn wr_prompt_audit() {
    let (rd, sd, dd) = (DimExpr::from(Rows), DimExpr::Const(3), DimExpr::Const(3072));
    let full = vec![rd.clone(), sd.clone(), dd.clone()];
    let row = vec![rd.clone(), dd.clone()];
    let dims = [rd, sd, dd.clone()];
    let mut g = Graph::new(vec![Dim::bounded(Rows, 2048)]);
    let s0 = add_in(&mut g, 0, owned_rows(full.clone()));
    let u0 = add_in(&mut g, 1, owned_rows(row.clone()));
    let u1 = add_in(&mut g, 2, owned_rows(row.clone()));
    // Two transitions: shortcut WrNorm2 followed by WrNorm.
    let s1 = wr_write_node(&mut g, s0, u0, "b0", dims.clone(), true, false);
    let n0a = wr_read_node(&mut g, s1, "b0a", dims.clone(), WR_EPS_A, true, None);
    let n0b = wr_read_node(&mut g, s1, "b0b", dims.clone(), WR_EPS_B, true, None);
    let s2 = wr_write_node(&mut g, s1, u1, "b1", dims.clone(), true, true);
    let n1 = wr_read_node(&mut g, s2, "b1a", dims.clone(), WR_EPS_A, true, None);
    add_entry(
        &mut g,
        vec![
            (Role::Logits, owned_rows(full.clone())),
            (Role::Tokens, owned_rows(row.clone())),
            (Role::Tokens, owned_rows(row.clone())),
        ],
        vec![
            (Role::Logits, n0a),
            (Role::Candidates, n0b),
            (Role::Logits, n1),
            (Role::Picks, s2),
        ],
    );

    let base_dev = b70_dev(true, true, None).ranked(vec![0, 0, 0, 0]);
    for rows in [256u64, 2048] {
        for rank in 0u32..4 {
            let dev = base_dev.clone().as_rank(rank);
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).expect("lower 4-rank wide");
            let rules: Vec<&str> = plan.steps.iter().map(|s| s.rule).collect();
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert_eq!(
                rules,
                ["intel_wide_residual", "intel_wide_residual"],
                "rows={rows} rank={rank} leaked copies: {names:?}"
            );
            assert_eq!(
                names,
                ["intel_wide_write_read_norm2", "intel_wide_write_read_norm"],
                "rows={rows} rank={rank} wrong kernels: {names:?}"
            );
            if rows == 2048 && rank == 0 {
                let two_ms = dev.cost(&plan).seconds * 1e3;
                let nano_35_ms = two_ms * 35.0;
                let nano_40_ms = two_ms * 40.0;
                println!(
                    "4-rank 2048 (512/card): 2-step={two_ms:.3} ms, \
                     35-blk={nano_35_ms:.2} ms, 40-blk={nano_40_ms:.2} ms"
                );
                assert!(
                    nano_40_ms <= 6.0,
                    "40-block 512/card wide_residual {nano_40_ms:.2} ms > 6.0 ms"
                );
            }
        }
    }

    // Shared Expand gain broadcast fuses without extra copies.
    let mut gs = Graph::new(vec![Dim::bounded(Rows, 2048)]);
    let ss = add_in(&mut gs, 0, owned_rows(full.clone()));
    let su = add_in(&mut gs, 1, owned_rows(row.clone()));
    let sg = add_wt(&mut gs, "shared_g", vec![dd]);
    let sbg = bcast_repl(&mut gs, sg, row.clone());
    let sw = wr_write_node(&mut gs, ss, su, "sh", dims.clone(), true, false);
    let sn0 = wr_read_node(&mut gs, sw, "sh0", dims.clone(), WR_EPS_A, true, Some(sbg));
    let sn1 = wr_read_node(&mut gs, sw, "sh1", dims, WR_EPS_B, true, Some(sbg));
    add_entry(
        &mut gs,
        vec![
            (Role::Logits, owned_rows(full)),
            (Role::Tokens, owned_rows(row)),
        ],
        vec![(Role::Logits, sn0), (Role::Candidates, sn1)],
    );
    let ps = lower(&gs, 0, &[(Rows, 2048)], &base_dev.as_rank(1)).expect("lower shared");
    let snames: Vec<&str> = ps.steps.iter().map(|s| s.kernel.name()).collect();
    assert_eq!(
        snames,
        ["intel_wide_write_read_norm2"],
        "shared expand: {snames:?}"
    );
}

/// Checks odd/even producer+consumer lowering invariance for wide_residual.
pub fn wr_invar_audit() {
    let g = wr_graph(3072, true, true, true);
    for &rows in &AUDIT_ROWS {
        let p = card_plan(&g, rows, true, true, None);
        let wr: Vec<&str> = p
            .steps
            .iter()
            .filter(|s| s.rule == "intel_wide_residual")
            .map(|s| s.kernel.name())
            .collect();
        assert_eq!(
            wr,
            ["intel_wide_write_read_norm2"],
            "wide rows={rows}: {wr:?}"
        );
    }
}

/// Checks wide_residual card plans fuse and keep outputs.
pub fn wr_cases_readable() {
    for (two, emit) in [(false, true), (true, true), (false, false)] {
        let g = wr_graph(3072, two, emit, false);
        for rows in [1u64, 16, 512] {
            let p = card_plan(&g, rows, true, true, None);
            assert!(
                outputs_survive(&p, "intel_wide_residual"),
                "wr two={two} emit={emit} rows={rows}"
            );
            assert!(p.steps.iter().any(|s| &*s.kernel.entry() == ENTRY_ROW));
        }
    }
}

/// Runs both norms on the host: norms, then stored streams.
pub fn wr_host_eval(
    tag: &str,
    [rows, dim]: [usize; 2],
    s_in: &[f32],
    upd: &[f32],
    wts: [&[f32]; 6],
) -> [Vec<f32>; 3] {
    let out_path =
        Path::new("/tmp").join(format!("tessera-wr-aud-{tag}-{}.bin", std::process::id()));
    let _ = std::fs::remove_file(&out_path);
    let unit = format!("{CL_SHIM}\n{}", row_text(3, dim));
    let mut drv = String::from(HOST_RT);
    let _ = writeln!(
        drv,
        "#define P const ushort *\n\
         extern void {ENTRY_ROW}(P, P, P, P, P, P, P, P, void *, void *, void *, uint, uint, uint, \
         float, float, float, float, uint, uint);"
    );
    let ins = [s_in, upd].into_iter().chain(wts);
    for (name, vals) in ["sin", "upd", "wl", "rl", "ra", "ga", "rb", "gb"]
        .iter()
        .zip(ins)
    {
        emit_bytes_arr(&mut drv, &format!("g_{name}"), vals, true);
    }
    let sizes = [rows * dim * 2, rows * dim * 2, rows * 3 * dim * 2];
    let outs = ["g_oa", "g_ob", "g_so"];
    for (name, bytes) in outs.iter().zip(sizes) {
        let _ = writeln!(
            drv,
            "static uchar __attribute__((aligned(16))) {name}[{bytes}];"
        );
    }
    // Emits the streams, stores BF16 and takes a second norm.
    let call = format!(
        "{ENTRY_ROW}((P)g_wl, (P)g_rl, (P)g_ra, (P)g_rb, (P)g_sin, (P)g_upd, (P)g_ga, (P)g_gb, \
         g_oa, g_ob, g_so, {rows}u, 3u, {dim}u, {WR_SCALE:.8e}f, {WR_FORGET:.8e}f, \
         {WR_EPS_A:.8e}f, {WR_EPS_B:.8e}f, 1u, 3u);"
    );
    write_host_main(
        &mut drv,
        &[(call.as_str(), rows, 1, 256)],
        &out_path,
        &[0, 1, 2].map(|i| (outs[i], sizes[i])),
    );
    run_host_cl(tag, &[(tag, unit)], &drv);
    let raw = std::fs::read(&out_path).expect("read wr host");
    let _ = std::fs::remove_file(&out_path);
    let (norms, stored) = raw.split_at(sizes[0] + sizes[1]);
    let (a, b) = norms.split_at(sizes[0]);
    [a, b, stored].map(|bytes| decode_bytes(bytes, true))
}
