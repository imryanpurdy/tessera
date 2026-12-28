//! Test harness for the wide-residual rule and its readout.

use std::path::Path;

use tessera_graph::DimName::Rows;
use tessera_graph::{DimExpr, Graph, NodeId, Op, View};
use tessera_lower::{Device, Plan, lower};
use tessera_testkit::graphs::push_node;

use crate::common::KERNELS_KILL;
use crate::testutil::audit::{
    WR_EPS_A, b70_dev, check_close, decode_bytes, det_vec, emit_bytes_arr, max_diff, wr_graph,
    wr_read_graph, wr_split_graphs, write_host_main,
};
use crate::testutil::{
    CL_SHIM, HOST_RT, check_ze_limits, other_platform, round_bf16, run_host_cl, sigmoid_f32,
};
use crate::wide_residual::WIDE_SOURCE;

/// Panic-safe guard toggling `TESSERA_DISABLE_INTEL_KERNELS=1`.
struct KillGuard;

#[allow(
    clippy::disallowed_methods,
    reason = "tests verify the runtime kill switch env var"
)]
impl KillGuard {
    fn set() -> Self {
        unsafe { std::env::set_var(KERNELS_KILL, "1") };
        Self
    }
}

#[allow(
    clippy::disallowed_methods,
    reason = "tests verify the runtime kill switch env var"
)]
impl Drop for KillGuard {
    fn drop(&mut self) {
        unsafe { std::env::remove_var(KERNELS_KILL) };
    }
}

/// `g` with a rank's rows cut out of 64 repeats.
fn cut_rows(g: &Graph) -> Graph {
    let (mut out, whole) = (g.clone(), DimExpr::Const(64));
    out.nodes.clear();
    let mut to: Vec<NodeId> = Vec::new();
    for n in &g.nodes {
        let args = n.args.iter().map(|a| to[a.0 as usize]).collect();
        let at = match &n.op {
            Op::View(View::Expand { axis: 0, to: rows }) => {
                let mut ty = n.ty.clone();
                ty.shape.0[0] = whole.clone();
                let all = View::Expand {
                    axis: 0,
                    to: whole.clone(),
                };
                let all = push_node(&mut out, Op::View(all), args, ty);
                let cut = View::Slice {
                    axis: 0,
                    start: DimExpr::Const(0),
                    len: rows.clone(),
                };
                push_node(&mut out, Op::View(cut), vec![all], n.ty.clone())
            }
            op => push_node(&mut out, op.clone(), args, n.ty.clone()),
        };
        to.push(at);
    }
    for o in out.entries.iter_mut().flat_map(|e| &mut e.outputs) {
        o.node = to[o.node.0 as usize];
    }
    out
}

/// Checks `ocloc -device 0xe223` zero-spill gate of the readout.
pub fn wr_ocloc_gate() {
    check_ze_limits(WIDE_SOURCE, "wide_residual");
}

/// Kernel names of `plan`.
fn names(plan: &Plan) -> Vec<&'static str> {
    plan.steps.iter().map(|s| s.kernel.name()).collect()
}

/// Checks the three steps, and what the rule leaves alone.
pub fn wr_lowering_gate() {
    let lowered = |g: &Graph, dev: &Device| lower(g, 0, &[(Rows, 4)], dev).expect("lower");
    let dev = b70_dev(true, true, None);
    let two = wr_graph(3072, true, true, false);
    let cases = [
        ("intel_wide_read_norm", wr_read_graph(3072, true)),
        (
            "intel_wide_write_read_norm",
            wr_graph(3072, false, false, false),
        ),
        (
            "intel_wide_write_read_norm",
            wr_graph(3072, false, true, false),
        ),
        (
            "intel_wide_write_read_norm2",
            wr_graph(3072, true, false, false),
        ),
        ("intel_wide_write_read_norm2", two.clone()),
    ];
    for (want, g) in &cases {
        assert_eq!(names(&lowered(g, &dev)), [*want]);
        assert_eq!(names(&lowered(&cut_rows(g), &dev)), [*want], "cut rows");
    }
    let f32_dev = b70_dev(false, false, None);
    let f32s = lowered(&wr_read_graph(3072, false), &f32_dev);
    assert_eq!(names(&f32s), ["intel_wide_read_norm"], "F32");

    let plain = |g: &Graph, dev: &Device, why: &str| {
        let names = names(&lowered(g, dev));
        let ours = names.iter().any(|n| n.starts_with("intel_wide_"));
        assert!(!ours, "{why}: {names:?}");
    };
    plain(&wr_split_graphs(3072).0, &f32_dev, "a write alone");
    plain(&two, &dev.clone().on(other_platform()), "another chip");
    let off = b70_dev(true, true, Some("intel_wide_residual:on=0"));
    plain(&two, &off, "switched off");
    let _guard = KillGuard::set();
    plain(&two, &dev, "the kill switch");
}

/// One readout over three streams of `dim` values.
struct Readout {
    dim: usize,
    bf16: bool,
    streams: Vec<f32>,
    logit: Vec<f32>,
    gain: Vec<f32>,
}

impl Readout {
    fn new(rows: usize, dim: usize, bf16: bool) -> Self {
        Self {
            dim,
            bf16,
            streams: det_vec(rows * 3 * dim, 11, 2.0),
            logit: det_vec(3, 53, 1.2),
            gain: det_vec(dim, 67, 1.0),
        }
    }

    fn stored(&self, v: f32) -> f32 {
        if self.bf16 { round_bf16(v) } else { v }
    }

    /// Exact Rust f32 reference.
    fn want(&self) -> Vec<f32> {
        let mut out = Vec::new();
        for row in self.streams.chunks(3 * self.dim) {
            let value = |s: usize, c: usize| self.stored(row[s * self.dim + c]);
            let read = |s: usize, c| value(s, c) * sigmoid_f32(self.logit[s]);
            let mix = |c| (0..3).map(|s| read(s, c)).sum::<f32>();
            let mixed: Vec<f32> = (0..self.dim).map(mix).collect();
            let square: f32 = mixed.iter().map(|v| v * v).sum();
            let inv = 1.0 / (square / self.dim as f32 + WR_EPS_A).sqrt();
            let gained = mixed.iter().zip(&self.gain);
            out.extend(gained.map(|(v, g)| self.stored(v * inv * g)));
        }
        out
    }

    /// Runs `iwr_read_norm` on the host over the first rows.
    fn run(&self, tag: &str, rows: usize) -> Vec<f32> {
        let (dim, bf16) = (self.dim, self.bf16);
        let out_path =
            Path::new("/tmp").join(format!("tessera-wr-{tag}-{}.bin", std::process::id()));
        let _ = std::fs::remove_file(&out_path);
        let bytes = rows * dim * if bf16 { 2 } else { 4 };
        let mut drv = format!(
            "{HOST_RT}
extern void iwr_read_norm(const uchar*, const uchar*, const uchar*, uchar*, uint, uint, uint, float, uint);
static uchar __attribute__((aligned(16))) g_out[{bytes}];
"
        );
        emit_bytes_arr(&mut drv, "g_in", &self.streams[..rows * 3 * dim], bf16);
        emit_bytes_arr(&mut drv, "g_logit", &self.logit, false);
        emit_bytes_arr(&mut drv, "g_gain", &self.gain, false);
        let mask = if bf16 { 0b1001 } else { 0 };
        let call = format!(
            "iwr_read_norm(g_in, g_logit, g_gain, g_out, {rows}u, 3u, {dim}u, {WR_EPS_A:.8e}f, {mask}u);"
        );
        write_host_main(
            &mut drv,
            &[(call.as_str(), rows, 1, 256)],
            &out_path,
            &[("g_out", bytes)],
        );
        let unit = format!("{CL_SHIM}\n{WIDE_SOURCE}");
        run_host_cl(tag, &[(tag, unit)], &drv);
        let raw = std::fs::read(&out_path).expect("read wr host");
        let _ = std::fs::remove_file(&out_path);
        decode_bytes(&raw, bf16)
    }
}

/// The readout against its reference, and rows alone.
pub fn wr_read_parity() {
    for (dim, bf16) in [(128, false), (3072, true), (5632, false)] {
        let tag = format!("rn_{dim}");
        let mut case = Readout::new(8, dim, bf16);
        let (got, want) = (case.run(&tag, 8), case.want());
        let tol = if bf16 { 2e-2 } else { 1e-4 };
        check_close(&got, &want, tol, &tag);
        for rows in [1, 2, 5] {
            let fewer = case.run(&format!("{tag}_{rows}"), rows);
            assert_eq!(fewer, got[..rows * dim], "{tag}: {rows} rows differ");
        }
        // Negative control: one changed value moves the row.
        case.streams[0] += 5.0;
        let moved = max_diff(&case.run(&format!("{tag}_bad"), 1), &want[..dim]);
        assert!(moved > tol, "{tag}: a changed value stayed hidden");
    }
}
