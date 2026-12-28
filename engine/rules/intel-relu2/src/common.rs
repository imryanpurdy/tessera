//! Shared IR matchers, knobs, and bounds for MXFP4 rules.

use std::fmt::Write;

use tessera_device::form_bf16;
use tessera_graph::{Act, Op, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::{Coded, Matmul};
use tessera_lower::{T, Term, Tree, plan_target};

use crate::site::PickedMxfp4Tune;

/// Shared OpenCL C helpers prepended to every MXFP4 kernel.
pub(crate) const COMMON_KERNEL: &str = include_str!("common.kernel");

/// Helpers for experts stored as `LINES`.
pub(crate) const LINES_KERNEL: &str = include_str!("lines.kernel");

/// Runtime kill switch disabling Intel MXFP4 MoE rules.
pub(crate) const MXFP4_KILL: &str = "TESSERA_DISABLE_INTEL_MXFP4";

/// Maximum rows, columns, and depth accepted by MXFP4 rules.
const MAX_DIM: usize = (u32::MAX as usize) - 1024;

tessera_lower::knob_table! {
    kernel "intel_lined_mxfp4" as Mx4Tune;
    on = 0, knob 0..=1;
    on = 1, chip "0xe223";
    pf_min_rows = 161, knob 1..=65536;
    pf_min_rows = 641, chip "0xe223";
    pf_tile = 0, knob 0..=2;
    pf_tile = 2, chip "0xe223";
    pf_tile_rows = 64, knob 16..=64;
    pf_line_near = 1, knob 0..=1;
    lane_min_rows = 1, knob 1..=65536;
    lane_max_rows = 0, knob 0..=65536;
    lane_max_rows = 64, chip "0xe223";
    lane_up_split = 3, knob 1..=6;
    lane_mix_split = 2, knob 1..=4;
    lane_fine_rows = 65536, knob 1..=65536;
    lane_fine_rows = 2, chip "0xe223";
    live_max_rows = 0, knob 0..=65536;
    live_max_rows = 64, chip "0xe223";
    live_quarter_rows = 2, knob 0..=65536;
    live_narrow_rows = 4, knob 0..=65536;
    live_half_rows = 64, knob 0..=65536;
    lane_near = 1, knob 1..=64;
    lane_near = 4, chip "0xe223";
}

/// Returns true unless the runtime kill switch is set.
#[allow(
    clippy::disallowed_methods,
    reason = "runtime kill switch for Intel MXFP4 kernels"
)]
pub(crate) fn mx4_allowed() -> bool {
    std::env::var_os(MXFP4_KILL).as_deref() != Some(std::ffi::OsStr::new("1"))
}

/// Reads the MXFP4 knob table at the plan target.
pub(crate) fn mx4_tune<'a>(tree: &'a Tree<'_>, rows: usize) -> Mx4Tune<'a> {
    Mx4Tune::at(&tree.knobs, plan_target(tree, rows))
}

/// Token rows of the plan, or `rows` without them.
pub(crate) fn token_rows(tree: &Tree, rows: usize) -> usize {
    plan_target(tree, rows).rows as usize
}

/// True when Intel MXFP4 rules are enabled on this target.
pub(crate) fn mx4_on(tree: &Tree, rows: usize) -> bool {
    mx4_tune(tree, rows).on() == 1 && mx4_allowed()
}

/// True when row count crosses the grouped prefill threshold.
pub(crate) fn use_prefill(rows: usize, tune: &Mx4Tune) -> bool {
    rows >= tune.pf_min_rows()
}

/// Matches `clamped_relu2` or plain `relu2` over a matmul.
pub(crate) fn match_relu2(tree: &Tree, at: T) -> Option<(T, bool, u32)> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Mul) || node.args.len() != 2 || node.args[0] != node.args[1]
    {
        return None;
    }
    let relu = node.args[0];
    let rnode = tree.node(relu);
    if !tree.joins_square(relu) || rnode.term != Term::Stage(Stage::Act(Act::Relu)) {
        return None;
    }
    let _ = form_bf16(rnode.form)?;
    let &src = rnode.args.first()?;
    let (mat, clamp) = Coded::softcap(tree, src).map_or((src, 0), |(x, c)| (x, c.to_bits()));
    if tree.root(mat) || tree.node(mat).term != Term::Op(Op::Matmul) {
        return None;
    }
    let m_bf = form_bf16(tree.node(mat).form)?;
    Some((mat, m_bf, clamp))
}

/// Validated picked MXFP4 matmul site.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Mx4Site {
    pub(crate) x: T,
    pub(crate) w: T,
    pub(crate) ids: T,
    pub(crate) rows: usize,
    pub(crate) x_rows: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) count: usize,
    pub(crate) stride: usize,
    pub(crate) offset: usize,
    pub(crate) repeat: usize,
    pub(crate) first: usize,
    pub(crate) x_bf16: bool,
    pub(crate) form: &'static dyn Stored,
}

/// Storage of experts with a line for each input.
pub(crate) const LINES: &str = "mxfp4_lines";

/// Plain MXFP4, where `IntelPickedMxfp4` is turned off.
pub(crate) fn check_site(tree: &Tree, mat: T) -> Option<Mx4Site> {
    let site = site_of(tree, mat, "mxfp4")?;
    let taken = PickedMxfp4Tune::at(&tree.knobs, plan_target(tree, site.rows)).on() == 1;
    (!taken).then_some(site)
}

/// The same for whole experts stored as `LINES`.
pub(crate) fn lined_site(tree: &Tree, mat: T) -> Option<Mx4Site> {
    let site = site_of(tree, mat, LINES)?;
    let whole = site.offset == 0 && site.stride == site.n;
    (whole && site.n.is_multiple_of(128)).then_some(site)
}

fn site_of(tree: &Tree, mat: T, stored: &str) -> Option<Mx4Site> {
    let s: Matmul = tree.site(mat)?;
    let p = s.picked?;
    if s.form.name() != stored || tree.node(p.ids).form.name() != "u32" {
        return None;
    }
    let x_bf16 = form_bf16(tree.node(s.x).form)?;
    let first = p.first.unwrap_or(0);
    let x_el = tree.elements(s.x);
    if s.m == 0
        || s.m > MAX_DIM
        || s.n == 0
        || s.n > MAX_DIM
        || s.k == 0
        || s.k > MAX_DIM
        || !s.k.is_multiple_of(32)
        || !x_el.is_multiple_of(s.k)
        || p.count == 0
        || p.stride == 0
        || p.repeat == 0
    {
        return None;
    }
    let x_rows = x_el / s.k;
    if x_rows == 0
        || !s.m.is_multiple_of(x_rows)
        || s.m / x_rows != p.repeat
        || tree.elements(p.ids) != s.m
        || tree.elements(mat) != s.m.checked_mul(s.n)?
        || p.offset.checked_add(s.n)? > p.stride
    {
        return None;
    }
    for v in [s.m, s.n, s.k, p.count, p.stride, p.offset, p.repeat, first] {
        u32::try_from(v).ok()?;
    }
    x_rows.checked_mul(s.k)?.checked_mul(4)?;
    let row_bytes = (s.k / 32).checked_mul(17)?;
    p.count.checked_mul(p.stride)?.checked_mul(row_bytes)?;
    s.m.checked_mul(s.n)?.checked_mul(4)?;
    Some(Mx4Site {
        x: s.x,
        w: s.w,
        ids: p.ids,
        rows: s.m,
        x_rows,
        n: s.n,
        k: s.k,
        count: p.count,
        stride: p.stride,
        offset: p.offset,
        repeat: p.repeat,
        first,
        x_bf16,
        form: s.form,
    })
}

/// Formats shared `#define` flags for one MXFP4 kernel build.
pub(crate) fn build_defs(
    x_bf16: bool,
    y_bf16: bool,
    g_bf16: bool,
    relu2: bool,
    mid_bf16: bool,
    clamp_bits: u32,
) -> String {
    let mut out = String::new();
    if x_bf16 {
        let _ = writeln!(out, "#define X_BF16 1");
    }
    if y_bf16 {
        let _ = writeln!(out, "#define Y_BF16 1");
    }
    if g_bf16 {
        let _ = writeln!(out, "#define G_BF16 1");
    }
    if relu2 {
        let _ = writeln!(out, "#define MX4_RELU2 1");
    }
    if mid_bf16 {
        let _ = writeln!(out, "#define MID_BF16 1");
    }
    if clamp_bits != 0 {
        let _ = writeln!(out, "#define MX4_CLAMP_BITS {clamp_bits}u");
    }
    out
}
