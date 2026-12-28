//! Shared IR helpers and the kill switch.

use std::fmt::Write;

use tessera_device::form_bf16;
use tessera_graph::{Act, Op, Stage, View};
use tessera_lower::sites::Coded;
use tessera_lower::{T, Term, Tree};

/// Whether `cur` repeats one value along axis `cut`.
pub(crate) fn repeats_axis(tree: &Tree, mut cur: T, cut: u32) -> bool {
    while !tree.leaf(cur) {
        let nd = tree.node(cur);
        match nd.term {
            Term::Op(Op::View(View::Expand { axis, .. })) => {
                if axis == cut {
                    return true;
                }
                cur = nd.args[0];
            }
            Term::Op(Op::View(View::Reshape(_)))
                if cut == 0 && nd.shape.first() == tree.node(nd.args[0]).shape.first() =>
            {
                cur = nd.args[0];
            }
            _ => return false,
        }
    }
    false
}

/// Shared OpenCL C helpers prepended to Intel kernel units.
pub(crate) const COMMON_KERNEL: &str = include_str!("common.kernel");

/// Runtime kill switch disabling Intel Xe2 auxiliary kernels.
pub(crate) const KERNELS_KILL: &str = "TESSERA_DISABLE_INTEL_KERNELS";

/// Returns true unless `TESSERA_DISABLE_INTEL_KERNELS=1` is set.
#[allow(
    clippy::disallowed_methods,
    reason = "runtime kill switch for Intel Xe2 kernels"
)]
pub(crate) fn kernels_allowed() -> bool {
    std::env::var_os(KERNELS_KILL).as_deref() != Some(std::ffi::OsStr::new("1"))
}

/// Matches `Mul(r, r)` over `Relu(softcap(x, cap))` with `cap > 0`.
pub fn match_clamped_relu2(tree: &Tree, at: T) -> Option<(T, bool, u32)> {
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
    let (inp, cap) = Coded::softcap(tree, src)?;
    if !cap.is_finite() || cap <= 0.0 {
        return None;
    }
    let in_bf = form_bf16(tree.node(inp).form)?;
    Some((inp, in_bf, cap.to_bits()))
}

/// Formats BF16 input/output `#define` flags for OpenCL compilation.
pub(crate) fn io_defs(x_bf16: bool, y_bf16: bool) -> String {
    let mut out = String::new();
    if x_bf16 {
        let _ = writeln!(out, "#define IK_X_BF16 1");
    }
    if y_bf16 {
        let _ = writeln!(out, "#define IK_Y_BF16 1");
    }
    out
}
