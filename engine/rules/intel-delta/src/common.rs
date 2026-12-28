//! Shared IR matchers, knobs, and Q/K L2-norm peeling.

use tessera_device::{flag_bf16, form_bf16};
use tessera_graph::Stage;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Keeping, Read, T, Term, Tree, plan_target, sites};

/// Shared OpenCL C helpers prepended to delta kernel sources.
pub(crate) const COMMON_KERNEL: &str = include_str!("common.kernel");

/// The fade that decode and both runs share.
pub(crate) const FADE_KERNEL: &str = include_str!("hh_fade.kernel");

/// Runtime kill switch disabling Intel Xe2 3-HH delta rules.
pub(crate) const DELTA_HH_KILL: &str = "TESSERA_DISABLE_INTEL_DELTA_HH";

/// Runtime kill switch disabling Intel Xe2 GDP gate fusions.
pub(crate) const GDP_FUSE_KILL: &str = "TESSERA_DISABLE_INTEL_GDP_FUSE";

tessera_lower::knob_table! {
    kernel "intel_delta_hh" as HhTune;
    on = 0, knob 0..=1;
    on = 1, chip "0xe223";
    dec_max_rows = 65536, knob 0..=65536;
    // Rows from which four of a slot add at once.
    run = 0, knob 0..=1;
    run = 1, chip "0xe223";
    run_min_rows = 64, knob 1..=65536;
}

/// Text that gives arguments known values, so unused paths go.
pub(crate) fn fixed_args(name: &str, values: &[(&str, usize)]) -> String {
    let set: String = values
        .iter()
        .map(|(arg, v)| format!(" {arg} = {v}u;"))
        .collect();
    format!("#define {name}{set}\n")
}

/// Checks one runtime kill switch environment variable.
#[allow(
    clippy::disallowed_methods,
    reason = "runtime kill switch for Intel Xe2 delta rules"
)]
fn kill_unset(var: &str) -> bool {
    std::env::var_os(var).as_deref() != Some(std::ffi::OsStr::new("1"))
}

/// True unless `TESSERA_DISABLE_INTEL_DELTA_HH=1` is set.
pub(crate) fn hh_allowed() -> bool {
    kill_unset(DELTA_HH_KILL)
}

/// True unless `TESSERA_DISABLE_INTEL_GDP_FUSE=1` is set.
pub(crate) fn gdp_fuse_allowed() -> bool {
    kill_unset(GDP_FUSE_KILL)
}

/// Reads the `intel_delta_hh` knob table for `rows`.
pub(crate) fn hh_tune<'a>(tree: &'a Tree<'_>, rows: usize) -> HhTune<'a> {
    HhTune::at(&tree.knobs, plan_target(tree, rows))
}

/// True when `intel_delta_hh` is enabled on this target.
pub(crate) fn hh_on(tree: &Tree, rows: usize) -> bool {
    hh_tune(tree, rows).on() == 1 && hh_allowed()
}

/// Optional Q and K per-head L2-norm plus K post-scale metadata.
#[derive(Clone, Copy, Debug)]
pub(crate) struct QkNorm {
    pub(crate) q: T,
    pub(crate) k: T,
    pub(crate) q_norm: bool,
    pub(crate) k_norm: bool,
    pub(crate) q_eps: f32,
    pub(crate) q_scale: f32,
    pub(crate) k_eps: f32,
    pub(crate) k_scale: f32,
    pub(crate) q_rms_bf: bool,
    pub(crate) q_sc_bf: bool,
    pub(crate) k_rms_bf: bool,
    pub(crate) k_sc_bf: bool,
}

fn peel_private(tree: &Tree, t: T) -> bool {
    !tree.root(t)
        && !tree.outputs.iter().any(|(o, _)| *o == t)
        && !tree.appends(t)
        && tree.users(t).len() == 1
}

/// Peels optional `Scale(s)` over `Rms { eps }` ending in `key_width`.
pub(crate) fn peel_l2_norm(
    tree: &Tree,
    at: T,
    key_width: usize,
) -> Option<(T, f32, f32, bool, bool)> {
    if !peel_private(tree, at) {
        return None;
    }
    let node = tree.node(at);
    let (rms_t, scale, sc_bf) = match node.term {
        Term::Stage(Stage::Scale(s)) if s.is_finite() => {
            let sc_bf = form_bf16(node.form)?;
            let prev = *node.args.first()?;
            if !peel_private(tree, prev) {
                return None;
            }
            (prev, s, sc_bf)
        }
        _ => (at, 1.0f32, false),
    };
    let rnode = tree.node(rms_t);
    let Term::Stage(Stage::Rms { eps }) = rnode.term else {
        return None;
    };
    if !eps.is_finite() || eps < 0.0 {
        return None;
    }
    let rms_bf = form_bf16(rnode.form)?;
    let raw = *rnode.args.first()?;
    let raw_node = tree.node(raw);
    form_bf16(raw_node.form)?;
    if raw_node.shape.last().copied() != Some(key_width) || tree.elements(raw) != tree.elements(at)
    {
        return None;
    }
    Some((raw, eps, scale, rms_bf, sc_bf))
}

/// Optionally peels Q and K per-head L2-norms and post-scales.
pub(crate) fn peel_qk_l2_norm(tree: &Tree, q: T, k: T, key_width: usize) -> QkNorm {
    let (q_t, q_norm, q_eps, q_scale, q_rms_bf, q_sc_bf) = match peel_l2_norm(tree, q, key_width) {
        Some((raw, eps, sc, rbf, sbf)) => (raw, true, eps, sc, rbf, sbf),
        None => (q, false, 0.0, 1.0, false, false),
    };
    let (k_t, k_norm, k_eps, k_scale, k_rms_bf, k_sc_bf) = match peel_l2_norm(tree, k, key_width) {
        Some((raw, eps, sc, rbf, sbf)) => (raw, true, eps, sc, rbf, sbf),
        None => (k, false, 0.0, 1.0, false, false),
    };
    QkNorm {
        q: q_t,
        k: k_t,
        q_norm,
        k_norm,
        q_eps,
        q_scale,
        k_eps,
        k_scale,
        q_rms_bf,
        q_sc_bf,
        k_rms_bf,
        k_sc_bf,
    }
}

/// Validated multi-Householder delta recurrence site for Intel Xe2.
#[derive(Clone, Debug)]
pub(crate) struct HhSite {
    pub(crate) site: sites::Delta,
    pub(crate) io_flags: u8,
    pub(crate) qk_norm: QkNorm,
    pub(crate) reads: Vec<Read>,
    pub(crate) keeping: Keeping,
    /// Cores of the chip.
    pub(crate) cores: usize,
}

/// Validates a multi-Householder delta site with F32/BF16 I/O flags.
pub(crate) fn check_hh_site(tree: &Tree, at: T) -> Option<HhSite> {
    let site: sites::Delta = tree.site(at)?;
    let (state_idx, [slots, positions]) = site.state?;
    if site.vector_decay
        || !(2..=16).contains(&site.householder)
        || !matches!(site.key_width, 64 | 128)
        || site.width == 0
        || !site.width.is_multiple_of(8)
        || site.heads == 0
        || site.kv_heads == 0
        || !site.heads.is_multiple_of(site.kv_heads)
    {
        return None;
    }
    let qk_norm = peel_qk_l2_norm(tree, site.reads[0], site.reads[1], site.key_width);
    let io_nodes = [
        qk_norm.q,
        qk_norm.k,
        site.reads[2],
        site.reads[3],
        site.reads[4],
        at,
    ];
    let mut io_flags = 0u8;
    for (bit, &node) in io_nodes.iter().enumerate() {
        if form_bf16(tree.node(node).form)? {
            io_flags |= 1u8 << (bit as u8);
        }
    }
    if tree.node(slots).form.name() != "u32" || tree.node(positions).form.name() != "u32" {
        return None;
    }
    let reads = vec![
        Read::Node(qk_norm.q),
        Read::Node(qk_norm.k),
        Read::Node(site.reads[2]),
        Read::Node(site.reads[3]),
        Read::Node(site.reads[4]),
        Read::Node(slots),
        Read::Node(positions),
        Read::Kept(state_idx),
    ];
    Some(HhSite {
        site,
        io_flags,
        qk_norm,
        reads,
        keeping: tree.keeping(),
        cores: tree.units.max(1),
    })
}

/// True when `input` matches `io_flags` and F32 state.
pub(crate) fn accepts_hh_io(io_flags: u8, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=4 => form_bf16(form) == Some(flag_bf16(io_flags, input as u8)),
        5 | 6 => form.name() == "u32",
        _ => form.name() == "f32",
    }
}

/// True when output form matches bit 5 of `io_flags`.
pub(crate) fn emits_hh_io(io_flags: u8, form: &dyn Stored) -> bool {
    form_bf16(form) == Some(flag_bf16(io_flags, 5))
}
