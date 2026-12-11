//! Shared helpers, constants, and bounds checks for DFlash CUDA rules.

use tessera_graph::{Op, View};
use tessera_lower::form::Load as Stored;
pub(crate) use tessera_lower::plan_target;
use tessera_lower::{Extent, T, Term, Tree};

pub(crate) fn max_width(threads: usize) -> usize {
    (u32::MAX as usize) - threads * 4
}

pub(crate) fn max_grid_x(threads: usize) -> usize {
    (u32::MAX as usize) / threads
}

pub const ENTRIES: [&str; 9] = [
    "cuda_dflash_codes",
    "cuda_dflash_rms",
    "cuda_dflash_gate",
    "cuda_dflash_refine_gate",
    "cuda_dflash_out",
    "cuda_dflash_gather_pred",
    "cuda_dflash_refine_norm",
    "cuda_dflash_dot",
    "cuda_dflash_gather_dot",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Kind {
    Codes,
    Rms,
    Gate,
    RefineGate,
    Out,
    GatherPred,
    RefineNorm,
    Dot,
    GatherDot,
}

impl Kind {
    pub(crate) fn entry(self) -> &'static str {
        ENTRIES[self as usize]
    }

    pub(crate) fn tc_entry(self) -> &'static str {
        match self {
            Self::Dot => "cuda_dflash_dot_tc",
            Self::GatherDot => "cuda_dflash_gdot_tc",
            _ => self.entry(),
        }
    }

    pub(crate) fn smem_bytes(self, warps: usize) -> usize {
        match self {
            Self::Codes | Self::Rms | Self::RefineNorm => warps * 4,
            _ => 0,
        }
    }
}

pub(crate) const W_INT4_BIT: u8 = 3;

pub(crate) fn is_w_int4(flags: u8) -> bool {
    flag_bf16(flags, W_INT4_BIT)
}

#[derive(Clone, Copy)]
pub(crate) struct TcLimits {
    pub dot_tc: bool,
    pub min_m: usize,
    pub min_n: usize,
    pub min_out: usize,
    pub i4_min_m: usize,
    pub i4_min_ctas: usize,
}

pub(crate) fn tc_eligible(kind: Kind, flags: u8, dims: [usize; 5], lim: TcLimits) -> bool {
    let [b, m, n, k, _] = dims;
    if !lim.dot_tc
        || !matches!(kind, Kind::Dot | Kind::GatherDot)
        || !flag_bf16(flags, 0)
        || k < 128
    {
        return false;
    }
    if flag_bf16(flags, 1) {
        m >= lim.min_m
            && n >= lim.min_n
            && b.saturating_mul(m).saturating_mul(n) >= lim.min_out
            && k.is_multiple_of(8)
    } else if kind == Kind::GatherDot && is_w_int4(flags) {
        let ctas = b
            .saturating_mul(m.div_ceil(16))
            .saturating_mul(n.div_ceil(8));
        m >= lim.i4_min_m && ctas >= lim.i4_min_ctas && k.is_multiple_of(32)
    } else {
        false
    }
}

/// Whether a plain float form is BF16.
pub(crate) fn form_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

pub(crate) fn flag_bf16(flags: u8, bit: u8) -> bool {
    (flags & (1 << bit)) != 0
}

pub(crate) fn flag_bytes(flags: u8, bit: u8, elems: usize) -> f64 {
    (if flag_bf16(flags, bit) { 2 } else { 4 } * elems) as f64
}

/// Validates loop-wrap and launch-grid bounds for `dflash_bridge` kernels.
pub(crate) fn check_bridge_bounds(
    grid_x: usize,
    width: usize,
    threads: usize,
    counts: &[usize],
) -> bool {
    threads > 0
        && threads <= 1024
        && threads.is_multiple_of(32)
        && width > 0
        && width <= max_width(threads)
        && width.is_multiple_of(4)
        && (1..=max_grid_x(threads)).contains(&grid_x)
        && grid_x
            .checked_mul(threads)
            .and_then(|t| u32::try_from(t).ok())
            .is_some()
        && counts.iter().all(|&v| u32::try_from(v).is_ok())
}

pub(crate) fn pack_flags(bits: &[bool]) -> u8 {
    bits.iter()
        .enumerate()
        .fold(0u8, |acc, (i, &b)| acc | (u8::from(b) << i))
}

pub(crate) fn all_fixed(tree: &Tree, t: T) -> bool {
    tree.node(t)
        .extents
        .iter()
        .all(|e| matches!(e, Extent::Fixed(_)))
}

pub(crate) fn peel_reshapes(tree: &Tree, mut t: T) -> T {
    let want = tree.node(t).form.name();
    while !tree.root(t)
        && matches!(tree.node(t).term, Term::Op(Op::View(View::Reshape(_))))
        && tree.node(tree.node(t).args[0]).form.name() == want
    {
        t = tree.node(t).args[0];
    }
    t
}

pub(crate) struct Matched {
    pub kind: Kind,
    pub reads: Vec<T>,
    pub out_len: usize,
    pub dims: [usize; 5],
    pub vocab: usize,
    pub first: usize,
    pub f: [f32; 2],
    pub flags: u8,
    pub width: usize,
    pub rows_hint: usize,
    pub aux_bound: usize,
}

impl Matched {
    pub(crate) fn new(
        kind: Kind,
        reads: Vec<T>,
        out_len: usize,
        dims: [usize; 5],
        flags: u8,
        width: usize,
        rows_hint: usize,
    ) -> Self {
        Self {
            kind,
            reads,
            out_len,
            dims,
            vocab: 0,
            first: 0,
            f: [0.0, 0.0],
            flags,
            width,
            rows_hint,
            aux_bound: 0,
        }
    }

    pub(crate) fn with_table(mut self, vocab: usize, first: usize) -> Self {
        (self.vocab, self.first) = (vocab, first);
        self
    }

    pub(crate) fn with_floats(mut self, f0: f32, f1: f32) -> Self {
        self.f = [f0, f1];
        self
    }

    pub(crate) fn with_aux(mut self, aux_bound: usize) -> Self {
        self.aux_bound = aux_bound;
        self
    }
}
