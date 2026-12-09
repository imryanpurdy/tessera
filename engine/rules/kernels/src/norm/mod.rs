//! Row norm kernels: plain, lane, layer and residual-add forms.

pub(crate) mod add_rms_norm;
#[cfg(test)]
mod add_rms_norm_test;
pub(crate) mod lane_norm;
pub(crate) mod layer_norm;
pub(crate) mod rms_norm;

use crate::{AHEAD, WIDE};
use tessera_graph::{Op, Stage, View};
use tessera_lower::form::{Load as Stored, plain};
use tessera_lower::module::Target;
use tessera_lower::{Knobs, T, Term, Tree};

/// SIMD groups sharing one wide row in block mode.
pub(crate) const WARPS: u32 = 8;

/// Maximum SIMD groups sharing one wide row.
pub(crate) const MAX_WARPS: u32 = 16;

/// Minimum width to split across a whole block.
pub(crate) const BLOCK_MIN: usize = 512;

/// Minimum width that prefers block mode for prefill batches.
const WIDE_BLOCK_MIN: usize = 1024;

/// Minimum width that widens block mode to 16 warps.
const WIDE_WARPS_MIN: usize = 4096;

/// Maximum rows where narrow block-wide RMS norm wins.
pub(crate) const BLOCK_ROWS: usize = 16;

/// Maximum wide trips held in registers across passes.
pub(crate) const CACHE_TRIPS: u32 = 8;

/// Tunable shape parameters for row RMS norm kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RowCfg {
    pub warps: u32,
    pub wide_warps: u32,
    pub block_min: usize,
    pub wide_block_min: usize,
    pub wide_warps_min: usize,
    pub block_rows: usize,
    pub wide_block_rows: Option<usize>,
    pub cache_trips: u32,
    pub ahead: u32,
}

impl Default for RowCfg {
    fn default() -> Self {
        Self {
            warps: WARPS,
            wide_warps: MAX_WARPS,
            block_min: BLOCK_MIN,
            wide_block_min: WIDE_BLOCK_MIN,
            wide_warps_min: WIDE_WARPS_MIN,
            block_rows: BLOCK_ROWS,
            wide_block_rows: None,
            cache_trips: CACHE_TRIPS,
            ahead: AHEAD,
        }
    }
}

macro_rules! norm_table {
    ($k:literal as $ty:ident) => {
        tessera_lower::knob_table! {
            kernel $k as $ty;
            warps = WARPS as usize, knob 1..=32;
            wide_warps = MAX_WARPS as usize, knob 1..=32;
            block_min = BLOCK_MIN, knob 32..=65536;
            wide_block_min = WIDE_BLOCK_MIN, knob 32..=65536;
            wide_warps_min = WIDE_WARPS_MIN, knob 32..=131072;
            block_rows = BLOCK_ROWS, knob 1..=65536;
            wide_block_rows, knob 1..=65536, unset;
            cache_trips = CACHE_TRIPS as usize, knob 0..=32;
            ahead = AHEAD as usize, knob 1..=16;
        }
    };
}

norm_table!("lane_norm" as LaneNormTune);
norm_table!("add_rms_norm" as AddRmsTune);
norm_table!("pair_rms_concat" as PairRmsTune);
norm_table!("layer_norm" as LayerNormTune);

macro_rules! read_row_cfg {
    ($tune:expr) => {
        Self {
            warps: $tune.warps() as u32,
            wide_warps: $tune.wide_warps() as u32,
            block_min: $tune.block_min(),
            wide_block_min: $tune.wide_block_min(),
            wide_warps_min: $tune.wide_warps_min(),
            block_rows: $tune.block_rows(),
            wide_block_rows: $tune.wide_block_rows(),
            cache_trips: $tune.cache_trips() as u32,
            ahead: $tune.ahead() as u32,
        }
    };
}

impl RowCfg {
    /// Reads shape knobs for `kernel` at `target`.
    pub(crate) fn at(knobs: &Knobs, kernel: &str, target: Target<'_>) -> Self {
        match kernel {
            "lane_norm" => read_row_cfg!(LaneNormTune::at(knobs, target)),
            "add_rms_norm" => read_row_cfg!(AddRmsTune::at(knobs, target)),
            "pair_rms_concat" => read_row_cfg!(PairRmsTune::at(knobs, target)),
            "layer_norm" => read_row_cfg!(LayerNormTune::at(knobs, target)),
            _ => panic!("no row knob table for {kernel}"),
        }
    }

    pub(crate) fn warps(self, width: usize) -> u32 {
        if width >= self.wide_warps_min {
            self.wide_warps
        } else {
            self.warps
        }
    }

    pub(crate) fn use_block(self, rows: usize, width: usize) -> bool {
        (rows <= self.block_rows && width >= self.block_min)
            || (width >= self.wide_block_min && self.wide_block_rows.is_none_or(|cap| rows <= cap))
    }
}

/// Thread count in block mode for `warps`.
pub(crate) fn block_threads(warps: u32, lanes: usize) -> u32 {
    warps * lanes as u32
}

/// Elements one pass of a row's threads covers.
fn stride(block: bool, warps: u32, lanes: usize) -> usize {
    let groups = if block { warps as usize } else { 1 };
    groups * lanes * WIDE as usize
}

/// Trip count cached in registers, or zero when too wide.
pub(crate) fn cache_trips(
    width: usize,
    block: bool,
    warps: u32,
    max_trips: u32,
    lanes: usize,
) -> u32 {
    if max_trips == 0 {
        return 0;
    }
    let trips = width.div_ceil(stride(block, warps, lanes)) as u32;
    if trips <= max_trips { trips } else { 0 }
}

/// Whether `width` divides the row tile cleanly.
pub(crate) fn exact_trips(width: usize, block: bool, warps: u32, lanes: usize) -> bool {
    width.is_multiple_of(stride(block, warps, lanes))
}

/// Source entry tag capturing block warps, cached trips, and alignment.
pub(crate) fn row_tag(
    width: usize,
    block: bool,
    warps: u32,
    max_trips: u32,
    ahead: u32,
    lanes: usize,
) -> String {
    let cached = cache_trips(width, block, warps, max_trips, lanes);
    let w = if block && warps != WARPS {
        format!("_w{warps}")
    } else {
        String::new()
    };
    let c = if cached > 0 {
        format!(
            "_c{cached}{}",
            if exact_trips(width, block, warps, lanes) {
                "x"
            } else {
                ""
            }
        )
    } else if max_trips != CACHE_TRIPS {
        "_nc".into()
    } else {
        String::new()
    };
    let a = if ahead != AHEAD {
        format!("_a{ahead}")
    } else {
        String::new()
    };
    format!("{w}{c}{a}")
}

/// Matches `r + r * gain` where `r` is `rms(x, eps)`.
pub(crate) fn rms_plus_one(tree: &Tree, at: T) -> Option<(T, T, f32, usize, usize, u32)> {
    let node = tree.node(at);
    let (Term::Stage(Stage::Add), &[a, b]) = (&node.term, node.args.as_slice()) else {
        return None;
    };
    let (len, full_w) = (tree.elements(at), *node.shape.last()?);
    for (r, m) in [(a, b), (b, a)] {
        let r_base = match &tree.node(r).term {
            Term::Op(Op::View(View::Reshape(_))) => *tree.node(r).args.first()?,
            _ => r,
        };
        let rn = tree.node(r_base);
        let (Term::Stage(Stage::Rms { eps }), &[x]) = (&rn.term, rn.args.as_slice()) else {
            continue;
        };
        let mn = tree.node(m);
        let (Term::Stage(Stage::Mul), &[u, v]) = (&mn.term, mn.args.as_slice()) else {
            continue;
        };
        if tree.root(m) {
            continue;
        }
        let gain = match (
            u == r && tree.elements(v) == full_w,
            v == r && tree.elements(u) == full_w,
        ) {
            (true, _) => v,
            (_, true) => u,
            _ => continue,
        };
        let width = *tree.node(x).shape.last()?;
        if width > 0
            && tree.elements(x) == len
            && full_w.is_multiple_of(width)
            && (len / width).is_multiple_of(full_w / width)
        {
            return Some((
                x,
                gain,
                *eps,
                len,
                width,
                u32::try_from(full_w / width).ok()?,
            ));
        }
    }
    None
}

/// Peels an unshared `Reshape -> Slice` per row.
pub(crate) fn peel_row_slice(
    tree: &Tree,
    mut t: T,
    rows: usize,
    width: usize,
    form: &dyn Stored,
) -> Option<(T, usize, usize)> {
    while !tree.root(t) && matches!(tree.node(t).term, Term::Op(Op::View(View::Reshape(_)))) {
        t = tree.node(t).args[0];
    }
    if tree.root(t) {
        return None;
    }
    let Term::Op(Op::View(View::Slice { axis, start, .. })) = &tree.node(t).term else {
        return None;
    };
    let a = *axis as usize;
    if tree.node(t).shape.get(a).copied() != Some(1) {
        return None;
    }
    let q = tree.eval(start)? as usize;
    let src_id = tree.node(t).args[0];
    let src = tree.node(src_id);
    if plain(src.form).name() != form.name() {
        return None;
    }
    let outer: usize = src.shape[..a].iter().product();
    let q_cnt = src.shape[a];
    let inner: usize = src.shape[a + 1..].iter().product();
    if outer != rows || inner != width || q_cnt <= 1 || q >= q_cnt {
        return None;
    }
    Some((src_id, q_cnt * width, q * width))
}
