//! One program for the wide-residual steps that norm.

use crate::common::COMMON_KERNEL;
use crate::{Leaked, leak_cached};

/// OpenCL body that sends a row's loads before any wait.
pub(crate) const ROW_KERNEL: &str = include_str!("wide_row.kernel");

/// Entry name for one and for two norms.
pub(crate) const ENTRY_ROW: &str = "iwr_row_norm";

/// Group memory for both partial sums, in bytes.
pub(crate) const ROW_SLM: usize = 128;

/// Values of a row that 256 lanes load at once.
const TURN: usize = 1024;

/// Most turns and streams that fit the registers.
const MOST: (usize, usize) = (3, 4);

/// Which inputs and outputs of a step are BF16.
pub(crate) struct Forms {
    pub(crate) reads: bool,
    pub(crate) norms: [bool; 2],
    /// `None` when no stream is stored.
    pub(crate) stored: Option<bool>,
}

/// Whether the program takes this shape in these forms.
pub(crate) fn fits(streams: usize, dim: usize, f: &Forms) -> bool {
    let shape = dim.is_multiple_of(TURN)
        && (1..=MOST.0).contains(&(dim / TURN))
        && (1..=MOST.1).contains(&streams);
    shape && f.reads && f.norms[0] == f.norms[1] && f.stored != Some(false)
}

/// OpenCL source text for one row shape.
pub(crate) fn row_text(streams: usize, dim: usize) -> &'static str {
    static CACHE: Leaked<(usize, usize), str> = Leaked::new();
    let turns = dim / TURN;
    leak_cached(&CACHE, (turns, streams), || {
        format!(
            "#define WN_TURNS {turns}u\n#define WN_STREAMS {streams}u\n{COMMON_KERNEL}{ROW_KERNEL}"
        )
    })
}
