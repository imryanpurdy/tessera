//! A sum or a gather every rank takes part in.

use crate::form::BF16_FORM;
use crate::kernels::Map;
use crate::{Crossing, Kernel, KernelRef, Ring};
use tessera_graph::DType;

#[cfg(test)]
mod collective_test;

fn io_ok(bf16: bool, form: &dyn crate::form::Load) -> bool {
    (!bf16 && !form.narrow()) || (bf16 && form.name() == "bf16")
}

/// Sums `len` partials across ranks. The runner's transport does it.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(crate = crate, name = "all_reduce", sizes = [], work = self.len,
    crossing = Crossing { ring: Ring::Full, len: self.len },
    wire = self.wire, source = Map::plain(Vec::new()).source(), launches = Vec::new(),
    accepts = io_ok(self.bf16, form), emits = io_ok(self.bf16, form))]
pub struct AllReduce {
    pub len: usize,
    /// Each rank's part rounds to this before the add.
    pub wire: DType,
    pub bf16: bool,
}
impl AllReduce {
    /// Its kernel name. Runners find sums by it.
    pub const NAME: &'static str = "all_reduce";

    /// The sum `of` over `len` elements, `None` for other kernels.
    pub(crate) fn resized(of: &dyn Kernel, len: usize) -> Option<KernelRef> {
        let wire = of.wire().filter(|_| of.name() == Self::NAME)?;
        let bf16 = of.emits(BF16_FORM);
        Some(KernelRef::new(Self { len, wire, bf16 }))
    }
}

/// Joins each rank's part of `rows` rows into `len` values.
#[derive(Clone, Debug, Kernel)]
#[launch(crate = crate, name = "all_gather", sizes = self.size_list(), work = self.len,
    crossing = Crossing { ring: Ring::Full, len: self.len },
    wire = self.wire, source = Map::plain(Vec::new()).source(), launches = Vec::new(),
    accepts = io_ok(self.bf16, form), emits = io_ok(self.bf16, form))]
pub struct AllGather {
    pub len: usize,
    pub rows: usize,
    /// Each rank's slice crosses at this wire dtype.
    pub wire: DType,
    pub bf16: bool,
    /// Per-rank column widths when uneven, empty when uniform.
    pub widths: Vec<usize>,
}
impl AllGather {
    /// Its kernel name. Runners find gathers by it.
    pub const NAME: &'static str = "all_gather";

    fn size_list(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(1 + self.widths.len());
        out.push(self.rows);
        out.extend_from_slice(&self.widths);
        out
    }
}

/// Sums `total` partials across ranks, keeping `len` at `start`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(crate = crate, name = "reduce_scatter", sizes = [self.start, self.total],
    crossing = Crossing { ring: Ring::Half, len: self.total },
    work = self.total, wire = self.wire, source = Map::plain(Vec::new()).source(),
    launches = Vec::new(), accepts = io_ok(self.bf16, form), emits = io_ok(self.bf16, form))]
pub struct ReduceScatter {
    pub start: usize,
    pub total: usize,
    /// Each rank's part rounds to this before the add.
    pub wire: DType,
    pub bf16: bool,
}
impl ReduceScatter {
    /// Its kernel name. Runners find reduce-scatters by it.
    pub const NAME: &'static str = "reduce_scatter";
}

/// Joins each rank's contiguous rows into `len` values.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(crate = crate, name = "gather_rows", sizes = [self.start], work = self.len,
    crossing = Crossing { ring: Ring::Half, len: self.len },
    wire = self.wire, source = Map::plain(Vec::new()).source(), launches = Vec::new(),
    accepts = io_ok(self.bf16, form), emits = io_ok(self.bf16, form), shared)]
pub struct GatherRows {
    pub len: usize,
    pub start: usize,
    /// Each rank's slice crosses at this wire dtype.
    pub wire: DType,
    pub bf16: bool,
}
impl GatherRows {
    /// Its kernel name. Runners find row gathers by it.
    pub const NAME: &'static str = "gather_rows";
}

/// Joins every rank's columns for this rank's own rows.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(crate = crate, name = "all_to_all", sizes = [self.rows], work = self.len,
    crossing = Crossing { ring: Ring::Half, len: self.len },
    wire = self.wire, source = Map::plain(Vec::new()).source(), launches = Vec::new(),
    accepts = io_ok(self.bf16, form), emits = io_ok(self.bf16, form))]
pub struct AllToAll {
    /// Values each rank gives, and as many it gets.
    pub len: usize,
    /// Rows each rank keeps.
    pub rows: usize,
    pub wire: DType,
    pub bf16: bool,
}
impl AllToAll {
    /// Its kernel name. Runners find own-row gathers by it.
    pub const NAME: &'static str = "all_to_all";
    /// Values move in words of this many bytes.
    const WORD: usize = 16;

    /// `gather` with a `cut` for the rows of `rank`.
    pub(crate) fn of(
        gather: &dyn Kernel,
        cut: &dyn Kernel,
        [rank, ranks]: [usize; 2],
    ) -> Option<Self> {
        let wire = gather.wire().filter(|_| gather.name() == AllGather::NAME)?;
        // An uneven gather also lists the ranks' widths.
        let &[whole] = &gather.sizes()[..] else {
            return None;
        };
        let &[len, 1, 1, run, _, _, _, 1, start] = &cut.sizes()[..] else {
            return None;
        };
        let bf16 = gather.emits(BF16_FORM);
        let (raw, bytes) = [(DType::F32, 4), (DType::Bf16, 2)][usize::from(bf16)];
        let rows = whole / ranks;
        let own = cut.name() == "strided" && run == len && start == rank * len;
        let shares = whole > 0 && whole == ranks * rows && len.is_multiple_of(whole);
        let even = shares && gather.crossing()?.len == ranks * len;
        let piece = len / whole.max(1) * bytes;
        (own && even && wire == raw && piece.is_multiple_of(Self::WORD)).then_some(Self {
            len,
            rows,
            wire,
            bf16,
        })
    }
}
