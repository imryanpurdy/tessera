//! Pinned memory for inputs without a stage.

use super::Runner;
use super::io_stage::{MAX_STAGE_BYTES, MIN_STAGE_BYTES};
use crate::kv::Pinned;
use tessera_gpukit::device::Device;
use tessera_mem::{DType, Tensor};
use tessera_run::lend::{Block, lends};

impl<D: Device> Block for Pinned<D> {
    fn bytes(&self) -> &[u8] {
        Pinned::bytes(self)
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
        Pinned::bytes_mut(self)
    }
}

impl<D: Device> Runner<D> {
    /// Pinned floats under `shape`, holding anything, where they pay.
    pub(super) fn lend_floats(&self, shape: &[usize]) -> Option<Tensor> {
        let bytes = shape.iter().product::<usize>() * DType::F32.bytes();
        let staged = (MIN_STAGE_BYTES..=MAX_STAGE_BYTES).contains(&bytes);
        let mapped = self.ctx.unified() || self.ctx.capturing();
        if !staged || mapped || !lends(&self.knobs, &self.chip) {
            return None;
        }
        self.loans.lend(shape, |size| Pinned::open(self.ctx, size))
    }
}
