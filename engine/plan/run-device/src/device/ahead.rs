//! Lets the host go on while the device still works.

use super::{Runner, device_buf};
use tessera_gpukit::device::Device;
use tessera_gpukit::launch::Launch;
use tessera_run::{Ahead, Error};

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    /// Drains the device stream.
    pub(crate) fn finish_ctx(&self) -> Result<(), Error> {
        self.fence.check_access(self.ctx)?;
        self.ctx.finish()?;
        if self.ctx.thread_local_queue() {
            self.fence.sync(self.ctx)?;
        }
        self.fence.clear();
        self.note_pager_sync(true);
        Ok(())
    }

    pub(super) fn bound_ptrs(&self) -> Vec<u64> {
        self.base
            .held
            .bound()
            .map(|b| device_buf::<D>(b).device_ptr())
            .collect()
    }

    /// Waits for what still uses evicted graphs or retired buffers.
    pub(super) fn drain_evicted(&mut self) -> Result<(), Error> {
        // Then the queue itself keeps the graphs it runs.
        if self.retired.is_empty() && self.ctx.uploads_ordered() {
            return Ok(());
        }
        self.drain_ctx()
    }
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Ahead for Runner<D> {
    fn order(&mut self, on: bool) {
        self.ctx.order_uploads(on);
    }

    fn mark(&mut self) -> Result<u64, Error> {
        Ok(self.ctx.mark()?)
    }

    fn reach(&mut self, mark: u64) -> Result<(), Error> {
        let reached = self.ctx.reach(mark).map(|()| None);
        // A failed wait poisons this runner, as after launches.
        self.settle_run(false, reached.map_err(Error::from))
            .map(drop)
    }
}
