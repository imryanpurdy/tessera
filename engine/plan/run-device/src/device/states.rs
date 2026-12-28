//! Room for recurrent states that queued copies store.

use super::Runner;
use tessera_gpukit::device::Device;
use tessera_lower::module::Target;

const XE2_ARCH: &str = "0xe223";

tessera_lower::knob_table! {
    kernel "state_snaps" as SnapKnobs;
    // MiB of pinned memory for states stored without a wait.
    pinned_mib = 0, knob 0..=65_536;
    pinned_mib = 2048, chip "0xe223";
    // Batch recurrent state D2D copies on 0xe223.
    batch_d2d = 0, knob 0..=1;
    batch_d2d = 1, chip "0xe223";
}

impl<D: Device> Runner<D> {
    /// Updates state snapshot room and 0xe223 D2D batching.
    pub(super) fn sync_state_knobs(&mut self) {
        let chip = self.chip.as_str();
        let tune = SnapKnobs::at(&self.knobs, Target { rows: 0, chip });
        self.snaps.pinned = tune.pinned_mib() << 20;
        self.snaps.batch_d2d = chip == XE2_ARCH && tune.batch_d2d() != 0;
    }
}
