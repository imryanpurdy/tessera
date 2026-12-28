//! Intel Xe2 kernels that join small neighbouring launches.

mod key_write;
mod kv_write;
mod rows;

#[cfg(any(test, feature = "testutil"))]
pub mod testutil;

use tessera_device::Backend;
use tessera_lower::{Lanes, Needs};

/// Backends these rules leave alone.
pub(crate) const INTEL_LACKS: &[Backend] = Backend::Intel.others();

/// Needs of a launch that counts on `lanes`.
pub(crate) fn needs(lanes: impl Into<Lanes>) -> Needs {
    Needs {
        lanes: lanes.into(),
        lacks: INTEL_LACKS,
        ..Needs::default()
    }
}
