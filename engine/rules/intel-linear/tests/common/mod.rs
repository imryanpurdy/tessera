//! Shared Intel Xe2 lowering platform for crate tests.

use tessera_gpukit::platform::{Asked, Platform};
use tessera_lower::Limits;

pub fn b70_platform() -> Platform {
    let mut limits = Limits::assumed();
    limits.lanes = 32;
    limits.group_bytes = 128 * 1024;
    Platform::new(Asked {
        backend: "intel",
        arch: "0xe223".into(),
        name: "Intel(R) Arc(TM) Pro B70 Graphics".into(),
        driver: String::new(),
        limits,
        units: 32,
        bandwidth: 608e9,
        integrated: false,
        memory: 30 << 30,
    })
}
