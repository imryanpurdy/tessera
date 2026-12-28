//! Intel Xe2 wide-residual, routing, and activation lowering rules.

mod clamped_relu2;
mod common;
mod norm_slice;
mod route;
mod route_row;
mod wide_residual;
mod wide_row;

pub use common::match_clamped_relu2;

#[cfg(any(test, feature = "testutil"))]
pub mod testutil;

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Mutex, OnceLock};

use tessera_device::Backend;
use tessera_lower::{Lanes, Needs, Source};

/// Non-Intel backends excluded by rules in this crate.
pub(crate) const INTEL_LACKS: &[Backend] = Backend::Intel.others();

/// Static cache storing leaked strings by configuration key.
pub(crate) type Leaked<K, V> = OnceLock<Mutex<HashMap<K, &'static V>>>;

/// Returns a cached leaked value for `key`, creating once.
pub(crate) fn leak_cached<K: Hash + Eq, V: ?Sized, W: Into<Box<V>>>(
    cache: &'static Leaked<K, V>,
    key: K,
    build: impl FnOnce() -> W,
) -> &'static V {
    let table = cache.get_or_init(Default::default);
    let mut lock = table.lock().unwrap_or_else(|err| err.into_inner());
    lock.entry(key).or_insert_with(|| Box::leak(build().into()))
}

/// Hardware requirements for an Intel Xe2 OpenCL kernel launch.
pub(crate) fn group_needs(group_bytes: usize, group_threads: usize) -> Needs {
    Needs {
        lanes: Lanes::Any,
        group_bytes,
        group_threads,
        compiler: true,
        lacks: INTEL_LACKS,
        ..Needs::default()
    }
}

/// Constructs an Intel-only OpenCL source from text and entry.
pub(crate) fn intel((text, entry): (&'static str, &'static str)) -> Source {
    Source::only(Backend::Intel, text, entry)
}
