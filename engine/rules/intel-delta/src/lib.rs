//! Intel Xe2 multi-Householder gated delta product lowering rules.

pub(crate) mod common;
mod conv_tri;
mod gdp_gates;
mod hh_decode;
mod hh_four;
mod norm_gate;

#[cfg(any(test, feature = "testutil"))]
pub mod testutil;

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Mutex, OnceLock};

use tessera_device::Backend;
use tessera_lower::{Lanes, Needs, Source};

/// Backends outside Intel Xe2 excluded by this crate.
pub(crate) const INTEL_LACKS: &[Backend] = Backend::Intel.others();

/// Thread-safe static cache for leaked kernel source strings.
pub(crate) type Leaked<K, V> = OnceLock<Mutex<HashMap<K, &'static V>>>;

/// Fetches or initializes one leaked static entry by key.
pub(crate) fn leak_cached<K: Hash + Eq, V: ?Sized, W: Into<Box<V>>>(
    cache: &'static Leaked<K, V>,
    key: K,
    init: impl FnOnce() -> W,
) -> &'static V {
    let store = cache.get_or_init(Default::default);
    let mut map = store.lock().unwrap_or_else(|poison| poison.into_inner());
    map.entry(key).or_insert_with(|| Box::leak(init().into()))
}

/// Hardware requirements for an Intel Xe2 delta OpenCL launch.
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

/// Packages an Intel OpenCL source string and entry name.
pub(crate) fn intel((text, entry): (&'static str, &'static str)) -> Source {
    Source::only(Backend::Intel, text, entry)
}
