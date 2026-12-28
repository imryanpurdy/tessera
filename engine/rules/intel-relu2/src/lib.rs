//! Intel Xe2 MXFP4 MoE and ReLU^2 lowering rules.

pub(crate) mod common;
mod decode;
mod down_mix;
mod flight;
pub(crate) mod group;
mod lanes;
pub(crate) mod live;
mod pf_mix;
mod prefill;
mod prefill_tile;
mod site;

#[cfg(any(test, feature = "testutil"))]
pub mod testutil;

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Mutex, OnceLock};

use tessera_device::Backend;
use tessera_lower::{Lanes, Needs, Source};

/// Backends owned by other rule crates.
pub(crate) const INTEL_LACKS: &[Backend] = Backend::Intel.others();

/// Lowering tie-break guess beating generic scalar picked rules.
pub(crate) const GUESS: f64 = 1.0e-12;

/// Static cache of leaked strings keyed by config.
pub(crate) type Leaked<K, V> = OnceLock<Mutex<HashMap<K, &'static V>>>;

/// Looks up or inserts one leaked value by key.
pub(crate) fn leak_cached<K: Hash + Eq, V: ?Sized, W: Into<Box<V>>>(
    cache: &'static Leaked<K, V>,
    key: K,
    make: impl FnOnce() -> W,
) -> &'static V {
    let map = cache.get_or_init(Default::default);
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    guard.entry(key).or_insert_with(|| Box::leak(make().into()))
}

/// Hardware requirements for one Intel Xe2 OpenCL kernel.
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

/// Wraps one Intel OpenCL source text and entry name.
pub(crate) fn intel((text, entry): (&'static str, &'static str)) -> Source {
    Source::only(Backend::Intel, text, entry)
}
