//! How a prompt piece pauses between layers while answers wait.

use crate::last_rows;
use crate::rank_wire::Setting;

/// Slices of a prompt piece, by count or by time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slicing {
    /// Slices of a long piece while its time is unknown.
    pub count: usize,
    /// Milliseconds one slice may run. Zero goes by count.
    pub ms: usize,
}

impl Default for Slicing {
    fn default() -> Self {
        Self {
            count: Self::COUNT,
            ms: 0,
        }
    }
}

impl Slicing {
    /// Slices of a long piece by default.
    pub const COUNT: usize = 7;
    /// The most slices one piece runs in.
    pub const MOST: usize = 64;

    /// Reads the `slice` switches of `spec`, and `prefill_slices`.
    pub fn read(knob: impl Fn(&str, &str) -> Option<usize>) -> Self {
        Self {
            count: knob("spec", "prefill_slices").unwrap_or(Self::COUNT),
            ms: knob("spec", "slice_ms").unwrap_or(0),
        }
    }

    /// Slices for `rows` that last ran `micros`, or zero.
    pub fn slices(&self, rows: usize, micros: u64) -> usize {
        let count = self.count.clamp(1, Self::MOST);
        let by_rows = match rows {
            384.. => count,
            128.. if count > 1 => count.div_ceil(2).max(2),
            _ => 1,
        };
        if by_rows == 1 || self.ms == 0 || micros == 0 {
            return by_rows;
        }
        let slices = micros.div_ceil(self.ms as u64 * 1000);
        slices.clamp(1, Self::MOST as u64) as usize
    }
}

/// Settings that decide where a prompt is cut and paused.
pub fn cut_settings(knob: impl Fn(&str, &str) -> Option<usize>) -> [Setting; 3] {
    let plain = |_: &str, _: &str| None;
    let (by, whole) = (Slicing::read(&knob), Slicing::read(plain));
    let setting = |name, value: usize, plain: usize| (name, value as u64, plain as u64);
    [
        setting("spec:last_rows", last_rows(&knob), last_rows(plain)),
        setting("spec:prefill_slices", by.count, whole.count),
        setting("spec:slice_ms", by.ms, whole.ms),
    ]
}
