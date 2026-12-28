//! The router's form with one thread a row.

use std::fmt::Write;

use crate::common::COMMON_KERNEL;
use crate::route::RouteSpec;
use crate::{Leaked, leak_cached};

/// OpenCL body of the one-thread router.
pub(crate) const ROW_KERNEL: &str = include_str!("route_row.kernel");

/// Entry name of the one-thread router.
pub(crate) const ENTRY_ROW: &str = "intel_route_row";

/// Lanes of the one thread, also the most picks.
pub(crate) const ROW_LANES: usize = 32;

/// Widest row that one thread holds in registers.
const ROW_MAX_WIDTH: usize = 512;

/// Experts of one block load.
const ROW_SET: usize = 128;

/// Whether one thread can route a row of `s`.
pub(crate) fn fits(s: &RouteSpec) -> bool {
    let shape = s.width <= ROW_MAX_WIDTH && s.width.is_multiple_of(ROW_SET) && s.k <= ROW_LANES;
    // Tags hold BF16 scores. Other keys need the shared row.
    shape && s.mid_bf16
}

/// Numbers and forms compiled into one text.
type RowKey = ([usize; 3], u32, [bool; 4]);

/// OpenCL source text of the one-thread router for `s`.
pub(crate) fn row_text(s: &RouteSpec) -> &'static str {
    static CACHE: Leaked<RowKey, str> = Leaked::new();
    let numbers = [s.width, s.k, s.first];
    let forms = [s.in_bf16, s.bias_bf16, s.out_bf16, s.unit_bf16];
    let scale = s.route_scale.to_bits();
    leak_cached(&CACHE, (numbers, scale, forms), || {
        let mut defs = String::new();
        for (name, value) in ["WIDTH", "K", "FIRST"].iter().zip(numbers) {
            let _ = writeln!(defs, "#define RR_{name} {value}u");
        }
        let _ = writeln!(defs, "#define RR_SCALE as_float({scale:#x}u)");
        for (name, on) in ["IN", "BIAS", "OUT", "UNIT"].iter().zip(forms) {
            if on {
                let _ = writeln!(defs, "#define RR_{name}_BF16 1");
            }
        }
        format!("{defs}{COMMON_KERNEL}{ROW_KERNEL}")
    })
}
