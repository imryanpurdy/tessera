//! Intel Xe2 EXLR8 trellis decode rules.

mod decode;
mod moe_decode;
#[cfg(test)]
mod plan_test;

use tessera_device::Backend;
use tessera_mem::trellis::parse_form_half;

/// One tile block spans 128 channels.
pub(crate) const BLOCK: usize = 128;
/// One group runs 128 work-items.
pub(crate) const THREADS: usize = 128;
/// One dense decode instance handles eight rows.
pub(crate) const MAX_ROWS: usize = 8;
/// Backends owned by other crates.
pub(crate) const INTEL_LACKS: &[Backend] = Backend::Intel.others();

const COMMON: &str = include_str!("trellis.kernel");
const DECODE: &str = include_str!("decode.kernel");
const MOE: &str = concat!(include_str!("trellis.kernel"), include_str!("moe.kernel"));

/// Decode entry names of the MoE kernels.
pub(crate) const FC1_ENTRY: &str = "intel_trellis_fc1";
pub(crate) const DOWN_ENTRY: &str = "intel_trellis_down";

/// Codebook and half-width bits of an EXLR8 form.
pub(crate) fn parse_book(form: &str) -> Option<(u32, u32)> {
    parse_form_half(form)
}

/// A dense source variant covers one to eight rows.
pub(crate) fn rows_for(m: usize) -> usize {
    m.next_power_of_two()
}

/// Specialized fc1 source for one gate and up book set.
pub(crate) fn fc1_meta(gk2: u32, gbook: u32, uk2: u32, ubook: u32) -> &'static str {
    static CACHE: std::sync::OnceLock<Fc1Cache> = std::sync::OnceLock::new();
    let map = CACHE.get_or_init(Default::default);
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    guard.entry((gk2, gbook, uk2, ubook)).or_insert_with(|| {
        let text = format!(
            "#define TRELLIS_FC1 1
#define TRELLIS_GK2 {gk2}u
#define TRELLIS_GBOOK {gbook}u
             #define TRELLIS_UK2 {uk2}u
#define TRELLIS_UBOOK {ubook}u
{MOE}"
        );
        Box::leak(text.into_boxed_str())
    })
}

/// Specialized down source for one down book set.
pub(crate) fn down_meta(dk2: u32, dbook: u32) -> &'static str {
    static CACHE: std::sync::OnceLock<DownCache> = std::sync::OnceLock::new();
    let map = CACHE.get_or_init(Default::default);
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    guard.entry((dk2, dbook)).or_insert_with(|| {
        let text = format!(
            "#define TRELLIS_DOWN 1
#define TRELLIS_DK2 {dk2}u
#define TRELLIS_DBOOK {dbook}u
{MOE}"
        );
        Box::leak(text.into_boxed_str())
    })
}

type Cache =
    std::sync::Mutex<std::collections::HashMap<(u32, u32, usize), (&'static str, &'static str)>>;

type Fc1Cache = std::sync::Mutex<std::collections::HashMap<(u32, u32, u32, u32), &'static str>>;

type DownCache = std::sync::Mutex<std::collections::HashMap<(u32, u32), &'static str>>;

/// Specialized dense source text and entry for one codebook.
pub(crate) fn dense_meta(k2: u32, book: u32, rows: usize) -> (&'static str, &'static str) {
    static CACHE: std::sync::OnceLock<Cache> = std::sync::OnceLock::new();
    let map = CACHE.get_or_init(Default::default);
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    *guard.entry((k2, book, rows)).or_insert_with(|| {
        let entry = format!("intel_trellis_k{k2}_b{book}_r{rows}");
        let text = format!(
            "#define TRELLIS_K2 {k2}u\n#define TRELLIS_BOOK {book}u\n\
             #define TRELLIS_ROWS {rows}u\n#define INTEL_TRELLIS_ENTRY {entry}\n{COMMON}{DECODE}"
        );
        let text: &'static str = Box::leak(text.into_boxed_str());
        let entry: &'static str = Box::leak(entry.into_boxed_str());
        (text, entry)
    })
}
