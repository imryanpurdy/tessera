//! Intel Xe2 SIMD16 causal conv1d rule with fused epilogues.

use tessera_attention::hand::{ConvKernels, propose_conv};
use tessera_lower::{Backend, Draft, GUESS, Source, T, Tree};

const COMMON: &str = include_str!("common.kernel");
const KERNEL: &str = include_str!("conv.kernel");
const INTEL_LACKS: &[Backend] = Backend::Intel.others();

/// Entry text with the activation width flags.
fn conv_source(entry: &'static str, bf16: bool) -> Source {
    // Cache one source per entry and activation width.
    type Cache = std::sync::Mutex<std::collections::HashMap<(&'static str, bool), &'static str>>;
    static CACHE: std::sync::OnceLock<Cache> = std::sync::OnceLock::new();
    let map = CACHE.get_or_init(Default::default);
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    let text = *guard.entry((entry, bf16)).or_insert_with(|| {
        let mut prefix = String::new();
        if bf16 {
            prefix.push_str("#define X_BF16 1\n#define Y_BF16 1\n");
        }
        Box::leak(format!("{prefix}{COMMON}{KERNEL}").into_boxed_str())
    });
    Source::only(Backend::Intel, text, entry)
}

static INTEL_CONV: ConvKernels = ConvKernels {
    name: "intel_conv_rows",
    source: conv_source,
    lacks: INTEL_LACKS,
    guess: GUESS * 0.25,
    group_bytes: 256,
    entry: |taps, dilation| match (taps, dilation) {
        (4, 1) => Some("intel_conv_t4_d1"),
        (4, 3) => Some("intel_conv_t4_d3"),
        _ => None,
    },
    silu: true,
    bf16_io: true,
};

fn propose_intel_conv(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_conv(&INTEL_CONV, tree, at)
}

tessera_device::device_rule!(INTEL_LACKS, "intel_conv1d", propose_intel_conv);
