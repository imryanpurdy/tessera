//! Intel Xe2 causal conv1d and depthwise conv2d rules.

use std::sync::OnceLock;

use tessera_attention::hand::{ConvKernels, propose_conv, propose_conv_bf16};
use tessera_device::Backend;
use tessera_graph::Order;
use tessera_linear::{DwSpec, dwconv_spec};
use tessera_lower::{
    Draft, GUESS, Kernel, Lanes, Needs, Shape, Source, T, Tree, load_key, plan_target,
};

const COMMON: &str = include_str!("common.kernel");
const KERNEL: &str = include_str!("conv.kernel");
const INTEL_LACKS: &[Backend] = Backend::Intel.others();
const DW_THREADS: usize = 256;
/// Runtime kill switch restoring the generic bf16 path.
pub(crate) const BF16_KILL: &str = "TESSERA_DISABLE_INTEL_CONV_BF16";

tessera_lower::knob_table! {
    kernel "intel_conv1d";
    // Take bf16 activations without casts.
    bf16 = 0, knob 0..=1;
    bf16 = 1, chip "0xe223";
}

/// The kernel text for bf16 activations.
pub(crate) fn bf16_text() -> &'static str {
    static TEXT: OnceLock<String> = OnceLock::new();
    TEXT.get_or_init(|| format!("#define X_BF16 1\n#define Y_BF16 1\n{COMMON}{KERNEL}"))
}

/// True when the exact `"1"` kill switch is set.
#[allow(
    clippy::disallowed_methods,
    reason = "runtime kill switch for bf16 intel_conv1d"
)]
fn killed() -> bool {
    std::env::var_os(BF16_KILL).as_deref() == Some(std::ffi::OsStr::new("1"))
}

static INTEL_CONV: ConvKernels = ConvKernels {
    name: "intel_conv_rows",
    source: |entry| Source::only(Backend::Intel, KERNEL, entry),
    lacks: INTEL_LACKS,
    guess: GUESS * 0.25,
    group_bytes: 256,
    entry: |taps, dilation| match (taps, dilation) {
        (4, 1) => Some("intel_conv_t4_d1"),
        (4, 3) => Some("intel_conv_t4_d3"),
        _ => None,
    },
    silu: true,
    bias_silu: false,
};

fn propose_intel_conv(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let rows = tree.node(at).extents.first().map_or(1, |r| r.most());
    let tune = Tune::at(&tree.knobs, plan_target(tree, rows));
    if tune.bf16() == 1 && !killed() {
        let source = |entry| Source::only(Backend::Intel, bf16_text(), entry);
        return propose_conv_bf16(&INTEL_CONV, tree, at, source);
    }
    propose_conv(&INTEL_CONV, tree, at)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "intel_dwconv",
    sizes = [self.0.batch * self.0.pixels, self.0.channels, self.0.taps],
    work = self.0.total() * self.0.taps,
    accepts = self.0.accepts(input, form),
    emits = form.name() == self.0.out_form().name(),
    needs = Needs {
        lanes: Lanes::Any,
        group_threads: DW_THREADS,
        compiler: true,
        lacks: INTEL_LACKS,
        ..Needs::default()
    },
    order = Order::PerConfig,
    source = Source::only(Backend::Intel, KERNEL, "intel_dwconv"),
    launches = self.0.launches(step, DW_THREADS),
    shape = Shape::grid((self.0.total().div_ceil(DW_THREADS), 1), DW_THREADS),
    load = self.0.load(DW_THREADS),
    load_key = load_key(self.0.key()),
    unproven,
)]
struct IntelDwConv(DwSpec);

fn propose_intel_dwconv(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (spec, reads) = dwconv_spec(tree, at)?;
    Some(vec![Draft::new(IntelDwConv(spec), reads, spec.total())])
}

tessera_device::device_rule!(INTEL_LACKS, "intel_conv1d", propose_intel_conv);
tessera_device::device_rule!(INTEL_LACKS, "intel_dwconv", propose_intel_dwconv);
