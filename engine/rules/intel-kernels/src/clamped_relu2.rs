//! Standalone clamped squared-ReLU activation rule for Intel Xe2.

use tessera_device::form_bf16;
use tessera_graph::Order;
use tessera_lower::{
    Draft, GUESS, Kernel, Launch, Load, Ops, Read, Shape, Source, Step, T, Tree, load_key,
    plan_target,
};

use crate::common::{COMMON_KERNEL, io_defs, kernels_allowed, match_clamped_relu2};
use crate::{INTEL_LACKS, Leaked, group_needs, intel, leak_cached};

/// Work-group thread count for `intel_clamped_relu2`.
pub(crate) const CR2_THREADS: usize = 256;

/// Maximum X work-group count per 2D launch.
const CR2_MAX_GX: usize = 65_535;

/// OpenCL entry name for standalone clamped squared ReLU.
pub(crate) const CR2_ENTRY: &str = "intel_clamped_relu2";

/// OpenCL source body for standalone clamped squared ReLU.
pub(crate) const CR2_KERNEL: &str = include_str!("clamped_relu2.kernel");

tessera_lower::knob_table! {
    kernel "intel_clamped_relu2" as Cr2Tune;
    on = 0, knob 0..=1;
    on = 1, chip "0xe223";
}

/// Builds cached OpenCL source for one pair of I/O forms.
pub(crate) fn cr2_source(x_bf16: bool, y_bf16: bool) -> &'static str {
    static CACHE: Leaked<(bool, bool), str> = Leaked::new();
    leak_cached(&CACHE, (x_bf16, y_bf16), || {
        let head = io_defs(x_bf16, y_bf16);
        format!("{head}{COMMON_KERNEL}\n{CR2_KERNEL}")
    })
}

fn cr2_src(k: &ClampedRelu2) -> Source {
    intel((cr2_source(k.x_bf16, k.y_bf16), CR2_ENTRY))
}

/// Standalone vectorized clamped squared-ReLU kernel for Intel Xe2.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = CR2_ENTRY,
    sizes = [self.len],
    work = self.len * 4,
    guess = GUESS * 0.1,
    accepts = input == 0 && form_bf16(form) == Some(self.x_bf16),
    emits = form_bf16(form) == Some(self.y_bf16),
    needs = group_needs(0, CR2_THREADS),
    order = Order::Any,
    source = cr2_src(self),
    launches = cr2_launches,
    shape = cr2_shape(self),
    load = cr2_load,
    load_key = load_key((self.len, self.x_bf16, self.y_bf16)),
)]
struct ClampedRelu2 {
    len: usize,
    cap_bits: u32,
    x_bf16: bool,
    y_bf16: bool,
}

fn cr2_shape(k: &ClampedRelu2) -> Shape {
    let groups = k.len.div_ceil(4).div_ceil(CR2_THREADS);
    if groups <= CR2_MAX_GX {
        Shape::grid((groups, 1), CR2_THREADS)
    } else {
        Shape::grid((CR2_MAX_GX, groups.div_ceil(CR2_MAX_GX)), CR2_THREADS)
    }
}

fn cr2_launches(k: &ClampedRelu2, step: &Step) -> Vec<Launch> {
    let counts = [k.len, k.cap_bits as usize];
    vec![Launch::plain(step, &counts, cr2_shape(k))]
}

fn cr2_load(k: &ClampedRelu2, _: usize) -> Option<Load> {
    let quads = k.len.div_ceil(4);
    let xb = if k.x_bf16 { 2.0 } else { 4.0 };
    let yb = if k.y_bf16 { 2.0 } else { 4.0 };
    Some(Load {
        threads: quads,
        group: CR2_THREADS,
        trips: 1.0,
        trip: Ops {
            float: 4.0,
            special: 1.0,
            ..Ops::default()
        },
        reads: vec![xb * k.len as f64],
        written: yb * k.len as f64,
        flight: 4.0 * xb,
        ..Load::default()
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (inp, x_bf16, cap_bits) = match_clamped_relu2(tree, at)?;
    let y_bf16 = form_bf16(tree.node(at).form)?;
    let len = tree.elements(at);
    if len == 0 || tree.elements(inp) != len {
        return None;
    }
    u32::try_from(len).ok()?;
    let rows = tree.node(at).shape.first().copied().unwrap_or(1).max(1);
    let tune = Cr2Tune::at(&tree.knobs, plan_target(tree, rows));
    if tune.on() != 1 || !kernels_allowed() {
        return None;
    }
    let kernel = ClampedRelu2 {
        len,
        cap_bits,
        x_bf16,
        y_bf16,
    };
    Some(vec![Draft::new(kernel, [Read::Node(inp)], len)])
}

tessera_device::device_rule!(INTEL_LACKS, "intel_clamped_relu2", propose);
