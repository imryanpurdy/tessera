//! Intel Xe2 subgroup argmax for f32 and bf16 logits.

use tessera_kernels::argmax::Entry;
use tessera_lower::GUESS;

tessera_lower::kernel_module! {
    file = "argmax.kernel",
    base = tessera_kernels::argmax,
    rule = "intel_argmax",
    row = Entry::new("intel_argmax_row", "intel_argmax_row"),
    part = Entry::new("intel_argmax_part", "intel_argmax_part"),
    fin = Entry::new("intel_argmax_fin", "intel_argmax_fin"),
    groups = 80,
    bf16 = true,
    guess = GUESS * 0.25,
}
