//! Intel Xe2 fused BF16 lm_head, softcap, and argmax.

tessera_lower::kernel_module! {
    file = "lmhead.kernel",
    base = tessera_kernels::lmhead,
    rule = "intel_lmhead_argmax",
    names = ["intel_lmhead_part", "intel_lmhead_fin"],
    entries = ["intel_lmhead_part", "intel_lmhead_fin"],
}
