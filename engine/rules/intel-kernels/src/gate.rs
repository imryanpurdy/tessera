//! Intel Xe2 fused dual-RMS concat and cross-pass gate.

tessera_lower::kernel_module! {
    file = "gate.kernel",
    base = tessera_kernels::gate,
    rule = "intel_gate",
    names = ["intel_rms_concat", "intel_gate_norm", "intel_gate_blend"],
    entries = ["intel_rms_concat_k", "intel_gate_norm_k", "intel_gate_blend_k"],
}
