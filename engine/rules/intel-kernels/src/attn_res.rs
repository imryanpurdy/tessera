//! Intel Xe2 fused depth attention residual.

tessera_lower::kernel_module! {
    file = "attn_res.kernel",
    base = tessera_kernels::attn_res,
    rule = "intel_attn_res",
    names = ["intel_attn_res", "intel_attn_res_n3"],
    entries = ["intel_attn_res_n1", "intel_attn_res_n3"],
    query_bytes = 128,
}
