//! Intel Xe2 fused MoE router and small-width top-k.

tessera_lower::kernel_module! {
    file = "route.kernel",
    base = tessera_kernels::route,
    rule = "intel_route",
    entries = [
        "intel_route_wave",
        "intel_route_wave_bf16",
        "intel_route_wave512",
        "intel_route_wide",
        "intel_route_wide_bf16",
    ],
    names = ["intel_moe_route", "intel_topk_small"],
}
