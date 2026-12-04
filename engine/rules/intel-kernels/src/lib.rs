//! Intel Xe2 OpenCL C router, gate, and residual rules.

mod argmax;
mod attn_res;
mod gate;
mod lmhead;
mod route;

use tessera_lower::module::Module;

/// Flattened text of each kernel file.
pub fn kernel_text(m: &'static Module) -> &'static str {
    match m.file {
        "argmax.kernel" => concat!(include_str!("peaks.kernel"), include_str!("argmax.kernel")),
        "attn_res.kernel" => concat!(
            include_str!("peaks.kernel"),
            include_str!("attn_res.kernel")
        ),
        "gate.kernel" => concat!(include_str!("peaks.kernel"), include_str!("gate.kernel")),
        "lmhead.kernel" => concat!(include_str!("peaks.kernel"), include_str!("lmhead.kernel")),
        "route.kernel" => concat!(include_str!("peaks.kernel"), include_str!("route.kernel")),
        other => panic!("unknown kernel text {other}"),
    }
}
