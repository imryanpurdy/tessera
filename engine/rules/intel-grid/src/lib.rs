//! OpenCL C of sums and exchanges between Intel cards.

const INTEL: &str = include_str!("intel.kernel");
const OPS_U4: &str = include_str!("ops_u4.kernel");
const ONESHOT: &str = include_str!("oneshot.kernel");
const NORM: &str = include_str!("norm.kernel");
const NEXT: &str = include_str!("next.kernel");
const ONCE: &str = include_str!("once.kernel");
/// Sums that run the wide residual too, behind `source`.
pub const WIDE: &str = include_str!("wide.kernel");

/// Every kernel around the shared `ops` and exchange texts.
pub fn source(ops: &str, [scatter, collect, gather]: [&str; 3]) -> String {
    let head = format!("{INTEL}\n{OPS_U4}\n{ops}\n{ONESHOT}");
    format!("{head}\n{scatter}\n{collect}\n{gather}\n{NORM}")
}

/// Exchanges in one round, with or without `next` acks.
pub fn once_source(ops: &str, next: bool) -> String {
    let next = if next { NEXT } else { "" };
    format!("{INTEL}\n{OPS_U4}\n{ops}\n{ONESHOT}\n{next}{ONCE}")
}
