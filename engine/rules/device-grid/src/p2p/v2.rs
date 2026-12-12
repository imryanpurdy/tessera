//! Intel Xe2 V2 P2P fast-path dispatch and kill switch (`TESSERA_DISABLE_INTEL_P2P_V2`).

use tessera_gpukit::device::Device;
use tessera_mem::DType;

use super::{MAX_FLOATS, SCHED_PAIR};

/// Environment kill switch disabling Intel P2P V2 kernels.
pub(crate) const DISABLE_V2_ENV: &str = "TESSERA_DISABLE_INTEL_P2P_V2";

/// Environment kill switch disabling the V2 bridged pair-tree fast path.
pub(crate) const DISABLE_PAIR_V2_ENV: &str = "TESSERA_DISABLE_P2P_PAIR_V2";

pub(crate) const ONESHOT_V2_ENTRY: &str = "tessera_p2p_oneshot_v2";
pub(crate) const ONESHOT_V2_BF16_ENTRY: &str = "tessera_p2p_oneshot_v2_bf16";
pub(crate) const ONESHOT_PAIR_V2_ENTRY: &str = "tessera_p2p_oneshot_pair_v2";
pub(crate) const ONESHOT_PAIR_V2_BF16_ENTRY: &str = "tessera_p2p_oneshot_pair_v2_bf16";
pub(crate) const RS_V2_ENTRY: &str = "tessera_p2p_rs_v2";
pub(crate) const RS_V2_BF16_ENTRY: &str = "tessera_p2p_rs_v2_bf16";
pub(crate) const GR_V2_ENTRY: &str = "tessera_p2p_gr_v2";
pub(crate) const GR_V2_BF16_ENTRY: &str = "tessera_p2p_gr_v2_bf16";

/// Whether Intel P2P V2 is enabled for an env value.
pub(crate) fn intel_v2_enabled_from(raw: Option<&str>) -> bool {
    let Some(v) = raw else {
        return true;
    };
    !matches!(
        v.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// Reads `TESSERA_DISABLE_INTEL_P2P_V2` at P2P context startup.
#[allow(
    clippy::disallowed_methods,
    reason = "runtime kill switch for Intel P2P V2 paired A/B attribution"
)]
pub(crate) fn intel_v2_enabled() -> bool {
    intel_v2_enabled_from(std::env::var(DISABLE_V2_ENV).ok().as_deref())
}

/// Whether the V2 pair-tree kill switch allows it.
pub(crate) fn pair_v2_enabled_from(raw: Option<&str>) -> bool {
    intel_v2_enabled_from(raw)
}

/// Reads `TESSERA_DISABLE_P2P_PAIR_V2` at P2P context startup.
#[allow(
    clippy::disallowed_methods,
    reason = "runtime kill switch for the V2 pair-tree paired A/B attribution"
)]
pub(crate) fn pair_v2_enabled() -> bool {
    pair_v2_enabled_from(std::env::var(DISABLE_PAIR_V2_ENV).ok().as_deref())
}

/// Compiled Intel P2P V2 kernels, absent when unavailable.
pub(crate) struct V2Kernels<D: Device> {
    pub(crate) oneshot: Option<D::Kernel>,
    pub(crate) oneshot_bf16: Option<D::Kernel>,
    pub(crate) oneshot_pair: Option<D::Kernel>,
    pub(crate) oneshot_pair_bf16: Option<D::Kernel>,
    pub(crate) rs: Option<D::Kernel>,
    pub(crate) rs_bf16: Option<D::Kernel>,
    pub(crate) gr: Option<D::Kernel>,
    pub(crate) gr_bf16: Option<D::Kernel>,
}

impl<D: Device> V2Kernels<D> {
    /// Returns all-`None` for non-Intel backends or when disabled.
    pub(crate) fn none() -> Self {
        Self {
            oneshot: None,
            oneshot_bf16: None,
            oneshot_pair: None,
            oneshot_pair_bf16: None,
            rs: None,
            rs_bf16: None,
            gr: None,
            gr_bf16: None,
        }
    }

    /// Best-effort compile of all six Intel V2 SIMD32 kernels.
    pub(crate) fn compile<E: std::fmt::Display>(
        rank: u32,
        mut compile: impl FnMut(&'static str) -> Result<D::Kernel, E>,
    ) -> Self {
        let mut best = |entry: &'static str| match compile(entry) {
            Ok(k) => Some(k),
            Err(e) => {
                eprintln!("rank {rank}: p2p v2 kernel {entry} unavailable: {e}");
                None
            }
        };
        Self {
            oneshot: best(ONESHOT_V2_ENTRY),
            oneshot_bf16: best(ONESHOT_V2_BF16_ENTRY),
            oneshot_pair: best(ONESHOT_PAIR_V2_ENTRY),
            oneshot_pair_bf16: best(ONESHOT_PAIR_V2_BF16_ENTRY),
            rs: best(RS_V2_ENTRY),
            rs_bf16: best(RS_V2_BF16_ENTRY),
            gr: best(GR_V2_ENTRY),
            gr_bf16: best(GR_V2_BF16_ENTRY),
        }
    }

    pub(crate) fn oneshot_for(&self, wire: DType) -> Option<&D::Kernel> {
        match wire {
            DType::Bf16 => self.oneshot_bf16.as_ref(),
            DType::F32 => self.oneshot.as_ref(),
            _ => None,
        }
    }

    /// The bridged pair-tree one-shot kernel compiled for `wire`, when present.
    pub(crate) fn oneshot_pair_for(&self, wire: DType) -> Option<&D::Kernel> {
        match wire {
            DType::Bf16 => self.oneshot_pair_bf16.as_ref(),
            DType::F32 => self.oneshot_pair.as_ref(),
            _ => None,
        }
    }

    pub(crate) fn rs_for(&self, wire: DType) -> Option<&D::Kernel> {
        match wire {
            DType::Bf16 => self.rs_bf16.as_ref(),
            DType::F32 => self.rs.as_ref(),
            _ => None,
        }
    }

    pub(crate) fn gr_for(&self, wire: DType) -> Option<&D::Kernel> {
        match wire {
            DType::Bf16 => self.gr_bf16.as_ref(),
            DType::F32 => self.gr.as_ref(),
            _ => None,
        }
    }
}

/// Element capacity of one peer slot for `wire`.
pub(crate) const fn slot_elems(wire: DType) -> usize {
    match wire {
        DType::Bf16 | DType::F16 => MAX_FLOATS * 2,
        _ => MAX_FLOATS,
    }
}

/// Whether two `[base, base + bytes)` device-pointer intervals overlap.
pub(crate) fn ranges_overlap(a: u64, a_bytes: u64, b: u64, b_bytes: u64) -> bool {
    if a_bytes == 0 || b_bytes == 0 {
        return false;
    }
    let a_end = a.saturating_add(a_bytes);
    let b_end = b.saturating_add(b_bytes);
    a < b_end && b < a_end
}

/// Whether a 4-rank one-shot sum uses the V2 kernel.
pub(crate) fn use_oneshot_v2(
    enabled: bool,
    ranks: u32,
    wire: DType,
    sched: u32,
    grid: u32,
    elems: usize,
) -> bool {
    enabled
        && ranks == 4
        && grid == 1
        && (sched & 7) == 4
        && (sched & SCHED_PAIR) == 0
        && matches!(wire, DType::Bf16 | DType::F32)
        && elems <= slot_elems(wire)
}

/// Whether a 4-rank pair-tree sum uses the V2 pair kernel.
pub(crate) fn use_oneshot_v2_pair(
    enabled: bool,
    ranks: u32,
    wire: DType,
    sched: u32,
    grid: u32,
    elems: usize,
) -> bool {
    enabled
        && ranks == 4
        && grid == 1
        && (sched & 7) == 4
        && (sched & SCHED_PAIR) != 0
        && matches!(wire, DType::Bf16 | DType::F32)
        && elems <= slot_elems(wire)
        && elems <= MAX_FLOATS
}

/// Whether an even 4-rank `reduce_scatter` uses the V2 kernel.
pub(crate) fn use_rs_v2(
    enabled: bool,
    ranks: u32,
    wire: DType,
    even: bool,
    src: (u64, u64),
    dst: (u64, u64),
) -> bool {
    enabled
        && ranks == 4
        && even
        && matches!(wire, DType::Bf16 | DType::F32)
        && !ranges_overlap(src.0, src.1, dst.0, dst.1)
}

/// Whether an even 4-rank `gather_rows` uses the V2 kernel.
pub(crate) fn use_gr_v2(
    enabled: bool,
    ranks: u32,
    wire: DType,
    even: bool,
    src: (u64, u64),
    dst: (u64, u64),
) -> bool {
    enabled
        && ranks == 4
        && even
        && matches!(wire, DType::Bf16 | DType::F32)
        && !ranges_overlap(src.0, src.1, dst.0, dst.1)
}
