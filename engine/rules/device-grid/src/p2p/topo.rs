//! Pair-tree schedule for bridged four-rank groups.

use tessera_mem::DType;

use super::SCHED_PAIR;

/// Ranks the pair tree serves.
pub(crate) const PAIR_RANKS: u32 = 4;
/// Knob value selecting the pair tree.
const TOPO_PAIR: usize = 1;
/// Path bits in the sum `sched` word.
const SCHED_MASK: u32 = 7;
/// Path code of the one-shot push.
const ONE_SHOT: u32 = 4;
/// Smallest auto-selected pair-tree payload, bypassed by overrides.
pub(crate) const PAIR_MIN_BYTES: usize = 64 << 10;

/// Group topology the sum protocol follows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Topo {
    /// Fan-out one-shot push, as on any other topology.
    #[default]
    Flat,
    /// Bridged pair tree: pairs reduce locally, leaders swap.
    Pair,
}

impl Topo {
    /// Reads the `topo` knob: `0` flat, `1` pair.
    pub(crate) fn of(value: usize) -> Self {
        if value == TOPO_PAIR {
            Self::Pair
        } else {
            Self::Flat
        }
    }
}

/// Whether the pair tree carries this wire form.
pub(crate) fn pair_wire(wire: DType) -> bool {
    matches!(wire, DType::F32 | DType::Bf16)
}

/// Whether the pair tree can serve this launch.
pub(crate) fn pair_ok(
    topo: Topo,
    ranks: u32,
    wire: DType,
    wbytes: usize,
    sched: u32,
    grid: u32,
    forced: bool,
) -> bool {
    // Four bridged ranks, one CTA, one-shot, past the gate.
    topo == Topo::Pair
        && ranks == PAIR_RANKS
        && grid == 1
        && (forced || wbytes >= PAIR_MIN_BYTES)
        && sched & SCHED_MASK == ONE_SHOT
        && pair_wire(wire)
}

/// The `sched` word with the pair bit.
pub(crate) fn pair_sched(
    topo: Topo,
    ranks: u32,
    wire: DType,
    wbytes: usize,
    sched: u32,
    grid: u32,
    forced: bool,
) -> u32 {
    if pair_ok(topo, ranks, wire, wbytes, sched, grid, forced) {
        sched | SCHED_PAIR
    } else {
        sched
    }
}
