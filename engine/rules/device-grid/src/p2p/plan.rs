//! P2P launch knobs, grid sizing, and schedule selection.

use std::time::Duration;
use tessera_lower::Knobs;

use super::fused::{FUSED_MAX_WIDTH, ONE_SHOT_MAX};
use super::topo::Topo;
use super::{CROSS, MAX_BYTES, MAX_THREADS};

tessera_registry::knob_table! {
    kernel "p2p_sum";
    threads = MAX_THREADS as usize, knob 32..=1024;
    grid, knob 1..=128, unset;
    collect_grid, knob 1..=128, unset;
    min_blocks, knob 1..=16, unset;
    crossover = CROSS[0], knob 0..=MAX_BYTES as u64;
    scatter_crossover = CROSS[1], knob 0..=MAX_BYTES as u64;
    intel_spins = INTEL_SPINS, knob 1..=usize::MAX as u64;
    one_shot_max_bytes = ONE_SHOT_MAX, knob 0..=MAX_BYTES as u64;
    resident = 1, knob 0..=1;
    resident_large_bytes = RESIDENT_LARGE_BYTES, knob 0..=RESIDENT_LARGE_MAX_BYTES as u64;
    sum_add_norm = 1, knob 0..=1;
    hc_post_sum = 1, knob 0..=1;
    fused_max_width = FUSED_MAX_WIDTH, knob 1..=MAX_BYTES as u64;
    topo, knob 0..=1, unset;
}

/// Rank-local launch knobs and group-wide schedule thresholds.
pub(crate) struct P2pKnobs {
    pub threads: u32,
    pub grid: Option<usize>,
    pub collect_grid: Option<usize>,
    pub min_blocks: Option<usize>,
    pub cross: [usize; 2],
    pub intel_spins: usize,
    pub one_shot_max: usize,
    pub resident: bool,
    pub resident_large_bytes: usize,
    pub sum_add_norm: bool,
    pub hc_post_sum: bool,
    pub fused_max_width: usize,
    /// Sum protocol the bridge topology asks for.
    pub topo: Topo,
    /// Explicit group-wide `p2p_sum.topo` override when set by the operator.
    pub topo_override: Option<Topo>,
}

/// Resolves local launch knobs by `chip`, protocol thresholds group-wide.
pub(crate) fn resolve_knobs(knobs: &Knobs, arch: &str) -> P2pKnobs {
    let scoped = crate::chip_knobs(knobs, arch);
    let local = Tune::of(&scoped);
    let group = Tune::of(knobs);
    P2pKnobs {
        threads: local.threads() as u32,
        grid: local.grid(),
        collect_grid: local.collect_grid(),
        min_blocks: local.min_blocks(),
        cross: [group.crossover(), group.scatter_crossover()],
        intel_spins: local.intel_spins(),
        one_shot_max: group.one_shot_max_bytes(),
        resident: local.resident() != 0,
        resident_large_bytes: local.resident_large_bytes(),
        // Fusion changes the wire protocol, so it stays group-wide.
        sum_add_norm: group.sum_add_norm() != 0,
        hc_post_sum: group.hc_post_sum() != 0,
        fused_max_width: group.fused_max_width(),
        // The topology picks a wire protocol, so it stays group-wide.
        topo: Topo::of(group.topo().unwrap_or(0)),
        topo_override: group.topo().map(Topo::of),
    }
}

pub(crate) fn resolved_grids(resolved: &P2pKnobs, units: u32) -> (u32, u32) {
    let units = units.max(1);
    let large_grid = resolved.grid.map_or(LARGE_GRID, |g| g as u32).min(units);
    // Small parts launch one CTA per Xe-core.
    let default_collect = if units <= COLLECT_GRID_MAX {
        units.max(LARGE_GRID)
    } else {
        (units / 2).clamp(LARGE_GRID, COLLECT_GRID_MAX)
    };
    let collect_grid = resolved
        .collect_grid
        .or(resolved.grid)
        .map_or(default_collect, |g| g as u32)
        .min(units);
    (large_grid, collect_grid)
}

pub(crate) const LARGE_GRID: u32 = 16;
const COLLECT_GRID_MAX: u32 = 64;
pub(crate) const COLLECT_GRID_BYTES: usize = 1 << 20;
/// Peer-slot bytes made resident on the first large sum.
pub(crate) const RESIDENT_LARGE_BYTES: usize = MAX_BYTES;
/// Largest `resident_large_bytes` knob value (a slot payload plus slack).
const RESIDENT_LARGE_MAX_BYTES: usize = 64 << 20;

/// Grid hint: wide sums ride `collect_grid`.
pub(crate) const fn sum_grid_hint(
    ranks: u32,
    wbytes: usize,
    collect_grid: u32,
    large_grid: u32,
) -> u32 {
    if ranks >= 3 && wbytes >= COLLECT_GRID_BYTES {
        collect_grid
    } else {
        large_grid
    }
}

/// Grid cap for a multi-CTA launch on a secondary lane.
pub(crate) const fn lane_clamp(grid: u32, units: u32, bytes: usize, cross1: usize) -> u32 {
    if bytes >= cross1 {
        return grid;
    }
    let cap = if units / 6 < 4 {
        4
    } else if units / 6 > 16 {
        16
    } else {
        units / 6
    };
    if grid < cap { grid } else { cap }
}

/// Ranks may still load when the first sum starts.
const TIMEOUT: Duration = Duration::from_secs(120);
/// Default Intel spin budget per wait.
pub(crate) const INTEL_SPINS: usize = 5_000_000;

/// Kernel timeout units: Intel counts spins, others count timer ticks.
pub(crate) fn spin_limit(intel: bool, ticks: f64, spins: u64) -> u64 {
    if intel {
        spins
    } else {
        (TIMEOUT.as_secs_f64() * ticks) as u64
    }
}

/// Schedule choice for P2P transfers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Schedule {
    /// Fan-out, butterfly, or halving-doubling by payload size.
    #[default]
    Auto,
    /// Every rank writes all peers at once.
    Fanout,
    /// One peer per round: XOR for power-of-two ranks, shift otherwise.
    Rounds,
    /// Recursive doubling for power-of-two ranks, rounds otherwise.
    Butterfly,
    /// Reduce-scatter and all-gather for three or more ranks, fan-out otherwise.
    Scatter,
}

/// Picks `(sched_code, grid_blocks)` from payload and wire bytes.
pub(crate) const fn pick(
    bytes: usize,
    scatter_bytes: usize,
    ranks: u32,
    schedule: Schedule,
    cross: [usize; 2],
) -> (u32, u32) {
    let large = bytes >= cross[0];
    let huge = scatter_bytes >= cross[1];
    let pow2 = ranks.is_power_of_two();
    let sched = match schedule {
        Schedule::Fanout => 0,
        Schedule::Rounds => {
            if ranks > 2 {
                1
            } else {
                0
            }
        }
        Schedule::Butterfly => {
            if ranks >= 4 && pow2 {
                2
            } else if ranks > 2 {
                1
            } else {
                0
            }
        }
        Schedule::Scatter => {
            if ranks >= 3 {
                3
            } else {
                0
            }
        }
        Schedule::Auto => {
            if ranks >= 3 && (huge || (!pow2 && scatter_bytes >= cross[1] / 4)) {
                3
            } else if large && ranks >= 4 && pow2 {
                2
            } else if large && ranks > 2 {
                1
            } else {
                0
            }
        }
    };
    let grid = if large { LARGE_GRID } else { 1 };
    (sched, grid)
}
