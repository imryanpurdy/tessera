//! Schedule choice for P2P transfers.

use super::{LARGE_GRID, P2pKnobs};
use std::time::Duration;

const COLLECT_GRID_MAX: u32 = 64;
pub(crate) const COLLECT_GRID_BYTES: usize = 1 << 20;
/// Ranks may still load when the first sum starts.
const TIMEOUT: Duration = Duration::from_secs(120);
/// Default Intel spin budget per wait.
pub(crate) const INTEL_SPINS: usize = 5_000_000;
/// Hardware threads of one Xe2 core.
const CORE_THREADS: u32 = 64;
/// Lanes one hardware thread runs.
const THREAD_LANES: u32 = 16;

/// Most groups of `lanes` that half a card runs together.
pub(crate) fn most_groups(cores: u32, lanes: u32) -> u32 {
    let threads = lanes.div_ceil(THREAD_LANES).max(1);
    cores * (CORE_THREADS / threads) / 2
}

/// Groups for large payloads, then for collected ones.
pub(crate) fn resolved_grids(resolved: &P2pKnobs, units: u32) -> (u32, u32) {
    let units = units.max(1);
    let large_grid = resolved.grid.map_or(LARGE_GRID, |g| g as u32).min(units);
    let collect_grid = resolved
        .collect_grid
        .or(resolved.grid)
        .map_or((units / 2).clamp(LARGE_GRID, COLLECT_GRID_MAX), |g| {
            g as u32
        })
        .min(units);
    (large_grid, collect_grid)
}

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
