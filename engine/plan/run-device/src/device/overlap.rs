//! Overlaps independent launches inside captured Intel graphs.

use super::Runner;
use super::waves::{loads, regroup};
use std::ffi::{OsStr, OsString};
use std::ops::Range;
use tessera_gpukit::device::Device;
use tessera_gpukit::launch::Launch;
use tessera_graph::DimName;
use tessera_lower::module::Target;
use tessera_lower::{Knobs, Step};
use tessera_prefetch::Early;
use tessera_steps::hazard::Waves;

tessera_lower::knob_table! {
    kernel "intel_waves" as WaveKnobs;
    // 1 overlaps independent launches of captured graphs.
    on = 0, knob 0..=1;
    on = 1, chip "0xe223";
    // Graphs of more rows keep their order.
    max_rows = 16, knob 1..=4096;
    max_rows = 64, chip "0xe223";
    // 1 overlaps all launches of a commit, at any size.
    commits = 0, knob 0..=1;
    commits = 1, chip "0xe223";
    // Kilobytes of weights that place a step. 0 counts slots.
    loads = 0, knob 0..=4096;
    loads = 64, chip "0xe223";
}

const WAVES_KILL: &str = "TESSERA_DISABLE_INTEL_WAVES";

#[allow(
    clippy::disallowed_methods,
    reason = "runtime kill switch for overlapped launches"
)]
fn kill_switch() -> Option<OsString> {
    std::env::var_os(WAVES_KILL)
}

/// Whether `rows` on `chip` overlap launches, unless `kill` is `1`.
pub(super) fn overlaps(knobs: &Knobs, chip: &str, rows: u64, kill: Option<&OsStr>) -> bool {
    let tune = WaveKnobs::at(knobs, Target { rows, chip });
    let on = tune.on() != 0 && kill != Some(OsStr::new("1"));
    on && (1..=tune.max_rows() as u64).contains(&rows)
}

/// Whether a commit on `chip` overlaps, unless `kill` is `1`.
pub(super) fn commits(knobs: &Knobs, chip: &str, kill: Option<&OsStr>) -> bool {
    let tune = WaveKnobs::at(knobs, Target { rows: 0, chip });
    tune.on() != 0 && tune.commits() != 0 && kill != Some(OsStr::new("1"))
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    /// Rows that this plan's captures run.
    fn rows(&self) -> u64 {
        let bound = || self.base.bound.get(&DimName::Rows).copied().unwrap_or(0) as u64;
        self.base.plan.batch_rows.unwrap_or_else(bound)
    }

    /// Whether this plan's captures overlap launches.
    pub(super) fn overlap(&self) -> bool {
        let kill = kill_switch();
        let on = || overlaps(&self.knobs, &self.chip, self.rows(), kill.as_deref());
        self.pager.is_none() && on()
    }

    /// Whether `steps` only store checked state, and overlap.
    fn stores(&self, steps: &Range<usize>) -> bool {
        let after = steps.start >= self.base.plan.forward().end;
        let on = || commits(&self.knobs, &self.chip, kill_switch().as_deref());
        after && self.pager.is_none() && on()
    }

    /// Whether a capture of `steps` overlaps launches.
    pub(super) fn overlap_in(&self, steps: &Range<usize>) -> bool {
        self.overlap() || self.stores(steps)
    }

    /// Regroups `order` for an overlapped capture, marking its waves.
    pub(super) fn regroup(
        &self,
        range: &Range<usize>,
        order: &mut Vec<(usize, Option<usize>, &Step)>,
    ) -> Vec<bool> {
        if !self.ctx.has_barriers() || !self.overlap_in(range) {
            return Vec::new();
        }
        let steps: Vec<&Step> = order.iter().map(|(.., s)| *s).collect();
        // A commit's lanes only spread it over streams.
        let laned = !self.stores(range);
        // Copies and marked steps are known only here.
        let held = |k: usize| {
            let (_, at, step) = order[k];
            (laned && step.lane != 0) || at.is_none_or(|i| self.resident[i] || self.step_marked[i])
        };
        let plan = &self.base.plan;
        let weights = match WaveKnobs::at(&self.knobs, self.target()).loads() {
            least if least > 0 && laned => loads(plan, &steps, least << 10),
            _ => steps.iter().map(|s| s.bytes()).collect(),
        };
        let (waves, steps) = (Waves::new(plan, true), (&steps[..], &weights[..]));
        let (at, cuts) = regroup(&waves, steps, &held, plan.joins);
        *order = at.into_iter().map(|k| order[k]).collect();
        cuts
    }

    /// Ends the last wave of an overlapped capture.
    pub(super) fn close_waves(&self) -> Result<(), tessera_gpukit::Error> {
        let closed = self.ctx.barrier();
        self.ctx.set_concurrent(false);
        closed
    }

    /// This chip and the rows of this plan's captures.
    fn target(&self) -> Target<'_> {
        Target {
            rows: self.rows(),
            chip: &self.chip,
        }
    }

    /// Weights to read beside the waves of `steps`, if any.
    pub(super) fn early<'a>(&'a self, steps: &[&Step], cuts: &[bool]) -> Option<Early<'a>> {
        Early::new(&self.knobs, self.target(), &self.base.plan, steps, cuts)
    }

    /// Reads weights beside the waves that meet at `at`.
    pub(super) fn read_early(
        &self,
        early: &mut Option<Early<'_>>,
        waves: &mut Waves,
        steps: &[&Step],
        at: usize,
    ) -> Result<(), tessera_gpukit::Error> {
        let Some(early) = early else {
            return Ok(());
        };
        let opens = || waves.before(steps, at, false);
        early.launch(self.ctx, at, opens, |slot| self.slot_ptr(slot))
    }
}
