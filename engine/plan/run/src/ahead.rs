//! Launches that let the host go on before they end.

use crate::slice::layer_cuts;
use crate::{Error, Run};
use tessera_lower::Plan;

/// Lets the host go on while the device still works.
pub trait Ahead {
    /// Lets writes take turns behind queued work.
    fn order(&mut self, on: bool);

    /// Marks this point of the queued work.
    fn mark(&mut self) -> Result<u64, Error>;

    /// Waits for the work before `mark`, not behind it.
    fn reach(&mut self, mark: u64) -> Result<(), Error>;
}

/// The host has run whatever it was asked.
impl Ahead for crate::cpu::Runner {
    fn order(&mut self, _: bool) {}

    fn mark(&mut self) -> Result<u64, Error> {
        self.marks += 1;
        Ok(self.marks)
    }

    fn reach(&mut self, _: u64) -> Result<(), Error> {
        Ok(())
    }
}

/// The layer border that leaves about one of `parts`.
pub(crate) fn border(plan: &Plan, parts: usize) -> Option<usize> {
    let forward = plan.forward();
    let steps = &plan.steps[forward.clone()];
    let whole: u64 = steps.iter().map(|s| s.bytes() as u64).sum();
    let want = whole - whole / (parts.max(1) as u64);
    let (mut before, mut best) = (0u64, None);
    for (at, (step, cut)) in steps.iter().zip(layer_cuts(steps)).enumerate() {
        let off = before.abs_diff(want);
        if cut && best.is_none_or(|(least, _)| off < least) {
            best = Some((off, forward.start + at));
        }
        before += step.bytes() as u64;
    }
    best.map(|(_, at)| at)
}

fn mark(runner: &mut dyn Run) -> Result<u64, Error> {
    runner.ahead().map_or(Ok(0), |a| a.mark())
}

/// Runs the forward steps. True while the last of `parts` runs.
pub fn run_ahead(runner: &mut dyn Run, parts: usize) -> Result<bool, Error> {
    let forward = runner.plan().forward();
    let timed = runner.base().profile.is_some();
    let on = parts > 1 && !timed && runner.ahead().is_some();
    let Some(cut) = on.then(|| border(runner.plan(), parts)).flatten() else {
        return runner.submit(forward).map(|()| false);
    };
    runner.queue(forward.start..cut)?;
    let most = mark(runner)?;
    runner.queue(cut..forward.end)?;
    mark(runner)?;
    runner.ahead().map_or(Ok(()), |a| a.reach(most))?;
    Ok(true)
}
