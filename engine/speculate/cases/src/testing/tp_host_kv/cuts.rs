//! A test runner that cuts rows on the host.

use super::super::sampling::cut::device_cut;
use super::{SharedState, SpyRun};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tessera_engine::Engine;
use tessera_engine::testing::wrap_runner;
use tessera_run::{Best, CutRow, Error as RunError, RowCut};

/// How a test runner answers row cuts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::testing) enum HostCut {
    /// It has none, as other backends.
    Off,
    /// As the kernel does.
    On,
    /// It reads whole, as where the kernel cannot open.
    Fails,
    /// Names each logit's neighbour, for controls.
    Wrong,
}

/// Rows cut, rows read whole, and `width_bit`s of all cuts.
pub(in crate::testing) type RowCounts = Arc<[AtomicUsize; 3]>;
/// Marks a plan bound while a cut ran.
pub(in crate::testing) const EARLY: usize = 1 << 63;

/// Marks a cut of rows `width` wide.
pub(in crate::testing) fn width_bit(width: usize) -> usize {
    1 << (width / 32)
}

/// Marks such a cut whose launch nobody waited for.
pub(in crate::testing) fn behind_bit(width: usize) -> usize {
    width_bit(width) << 32
}

/// Gives `eng` a runner that cuts rows on the host.
pub(in crate::testing) fn cut_runner(eng: &mut Engine, cut: HostCut) -> RowCounts {
    let cuts = RowCounts::default();
    let counts = cuts.clone();
    wrap_runner(eng, |inner| {
        let spy = SpyRun::new(inner, 0, 1, Arc::<SharedState>::default());
        Box::new(SpyRun { cut, cuts, ..spy })
    });
    counts
}

impl RowCut for SpyRun {
    fn most(&self) -> usize {
        32
    }

    fn guided(&self) -> bool {
        true
    }

    fn behind(&self) -> bool {
        true
    }

    fn cut(
        &mut self,
        slot: tessera_lower::Slot,
        vocab: usize,
        rows: &[CutRow],
    ) -> Result<Vec<Option<Best>>, RunError> {
        let all = self.inner.read(slot)?;
        let all = all.floats()?;
        self.cuts[2].fetch_or(width_bit(vocab), Ordering::Relaxed);
        if self.queued {
            self.cuts[2].fetch_or(behind_bit(vocab), Ordering::Relaxed);
        }
        let cut = |r: &CutRow| {
            let row = &all[r.row as usize * vocab..][..vocab];
            let mut best = device_cut(row, *r)?;
            if self.cut == HostCut::Wrong {
                best.logits.iter_mut().for_each(|c| c.0 ^= 1);
            }
            self.cuts[0].fetch_add(1, Ordering::Relaxed);
            Some(best)
        };
        match self.cut {
            HostCut::Fails => Ok(vec![None; rows.len()]),
            _ => Ok(rows.iter().map(cut).collect()),
        }
    }

    fn start(
        &mut self,
        slot: tessera_lower::Slot,
        vocab: usize,
        rows: &[CutRow],
    ) -> Result<bool, RunError> {
        self.started = self.cut(slot, vocab, rows)?;
        self.cuts[2].fetch_or(EARLY, Ordering::Relaxed);
        Ok(true)
    }

    fn take(&mut self) -> Result<Vec<Option<Best>>, RunError> {
        Ok(std::mem::take(&mut self.started))
    }

    fn read_rows(
        &mut self,
        slot: tessera_lower::Slot,
        vocab: usize,
        rows: &[u32],
        to: &mut [&mut [f32]],
    ) -> Result<bool, RunError> {
        let all = self.inner.read(slot)?;
        let all = all.floats()?;
        for (&row, to) in rows.iter().zip(to) {
            to.copy_from_slice(&all[row as usize * vocab..][..vocab]);
        }
        self.cuts[1].fetch_add(rows.len(), Ordering::Relaxed);
        Ok(true)
    }
}
