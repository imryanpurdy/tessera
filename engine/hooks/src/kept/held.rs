//! Growth that can neither fail nor copy a page.

use super::Kept;
use crate::Row;

/// The most rows that each slot of `rows` needs.
pub(super) fn peaks(rows: &[Row]) -> Vec<(u32, usize)> {
    let mut peaks: Vec<(u32, usize)> = Vec::new();
    for r in rows {
        let need = r.position as usize + 1;
        if let Some((_, best)) = peaks.last_mut().filter(|(s, _)| *s == r.slot) {
            *best = (*best).max(need);
        } else if let Some((_, best)) = peaks.iter_mut().find(|(s, _)| *s == r.slot) {
            *best = (*best).max(need);
        } else {
            peaks.push((r.slot, need));
        }
    }
    peaks
}

impl Kept {
    /// Whether `rows` all fit without an error or a copy.
    pub fn room_for_rows(&self, rows: &[Row]) -> bool {
        self.room_for(&peaks(rows))
    }

    /// Whether these slots all grow without error or copy.
    pub fn room_for(&self, peaks: &[(u32, usize)]) -> bool {
        if self.laned.is_none() {
            return true;
        }
        let run = |slot: u32| self.runs.get(slot as usize).and_then(|r| *r);
        let asks = peaks.iter().map(|&(slot, rows)| Some((run(slot)?, rows)));
        let asks: Option<Vec<_>> = asks.collect();
        asks.is_some_and(|asks| self.pool.room_for(&asks))
    }

    /// A hash of every page's holders and every run's rows.
    #[doc(hidden)]
    pub fn digest(&self) -> u64 {
        self.pool.digest()
    }
}
