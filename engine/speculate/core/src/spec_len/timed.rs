//! Round times that notice when costs move.

/// Weight of a new round time in the running mean.
const ALPHA: f64 = 0.1;
/// Share by which a time differs when costs have moved.
const SHIFT: f64 = 0.25;
/// Times in a row this far off show a change.
const SHIFT_ROUNDS: i8 = 5;

/// Mean ms, samples, and the last round of one key.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Timed {
    pub(super) ms: f64,
    pub(super) samples: u32,
    pub(super) round: u64,
    /// The last steady time, or zero.
    was: f64,
    /// Times in a row far above `was` (or below, negative).
    off: i8,
}

impl Timed {
    /// A guess with no samples.
    pub(super) fn guess(ms: f64, round: u64) -> Self {
        Self {
            ms,
            samples: 0,
            round,
            was: 0.0,
            off: 0,
        }
    }

    /// Counts times far from `was`. Gives the change after several.
    fn moved(&mut self, ms: f64) -> Option<f64> {
        let by = if self.was > 0.0 { ms / self.was } else { 1.0 };
        self.off = match by {
            r if r > 1.0 + SHIFT => self.off.max(0) + 1,
            r if r < 1.0 - SHIFT => self.off.min(0) - 1,
            _ => 0,
        };
        (self.off.abs() >= SHIFT_ROUNDS).then_some(by)
    }

    /// Adds a time. Idle for `keep` rounds, it starts over.
    pub(super) fn add(&mut self, ms: f64, round: u64, keep: Option<u64>) -> Option<f64> {
        if keep.is_some_and(|k| round.saturating_sub(self.round) > k) {
            (self.was, self.samples, self.off) = (self.ms, 0, 0);
        }
        let moved = keep.and_then(|_| self.moved(ms));
        if moved.is_some() {
            (self.was, self.samples, self.off) = (0.0, 0, 0);
        }
        // The first round of a shape can include warm-up.
        let weight = match (self.samples, keep) {
            (1, Some(_)) if ms > self.ms => 0.0,
            (0 | 1, _) => 1.0,
            // One slow round does not move a steady time.
            (_, Some(_)) if self.off != 0 => 0.0,
            _ => ALPHA,
        };
        self.ms += weight * (ms - self.ms);
        self.samples += 1;
        self.round = round;
        if self.off == 0 && self.samples >= 2 {
            self.was = self.ms;
        }
        moved
    }
}
