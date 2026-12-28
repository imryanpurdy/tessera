//! The order in which waiting prompts run.

use super::{Policy, Seq};
use crate::Row;
use tessera_engine_hooks::Line;

/// A prompt in line.
struct Wait {
    slot: u32,
    /// Its rows, and how many of them have run.
    rows: usize,
    fed: usize,
    turn: u64,
}

impl Wait {
    fn is(&self, s: &Seq) -> bool {
        (self.slot, self.rows) == (s.slot, s.refeed) && self.fed <= s.fed
    }
}

/// Offers waiting prompts in the order of `batch:order`.
pub struct Order {
    inner: Box<dyn Policy>,
    /// The order, by the count of decoding answers.
    by: Box<dyn Fn(usize) -> usize>,
    /// That choice for this step, made at its first pick.
    now: Option<usize>,
    slots: usize,
    line: Line,
    waits: Vec<Wait>,
    /// Most rows that the last step could run.
    budget: usize,
}

impl Order {
    pub fn new(inner: Box<dyn Policy>, by: Box<dyn Fn(usize) -> usize>, slots: usize) -> Self {
        Self {
            inner,
            by,
            now: None,
            slots,
            line: Line::default(),
            waits: Vec::new(),
            budget: 0,
        }
    }

    /// Moves the clock by the last step's prompt rows.
    fn count(&mut self, seqs: &[Seq]) {
        let (mut ran, budget) = (0, std::mem::take(&mut self.budget));
        let line = &mut self.line;
        self.waits.retain_mut(|w| {
            let seq = seqs.iter().find(|s| w.is(s));
            // One out of sight has ended, if it could.
            if seq.is_none() && w.rows - w.fed > budget {
                line.leave(Some(w.turn));
                return false;
            }
            let fed = seq.map_or(w.rows, |s| s.fed.min(w.rows));
            ran += fed - w.fed;
            w.fed = fed;
            seq.is_some_and(Seq::bulk)
        });
        self.line.fed(ran);
    }

    /// When the clock ends `s`. New prompts join the line.
    fn turn_of(&mut self, s: &Seq) -> u64 {
        if let Some(w) = self.waits.iter().find(|w| w.is(s)) {
            return w.turn;
        }
        let left = s.refeed.saturating_sub(s.fed);
        let turn = self.line.turn(left as u64, self.slots);
        self.waits.push(Wait {
            slot: s.slot,
            rows: s.refeed,
            fed: s.fed,
            turn,
        });
        turn
    }

    /// When `s` goes, smallest first.
    fn key(&mut self, by: usize, s: &Seq) -> i128 {
        match by {
            0 => 0,
            // Rows left minus rows waited.
            1 => s.refeed.saturating_sub(s.fed) as i128 - i128::from(s.waited),
            _ => self.turn_of(s).into(),
        }
    }
}

impl Policy for Order {
    fn pick(&mut self, seqs: &[&Seq], budget: usize) -> Vec<Row> {
        let answers = seqs.iter().filter(|s| !s.prefilling() && s.pending() > 0);
        let decoding = answers.count();
        // Even a held first pick fixes the step's choice.
        let by = *self.now.get_or_insert_with(|| (self.by)(decoding));
        self.budget = self.budget.max(budget);
        let bulk = seqs.iter().copied().filter(|s| s.bulk());
        let mut bulk: Vec<_> = bulk.map(|s| (self.key(by, s), s.slot, s)).collect();
        if by == 0 || bulk.len() < 2 || decoding >= budget {
            return self.inner.pick(seqs, budget);
        }
        // Prompts trade places by turn, others keep theirs.
        bulk.sort_unstable_by_key(|&(turn, slot, _)| (turn, slot));
        let mut next = bulk.into_iter();
        let mut offered = Vec::with_capacity(seqs.len());
        for &s in seqs {
            offered.push(match s.bulk() {
                true => next.next().expect("a prompt for each place").2,
                false => s,
            });
        }
        self.inner.pick(&offered, budget)
    }

    fn victim(&mut self, seqs: &[Seq]) -> Option<usize> {
        self.inner.victim(seqs)
    }

    fn turn(&mut self, seqs: &[Seq], context: usize) {
        self.now = None;
        self.count(seqs);
        self.inner.turn(seqs, context);
    }

    fn fed(&mut self, seqs: &[Seq], owners: &[usize]) {
        self.inner.fed(seqs, owners);
    }
}
