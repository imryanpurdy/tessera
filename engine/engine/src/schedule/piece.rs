//! Prompt pieces that pause so that answers go on.

#[cfg(test)]
mod test;

use super::runtime::BatchKnobs;
use super::{Batch, Seq};
use crate::pieces::Went;
use crate::sample::Target;
use crate::{Error, Row};
use tessera_engine_hooks::{ColdCuts, ExactAdopt, Slicing, cut_start, share_rows, slot_cut};

/// A prompt piece that ran some of its layers.
pub(super) struct Piece {
    slot: u32,
    rows: usize,
}

impl Seq {
    /// Whether several prompt or replayed history rows wait.
    pub(super) fn bulk(&self) -> bool {
        self.refeed.saturating_sub(self.fed) > 1
    }

    /// Counts forced first tokens as prompt. `bounded`: for cuts too.
    pub(super) fn begin(&mut self, bounded: bool) {
        self.prompt_len = self.fed + self.pending.len();
        if bounded {
            self.refeed = self.prompt_len;
        }
    }
}

/// Whether `s` waits for its next token.
fn answering(s: &Seq) -> bool {
    !s.bulk() && s.pending() > 0 && !s.scoring_prompt()
}

impl Batch<'_> {
    /// How pieces pause. Off unless `spec:slice_ms` is set.
    fn slicing(&mut self) -> Option<Slicing> {
        let by = Slicing::read(|kernel, name| self.engine.knob(kernel, name, 0));
        let plain = self.live.iter().all(Option::is_none) && self.engine.fills_pause();
        let long = |s: &&Seq| s.bulk() && by.slices(s.pending(), 0) > 1;
        if by.ms > 0
            && !plain
            && self.answers() > 0
            && let Some(rows) = self.active.iter().find(long).map(Seq::pending)
        {
            self.engine
                .whole_piece(rows, "this server's prompts cannot pause");
        }
        (by.ms > 0 && plain).then_some(by)
    }

    /// Rows a long prompt launches behind its last checkpoint.
    pub(super) fn last_rows(&self) -> usize {
        tessera_engine_hooks::last_rows(|kernel, name| self.engine.knob(kernel, name, 0))
    }

    /// Where a cold read cuts prompts, if steps are bounded.
    pub(super) fn cuts(&self) -> ColdCuts {
        if self.step_rows() == 0 {
            return ColdCuts::default();
        }
        ColdCuts {
            chunk: self.budget.unwrap_or_else(|| self.engine.chunk_at(None, 0)),
            last: self.last_rows(),
            ..ColdCuts::default()
        }
    }

    /// Room for the first paused answer.
    pub(super) fn place_paused(&mut self, tokens: &[u32], limit: usize) -> Option<ExactAdopt> {
        let (exact, cuts) = (self.exact_reuse(), self.cuts());
        let Seq {
            request,
            prompt_len: prompt,
            ..
        } = self.paused.front()?;
        let prompt = *prompt;
        let Some(kept) = &mut self.kept else {
            return self.free.pop().map(|s| ExactAdopt::plain(s, 0));
        };
        let ad = match exact {
            true => (kept.set_cuts(ColdCuts { prompt, ..cuts })).admit_exact_snap(tokens, limit)?,
            false => (kept.admit(tokens, limit)).map(|(s, k)| ExactAdopt::plain(s, k))?,
        };
        kept.asked(ad.slot, request);
        Some(ad)
    }

    /// Where a prompt's cuts behind `skip` kept rows count from.
    pub(super) fn cut_start(&self, skip: usize) -> usize {
        cut_start(skip, self.cuts().chunk)
    }

    fn at(&self, slot: u32) -> Option<usize> {
        self.active.iter().position(|s| s.slot == slot)
    }

    fn answers(&self) -> usize {
        self.active.iter().filter(|s| answering(s)).count()
    }

    /// Whether each prompt launches alone and keeps its bits.
    pub(super) fn alone(&self) -> bool {
        BatchKnobs::at(&self.engine.device.knobs, self.engine.target(0)).alone() > 0
            || self.step_rows() > 0
    }

    /// Most rows of one answer step, or 0.
    pub(super) fn step_rows(&self) -> usize {
        self.engine.knob("spec", "step_rows", 0).unwrap_or(0)
    }

    /// The same, and the most rows of one answer.
    pub(super) fn step_cut(&self) -> (usize, usize) {
        let own = self.engine.knob("spec", "slot_rows", 0);
        (self.step_rows(), own.unwrap_or(0))
    }

    /// Whether `rows` and the answers fit without a larger pool.
    fn has_room(&self, rows: usize) -> bool {
        let page = self.engine.lanes.as_ref().map_or(0, |l| l.page);
        let need = rows + (self.answers() + 1) * page.max(Slicing::MOST);
        self.kept.as_ref().is_none_or(|k| {
            let pool = k.totals().pool;
            pool.size.saturating_sub(pool.active) >= need
        })
    }

    /// The next rows of one prompt, cut as without others.
    fn prompt_rows(&mut self) -> Option<(usize, Vec<Row>)> {
        let prompt = |s: &&Seq| s.bulk() && !s.scoring_prompt();
        let seqs: Vec<&Seq> = self.active.iter().filter(prompt).collect();
        let budget = (self.budget).unwrap_or_else(|| self.engine.chunk_at(None, 0));
        let mut rows = self.policy.pick(&seqs, budget);
        self.trim_rows(&mut rows);
        let slot = rows.first()?.slot;
        rows.retain(|r| r.slot == slot);
        Some((self.at(slot)?, rows))
    }

    /// Feeds one prompt alone, if `batch:alone` asks for it.
    pub(super) fn feed_alone(&mut self, budget: usize) -> Result<bool, Error> {
        if !self.alone() {
            return Ok(false);
        }
        while let Some((_, rows)) = self.prompt_rows() {
            match self.page(&rows) {
                Ok(()) => return self.feed(&rows, budget),
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if self.preempt() => {}
                Err(e) => return self.fail_over_budget(&rows, e),
            }
        }
        Ok(false)
    }

    /// The next piece of one prompt, if it may pause.
    fn piece_rows(&mut self, by: Slicing) -> Option<Vec<Row>> {
        let answers = self.answers();
        if answers == 0 {
            return None;
        }
        let (at, rows) = self.prompt_rows()?;
        // The last piece picks a token, so it stays whole.
        let part = rows.len() < self.active[at].pending() && by.slices(rows.len(), 0) > 1;
        // Answers must not grow the pool while it pauses.
        let room = self.has_room(rows.len());
        if part && !room {
            self.engine
                .whole_piece(rows.len(), "the KV pool has too few free rows");
        }
        (part && room).then_some(rows)
    }

    /// Starts a piece that pauses for answers, if one may.
    pub(super) fn start_piece(&mut self) -> Result<bool, Error> {
        let Some(by) = self.slicing() else {
            return Ok(false);
        };
        let Some(rows) = self.piece_rows(by) else {
            return Ok(false);
        };
        if self.page(&rows).is_err() {
            return Ok(false);
        }
        let (slot, n) = (rows[0].slot, rows.len());
        match self.engine.fill_paused(&rows, by) {
            Ok(true) => {
                self.piece = Some(Piece { slot, rows: n });
            }
            Ok(false) => self.fed_piece(slot, n)?,
            Err(e) => return self.fail_over_budget(&rows, e),
        }
        Ok(true)
    }

    /// A slice of the paused piece, then the answers' step.
    pub(super) fn turn_paused(&mut self) -> Result<bool, Error> {
        self.fit()?;
        let alone = !self.active.iter().any(answering);
        self.next_slice(alone)?;
        self.feed_answers()
    }

    /// Cuts a step of answers alone to `step_cut`.
    pub(super) fn cut_step(&self, rows: &mut Vec<Row>) {
        let cut = self.step_cut();
        if rows.len() <= slot_cut(cut) {
            return;
        }
        let of_slot = || rows.chunk_by(|a, b| a.slot == b.slot);
        let queued: Vec<usize> = of_slot().map(|of| of.len() - 1).collect();
        let feeds = share_rows(&queued, cut);
        let kept = of_slot().zip(feeds).flat_map(|(of, n)| &of[..=n]);
        *rows = kept.copied().collect();
    }

    /// Feeds each answer's next row, if any waits.
    pub(super) fn feed_answers(&mut self) -> Result<bool, Error> {
        let (budget, _) = self.rows();
        let seqs: Vec<&Seq> = self.active.iter().filter(|s| answering(s)).collect();
        let mut rows = self.policy.pick(&seqs, budget);
        self.cut_step(&mut rows);
        self.trim_rows(&mut rows);
        if rows.is_empty() {
            return Ok(true);
        }
        match self.page(&rows) {
            Ok(()) => self.feed(&rows, budget),
            // A step without a paused piece makes room.
            Err(Error::Kept(tessera_kv::Error::NoRoom(_))) => {
                self.next_slice(true)?;
                Ok(true)
            }
            Err(e) => self.fail_over_budget(&rows, e),
        }
    }

    fn next_slice(&mut self, finish: bool) -> Result<(), Error> {
        let Some(piece) = self.piece.take() else {
            return Ok(());
        };
        match self.engine.fill_next(finish)? {
            Went::On => self.piece = Some(piece),
            Went::Done => self.fed_piece(piece.slot, piece.rows)?,
            Went::Lost => self.restart(piece.slot),
        }
        Ok(())
    }

    /// Counts a finished piece of `rows` rows.
    fn fed_piece(&mut self, slot: u32, rows: usize) -> Result<(), Error> {
        let Some(at) = self.at(slot) else {
            return Ok(());
        };
        let owners = [(at, false)];
        self.tick_dropped(&owners);
        self.launched(&owners, rows);
        self.active[at].advance(rows, Target::Ids(&[]), None);
        self.save_points(at, true)
    }

    /// Feeds a half-run prompt again from its first token.
    fn restart(&mut self, slot: u32) {
        let Some(at) = self.at(slot) else {
            return;
        };
        // Its state is torn, so no row is kept.
        let mut seq = self.active.swap_remove(at);
        let mut all = std::mem::take(&mut seq.history);
        seq.refeed = seq.refeed.max(all.len());
        all.extend(seq.pending.drain(..));
        (seq.pending, seq.snaps) = (all.into(), Default::default());
        self.pause(seq);
    }

    /// Restarts the paused prompt before the batch ends.
    pub(super) fn end_piece(&mut self) -> Result<(), Error> {
        if let Some(p) = self.piece.take() {
            self.engine.fill_drop()?;
            self.restart(p.slot);
        }
        Ok(())
    }

    /// Drops the paused piece once its caller left.
    pub(super) fn drop_piece(&mut self) -> Result<(), Error> {
        let at = self.piece.as_ref().and_then(|p| self.at(p.slot));
        let Some(at) = at.filter(|&at| self.active[at].request.is_cancelled()) else {
            return Ok(());
        };
        self.piece = None;
        self.engine.fill_drop()?;
        let seq = self.active.swap_remove(at);
        self.retire_failed(seq)
    }
}
