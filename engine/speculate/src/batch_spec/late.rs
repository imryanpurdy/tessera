//! Drafter rows that rounds without drafts leave for later.

use super::BatchMtp;
use super::guided::{MtpEnd, MtpRound};
use tessera_engine_hooks::{Error, Row, TapsBuf};
use tessera_engine_settings::metrics::REQUESTS;
use tessera_lower::Wants;
use tessera_speculate_core::follow::sync_adopt;
use tessera_speculate_core::spec_len::StagedTaps;
use tessera_speculate_draft::MtpSpan;

tessera_engine_settings::declare_metric!(
    LOST in REQUESTS = Counter "tessera:spec_late_rows_lost_total",
    "Drafter rows dropped because their answer left before the write."
);

/// Rows the drafter has yet to read, oldest round first.
pub(crate) struct Late {
    rows: Vec<Row>,
    /// Their hidden states, one after the other.
    hidden: StagedTaps,
    /// How this rank's copies went. Ranks vote at the write.
    copied: Result<(), Error>,
}

impl Default for Late {
    fn default() -> Self {
        Self::holding(0)
    }
}

impl Late {
    /// Room for the hidden states of `most` rows.
    fn holding(most: usize) -> Self {
        Self {
            rows: Vec::new(),
            hidden: StagedTaps::new(0, most),
            copied: Ok(()),
        }
    }

    /// Whether rows of `slot` are left.
    pub(super) fn waits(&self, slot: u32) -> bool {
        self.rows.iter().any(|row| row.slot == slot)
    }

    /// Neighbours of one answer in one span.
    fn spans<'a>(&'a self, tokens: &'a [u32], width: usize) -> Result<Vec<MtpSpan<'a>>, Error> {
        let hidden = self.hidden.as_in()?;
        let next = |a: &Row, b: &Row| a.slot == b.slot && a.position + 1 == b.position;
        let mut at = 0;
        let spans = self.rows.chunk_by(next).map(|run| {
            let from = at;
            at += run.len();
            MtpSpan {
                slot: run[0].slot,
                start_pos: run[0].position,
                tokens: &tokens[from..at],
                hidden: hidden.slice(from, run.len(), width),
            }
        });
        Ok(spans.collect())
    }
}

/// Rows of all `ends`.
fn count(ends: &[MtpEnd]) -> usize {
    ends.iter().map(|end| end.3.len()).sum()
}

impl BatchMtp<'_> {
    /// Whether no answer of a round may get drafts.
    fn drafts_nothing(&self, depths: &[usize], streams: usize) -> bool {
        let suffix = self.core.suffix.on() && self.core.exact_drafts(streams) > 0;
        !suffix && depths.iter().all(|&d| d == 0)
    }

    /// Keeps the rows of a round without drafts for later.
    pub(super) fn leave_rows(
        &mut self,
        round: &mut MtpRound,
        (depths, streams): (&[usize], usize),
        taps: &TapsBuf,
    ) -> Result<bool, Error> {
        let most = self.core.round.late_rows.min(self.draft.drafter.context());
        let jobs: usize = round.jobs.iter().map(|j| j.committed.len()).sum();
        let n = jobs + count(&round.flush) + count(&round.ends);
        let off = self.draft.dual.is_some() || self.core.draft_off;
        if off || n > most || !self.drafts_nothing(depths, streams) {
            return Ok(false);
        }
        let slots: Vec<u32> = round.jobs.iter().map(|j| j.slot).collect();
        if let Some(load) = self.draft.load.as_mut().filter(|l| l.on()) {
            load.record_kept(&slots, depths);
        }
        let jobs = round.jobs.drain(..);
        let mut ends: Vec<MtpEnd> = jobs
            .map(|j| (j.active_idx, j.tap_row_off, j.old_start, j.committed))
            .chain(round.flush.drain(..))
            .chain(round.ends.drain(..))
            .filter(|end| !end.3.is_empty())
            .collect();
        ends.sort_unstable_by_key(|end| end.1);
        if self.draft.late.rows.len() + n > most {
            self.write_late()?;
        }
        if self.draft.late.rows.is_empty() {
            self.draft.late = Late::holding(most);
        }
        let copied = self.copy_late(&ends, taps);
        let late = &mut self.draft.late;
        late.copied = std::mem::replace(&mut late.copied, Ok(())).and(copied);
        for (i, _, old, tokens) in &ends {
            let slot = self.active[*i].seq.slot;
            let rows = tokens.iter().zip(*old..);
            late.rows.extend(rows.map(|(&token, position)| Row {
                slot,
                token,
                position,
            }));
        }
        Ok(true)
    }

    /// Copies the hidden states of `ends`, neighbours at once.
    fn copy_late(&mut self, ends: &[MtpEnd], taps: &TapsBuf) -> Result<(), Error> {
        let width = self.draft.drafter.hidden();
        let (stage, target) = (self.draft.drafter.runner_mut(), &*self.core.target);
        let hidden = &mut self.draft.late.hidden;
        let mut host = None;
        for run in ends.chunk_by(|a, b| a.1 + a.3.len() == b.1) {
            let at = (run[0].1, count(run), width);
            hidden.push_slice(stage, target.runner(), taps, &mut host, at)?;
        }
        Ok(())
    }

    /// Writes left rows if pages ran out before a pause.
    pub(crate) fn write_if_short(&mut self, res: Result<(), Error>) -> Result<(), Error> {
        use tessera_kv::Error::{NoRoom, TierFull};
        if matches!(res, Err(Error::Kept(NoRoom(_) | TierFull))) {
            self.write_late()?;
        }
        res
    }

    /// Gives the drafter the rows left behind, all at once.
    pub(crate) fn write_late(&mut self) -> Result<(), Error> {
        if self.draft.late.rows.is_empty() {
            return Ok(());
        }
        // Nobody launches unless every rank has all copies.
        let copied = std::mem::replace(&mut self.draft.late.copied, Ok(()));
        if let Err(e) = sync_adopt(self.core.target, copied) {
            self.drop_late();
            return Err(e);
        }
        let (late, drafter) = (&self.draft.late, &mut *self.draft.drafter);
        let tokens: Vec<u32> = late.rows.iter().map(|r| r.token).collect();
        let spans = late.spans(&tokens, drafter.hidden());
        let ran = spans.and_then(|spans| {
            drafter.run_batch(self.core.target, &spans, Wants::NONE, false)?;
            Ok(())
        });
        // The rows stay when this fails.
        sync_adopt(self.core.target, ran)?;
        for row in self.drop_late() {
            let at = row.position as usize;
            let of_row = self.active.iter_mut().find(|s| s.seq.slot == row.slot);
            if let Some(slot) = of_row.filter(|s| s.d.mtp_valid >= at) {
                slot.d.mtp_valid = at + 1;
            }
        }
        Ok(())
    }

    /// Gives up all left rows and their hidden states.
    pub(super) fn drop_late(&mut self) -> Vec<Row> {
        let mut late = std::mem::take(&mut self.draft.late);
        late.hidden.release(self.draft.drafter.runner_mut());
        late.rows
    }

    /// Drops left rows before `slot` serves another answer.
    pub(super) fn part_late(&mut self, slot: u32) {
        if self.draft.late.waits(slot) {
            LOST.add(self.drop_late().len() as u64);
        }
    }
}
