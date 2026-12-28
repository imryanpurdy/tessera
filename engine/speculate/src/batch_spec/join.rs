//! Prompts that start together.

use super::preempt::PausedPrefill;
use super::{ActiveSeq, BatchMtp, MtpSeq, MtpSlot, PrefillPhase, PrefillSeq};
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{Error, Line, VisualPrompt};
use tessera_speculate_core::follow::{fnv_u32, sync_adopt};

/// The facts behind the order of waiting prompts.
#[derive(Default)]
pub(crate) struct Starts {
    /// Prompt rows run so far.
    all: u64,
    /// The clock that all in line share.
    pub(super) line: Line,
    /// The front waited out the last round.
    waited: bool,
}

impl Starts {
    /// Counts the `rows` of a piece.
    pub(super) fn fed(&mut self, rows: usize) {
        self.all += rows as u64;
        self.line.fed(rows);
    }
}

impl BatchMtp<'_> {
    /// Whether `p` only lacks the row of its first token.
    fn at_end(&self, p: &PrefillSeq) -> bool {
        let plain = matches!(p.d.phase, PrefillPhase::Fresh)
            && p.d.guided.is_none()
            && p.request.prompt_logprobs.is_none()
            && !self.core.target.has_slot_visual(p.slot);
        let drafted = p.d.mtp_valid == p.pos || self.core.draft_off;
        plain && drafted && p.pos > 0 && p.pos + 1 == p.request.tokens.len()
    }

    /// Most prompt ends for this round's check.
    fn end_room(&self) -> usize {
        let ruled = self.active.iter().any(|s| s.seq.guided.is_some());
        match self.core.whole_prompts() && self.draft.dual.is_none() && !ruled {
            true => (self.core.round.join_rows).saturating_sub(self.active.len()),
            false => 0,
        }
    }

    /// Moves prompts with one row left into the check.
    pub(super) fn join_ends(&mut self) {
        for _ in 0..self.end_room() {
            let Some(at) = self.prefilling.iter().position(|p| self.at_end(p)) else {
                return;
            };
            let p = self.prefilling.remove(at).expect("prompt end");
            let act = self.end_answer(p);
            self.active.push(act);
        }
    }

    /// Whether prompt ends that join the check go first.
    pub(super) fn starts_first(&mut self) -> bool {
        let running = self.active.len();
        self.join_ends();
        let joined = self.active.len() > running && !self.prefilling.is_empty();
        // Twice in a row could starve the other prompts.
        let last = std::mem::take(&mut self.draft.starts.waited);
        self.draft.starts.waited = !last && joined;
        self.draft.starts.waited
    }

    /// Puts the prompt that would finish first in front.
    pub(super) fn order_prompts(&mut self) {
        // Packed and suspended launches keep their own order.
        let own = self.draft.dual.is_some() || self.has_sliced() || self.packs();
        if own || self.core.round.order == 0 {
            return;
        }
        if let Some(p) = (self.finishes_first()).and_then(|at| self.prefilling.remove(at)) {
            self.prefilling.push_front(p);
        }
    }

    /// The prompt that runs next.
    fn finishes_first(&mut self) -> Option<usize> {
        let slots = self.core.target.slots();
        let (by, starts) = (self.core.round.order, &mut self.draft.starts);
        let mut end = |p: &mut PrefillSeq| {
            let rows = match &p.d.phase {
                PrefillPhase::Resumed(answer) if by > 1 => answer.start,
                PrefillPhase::Resumed(_) => p.pos,
                _ => p.request.tokens.len(),
            };
            let left = rows.saturating_sub(p.pos) as u64;
            match by {
                0 => 0,
                // Rows left minus rows waited, plus all rows fed.
                1 => *p.d.turn.get_or_insert(starts.all) + left,
                _ => {
                    *p.d.turn
                        .get_or_insert_with(|| starts.line.turn(left, slots))
                }
            }
        };
        let ends: Vec<_> = self.prefilling.iter_mut().map(&mut end).collect();
        (0..ends.len()).min_by_key(|&at| ends[at])
    }

    /// Adds what joins and order go by to `hash`.
    pub(super) fn hash_starts(&self, hash: &mut u32) {
        for p in &self.prefilling {
            let turn = p.d.turn.unwrap_or_default();
            fnv_u32(hash, p.d.mtp_valid as u32);
            fnv_u32(hash, turn as u32);
        }
        let s = &self.draft.starts;
        let [clock, spare, line] = s.line.state();
        for part in [s.all, clock, spare, line, s.waited.into()] {
            fnv_u32(hash, part as u32);
        }
    }

    /// The answer of `p`, anchored at its last prompt token.
    fn end_answer(&self, p: PrefillSeq) -> MtpSeq {
        let sampler = Sampler::of(&p.request).with_residual(self.core.residual_verify);
        let history = p.request.tokens.clone();
        let at = (p.pos, history[p.pos]);
        let gone = p.d.cancelled || p.request.is_cancelled();
        let mut act = ActiveSeq::fresh(p.slot, p.request, p.sink, history, at, sampler);
        (act.cancelled, act.begun) = (gone, p.start_pos);
        let d = MtpSlot {
            first: true,
            ..MtpSlot::new(p.d.mtp_valid)
        };
        self.seat(act, self.cfg.spec_len.fresh(), d)
    }

    /// Most drafts per stream beside prompt ends.
    pub(super) fn end_drafts(&self) -> usize {
        // More rows lower as prefill and round differently.
        match self.active.iter().any(|s| s.d.first) {
            true => (self.core.round.join_rows / self.active.len()).saturating_sub(1),
            false => usize::MAX,
        }
    }

    /// Saves states and starts drafting after first tokens.
    pub(super) fn open_ends(&mut self, finished: &[bool]) -> Result<(), Error> {
        if !self.active.iter().any(|s| s.d.first) {
            return Ok(());
        }
        let (exact, mut saved) = (self.exact(), Ok(()));
        let mut active = std::mem::take(&mut self.active);
        for (act, &done) in active.iter_mut().zip(finished) {
            if !std::mem::take(&mut act.d.first) || done {
                continue;
            }
            self.fresh_drafts(act);
            let (slot, n) = (act.seq.slot, act.seq.start);
            let save = (self.draft.snaps).save(exact, self.core.target, slot, (n, n));
            saved = saved.and(save);
        }
        self.active = active;
        sync_adopt(self.core.target, saved)?;
        Ok(())
    }

    /// Parks a prompt end that lost its slot.
    pub(super) fn pause_end(&mut self, seq: ActiveSeq, visual: Option<VisualPrompt>) {
        self.draft.paused_prefill.push_front(PausedPrefill {
            request: seq.request,
            begun: seq.begun,
            sink: seq.sink,
            visual,
            guided: None,
            sampler: None,
            emitted: 0,
            prompt_lp_sent: 0,
            cancelled: seq.cancelled,
        });
    }
}
