//! The post-step of one verified slot in a batch.

use super::{ActiveSeq, BatchMtp};
use crate::spec_len::SpecStats;
use crate::spec_loop::fnv_u32;
use tessera_engine_hooks::sample::{Target, accept};
use tessera_engine_hooks::{Error, Event, Reason, TokenLogprob, VerifyOut, VerifyRows};
use tessera_speculate_core::guided::{EmitCtx, GuidedVerify, finish_guided_step};
use tessera_speculate_core::guided_wire::sync_left;

/// How a decoder keeps verified tokens at the end.
#[derive(Clone, Copy)]
pub struct KeepRule {
    pub ranked: bool,
    /// History tokens past kept rows: 1 for MTP, else 0.
    pub offset: usize,
    /// Count sent tokens, not taken ones: exact reuse.
    pub sent: bool,
    /// The check stored its rows. An ending slot keeps them.
    pub stored: bool,
    /// An ending slot keeps each row plain has fed.
    pub whole: bool,
}

impl KeepRule {
    /// MTP history holds the anchor.
    pub fn mtp(ranked: bool, exact: bool) -> Self {
        Self {
            offset: 1,
            ..Self::block(ranked, exact)
        }
    }
    /// DFlash and DFly. Exact reuse keeps sent tokens.
    pub fn block(ranked: bool, exact: bool) -> Self {
        Self {
            ranked,
            offset: 0,
            sent: exact && !ranked,
            stored: false,
            whole: false,
        }
    }
}

/// One slot after verify and emit.
pub struct Verified {
    pub off: usize,
    pub k: usize,
    pub old_start: usize,
    pub old_anchor: u32,
    pub accepted: usize,
    pub committed: Vec<u32>,
    pub fin: bool,
    /// Verify rows to keep, from `off`.
    pub keep_n: usize,
    /// Rows to keep instead if the client left.
    pub left_n: usize,
}

impl Verified {
    /// Marks the kept verify rows in `keep`.
    pub fn mark(&self, keep: &mut [bool]) {
        keep[self.off..self.off + self.keep_n].fill(true);
    }
}

/// Accepted count, bonus token and logprobs of one slot.
pub(crate) type Decoded = (usize, u32, Vec<Option<TokenLogprob>>);

/// Hashes the round and returns the committed tokens.
pub(crate) fn commit_of(
    tokens: &[u32],
    (accepted, bonus): (usize, u32),
    hash: &mut u32,
) -> Vec<u32> {
    for &d in tokens {
        fnv_u32(hash, d);
    }
    fnv_u32(hash, accepted as u32);
    fnv_u32(hash, bonus);
    let mut committed = Vec::with_capacity(1 + accepted);
    committed.extend_from_slice(&tokens[..accepted]);
    committed.push(bonus);
    committed
}

impl ActiveSeq {
    /// Verifies the rows of `out` for one unguided slot.
    pub fn verified(
        &mut self,
        (off, k): (usize, usize),
        out: &mut VerifyOut,
        (max_ctx, hash): (usize, &mut u32),
        rule: KeepRule,
    ) -> Verified {
        let (host, lps) = (!self.request.fast_greedy(), self.request.logprobs);
        let dec = if let Some((mut rows, vocab)) = out.take_reads(off, k + 1) {
            let drafts = &self.drafts[..k];
            self.sampler.verify_kept_lps(drafts, &mut rows, vocab, lps)
        } else {
            self.verified_rows(k, out.rows(off, host))
        };
        let committed = commit_of(&self.drafts[..k], (dec.0, dec.1), hash);
        let spec = (k, dec.0);
        self.settle((off, k), (dec, committed), (spec, None), (max_ctx, rule))
    }

    /// Accepts `k` drafts against device ids, draws or logits.
    fn verified_rows(&mut self, k: usize, rows: VerifyRows<'_>) -> Decoded {
        match rows {
            VerifyRows::Ids(ids) => {
                let (a, b) = accept(&self.drafts[..k], Target::Ids(&ids[..1 + k]));
                (a, b, Vec::new())
            }
            VerifyRows::Drawn(drawn) => {
                let drawn: Option<Vec<_>> = drawn[..=k].iter().copied().collect();
                let rows = drawn.expect("each verify row draws");
                let (a, b) = if self.sampler.residual {
                    // The same uniforms the host verify draws.
                    let units: Vec<f32> = (0..=k).map(|_| self.sampler.unit()).collect();
                    accept(&self.drafts[..k], Target::Held(&rows, &units))
                } else {
                    // Rows drew plain's picks. Each emitted token takes a uniform.
                    let ids: Vec<u32> = rows.iter().map(|r| r.id).collect();
                    let held = accept(&self.drafts[..k], Target::Ids(&ids));
                    (0..=held.0).for_each(|_| _ = self.sampler.unit());
                    held
                };
                (a, b, Vec::new())
            }
            VerifyRows::Logits(logits, vocab) => self.sampler.verify_lps(
                &self.drafts[..k],
                &mut logits[..(1 + k) * vocab],
                vocab,
                &[],
                0,
                self.request.logprobs,
            ),
        }
    }

    /// Emits `committed`, then keeps history and rows by `rule`.
    pub(crate) fn settle(
        &mut self,
        (off, k): (usize, usize),
        ((accepted, bonus, lps), committed): (Decoded, Vec<u32>),
        ((spec_n, spec_acc), gv): ((usize, usize), Option<&GuidedVerify>),
        (max_ctx, rule): (usize, KeepRule),
    ) -> Verified {
        let (old_start, old_anchor, prev) = (self.start, self.anchor, self.emitted);
        (self.start, self.anchor) = (old_start + committed.len(), bonus);
        self.drafts.clear();
        if spec_n > 0
            && !self.cancelled
            && let Some(cb) = &mut self.sink
        {
            let (drafter, suffix) = self.suffix.split_counts(spec_n, spec_acc);
            SpecStats::record_source_metrics(drafter, suffix);
            if !SpecStats::emit(spec_n, spec_acc, cb) {
                self.cancelled = true;
                let _ = cb(Event::Done(Reason::Stop));
            }
        }
        let (done, sent) = match (gv, &mut self.guided) {
            (Some(gv), Some(g)) => {
                let mut ctx = EmitCtx {
                    request: &self.request,
                    emitted: &mut self.emitted,
                    cancelled: &mut self.cancelled,
                    sink: &mut self.sink,
                    sampler: &mut self.sampler,
                };
                let start = self.start;
                finish_guided_step(g, gv, accepted, bonus, lps, start, max_ctx, &mut ctx)
            }
            _ => self.commit_lps(&committed, &lps, max_ctx),
        };
        // The anchor's row is right though its client left.
        let sent = sent.max(usize::from(self.cancelled));
        let fin = done.is_some() || (!rule.ranked && self.cancelled);
        let made = gv.map_or(0, |g| g.fixed)
            + match rule.sent {
                true => sent,
                false => self.emitted - prev,
            };
        // Followers do not see cancels, so ranks go by the tokens.
        let known = rule.ranked || !self.cancelled;
        let whole = rule.whole && done.is_some() && known && self.live.is_none();
        let made = match (whole, gv.and(self.guided.as_ref())) {
            (true, Some(g)) => g.taken(),
            // The row that gave an unsent stop token stays.
            (true, None) => made + usize::from(done == Some(Reason::Stop)),
            (false, _) => made,
        };
        let n = match fin && !rule.stored {
            true => made.min(accepted + rule.offset),
            false => accepted + rule.offset,
        };
        if rule.offset == 0 {
            self.history.push(old_anchor);
        }
        self.history.extend_from_slice(&committed[..n]);
        let left = if rule.stored { n } else { n.min(sent) };
        Verified {
            off,
            k,
            old_start,
            old_anchor,
            accepted,
            committed,
            fin,
            keep_n: 1 + n - rule.offset,
            left_n: 1 + left - rule.offset,
        }
    }

    /// Settles a step that fed `k` of more queued tokens.
    pub(crate) fn settle_part(
        &mut self,
        (off, k): (usize, usize),
        hash: &mut u32,
        rule: KeepRule,
    ) -> Verified {
        let queue = self.guided.as_mut().expect("a queue").drain_front(k + 1);
        let committed = commit_of(&queue[..k], (k, queue[k]), hash);
        let (old_start, old_anchor) = (self.start, self.anchor);
        (self.start, self.anchor) = (old_start + committed.len(), committed[k]);
        self.drafts.clear();
        if rule.offset == 0 {
            self.history.push(old_anchor);
        }
        self.history
            .extend_from_slice(&committed[..k + rule.offset]);
        Verified {
            off,
            k,
            old_start,
            old_anchor,
            accepted: k,
            committed,
            fin: false,
            keep_n: 1 + k,
            left_n: 1 + k,
        }
    }

    /// Ends the answer after `rows` of its last check.
    fn leave(&mut self, v: &mut Verified, rows: usize) {
        let over = v.keep_n.saturating_sub(rows);
        self.history.truncate(self.history.len() - over);
        (v.keep_n, v.fin) = (v.keep_n - over, true);
    }
}

impl BatchMtp<'_> {
    /// Agrees a check. Answers end where their clients left.
    pub(super) fn agree_check(&mut self, checked: &mut [Verified]) -> Result<(), Error> {
        if self.core.target.rank().is_none() {
            return Ok(());
        }
        let mut left = Vec::new();
        for (i, (s, v)) in self.active.iter().zip(&*checked).enumerate() {
            if s.seq.cancelled {
                left.extend([i as u32, v.left_n as u32]);
            }
        }
        for at in sync_left(self.core.target, self.core.hash, left)?
            .as_chunks()
            .0
        {
            let [i, rows] = at.map(|part: u32| part as usize);
            let (Some(s), Some(v)) = (self.active.get_mut(i), checked.get_mut(i)) else {
                return Err(Error::Wire);
            };
            s.seq.leave(v, rows);
        }
        Ok(())
    }
}
