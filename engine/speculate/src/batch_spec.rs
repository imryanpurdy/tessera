//! Generic continuous-batching MTP and dual speculative decoding.

use crate::batch_dual::round::{Prefill, Res, Round, Slot, SlotDraft};
use crate::batch_dual::{DualCfg, DualPeer, LiveDraft, dual_shrink_pool, finish_admit_grow};
use crate::draft_vocab::DraftVocabState;
use crate::dual::DualState;
use crate::spec_len::{CostModel, SpecLen, SpecStats};
use crate::spec_loop::{FNV_SEED, span};
use crate::suffix::{SuffixCfg, SuffixState};
use std::collections::VecDeque;
use tessera_engine_hooks::sample::{Sampler, commit_tokens};
use tessera_engine_hooks::{
    Error, Event, ExactAdopt, Hooks, Kept, Marks, Reason, Request, Row, Sink, Slicing, SlotSnaps,
    TapsBuf, TapsIn, TokenLogprob, coalesce_len, mark_len,
};
use tessera_engine_settings::metrics::LoadGauge;
use tessera_lower::Wants;
use tessera_speculate_core::dflash_ttt::TttState;
use tessera_speculate_core::follow::{agree_sums_u32s, sync_adopt};
use tessera_speculate_core::guided::GuidedSeq;
use tessera_speculate_core::round_cfg::RoundCfg;
use tessera_speculate_core::spec_len::{LoadDepth, SkipEvent, SkipState, StepTiming};
use tessera_speculate_draft::MtpDrafter;

pub(crate) mod admit;
mod depth;
pub(crate) mod guided;
mod join;
mod late;
mod marks;

/// Default maximum rows per prefill chunk.
pub(crate) const DEFAULT_CHUNK: usize = tessera_engine_settings::FAST_MAX_ROWS;

pub mod mode;
use mode::{Mode, PrefillPhase, SeqMode};
#[cfg(test)]
mod join_test;
#[cfg(test)]
mod late_test;
mod packed;
mod preempt;
mod slots;
pub(crate) mod tuned;
#[cfg(test)]
mod tuned_test;
mod verified;
pub(crate) mod wire;
use guided::MtpRound;
use preempt::{PausedActive, PausedPrefill};
pub(crate) use tessera_engine_hooks::notify_kept;
pub(crate) use verified::commit_of;
pub use verified::{KeepRule, Verified};

/// Boundary checkpoints and peak rows of a kept tail.
pub(crate) type Snap = (Vec<(usize, u32)>, usize, usize);

/// Shared target, slot pool, and prefix state for batched decoders.
pub struct BatchCore<'a> {
    pub target: &'a mut dyn Hooks,
    pub prefill_chunk: usize,
    /// Prompt row cap while answers decode (`batch:prefill_rows`).
    pub prefill_rows: Option<usize>,
    /// How prompt pieces pause while answers wait.
    pub(crate) slicing: Slicing,
    /// Whether several prompts may share one prefill launch.
    pub(crate) pack: bool,
    pub max_ctx: usize,
    pub waiting: VecDeque<(Request, Sink)>,
    pub(crate) free: Vec<u32>,
    pub kept: Option<Kept>,
    pub(crate) live: Vec<Option<tessera_engine_hooks::Live>>,
    pub(crate) headroom: usize,
    pub(crate) admit: Box<dyn admit::Admit>,
    /// KV pool growth, then idle pool size, as percents.
    pub pool: [usize; 2],
    pub(crate) suffix: SuffixCfg,
    pub(crate) gumbel_coupled: bool,
    /// Verify redraws from residual weights, not plain draws.
    pub(crate) residual_verify: bool,
    /// Most rows of a lone exact check, then a round.
    pub(crate) check_rows: [usize; 2],
    /// Whether pages grow after the vote where they can.
    pub late_pages: bool,
    pub(crate) round: RoundCfg,
    pub(crate) draft_temp_cap_milli: usize,
    pub(crate) draft_off: bool,
    pub hash: u32,
    pub load: LoadGauge,
    visual_reuse: bool,
    /// Max tokens past a boundary before any ring wraps.
    pub(crate) slack: usize,
}

impl<'a> BatchCore<'a> {
    pub fn new(target: &'a mut dyn Hooks, slots: usize, max_ctx: usize, paged: bool) -> Self {
        if paged && let Some(lanes) = target.lanes_mut() {
            lanes.reset();
        }
        let (slack, stride) = (target.exact_tail_slack(), target.state_period());
        let kept_ctx = target.bounded_c_max().map_or(max_ctx, |c| c.min(max_ctx));
        let mk = |p, g| {
            Kept::paged(slots, kept_ctx, p, g)
                .with_slack(slack)
                .with_rewind_stride(stride)
        };
        let kept = paged
            .then(|| target.lanes().map(|l| mk(l.pages(), l.page)))
            .flatten();
        let free = if kept.is_some() {
            Vec::new()
        } else {
            (0..slots as u32).rev().collect()
        };
        Self {
            target,
            prefill_chunk: DEFAULT_CHUNK,
            prefill_rows: None,
            slicing: Slicing::default(),
            pack: true,
            max_ctx,
            waiting: VecDeque::new(),
            free,
            kept,
            live: (0..slots).map(|_| None).collect(),
            headroom: admit::Headroom::DEFAULT_ROWS,
            admit: Box::new(admit::Headroom::default()),
            pool: [200, 200],
            suffix: SuffixCfg::default(),
            gumbel_coupled: false,
            residual_verify: true,
            check_rows: [0; 2],
            late_pages: false,
            round: RoundCfg::default(),
            draft_temp_cap_milli: 0,
            draft_off: false,
            hash: FNV_SEED,
            load: LoadGauge::default(),
            visual_reuse: false,
            slack,
        }
    }

    /// Prefill budget, bounded by target rings and live decode policy.
    pub(crate) fn prefill_cap(&self, decoding: bool) -> usize {
        let chunk = crate::solo::prefill_chunk(self.target, self.prefill_chunk);
        self.prefill_rows
            .filter(|_| decoding)
            .map_or(chunk, |r| r.min(chunk))
    }

    pub fn reuse(&mut self, slots: usize) -> bool {
        if self.target.stateful() && !self.target.exact_tail_reusable() {
            return false;
        }
        if self.kept.is_none() {
            let (sl, st) = (self.slack, self.target.state_period());
            self.kept = Some(
                Kept::new(slots, self.max_ctx)
                    .with_slack(sl)
                    .with_rewind_stride(st),
            );
            self.set_round(self.round);
            self.free.clear();
        }
        true
    }

    /// Optional proposal temperature cap (`T_draft = min(T_target, cap)`).
    pub(crate) fn draft_temp_cap(&self) -> Option<f32> {
        tuned::draft_temp_cap_of(self.draft_temp_cap_milli)
    }

    /// Lowers the ring slack to `slack` for kept tails.
    pub fn cap_slack(&mut self, slack: usize) {
        self.slack = self.slack.min(slack);
        self.kept = self.kept.take().map(|k| k.with_slack(self.slack));
    }

    /// Picks a slot for the front waiting request.
    pub(crate) fn admit_front<T: Default>(
        &mut self,
        (gated, busy, extra): (bool, bool, usize),
        pick: impl FnOnce(&mut Kept, &Request) -> Option<(u32, T)>,
    ) -> Option<(u32, T)> {
        let Some(kept) = &mut self.kept else {
            return self.free.pop().map(|slot| (slot, T::default()));
        };
        let (front, _) = self.waiting.front()?;
        if gated
            && !self
                .admit
                .admit(admit::Ask::of(kept.totals().pool, busy, extra))
        {
            return None;
        }
        pick(kept, front)
    }

    pub(crate) fn pop_admitted(&mut self, idx: usize, slot: u32, adopt: ExactAdopt) -> Admitted {
        let (mut request, sink) = self.waiting.remove(idx).expect("waiting request");
        tessera_engine_settings::metrics::PROMPT.add(request.tokens.len() as u64);
        request.sampling = request.sampling.seeded();
        let guided = request.is_guided();
        let mrope_delta = wire::visual_delta(&request);
        Admitted {
            slot,
            adopt,
            request,
            sink: Some(sink),
            guided,
            mrope_delta,
        }
    }
}

pub(crate) use slots::{cut_picks, verify_rows};
pub(crate) use tessera_engine_hooks::prefill_len;
pub(crate) use tessera_engine_hooks::{retire_finished, retire_from};

/// One active request decoded inside a shared speculative batch.
pub struct ActiveSeq {
    pub slot: u32,
    pub request: Request,
    pub sink: Option<Sink>,
    /// Next target position (prompt length plus emitted tokens).
    pub start: usize,
    /// Where the first reading of its prompt began.
    pub(crate) begun: usize,
    /// Last committed token, verified at row 0 next round.
    pub anchor: u32,
    /// Current round's proposed draft tokens.
    pub drafts: Vec<u32>,
    pub(crate) suffix: SuffixState,
    pub(crate) emitted: usize,
    /// Set on rank 0 when client drops the stream.
    pub cancelled: bool,
    /// Prompt plus emitted tokens for prefix reuse.
    pub history: Vec<u32>,
    pub(crate) sampler: Sampler,
    pub(crate) guided: Option<GuidedSeq>,
    pub(crate) live: Option<tessera_engine_hooks::LiveId>,
}

impl ActiveSeq {
    /// Sends tokens and logprobs, returning any stop and delivered count.
    pub(crate) fn commit_lps(
        &mut self,
        tokens: &[u32],
        lps: &[Option<TokenLogprob>],
        max_ctx: usize,
    ) -> (Option<Reason>, usize) {
        self.sampler.saw(tokens);
        commit_tokens(
            &self.request,
            &mut self.emitted,
            &mut self.cancelled,
            &mut self.sink,
            tokens,
            lps,
            (self.start, max_ctx),
        )
    }
    /// The room for drafts in the next verify.
    pub fn room(&self, max_ctx: usize) -> usize {
        let rem = self.request.max_tokens.saturating_sub(self.emitted);
        let ctx_rem = max_ctx.saturating_sub(self.start);
        rem.saturating_sub(1).min(ctx_rem.saturating_sub(1))
    }

    /// Appends the anchor's row and `k` draft rows.
    pub fn verify(&self, rows: &mut Vec<Row>, k: usize) {
        let block = self.drafts[..k].iter().copied();
        span(
            rows,
            self.slot,
            self.start,
            [self.anchor].into_iter().chain(block),
        );
    }

    /// Current draft IDs with their model and suffix split counts.
    pub(crate) fn draft_spec(&self) -> (&[u32], (usize, usize)) {
        (&self.drafts, self.suffix.draft_split())
    }
}

/// Surviving session state handed from verify to batched MTP draft.
pub(crate) struct DraftJob {
    pub(crate) active_idx: usize,
    pub slot: u32,
    pub(crate) old_start: u32,
    pub(crate) new_start: usize,
    pub(crate) committed: Vec<u32>,
    pub(crate) tap_row_off: usize,
    pub(crate) avail: usize,
}

pub(crate) use tessera_speculate_core::pool::Admitted;

/// MTP state of one prefilling prompt.
pub struct MtpPre {
    pub(crate) mtp_valid: usize,
    pub(crate) phase: PrefillPhase,
    pub(crate) drop_before: usize,
    pub(crate) d_ctx_pos: usize,
    pub(crate) d_buf: Vec<f32>,
    pub(crate) guided: Option<GuidedSeq>,
    pub(crate) sampler: Option<Sampler>,
    pub(crate) emitted: usize,
    pub(crate) cancelled: bool,
    pub(crate) marks: Vec<usize>,
    /// Its place in the order of waiting prompts.
    pub(crate) turn: Option<u64>,
}

pub(crate) type PrefillSeq = Prefill<MtpPre>;

/// MTP state of one decoding answer.
pub struct MtpSlot {
    pub(crate) mode: SeqMode,
    /// Rolling recent DFlash taps for tail promotion.
    pub(crate) d_tail: Vec<f32>,
    /// Rows written into the MTP drafter KV cache.
    pub(crate) mtp_valid: usize,
    /// Draft softmax log-probabilities for the current round.
    pub(crate) draft_lps: Vec<f32>,
    /// Adaptive draft vocab prefix tracker.
    pub(crate) draft_vocab: DraftVocabState,
    /// The next check gives the first token.
    pub(crate) first: bool,
    /// Solo zero-draft skip cooldown state.
    pub(crate) skip: SkipState,
}

pub(crate) type MtpSeq = Slot<MtpSlot>;

/// MTP drafter, optional DFlash peer, and their batch state.
pub struct Mtp<'a> {
    pub(crate) drafter: &'a mut MtpDrafter,
    pub(crate) dual: Option<DualPeer<'a>>,
    pub(crate) depth: usize,
    pub(crate) paused_active: VecDeque<PausedActive>,
    pub(crate) paused_prefill: VecDeque<PausedPrefill>,
    pub(crate) mode: mode::Lone,
    /// Recurrent state checkpoints per slot for exact reuse.
    pub(crate) snaps: SlotSnaps,
    pub(crate) coalesce_cuts: tessera_engine_hooks::CoalesceCuts,
    /// Highest row written per slot for exact-tail retirement.
    pub(crate) peak: Vec<usize>,
    pub(crate) marks: Option<Marks>,
    pub(crate) evicted: Vec<(u32, Vec<u32>)>,
    pub(crate) batch_depth: usize,
    pub(crate) load: Option<LoadDepth>,
    pub(crate) single_timing: StepTiming,
    pub(crate) live_mtp: Vec<usize>,
    pub(crate) late: late::Late,
    pub(crate) starts: join::Starts,
    pub(crate) live_df: Vec<tessera_engine_hooks::LiveDf>,
}

/// Multi-slot continuous-batching MTP and optional DFlash decoder.
pub type BatchMtp<'a> = Round<'a, Mtp<'a>>;

impl<'a> Mtp<'a> {
    pub(crate) fn init(
        target: &'a mut dyn Hooks,
        drafter: &'a mut MtpDrafter,
        mut dual: Option<DualPeer<'a>>,
        depth: usize,
        max_ctx: usize,
        local: Result<(), Error>,
    ) -> Res<(BatchCore<'a>, DualCfg, Self)> {
        let local = local.and_then(|()| match (target.lanes(), drafter.lanes()) {
            (Some(tl), Some(dl))
                if tl.page == dl.page
                    && tl.pages() == dl.pages()
                    && !tl.tiered()
                    && !dl.tiered() =>
            {
                Ok(())
            }
            (None, None) => Ok(()),
            _ => Err(Error::Rows),
        });
        let slots = target.slots().min(drafter.slots());
        crate::batch_dual::check_mtp_pool(target, drafter, depth, dual.as_ref(), local)?;
        if let Some(lanes) = drafter.lanes_mut() {
            lanes.reset();
        }
        let flush = target.answer_flusher();
        drafter.set_after_submit(flush.clone());
        if let Some(p) = &mut dual {
            p.dflash.set_after_submit(flush);
        }
        let spec_len = SpecLen::fixed(depth)
            .with_cost(CostModel::mtp())
            .with_mtp_seeds();
        let cfg = DualCfg::of(spec_len, target.moe_shape());
        let mut core = BatchCore::new(target, slots, max_ctx, true);
        core.visual_reuse = core.target.rank().is_none();
        let draft = Self {
            drafter,
            batch_depth: 0,
            load: dual
                .is_none()
                .then(|| LoadDepth::new(LoadDepth::DEFAULT_PROBE)),
            single_timing: *cfg.spec_len.timing(),
            dual,
            depth,
            paused_active: VecDeque::new(),
            paused_prefill: VecDeque::new(),
            mode: mode::Lone::default(),
            snaps: SlotSnaps::new(slots),
            coalesce_cuts: tessera_engine_hooks::CoalesceCuts::new(slots, |_, _| None),
            peak: vec![0; slots],
            marks: None,
            evicted: Vec::new(),
            live_mtp: vec![0; slots],
            late: late::Late::default(),
            starts: join::Starts::default(),
            live_df: vec![Default::default(); slots],
        };
        Ok((core, cfg, draft))
    }

    pub(crate) fn peer(&self) -> &DualPeer<'a> {
        self.dual.as_ref().expect("dual peer")
    }

    pub(crate) fn peer_mut(&mut self) -> &mut DualPeer<'a> {
        self.dual.as_mut().expect("dual peer")
    }
}

impl<'a> BatchMtp<'a> {
    /// Pairs a multi-slot tapped target engine with its MTP drafter.
    pub fn new(
        target: &'a mut dyn Hooks,
        drafter: &'a mut MtpDrafter,
        depth: usize,
    ) -> Result<Self, Error> {
        let local = if depth == 0 {
            Err(Error::Rows)
        } else {
            match target.tap_width() {
                None => Err(Error::Taps),
                Some(w) if w != drafter.hidden() => Err(Error::Rows),
                Some(_) => Ok(()),
            }
        };
        let max_ctx = target.context().min(drafter.context());
        Mtp::init(target, drafter, None, depth, max_ctx, local).map(Self::of)
    }
}

impl<'a> SlotDraft<'a> for Mtp<'a> {
    type Pre = MtpPre;
    type Slot = MtpSlot;

    fn slots(&self) -> usize {
        self.drafter.slots()
    }
    fn fast(p: &Prefill<MtpPre>) -> bool {
        p.request.fast_greedy() && p.d.guided.is_none()
    }
    fn ttt(&mut self) -> Option<&mut TttState> {
        self.dual.as_mut().map(|p| &mut p.dflash.ttt)
    }
    fn lone(&mut self) -> Option<&mut mode::Lone> {
        Some(&mut self.mode)
    }
    fn load(&mut self) -> Option<&mut LoadDepth> {
        self.load.as_mut()
    }
    fn parked(&self) -> usize {
        self.paused_active.len() + self.paused_prefill.len()
    }
    fn grow_pool(r: &mut BatchMtp<'a>, min_pages: usize, required: bool) -> Res<bool> {
        finish_admit_grow(&mut r.core, r.draft.drafter, min_pages, required)
    }
    fn shrink_pool(r: &mut BatchMtp<'a>) -> Res<()> {
        dual_shrink_pool(&mut r.core, r.draft.drafter)
    }
    fn admit_local(r: &mut BatchMtp<'a>, _busy: bool) -> Res<Vec<Admitted>> {
        if r.has_paused() {
            return Ok(Vec::new());
        }
        if r.draft.dual.is_some() {
            r.core.waiting.retain_mut(|(req, sink)| {
                if req.guide.is_some() || req.min_tokens > 0 {
                    let _ = sink(Event::Done(Reason::Guide));
                    return false;
                }
                true
            });
        }
        r.admit_coalesced()
    }
    fn admit(r: &mut BatchMtp<'a>, admitted: Vec<Admitted>, follower: bool) -> Res<()> {
        if !admitted.is_empty() {
            r.admit_all(admitted, follower)?;
        }
        r.resume_paused()
    }
    fn prefill(r: &mut BatchMtp<'a>) -> Res<usize> {
        if r.prefilling
            .iter()
            .any(|s| s.request.prompt_logprobs.is_some())
        {
            return r.prefill_prompt_lp();
        }
        let phase = &r.prefilling[0].d.phase;
        if !matches!(phase, PrefillPhase::SoloDual | PrefillPhase::Resumed(_))
            && r.can_batch_dflash()
        {
            r.dual_prefill_step()?;
        } else if r.packs() {
            r.packed_step()?;
        } else {
            r.prefill_step()?;
        }
        Ok(0)
    }
    /// Runs one prefill step, unless starting answers go first.
    fn interleave(r: &mut BatchMtp<'a>) -> Res<()> {
        if !r.starts_first() && !r.prefilling.is_empty() {
            r.order_prompts();
            Self::prefill(r)?;
            r.join_ends();
        }
        Ok(())
    }
    fn verify(r: &mut BatchMtp<'a>) -> Res<()> {
        let res = if r.active.len() == 1 && matches!(r.active[0].d.mode, SeqMode::Solo(_)) {
            r.verify_solo()
        } else if r.can_batch_dflash() {
            r.dual_verify_and_draft()
        } else {
            r.verify_and_draft()
        };
        if res.is_err()
            && let Some(kept) = &r.core.kept
        {
            kept.publish();
        }
        res
    }
    fn retire(r: &mut BatchMtp<'a>, s: Slot<MtpSlot>) {
        if s.seq.live.is_some() {
            Self::live_back(r, s);
        } else {
            r.retire_slot(s.seq.slot, s.seq.history, s.d.mtp_valid);
        }
    }
    fn retire_prefill(r: &mut BatchMtp<'a>, p: PrefillSeq) {
        r.retire_prefill(p);
    }
    fn prefill_cancelled(p: &PrefillSeq) -> bool {
        p.d.cancelled
            || p.request.is_cancelled()
            || matches!(&p.d.phase, PrefillPhase::Resumed(r) if r.request.is_cancelled())
    }
    fn catch_up(r: &mut BatchMtp<'a>) -> Res<()> {
        r.write_late()
    }
    fn drop_parked(r: &mut BatchMtp<'a>) {
        r.drop_parked();
    }
    fn hash_order(r: &BatchMtp<'a>, hash: &mut u32) {
        r.hash_starts(hash);
    }
    fn abort(r: &mut BatchMtp<'a>) {
        r.abort_batch();
    }
    fn sync_spec(r: &mut BatchMtp<'a>, spec: SpecLen) {
        r.draft.single_timing = *spec.timing();
        for item in &mut r.active {
            item.spec.sync_timing(&r.draft.single_timing);
        }
        r.cfg.apply_spec_len(spec);
    }
    fn take_timing(r: &mut BatchMtp<'a>) -> Option<(u32, f64)> {
        r.take_round_ms()
    }
    fn timing(r: &mut BatchMtp<'a>, timing: Option<(u32, f64)>) {
        r.fold_round_ms(timing);
    }
}

impl MtpSlot {
    pub(crate) fn new(mtp_valid: usize) -> Self {
        Self {
            mode: SeqMode::Shared,
            d_tail: Vec::new(),
            mtp_valid,
            draft_lps: Vec::new(),
            draft_vocab: DraftVocabState::default(),
            first: false,
            skip: SkipState::default(),
        }
    }
}

impl BatchMtp<'_> {
    /// Seats a decoding answer with its MTP state.
    pub(crate) fn seat(&self, seq: ActiveSeq, spec: SpecLen, d: MtpSlot) -> MtpSeq {
        let rates = self.cfg.adaptive.new_slot();
        Slot {
            seq,
            spec,
            rates,
            d,
        }
    }

    /// Builds a prefilled answer. True when it ended.
    pub(crate) fn accept_mtp(
        &mut self,
        p: PrefillSeq,
        sampler: Sampler,
        anchor: (u32, Option<TokenLogprob>),
    ) -> (MtpSeq, MtpPre, bool) {
        let core = &mut self.core;
        let (mut act, ended) = core.accept_prefill(p.slot, p.request, p.sink, sampler, anchor);
        act.begun = p.start_pos;
        act.history.push(act.anchor);
        let d = MtpSlot::new(p.d.mtp_valid);
        (self.seat(act, SpecLen::fixed(1), d), p.d, ended)
    }

    /// Advances the head prefilling sequence by one chunk.
    pub(crate) fn prefill_step(&mut self) -> Result<(), Error> {
        let seq = self.prefilling.pop_front().expect("prefill seq");
        let slot = seq.slot;
        let res = self.run_prefill_seq(seq);
        let res = sync_adopt(self.core.target, res);
        if res.is_err()
            && !self.prefilling.iter().any(|s| s.slot == slot)
            && !self.active.iter().any(|s| s.seq.slot == slot)
        {
            self.drop_prefill_slot(slot);
        }
        res
    }

    fn run_prefill_seq(&mut self, mut seq: PrefillSeq) -> Result<(), Error> {
        match seq.d.phase {
            PrefillPhase::Resumed(_) => return self.prefill_resumed_step(seq),
            PrefillPhase::Sliced(_) => return self.resume_slice(seq),
            PrefillPhase::Fresh | PrefillPhase::SoloDual => {}
        }
        let (n, pos0) = (seq.request.tokens.len(), seq.pos);
        let len = self.prompt_piece((n, seq.start_pos, pos0), Mtp::fast(&seq));
        let len = coalesce_len(&self.draft.coalesce_cuts[seq.slot as usize], pos0, len);
        let len = self.pad_cut(mark_len(&seq.d.marks, pos0, len));
        self.draft.starts.fed(len);
        let dual_widths = self.draft.dual.as_ref().map(|p| (p.d_width, p.m_width));
        let mut rows = Vec::with_capacity(len);
        span(
            &mut rows,
            seq.slot,
            pos0,
            seq.request.tokens[pos0..pos0 + len].iter().copied(),
        );
        loop {
            match self.ensure_pages(&rows) {
                Ok(()) => break,
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if self.preempt_other(false) => {}
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if !self.active.is_empty() => {
                    self.pause_prefill_seq(seq);
                    return Ok(());
                }
                Err(e) => {
                    if matches!(
                        e,
                        Error::Kept(tessera_kv::Error::NoRoom(_) | tessera_kv::Error::TierFull)
                    ) {
                        self.prefilling.push_front(seq);
                    }
                    return Err(e);
                }
            }
        }
        if pos0 + len < n {
            if dual_widths.is_none() {
                let sliced = self.start_slice(&mut seq, &rows, pos0, len);
                if sync_adopt(self.core.target, sliced)? {
                    self.prefilling.push_front(seq);
                    return Ok(());
                }
            }
            if self.core.target.has_ple()
                && self.active.is_empty()
                && !self
                    .prefilling
                    .iter()
                    .any(|s| s.request.prompt_logprobs.is_some())
            {
                let next_pos = pos0 + len;
                let nlen = self.prompt_piece((n, seq.start_pos, next_pos), Mtp::fast(&seq));
                let nlen =
                    coalesce_len(&self.draft.coalesce_cuts[seq.slot as usize], next_pos, nlen);
                let nlen = self.pad_cut(mark_len(&seq.d.marks, next_pos, nlen));
                if nlen > 0 {
                    let mut next = Vec::with_capacity(nlen);
                    span(
                        &mut next,
                        seq.slot,
                        next_pos,
                        seq.request.tokens[next_pos..next_pos + nlen]
                            .iter()
                            .copied(),
                    );
                    self.core.target.hint_ple_linear(next);
                }
            }
            let taps = self.core.target.step_taps_only(&rows);
            let taps = sync_adopt(self.core.target, taps)?;
            let shifted = &seq.request.tokens[pos0 + 1..pos0 + len + 1];
            if let Some((d_w, m_w)) = dual_widths {
                let end = pos0 + len;
                let pre = &mut seq.d;
                if matches!(pre.phase, PrefillPhase::SoloDual) && end > pre.drop_before {
                    let split = self.split_dual_taps(taps, len);
                    let (dt, mt) = sync_adopt(self.core.target, split)?;
                    if let Some(peer) = self.draft.dual.as_mut() {
                        if (n - pre.drop_before) + peer.block <= peer.dflash.context() {
                            let skip = pre.drop_before.saturating_sub(pos0);
                            let (d_end, d_pos) =
                                (end - pre.drop_before, pos0 + skip - pre.drop_before);
                            let d_slot = if peer.dflash.slots() > 1 { seq.slot } else { 0 };
                            let ing = peer.dflash.ingest_prefill_taps_synced(
                                self.core.target,
                                d_slot,
                                seq.request.tokens[end],
                                d_end,
                                d_pos,
                                TapsIn::Host(&dt[skip * d_w..]),
                            );
                            sync_adopt(self.core.target, ing)?;
                            pre.d_ctx_pos = d_end;
                        }
                        peer.push_rows(&mut pre.d_buf, &dt, 0, len);
                    }
                    let ran = self.draft.drafter.run_taps(
                        self.core.target,
                        (seq.slot, pos0 as u32),
                        shifted,
                        TapsIn::Host(&mt),
                        Wants::NONE,
                        true,
                    );
                    sync_adopt(self.core.target, ran)?;
                } else {
                    let tail = self.prefill_tail(&mut pre.d_buf, &taps, len);
                    sync_adopt(self.core.target, tail)?;
                    let ran = self.run_mtp_prefill_chunk(
                        seq.slot,
                        pos0 as u32,
                        shifted,
                        &taps,
                        0,
                        (d_w, m_w),
                    );
                    sync_adopt(self.core.target, ran)?;
                }
                seq.d.mtp_valid = end;
                seq.pos = end;
            } else {
                let done = self.finish_chunk(&mut seq, pos0, len, taps);
                sync_adopt(self.core.target, done)?;
            }
            self.prefilling.push_front(seq);
            return Ok(());
        }
        if seq.d.guided.is_some() {
            return self.finish_guided_prefill(seq, &rows, pos0, n);
        }
        let sampler = Sampler::of(&seq.request).with_residual(self.core.residual_verify);
        let (slot, mut sampler) = (seq.slot, sampler);
        let picked = self
            .core
            .target
            .pick_anchor(&rows, &mut sampler, seq.request.logprobs);
        let (anchor, lp, taps) = sync_adopt(self.core.target, picked)?;
        agree_sums_u32s(self.core.target, &[anchor])?;
        let (mut act, mut pre, ended) = self.accept_mtp(seq, sampler, (anchor, lp));
        let mut shifted = act.seq.request.tokens[pos0 + 1..].to_vec();
        shifted.push(act.seq.anchor);
        if ended {
            let wf = self.write_final(&mut act, pos0, &shifted, &taps);
            sync_adopt(self.core.target, wf)?;
            self.retire_slot(slot, act.seq.history, act.d.mtp_valid);
            return Ok(());
        }
        let exact = self.exact();
        let saved = (self.draft.snaps).save(exact, self.core.target, slot, (n, n));
        sync_adopt(self.core.target, saved)?;
        self.fresh_drafts(&mut act);
        if matches!(pre.phase, PrefillPhase::SoloDual) {
            let split = self.split_dual_taps(taps, len);
            let (dt, mt) = sync_adopt(self.core.target, split)?;
            let skip = pre.drop_before.saturating_sub(pos0);
            let d_pending = dt[skip * dual_widths.expect("dual widths").0..].to_vec();
            let selector = self.draft.peer().selector.fresh();
            let solo = DualState::new(
                selector,
                (pre.drop_before, pre.d_ctx_pos, d_pending),
                (pos0 as u32, shifted, mt),
            );
            act.d.mode = pre.phase.decode(SeqMode::Solo(Box::new(solo)));
            self.active.push(act);
            let idx = self.active.len() - 1;
            let drafted = self.solo_draft(idx);
            if let Err(e) = sync_adopt(self.core.target, drafted) {
                self.active.pop();
                return Err(e);
            }
            return Ok(());
        }
        act.d.mode = pre.phase.decode(SeqMode::Shared);
        let tail = self.prefill_tail(&mut pre.d_buf, &taps, len);
        sync_adopt(self.core.target, tail)?;
        let drafted = self.draft_prefill_final(&mut act, pos0, n, shifted, taps);
        sync_adopt(self.core.target, drafted)?;
        debug_assert!(
            self.core.draft_off || act.seq.room(self.core.max_ctx) == 0 || act.d.mtp_valid == n
        );
        act.d.d_tail = pre.d_buf;
        self.active.push(act);
        Ok(())
    }

    fn verify_and_draft(&mut self) -> Result<(), Error> {
        if self.active.iter().any(|s| s.seq.guided.is_some()) {
            return self.verify_and_draft_guided();
        }
        let mark = self.mark();
        self.agree_drafts()?;
        self.fit_suffix_rows();
        let (rows, spans, mut picks) = loop {
            let (rows, spans, picks) = verify_rows(&self.active, self.core.max_ctx, |s| &s.seq);
            match self.ensure_pages(&rows) {
                Ok(()) => break (rows, spans, picks),
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if self.trim_suffix_drafts() => {
                    continue;
                }
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if self.preempt_other(false) => {
                    continue;
                }
                Err(e) => return Err(e),
            }
        };
        cut_picks(self.core.target, &self.active, &spans, &mut picks, |s| {
            &s.seq
        });
        self.note_kind(depth::kind_of(&picks));
        let held = self.load_on();
        let drafted = spans.iter().any(|&(_, k)| k > 0);
        let (stored, peek) = self.stores(!drafted, drafted);
        let step = self.step_verify_batch(&rows, &picks, peek);
        let (mut out, raw_taps) = sync_adopt(self.core.target, step)?;
        let rule = self.keep_rule(stored);
        let mut checked = Vec::with_capacity(spans.len());
        for (s, &(off, k)) in self.active.iter_mut().zip(&spans) {
            let Slot { seq, spec, d, .. } = s;
            let ctx = (self.core.max_ctx, &mut self.core.hash);
            let v = seq.verified((off, k), &mut out, ctx, rule);
            spec.note_check(spans.len(), rows.len(), v.accepted + 1);
            let next_avail = self.draft.depth.min(seq.room(self.core.max_ctx));
            if k > 0 {
                let (mk, ma) = seq.suffix.observe(k, v.accepted);
                let lp = (mk > 0 && !d.draft_lps.is_empty()).then_some(d.draft_lps.as_slice());
                spec.observe_held(mk, ma, lp, held);
                d.draft_lps.clear();
                d.skip.step(SkipEvent::Verified(spec, next_avail, mk, ma));
            } else {
                seq.suffix.reset_round();
                d.draft_lps.clear();
                d.skip.step(SkipEvent::Verified(spec, next_avail, 0, 0));
            }
            checked.push(v);
        }
        self.agree_check(&mut checked)?;
        let mut round = MtpRound::new(self.active.len(), rows.len(), false);
        for (i, v) in checked.into_iter().enumerate() {
            let seq = &self.active[i].seq;
            if seq.live.is_some() {
                let tap = (v.keep_n > 0).then_some((
                    &raw_taps,
                    v.off + v.keep_n - 1,
                    self.draft.tap_width(),
                ));
                self.core
                    .note_live_verify(seq.slot, v.old_start + 1 + v.k, tap)?;
            }
            self.route_verified(i, v, true, &mut round);
        }
        self.finish_round(
            round,
            (mark, peek, drafted),
            raw_taps,
            (rows.len(), spans.len()),
        )
    }

    /// Commits kept rows, writes MTP rows, drafts survivors, and retires.
    fn finish_round(
        &mut self,
        mut round: MtpRound,
        (mark, peek, has_spec): (depth::Mark, bool, bool),
        mut raw_taps: TapsBuf,
        (rows, streams): (usize, usize),
    ) -> Result<(), Error> {
        let survivors = round.finished.iter().filter(|&&f| !f).count();
        let (depths, hold) = self.depths_for(&round.jobs, survivors);
        let left = self.leave_rows(&mut round, (&depths, survivors), &raw_taps)?;
        let MtpRound {
            mut jobs,
            finished,
            keep,
            ends,
            flush,
            ..
        } = round;
        if peek {
            let kept = self.core.target.commit_rows(&keep);
            sync_adopt(self.core.target, kept)?;
        }
        let verify_ms = mark.0.elapsed().as_secs_f64() * 1e3;
        let verify_cold = self.core.target.runner().cold_events() != mark.2;
        if has_spec && crate::is_lead(&*self.core.target) {
            SpecStats::record_verify_ms(verify_ms);
        }
        self.open_ends(&finished)?;
        if !left || survivors < finished.len() {
            self.write_late()?;
        }
        self.write_ends(ends, &raw_taps)?;
        if !flush.is_empty() {
            self.flush_mtp_active(&flush, &raw_taps)?;
        }
        let flight = mode::Flight {
            active: survivors,
            prefilling: self.prefilling.len(),
        };
        let promote = jobs.len() == 1
            && self.draft.dual.as_ref().is_some_and(|p| {
                let seq = &self.active[jobs[0].active_idx].seq;
                let left = seq.request.max_tokens.saturating_sub(seq.emitted);
                seq.start + p.block <= self.core.max_ctx && self.draft.mode.promote(flight, left)
            });
        let (mut draft_ms, mut kept_any) = (left.then_some(0.0), false);
        let mut drafted_depths = depths.clone();
        if promote {
            let job = jobs.remove(0);
            let sp = self.split_dual_taps(raw_taps, rows);
            let (d_all, m_all) = sync_adopt(self.core.target, sp)?;
            let peer = self.draft.peer();
            let seq = &mut self.active[job.active_idx];
            peer.push_rows(
                &mut seq.d.d_tail,
                &d_all,
                job.tap_row_off,
                job.committed.len(),
            );
            let pr = self.promote_solo(job, &m_all);
            sync_adopt(self.core.target, pr)?;
        } else if !jobs.is_empty() {
            let d_cold0 = (
                self.draft.drafter.cold_events(),
                self.core.target.runner().cold_events(),
            );
            let ds = self.draft_surviving(&jobs, &mut raw_taps, rows, survivors, &depths, hold);
            let (dms, exec_d, kept) = sync_adopt(self.core.target, ds)?;
            let d_cold = (
                self.draft.drafter.cold_events(),
                self.core.target.runner().cold_events(),
            ) != d_cold0;
            draft_ms = (!d_cold).then_some(dms);
            drafted_depths = exec_d;
            kept_any = kept;
        }
        self.time_split_round(
            mark,
            (verify_ms, rows, streams, peek, verify_cold),
            &drafted_depths,
            kept_any,
            draft_ms,
        );
        for s in retire_finished(&mut self.active, &finished) {
            Mtp::retire(self, s);
        }
        Ok(())
    }
}

#[cfg(test)]
mod ring_test;
