//! Draws from a row's best logits, as from all.

use super::plan::WalkPlan;
use super::{Sampler, Weights, fixed, fixed_scale, weight};
use crate::{Allowed, Edit, Request, TokenLogprob};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::ops::{Deref, DerefMut};
use std::sync::{Mutex, PoisonError};
use tessera_run::{Best, CutRow};

#[cfg(test)]
mod cut_test;

/// Rows kept for reuse. Fresh pages cost more.
static SPARE: Mutex<Spare> = Mutex::new(Spare::new(64 << 20));

/// Unused rows by length, within `most` bytes.
struct Spare {
    rows: BTreeMap<usize, Vec<Vec<f32>>>,
    bytes: usize,
    most: usize,
}

impl Spare {
    const fn new(most: usize) -> Self {
        Self {
            rows: BTreeMap::new(),
            bytes: 0,
            most,
        }
    }

    fn size(row: &Vec<f32>) -> usize {
        row.capacity() * size_of::<f32>()
    }

    /// A stale row of `len` floats.
    fn take(&mut self, len: usize) -> Option<Vec<f32>> {
        let row = self.rows.get_mut(&len)?.pop()?;
        self.bytes -= Self::size(&row);
        Some(row)
    }

    /// Keeps `row` if it fits. Other lengths make room.
    fn give(&mut self, row: Vec<f32>) {
        let (len, size) = (row.len(), Self::size(&row));
        if len == 0 || size > self.most {
            return;
        }
        if self.bytes + size > self.most {
            self.rows.retain(|&l, _| l == len);
            self.bytes = self.rows.values().flatten().map(Self::size).sum();
        }
        if self.bytes + size <= self.most {
            self.bytes += size;
            self.rows.entry(len).or_default().push(row);
        }
    }
}

/// One row of floats. Its memory is reused.
#[derive(Debug, PartialEq)]
pub struct Floats(Vec<f32>);

impl Floats {
    /// A row of `len` stale floats, to be filled.
    pub fn stale(len: usize) -> Self {
        let mut spare = SPARE.lock().unwrap_or_else(PoisonError::into_inner);
        let row = spare.take(len);
        drop(spare);
        Self(row.unwrap_or_else(|| vec![0.0; len]))
    }
}

impl From<Vec<f32>> for Floats {
    fn from(row: Vec<f32>) -> Self {
        Self(row)
    }
}

impl Clone for Floats {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl Drop for Floats {
    fn drop(&mut self) {
        let mut spare = SPARE.lock().unwrap_or_else(PoisonError::into_inner);
        spare.give(std::mem::take(&mut self.0));
    }
}

impl Deref for Floats {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        &self.0
    }
}

impl DerefMut for Floats {
    fn deref_mut(&mut self) -> &mut [f32] {
        &mut self.0
    }
}

/// Rounding room between a draw's reach and the bar.
const SLACK: f32 = 1.0 / 64.0;

/// An ask that owns its mask.
pub type Ask = AskFrom<'static>;

/// One pick's needs of its row for an exact draw.
#[derive(Clone, Debug, PartialEq)]
pub struct AskFrom<'a> {
    /// The best logits to cut to, if any.
    keep: u32,
    /// Or logits this near the best. Neither reads all.
    drop: f32,
    /// Allowed logits that settle the draw.
    need: usize,
    temp: f32,
    min_p: f32,
    /// Borrowed where it can. A mask spans the vocabulary.
    allowed: Option<Cow<'a, Allowed>>,
}

impl AskFrom<'_> {
    /// Asks for every logit.
    pub const WHOLE: Self = Self {
        keep: 0,
        drop: f32::INFINITY,
        need: 0,
        temp: 0.0,
        min_p: 0.0,
        allowed: None,
    };

    /// Asks for the likeliest token alone.
    pub const TOP: Self = Self {
        keep: 1,
        need: 1,
        ..Self::WHOLE
    };

    /// Asks for the `k` likeliest tokens.
    pub fn likeliest(k: usize) -> Self {
        Self {
            keep: k as u32,
            need: k,
            ..Self::WHOLE
        }
    }

    /// Whether every logit is asked for.
    pub fn whole(&self) -> bool {
        self.keep == 0 && self.drop == f32::INFINITY
    }

    /// The cut that answers this for `row`, if one can.
    pub fn cut(&self, row: u32) -> Option<CutRow> {
        let (keep, drop) = (self.keep, self.drop);
        (!self.whole()).then_some(CutRow { row, keep, drop })
    }

    /// `cut` for some columns of the row, never open ended.
    pub fn part_cut(&self, row: u32, most: usize) -> Option<CutRow> {
        let cut = self.cut(row)?;
        // Their own best may lie far below the row's.
        let keep = if cut.keep == 0 {
            3 * most as u32
        } else {
            cut.keep
        };
        Some(CutRow { keep, ..cut })
    }

    /// Whether the draw takes only some ids.
    pub fn masked(&self) -> bool {
        masked(self.allowed.as_deref())
    }

    /// Whether `best` draws what its `vocab` wide row draws.
    pub fn fits(&self, best: &Best, vocab: usize) -> bool {
        let all = &best.logits;
        // Zeros of both signs tie on the host alone.
        if all.iter().any(|c| c.1 == 0.0 || !c.1.is_finite()) {
            return false;
        }
        let allowed = self.allowed.as_deref();
        // A lone id must be finite to be picked.
        if let Some(Allowed::One(id)) = allowed {
            return all.iter().any(|c| c.0 == *id);
        }
        let held = all.iter().filter(|c| holds(allowed, c.0)).map(|c| c.1);
        let (n, max) = held.fold((0, f32::NEG_INFINITY), |(n, m), v| (n + 1, v.max(m)));
        // All a top k takes, or all that is allowed.
        if n > 0 && (n >= self.need || Some(n) == size(allowed, vocab)) {
            return true;
        }
        // Or every logit a draw can reach.
        n > 0 && floor_at(self.min_p, max, self.temp) > best.bar
    }
}

fn masked(allowed: Option<&Allowed>) -> bool {
    matches!(allowed, Some(Allowed::Few(_) | Allowed::Bits(_)))
}

/// Whether a whole row's scan reads `id` under `allowed`.
fn holds(allowed: Option<&Allowed>, id: u32) -> bool {
    match allowed {
        Some(set) => set.allows(id),
        None => true,
    }
}

/// The ids a listed set holds of `vocab`.
fn size(allowed: Option<&Allowed>, vocab: usize) -> Option<usize> {
    match allowed {
        Some(Allowed::Few(ids)) => Some(ids.len()),
        // Ids past a short mask are allowed.
        Some(Allowed::Bits(bits)) if bits.len() * 32 >= vocab => {
            Some(bits.iter().map(|w| w.count_ones() as usize).sum())
        }
        _ => None,
    }
}

/// The least logit a draw can take, `max` the best.
fn floor_at(min_p: f32, max: f32, temp: f32) -> f32 {
    let floor = max - 20.0 * temp;
    match min_p > 0.0 {
        true => floor.max(max + temp * min_p.ln()),
        false => floor,
    }
}

/// The host's reads of one verify row.
#[derive(Clone, Debug, PartialEq)]
pub enum RowRead {
    /// At least the asked best finite logits.
    Best(Best),
    /// Every logit, where a cut cannot answer.
    Full(Floats),
}

impl RowRead {
    /// The first `n` rows of host logits, read whole.
    pub fn whole(all: &[f32], vocab: usize, n: usize) -> Vec<Self> {
        let rows = all.chunks(vocab).take(n);
        rows.map(|r| Self::Full(r.to_vec().into())).collect()
    }

    fn source(&mut self, vocab: usize) -> Source<'_> {
        match self {
            Self::Best(best) => Source::Best(&best.logits, vocab),
            Self::Full(all) => Source::Full(all),
        }
    }
}

/// Rows' logits: all in one read, or row by row.
#[derive(Debug)]
pub enum RowReads {
    All(Vec<f32>),
    Each(Vec<RowRead>),
}

impl RowReads {
    /// Row `k`'s weights, and its logprobs drawn at `unit`.
    pub fn weigh(
        &mut self,
        (k, vocab): (usize, usize),
        sampler: &Sampler,
        (allowed, edits): (Option<&Allowed>, &[Edit]),
        (unit, top_n): (f32, Option<usize>),
    ) -> (Weights, Option<TokenLogprob>) {
        let mut row = self.row(k, vocab);
        let w = sampler.weights_from(sampler.active_temp(), &mut row, allowed, edits);
        let lp = match (top_n, row) {
            (Some(n), Source::Full(row)) => Some(TokenLogprob::drawn(&w, unit, row, n)),
            _ => None,
        };
        (w, lp)
    }

    fn row(&mut self, k: usize, vocab: usize) -> Source<'_> {
        match self {
            Self::All(all) => Source::Full(&mut all[k * vocab..(k + 1) * vocab]),
            Self::Each(rows) => rows[k].source(vocab),
        }
    }
}

/// One row's logits: all, or a cut and the vocabulary.
pub(super) enum Source<'a> {
    Full(&'a mut [f32]),
    Best(&'a [(u32, f32)], usize),
}

impl Sampler {
    /// The needs of each row past `drafts` for exact draws.
    pub fn cuts(&self, request: &Request, drafts: &[u32], most: usize) -> Vec<Ask> {
        let whole = request.logprobs.is_some() || self.gumbel.is_some() || most == 0;
        let (mut think, mut phase) = (self.think, self.think_phase);
        let mut out = Vec::with_capacity(drafts.len() + 1);
        for r in 0..=drafts.len() {
            let temp = self.cfg.temp_for(phase.is_some_and(|(_, s)| s.inside));
            let limited = think.and_then(|(l, t)| l.narrow(t, None, None, &self.stop));
            out.push(match whole {
                true => Ask::WHOLE,
                false => self.ask(temp, limited.map(Cow::Owned), most),
            });
            if let Some(&d) = drafts.get(r) {
                think.iter_mut().for_each(|(l, t)| *t = l.after(*t, d));
                phase.iter_mut().for_each(|(p, s)| *s = p.after(*s, d));
            }
        }
        out
    }

    /// Verifies `drafts` against the read rows, as `verify` does.
    pub fn verify_kept(
        &mut self,
        drafts: &[u32],
        rows: &mut [RowRead],
        vocab: usize,
    ) -> (usize, u32) {
        let rows = rows.iter_mut().map(|row| row.source(vocab));
        self.verify_from(drafts, rows, &[], 0)
    }

    /// `verify_kept`, with each token's logprobs. Cut rows have none.
    pub fn verify_kept_lps(
        &mut self,
        drafts: &[u32],
        rows: &mut [RowRead],
        vocab: usize,
        top_n: Option<usize>,
    ) -> (usize, u32, Vec<Option<TokenLogprob>>) {
        let (acc, bonus) = self.verify_kept(drafts, rows, vocab);
        let Some(top) = top_n else {
            return (acc, bonus, Vec::new());
        };
        // One entry a token, or later ones shift.
        let tokens = drafts[..acc].iter().chain([&bonus]).zip(rows);
        let lp = |(&id, row): (&u32, &mut RowRead)| match row {
            RowRead::Full(row) => Some(TokenLogprob::scored(row, id, top)),
            RowRead::Best(_) => None,
        };
        (acc, bonus, tokens.map(lp).collect())
    }

    /// `verify_plan_lps` against rows read whole or cut.
    pub fn verify_plan_kept(
        &mut self,
        plan: &WalkPlan,
        fixed: usize,
        hold: (&[u32], usize),
        rows: &mut [RowRead],
        vocab: usize,
        top_n: Option<usize>,
    ) -> (usize, u32, Vec<Option<TokenLogprob>>) {
        let rows = rows.iter_mut().map(|row| row.source(vocab));
        self.verify_plan_from(plan, fixed, hold, rows, vocab, top_n)
    }

    /// The needs of each pick. `whole` ones need every logit.
    pub fn asks(
        &self,
        plan: &WalkPlan,
        fixed: usize,
        hold: (&[u32], usize),
        (vocab, most): (usize, usize),
        whole: bool,
    ) -> Vec<Ask> {
        let (n, words) = (plan.tokens.len(), Some(vocab.div_ceil(32)));
        let whole = whole || most == 0 || self.gumbel.is_some();
        let (mut ahead, mut phase) = (self.think, self.think_phase);
        let mut out = Vec::with_capacity(n + 1);
        for i in 0..=n {
            let forced = i < n && plan.forced[i];
            if !forced && whole {
                out.push(Ask::WHOLE);
            } else if !forced {
                let (allowed, edits) = &plan.rules[i];
                let left = hold.1.saturating_sub(i.saturating_sub(fixed));
                let limited = self.narrow_then_ban(ahead, Some(allowed), hold.0, left, words);
                let temp = self.cfg.temp_for(phase.is_some_and(|(_, s)| s.inside));
                out.push(match edits.is_empty() {
                    true => self.ask(temp, limited.map(Cow::Owned), most),
                    false => Ask::WHOLE,
                });
            }
            if i < n && (!forced || i >= fixed) {
                let d = plan.tokens[i];
                ahead.iter_mut().for_each(|(l, t)| *t = l.after(*t, d));
                phase.iter_mut().for_each(|(p, s)| *s = p.after(*s, d));
            }
        }
        out
    }

    /// The next pick's needs, drawn from `allowed`.
    pub fn next_ask<'a>(&self, allowed: Option<&'a Allowed>, most: usize) -> AskFrom<'a> {
        match most == 0 || self.gumbel.is_some() {
            true => AskFrom::WHOLE,
            false => self.ask(self.active_temp(), allowed.map(Cow::Borrowed), most),
        }
    }

    pub(super) fn ask<'a>(
        &self,
        temp: f32,
        allowed: Option<Cow<'a, Allowed>>,
        most: usize,
    ) -> AskFrom<'a> {
        let (min_p, top_k) = (self.cfg.min_p, self.cfg.top_k);
        let need = match (temp <= 0.0, top_k) {
            _ if !temp.is_finite() => return AskFrom::WHOLE,
            (true, _) => 1,
            // The counts leave it open. The floor decides.
            (false, 0) => usize::MAX,
            (false, k) => k,
        };
        let banned = match allowed.as_deref() {
            Some(Allowed::Except(ids)) => ids.len(),
            _ => 0,
        };
        let keep = need.saturating_add(banned);
        let counted = keep <= most;
        let (keep, drop) = match masked(allowed.as_deref()) {
            // Only a top k or min-p bounds a draw.
            _ if !counted && (temp <= 0.0 || min_p <= 0.0) => return AskFrom::WHOLE,
            // Unlisted logits may rank first, so cut to most.
            true => (most, f32::INFINITY),
            false if counted => (keep, f32::INFINITY),
            false => (0, SLACK - floor_at(min_p, 0.0, temp)),
        };
        AskFrom {
            keep: keep as u32,
            drop,
            need,
            temp,
            min_p,
            allowed,
        }
    }

    /// `weights_with_temp` of a whole row, from its `best`.
    pub(super) fn weights_of_best(
        &self,
        temp: f32,
        (best, vocab): (&[(u32, f32)], usize),
        allowed: Option<&Allowed>,
    ) -> Weights {
        if let Some(Allowed::One(id)) = allowed {
            return Weights::one(*id);
        }
        let mut cands = best.to_vec();
        cands.retain(|c| holds(allowed, c.0));
        cands.sort_unstable_by_key(|c| c.0);
        let max = cands.iter().fold(f32::NEG_INFINITY, |m, c| m.max(c.1));
        // Ids go up, so the first at the top wins.
        let top = cands.iter().find(|c| c.1 == max).map_or(0, |c| c.0);
        if temp <= 0.0 {
            return Weights::one(top);
        }
        let floor = self.floor(max, temp);
        cands.retain(|c| c.1 >= floor);
        if cands.is_empty() {
            return Weights::one(top);
        }
        self.weigh(cands, (max, temp), vocab)
    }

    /// The least logit within reach of a draw at `temp`.
    pub(super) fn floor(&self, max: f32, temp: f32) -> f32 {
        floor_at(self.cfg.min_p, max, temp)
    }

    /// The filtered weights of `cands`, in id order.
    pub(super) fn weigh(
        &self,
        mut cands: Vec<(u32, f32)>,
        (max, temp): (f32, f32),
        vocab: usize,
    ) -> Weights {
        let scale = fixed_scale(vocab);
        let fix = |v: f32| fixed(weight(v, max, temp), scale);
        super::filter_top(&mut cands, self.cfg.top_k, self.cfg.top_p, fix);
        for c in &mut cands {
            c.1 = weight(c.1, max, temp);
        }
        Weights::ordered(cands, scale)
    }
}
