//! Draft depth from measured round times.

use super::timed::Timed;
use super::{MAX_K, SpecLen, StepTiming};
use std::collections::BTreeMap;
use tessera_engine_hooks::{mtp_row_bucket, row_bucket};

/// Wire tag bit for verify-bucket timing observations.
pub(super) const VERIFY_TAG: u32 = 1 << 30;
/// Wire tag bit for draft-step timing observations.
pub(super) const DRAFT_TAG: u32 = 1 << 31;

/// Decoded wire tag from `SlotDraft::take_timing`.
pub(super) enum SplitTag {
    /// Combined single-slot verify and draft sample.
    Both(u32),
    /// Drafter-only timing sample.
    Draft,
    /// Verify-only timing sample.
    Verify(u32),
    /// Untagged combined round timing sample.
    Raw(u32),
}

/// Decodes a `VERIFY_TAG` or `DRAFT_TAG` packed key.
pub(super) fn split_tag(key: u32) -> SplitTag {
    match (key & VERIFY_TAG != 0, key & DRAFT_TAG != 0) {
        (true, true) => SplitTag::Both(key & !(VERIFY_TAG | DRAFT_TAG)),
        (false, true) => SplitTag::Draft,
        (true, false) => SplitTag::Verify(key & !VERIFY_TAG),
        (false, false) => SplitTag::Raw(key),
    }
}
/// Whether `tag` was packed by `StepTiming::pack_single` rather than `LoadDepth`.
pub fn is_single_timing_tag(tag: u32) -> bool {
    let both = VERIFY_TAG | DRAFT_TAG;
    (tag & both) == both || ((tag & VERIFY_TAG) != 0 && ((tag & !VERIFY_TAG) >> 16) == 0)
}
/// Wire tag bit for verify-only multi-slot batch timing.
const BATCH_VERIFY_TAG: u32 = 1 << 29;
/// Wire tag bit for split multi-slot batch timing.
const BATCH_SPLIT_TAG: u32 = 1 << 28;
/// Wire tag bit for wide (`256..=4095` rows) split batch timing.
const BATCH_WIDE_TAG: u32 = 1 << 27;
const MAX_BATCH_DRAFT_US: u32 = (1 << 20) - 1;
const WIDE_DRAFT_TICK_US: f64 = 16.0;
const MAX_WIDE_TICKS: u32 = (1 << 15) - 1;

impl StepTiming {
    /// Packs a multi-slot batch timing sample for `BatchAdaptive`.
    pub fn pack_batch(any_draft: bool, rows: usize, verify_ms: f64, draft_ms: f64) -> (u32, f64) {
        if !any_draft {
            return (BATCH_VERIFY_TAG | (rows as u32 & 0x07FF_FFFF), verify_ms);
        }
        let us = (draft_ms * 1000.0).round();
        if rows <= 0xFF && (1.0..=MAX_BATCH_DRAFT_US as f64).contains(&us) {
            return (
                BATCH_SPLIT_TAG | ((us as u32) << 8) | rows as u32,
                verify_ms,
            );
        }
        let ticks = (us / WIDE_DRAFT_TICK_US).round();
        if rows <= 0xFFF && (1.0..=MAX_WIDE_TICKS as f64).contains(&ticks) {
            return (
                BATCH_WIDE_TAG | ((ticks as u32) << 12) | rows as u32,
                verify_ms,
            );
        }
        (rows as u32 & 0x07FF_FFFF, verify_ms + draft_ms)
    }

    /// Decodes a multi-slot batch timing tag without mutating single-slot curves.
    pub fn unpack_batch(tag: u32, ms: f64) -> Option<(usize, f64, Option<f64>, bool)> {
        if (tag & (VERIFY_TAG | DRAFT_TAG)) != 0 {
            return None;
        }
        if (tag & BATCH_VERIFY_TAG) != 0 {
            return Some(((tag & !BATCH_VERIFY_TAG) as usize, ms, None, false));
        }
        if (tag & BATCH_SPLIT_TAG) != 0 {
            let raw = tag & !BATCH_SPLIT_TAG;
            let (rows, dm) = ((raw & 0xFF) as usize, (raw >> 8) as f64 / 1000.0);
            return Some((rows, ms + dm, Some(dm), true));
        }
        if (tag & BATCH_WIDE_TAG) != 0 {
            let raw = tag & !BATCH_WIDE_TAG;
            let rows = (raw & 0xFFF) as usize;
            let dm = ((raw >> 12) as f64 * WIDE_DRAFT_TICK_US) / 1000.0;
            return Some((rows, ms + dm, Some(dm), true));
        }
        Some((tag as usize, ms, None, true))
    }
}

/// Consecutive zero-draft rounds before one re-probe.
const REPROBE_SKIPS: u16 = 24;
/// Gain threshold before dropping an eligible slot to zero.
const ZERO_HYSTERESIS: f64 = 1.03;
/// Share of its last time a depth may take now.
const HOPE: f64 = 0.85;
/// Rounds between the first two times of a check size.
const TWICE_GAP: u64 = 16;
/// Rounds that may ask for one untimed size.
const TRIES: u8 = 4;
/// Where a round's kind sits above its stream count.
const KIND_SHIFT: u32 = 12;
/// The highest kind of round with times of its own.
const MAX_KIND: usize = 3;

/// Controls post-draft pruning during timing or zero-slot probes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeHold {
    /// Prune freely for peak throughput.
    None,
    /// Keep at least one draft for one re-probed slot.
    Slot(usize),
    /// Keep all drafts to sample an unmeasured verify bucket.
    All,
}

/// Encodes `(verify_bucket, has_draft)` into the verify timing key.
fn verify_key(vb: usize, has_draft: bool) -> usize {
    (vb << 1) | usize::from(has_draft)
}

/// Encodes `(steps, job_bucket)` into the draft timing key.
fn draft_key(steps: usize, jobs: usize) -> usize {
    (steps << 8) | mtp_row_bucket(jobs).min(0xFF)
}

/// Summarizes compacted draft `(step_job_key, bucketed_rows)`.
fn draft_shape(depths: &[usize]) -> (usize, usize) {
    let steps = depths.iter().copied().max().unwrap_or(0);
    let key = draft_key(steps, depths.len());
    if steps == 0 {
        return (key, 0);
    }
    let rows: usize = (0..steps)
        .map(|s| {
            let h = depths.iter().filter(|&&d| d > s).count();
            mtp_row_bucket(h)
        })
        .sum();
    (key, rows)
}

/// Computes `(step_job_key, rows)` from per-step active slot counts.
fn shape_from_counts(counts: &[usize; MAX_K + 1], steps: usize, jobs: usize) -> (usize, usize) {
    let key = draft_key(steps, jobs);
    if steps == 0 {
        return (key, 0);
    }
    let mut rows = 0usize;
    for &c in &counts[1..=steps] {
        rows += mtp_row_bucket(c);
    }
    (key, rows)
}

/// Precomputed draft-cost parameters for O(K) inner-loop prediction.
struct DraftCurve {
    step0_none: f64,
    step0_head: f64,
    per_unit: f64,
}

/// Predicts verify latency from sorted `(bucket, ms)` observations.
fn pred_verify_pts(pts: &[(usize, f64)], vb: usize) -> f64 {
    if let Ok(pos) = pts.binary_search_by_key(&vb, |&(b, _)| b) {
        return pts[pos].1;
    }
    if pts.len() >= 2 {
        let idx = pts.partition_point(|&(b, _)| b < vb);
        let (i0, i1) = if idx == 0 {
            (0, 1)
        } else if idx >= pts.len() {
            (pts.len() - 2, pts.len() - 1)
        } else {
            (idx - 1, idx)
        };
        let ((b0, m0), (b1, m1)) = (pts[i0], pts[i1]);
        let slope = ((m1 - m0) / (b1 - b0) as f64).max(0.0);
        return (m0 + slope * (vb as f64 - b0 as f64)).max(1.0);
    }
    if let Some(&(b0, m0)) = pts.first() {
        return (m0 * (0.55 + 0.45 * (vb as f64 / b0.max(1) as f64))).max(1.0);
    }
    15.0 + 1.85 * vb as f64
}

/// Round milliseconds by active streams and MTP draft depth.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LoadDepth {
    /// Rounds after which an unused depth is timed again.
    probe: u64,
    rounds: u64,
    ms: BTreeMap<(usize, usize), Timed>,
    v_ms: BTreeMap<(usize, usize), Timed>,
    d_ms: BTreeMap<(usize, usize), Timed>,
    slot_skips: BTreeMap<u32, u16>,
    send_draft: bool,
    pending: Option<(u32, f64)>,
    /// Drops old times, and lets one stream stop drafting.
    fresh: bool,
    /// How the last check's rows were read.
    kind: usize,
    /// Rounds without drafts leave the drafter alone.
    rest_free: bool,
    /// Tries to time a check size, and the last round.
    tried: BTreeMap<(usize, usize), (u8, u64)>,
}

impl LoadDepth {
    /// Rounds between times of an unused depth, by default.
    pub const DEFAULT_PROBE: usize = 64;

    /// Times an unused depth again after `probe` rounds.
    pub fn new(probe: usize) -> Self {
        Self {
            probe: probe as u64,
            ..Self::default()
        }
    }

    /// Prices rounds without drafts by their check alone.
    pub fn set_rest_free(&mut self, on: bool) {
        self.rest_free = on;
    }

    /// Whether old times are dropped and kinds are kept apart.
    pub fn fresh(&self) -> bool {
        self.fresh
    }

    /// Switches the rule. The other rule's times go.
    pub fn set_fresh(&mut self, on: bool) {
        if on != self.fresh {
            let rest_free = self.rest_free;
            *self = Self::new(self.probe());
            (self.fresh, self.rest_free) = (on, rest_free);
        }
    }

    /// Names the kind of the current round, zero by default.
    pub fn set_kind(&mut self, kind: usize) {
        self.kind = kind.min(MAX_KIND);
    }

    /// The time key of `streams` in rounds of this kind.
    fn at(&self, streams: usize) -> usize {
        let kind = if self.fresh { self.kind } else { 0 };
        streams | (kind << KIND_SHIFT)
    }

    /// The share of `t` its key could take by now.
    fn hope(&self, t: &Timed) -> f64 {
        if !self.fresh {
            return HOPE;
        }
        let age = self.rounds.saturating_sub(t.round) as f64 / self.probe.max(1) as f64;
        HOPE.powf(age.max(1.0))
    }

    /// The probe interval. Zero keeps the fixed depth.
    pub fn probe(&self) -> usize {
        self.probe as usize
    }

    /// Sets the probe interval and keeps the times.
    pub fn set_probe(&mut self, probe: usize) {
        self.probe = probe as u64;
    }

    /// Whether this picks depths.
    pub fn on(&self) -> bool {
        self.probe > 0
    }

    /// Counts one round and picks its depth up to `cap`.
    pub fn pick<'s>(
        &mut self,
        specs: impl Iterator<Item = &'s SpecLen> + Clone,
        cap: usize,
    ) -> usize {
        self.rounds += 1;
        if !self.on() || cap == 0 || cap > MAX_K {
            return cap;
        }
        let streams = specs.clone().count();
        if streams == 0 {
            return cap;
        }
        let (at, least) = (self.at(streams), usize::from(!self.fresh));
        let mut best: Option<(usize, f64)> = None;
        let mut partial: Option<usize> = None;
        for depth in (least..=cap).rev() {
            let Some(t) = self.ms.get(&(at, depth)) else {
                continue;
            };
            if t.samples < 2 {
                partial.get_or_insert(depth);
                continue;
            }
            let tokens: f64 = specs.clone().map(|s| s.ratio(depth, None, depth).0).sum();
            let rate = tokens / t.ms;
            if best.is_none_or(|b| rate > b.1) {
                best = Some((depth, rate));
            }
        }
        let Some((best_d, best_rate)) = best else {
            if let Some(d) = partial {
                return d;
            }
            let Some(first) = specs.clone().next() else {
                return cap;
            };
            let mut prior = (1usize, -1.0f64);
            for depth in 1..=cap {
                let tokens: f64 = specs.clone().map(|s| s.ratio(depth, None, depth).0).sum();
                let ms = first.verify_ms(streams * (depth + 1)) + first.draft_ms(depth);
                let rate = tokens / ms.max(1e-6);
                if rate > prior.1 {
                    prior = (depth, rate);
                }
            }
            return prior.0;
        };
        let worth = |d: usize, t: &Timed| {
            let tokens: f64 = specs.clone().map(|s| s.ratio(d, None, d).0).sum();
            !self.fresh || tokens >= best_rate * t.ms * self.hope(t)
        };
        let needs_probe = |d: usize| match self.ms.get(&(at, d)) {
            None => true,
            Some(t) if t.samples < 2 => true,
            Some(t) => self.rounds.saturating_sub(t.round) > self.probe && worth(d, t),
        };
        if needs_probe(best_d) {
            return best_d;
        }
        for neighbor in [best_d + 1, best_d.saturating_sub(1)] {
            if (least..=cap).contains(&neighbor) && neighbor != best_d && needs_probe(neighbor) {
                return neighbor;
            }
        }
        best_d
    }

    fn verify_pts(&self, streams: usize) -> (Vec<(usize, f64)>, Option<f64>) {
        let mut draft = Vec::new();
        let mut zero = None;
        let at = self.at(streams);
        for (&(_, vk), t) in self.v_ms.range((at, 0)..=(at, usize::MAX)) {
            if (vk & 1) != 0 {
                draft.push((vk >> 1, t.ms));
            } else if (vk >> 1) == row_bucket(streams) {
                zero = Some(t.ms);
            }
        }
        (draft, zero)
    }

    fn pred_verify_vk(
        &self,
        streams: usize,
        vk: usize,
        draft_pts: &[(usize, f64)],
        zero_ms: Option<f64>,
    ) -> f64 {
        if let Some(t) = self.v_ms.get(&(self.at(streams), vk)) {
            return t.ms;
        }
        let vb = vk >> 1;
        if (vk & 1) == 0 {
            return pred_verify_pts(draft_pts, vb);
        }
        if !draft_pts.is_empty() {
            return pred_verify_pts(draft_pts, vb);
        }
        if let Some(m0) = zero_ms {
            return pred_verify_pts(&[(row_bucket(streams), m0)], vb);
        }
        pred_verify_pts(&[], vb)
    }

    fn draft_curve(&self, jobs: usize) -> DraftCurve {
        let jb = mtp_row_bucket(jobs).min(0xFF);
        let (mut s1_sum, mut s1_cnt) = (0.0f64, 0usize);
        let (mut s1_all, mut s1_all_cnt) = (0.0f64, 0usize);
        for (&(key, _), t) in &self.d_ms {
            if (key >> 8) == 1 {
                s1_all += t.ms;
                s1_all_cnt += 1;
                if (key & 0xFF) == jb {
                    s1_sum += t.ms;
                    s1_cnt += 1;
                }
            }
        }
        let step0_head = if s1_cnt > 0 {
            s1_sum / s1_cnt as f64
        } else if s1_all_cnt > 0 {
            s1_all / s1_all_cnt as f64
        } else {
            9.0
        };
        let rest = self.d_ms.get(&(draft_key(0, jobs), 0));
        let step0_none = match self.rest_free {
            true => 0.0,
            false => rest.map_or(step0_head * 0.45, |t| t.ms),
        };
        let (mut unit_sum, mut unit_cnt) = (0.0f64, 0usize);
        let (mut unit_all, mut unit_all_cnt) = (0.0f64, 0usize);
        for (&(key, rows), t) in &self.d_ms {
            let st = key >> 8;
            if st >= 2 && rows > 0 {
                let extra_ms = (t.ms - step0_head).max(0.5);
                let units = (st - 1) as f64 + 0.25 * rows as f64;
                unit_all += extra_ms / units;
                unit_all_cnt += 1;
                if (key & 0xFF) == jb {
                    unit_sum += extra_ms / units;
                    unit_cnt += 1;
                }
            }
        }
        let per_unit = if unit_cnt > 0 {
            unit_sum / unit_cnt as f64
        } else if unit_all_cnt > 0 {
            unit_all / unit_all_cnt as f64
        } else {
            2.6
        };
        DraftCurve {
            step0_none,
            step0_head,
            per_unit,
        }
    }

    fn pred_draft_shape(&self, curve: &DraftCurve, shape: (usize, usize)) -> f64 {
        if let Some(t) = self.d_ms.get(&shape) {
            return t.ms;
        }
        let st = shape.0 >> 8;
        if st == 0 {
            return curve.step0_none;
        }
        if st == 1 {
            return curve.step0_head;
        }
        let steps_m1 = (st - 1) as f64;
        curve.step0_head + curve.per_unit * (steps_m1 + 0.25 * shape.1 as f64)
    }

    /// Predicts compacted draft latency for per-slot `depths`.
    pub fn pred_draft_ms(&self, depths: &[usize]) -> f64 {
        let shape = draft_shape(depths);
        if let Some(t) = self.d_ms.get(&shape) {
            return t.ms;
        }
        let curve = self.draft_curve(depths.len());
        self.pred_draft_shape(&curve, shape)
    }

    fn needs_v_probe(&self, streams: usize, vk: usize) -> bool {
        match self.v_ms.get(&(self.at(streams), vk)) {
            None => true,
            Some(t) => t.samples < 2 || self.rounds.saturating_sub(t.round) > self.probe,
        }
    }

    /// Counts a try to time `at`, unless enough failed.
    fn try_time(&mut self, at: (usize, usize)) -> bool {
        let (rounds, probe) = (self.rounds, self.probe);
        let (tries, last) = self.tried.entry(at).or_insert((0, rounds));
        if rounds - *last > probe {
            *tries = 0;
        }
        let more = *tries < TRIES;
        if more {
            (*tries, *last) = (*tries + 1, rounds);
        }
        more
    }

    /// Updates per-slot zero-draft streaks from actual kept drafts.
    pub fn record_kept(&mut self, slots: &[u32], kept: &[usize]) {
        for (&slot, &d) in slots.iter().zip(kept) {
            let entry = self.slot_skips.entry(slot).or_insert(0);
            if d == 0 {
                *entry = entry.saturating_add(1);
            } else {
                *entry = 0;
            }
        }
    }

    /// Picks per-slot draft depths and optional pruning hold mode.
    pub fn pick_hetero(
        &mut self,
        slots: &[u32],
        specs: &[&SpecLen],
        avails: &[usize],
        uniform: bool,
    ) -> (Vec<usize>, ProbeHold) {
        let n = slots.len();
        if n == 0 {
            return (Vec::new(), ProbeHold::None);
        }
        if n == 1 {
            let cap = avails[0];
            let d = if cap == 0 {
                0
            } else {
                self.pick(specs.iter().copied(), cap)
            };
            return (vec![d], ProbeHold::None);
        }
        self.rounds += 1;
        let weigh = specs.iter().all(|s| s.weighs());
        if weigh || !self.on() || avails.iter().any(|&a| a > MAX_K) {
            return (avails.to_vec(), ProbeHold::None);
        }
        let max_avail = if uniform {
            avails.iter().copied().min().unwrap_or(0)
        } else {
            avails.iter().copied().max().unwrap_or(0)
        };
        if max_avail == 0 {
            return (vec![0; n], ProbeHold::None);
        }
        let reprobe = slots
            .iter()
            .enumerate()
            .filter(|&(i, s)| {
                avails[i] >= 1 && self.slot_skips.get(s).copied().unwrap_or(0) >= REPROBE_SKIPS
            })
            .max_by_key(|&(_, s)| self.slot_skips.get(s).copied().unwrap_or(0))
            .map(|(i, _)| i);

        let (v_pts, v0_ms) = self.verify_pts(n);
        let curve = self.draft_curve(n);
        let eligible_n = avails.iter().filter(|&&a| a >= 1).count();
        let mut by_bucket: BTreeMap<usize, (f64, f64, Vec<usize>)> = BTreeMap::new();
        let zero_k = vec![0usize; n];
        let vk0 = verify_key(row_bucket(n), false);
        let ms0 = self.pred_verify_vk(n, vk0, &v_pts, v0_ms)
            + self.pred_draft_shape(&curve, (draft_key(0, n), 0));
        by_bucket.insert(vk0, (n as f64, n as f64 / ms0, zero_k));

        let mut best_all_active: Option<(f64, Vec<usize>)> = None;
        let mut cands: Vec<(f64, f64, usize, usize)> = Vec::new();
        for step_cap in 1..=max_avail {
            if uniform {
                let cur_k = vec![step_cap; n];
                let sum_e: f64 = specs
                    .iter()
                    .map(|s| s.ratio(step_cap, None, step_cap).0)
                    .sum();
                let vk = verify_key(row_bucket(n * (1 + step_cap)), true);
                let shape = draft_shape(&cur_k);
                let ms = self.pred_verify_vk(n, vk, &v_pts, v0_ms)
                    + self.pred_draft_shape(&curve, shape);
                let rate = sum_e / ms;
                match by_bucket.get_mut(&vk) {
                    Some(slot) if rate > slot.1 => {
                        slot.0 = sum_e;
                        slot.1 = rate;
                        slot.2 = cur_k.clone();
                    }
                    Some(_) => {}
                    None => {
                        by_bucket.insert(vk, (sum_e, rate, cur_k.clone()));
                    }
                }
                if best_all_active.as_ref().is_none_or(|b| rate > b.0) {
                    best_all_active = Some((rate, cur_k));
                }
                continue;
            }
            cands.clear();
            for i in 0..n {
                let cap_i = avails[i].min(step_cap);
                let mut s_prod = 1.0f64;
                for j in 1..=cap_i {
                    s_prod *= specs[i].rate(j);
                    let sort_k = if reprobe == Some(i) && j == 1 {
                        1.01
                    } else {
                        s_prod
                    };
                    cands.push((sort_k, s_prod, i, j));
                }
            }
            cands.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| a.3.cmp(&b.3))
                    .then_with(|| a.2.cmp(&b.2))
            });
            let mut cur_k = vec![0usize; n];
            let mut step_counts = [0usize; MAX_K + 1];
            let mut max_d = 0usize;
            let mut sum_e = n as f64;
            for (idx, &(_, s_val, i, j)) in cands.iter().enumerate() {
                let prev = cur_k[i];
                if j > prev {
                    for c in &mut step_counts[(prev + 1)..=j] {
                        *c += 1;
                    }
                    cur_k[i] = j;
                    max_d = max_d.max(j);
                }
                sum_e += s_val;
                let vk = verify_key(row_bucket(n + idx + 1), true);
                let shape = shape_from_counts(&step_counts, max_d, n);
                let ms = self.pred_verify_vk(n, vk, &v_pts, v0_ms)
                    + self.pred_draft_shape(&curve, shape);
                let rate = sum_e / ms;
                match by_bucket.get_mut(&vk) {
                    Some(slot) if rate > slot.1 => {
                        slot.0 = sum_e;
                        slot.1 = rate;
                        slot.2.clear();
                        slot.2.extend_from_slice(&cur_k);
                    }
                    Some(_) => {}
                    None => {
                        by_bucket.insert(vk, (sum_e, rate, cur_k.clone()));
                    }
                }
                if step_counts[1] == eligible_n
                    && best_all_active.as_ref().is_none_or(|b| rate > b.0)
                {
                    best_all_active = Some((rate, cur_k.clone()));
                }
            }
        }
        let buckets: Vec<(usize, f64, f64, Vec<usize>)> = by_bucket
            .into_iter()
            .map(|(vk, (se, r, ks))| (vk, se, r, ks))
            .collect();
        let best_pos = buckets
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.2.total_cmp(&b.1.2))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let (at, best_rate) = (self.at(n), buckets[best_pos].2);
        let min_probe_vb = row_bucket(n + n / 2);
        let enough = if self.fresh { 1 } else { 2 };
        let measured = buckets
            .iter()
            .filter(|e| (self.v_ms.get(&(at, e.0))).is_some_and(|t| t.samples >= enough))
            .count();

        let mut probe_order: Vec<usize> = Vec::new();
        probe_order.push(best_pos);
        if best_pos + 1 < buckets.len() {
            probe_order.push(best_pos + 1);
        }
        if best_pos > 0 {
            probe_order.push(best_pos - 1);
        }
        if measured < 2 {
            let d1_vk = verify_key(row_bucket(n + eligible_n), true);
            if let Some(pos) = buckets.iter().position(|e| e.0 == d1_vk)
                && !probe_order.contains(&pos)
            {
                probe_order.push(pos);
            }
        }

        // Sizes timed once, and the rounds since then.
        let once = |l: &Self, vk| {
            let t = l.v_ms.get(&(at, vk)).filter(|t| l.fresh && t.samples == 1);
            t.map(|t| l.rounds - t.round)
        };
        probe_order.extend((0..buckets.len()).filter(|&p| once(self, buckets[p].0).is_some()));

        let mut chosen = buckets[best_pos].3.clone();
        let dropped = chosen
            .iter()
            .zip(avails)
            .filter(|&(&d, &a)| a >= 1 && d == 0)
            .count();
        if dropped > 0
            && let Some((act_rate, ref act_k)) = best_all_active
        {
            let part = dropped as f64 / eligible_n.max(1) as f64;
            let frac = if self.fresh { 1.0 } else { part };
            let hyst = 1.0 + ((ZERO_HYSTERESIS - 1.0) * frac).max(0.002);
            if best_rate < act_rate * hyst {
                chosen = act_k.clone();
            }
        }
        let mut verify_probe = false;
        let mut zero_probe = false;
        for pos in probe_order {
            let (vk, sum_e, _, ref ks) = buckets[pos];
            let has_d = (vk & 1) != 0;
            if pos != best_pos && has_d && (vk >> 1) < min_probe_vb {
                continue;
            }
            // One slow spell must not give both times.
            let again = once(self, vk);
            let soon = pos != best_pos && again.is_some_and(|age| age < TWICE_GAP);
            if soon || !self.needs_v_probe(n, vk) {
                continue;
            }
            let hope = self.v_ms.get(&(at, vk)).map_or(HOPE, |t| self.hope(t));
            let shape = draft_shape(ks);
            let old = self.d_ms.get(&shape).filter(|_| self.fresh);
            let opt_ms = hope * self.pred_verify_vk(n, vk, &v_pts, v0_ms)
                + old.map_or(1.0, |t| self.hope(t)) * self.pred_draft_shape(&curve, shape);
            let look = pos == best_pos || measured < 2 || again.is_some();
            // Copied text or a full pool can change the size.
            if (look || (sum_e / opt_ms) >= best_rate) && (!self.fresh || self.try_time((at, vk))) {
                chosen = ks.clone();
                verify_probe = has_d;
                zero_probe = !has_d;
                break;
            }
        }
        if !zero_probe
            && let Some(idx) = reprobe
            && chosen[idx] == 0
        {
            if uniform {
                chosen.fill(1);
            } else if self.fresh {
                // One wide round costs less than many narrow ones.
                for (d, &a) in chosen.iter_mut().zip(avails) {
                    *d = (*d).max(a.min(1));
                }
            } else {
                chosen[idx] = 1;
            }
        }
        let hold = if verify_probe {
            ProbeHold::All
        } else if !zero_probe && let Some(idx) = reprobe {
            ProbeHold::Slot(idx)
        } else {
            ProbeHold::None
        };
        (chosen, hold)
    }

    /// Keeps the time of one steady round for `take`.
    pub fn time(&mut self, streams: usize, depth: usize, ms: f64) {
        let key = self.at(streams) * (MAX_K + 1) + depth;
        self.pending = u32::try_from(key).ok().map(|key| (key, ms));
    }

    /// Keeps split verify and draft times for rank broadcast.
    pub fn time_split(
        &mut self,
        streams: usize,
        verify_rows: usize,
        verify_ms: f64,
        depths: &[usize],
        draft_ms: Option<f64>,
    ) {
        if streams == 1 {
            if let (Some(&d), Some(dms)) = (depths.first(), draft_ms)
                && (d >= 1 || self.fresh)
                && verify_rows == 1 + d
            {
                self.time(1, d, verify_ms + dms);
            }
            return;
        }
        // No draft time in a round that drafted nothing.
        let draft_ms = draft_ms.filter(|&ms| ms > 0.0);
        let vk = verify_key(row_bucket(verify_rows), verify_rows > streams);
        let at = self.at(streams);
        let v_need = self.v_ms.get(&(at, vk)).is_none_or(|t| t.samples < 3);
        let shape = draft_shape(depths);
        let d_need = draft_ms.is_some() && self.d_ms.get(&shape).is_none_or(|t| t.samples < 3);
        let pick_draft = match (draft_ms, v_need, d_need) {
            (Some(_), false, true) => true,
            (Some(_), true, true) | (Some(_), false, false) => self.send_draft,
            _ => false,
        };
        self.send_draft = !pick_draft;
        if pick_draft
            && let Some(dms) = draft_ms
            && shape.0 <= 0x7FFF
            && shape.1 <= 0xFFFF
        {
            let key = DRAFT_TAG | ((shape.0 as u32) << 16) | (shape.1 as u32);
            self.pending = Some((key, dms));
            return;
        }
        if at <= 0x3FFF && vk <= 0xFFFF {
            let key = VERIFY_TAG | ((at as u32) << 16) | (vk as u32);
            self.pending = Some((key, verify_ms));
        }
    }

    /// The round time that rank 0 sends to all ranks.
    pub fn take(&mut self) -> Option<(u32, f64)> {
        self.pending.take()
    }

    /// Adds one time. New costs drop or rescale the others.
    fn record(
        map: &mut BTreeMap<(usize, usize), Timed>,
        at: (usize, usize),
        ms: f64,
        (round, keep): (u64, Option<u64>),
        rescale: bool,
    ) {
        let t = map.entry(at).or_insert(Timed::guess(ms, round));
        let Some(by) = t.add(ms, round, keep) else {
            return;
        };
        if !rescale {
            map.retain(|&k, _| k == at);
            return;
        }
        for (_, t) in map.iter_mut().filter(|(k, _)| **k != at) {
            *t = Timed::guess(t.ms * by, t.round);
        }
    }

    /// Adds a round time from `take` on each rank.
    pub fn observe(&mut self, (key, ms): (u32, f64)) {
        if !ms.is_finite() || ms <= 0.0 {
            return;
        }
        let now = (self.rounds, self.fresh.then_some(self.probe));
        if (key & DRAFT_TAG) != 0 {
            let raw = key & !DRAFT_TAG;
            let at = ((raw >> 16) as usize, (raw & 0xFFFF) as usize);
            // Draft times keep their shape: rescale them.
            Self::record(&mut self.d_ms, at, ms, now, true);
            return;
        }
        if (key & VERIFY_TAG) != 0 {
            let raw = key & !VERIFY_TAG;
            let at = ((raw >> 16) as usize, (raw & 0xFFFF) as usize);
            Self::record(&mut self.v_ms, at, ms, now, false);
            self.tried.remove(&at);
            return;
        }
        let key = key as usize;
        let at = (key / (MAX_K + 1), key % (MAX_K + 1));
        Self::record(&mut self.ms, at, ms, now, false);
    }
}

fn prev_bucket(vb: usize) -> usize {
    if vb <= 9 {
        vb
    } else if vb == 12 {
        9
    } else if vb == 16 {
        12
    } else if vb <= 64 {
        vb - 8
    } else if vb <= 256 {
        vb - 32
    } else {
        vb.saturating_sub(256)
    }
}

fn best_prefix_rate(
    specs: &[SpecLen],
    depths: &[usize],
    lps: &[Vec<f32>],
    load: Option<&LoadDepth>,
) -> (Vec<usize>, f64) {
    let n = specs.len();
    let max_d = depths.iter().copied().max().unwrap_or(0);
    if n == 0 || max_d == 0 {
        return (depths.to_vec(), 0.0);
    }
    let cap: usize = depths.iter().sum();
    let mut cands = Vec::with_capacity(cap);
    for i in 0..n {
        let mut s_prod = 1.0f64;
        for j in 1..=depths[i] {
            s_prod *= specs[i].cond(j, lps[i].get(j - 1).copied());
            cands.push((s_prod, i, j));
        }
    }
    cands.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.1.cmp(&b.1))
    });
    let cost = specs[0].cost;
    let v_ctx = load.map(|l| (l, l.verify_pts(n)));
    let raw_verify_ms = |vb: usize, has_d: bool| {
        v_ctx.as_ref().map_or_else(
            || cost.verify_ms(vb),
            |(l, (pts, z))| l.pred_verify_vk(n, verify_key(vb, has_d), pts, *z),
        )
    };
    let verify_ms = |rows: usize, has_d: bool| {
        let vb = row_bucket(rows);
        let v_hi = raw_verify_ms(vb, has_d);
        // Fresh times are of whole buckets, however full.
        let whole = load.is_some_and(LoadDepth::fresh);
        if whole || !has_d || rows >= vb || vb <= 9 {
            return v_hi;
        }
        let prev = prev_bucket(vb);
        if prev >= vb {
            return v_hi;
        }
        let v_lo = raw_verify_ms(prev.max(n), prev > n);
        let frac = (rows.saturating_sub(prev)) as f64 / (vb - prev) as f64;
        v_lo + (v_hi - v_lo).max(0.0) * (0.5 + 0.5 * frac)
    };
    let base_draft_ms = load.map_or_else(|| cost.draft_ms(max_d), |l| l.pred_draft_ms(depths));
    let mut best_m = 0usize;
    let mut best_rate = (n as f64) / (verify_ms(n, false) + base_draft_ms);
    let mut sum_e = n as f64;
    for (idx, &(s_val, _, _)) in cands.iter().enumerate() {
        sum_e += s_val;
        let m = idx + 1;
        let rate = sum_e / (verify_ms(n + m, true) + base_draft_ms);
        if rate > best_rate * (1.0 + 1e-9) {
            best_rate = rate;
            best_m = m;
        }
    }
    let mut keep_k = vec![0usize; n];
    for &(_, i, j) in &cands[..best_m] {
        keep_k[i] = keep_k[i].max(j);
    }
    (keep_k, best_rate)
}

/// Computes kept draft counts per stream maximizing aggregate throughput.
pub fn prune_batch_depths(
    specs: &[SpecLen],
    depths: &[usize],
    lps: &[Vec<f32>],
    load: Option<&LoadDepth>,
    hold: ProbeHold,
) -> Vec<usize> {
    let n = specs.len();
    let max_d = depths.iter().copied().max().unwrap_or(0);
    if n == 0 || max_d == 0 || hold == ProbeHold::All {
        return depths.to_vec();
    }
    if n == 1 {
        let lp = (!lps[0].is_empty()).then_some(lps[0].as_slice());
        let act = if hold == ProbeHold::Slot(0) {
            super::DraftAction::Probe
        } else {
            super::DraftAction::Run
        };
        return vec![specs[0].choose_for(act, lp, depths[0], depths[0])];
    }
    if let Some(keep) = super::worth::prune(specs, depths, lps) {
        return keep;
    }
    let mut keep = best_prefix_rate(specs, depths, lps, load).0;
    if let ProbeHold::Slot(idx) = hold
        && idx < keep.len()
        && depths[idx] >= 1
        && keep[idx] == 0
    {
        keep[idx] = 1;
    }
    keep
}

/// Whether drafting `next_slots` one more step improves aggregate throughput.
pub fn batch_should_chain(
    specs: &[SpecLen],
    cur_depths: &[usize],
    lps: &[Vec<f32>],
    next_slots: &[usize],
    load: Option<&LoadDepth>,
) -> bool {
    if next_slots.is_empty() || specs.len() <= 1 {
        return false;
    }
    let (_, cur_rate) = best_prefix_rate(specs, cur_depths, lps, load);
    let mut next_depths = cur_depths.to_vec();
    for &i in next_slots {
        next_depths[i] += 1;
    }
    let (_, next_rate) = best_prefix_rate(specs, &next_depths, lps, load);
    next_rate > cur_rate * (1.0 + 1e-9)
}
