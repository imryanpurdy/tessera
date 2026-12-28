//! Engine glue for host PLE embedding stores.

use crate::token_rows::{Sent, lend_rows};
use crate::{PleStore, Row, ranks};
pub(crate) use tessera_engine_hooks::ple::owned_slice;
use tessera_engine_hooks::ple::{f32_ne_bytes, ple_is_owned, scatter_head_shards};
use tessera_graph::{DType, Role};
use tessera_lower::Slot;
use tessera_lower::module::Target;
use tessera_mem::Tensor;

const XE2_ARCH: &str = "0xe223";

tessera_lower::knob_table! {
    kernel "allow_feed" as AllowFeedKnobs;
    // Skip re-uploading unconstrained Role::Allowed all-ones on 0xe223.
    skip_ones = 0, knob 0..=1;
    skip_ones = 1, chip "0xe223";
}

/// Cached device target for unconstrained `Role::Allowed` ones.
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct AllowOnes {
    plan_id: u64,
    held_gen: u64,
    slots: Vec<(usize, Slot)>,
}

fn plain_slot(slot: Slot) -> bool {
    slot.form.block() == 1 && slot.form.bytes(1) == slot.form.dtype().bytes()
}

fn slots_overlap(bound: &[usize], a_buf: usize, a: Slot, b: Slot) -> bool {
    if bound.get(b.buffer as usize) != Some(&a_buf) {
        return false;
    }
    let (a0, b0) = (a.at(0), b.at(0));
    let (a1, b1) = (a0 + a.bytes(), b0 + b.bytes());
    a0 < b1 && b0 < a1
}

fn slot_untouched(
    plan: &tessera_lower::Plan,
    bound: &[usize],
    buf: usize,
    slot: Slot,
    idx: usize,
) -> bool {
    let hits = |other: Slot| slots_overlap(bound, buf, slot, other);
    for step in plan.steps.iter().chain(plan.staged.iter().map(|(_, s)| s)) {
        if hits(step.write) || step.also.iter().any(|&w| hits(w)) {
            return false;
        }
    }
    let other_in = plan
        .inputs
        .iter()
        .enumerate()
        .any(|(i, &s)| i != idx && hits(s));
    !other_in
        && !plan.table.is_some_and(hits)
        && !plan.index_table.is_some_and(hits)
        && !plan.counters.is_some_and(hits)
        && !plan.kept.iter().any(|&(_, s)| hits(s))
        && !plan.weights.iter().any(|w| hits(w.slot))
}

/// This rank's rows of an even `nf` split, if partial.
fn even_own_range(dev: &tessera_lower::Device, nf: usize) -> Option<(usize, usize)> {
    let p = dev.division();
    let each = p.rows(nf, 0).1;
    if each == 0 || !(1..p.ranks()).all(|r| p.rows(nf, r).1 == each) {
        return None;
    }
    let (first, count) = p.rows(nf, dev.rank as usize);
    (first > 0 || first + count < nf).then_some((first, first + count))
}

impl crate::Engine {
    /// Reserves host PLE cache bytes against unified-memory budgets.
    pub fn reserve_ple(&mut self, bytes: u64) -> Result<(), crate::Error> {
        self.runner.set_host_pool(bytes)?;
        if tessera_run::sizer::counting() {
            self.ple_guard = None;
            self.ple_guard = tessera_run::sizer::track_ple(bytes);
        }
        Ok(())
    }

    /// Attaches a host PLE store, enforcing unified-memory budgets.
    pub fn try_set_ple(&mut self, store: PleStore) -> Result<(), crate::Error> {
        self.attach_ple(store, true)
    }

    /// Attaches a host PLE store for `Role::Ple` graphs.
    pub fn set_ple(&mut self, store: PleStore) {
        let _ = self.attach_ple(store, false);
    }

    fn attach_ple(&mut self, mut store: PleStore, enforce: bool) -> Result<(), crate::Error> {
        let rank = self.device.rank as usize;
        let world = self.device.ranks();
        let sizing = self.runner.device().contains("sizing");
        if world > 1 && !sizing {
            store.set_rank_shard(rank, world);
        }
        let host = store.host_bytes();
        if enforce {
            self.runner.set_host_pool(host)?;
        } else {
            let _ = self.runner.set_host_pool(host);
        }
        self.stateful |= store.is_stateful();
        self.sent = Sent::default();
        self.ple_guard = None;
        if tessera_run::sizer::counting() {
            self.ple_guard = tessera_run::sizer::track_ple(host);
        }
        self.ple = Some(store);
        Ok(())
    }

    /// Whether a host PLE store is attached.
    pub fn has_ple(&self) -> bool {
        self.ple.is_some()
    }

    pub(crate) fn hint_next_ple_at(&mut self, rows: Vec<Row>, queue: bool) {
        if self.ple.is_none() {
            return;
        }
        if queue
            && self.is_lead()
            && let Some(ops) = &mut self.pending_state_ops
        {
            ops.retain(|op| !matches!(op, tessera_engine_hooks::StateOp::HintPle(..)));
            if let Some(first) = rows.first()
                && (first.slot as usize) < self.slots
            {
                let (slot, pos0) = (first.slot, first.position);
                let ok = u32::try_from(rows.len()).is_ok_and(|n| {
                    pos0.checked_add(n)
                        .is_some_and(|e| e as usize <= self.context)
                }) && rows
                    .iter()
                    .enumerate()
                    .all(|(i, r)| r.slot == slot && r.position == pos0 + i as u32);
                if ok {
                    let tokens = rows.iter().map(|r| r.token).collect();
                    ops.push(tessera_engine_hooks::StateOp::HintPle(slot, pos0, tokens));
                }
            }
        }
        if let Some(ple) = &mut self.ple {
            ple.set_hint(rows);
        }
    }

    /// Hints the next prefill chunk for background PLE prefetch.
    pub fn hint_next_ple(&mut self, rows: Vec<Row>) {
        self.hint_next_ple_at(rows, true);
    }

    pub(crate) fn hint_ple_linear(&mut self, rows: Vec<Row>) {
        if let Some(ple) = &mut self.ple {
            ple.set_hint_linear(rows);
        }
    }

    pub(crate) fn hint_ple_discard(&mut self, rows: Vec<Row>) {
        if let Some(ple) = &mut self.ple {
            ple.set_hint_discard(rows);
        }
    }

    fn owned_ple_range(
        &self,
        entry: usize,
        ple_feeds: &[usize],
        nf: usize,
    ) -> Option<(usize, usize)> {
        let ov = self.owned.as_ref()?;
        if self.device.ranks() <= 1
            || ov.min == 0
            || nf < ov.min
            || ple_feeds.is_empty()
            || !ple_feeds.iter().all(|&p| ple_is_owned(&ov.graph, entry, p))
        {
            return None;
        }
        even_own_range(&self.device, nf)
    }

    /// Warms or prefetches the attached PLE store in background.
    pub fn warm_ple(&mut self, rows: Vec<crate::Row>) {
        if self.ple.is_none() || rows.is_empty() {
            return;
        }
        let filled = self.row_bucket_ctx().prompt(rows.len());
        let ple_ports: Vec<usize> = self.graph.entries[self.full]
            .inputs
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (p.role == Role::Ple).then_some(i))
            .collect();
        let own = self.owned_ple_range(self.full, &ple_ports, filled);
        let world = self.device.ranks();
        let rank = self.device.rank as usize;
        let use_shard = own.is_none()
            && self.control.is_some()
            && filled <= tessera_engine_hooks::ple::HEAD_SHARD_MAX_ROWS
            && self.ple.as_ref().is_some_and(|p| p.can_head_shard(world));
        if let Some(ple) = &mut self.ple {
            if use_shard {
                ple.prefetch_head_shard(rows, rank, world);
            } else {
                ple.warm_rows_owned(&rows, own);
            }
        }
    }

    /// Starts background prefetch for any queued prefill hint.
    pub(crate) fn start_ple_hint(
        &mut self,
        entry: usize,
        ple_feeds: &[usize],
        wants: tessera_lower::Wants,
        (peek, discard_outputs): (bool, bool),
    ) {
        if self.ple.is_none() {
            return;
        }
        let buckets = self.row_bucket_ctx();
        let hint_owned = self.device.ranks() > 1
            && self.owned.as_ref().is_some_and(|ov| {
                !ple_feeds.is_empty()
                    && ple_feeds.iter().all(|&p| ple_is_owned(&ov.graph, entry, p))
            });
        let own_min = self.owned.as_ref().map_or(usize::MAX, |ov| ov.min);
        let allow_split = entry == self.full && !peek;
        let can_zz = self.can_zigzag() && !peek;
        let zz_ratio = self.zigzag_ratio;
        let page = self.lanes.as_ref().map_or(8, |l| l.page);
        let (base, owned, split, split_owned) =
            (&self.graph, &self.owned, &self.split, &self.split_owned);
        let dev = &self.device;
        if let Some(ple) = &mut self.ple {
            ple.start_hint_plan(
                |n| buckets.prompt(n),
                |rows, nf, allow_zz, force_zz| {
                    let own = (hint_owned && own_min != 0 && nf >= own_min)
                        .then(|| even_own_range(dev, nf))
                        .flatten();
                    let inv = if allow_zz
                        && can_zz
                        && nf == rows.len()
                        && ranks::pool_aligned(rows, zz_ratio)
                    {
                        let mut dummy = Vec::new();
                        let variants = (base, owned, split, split_owned);
                        let g = ranks::pick_graph(variants, dev, allow_split, nf, &mut dummy);
                        let chunks = match ranks::variant_tag(variants, g).0 {
                            3 => 2,
                            1 => 1,
                            _ => 0,
                        };
                        if chunks > 0
                            && (force_zz || discard_outputs || ranks::order_free(g, entry, wants))
                        {
                            ranks::zigzag_order(nf, chunks, dev.division().ranks(), page, zz_ratio)
                                .map(|(_, inv)| inv)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    (own, inv)
                },
            );
        }
    }

    /// Whether 0xe223 unconstrained `Role::Allowed` all-ones skip is enabled.
    pub(crate) fn allow_skip_on(&self) -> bool {
        let chip = self.device.platform.arch.as_str();
        let target = Target { rows: 0, chip };
        chip == XE2_ARCH && AllowFeedKnobs::at(&self.device.knobs, target).skip_ones() != 0
    }

    fn write_ones(&mut self, slot: Slot) -> Result<(), tessera_run::Error> {
        if plain_slot(slot) {
            let ones = vec![0xFFu8; slot.bytes()];
            return self.runner.write_at(slot, 0, &ones);
        }
        let ones = Tensor::u32(vec![slot.len], vec![u32::MAX; slot.len]);
        self.runner.write(slot, ones.view())
    }

    /// Clears cached unconstrained `Role::Allowed` device targets.
    pub(crate) fn invalidate_allow_ones(&mut self) {
        self.allow_ones = None;
    }

    fn resolve_allow_ones(
        &self,
        prev_plan_id: u64,
        allow_feeds: &[(usize, usize)],
    ) -> Result<(Option<AllowOnes>, Vec<Slot>), crate::Error> {
        if allow_feeds.is_empty() {
            return Ok((None, Vec::new()));
        }
        self.runner.check_ready()?;
        let plan = self.runner.plan();
        let held = self.runner.held();
        let bound = held.bound_indices();
        let mut slots = Vec::with_capacity(allow_feeds.len());
        for &(idx, want_len) in allow_feeds {
            let slot = *plan
                .inputs
                .get(idx)
                .ok_or(tessera_run::Error::InputShape(idx))?;
            if want_len == 0 || slot.len != want_len || slot.form.dtype() != DType::U32 {
                return Err(tessera_run::Error::InputShape(idx).into());
            }
            let buf = *bound
                .get(slot.buffer as usize)
                .ok_or(tessera_run::Error::InputShape(idx))?;
            slots.push((buf, slot));
        }
        let held_gen = held.generation();
        let cached = plan.id != 0
            && prev_plan_id == plan.id
            && self.allow_ones.as_ref().is_some_and(|u| {
                u.plan_id == plan.id && u.held_gen == held_gen && u.slots == slots
            });
        if cached {
            return Ok((self.allow_ones.clone(), Vec::new()));
        }
        let cacheable = plan.id != 0
            && allow_feeds
                .iter()
                .zip(&slots)
                .all(|(&(idx, _), &(buf, slot))| slot_untouched(plan, bound, buf, slot, idx));
        let next = cacheable.then_some(AllowOnes {
            plan_id: plan.id,
            held_gen,
            slots: slots.clone(),
        });
        let fill = slots.into_iter().map(|(_, s)| s).collect();
        Ok((next, fill))
    }

    /// Feeds non-skipped entry inputs and syncs `Role::SlotBias`.
    fn feed_inputs(
        &mut self,
        feeds: &[Tensor],
        ple_skip: &[usize],
        bias_feeds: &[usize],
        allow_feeds: &[(usize, usize)],
        prev_plan_id: u64,
    ) -> Result<(), crate::Error> {
        let mut skip = vec![false; feeds.len()];
        for &idx in ple_skip
            .iter()
            .chain(bias_feeds)
            .chain(allow_feeds.iter().map(|(i, _)| i))
        {
            skip[idx] = true;
        }
        let run = |this: &mut Self| -> Result<(), crate::Error> {
            let count_ok = feeds.len() == this.runner.plan().inputs.len();
            if !bias_feeds.is_empty() && count_ok {
                this.check_bias_slots(bias_feeds)?;
            }
            let (next_allow, allow_fill) = if count_ok {
                this.resolve_allow_ones(prev_plan_id, allow_feeds)?
            } else {
                (None, Vec::new())
            };
            this.invalidate_allow_ones();
            let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
            if ple_skip.is_empty() && bias_feeds.is_empty() && allow_feeds.is_empty() {
                this.runner.feed(&views)?;
            } else {
                this.runner.feed_skip(&views, &skip)?;
            }
            for slot in allow_fill {
                this.write_ones(slot)?;
            }
            if !bias_feeds.is_empty() {
                this.sync_slot_bias(prev_plan_id, bias_feeds)?;
            }
            this.allow_ones = next_allow;
            Ok(())
        };
        if bias_feeds.is_empty() {
            self.invalidate_bias_upload();
            let res = run(self);
            if res.is_err() {
                self.invalidate_allow_ones();
            }
            return res;
        }
        let res = run(self);
        if res.is_err() {
            self.invalidate_bias_upload();
            self.invalidate_allow_ones();
        }
        res
    }

    /// Completes `Role::Ple` feeds and uploads every entry input.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn feed_with_ple(
        &mut self,
        ple_feeds: &[usize],
        bias_feeds: &[usize],
        allow_feeds: &[(usize, usize)],
        prev_plan_id: u64,
        rows: &[crate::Row],
        filled: usize,
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
        feeds: &mut [Tensor],
    ) -> Result<std::time::Duration, crate::Error> {
        if ple_feeds.is_empty() {
            self.feed_inputs(feeds, &[], bias_feeds, allow_feeds, prev_plan_id)?;
            return Ok(std::time::Duration::ZERO);
        }
        let slice_own = own.filter(|&(lo, hi)| lo < hi && hi <= filled).filter(|_| {
            let ins = &self.runner.plan().inputs;
            ple_feeds.iter().all(|&i| {
                ins.get(i).is_some_and(|s| {
                    s.form.block() == 1
                        && s.form.dtype() == DType::F32
                        && s.form.bytes(1) == 4
                        && filled > 0
                        && s.len.is_multiple_of(filled)
                })
            })
        });
        let world = self.device.ranks();
        let rank = self.device.rank as usize;
        let use_shard = slice_own.is_none()
            && inv.is_none()
            && self.control.is_some()
            && filled <= tessera_engine_hooks::ple::HEAD_SHARD_MAX_ROWS
            && self.ple.as_ref().is_some_and(|p| p.can_head_shard(world));
        let t0 = std::time::Instant::now();
        let out = if use_shard {
            let used = rows.len();
            let ple = self.ple.as_mut().expect("ple store checked");
            match ple.fill_head_shard(rows, used, rank, world) {
                Ok(mine) => {
                    let parts = self.exchange(f32_ne_bytes(&mine))?;
                    let (meta, embed_dim) =
                        self.ple.as_ref().expect("ple store checked").shard_layout();
                    scatter_head_shards(meta, &parts, (used, filled), embed_dim, world)?
                }
                Err(e) => {
                    let _ = self.exchange(&[]);
                    return Err(e.into());
                }
            }
        } else if slice_own.is_some()
            && self.control.is_some()
            && self
                .ple
                .as_ref()
                .is_some_and(|p| p.has_sharded_scales(world))
            && let Some(mut ple) = self.ple.take()
        {
            let res = ple.fill_owned_synced(rows, filled, slice_own, inv, (rank, world), |b| {
                self.exchange(b)
            });
            self.ple = Some(ple);
            res?
        } else {
            self.sent.forget(rows.len());
            let ple = self.ple.as_mut().expect("ple store checked");
            let runner = &mut self.runner;
            let lend = &mut |shape: &[usize]| lend_rows(&mut **runner, shape);
            ple.fill_lent(rows, filled, (slice_own, inv), lend)?
        };
        let dt = t0.elapsed();
        self.runner.note("engine: ple", dt.as_secs_f64());
        if let Some((lo, hi)) = slice_own {
            self.feed_inputs(feeds, ple_feeds, bias_feeds, allow_feeds, prev_plan_id)?;
            let raw = out.view().packed().map_err(tessera_run::Error::from)?;
            let slots: Vec<_> = ple_feeds
                .iter()
                .map(|&i| self.runner.plan().inputs[i])
                .collect();
            for (&idx, slot) in ple_feeds.iter().zip(slots) {
                let width = slot.len / filled;
                if out.len() != (hi - lo) * width {
                    self.invalidate_bias_upload();
                    self.invalidate_allow_ones();
                    return Err(tessera_run::Error::InputShape(idx).into());
                }
                if let Err(e) = self.runner.held_mut().upload_at(slot, lo * width * 4, &raw) {
                    self.invalidate_bias_upload();
                    self.invalidate_allow_ones();
                    return Err(e.into());
                }
            }
            return Ok(dt);
        }
        for &idx in &ple_feeds[1..] {
            feeds[idx] = out.clone();
        }
        feeds[ple_feeds[0]] = out;
        self.feed_inputs(feeds, &[], bias_feeds, allow_feeds, prev_plan_id)?;
        if inv.is_none() {
            let sent = &mut feeds[ple_feeds[0]];
            self.keep_rows(rows, sent);
        }
        Ok(dt)
    }
}
