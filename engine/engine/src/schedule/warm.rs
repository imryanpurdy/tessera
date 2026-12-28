//! Builds the kernels of every warm plan at once.

#[cfg(test)]
mod test;

use crate::{Engine, Error, Row, anchor, launch_of};
use std::ops::Range;
use std::sync::Arc;
use tessera_engine_forward::probe::{sample_at, sample_segmented};
use tessera_engine_forward::recipe;
use tessera_engine_hooks::{EXACT_TAIL_SPLIT, row_bucket};
use tessera_graph::DimName::{self, Context, Segments};
use tessera_graph::Role;
use tessera_lower::module::Target;
use tessera_lower::{PEEK, Plan, Wants};
use tessera_run::{PlanSpec, wanting_batch};

/// One plan request collected for parallel warm lowering.
#[derive(Clone)]
pub(super) struct WarmEntry {
    pub sizes: Vec<(DimName, u64)>,
    pub filled: usize,
    pub wants: Wants,
    pub peek: bool,
    /// Whether this launch taps apart from its picks.
    pub apart: bool,
}

/// Deferred prefill head-vs-headless step count check.
pub(super) struct HeadCheck {
    pub wants_idx: usize,
    pub headless_idx: usize,
    pub key: (usize, usize, usize, Wants, Wants, u64),
}

/// A warm bucket: rows, whether a prompt, and context.
type Warm = (usize, bool, usize);

/// Maximum plans lowered per parallel prebuild chunk.
const PREBUILD_BATCH: usize = 32;
/// Most plans one deep launch adds.
const DEEP_PLANS: usize = 16;

tessera_lower::knob_table! {
    kernel "warm" as WarmKnobs;
    // 1 also warms the first drafted step that ranks split.
    split_drafts = 0, knob 0..=1;
    split_drafts = 1, chip "0xe223";
    // Every context: 1 prompts, 2 rounds too, 3 last rows.
    deep = 0, knob 0..=3;
    deep = 2, chip "0xe223";
}

impl Engine {
    /// Whether prompt rows use 128-row fine buckets above 256.
    pub fn fine_prompt_rows(&self) -> bool {
        self.row_bucket_ctx().fine
    }

    fn warm_knobs(&self) -> WarmKnobs<'_> {
        let chip = self.device.platform.arch.as_str();
        WarmKnobs::at(&self.device.knobs, Target { rows: 0, chip })
    }

    /// Least rows ranks split, if drafts of `most` reach them.
    pub fn split_draft_rows(&self, most: usize) -> Option<usize> {
        let on = self.warm_knobs().split_drafts() != 0;
        let least = self.owned.as_ref().map_or(0, |v| v.min);
        (on && least > 0 && least <= most).then_some(least)
    }

    /// Rows of the widest round that a deep start prepares.
    pub fn widest_round(&self) -> usize {
        let most = self.knob_reader()("spec", "round_rows").unwrap_or(0);
        match self.warm_knobs().deep() > 1 && most > 0 {
            true => self.launch_bucket(most.max(self.slots)),
            false => usize::MAX,
        }
    }

    /// The plan request of one launch.
    pub(super) fn warm_entry(
        &self,
        sample: &[Row],
        picks: &[u32],
        wants: Wants,
        peek: bool,
    ) -> WarmEntry {
        let b = self.row_bucket_ctx();
        let (mut sizes, [filled, _]) = launch_of(sample, picks, self.slots, self.context, b);
        let peek = self.stateful && peek;
        if peek {
            sizes.push((PEEK, 1));
        }
        WarmEntry {
            sizes,
            filled,
            wants,
            peek,
            apart: !peek && self.picks_apart((sample.len(), picks.len()), wants),
        }
    }

    /// Max decode verify rows per slot warmed for sub-slot batches.
    pub(super) fn warm_per_slot(&self) -> usize {
        let knob = self.knob_reader();
        let suf_max = if knob("spec", "suffix_min").unwrap_or(4) > 0 {
            knob("spec", "suffix_max").unwrap_or(15)
        } else {
            0
        };
        suf_max.max(15).saturating_add(1).min(self.context.max(16))
    }

    /// Context checkpoints to warm for a `(rows, prefill, context)` bucket.
    pub(crate) fn warm_contexts(&self, rows: usize, prefill: bool, context: usize) -> Vec<usize> {
        let period = usize::from(self.recurrent) * self.zigzag_ratio;
        let wide = (prefill && rows == self.chunk(self.prefill_chunk))
            || (self.yoco_tail > 0 && rows == self.launch_bucket(self.yoco_tail))
            || rows == EXACT_TAIL_SPLIT
            || rows == tessera_engine_hooks::last_rows(self.knob_reader());
        let period_b = !prefill && period > 1 && rows == period;
        let max = self.context;
        recipe::warm_contexts(rows, prefill, context, max, (wide, period_b))
    }

    /// Launches at contexts that `warms` leaves out, shallow first.
    pub(crate) fn deep_launches(&self, warms: &[Warm]) -> Vec<Warm> {
        let level = self.warm_knobs().deep();
        if level == 0 {
            return Vec::new();
        }
        let (b, widest) = (self.row_bucket_ctx(), self.widest_round());
        let prompts = warms.iter().filter(|w| w.1).map(|w| w.0);
        let most = prompts.max().unwrap_or(0).min(EXACT_TAIL_SPLIT);
        // The shortest prompts have no bucket of their own.
        let mut out = Vec::new();
        for rows in (2..most).map(|n| b.prompt(n)) {
            let short = (rows, true, rows);
            if !warms.contains(&short) && !out.contains(&short) {
                out.push(short);
            }
        }
        let all = [warms, &out].concat();
        let deeper = |w: &&Warm| w.1 || (level > 1 && w.0 <= widest);
        for &(rows, prefill, at) in all.iter().filter(deeper) {
            let warm = self.warm_contexts(rows, prefill, at);
            let every = recipe::warm_contexts(rows, prefill, at, self.context, (true, true));
            let left = every.into_iter().filter(|c| !warm.contains(c));
            out.extend(left.map(|c| (rows, prefill, c)));
        }
        if level > 1 {
            let last = b.prompt(tessera_engine_hooks::last_rows(self.knob_reader()));
            let every = self.warm_contexts(last, true, last).into_iter();
            out.extend(every.map(|c| (last, true, c)));
        }
        out.sort_by_key(|w| w.2);
        out
    }

    /// Streams of a deep round, and whether some bring drafts.
    fn deep_rounds(&self, rows: usize) -> Vec<(usize, bool)> {
        let mut out = Vec::new();
        if rows <= self.launch_bucket(self.slots) {
            out.push((self.slots, false));
        }
        let each = self.taps.map_or(0, |_| self.warm_per_slot());
        let mut streams = 1;
        while streams < self.slots.saturating_mul(2) {
            let most = self.launch_bucket(streams.saturating_mul(each));
            // A plan for 8 streams serves 5 to 8.
            if each > 0 && rows > streams / 2 + 1 && rows <= most {
                out.push((streams.min(self.slots), true));
            }
            streams = streams.saturating_mul(2);
        }
        out
    }

    /// Collects the common plans of one deep launch.
    fn deep_specs(
        &self,
        (rows, prefill, context): Warm,
        entries: &mut Vec<WarmEntry>,
        checks: &mut Vec<HeadCheck>,
    ) {
        let of = |slots| sample_at(rows, prefill, slots, self.context, context);
        let (full, logits) = (self.wants_full(), self.wants_logits());
        let level = self.warm_knobs().deep();
        if prefill {
            let (sample, last) = of(1);
            // A sampled answer picks from its prompt's last rows.
            let tail = tessera_engine_hooks::last_rows(self.knob_reader());
            if level > 2 || (level > 1 && rows == self.row_bucket_ctx().prompt(tail)) {
                entries.push(self.warm_entry(&sample, &last, logits, false));
            }
            if context <= rows {
                return self.warm_specs(rows, prefill, context, entries, checks);
            }
            entries.push(self.warm_entry(&sample, &[], self.fill_wants(), false));
            if level > 2 {
                entries.push(self.warm_entry(&sample, &last, full, false));
            }
            return;
        }
        // Drafted checks pick from own logits where they can.
        let drafted = self.own_wants().unwrap_or(full);
        for (streams, drafts) in self.deep_rounds(rows) {
            let (sample, all) = of(streams);
            for wants in [if drafts { drafted } else { full }, logits] {
                entries.push(self.warm_entry(&sample, &all, wants, drafts));
            }
        }
    }

    /// Whole logits, with taps where the engine has them.
    fn wants_logits(&self) -> Wants {
        match self.taps.is_some() {
            true => Wants::roles(&self.graph, self.full, &[Role::Logits, Role::Taps]),
            false => Wants::role(&self.graph, self.full, Role::Logits),
        }
    }

    /// Repeats checks where each rank picks from its own logits.
    pub(super) fn warm_own(&self, from: usize, entries: &mut Vec<WarmEntry>) {
        let Some(wants) = self.own_wants() else {
            return;
        };
        let whole = Wants::roles(&self.graph, self.full, &[Role::Logits, Role::Taps]);
        let checks = entries[from..].iter().filter(|e| e.wants == whole);
        let own = checks.map(|e| WarmEntry { wants, ..e.clone() });
        let own: Vec<_> = own.collect();
        entries.extend(own);
    }

    /// Builds the kernels of every `(rows, prefill, context)` at once.
    pub fn prebuild(&mut self, warms: impl IntoIterator<Item = Warm>) -> Result<(), Error> {
        if let Some(steps) = self.runner.sync_cache_budget()? {
            self.plans.set_max_steps(steps);
        }
        let _trim = tessera_run::TrimGuard;
        let mut jobs = Vec::new();
        let (mut entries, mut checks, mut buckets) = (Vec::new(), Vec::new(), Vec::new());
        let mut flush = |this: &mut Self,
                         entries: &mut Vec<WarmEntry>,
                         checks: &mut Vec<HeadCheck>,
                         buckets: &mut Vec<Range<usize>>| {
            if entries.is_empty() {
                return;
            }
            let results = this.lower_warm_entries(entries);
            let mut by_headless = vec![None; entries.len()];
            for (ci, c) in checks.iter().enumerate() {
                by_headless[c.headless_idx] = Some(ci);
            }
            for range in buckets.drain(..) {
                for i in range {
                    let Ok(plan) = &results[i] else {
                        // `warm_at` reports the plans that fail to lower.
                        break;
                    };
                    if let Some(ci) = by_headless[i] {
                        let c = &checks[ci];
                        let Ok(wp) = &results[c.wants_idx] else {
                            break;
                        };
                        let pref = plan.steps.len() > wp.steps.len();
                        this.head_pref.insert(c.key, pref);
                        if pref {
                            continue;
                        }
                    }
                    this.runner.gather(plan, &mut jobs);
                }
            }
            entries.clear();
            checks.clear();
        };
        let warms: Vec<Warm> = warms.into_iter().collect();
        for &(rows, prefill, context) in &warms {
            for ctx in self.warm_contexts(rows, prefill, context) {
                if !entries.is_empty() && entries.len() >= PREBUILD_BATCH {
                    flush(self, &mut entries, &mut checks, &mut buckets);
                }
                let start = entries.len();
                self.warm_specs(rows, prefill, ctx, &mut entries, &mut checks);
                if prefill && rows > 1 {
                    self.warm_multi_prefill(rows, ctx, self.wants_full(), &mut entries);
                }
                buckets.push(start..entries.len());
            }
        }
        let mut deep = self.deep_launches(&warms).into_iter();
        while let Some(launch) = deep.next() {
            if entries.len() >= PREBUILD_BATCH {
                flush(self, &mut entries, &mut checks, &mut buckets);
            }
            // Plans past the budget would push out warm ones.
            if !self.plans.fits(entries.len() + DEEP_PLANS) {
                let left = deep.len() + 1;
                eprintln!("tessera: {left} launches stay unprepared: too many plans");
                break;
            }
            let start = entries.len();
            self.deep_specs(launch, &mut entries, &mut checks);
            buckets.push(start..entries.len());
        }
        flush(self, &mut entries, &mut checks, &mut buckets);
        if warms.iter().any(|w| !w.1) {
            for plan in self.prebuild_unembed() {
                self.runner.gather(&plan, &mut jobs);
            }
        }
        let res = self.runner.build(jobs);
        crate::trim_heap();
        Ok(res?)
    }

    /// Lowers shared unembed plans across decode buckets up to `slots`.
    fn prebuild_unembed(&mut self) -> Vec<Arc<Plan>> {
        // Drafts' shorter heads are part of a deep start.
        let deep = self.warm_knobs().deep() > 0;
        let short = self.unembed.short.as_ref().filter(|_| deep);
        let short = short.map(|(_, ids)| ids.len());
        let (mut specs, cap, mut r) = (Vec::new(), row_bucket(self.slots.max(1)), 1usize);
        while r <= cap {
            let filled = row_bucket(r);
            for vocab in [None].into_iter().chain(short.map(Some)) {
                for want_lp in [false, true] {
                    let Ok(pass) = self.head_pass(filled, vocab, want_lp) else {
                        return Vec::new();
                    };
                    if want_lp && pass.top_k.is_none() {
                        continue;
                    }
                    let wants = Wants::roles(&self.graph, pass.entry, pass.roles);
                    let (graph, sizes) = (&self.graph, pass.sizes);
                    specs.push(PlanSpec::new(graph, pass.entry, wants, sizes, &[]));
                }
            }
            r = filled.saturating_add(1);
        }
        wanting_batch(&mut self.plans, &specs, &self.device)
            .into_iter()
            .flatten()
            .collect()
    }

    /// Lowers and compiles plans for `rows` rows.
    pub fn warm(&mut self, rows: usize, prefill: bool) -> Result<(), Error> {
        let at = if prefill { rows } else { 1 };
        self.warm_at(rows, prefill, at)
    }

    /// Validates one minimal plan at `rows`, without context expansion.
    pub fn warm_minimal(&mut self, rows: usize, prefill: bool) -> Result<(), Error> {
        let _trim = tessera_run::TrimGuard;
        let context = if prefill { rows } else { 1 };
        let res = (|| {
            let b = self.row_bucket_ctx();
            let (sample, picks) = sample_at(rows, prefill, self.slots, self.context, context);
            let (sizes, [filled, _]) = launch_of(&sample, &picks, self.slots, self.context, b);
            let wants = self.wants_full();
            let entries = [WarmEntry {
                sizes,
                filled,
                wants,
                peek: false,
                apart: self.picks_apart((sample.len(), picks.len()), wants),
            }];
            let plan = self
                .lower_warm_entries(&entries)
                .into_iter()
                .next()
                .expect("one minimal warm entry")?;
            self.runner.replan_shared(plan)?;
            Ok(())
        })();
        crate::trim_heap();
        res
    }

    /// Lowers and compiles plans for `rows` rows at `context`.
    pub fn warm_at(&mut self, rows: usize, prefill: bool, context: usize) -> Result<(), Error> {
        let _trim = tessera_run::TrimGuard;
        let res = (|| {
            let (mut entries, mut checks) = (Vec::new(), Vec::new());
            for ctx in self.warm_contexts(rows, prefill, context) {
                self.warm_specs(rows, prefill, ctx, &mut entries, &mut checks);
                if prefill && rows > 1 {
                    self.warm_multi_prefill(rows, ctx, self.wants_full(), &mut entries);
                }
            }
            let results = self.lower_warm_entries(&entries);
            let mut by_headless = vec![None; entries.len()];
            for (ci, c) in checks.iter().enumerate() {
                by_headless[c.headless_idx] = Some(ci);
            }
            let mut steps_by = vec![0usize; entries.len()];
            for (i, res) in results.into_iter().enumerate() {
                let plan = res?;
                steps_by[i] = plan.steps.len();
                if let Some(ci) = by_headless[i] {
                    let c = &checks[ci];
                    let pref = plan.steps.len() > steps_by[c.wants_idx];
                    if !pref {
                        self.runner.replan_shared(plan)?;
                    }
                    self.head_pref.insert(c.key, pref);
                    continue;
                }
                self.runner.replan_shared(plan)?;
            }
            Ok(())
        })();
        crate::trim_heap();
        res
    }

    /// Collects multi-slot batched prefill entries for `(Segments, Picks)`.
    fn warm_multi_prefill(
        &self,
        rows: usize,
        context: usize,
        wants: Wants,
        entries: &mut Vec<WarmEntry>,
    ) {
        let fold = self.fold_cap();
        let floor = EXACT_TAIL_SPLIT / 4;
        if self.slots <= 1 || rows < floor * 2 || rows > fold || context > fold {
            return;
        }
        let b = self.row_bucket_ctx();
        let max_segs = self.slots.min(rows / floor);
        let mut segs = 2usize;
        while segs <= max_segs {
            let (sample, seg_ends) = sample_segmented(rows, segs, self.context);
            let (sizes, [filled, _]) = launch_of(&sample, &seg_ends, self.slots, self.context, b);
            entries.push(WarmEntry {
                sizes,
                filled,
                wants,
                peek: false,
                apart: self.picks_apart((sample.len(), seg_ends.len()), wants),
            });
            segs = segs.saturating_mul(2);
        }
    }

    /// Collects `(filled, segs, picks)` warmed for multi-slot prefill.
    #[cfg(test)]
    pub(crate) fn multi_prefill_dims(&self, rows: usize, context: usize) -> Vec<(usize, u64, u64)> {
        let mut entries = Vec::new();
        self.warm_multi_prefill(rows, context, self.wants_full(), &mut entries);
        entries
            .into_iter()
            .map(|e| {
                let dim = |d| {
                    e.sizes
                        .iter()
                        .find(|&&(k, _)| k == d)
                        .map_or(0, |&(_, v)| v)
                };
                (e.filled, dim(Segments), dim(DimName::Picks))
            })
            .collect()
    }

    fn lower_warm_entries(
        &mut self,
        entries: &[WarmEntry],
    ) -> Vec<Result<Arc<Plan>, tessera_lower::Error>> {
        let upto = &[Context, Segments];
        self.vary_apart();
        let joined = (&self.graph, &self.owned, &self.split, &self.split_owned);
        let specs: Vec<PlanSpec<'_>> = entries
            .iter()
            .map(|e| {
                let mut sizes = e.sizes.clone();
                crate::bounded::add_frame_dim(&self.graph, &mut sizes);
                let graphs = anchor::graphs(joined, &self.apart, e.apart);
                let graph =
                    crate::ranks::pick_graph(graphs, &self.device, !e.peek, e.filled, &mut sizes);
                PlanSpec {
                    graph,
                    entry: self.full,
                    wants: e.wants,
                    sizes,
                    upto,
                }
            })
            .collect();
        wanting_batch(&mut self.plans, &specs, &self.device)
    }
}
