//! Prompt pieces that still run while the next is prepared.

use crate::pick::SlicedFeeds;
use crate::token_rows::Sent;
use crate::{Engine, Error, Head, Row, anchor, ple, target};
use std::time::{Duration, Instant};
use tessera_engine_hooks::TapCb;
use tessera_graph::DimName::{self, Context, Segments};
use tessera_lower::{Slot, Wants};
use tessera_run::{SliceOut, slice};

/// Launches of fewer rows end before the host goes on.
const PIECE: usize = 256;

impl Engine {
    /// Whether the launch barrier safely covers the PLE feed, too.
    pub(crate) fn one_prep_active(&self) -> bool {
        self.one_prep_knob()
            && !self.runner.base().votes_replans
            && !self
                .ple
                .as_ref()
                .is_some_and(|p| p.can_head_shard(self.device.ranks()) || p.is_stateful())
    }

    /// Runs `rows` locally, slicing forward steps when `slices > 1`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_sliced(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        head: Head,
        wants: Wants,
        (peek, discard): (bool, bool),
        slices: usize,
        on_taps: Option<(usize, TapCb<'_>)>,
    ) -> Result<SliceOut, Error> {
        debug_assert!(!discard || on_taps.is_none());
        let discard = discard && on_taps.is_none();
        // Nobody reads its outputs on the host.
        let unread = on_taps.is_none() && (discard || picks.is_empty());
        let piece = rows.len() >= PIECE && slices <= 1 && self.bounded.is_none();
        let parts = match piece && unread {
            true => self.ahead_parts(),
            false => 0,
        };
        // Inputs behind a running piece take turns, too.
        let turns = self.pieces.running || parts > 1;
        if turns {
            self.order_writes(true);
        }
        self.pieces.running = false;
        let ran = self.run_rows(
            rows,
            picks,
            head,
            wants,
            (peek, discard),
            (slices, parts),
            on_taps,
        );
        if turns {
            self.order_writes(false);
        }
        if ran.is_err() {
            self.flush_answers();
        }
        // All ranks agreed on `ran`, so they go on alike.
        if turns && ran.is_err() {
            self.pieces.running = false;
            // Uploads get free behind it, or after a full wait.
            drop(self.runner.ahead().map(|runner| runner.mark()));
        }
        ran
    }

    fn agree_or_clear<T>(&mut self, res: Result<T, Error>) -> Result<T, Error> {
        self.agree_prep(res).inspect_err(|_| {
            self.invalidate_bias_upload();
            self.invalidate_allow_ones();
            self.sent = Sent::default();
        })
    }

    fn feed_sliced(
        &mut self,
        s: &mut SlicedFeeds,
        (rows, filled, prev, own): (&[Row], usize, u64, Option<(usize, usize)>),
    ) -> Result<(Duration, Instant), Error> {
        let inv = s.order.as_ref().map(|(_, i)| i.as_slice());
        let (pf, bf, af) = (&s.ple_feeds, &s.bias_feeds, &s.allow_feeds);
        let dt = self.feed_with_ple(pf, bf, af, prev, rows, filled, own, inv, &mut s.feeds)?;
        Ok((dt, Instant::now()))
    }

    /// As `run_sliced`. With `parts`, one still runs in the end.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_rows(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        head: Head,
        wants: Wants,
        (peek, discard): (bool, bool),
        (slices, parts): (usize, usize),
        on_taps: Option<(usize, TapCb<'_>)>,
    ) -> Result<SliceOut, Error> {
        self.require_synced()?;
        let (solo, due) = self.pre_sync_flags();
        if solo || due {
            let checked = self.check_launch(rows, picks, &head);
            self.agree_prep(checked)?;
            self.pending_copies.clear();
            if solo {
                self.grow_solo_pool(rows)?;
            }
            if due {
                self.trim_pressure()?;
            }
        }
        let folds = self.ple.is_none() || self.one_prep_active();
        // A stateful verify leaves its state for `commit`.
        let (peek, start, prev) = (self.stateful && peek, Instant::now(), self.runner.plan().id);
        let (v, mut replanned) = (&[Context, Segments], false);
        let prep = (|| -> Result<_, Error> {
            if !(solo || due) {
                self.check_launch(rows, picks, &head)?;
            }
            self.vary_apart();
            let (mut s, filled) =
                self.build_sliced_feeds(rows, picks, head, wants, (peek, discard))?;
            let joined = (&self.graph, &self.owned, &self.split, &self.split_owned);
            let g = anchor::graph_of(joined, &self.apart, s.graph);
            let own = ple::owned_slice(&self.device, g, s.entry, &s.ple_feeds, filled);
            if !s.ple_feeds.is_empty()
                && let Some(ple) = self.ple.as_mut().filter(|p| !p.is_busy())
            {
                let k = self
                    .plans
                    .plan_key(g, s.entry, wants, &s.sizes, v, &self.device);
                if self.plans.peek_plan(&k).is_none() {
                    ple.warm_rows_inv(rows, own, s.order.as_ref().map(|(_, i)| i.as_slice()));
                }
            }
            let hits0 = self.plans.hits;
            let (plan, bound) =
                self.plans
                    .wanting_shared(g, s.entry, wants, &s.sizes, v, &self.device)?;
            if self.plans.hits == hits0 {
                self.runner.note_cold_event();
            }
            let (lowered, tables) = (Instant::now(), (plan.table, plan.index_table));
            let outputs: Vec<Slot> = plan.outputs.iter().map(|o| o.slot).collect();
            replanned = true;
            self.runner.replan_shared(plan)?;
            let planned = Instant::now();
            if let Some((idx, _)) = &on_taps {
                let slot = *outputs.get(*idx).ok_or(Error::Rows)?;
                let w = self.taps.ok_or(Error::Taps)?;
                if !target::tap_fits(slot, rows.len(), w)?.1 && slot.form.name() == "f32" {
                    return Err(Error::Rows);
                }
            }
            self.upload_tables(tables)?;
            self.runner.bind_all(&bound);
            let fed = folds
                .then(|| self.feed_sliced(&mut s, (rows, filled, prev, own)))
                .transpose()?;
            Ok((s, filled, own, bound, (lowered, planned), outputs, fed))
        })();
        if prep.is_err() && !replanned {
            let _ = self.runner.abort_replan();
        }
        let (mut s, filled, own, bound, (lowered, planned), outputs, fed) =
            self.agree_or_clear(prep)?;
        self.pending_copies.clear();
        if !due {
            self.pressure_steps = self.pressure_steps.wrapping_add(1);
        }
        let (ple_dt, fed) = match fed {
            Some(v) => v,
            None => {
                let r = self.feed_sliced(&mut s, (rows, filled, prev, own));
                self.agree_or_clear(r)?
            }
        };
        self.verified = s.verified.take();
        self.start_ple_hint(s.entry, &s.ple_feeds, wants, (peek, discard));
        let ran = self.start_steps(bound, outputs, (slices, parts), on_taps);
        let out = self.agree_or_clear(ran)?;
        self.flush_answers();
        let ran = Instant::now();
        for (name, dt) in [
            ("engine: plan", planned - start),
            ("plan: lower", lowered - start),
            ("engine: feed", (fed - planned).saturating_sub(ple_dt)),
            ("engine: steps", ran - fed),
            ("engine: launch", ran - start),
        ] {
            self.runner.note(name, dt.as_secs_f64());
        }
        Ok(out)
    }

    pub(crate) fn order_writes(&mut self, on: bool) {
        if let Some(runner) = self.runner.ahead() {
            runner.order(on);
        }
    }

    /// Runs the active plan's steps as asked.
    pub(crate) fn start_steps(
        &mut self,
        bound: Vec<(DimName, u32)>,
        outputs: Vec<Slot>,
        (slices, parts): (usize, usize),
        on_taps: Option<(usize, TapCb<'_>)>,
    ) -> Result<SliceOut, Error> {
        let cuts = std::mem::take(&mut self.behind);
        // Launches in several parts are cut afterwards.
        let whole = on_taps.is_none() && slices <= 1 && parts <= 1;
        if whole && cuts.any() {
            self.run_cut(&outputs, cuts)?;
            return Ok(SliceOut::Done(outputs));
        }
        let runner = &mut *self.runner;
        if let Some((at, taps)) = on_taps {
            slice::run_with_taps(runner, Some(outputs[at]), taps)?;
            return Ok(SliceOut::Done(outputs));
        }
        if parts > 1 {
            self.pieces.running = tessera_run::run_ahead(runner, parts)?;
            return Ok(SliceOut::Done(outputs));
        }
        Ok(slice::start_slice(runner, bound, outputs, slices)?)
    }
}
