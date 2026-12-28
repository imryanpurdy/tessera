//! Prompt pieces that pause between layers while answers wait.

#[cfg(test)]
mod test;

use crate::ranks::{SLICE_NEXT, SLICE_START};
use crate::{Engine, Error, Head, Row, ends};
use std::collections::HashMap;
use std::time::Instant;
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::lanes::{decode_patches, encode_patches};
use tessera_engine_hooks::{Slicing, ToldLaunch, decode_launch};
use tessera_graph::Role;
use tessera_lower::{Slot, Wants};
use tessera_run::{SliceOut, SlicedPlan, slice};

/// Times of sliced pieces, and the plain batch's paused one.
#[derive(Default)]
pub(crate) struct Pieces {
    /// Microseconds the last pieces took, by launched rows.
    times: HashMap<usize, u64>,
    pub(crate) paused: Option<(Box<SlicedPlan>, usize)>,
    /// Ways pieces ran that the log already has.
    pub(crate) said: Vec<&'static str>,
    /// Whether the last launch may still run.
    pub(crate) running: bool,
}

/// Messages of rank 0 about the paused piece.
#[derive(Clone, Copy, PartialEq)]
enum Next {
    Slice,
    Finish,
    Drop,
}

/// Where the paused piece is after a slice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Went {
    /// Layers are left.
    On,
    Done,
    /// The pool moved, or a rank lost what it saved.
    Lost,
}

impl Engine {
    /// Logs each `way` pieces run once, on rank 0.
    fn log_piece(&mut self, way: &'static str, line: std::fmt::Arguments<'_>) {
        let lead = self.control.as_ref().is_none_or(|c| c.rank() == 0);
        let timed = |e: &Self| e.knob("spec", "slice_ms", 0).is_some_and(|ms| ms > 0);
        if lead && !self.pieces.said.contains(&way) && timed(self) {
            self.pieces.said.push(way);
            eprintln!("tessera: prompt piece {line}");
        }
    }

    /// Logs once why a piece of `rows` ran whole.
    pub(crate) fn whole_piece(&mut self, rows: usize, why: &'static str) {
        self.log_piece(why, format_args!("of {rows} rows ran whole: {why}"));
    }

    /// Whether pieces of `rows` pause on this device.
    fn pauses(&self, rows: usize) -> bool {
        let target = tessera_lower::module::Target {
            rows: rows as u64,
            chip: &self.device.platform.arch,
        };
        let ranked = self.control.is_some();
        self.bounded.is_none()
            && (!ranked || tessera_lower::ranks_pause(&self.device.knobs, target))
    }

    /// The time of the last piece like it, or zero.
    fn piece_took(&mut self, rows: usize) -> &mut u64 {
        let launched = self.row_bucket_ctx().prompt(rows);
        self.pieces.times.entry(launched).or_default()
    }

    /// Keeps a piece's time for the next like it.
    fn time_piece(&mut self, rows: usize, secs: f64) {
        *self.piece_took(rows) = (secs * 1e6) as u64;
    }

    /// Slices for a piece of `rows`, equal on every rank.
    pub(crate) fn piece_slices(&mut self, rows: usize, by: Slicing) -> Result<usize, Error> {
        if by.slices(rows, 0) <= 1 {
            return Ok(1);
        }
        if !self.pauses(rows) {
            self.whole_piece(rows, "plans cannot pause here");
            return Ok(1);
        }
        // The slowest rank's time counts on every rank.
        let known = *self.piece_took(rows);
        Ok(by.slices(rows, self.runner.agree_range(known)?.1))
    }

    /// Slices every rank can run this launch in.
    pub(crate) fn fit_slices(
        &mut self,
        (rows, picks): (&[Row], &[u32]),
        wants: Wants,
        slices: usize,
    ) -> Result<usize, Error> {
        if slices <= 1 || !self.pauses(rows.len()) {
            return Ok(1);
        }
        let planned = self.planned(rows, picks, wants);
        let most = planned.map_or(1, |(_, plan, _)| slice::fit_slices(plan, slices));
        let most = self.runner.agree_range(most as u64)?.0 as usize;
        if most <= 1 {
            self.whole_piece(rows.len(), "its plan has no border to stop at");
        }
        Ok(most)
    }

    /// Runs the first of at most `slices` slices.
    pub(crate) fn start_piece(
        &mut self,
        (rows, picks): (&[Row], &[u32]),
        wants: Wants,
        slices: usize,
        discard: bool,
    ) -> Result<SliceOut, Error> {
        let (from, head) = (Instant::now(), Head::Full(None));
        let mut out = self.run_sliced(rows, picks, head, wants, (false, discard), slices, None)?;
        match &mut out {
            SliceOut::Pending(state) => {
                state.set_epoch(self.pool_gen);
                state.ran(from.elapsed().as_secs_f64());
            }
            SliceOut::Done(_) if slices > 1 => {
                self.whole_piece(rows.len(), "a rank had other borders or no room to save");
            }
            SliceOut::Done(_) => {}
        }
        Ok(out)
    }

    /// Runs the next slice or all left, until outputs come.
    pub(crate) fn next_piece(
        &mut self,
        state: &mut SlicedPlan,
        rows: usize,
        finish: bool,
    ) -> Result<Option<Vec<Slot>>, Error> {
        let out = self.run_next(state, rows, finish);
        if matches!(&out, Err(Error::Run(tessera_run::Error::Sizing))) {
            let why = "lost its saved layers, so its prompt starts again";
            self.log_piece("lost", format_args!("of {rows} rows {why}"));
        }
        if state.ran_on() && !finish {
            let why = "ran on: a rank had no room to save it again";
            self.log_piece("ran on", format_args!("of {rows} rows {why}"));
        }
        out
    }

    fn run_next(
        &mut self,
        state: &mut SlicedPlan,
        rows: usize,
        finish: bool,
    ) -> Result<Option<Vec<Slot>>, Error> {
        self.require_synced()?;
        let from = Instant::now();
        let prep = (|| -> Result<(), Error> {
            if state.epoch() != self.pool_gen {
                return Err(Error::Run(tessera_run::Error::Sizing));
            }
            self.runner.replan(state.plan())?;
            self.upload_tables((state.plan().table, state.plan().index_table))
        })();
        self.agree_prep(prep)?;
        let ran = slice::next_slice(&mut *self.runner, state, finish).map_err(Error::from);
        // The ranks agreed on a pause as they saved.
        let out = match ran {
            Ok(None) => None,
            ran => self.agree_prep(ran)?,
        };
        let secs = state.ran(from.elapsed().as_secs_f64());
        if out.is_some() {
            let way = match *self.piece_took(rows) {
                0 => "untimed",
                _ => "timed",
            };
            let (n, ms) = (state.slices(), secs * 1e3);
            self.log_piece(
                way,
                format_args!("of {rows} rows ran {ms:.0} ms in {n} slices"),
            );
            self.time_piece(rows, secs);
        }
        Ok(out)
    }
}

/// Pieces of the plain batch. Rank 0 announces slices.
impl Engine {
    /// Whether the plain batch may pause its pieces here.
    pub(crate) fn fills_pause(&self) -> bool {
        self.bounded.is_none() && self.yoco_tail == 0
    }

    /// As `fill`, pausing after a slice. True once it paused.
    pub(crate) fn fill_paused(&mut self, rows: &[Row], by: Slicing) -> Result<bool, Error> {
        let tokens = Wants::role(&self.graph, self.full, Role::Tokens);
        let last = ends(rows);
        let (picks, wants) = match self.prefer_head(rows, &last, Wants::NONE, tokens, false)? {
            true => (last, tokens),
            false => (Vec::new(), Wants::NONE),
        };
        self.check_launch(rows, &picks, &Head::Full(None))?;
        let mut told = Writer(Vec::new());
        told.u32(SLICE_START).u32(by.count as u32).u32(by.ms as u32);
        self.announce_as(told.0, (rows, &picks, &Head::Full(None), wants))?;
        self.start_fill((rows, &picks), wants, by)
    }

    fn start_fill(
        &mut self,
        (rows, picks): (&[Row], &[u32]),
        wants: Wants,
        by: Slicing,
    ) -> Result<bool, Error> {
        self.forget_piece();
        self.agree_prep(Ok(()))?;
        let slices = self.piece_slices(rows.len(), by)?;
        let slices = self.fit_slices((rows, picks), wants, slices)?;
        self.pieces.paused = match self.start_piece((rows, picks), wants, slices, true)? {
            SliceOut::Pending(state) => Some((state, rows.len())),
            SliceOut::Done(_) => {
                self.report();
                None
            }
        };
        Ok(self.pieces.paused.is_some())
    }

    /// Runs the paused piece's next slice, or all left.
    pub(crate) fn fill_next(&mut self, finish: bool) -> Result<Went, Error> {
        self.go_on(if finish { Next::Finish } else { Next::Slice })
    }

    /// Forgets the paused piece on every rank.
    pub(crate) fn fill_drop(&mut self) -> Result<(), Error> {
        self.go_on(Next::Drop).map(drop)
    }

    /// Tells every rank, then runs or drops the slice.
    fn go_on(&mut self, next: Next) -> Result<Went, Error> {
        // The batch has given its piece up by now.
        self.tell_next(next).inspect_err(|_| self.forget_piece())?;
        self.next_fill(next)
    }

    /// Forgets an ended batch's paused piece on every rank.
    pub(crate) fn forget_on_ranks(&mut self) {
        if self.pieces.paused.is_some() {
            // Where this message fails, the next launch does too.
            let _ = self.fill_drop();
        }
    }

    /// Forgets the paused piece on this rank.
    pub(crate) fn forget_piece(&mut self) {
        if self.pieces.paused.take().is_some() {
            self.runner.clear_stash();
        }
    }

    fn next_fill(&mut self, next: Next) -> Result<Went, Error> {
        let paused = self.pieces.paused.take();
        if next == Next::Drop {
            self.runner.clear_stash();
            return Ok(Went::Lost);
        }
        let (mut state, rows) = paused.ok_or(Error::Wire)?;
        match self.next_piece(&mut state, rows, next == Next::Finish) {
            Ok(None) => {
                self.pieces.paused = Some((state, rows));
                Ok(Went::On)
            }
            Ok(Some(_)) => {
                self.report();
                Ok(Went::Done)
            }
            Err(e) => {
                self.runner.clear_stash();
                let lost = matches!(&e, Error::Run(tessera_run::Error::Sizing));
                if lost { Ok(Went::Lost) } else { Err(e) }
            }
        }
    }

    /// Rank 0 sends the next slice, with its changed tables.
    fn tell_next(&mut self, next: Next) -> Result<(), Error> {
        if !self.is_lead() {
            return Ok(());
        }
        // Answers that began or ended left state work.
        self.flush_state_ops()?;
        let mut told = Writer(Vec::new());
        told.u32(SLICE_NEXT).u32(next as u32);
        let patches = self.lanes.as_ref().map(|l| l.pending());
        encode_patches(&mut told, &patches.unwrap_or_default());
        self.round(&told.0).map(drop)
    }

    /// Rank 0's launch, once its tables and states are here.
    pub(crate) fn taken(&mut self, told: &[u8]) -> Result<ToldLaunch, Error> {
        self.require_synced()?;
        let t = decode_launch(told).ok_or(Error::Wire)?;
        self.check_launch(&t.rows, &t.picks, &t.head)?;
        self.check_state_ops(&t.state_ops)?;
        if let (Some(lanes), false) = (&mut self.lanes, t.patches.is_empty()) {
            lanes.apply(&t.patches);
        }
        if !t.copies.is_empty() {
            self.ensure_kept_plan()?;
            for &(page, copy, sparse) in &t.copies {
                if !self.runner.copy_kept_pages(page, &[copy], sparse)? {
                    return Err(Error::RowPlace);
                }
            }
        }
        self.replay_state_ops(&t.state_ops)?;
        self.follow_bounded(&t.rows)?;
        Ok(t)
    }

    /// Starts the piece rank 0 told this rank.
    pub(crate) fn follow_start(&mut self, told: &[u8]) -> Result<(), Error> {
        let mut words = Reader(told);
        let mut word = || words.u32().ok_or(Error::Wire);
        let by = Slicing {
            count: word()? as usize,
            ms: word()? as usize,
        };
        match self.taken(words.0) {
            Ok(t) => self.start_fill((&t.rows, &t.picks), t.wants, by).map(drop),
            Err(e) => self.agree_prep(Err(e)),
        }
    }

    /// Runs or drops the slice rank 0 told this rank.
    pub(crate) fn follow_next(&mut self, told: &[u8]) -> Result<(), Error> {
        let mut words = Reader(told);
        let next = match words.u32().ok_or(Error::Wire)? {
            0 => Next::Slice,
            1 => Next::Finish,
            _ => Next::Drop,
        };
        let patches = decode_patches(&mut words).ok_or(Error::Wire)?;
        if let Some(lanes) = &mut self.lanes {
            lanes.apply(&patches);
        }
        self.next_fill(next).map(drop)
    }
}
