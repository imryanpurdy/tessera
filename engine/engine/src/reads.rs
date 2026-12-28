//! Host reads of logits rows, as far as each asks.

use crate::pick::selected;
use crate::target::can_queue_commit;
use crate::{Engine, Error, Head, Row, ends};
use std::sync::Arc;
use std::time::Instant;
use tessera_engine_hooks::sample::{
    Ask, AskFrom, Floats, RowRead, RowReads, Sampler, Tops, join_tops, pack_tops,
};
use tessera_engine_hooks::{LogitsAsked, Pick, TapCb, TapsBuf, VerifyOut, top1_lp};
use tessera_graph::{Placement, Role};
use tessera_lower::{CacheKey, Plan, Slot, Wants};
use tessera_run::{Best, CutRow, join_bars, join_cuts, pack_bars, pack_cuts};

tessera_engine_settings::declare_registry!(ROWS = "logits_rows");
tessera_engine_settings::declare_metric!(CUT in ROWS = Counter "tessera:logits_rows_cut_total", "Logits rows read as their best few logits.");
tessera_engine_settings::declare_metric!(WHOLE in ROWS = Counter "tessera:logits_rows_whole_total", "Asked logits rows read whole.");

/// Each rank's first logits column, and its column count.
type Columns = [(usize, usize)];

/// Rows to cut right behind a launch, then their cuts.
#[derive(Default)]
pub(crate) struct Behind {
    rows: Vec<CutRow>,
    /// This rank's part of a row, in columns.
    width: usize,
    /// Which of the launch's outputs are the logits.
    pub(crate) output: usize,
    got: Option<(Slot, Vec<Option<Best>>)>,
}

impl Behind {
    pub(crate) fn any(&self) -> bool {
        !self.rows.is_empty()
    }
}

/// The cuts that answer `asks`, where one can.
pub(crate) fn cuts_of(asks: &[(u32, &AskFrom<'_>)]) -> Vec<CutRow> {
    asks.iter().filter_map(|(row, a)| a.cut(*row)).collect()
}

/// `cuts_of` for a rank's columns, `most` kept at most.
fn part_cuts(asks: &[(u32, &AskFrom<'_>)], most: usize) -> Vec<CutRow> {
    let cuts = asks.iter().filter_map(|(row, a)| a.part_cut(*row, most));
    cuts.collect()
}

/// Most row counts whose check plans are remembered.
const CHECKS: usize = 8;

/// Check plans by their rows, and the expected one.
#[derive(Default)]
pub(crate) struct Checks {
    seen: Vec<(usize, CacheKey)>,
    next: Option<CacheKey>,
}

impl Checks {
    /// Names the check's rows that may follow a draft head.
    pub(crate) fn expect(&mut self, rows: usize) {
        let seen = self.seen.iter().find(|(n, _)| *n == rows);
        self.next = seen.map(|(_, key)| key.clone());
    }

    fn note(&mut self, rows: usize, key: &CacheKey) {
        if self.seen.iter().any(|(n, k)| *n == rows && k == key) {
            return;
        }
        self.seen.retain(|(n, _)| *n != rows);
        self.seen.truncate(CHECKS - 1);
        self.seen.insert(0, (rows, key.clone()));
    }
}

/// The logits columns a rank holds, and what they score.
pub(crate) struct Own {
    pub(crate) first: usize,
    pub(crate) width: usize,
    /// Every column's token id, if not its number.
    pub(crate) ids: Option<Arc<[u32]>>,
}

impl Own {
    /// The token id this rank's `column` scores.
    fn token(&self, column: u32) -> u32 {
        let at = self.first + column as usize;
        self.ids.as_ref().map_or(at as u32, |ids| ids[at])
    }
}

impl Engine {
    /// Most logits a row cut keeps, zero without one.
    fn cut_most(&mut self) -> usize {
        self.runner.row_cut().map_or(0, |c| c.most())
    }

    /// One launch of `rows`, the likeliest ids after `picks`.
    pub(crate) fn launch(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        head: Head,
    ) -> Result<Vec<u32>, Error> {
        let wants = Wants::role(&self.graph, self.entry(&head)?, Role::Tokens);
        let outputs = self.run(rows, picks, head, wants)?;
        let ran = Instant::now();
        let mut ids = self.runner.ids(outputs[0])?;
        ids.truncate(picks.len());
        self.runner.note("engine: ids", ran.elapsed().as_secs_f64());
        self.report();
        Ok(ids)
    }

    /// One launch and its reads, `rows` cut right behind it.
    pub(crate) fn cutting<T>(
        &mut self,
        (rows, width): (Vec<CutRow>, usize),
        launch: impl FnOnce(&mut Self) -> Result<T, Error>,
    ) -> Result<T, Error> {
        self.behind = Behind::default();
        if self.runner.row_cut().is_some_and(|c| c.behind()) {
            (self.behind.rows, self.behind.width) = (rows, width);
        }
        let ran = launch(self);
        self.behind = Behind::default();
        ran
    }

    /// Runs the forward and its cut, waiting once for both.
    pub(crate) fn run_cut(&mut self, outputs: &[Slot], cuts: Behind) -> Result<(), Error> {
        let slot = *outputs.get(cuts.output).ok_or(Error::Rows)?;
        let forward = self.runner.plan().forward();
        self.runner.queue(forward)?;
        let best = self.cut_rows(slot, cuts.width, &cuts.rows)?;
        // The cut waited for the forward, too.
        self.runner.check_sums()?;
        let got = Some((slot, best));
        self.behind = Behind { got, ..cuts };
        Ok(())
    }

    /// Each `width` wide row cut as asked, or `None`.
    fn cut_rows(
        &mut self,
        slot: Slot,
        width: usize,
        cuts: &[CutRow],
    ) -> Result<Vec<Option<Best>>, Error> {
        if let Some((at, best)) = self.behind.got.take()
            && at == slot
            && self.behind.rows == cuts
        {
            return Ok(best);
        }
        match self.runner.row_cut() {
            Some(cutter) if !cuts.is_empty() => Ok(cutter.cut(slot, width, cuts)?),
            _ => Ok(vec![None; cuts.len()]),
        }
    }

    /// Every rank's bytes. Where one has none, all fail.
    fn swap_parts(&mut self, mine: Result<Vec<u8>, Error>) -> Result<Vec<Vec<u8>>, Error> {
        let parts = self.exchange(mine.as_deref().unwrap_or_default())?;
        if parts.iter().any(Vec::is_empty) {
            self.agree_prep(mine)?;
            return Err(Error::Wire);
        }
        Ok(parts)
    }

    /// Whole rows' cuts, joined from every rank's `columns`.
    fn cut_columns(
        &mut self,
        slot: Slot,
        columns: &Columns,
        asks: &[(u32, &AskFrom<'_>)],
    ) -> Result<Vec<Option<Best>>, Error> {
        let cuts = part_cuts(asks, self.cut_most());
        let (first, width) = columns[self.device.rank as usize];
        let mut own = Vec::new();
        let bars = self.cut_rows(slot, width, &cuts).map(|cuts| {
            own = cuts;
            pack_bars(&own)
        });
        let bars = join_bars(&self.swap_parts(bars)?, cuts.len()).ok_or(Error::Wire)?;
        // Only logits from the highest bar up travel.
        let parts = self.swap_parts(Ok(pack_cuts(&own, &bars, first as u32)))?;
        join_cuts(&parts, &bars).ok_or(Error::Wire)
    }

    /// Reads `rows` whole, each rank sending its `columns`.
    fn read_columns(
        &mut self,
        slot: Slot,
        columns: &Columns,
        rows: &[u32],
    ) -> Result<Vec<Floats>, Error> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let own = self.read_whole(slot, columns[self.device.rank as usize].1, rows);
        let bytes = |own: Vec<Floats>| {
            let floats = own.iter().flat_map(|row| row.iter());
            floats.flat_map(|v| v.to_le_bytes()).collect()
        };
        let parts = self.swap_parts(own.map(bytes))?;
        let vocab = columns.iter().map(|c| c.1).sum();
        let mut whole: Vec<Floats> = rows.iter().map(|_| Floats::stale(vocab)).collect();
        for (part, &(first, width)) in parts.iter().zip(columns) {
            let words = part.as_chunks::<4>().0;
            if words.len() != rows.len() * width {
                return Err(Error::Wire);
            }
            for (row, words) in whole.iter_mut().zip(words.chunks(width)) {
                let to = row[first..first + width].iter_mut();
                to.zip(words)
                    .for_each(|(to, w)| *to = f32::from_le_bytes(*w));
            }
        }
        Ok(whole)
    }

    /// Reads rows cut where that fits, from all ranks' `columns`.
    fn read_fit(
        &mut self,
        slot: Slot,
        (vocab, columns): (usize, &Columns),
        asks: &[(u32, &AskFrom<'_>)],
    ) -> Result<Vec<RowRead>, Error> {
        let mut best = match columns {
            [] => self.cut_rows(slot, vocab, &cuts_of(asks))?,
            _ => self.cut_columns(slot, columns, asks)?,
        }
        .into_iter();
        let mut fit = |ask: &AskFrom<'_>| {
            let best = (!ask.whole()).then(|| best.next()).flatten().flatten();
            best.filter(|b| ask.fits(b, vocab)).map(RowRead::Best)
        };
        let mut reads: Vec<_> = asks.iter().map(|(_, ask)| fit(ask)).collect();
        let left = asks.iter().zip(&reads).filter(|(_, r)| r.is_none());
        let left: Vec<u32> = left.map(|(a, _)| a.0).collect();
        CUT.add((asks.len() - left.len()) as u64);
        WHOLE.add(left.len() as u64);
        let whole = match columns {
            [] => self.read_whole(slot, vocab, &left)?,
            _ => self.read_columns(slot, columns, &left)?,
        };
        let empty = reads.iter_mut().filter(|r| r.is_none());
        for (read, row) in empty.zip(whole) {
            *read = Some(RowRead::Full(row));
        }
        let reads: Option<Vec<RowRead>> = reads.into_iter().collect();
        reads.ok_or(Error::Scores)
    }

    /// Reads `rows` whole, into reused memory where it can.
    fn read_whole(&mut self, slot: Slot, vocab: usize, rows: &[u32]) -> Result<Vec<Floats>, Error> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(cutter) = self.runner.row_cut() {
            let mut all: Vec<Floats> = rows.iter().map(|_| Floats::stale(vocab)).collect();
            let mut to: Vec<&mut [f32]> = all.iter_mut().map(|r| &mut r[..]).collect();
            if cutter.read_rows(slot, vocab, rows, &mut to)? {
                return Ok(all);
            }
        }
        let row = |&r: &u32| {
            let at = r as usize * vocab;
            self.read_span(slot, at..at + vocab).map(Floats::from)
        };
        rows.iter().map(row).collect()
    }

    /// `last_logits`, each row as far as its `ask` needs.
    pub(crate) fn last_reads<'b>(
        &mut self,
        rows: &[Row],
        ask: impl Fn(usize, usize) -> AskFrom<'b>,
    ) -> Result<(RowReads, usize), Error> {
        let most = self.cut_most();
        if most == 0 {
            let (all, vocab) = self.last_logits(rows)?;
            return Ok((RowReads::All(all), vocab));
        }
        let vocab = self.vocab.ok_or(Error::Scores)?;
        let picks = ends(rows);
        let asks: Vec<AskFrom<'_>> = (0..picks.len()).map(|k| ask(k, most)).collect();
        let none = RowRead::Best(Default::default());
        let reads = self.bounded_picks(rows, &picks, none, |e, chunk, local, idx| {
            let wants = Wants::role(&e.graph, e.full, Role::Logits);
            let sub = selected(&asks, idx);
            let sub: Vec<_> = (0u32..).zip(sub.iter()).collect();
            let reads = e.cutting((cuts_of(&sub), vocab), |e| {
                let out = e.run(chunk, local, Head::Full(None), wants)?[0];
                e.read_fit(out, (vocab, &[]), &sub)
            })?;
            e.report();
            Ok(reads)
        })?;
        Ok((RowReads::Each(reads), vocab))
    }

    /// Launches `picks`' logits and reads what `asks` need.
    pub(crate) fn logits_of_asks(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        asks: &[Ask],
        (taps, peek): (bool, bool),
    ) -> Result<LogitsAsked, Error> {
        let vocab = self.agreed_vocab()?;
        // Picks past the asks only pad the launch.
        if asks.len() > picks.len() {
            return Err(Error::Rows);
        }
        let head = (Head::Full(None), peek);
        let first = &[Role::Logits];
        let asks: Vec<_> = (0u32..).zip(asks).collect();
        let (reads, taps) = self.cutting((cuts_of(&asks), vocab), |e| {
            let (out, taps) = e.tapped(rows, picks, head, first, (taps, false), None)?;
            let reads = e.read_fit(out[0], (vocab, &[]), &asks);
            Ok((e.agree_prep(reads)?, taps))
        })?;
        self.report();
        Ok((reads, vocab, taps))
    }

    /// The logits columns each rank returns in `entry`, if any.
    fn own_columns(&self, entry: usize) -> Option<Vec<(usize, usize)>> {
        let mut outputs = self.graph.entries[entry].outputs.iter();
        let own = outputs.find(|o| o.role == Role::OwnLogits)?;
        let Placement::Split { groups, .. } = self.graph.node(own.node).ty.placement else {
            return None;
        };
        let vocab = crate::width(&self.graph, entry, Role::Logits)?;
        let parts = self.control.is_some().then(|| self.device.division())?;
        let ranks = 0..parts.ranks();
        ranks.map(|r| parts.split_part(vocab, groups, r)).collect()
    }

    /// This rank's first logits column in `entry`, and their count.
    pub(crate) fn own_part(&self, entry: usize) -> Option<(usize, usize)> {
        Some(self.own_columns(entry)?[self.device.rank as usize])
    }

    /// The results of checks where each rank picks, if any.
    pub(crate) fn own_wants(&self) -> Option<Wants> {
        let own = [Role::OwnLogits, Role::Taps];
        self.own_columns(self.full)?;
        Some(Wants::roles(&self.graph, self.full, &own))
    }

    /// Whether ranks can answer `picks` from their own columns.
    pub(crate) fn joins(&self, picks: &[Pick]) -> bool {
        let near = |p: &Pick| match p {
            Pick::Top => true,
            Pick::Cut(ask) => !ask.whole() && !ask.masked(),
            Pick::Host | Pick::Draw(_) => false,
        };
        picks.iter().all(near) && self.own_part(self.full).is_some()
    }

    /// `verify_picks`, whose plan the next draft heads may bind.
    pub(crate) fn checked(
        &mut self,
        rows: &[Row],
        picks: &[Pick],
        on_taps: Option<TapCb<'_>>,
    ) -> Result<(VerifyOut, TapsBuf), Error> {
        let out = self.verify_picks(rows, picks, on_taps)?;
        if let Some(key) = self.plans.last_key() {
            self.checks.note(rows.len(), key);
        }
        Ok(out)
    }

    /// Cuts `asks` while binding `next`. `None` where a row misses.
    fn read_early(
        &mut self,
        next: Arc<Plan>,
        (slot, width): (Slot, usize),
        asks: &[(u32, &AskFrom<'_>)],
    ) -> Result<Option<Vec<RowRead>>, Error> {
        let cuts = cuts_of(asks);
        let started = match self.runner.row_cut() {
            Some(cutter) if cuts.len() == asks.len() => cutter.start(slot, width, &cuts)?,
            _ => false,
        };
        if !started {
            return Ok(None);
        }
        let head = Arc::clone(&self.runner.base().plan);
        let bound = self.runner.replan_shared(next);
        let cutter = self.runner.row_cut().ok_or(Error::Scores)?;
        let best = cutter.take()?;
        let fit = |((_, ask), best): (&(u32, &AskFrom<'_>), Option<Best>)| {
            best.filter(|b| ask.fits(b, width)).map(RowRead::Best)
        };
        let reads: Option<Vec<RowRead>> = asks.iter().zip(best).map(fit).collect();
        let back = match (&bound, &reads) {
            (Ok(()), Some(_)) => {
                CUT.add(asks.len() as u64);
                Ok(())
            }
            // A failed switch may stop halfway.
            _ => self.runner.replan_shared(head),
        };
        // The first of two errors tells more.
        bound.and(back)?;
        Ok(reads)
    }

    /// Votes on `ran`, then joins the rows' best `k` logits.
    fn own_tops(
        &mut self,
        ran: Result<(), Error>,
        (slot, own): (Slot, &Own),
        (rows, k): (usize, usize),
        next: Option<Arc<Plan>>,
    ) -> Result<Vec<Tops>, Error> {
        let mine = ran.and_then(|()| {
            let ask = match k <= self.cut_most() {
                true => AskFrom::likeliest(k),
                false => AskFrom::WHOLE,
            };
            let asks: Vec<_> = (0..rows as u32).map(|r| (r, &ask)).collect();
            let early = match next {
                Some(plan) => self.read_early(plan, (slot, own.width), &asks)?,
                None => None,
            };
            let reads = match early {
                Some(reads) => reads,
                None => self.read_fit(slot, (own.width, &[]), &asks)?,
            };
            // The read waited for launches still queued.
            self.runner.check_sums()?;
            Ok(pack_tops(&reads, |column| own.token(column), k))
        });
        let parts = self.swap_parts(mine)?;
        join_tops(&parts, rows, k).ok_or(Error::Wire)
    }

    /// `verify_picks` where each rank picks from its own columns.
    pub(crate) fn verify_own(
        &mut self,
        rows: &[Row],
        picks: &[Pick],
        on_taps: Option<TapCb<'_>>,
    ) -> Result<(VerifyOut, TapsBuf), Error> {
        let columns = self.own_columns(self.full).ok_or(Error::Scores)?;
        let (first, width) = columns[self.device.rank as usize];
        let all: Vec<u32> = (0..rows.len() as u32).collect();
        let head = (Head::Full(None), self.stateful || self.bounded.is_some());
        let own = &[Role::OwnLogits];
        let picks = Pick::cuts(picks).then(|| Pick::without_top(picks));
        let cuts = match &picks {
            Some(picks) => part_cuts(&Pick::apart(picks, false), self.cut_most()),
            None => all.iter().filter_map(|&r| AskFrom::TOP.cut(r)).collect(),
        };
        let (read, taps) = self.cutting((cuts, width), |e| {
            let (out, taps) = e.tapped(rows, &all, head, own, (true, false), on_taps)?;
            let Some(picks) = &picks else {
                let own = Own {
                    first,
                    width,
                    ids: None,
                };
                let tops = e.own_tops(Ok(()), (out[0], &own), (rows.len(), 1), None)?;
                return Ok((VerifyOut::Ids(tops.iter().map(|t| t.id).collect()), taps));
            };
            let vocab = columns.iter().map(|c| c.1).sum();
            let apart = Pick::apart(picks, false);
            let reads = e.read_fit(out[0], (vocab, &columns), &apart)?;
            let read = VerifyOut::mixed(Default::default(), (vocab, 0), picks, None);
            let read = read.with_reads(reads.into_iter().map(Some).collect());
            Ok((read, taps))
        })?;
        self.report();
        Ok((read, taps.expect("taps were asked for")))
    }

    /// Runs the forward. A cut of `k` logits awaits it.
    fn run_ahead(&mut self, k: usize) -> Result<(), Error> {
        let plan = self.runner.plan();
        let steps = plan.forward();
        let queues = can_queue_commit(&plan.steps[steps.clone()], self.runner.held());
        let ran = match queues && k <= self.cut_most() {
            true => self.runner.queue(steps),
            false => self.runner.submit(steps),
        };
        ran.map_err(Error::from)
    }

    /// Launches a draft head and joins the ranks' best logits.
    pub(crate) fn finish_own(
        &mut self,
        rows: usize,
        (slot, own): (Slot, Own),
        top_k: Option<usize>,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>), Error> {
        let k = top_k.unwrap_or(1);
        let ran = self.run_ahead(k);
        // Ranks may switch unlike, so votes rule this out.
        let next = self.checks.next.take();
        let next = next.filter(|_| !self.runner.base().votes_replans);
        let next = next.and_then(|key| self.plans.peek_plan(&key));
        let tops = self.own_tops(ran, (slot, &own), (rows, k), next)?;
        let lp = |logits: &[f32]| top1_lp(logits.first().copied(), logits.iter().copied());
        let lps = top_k.map(|_| tops.iter().map(|t| lp(&t.logits)).collect());
        Ok((tops.iter().map(|t| t.id).collect(), lps))
    }

    /// Draws an anchor at `unit` from the only row.
    pub(crate) fn draw_first(
        &mut self,
        slot: Slot,
        vocab: usize,
        sampler: &Sampler,
        unit: f32,
    ) -> Result<u32, Error> {
        let ask = sampler.next_ask(None, self.cut_most());
        let mut read = RowReads::Each(self.read_fit(slot, (vocab, &[]), &[(0, &ask)])?);
        let (weights, _) = read.weigh((0, vocab), sampler, (None, &[]), (unit, None));
        Ok(weights.draw(unit))
    }

    /// Reads verify ids and picked logits for `n` rows.
    pub(crate) fn read_mixed(
        &mut self,
        (tok, slot): (Option<Slot>, Option<Slot>),
        n: usize,
        picks: &[Pick],
        vocab: usize,
    ) -> Result<VerifyOut, Error> {
        let mut ids = match tok {
            Some(s) => self.runner.ids(s)?,
            None => Vec::new(),
        };
        if tok.is_some() && ids.len() < n {
            return Err(Error::Rows);
        }
        let slot = slot.ok_or(Error::Scores)?;
        if n.checked_mul(vocab).is_none_or(|need| slot.len < need) {
            return Err(Error::Scores);
        }
        ids.truncate(n);
        if picks.contains(&Pick::Top) {
            let top = |r: usize| picks[r] == Pick::Top;
            crate::sample::check_top(&mut ids, top, vocab, |at| self.read_span(slot, at))?;
        }
        let drawn = self.runner.verify_rows(slot, vocab, &Pick::draws(picks))?;
        let apart = Pick::apart(picks, drawn.is_some());
        if !apart.is_empty() {
            let mut reads = vec![None; picks.len()];
            let each = self.read_fit(slot, (vocab, &[]), &apart)?;
            for ((row, _), read) in apart.iter().zip(each) {
                reads[*row as usize] = Some(read);
            }
            let out = VerifyOut::mixed((ids, Vec::new()), (vocab, 0), picks, drawn);
            return Ok(out.with_reads(reads));
        }
        let span = Pick::span(picks, drawn.is_some());
        let logits = self.read_span(slot, span.start * vocab..span.end * vocab)?;
        Ok(VerifyOut::mixed(
            (ids, logits),
            (vocab, span.start),
            picks,
            drawn,
        ))
    }
}
