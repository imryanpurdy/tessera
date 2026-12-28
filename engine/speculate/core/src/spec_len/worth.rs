//! A draft pays if its chance beats speed times price.

use super::{CostModel, LoadDepth, SpecLen, batch_should_chain};
use tessera_engine_hooks::{mtp_row_bucket, row_bucket};

/// Share of older rounds that each round keeps.
const KEEP: f64 = 0.99;
/// Tokens an answer counts as written before its first round.
const HEAD: f64 = 40.0;
/// Plain rounds that each of those tokens took.
const USUAL: f64 = 0.85;

/// Fixed prices, and the speed of one answer so far.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Worth {
    prices: CostModel,
    /// Milliseconds of each further stream in a drafter launch.
    pub(super) wide_ms: f64,
    /// Decayed weight of the head start.
    head: f64,
    tokens: f64,
    /// Time so far, counted in plain rounds.
    spent: f64,
}

impl Worth {
    pub(super) fn new(prices: CostModel, wide_ms: f64) -> Self {
        Self {
            prices,
            wide_ms,
            head: HEAD,
            tokens: 0.0,
            spent: 0.0,
        }
    }

    /// The same prices for a new answer.
    pub(super) fn fresh(&self) -> Self {
        Self::new(self.prices, self.wide_ms)
    }

    /// A check of `rows` at the size it is padded to.
    fn check_ms(&self, rows: usize) -> f64 {
        self.prices.verify_ms(row_bucket(rows))
    }

    /// Draft step `step`, from zero, of `streams`.
    fn draft_ms(&self, step: usize, streams: usize) -> f64 {
        let each = match step {
            0 => self.prices.draft_round_ms,
            _ => self.prices.draft_each_ms,
        };
        each + self.wide_ms * mtp_row_bucket(streams).saturating_sub(1) as f64
    }

    /// Tokens a ms of this answer among `streams`.
    fn speed(&self, streams: usize) -> f64 {
        let plain = self.check_ms(streams).max(1e-6);
        (self.tokens + self.head) / ((self.spent + self.head * USUAL) * plain)
    }

    /// Counts a check of `rows` for `streams` that wrote `tokens`.
    fn note_check(&mut self, streams: usize, rows: usize, tokens: usize) {
        let plain = self.check_ms(streams).max(1e-6);
        self.head *= KEEP;
        self.tokens = self.tokens * KEEP + tokens as f64;
        self.spent = self.spent * KEEP + self.check_ms(rows) / plain;
    }

    /// Counts drafter launches that made `depths`, one a stream.
    fn note_drafts(&mut self, depths: &[usize]) {
        let steps = depths.iter().copied().max().unwrap_or(0);
        let ms = |s| self.draft_ms(s, depths.iter().filter(|&&d| d > s).count());
        let drafts: f64 = (0..steps).map(ms).sum();
        self.spent += drafts / self.check_ms(depths.len()).max(1e-6);
    }

    /// Checks to make of `chances`, best first, and their gain.
    fn best(&self, chances: &[f64], streams: usize, speed: f64) -> (usize, f64) {
        let plain = self.check_ms(streams);
        let (mut sum, mut best) = (0.0, (0, 0.0));
        for (i, chance) in chances.iter().enumerate() {
            sum += chance;
            let gain = sum - speed * (self.check_ms(streams + i + 1) - plain);
            if gain > best.1 {
                best = (i + 1, gain);
            }
        }
        best
    }
}

impl SpecLen {
    /// Whether fixed prices and the average speed set draft counts.
    pub fn weighs(&self) -> bool {
        self.worth.is_some()
    }

    /// Counts a check of `rows` for `streams` that wrote `tokens`.
    pub fn note_check(&mut self, streams: usize, rows: usize, tokens: usize) {
        if let Some(w) = &mut self.worth {
            w.note_check(streams, rows, tokens);
        }
    }

    /// Counts drafter launches that made `depths`, one a stream.
    pub fn note_drafts(&mut self, depths: &[usize]) {
        if let Some(w) = &mut self.worth {
            w.note_drafts(depths);
        }
    }

    /// The chance that drafts `1..=j` all hit, for each `j`.
    fn chances(&self, lp: Option<&[f32]>, upto: usize) -> impl Iterator<Item = f64> {
        let mut all = 1.0;
        (1..=upto).map(move |j| {
            all *= self.cond(j, lp.and_then(|l| l.get(j - 1).copied()));
            all
        })
    }
}

/// One stream's best count to `limit`: count, tokens, ms, gain.
fn lone(
    (spec, w): (&SpecLen, &Worth),
    lp: Option<&[f32]>,
    (limit, drafted): (usize, usize),
) -> (usize, f64, f64, f64) {
    let speed = w.speed(1);
    let cost = |k: usize| {
        let drafts: f64 = (0..k.max(drafted)).map(|s| w.draft_ms(s, 1)).sum();
        w.check_ms(1 + k) + drafts
    };
    let mut best = (0, 1.0, cost(0), 1.0 - speed * cost(0));
    if !spec.allow_zero {
        best.3 = f64::NEG_INFINITY;
    }
    let mut tokens = 1.0;
    for (i, chance) in spec.chances(lp, limit).enumerate() {
        tokens += chance;
        let (k, ms) = (i + 1, cost(i + 1));
        if tokens - speed * ms > best.3 + 1e-9 {
            best = (k, tokens, ms, tokens - speed * ms);
        }
    }
    best
}

/// `SpecLen::pick` by worth.
pub(super) fn pick(
    spec: &SpecLen,
    w: &Worth,
    lp: Option<&[f32]>,
    (limit, drafted): (usize, usize),
) -> (usize, f64) {
    let (k, tokens, ms, _) = lone((spec, w), lp, (limit, drafted));
    (k, tokens / ms.max(1e-6))
}

/// Whether one stream with `n` drafts should make another.
pub(super) fn more(spec: &SpecLen, w: &Worth, lp: Option<&[f32]>, n: usize) -> bool {
    let known = lp.map(|l| &l[..l.len().min(n)]);
    let gain = |n| lone((spec, w), known, (n, n)).3;
    n < spec.max_k && gain(n + 1) > gain(n)
}

/// Every chance of `depths`, as `(chance, stream, draft)`, best first.
fn ranked(specs: &[SpecLen], depths: &[usize], lps: &[Vec<f32>]) -> Vec<(f64, usize, usize)> {
    let mut all = Vec::with_capacity(depths.iter().sum());
    for (i, spec) in specs.iter().enumerate() {
        let of = spec.chances(Some(&lps[i]), depths[i]);
        all.extend(of.enumerate().map(|(j, p)| (p, i, j + 1)));
    }
    all.sort_by(|a, b| {
        (b.0.total_cmp(&a.0))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.1.cmp(&b.1))
    });
    all
}

/// The prices, and all answers' speed together.
fn shared(specs: &[SpecLen]) -> Option<(&Worth, f64)> {
    let speeds = (specs.iter()).map(|s| s.worth.as_ref().map(|w| w.speed(specs.len())));
    Some((specs.first()?.worth.as_ref()?, speeds.sum::<Option<f64>>()?))
}

/// Drafts of each stream to check, or `None` without prices.
pub(super) fn prune(specs: &[SpecLen], depths: &[usize], lps: &[Vec<f32>]) -> Option<Vec<usize>> {
    let (w, speed) = shared(specs)?;
    let all = ranked(specs, depths, lps);
    let chances: Vec<f64> = all.iter().map(|c| c.0).collect();
    let mut keep = vec![0; specs.len()];
    for &(_, i, j) in &all[..w.best(&chances, specs.len(), speed).0] {
        keep[i] = keep[i].max(j);
    }
    Some(keep)
}

/// The streams of `next` that draft one more step.
pub fn batch_chain(
    specs: &[SpecLen],
    depths: &[usize],
    lps: &[Vec<f32>],
    next: &[usize],
    load: Option<&LoadDepth>,
) -> Vec<usize> {
    chain(specs, depths, lps, next).unwrap_or_else(|| {
        match batch_should_chain(specs, depths, lps, next, load) {
            true => next.to_vec(),
            false => Vec::new(),
        }
    })
}

/// Streams of `next` that draft once more, or `None` without prices.
fn chain(
    specs: &[SpecLen],
    depths: &[usize],
    lps: &[Vec<f32>],
    next: &[usize],
) -> Option<Vec<usize>> {
    let (w, speed) = shared(specs)?;
    let n = specs.len();
    let have: Vec<f64> = ranked(specs, depths, lps).iter().map(|c| c.0).collect();
    let mut new: Vec<(f64, usize)> = next
        .iter()
        .map(|&i| {
            let chance = specs[i].chances(Some(&lps[i]), depths[i] + 1).last();
            (chance.unwrap_or(0.0), i)
        })
        .collect();
    new.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let now = w.best(&have, n, speed).1;
    let step = depths.iter().copied().max().unwrap_or(0);
    let mut best = (0, 0.0);
    for m in 1..=new.len() {
        let mut all: Vec<f64> = have.clone();
        all.extend(new[..m].iter().map(|c| c.0));
        all.sort_by(|a, b| b.total_cmp(a));
        let gain = w.best(&all, n, speed).1 - now - speed * w.draft_ms(step, m);
        if gain > best.1 {
            best = (m, gain);
        }
    }
    let mut go: Vec<usize> = new[..best.0].iter().map(|c| c.1).collect();
    go.sort_unstable();
    Some(go)
}
