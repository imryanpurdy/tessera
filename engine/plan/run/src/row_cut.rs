//! Cuts logits rows before the host reads them.

use crate::Error;
use tessera_lower::Slot;

/// A logits row, and which of its logits to return.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CutRow {
    pub row: u32,
    /// The best logits to keep. Zero leaves it to `drop`.
    pub keep: u32,
    /// Leaves out logits this far below the best one.
    pub drop: f32,
}

/// Every finite logit of one row from `bar` up.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Best {
    /// The least logit asked for, in `total_cmp` order.
    pub bar: f32,
    /// Ids and logits, in any order.
    pub logits: Vec<(u32, f32)>,
}

/// Reads logits rows cut, or whole through held memory.
pub trait RowCut {
    /// Most logits a cut keeps, zero where off.
    fn most(&self) -> usize;

    /// Whether batches with a grammar row cut too.
    fn guided(&self) -> bool;

    /// Whether a launch may still run when its cut queues.
    fn behind(&self) -> bool {
        false
    }

    /// Each row's logits as asked, or `None`. Always waits.
    fn cut(
        &mut self,
        slot: Slot,
        vocab: usize,
        rows: &[CutRow],
    ) -> Result<Vec<Option<Best>>, Error>;

    /// Queues a `cut` for `take`. False where it cannot.
    fn start(&mut self, _slot: Slot, _vocab: usize, _rows: &[CutRow]) -> Result<bool, Error> {
        Ok(false)
    }

    /// Waits for the queued cut and gives its rows.
    fn take(&mut self) -> Result<Vec<Option<Best>>, Error> {
        Ok(Vec::new())
    }

    /// Fills `to` with whole `rows`. False leaves it as is.
    fn read_rows(
        &mut self,
        slot: Slot,
        vocab: usize,
        rows: &[u32],
        to: &mut [&mut [f32]],
    ) -> Result<bool, Error>;
}

/// The bar of a row that a rank cannot cut.
const NO_BAR: f32 = f32::NAN;

/// Packs the bar of each of a rank's `cuts`.
pub fn pack_bars(cuts: &[Option<Best>]) -> Vec<u8> {
    let bar = |c: &Option<Best>| c.as_ref().map_or(NO_BAR, |c| c.bar);
    cuts.iter().flat_map(|c| bar(c).to_le_bytes()).collect()
}

/// Each row's highest bar. `None` where a part misfits.
pub fn join_bars(parts: &[Vec<u8>], rows: usize) -> Option<Vec<Option<f32>>> {
    if parts.is_empty() || parts.iter().any(|p| p.len() != rows * 4) {
        return None;
    }
    let bar = |part: &Vec<u8>, row: usize| f32::from_le_bytes(part.as_chunks().0[row]);
    let highest = |row| {
        let bars = parts
            .iter()
            .map(|p| Some(bar(p, row)).filter(|b| !b.is_nan()));
        let bars: Vec<f32> = bars.collect::<Option<_>>()?;
        bars.into_iter().max_by(f32::total_cmp)
    };
    Some((0..rows).map(highest).collect())
}

/// Packs a rank's logits from `bars` up, columns from `first`.
pub fn pack_cuts(cuts: &[Option<Best>], bars: &[Option<f32>], first: u32) -> Vec<u8> {
    let mut words = Vec::with_capacity(cuts.len() * 16);
    for (cut, bar) in cuts.iter().zip(bars) {
        let at = words.len();
        words.push(0);
        if let (Some(cut), Some(bar)) = (cut, bar) {
            let kept = cut.logits.iter().filter(|c| c.1.total_cmp(bar).is_ge());
            words.extend(kept.flat_map(|&(id, v)| [first + id, v.to_bits()]));
            words[at] = (words.len() - at) as u32 / 2;
        }
    }
    words.iter().flat_map(|w: &u32| w.to_le_bytes()).collect()
}

/// Whole rows' cuts from all ranks. `None` where parts misfit.
pub fn join_cuts(parts: &[Vec<u8>], bars: &[Option<f32>]) -> Option<Vec<Option<Best>>> {
    let all = |part: &Vec<u8>| -> Option<Vec<u32>> {
        let (words, rest) = part.as_chunks::<4>();
        let words = words.iter().map(|w| u32::from_le_bytes(*w));
        rest.is_empty().then(|| words.collect())
    };
    let parts: Vec<Vec<u32>> = parts.iter().map(all).collect::<Option<_>>()?;
    let mut left: Vec<&[u32]> = parts.iter().map(Vec::as_slice).collect();
    let mut rows = Vec::with_capacity(bars.len());
    for bar in bars {
        let mut logits = Vec::new();
        for part in &mut left {
            let (&n, rest) = part.split_first()?;
            let (pairs, rest) = rest.split_at_checked(2 * n as usize)?;
            let pairs = pairs.as_chunks::<2>().0.iter();
            logits.extend(pairs.map(|&[id, v]| (id, f32::from_bits(v))));
            *part = rest;
        }
        rows.push(bar.map(|bar| Best { bar, logits }));
    }
    left.iter().all(|p| p.is_empty()).then_some(rows)
}
