//! Looks rows up into new memory or a loan.

use super::{PleInner, PleStore, format};
use crate::Row;
use std::io;
use tessera_interp::Tensor;

/// Lends floats of a shape. They may hold anything.
pub type Lend<'a> = &'a mut dyn FnMut(&[usize]) -> Option<Tensor>;

/// Lends nothing: rows go into new memory.
pub(super) fn no_loan(_: &[usize]) -> Option<Tensor> {
    None
}

/// A tensor of `shape` that `fill` writes whole.
fn filled_by(
    shape: Vec<usize>,
    lend: Lend<'_>,
    fill: impl FnOnce(&mut [f32]) -> io::Result<()>,
) -> io::Result<Tensor> {
    if let Some(mut lent) = lend(&shape) {
        let mut view = lent.view_mut();
        fill(view.as_f32_mut().map_err(io::Error::other)?)?;
        return Ok(lent);
    }
    let mut out = vec![0.0f32; shape.iter().product()];
    fill(&mut out)?;
    Ok(Tensor::f32(shape, out))
}

impl PleInner {
    /// Zeroes what has no row, then writes the cached rows.
    pub(super) fn prepare_all(&mut self, out: &mut [f32]) {
        for &(at, dim) in &self.blank {
            out[at..at + dim].fill(0.0);
        }
        for (table, jobs) in self.tables.iter_mut().zip(&self.jobs) {
            table.prepare(jobs, Some(out));
        }
    }

    pub(super) fn fill_vec(
        &mut self,
        rows: &[Row],
        filled: usize,
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
        shard: Option<(usize, usize)>,
    ) -> io::Result<Vec<f32>> {
        let width = shard.map_or(self.embed_dim, |(_, w)| self.embed_dim / w);
        let out_rows = own.map_or(filled, |(lo, hi)| hi - lo);
        let mut out = vec![0.0f32; out_rows * width];
        self.fill_rows(rows, filled, own, inv, shard, &mut out)?;
        Ok(out)
    }

    /// Writes all of `out`, whatever it held.
    fn fill_rows(
        &mut self,
        rows: &[Row],
        filled: usize,
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
        shard: Option<(usize, usize)>,
        out: &mut [f32],
    ) -> io::Result<()> {
        self.begin_fill(rows, filled, own, inv, shard, out)?;
        self.finish_fill(out, (rows.len(), filled), own, inv, shard)
    }

    pub(super) fn fill(
        &mut self,
        rows: &[Row],
        filled: usize,
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
        lend: Lend<'_>,
    ) -> io::Result<Tensor> {
        let out_rows = own.map_or(filled, |(lo, hi)| hi - lo);
        filled_by(vec![out_rows, self.embed_dim], lend, |out| {
            self.fill_rows(rows, filled, own, inv, None, out)
        })
    }

    fn fill_tokens(&mut self, tokens: &[u32], filled: usize, lend: Lend<'_>) -> io::Result<Tensor> {
        let width = self.embed_dim;
        filled_by(vec![filled, width], lend, |out| {
            if tokens.is_empty() {
                out.fill(0.0);
            }
            self.prep_jobs();
            for (r, &tok) in tokens.iter().enumerate() {
                self.hash_into(&[tok as i32]);
                self.queue_ids_buf(Some(r * width), None);
            }
            self.prepare_all(out);
            self.run_spans(Some(out))?;
            format::pad_tail(out, tokens.len(), filled, width, None);
            Ok(())
        })
    }
}

impl PleStore {
    /// Fills `[filled, embed_dim]` direct embeddings for `tokens`.
    pub fn fill_tokens(&mut self, tokens: &[u32], filled: usize) -> io::Result<Tensor> {
        self.fill_tokens_lent(tokens, filled, &mut no_loan)
    }

    /// As `fill_tokens`, into memory from `lend` if there is.
    pub fn fill_tokens_lent(
        &mut self,
        tokens: &[u32],
        filled: usize,
        lend: Lend<'_>,
    ) -> io::Result<Tensor> {
        self.last_warm.clear();
        self.state
            .reclaim(self.bg.as_ref())
            .fill_tokens(tokens, filled, lend)
    }
}
