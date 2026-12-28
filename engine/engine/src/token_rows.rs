//! Token rows that a prompt piece and its drafter share.

use crate::{Engine, Error, Row};
use tessera_mem::Tensor;
use tessera_run::Run;

/// Launches of fewer rows keep none: they pass between slices.
const PIECE: usize = 128;

/// A prompt piece's rows on loan, already sent.
#[derive(Default)]
pub(crate) struct Sent {
    tokens: Vec<u32>,
    pub(crate) rows: Option<Tensor>,
}

impl Sent {
    /// Gives the loan back before a new piece of `rows`.
    pub(crate) fn forget(&mut self, rows: usize) {
        if rows >= PIECE {
            self.rows = None;
        }
    }

    /// Rows from the second on. The last token's hold junk.
    fn next(&mut self, tokens: &[u32], filled: usize) -> Option<Tensor> {
        let (_, known) = tokens.split_last()?;
        // Others ask between the slices. Their tokens differ.
        self.rows.take_if(|rows| {
            let width = rows.shape[1];
            self.tokens.get(1..) == Some(known) && rows.reframe(width, vec![filled, width])
        })
    }
}

/// Memory for `shape`, with room for a drafter's rows.
pub(crate) fn lend_rows(runner: &mut dyn Run, shape: &[usize]) -> Option<Tensor> {
    let &[rows, width] = shape else {
        return runner.lend(shape);
    };
    // Drafters round their rows up more, and start one later.
    let room = rows.next_power_of_two() + usize::from(rows >= PIECE);
    let mut lent = runner.lend(&[room, width])?;
    lent.reframe(0, vec![rows, width]).then_some(lent)
}

impl Engine {
    /// Keeps `sent` for the drafter, if it is on loan.
    pub(crate) fn keep_rows(&mut self, rows: &[Row], sent: &mut Tensor) {
        // Rows that hang on earlier tokens too are not shared.
        let single = self.ple.as_ref().is_some_and(|p| !p.is_stateful());
        if rows.len() < PIECE || !single || !sent.view().pinned() {
            return;
        }
        let rows = rows.iter().map(|r| r.token).collect();
        let gone = Tensor::f32(vec![0], Vec::new());
        self.sent = Sent {
            tokens: rows,
            rows: Some(std::mem::replace(sent, gone)),
        };
    }

    /// Host rows of `tokens`, the target's where they match.
    pub(crate) fn token_rows(
        &mut self,
        tokens: &[u32],
        filled: usize,
    ) -> Result<Option<Tensor>, Error> {
        let Some(ple) = &mut self.ple else {
            return Ok(None);
        };
        if let Some(mut rows) = self.sent.next(tokens, filled) {
            let last = ple.fill_tokens(&tokens[tokens.len() - 1..], 1)?;
            let last = last.floats().map_err(tessera_run::Error::from)?;
            let mut view = rows.view_mut();
            let all = view.as_f32_mut().map_err(tessera_run::Error::from)?;
            for row in all.chunks_mut(last.len()).skip(tokens.len() - 1) {
                row.copy_from_slice(last);
            }
            return Ok(Some(rows));
        }
        let lend = &mut |shape: &[usize]| lend_rows(&mut *self.runner, shape);
        Ok(Some(ple.fill_tokens_lent(tokens, filled, lend)?))
    }
}
