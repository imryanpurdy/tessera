//! Some rows of a matrix, offered as a tensor.

use crate::{Error, Offer, Slice};
use std::sync::Arc;

/// Picked rows read in one go.
const TOGETHER: usize = 1024;

/// Rows `ids` of the matrix `from`, offered as `slice`.
pub struct PickedRows {
    base: Box<dyn Offer>,
    from: String,
    ids: Arc<[u32]>,
    slice: Slice,
}

impl PickedRows {
    /// Offers ascending rows `ids` of `from` as `name`.
    pub fn new(
        base: Box<dyn Offer>,
        (from, name): (&str, &str),
        ids: Arc<[u32]>,
    ) -> Result<Self, Error> {
        let mut slices = base.slices().into_iter();
        let mut slice = slices
            .find(|s| s.name == from)
            .ok_or_else(|| Error::Missing(from.into()))?;
        let rows = slice.shape.first().map_or(0, |&n| n as u32);
        let fits = ids.last().is_some_and(|&id| id < rows);
        if slice.shape.len() != 2 || !fits || !ids.is_sorted_by(|a, b| a < b) {
            let why = format!("{from}: picked rows must ascend within {:?}", slice.shape);
            return Err(Error::Format(why));
        }
        slice.shape[0] = ids.len();
        slice.name = name.into();
        let from = from.into();
        Ok(Self {
            base,
            from,
            ids,
            slice,
        })
    }

    /// Picked rows `first..first + count`, from spans that `read` gives.
    fn gather<T: Clone>(
        &self,
        (first, count): (usize, usize),
        read: impl Fn((usize, usize)) -> Result<Vec<T>, Error>,
    ) -> Result<Vec<T>, Error> {
        let mut out = Vec::new();
        for ids in self.ids[first..first + count].chunks(TOGETHER) {
            let low = ids[0] as usize;
            let span = ids[ids.len() - 1] as usize + 1 - low;
            let rows = read((low, span))?;
            let width = rows.len() / span;
            for &id in ids {
                let at = (id as usize - low) * width;
                out.extend_from_slice(&rows[at..at + width]);
            }
        }
        Ok(out)
    }
}

impl Offer for PickedRows {
    fn slices(&self) -> Vec<Slice> {
        vec![self.slice.clone()]
    }
    fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        self.float_rows(name, (0, self.ids.len()))
    }
    fn float_rows(&self, _: &str, rows: (usize, usize)) -> Result<Vec<f32>, Error> {
        self.gather(rows, |span| self.base.float_rows(&self.from, span))
    }
    fn packed(&self, name: &str) -> Result<Vec<u8>, Error> {
        self.packed_rows(name, (0, self.ids.len()))
    }
    fn packed_rows(&self, _: &str, rows: (usize, usize)) -> Result<Vec<u8>, Error> {
        self.gather(rows, |span| self.base.packed_rows(&self.from, span))
    }
    fn packed_share(&self, name: &str, rows: (usize, usize)) -> Result<Vec<u8>, Error> {
        self.packed_rows(name, rows)
    }
}
