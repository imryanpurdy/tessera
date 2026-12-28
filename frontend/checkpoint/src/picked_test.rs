use crate::{Error, Offer, PickedRows, Slice, Stored};
use std::sync::Arc;

/// Rows of two values. Row `r` packs as `r`'s bytes.
struct Rows(usize);

impl Offer for Rows {
    fn slices(&self) -> Vec<Slice> {
        vec![Slice::new("head".into(), vec![self.0, 2], Stored::BF16)]
    }
    fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        Err(Error::DType(name.into()))
    }
    fn float_rows(&self, _: &str, (first, n): (usize, usize)) -> Result<Vec<f32>, Error> {
        let row = |r: usize| [r as f32, -(r as f32)];
        Ok((first..first + n).flat_map(row).collect())
    }
    fn packed(&self, name: &str) -> Result<Vec<u8>, Error> {
        Err(Error::DType(name.into()))
    }
    fn packed_rows(&self, _: &str, (first, n): (usize, usize)) -> Result<Vec<u8>, Error> {
        Ok(bytes(first as u32..(first + n) as u32))
    }
}

fn bytes(rows: impl IntoIterator<Item = u32>) -> Vec<u8> {
    rows.into_iter().flat_map(u32::to_le_bytes).collect()
}

fn pick(from: &str, ids: &[u32]) -> Result<PickedRows, Error> {
    PickedRows::new(Box::new(Rows(5000)), (from, "short"), ids.into())
}

#[test]
fn picks_rows() {
    let ids: Arc<[u32]> = (0..5000).filter(|i| i % 3 == 1).collect();
    let short = pick("head", &ids).unwrap();
    let want = Slice::new("short".into(), vec![ids.len(), 2], Stored::BF16);
    assert_eq!(short.slices(), [want]);
    let all = bytes(ids.iter().copied());
    assert_eq!(short.packed("short").unwrap(), all);
    // A rank's share may start and end anywhere.
    let share = short.packed_axis("short", 0, (1000, 600)).unwrap();
    assert_eq!(share, all[4000..6400]);
    let floats = short.float_rows("short", (7, 2)).unwrap();
    assert_eq!(floats, [22.0, -22.0, 25.0, -25.0]);
    assert_eq!(short.floats("short").unwrap().len(), 2 * ids.len());
}

#[test]
fn refuses_bad_rows() {
    for ids in [&[][..], &[2, 1], &[4, 4], &[4999, 5000]] {
        assert!(matches!(pick("head", ids), Err(Error::Format(_))));
    }
    assert!(matches!(pick("tail", &[1]), Err(Error::Missing(_))));
}
