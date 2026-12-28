//! Rows' best logits, joined from all ranks' own.

use super::RowRead;
use std::cmp::Ordering;
use std::iter::repeat;

/// Stands where a rank has no more finite logits.
const NONE: f32 = f32::NAN;

/// A row's likeliest id, and its best logits in order.
#[derive(Clone, Debug, PartialEq)]
pub struct Tops {
    pub id: u32,
    pub logits: Vec<f32>,
}

/// Higher logits first, then lower ids. NaN is an error.
fn order(a: &(u32, f32), b: &(u32, f32)) -> Ordering {
    let likelier = b.1.partial_cmp(&a.1).expect("no NaN is left");
    likelier.then(a.0.cmp(&b.0))
}

/// The best `k` logits of `read`, lower ids first.
fn best(read: &RowRead, k: usize) -> Vec<(u32, f32)> {
    let mut all: Vec<(u32, f32)> = match read {
        RowRead::Best(cut) => cut.logits.clone(),
        RowRead::Full(row) => (0u32..).zip(row.iter().copied()).collect(),
    };
    all.retain(|c| c.1 > f32::NEG_INFINITY);
    if (1..all.len()).contains(&k) {
        all.select_nth_unstable_by(k - 1, order);
        all.truncate(k);
    }
    all.sort_unstable_by(order);
    all
}

/// Packs the best `k` logits. A column's `id` grows with it.
pub fn pack_tops(reads: &[RowRead], id: impl Fn(u32) -> u32, k: usize) -> Vec<u8> {
    let row = |read| {
        let best = best(read, k);
        let id = best.first().map_or(0, |c| id(c.0));
        let logits = best.into_iter().map(|c| c.1).chain(repeat(NONE));
        std::iter::once(id).chain(logits.take(k).map(f32::to_bits))
    };
    reads
        .iter()
        .flat_map(row)
        .flat_map(u32::to_le_bytes)
        .collect()
}

/// Each row's best `k` over all ranks. `None` on misfit.
pub fn join_tops(parts: &[Vec<u8>], rows: usize, k: usize) -> Option<Vec<Tops>> {
    let wide = 4 * (1 + k);
    if rows * k == 0 || parts.iter().any(|p| p.len() != rows * wide) {
        return None;
    }
    let row = |r: usize| {
        let mut all = Vec::with_capacity(parts.len() * k);
        for part in parts {
            let words = part[r * wide..][..wide].as_chunks::<4>().0;
            let id = u32::from_le_bytes(words[0]);
            let logits = words[1..].iter().map(|w| f32::from_le_bytes(*w));
            all.extend(logits.filter(|v| !v.is_nan()).map(|v| (id, v)));
        }
        all.sort_by(order);
        let logits = all.iter().map(|c| c.1).chain(repeat(f32::NEG_INFINITY));
        Tops {
            // The best of all is the best of its rank.
            id: all.first().map_or(0, |c| c.0),
            logits: logits.take(k).collect(),
        }
    };
    Some((0..rows).map(row).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tessera_run::Best;
    use tessera_testkit::Noise;

    /// Columns a row, over four ranks.
    const WIDE: usize = 64;

    /// Rows with ties, zeros of both signs and gaps.
    fn rows() -> Vec<Vec<f32>> {
        let mut noise = Noise(7);
        let odd = [f32::NAN, f32::NEG_INFINITY, 0.0, -0.0];
        let mut row = |kind: usize| {
            let mut one = |i: usize| match (kind, noise.draw()) {
                (0, v) => v,
                (1, v) => (v * 3.0).round() / 4.0,
                (2, v) if v < 0.5 => odd[i % 4],
                (2, v) => (v * 8.0).round(),
                (3, _) if i % 13 != 5 => odd[i % 2],
                (_, v) => v.abs(),
            };
            (0..WIDE).map(&mut one).collect()
        };
        (0..240).map(|i| row(i % 4)).collect()
    }

    /// The result of one card's pick over the whole row.
    fn want(row: &[f32], k: usize) -> Tops {
        let mut ids: Vec<usize> = (0..WIDE).filter(|&i| row[i] > f32::NEG_INFINITY).collect();
        ids.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap());
        let logits = ids.iter().map(|&i| row[i]).chain(repeat(f32::NEG_INFINITY));
        Tops {
            id: ids.first().map_or(0, |&i| i as u32),
            logits: logits.take(k).collect(),
        }
    }

    /// `part` cut as the kernel cuts, or read whole.
    fn read(part: &[f32], k: usize) -> RowRead {
        let mut all: Vec<_> = (0u32..).zip(part.iter().copied()).collect();
        all.retain(|c| c.1.is_finite());
        all.sort_by(|a, b| b.1.total_cmp(&a.1));
        let bar = all.get(k - 1).map(|c| c.1).filter(|&bar| bar != 0.0);
        let Some(bar) = bar else {
            return RowRead::Full(part.to_vec().into());
        };
        all.retain(|c| c.1 >= bar);
        all.reverse();
        RowRead::Best(Best { bar, logits: all })
    }

    /// The ranks' answers joined, where each holds the columns `ids`.
    fn joined(rows: &[Vec<f32>], k: usize, ids: [Vec<usize>; 4]) -> Vec<Tops> {
        let part = |ids: Vec<usize>| {
            let part = |r: &Vec<f32>| ids.iter().map(|&i| r[i]).collect::<Vec<_>>();
            let reads: Vec<_> = rows.iter().map(|r| read(&part(r), k)).collect();
            pack_tops(&reads, |c| ids[c as usize] as u32, k)
        };
        join_tops(&ids.map(part), rows.len(), k).unwrap()
    }

    #[test]
    fn joins_as_one() {
        let rows = rows();
        let blocks = [0, 16, 32, 48].map(|at| (at..at + WIDE / 4).collect::<Vec<_>>());
        let dealt = [0, 1, 2, 3].map(|at| (at..WIDE).step_by(4).collect::<Vec<_>>());
        for k in [1, 5, 16] {
            let want: Vec<_> = rows.iter().map(|r| want(r, k)).collect();
            assert_eq!(joined(&rows, k, blocks.clone()), want, "best {k}");
            assert_eq!(joined(&rows, k, dealt.clone()), want, "best {k}, dealt");
        }
    }

    #[test]
    fn refuses_other_rows() {
        let part = pack_tops(&[RowRead::Full(vec![1.0, 2.0].into())], |c| c, 2);
        assert!(join_tops(&[part.clone(), part.clone()], 1, 2).is_some());
        for (rows, k) in [(2, 2), (1, 1), (1, 3), (0, 2)] {
            assert!(join_tops(&[part.clone(), part.clone()], rows, k).is_none());
        }
        assert!(join_tops(&[part, Vec::new()], 1, 2).is_none());
    }
}
