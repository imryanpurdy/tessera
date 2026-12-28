//! Only an exact cut of a rank's own rows pairs.

use super::{AllGather, AllToAll};
use crate::Kernel;
use crate::kernels::Map;
use tessera_graph::DType;

/// A cut that reads as its sizes say.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(crate = crate, name = "strided", sizes = self.0.to_vec(),
    source = Map::plain(Vec::new()).source(), launches = Vec::new())]
struct Cut([usize; 9]);

/// The pairs of rank 1 of 4, after an `edit`.
fn pair(
    [rows, cols]: [usize; 2],
    edit: impl Fn(&mut AllGather, &mut [usize; 9]),
) -> Option<[usize; 2]> {
    let len = rows / 4 * cols;
    let mut gather = AllGather {
        len: 4 * len,
        rows,
        wire: DType::Bf16,
        bf16: true,
        widths: Vec::new(),
    };
    let mut cut = [len, 1, 1, len, 0, 0, 0, 1, len];
    edit(&mut gather, &mut cut);
    let own = AllToAll::of(&gather, &Cut(cut), [1, 4])?;
    Some([own.len, own.rows])
}

#[test]
fn exact_cuts_pair() {
    for (shape, want) in [
        ([8, 64], Some([128, 2])),
        ([4, 32], Some([32, 1])),
        // No rows, a row too many, uneven columns, short pieces.
        ([0, 64], None),
        ([9, 64], None),
        ([8, 386], None),
        ([8, 16], None),
    ] {
        assert_eq!(pair(shape, |_, _| ()), want, "{shape:?}");
    }
    // Another length, count, run, step or start.
    for (at, value) in [(0, 64), (1, 2), (2, 2), (3, 64), (7, 2), (8, 0)] {
        assert_eq!(pair([8, 64], |_, cut| cut[at] = value), None);
    }
    assert_eq!(pair([8, 64], |gather, _| gather.wire = DType::Fp8), None);
    assert_eq!(pair([8, 64], |g, _| g.widths = vec![16; 4]), None);
}
