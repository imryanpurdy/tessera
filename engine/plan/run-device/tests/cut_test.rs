//! The Intel row cut keeps each row's best logits.

use tessera_engine_settings::Backend;
use tessera_gpukit::backend::{OnGpu, dispatch};
use tessera_gpukit::device::{Device, DeviceBuffer, cached_context};
use tessera_gpukit::launch::Launch;
use tessera_gpukit::testing;
use tessera_run::{Best, CutRow};
use tessera_run_device::{Cutter, stage_rows};

/// The served vocabulary, and one with a tail.
const VOCABS: [usize; 2] = [262_144, 12_345];
/// Rows of one buffer, two of them hard to cut.
const ROWS: usize = 18;
/// Asks by count, then by nearness to the best.
const ASKS: [(u32, f32); 7] = [
    (1, f32::INFINITY),
    (20, f32::INFINITY),
    (128, f32::INFINITY),
    (0, 0.25),
    (0, 2.0),
    (20, 0.25),
    (384, 5.3),
];

fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Bell-shaped rows, with coarse, odd, flat and bare ones.
fn logits(vocab: usize) -> Vec<f32> {
    let one = |at: usize| {
        let (r, i) = (at / vocab, at % vocab);
        let z = mix((at as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let part = |j: u32| ((z >> (16 * j)) & 0xffff) as f32 / 65_536.0;
        let bell = (0..4).map(part).sum::<f32>() * 6.0 - 9.0;
        match r {
            3 => (bell * 4.0).round() / 4.0,
            5 if z.is_multiple_of(2003) => f32::NAN,
            5 if z.is_multiple_of(2011) => f32::INFINITY,
            7 => bell - 20.0,
            9 if i >= vocab - 60 => 11.0 + bell / 100.0,
            16 => 1.5,
            17 if i > 9 => f32::NEG_INFINITY,
            _ => bell,
        }
    };
    (0..ROWS * vocab).map(one).collect()
}

/// The row's finite logits, best first by the host's order.
fn ranked(row: &[f32]) -> Vec<(u32, f32)> {
    let ids = (0u32..).zip(row.iter().copied());
    let mut all: Vec<_> = ids.filter(|c| c.1.is_finite()).collect();
    all.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    all
}

/// Checks each cut against its whole ranked row.
fn check(rows: &[Vec<(u32, f32)>], asks: &[CutRow], got: Vec<Option<Best>>) {
    assert_eq!(got.len(), asks.len());
    let bits = |c: &(u32, f32)| (c.0, c.1.to_bits());
    for (ask, best) in asks.iter().zip(got) {
        let row = &rows[ask.row as usize];
        // Flat rows overflow. Bare ones hold ten.
        let bare = ask.row == 17 && ask.keep > 10;
        let hard = ask.row == 16 || (bare && ask.drop.is_infinite());
        let Some(mut best) = best else {
            assert!(hard || ask.row == 3, "{ask:?} did not cut");
            continue;
        };
        assert!(!hard, "{ask:?} cut");
        // It holds all from its bar up, bit for bit.
        let kept = &mut best.logits;
        kept.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let from = row.iter().take_while(|c| c.1.total_cmp(&best.bar).is_ge());
        assert!(kept.iter().map(bits).eq(from.map(bits)), "{ask:?}");
        // Its bar is as low as asked.
        let near = row[0].1 - ask.drop;
        let nth = ask.keep.checked_sub(1).and_then(|n| row.get(n as usize));
        let nth = nth.map(|c| c.1);
        assert!(best.bar <= nth.map_or(near, |v| v.max(near)), "{ask:?}");
        assert!(best.bar >= near, "{ask:?}");
    }
}

/// Whole rows read through held memory are the row's bits.
fn check_staged<D: Device>(ctx: &D, (ptr, vocab): (u64, usize), all: &[f32]) {
    let mut held = None;
    // Growing, shrinking, sparse and unordered reads share memory.
    let asks: [&[u32]; 6] = [
        &[0],
        &[0, 1, 2, 5, 6, 17],
        &[3],
        &[9, 4, 5, 1],
        &[16, 17],
        &[5],
    ];
    for rows in asks {
        let mut out = vec![vec![f32::NAN; vocab]; rows.len()];
        let mut to: Vec<&mut [f32]> = out.iter_mut().map(|r| &mut r[..]).collect();
        assert!(stage_rows(ctx, &mut held, (ptr, vocab), rows, &mut to).unwrap());
        for (&row, got) in rows.iter().zip(&out) {
            let want = &all[row as usize * vocab..][..vocab];
            let same = want
                .iter()
                .zip(got)
                .all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(same, "row {row} of {rows:?}, {vocab} wide");
        }
    }
}

struct Parity;

impl OnGpu for Parity {
    type Out = ();
    fn on<D: Device + Launch<Kernel = <D as Device>::Kernel>>(self) {
        let ctx = cached_context::<D>().expect("the requested GPU opens");
        let mut cutter = Cutter::<D>::open().expect("the cut compiles");
        for vocab in VOCABS {
            let all = logits(vocab);
            let raw: Vec<u8> = all.iter().flat_map(|v| v.to_ne_bytes()).collect();
            let buf = DeviceBuffer::alloc(ctx, raw.len()).unwrap();
            buf.write_bytes(&raw).unwrap();
            let at = (buf.device_ptr(), vocab);
            check_staged(ctx, at, &all);
            let whole: Vec<_> = all.chunks(vocab).map(ranked).collect();
            for rows in [1u32, 4, 18, 64] {
                eprintln!("cut {rows} rows of {vocab}");
                for first in 0..ASKS.len() as u32 {
                    // Rows out of order and mixed asks, as batches have.
                    let ask = |i: u32| {
                        let (keep, drop) = ASKS[(first + i) as usize % ASKS.len()];
                        let row = i * 7 % ROWS as u32;
                        CutRow { row, keep, drop }
                    };
                    let asks: Vec<_> = (0..rows).map(ask).collect();
                    check(&whole, &asks, cutter.cut(ctx, at, &asks).unwrap());
                }
            }
        }
    }
}

/// Runs on an Intel GPU, only when asked.
#[test]
fn row_cut_device() {
    if !testing::intel_requested() {
        return;
    }
    testing::require_gpu();
    assert!(
        dispatch(Some(Backend::Intel), Parity).is_ok(),
        "no Intel GPU"
    );
}
