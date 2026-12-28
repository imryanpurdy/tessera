//! Every MXFP8 code under every scale, read by unit inputs.

use std::collections::BTreeMap;

use super::super::intel_gpu;
use super::{Card, DEPTHS, FASTEST, MOST, SIZES, TILES};
use tessera_graph::DType;
use tessera_interp::Tensor;

/// The size whose weights unit inputs read out.
const READ: [usize; 2] = [3072, 1536];
/// Steps of 128 inputs over all outputs.
const STEPS: usize = READ[0] * READ[1] / 128;
/// The step between bf16 numbers below the normal ones.
const LEAST: f32 = f32::MIN_POSITIVE / 128.0;

/// Scale and code at place `i` of step `q`.
fn pair(q: usize, i: usize) -> [u8; 2] {
    let code = (q + 37 * i) as u8;
    // A NaN would hide the other weights of its output.
    let nan = code & 127 == 127;
    [(q >> 8) as u8, if nan { code ^ 1 } else { code }]
}

/// Every place of a step meets every code and scale.
pub fn pairs_complete() {
    for i in 0..128 {
        let mut met = vec![false; 1 << 16];
        for [scale, code] in (0..STEPS).map(|q| pair(q, i)) {
            met[(usize::from(scale) << 8) | usize::from(code)] = true;
        }
        // The slow path takes scales above 134.
        let fast = met[..135 << 8].iter().enumerate();
        let missed = fast.filter(|(at, met)| !**met && at & 127 != 127);
        assert_eq!(missed.count(), 0, "place {i}");
    }
    // One and three quarter steps read as one, or nothing.
    let tiny = number([1, 7]);
    assert_eq!(tiny, 1.75 * LEAST);
    assert!([LEAST, 0.0].iter().all(|got| right(tiny, *got)));
    assert!(![2.0 * LEAST, -LEAST].iter().any(|got| right(tiny, *got)));
    let usual = number([126, 0x3b]);
    assert_eq!(usual, 0.6875);
    assert!(right(usual, usual) && !right(usual, 0.75) && !right(usual, 0.0));
}

/// The number a pair stands for. Scale 0 is zero.
fn number([scale, code]: [u8; 2]) -> f32 {
    if scale == 0 {
        return 0.0;
    }
    let (e, m) = (i32::from((code >> 3) & 15), f64::from(code & 7) / 8.0);
    let size = match e {
        0 => m * 2f64.powi(-6),
        e => (1.0 + m) * 2f64.powi(e - 7),
    };
    let sign = if code & 128 == 0 { 1.0 } else { -1.0 };
    (sign * size * 2f64.powi(i32::from(scale) - 127)) as f32
}

/// Whether `got` is what a card may read for `want`.
fn right(want: f32, got: f32) -> bool {
    // Below the normal numbers bf16 cuts, or holds zero.
    let cut = (want / LEAST).trunc() * LEAST;
    let tiny = want.abs() < f32::MIN_POSITIVE;
    got == want || tiny && (got == cut || got == 0.0)
}

/// Pairs that read wrong: an example, and how many places.
fn misread(got: &[f32]) -> BTreeMap<[u8; 2], (f32, usize)> {
    let [n, k] = READ;
    let mut found = BTreeMap::new();
    for (at, got) in got.iter().enumerate() {
        let (row, out) = (at / n, at % n);
        let pair = pair(out * (k / 128) + row / 128, row % 128);
        if !right(number(pair), *got) {
            found.entry(pair).or_insert((*got, 0)).1 += 1;
        }
    }
    found
}

impl Card {
    /// Puts all pairs into `READ`, a unit input a row.
    fn show_pairs(&mut self) -> usize {
        let [n, k] = READ;
        let mut bytes = Vec::with_capacity(n * k / 32 * 33);
        for q in 0..STEPS {
            for block in 0..4 {
                bytes.push(pair(q, 0)[0]);
                bytes.extend((0..32).map(|i| pair(q, 32 * block + i)[1]));
            }
        }
        let at = SIZES.iter().position(|s| *s == READ).expect("a size");
        let weights = self.run.plan().weights.clone();
        for l in weights.iter().filter(|l| l.weight as usize == at) {
            let sent = self.run.upload_weight(l.weight, l.slot, &bytes);
            sent.expect("a weight");
        }
        let mut units = vec![0u8; MOST * k * 2];
        for row in 0..k {
            units[2 * (row * k + row)..][..2].copy_from_slice(&0x3f80u16.to_ne_bytes());
        }
        let x = DEPTHS.iter().position(|d| *d == k).expect("a depth");
        self.xs[x] = Tensor::from_bytes(vec![MOST, k], DType::Bf16, &units);
        at
    }
}

/// Every tile reads every code under every scale right.
pub fn codes_on_card() {
    let (settings, plat) = intel_gpu();
    let mut card = Card::new(&settings, plat, "mxfp8");
    let at = card.show_pairs();
    let (mut bad, mut first) = (0, Vec::new());
    for path in TILES.into_iter().chain([FASTEST]) {
        let got = card.outs(READ[1], false, path).swap_remove(at);
        assert_eq!(got.len(), READ[0] * READ[1], "all weights");
        let found = misread(&got);
        for (pair, (got, places)) in found.iter().take(20) {
            let (want, [scale, code]) = (number(*pair), *pair);
            println!("scale {scale} code {code:#04x}: {got:e}, not {want:e}, {places} places");
        }
        if first.is_empty() {
            first.clone_from(&got);
        }
        let differ = |(a, b): &(&f32, &f32)| a.to_bits() != b.to_bits();
        let other = first.iter().zip(&got).filter(differ).count();
        println!(
            "{}: {} pairs misread, {other} of {} weights unlike the first tile",
            path.0,
            found.len(),
            got.len()
        );
        bad += found.len() + other;
    }
    assert_eq!(bad, 0, "misread pairs or other bits, listed above");
}
