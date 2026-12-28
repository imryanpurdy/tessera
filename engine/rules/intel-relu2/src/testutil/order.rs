//! One order of additions for products of 1 to 64 rows.

use super::lanes::{Data, Product, TOP};
use super::tile::stream;
use super::{bf2f, e2m1_decode, e8m0_decode};

/// Launch sizes at which a row keeps the same bits.
pub const ROWS: [usize; 10] = [1, 2, 4, 8, 16, 17, 24, 32, 48, MOST];
const MOST: usize = 64;

/// How a B70 adds, by `adds_on_card`.
pub const UNIT: Unit = Unit::Grid;

/// How the down products add on it.
pub const DOWN: Unit = Unit::Low;

/// Ways a matrix unit may add products to a sum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    /// One product after the other, each sum rounded.
    Single,
    /// The same, the second product first.
    Swapped,
    /// Both products rounded to one number, then added.
    Pair,
    /// Both products and the sum rounded once.
    Fused,
    /// The same, the last pair first.
    Upward,
    /// Two pairs and the sum rounded once.
    Four,
    /// All products of a call and the sum rounded once.
    Whole,
    /// All products rounded to one number, then added.
    Apart,
    /// Two pairs after two on a grid, then rounded once.
    Grid,
    /// The same with codes made small by 2^126.
    Low,
}

/// Every candidate.
pub const UNITS: [Unit; 9] = [
    Unit::Single,
    Unit::Swapped,
    Unit::Pair,
    Unit::Fused,
    Unit::Upward,
    Unit::Four,
    Unit::Whole,
    Unit::Apart,
    Unit::Grid,
];

impl Unit {
    /// One matrix call for one row and output.
    pub fn call(self, sum: f32, x: &[f32], w: &[f32]) -> f32 {
        // Products are exact, sums of a few nearly so.
        let all: Vec<_> = (x.iter().zip(w))
            .map(|(x, w)| f64::from(*x) * f64::from(*w))
            .collect();
        let once = |s: f32, p: &[f64]| (f64::from(s) + p.iter().sum::<f64>()) as f32;
        let pairs = all.as_chunks::<2>().0.iter();
        match self {
            Self::Single => all.iter().fold(sum, |s, p| once(s, &[*p])),
            Self::Swapped => pairs.fold(sum, |s, [a, b]| once(once(s, &[*b]), &[*a])),
            Self::Pair => pairs.fold(sum, |s, [a, b]| s + (a + b) as f32),
            Self::Fused => pairs.fold(sum, |s, p| once(s, p)),
            Self::Upward => pairs.rev().fold(sum, |s, p| once(s, p)),
            Self::Four => all.chunks(4).fold(sum, once),
            Self::Whole => once(sum, &all),
            Self::Apart => sum + all.iter().sum::<f64>() as f32,
            Self::Grid | Self::Low => grid(sum, x, w),
        }
    }
}

impl Unit {
    /// Factors of inputs, of codes and of a chunk's sum.
    fn factors(self) -> [f32; 3] {
        match self {
            Self::Low => [118.0f32.exp2(), f32::MIN_POSITIVE, 256.0],
            _ => [1.0; 3],
        }
    }
}

/// Exponent of a number as stored, none for zeros.
fn exponent(v: f32) -> Option<i32> {
    let stored = (v.to_bits() >> 23) & 0xff;
    (v != 0.0).then(|| stored.max(1) as i32 - 127)
}

/// A call in the chips' way, with sums of 27 bits.
fn grid(sum: f32, x: &[f32], w: &[f32]) -> f32 {
    let (mut top, mut all) = (None, 0.0);
    for (x, w) in x.chunks(4).zip(w.chunks(4)) {
        let each = || x.iter().zip(w);
        let sizes = each().filter_map(|(x, w)| Some(exponent(*x)? + exponent(*w)?));
        top = sizes.max().max(top);
        let step = f64::from(top.unwrap_or(0) - 27).exp2();
        let cut = |(x, w): (&f32, &f32)| (f64::from(*x) * f64::from(*w) / step).floor();
        all = ((all / step).floor() + each().map(cut).sum::<f64>()) * step;
    }
    match top {
        Some(_) => rounded(all, f64::from(sum)),
        None => sum,
    }
}

/// The exact sum of two numbers, rounded once.
fn rounded(a: f64, b: f64) -> f32 {
    let sum = a + b;
    let part = sum - a;
    let rest = (a - (sum - part)) + (b - part);
    // An odd last bit keeps what the first sum lost.
    let odd = match sum.to_bits() {
        bits if rest == 0.0 || bits & 1 == 1 => bits,
        bits if (rest > 0.0) == (sum > 0.0) => bits + 1,
        bits => bits - 1,
    };
    f64::from_bits(odd) as f32
}

/// One product sum: calls of 16, blocks of 32, chunks of 256.
pub fn row(unit: Unit, x: &[f32], w: &[u8]) -> f32 {
    let [lift, low, drop] = unit.factors();
    let block = |x: &[f32], w: &[u8]| {
        let x: Vec<_> = x.iter().map(|x| x * lift).collect();
        let codes: [f32; 32] =
            std::array::from_fn(|i| low * e2m1_decode(w[1 + i / 2] >> (i % 2 * 4)));
        let calls = x.chunks(16).zip(codes.chunks(16));
        calls.fold(0.0, |sum, (x, w)| unit.call(sum, x, w))
    };
    let chunk = |(x, w): (&[f32], &[u8])| {
        let blocks = x.chunks(32).zip(w.chunks(17));
        let sum = blocks.fold(0.0f32, |acc, (x, w)| {
            block(x, w).mul_add(e8m0_decode(w[0]), acc)
        });
        sum * drop
    };
    let chunks: Vec<_> = x.chunks(256).zip(w.chunks(8 * 17)).map(chunk).collect();
    let add = |v: &[f32]| v.iter().copied().reduce(|a, b| a + b).expect("a sum");
    let halves: Vec<_> = chunks.chunks(2).map(add).collect();
    add(&halves)
}

/// A launch and the bits that it must give.
pub struct Launch {
    pub what: String,
    /// Its rows, counted among all of the case.
    pub rows: Vec<usize>,
    /// Inputs of its rows, with the weights of the case.
    pub fed: Data,
    pub want: Vec<f32>,
}

/// Weights and their launches.
pub struct Case {
    pub w: Vec<u8>,
    pub launches: Vec<Launch>,
}

/// Inputs of many sizes, `live` in 1,000 not zero.
fn inputs(p: &Product, live: u64, seed: u64) -> Data {
    assert!(p.count > MOST + 2, "an expert for every row");
    let mut d = p.data(MOST, seed, true);
    let mut draw = stream(seed ^ 0x5a);
    for x in &mut d.x {
        let word = draw();
        // Some are below 2^-126, most as in text.
        let size = if word.is_multiple_of(16) {
            (word >> 8) % 100
        } else {
            104 + (word >> 8) % 24
        };
        let size = if (word >> 16) % 1000 < live {
            size as u16
        } else {
            0
        };
        let rest = if size == 0 && !word.is_multiple_of(16) {
            0x8000
        } else {
            0x807f
        };
        *x = bf2f(((word >> 40) as u16 & rest) | (size << 7));
    }
    // One expert for all rows, then one for each.
    for (row, ids) in d.ids.chunks_mut(TOP).enumerate() {
        for id in ids.iter_mut().filter(|id| **id as usize <= p.first + MOST) {
            *id = (p.first + MOST + 1) as u32;
        }
        ids[2] = p.first as u32;
        ids[5] = (p.first + 1 + row) as u32;
    }
    d
}

/// Some rows of `d` in a new launch, without weights.
fn some(p: &Product, d: &Data, rows: &[usize]) -> Data {
    let pick = |v: &[f32], wide: usize| -> Vec<f32> {
        rows.iter()
            .flat_map(|r| &v[r * wide..][..wide])
            .copied()
            .collect()
    };
    Data {
        x: pick(&d.x, p.x_rows() * p.k),
        w: Vec::new(),
        ids: rows
            .iter()
            .flat_map(|r| &d.ids[r * TOP..][..TOP])
            .copied()
            .collect(),
        gates: pick(&d.gates, TOP),
    }
}

/// The exact results for a kernel of 1 to 64 rows.
pub fn cases(p: &Product, unit: Unit) -> Vec<Case> {
    let case = |(live, seed): (u64, u64)| {
        let d = inputs(p, live, seed);
        let all = p.summed(&d, |x, w| row(unit, x, w));
        let launch = |what: &str, rows: Vec<usize>| {
            let bits = rows.iter().flat_map(|r| &all[r * p.outs()..][..p.outs()]);
            Launch {
                what: format!("{p:?}, {live} of 1000 live, {what}"),
                want: bits.copied().collect(),
                fed: some(p, &d, &rows),
                rows,
            }
        };
        let sizes = ROWS.map(|rows| launch(&format!("{rows} rows"), (0..rows).collect()));
        let alone = [1, 17, 40, MOST - 1].map(|r| launch(&format!("row {r} alone"), vec![r]));
        let turned = launch("rows in turned order", (0..MOST).rev().collect());
        let twice = launch("a row twice", vec![9, 3, 9]);
        let launches = sizes
            .into_iter()
            .chain(alone)
            .chain([turned, twice])
            .collect();
        Case { launches, w: d.w }
    };
    [(140, 21), (1000, 22)].map(case).into()
}
