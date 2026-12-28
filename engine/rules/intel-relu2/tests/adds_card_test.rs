//! How a card's matrix unit adds and rounds.

#![cfg(feature = "intel")]

use tessera_gpukit::Error;
use tessera_gpukit::device::Device;
use tessera_gpukit::intel::Context;
use tessera_gpukit::launch::{KernelArgs, Launch};
use tessera_gpukit::testing;
use tessera_intel_relu2::testutil::order::{UNITS, Unit};
use tessera_intel_relu2::testutil::tile::stream;

/// Calls of the matrix unit, each for 8 rows and 16 outputs.
const CALLS: usize = 512;
const OUTS: usize = CALLS * 128;

/// One matrix call a thread, one scaled addition a lane.
const TEXT: &str = r#"
#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 1, 1)))
kernel void adds(global const ushort *x, global const uint *w, global const uint *from,
                 global uint *out) {
    uint at = (uint)get_group_id(0) * 128u;
    short8 a = as_short8(intel_sub_group_block_read_us8(x + at));
    int8 b = as_int8(intel_sub_group_block_read8(w + at));
    float8 c = as_float8(intel_sub_group_block_read8(from + at));
    float8 all = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c);
    intel_sub_group_block_write8(out + at, as_uint8(all));
}
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 1, 1)))
kernel void scaled(global const ushort *x, global const uint *w, global const uint *from,
                   global uint *out) {
    uint at = (uint)get_group_id(0) * 128u;
    float8 b = as_float8(intel_sub_group_block_read8(from + at));
    float8 c = as_float8(intel_sub_group_block_read8(from + (at + 128u) % OUTS));
    float scale = as_float((100u + (at / 128u + get_sub_group_local_id()) % 41u) << 23u);
    float8 all = fma(b, (float8)(scale), c);
    intel_sub_group_block_write8(out + at, as_uint8(all));
}
"#;

/// Inputs, weights and first sums of all calls as stored.
struct Fed {
    x: Vec<u16>,
    w: Vec<u16>,
    from: Vec<f32>,
}

/// Weights: of the 4-bit form, the same times 2^-126, or any.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Codes {
    Plain,
    Small,
    Any,
}

/// The numbers of a case.
#[derive(Clone, Copy, Debug)]
struct Case {
    what: &'static str,
    /// Exponents of inputs: the lowest and how many.
    sizes: [u64; 2],
    codes: Codes,
    /// Pairs that are not zero.
    pairs: usize,
    /// Exponents of first sums, none for zeros.
    from: Option<[u64; 2]>,
}

/// Exponents of first sums: near, many, small.
const NEAR: Option<[u64; 2]> = Some([118, 14]);
const MANY: Option<[u64; 2]> = Some([90, 44]);
const SMALL: Option<[u64; 2]> = Some([0, 6]);

const CASES: [Case; 12] = [
    case("one pair, near sizes", [120, 8], Codes::Plain, 1, NEAR),
    case("one pair, many sizes", [90, 40], Codes::Plain, 1, MANY),
    case("one pair, any weights", [100, 28], Codes::Any, 1, MANY),
    case("8 pairs, near sizes", [120, 8], Codes::Plain, 8, NEAR),
    case(
        "8 pairs, near sizes, from zero",
        [120, 8],
        Codes::Plain,
        8,
        None,
    ),
    case(
        "8 pairs, many sizes, from zero",
        [90, 40],
        Codes::Plain,
        8,
        None,
    ),
    case("8 pairs, any weights", [100, 28], Codes::Any, 8, MANY),
    case(
        "one pair, inputs below 2^-126",
        [0, 1],
        Codes::Plain,
        1,
        None,
    ),
    case(
        "one pair, sums below 2^-126",
        [1, 2],
        Codes::Plain,
        1,
        SMALL,
    ),
    case("8 pairs, sums below 2^-126", [0, 6], Codes::Plain, 8, SMALL),
    case(
        "one pair, weights below 2^-125",
        [238, 8],
        Codes::Small,
        1,
        None,
    ),
    case(
        "8 pairs, weights below 2^-125",
        [238, 8],
        Codes::Small,
        8,
        NEAR,
    ),
];

const fn case(
    what: &'static str,
    sizes: [u64; 2],
    codes: Codes,
    pairs: usize,
    from: Option<[u64; 2]>,
) -> Case {
    Case {
        what,
        sizes,
        codes,
        pairs,
        from,
    }
}

fn wide(v: u16) -> f32 {
    f32::from_bits(u32::from(v) << 16)
}

/// Weights of the 4-bit form as BF16 bits, without signs.
const CODES: [u16; 8] = [0, 0x3f00, 0x3f80, 0x3fc0, 0x4000, 0x4040, 0x4080, 0x40c0];

impl Case {
    fn fed(&self, seed: u64) -> Fed {
        let mut draw = stream(seed);
        let mut sized = |[low, many]: [u64; 2]| {
            let word = draw();
            let size = low + (word >> 40) % many;
            ((word >> 8) as u32 & 0x807f_ffff) | ((size as u32) << 23)
        };
        let mut x = vec![0; OUTS];
        for (i, x) in x.iter_mut().enumerate() {
            if i % 16 < 2 * self.pairs {
                *x = (sized(self.sizes) >> 16) as u16;
            }
        }
        let mut from = vec![0.0; OUTS];
        if let Some(sizes) = self.from {
            from.fill_with(|| f32::from_bits(sized(sizes)));
        }
        let mut w = vec![0; 2 * OUTS];
        w.fill_with(|| {
            let word = (sized([110, 24]) >> 16) as u16;
            let sign = word & 0x8000;
            match self.codes {
                Codes::Plain => CODES[usize::from(word & 7)] | sign,
                Codes::Small => ((word & 7) << 6) | sign,
                Codes::Any => word,
            }
        });
        Fed { x, w, from }
    }
}

/// Zeros in place of numbers below 2^-126, if `on`.
fn flushed(on: bool, v: f32) -> f32 {
    match on && v.abs() < f32::MIN_POSITIVE {
        true => 0.0f32.copysign(v),
        false => v,
    }
}

/// Whether two results differ. Zeros are equal.
fn other(want: f32, got: u32) -> bool {
    want.to_bits() != got && (want.to_bits() | got) << 1 != 0
}

impl Fed {
    /// Inputs, weights and first sum of an output.
    fn cell(&self, at: usize) -> ([f32; 16], [f32; 16], f32) {
        let (call, row, lane) = (at / 128, at % 128 / 16, at % 16);
        let x = |i| wide(self.x[call * 128 + row * 16 + i]);
        let w = |i| wide(self.w[call * 256 + i / 2 * 32 + 2 * lane + i % 2]);
        (
            std::array::from_fn(x),
            std::array::from_fn(w),
            self.from[at],
        )
    }

    /// The first output that an adding misses, and how many.
    fn apart(&self, unit: Unit, [ins, outs]: [bool; 2], got: &[u32]) -> (usize, Vec<usize>) {
        let missed = |at: &usize| {
            let (x, w, from) = self.cell(*at);
            let want = unit.call(
                flushed(ins, from),
                &x.map(|v| flushed(ins, v)),
                &w.map(|v| flushed(ins, v)),
            );
            other(flushed(outs, want), got[*at])
        };
        let mut all = (0..got.len()).filter(missed);
        let some: Vec<_> = all.by_ref().take(6).collect();
        (some.len() + all.count(), some)
    }

    /// Scaled additions that a host does not get.
    fn scaled_apart(&self, [ins, outs]: [bool; 2], got: &[u32]) -> usize {
        let missed = |at: &usize| {
            let scale = 100 + (at / 128 + at % 16) % 41;
            let scale = f32::from_bits((scale as u32) << 23);
            let next = flushed(ins, self.from[(at + 128) % OUTS]);
            let want = flushed(ins, self.from[*at]).mul_add(scale, next);
            other(flushed(outs, want), got[*at])
        };
        (0..got.len()).filter(missed).count()
    }
}

/// Outputs of one entry for every call.
fn outputs(ctx: &Context, entry: &str, fed: &Fed) -> Result<Vec<u32>, Error> {
    let halves = |all: &[u16]| all.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
    let from: Vec<u8> = fed.from.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut args = KernelArgs::new();
    for bytes in [halves(&fed.x), halves(&fed.w), from] {
        let at = ctx.alloc(bytes.len())?;
        ctx.upload(at, &bytes)?;
        args.device_ptr(at);
    }
    let out = ctx.alloc(4 * OUTS)?;
    args.device_ptr(out);
    let text = format!("#define OUTS {OUTS}u\n{TEXT}");
    let kernel = ctx.compile(&text, entry)?;
    let grid = (CALLS as u32, 1, 1);
    ctx.launch(&kernel, grid, (16, 1, 1), 0, &mut args)?;
    ctx.finish()?;
    let mut raw = vec![0; 4 * OUTS];
    ctx.download(out, &mut raw)?;
    let words = raw.as_chunks::<4>().0.iter();
    Ok(words.map(|b| u32::from_le_bytes(*b)).collect())
}

/// Numbers below 2^-126 kept, zero as inputs, as sums, both.
const FLUSH: [[bool; 2]; 4] = [[false; 2], [true, false], [false, true], [true; 2]];

/// Prints how often each way to add misses the card.
fn compare(case: &Case, fed: &Fed, got: &[u32]) {
    let many = case.sizes[0] < 90 || case.codes == Codes::Small;
    let ways = if many { 4 } else { 1 };
    let mut best = (usize::MAX, Vec::new(), UNITS[0]);
    for unit in UNITS {
        let ways = FLUSH[..ways].iter();
        let all: Vec<_> = ways.map(|small| fed.apart(unit, *small, got)).collect();
        let counts: Vec<_> = all.iter().map(|a| a.0).collect();
        println!("  {unit:?}: {counts:?}");
        if all[0].0 < best.0 {
            best = (all[0].0, all[0].1.clone(), unit);
        }
    }
    println!(
        "  zeros with a sign: {}",
        got.iter().filter(|v| **v == 1 << 31).count()
    );
    for at in best.1 {
        let (x, w, from) = fed.cell(at);
        let bits = |all: &[f32]| {
            let each = all[..2 * case.pairs].iter();
            each.map(|v| format!(" {:04x}", v.to_bits() >> 16))
                .collect::<String>()
        };
        let from = from.to_bits();
        println!(
            "  not {:?}: {from:08x} x{} w{} gives {:08x}",
            best.2,
            bits(&x),
            bits(&w),
            got[at]
        );
    }
}

/// Each way to add shows in one case's numbers.
#[test]
fn ways_differ() {
    let fed = CASES[6].fed(7);
    for unit in UNITS {
        let got: Vec<_> = (0..OUTS)
            .map(|at| {
                let (x, w, from) = fed.cell(at);
                unit.call(from, &x, &w).to_bits()
            })
            .collect();
        for way in UNITS {
            let count = fed.apart(way, [false; 2], &got).0;
            assert_eq!(count == 0, way == unit, "{way:?} for {unit:?}: {count}");
        }
    }
}

/// A card's results in `adds_on_card`, by adding.
const CARD: [[usize; 9]; 12] = [
    [3446, 3539, 0, 0, 0, 0, 0, 0, 0],
    [2668, 2694, 2370, 262, 262, 262, 262, 2370, 0],
    [6001, 6133, 4983, 387, 387, 387, 387, 4983, 0],
    [16430, 16416, 15456, 15456, 15379, 13531, 0, 0, 0],
    [0; 9],
    [23894, 23861, 23406, 21878, 22762, 18673, 10156, 10156, 0],
    [31810, 31749, 30044, 27996, 29070, 21962, 10247, 15908, 0],
    [0; 9],
    [4372, 4409, 0, 0, 0, 0, 0, 0, 0],
    [20818, 20832, 19614, 19614, 19728, 17351, 0, 0, 0],
    [0; 9],
    [8830, 8835, 8144, 8144, 8013, 6895, 0, 0, 0],
];

/// Our rule misses other ways exactly as the card did.
#[test]
fn rule_counts_as_the_card() {
    for (seed, (case, want)) in (1..).zip(CASES.iter().zip(CARD)) {
        let fed = case.fed(seed);
        let got: Vec<_> = (0..OUTS)
            .map(|at| {
                let (x, w, from) = fed.cell(at);
                Unit::Grid.call(from, &x, &w).to_bits()
            })
            .collect();
        let counts = UNITS.map(|way| fed.apart(way, [false; 2], &got).0);
        assert_eq!(counts, want, "{}", case.what);
    }
}

#[test]
fn adds_on_card() {
    if !testing::intel_requested() {
        return println!("skipped without a card");
    }
    let ctx = Context::open().expect("a card");
    println!("{OUTS} outputs a case, how many differ from each way to add");
    println!("numbers below 2^-126: kept, zero as inputs, zero as sums, both");
    for (seed, case) in (1..).zip(&CASES) {
        let fed = case.fed(seed);
        println!("{}:", case.what);
        compare(
            case,
            &fed,
            &outputs(&ctx, "adds", &fed).expect("matrix calls"),
        );
        let got = outputs(&ctx, "scaled", &fed).expect("scaled additions");
        let counts = FLUSH.map(|small| fed.scaled_apart(small, &got));
        println!("  sums times scales by fma: {counts:?}");
    }
}
