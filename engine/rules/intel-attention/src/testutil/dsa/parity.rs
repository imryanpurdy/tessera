//! Pick parity with the interpreter and a scalar reference.

use super::{DIM, FORMS, HEADS, Host, Spec, pick_step};
use std::cmp::Reverse;
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load as Stored};
use tessera_lower::kept;
use tessera_testkit::Noise;

/// Rows of one launch. Keys are FP8 codes per slot.
#[derive(Clone, Debug)]
pub(crate) struct Data {
    pub queries: Vec<f32>,
    pub weights: Vec<f32>,
    pub keys: Vec<u8>,
    pub slots: Vec<u32>,
    pub positions: Vec<u32>,
    pub live: usize,
}

/// The float of an FP8 code.
pub(crate) fn fp8_value(code: u8) -> f32 {
    let (exp, frac) = (i32::from(code >> 3 & 15), f32::from(code & 7));
    let size = match exp {
        0 => frac * 2f32.powi(-9),
        e => (1.0 + frac / 8.0) * 2f32.powi(e - 7),
    };
    if code & 0x80 != 0 { -size } else { size }
}

fn bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    ((bits + 0x7FFF + (bits >> 16 & 1)) >> 16) as u16
}

pub(super) fn rounded(v: f32) -> f32 {
    f32::from_bits(u32::from(bf16_bits(v)) << 16)
}

/// Any FP8 code but the two NaNs.
fn wild(noise: &mut Noise) -> u8 {
    let size = ((noise.draw() + 1.0) * 63.4) as u8;
    size | if noise.draw() < 0.0 { 0x80 } else { 0 }
}

/// Mostly 0, else 1 or -1, so dots tie often.
fn small(noise: &mut Noise) -> u8 {
    match ((noise.draw() + 1.0) * 8.0) as u32 {
        0 => 0x38,
        1 => 0xB8,
        _ => 0,
    }
}

impl Data {
    /// Data for `s`, rows spread over slots and positions.
    pub fn new(s: &Spec, live: usize, seed: u64, exact: bool) -> Self {
        let mut noise = Noise(seed);
        let draw = if exact { small } else { wild };
        let keys = (0..s.seqs * s.width * DIM).map(|_| draw(&mut noise));
        let keys: Vec<u8> = keys.collect();
        // F32 rows keep bits that BF16 drops.
        let full = s.float.name() == "f32";
        let mut float = |n: usize| -> Vec<f32> {
            let one = |noise: &mut Noise| match exact {
                true => fp8_value(small(noise)),
                false if full => noise.draw() * (1.0 + 2f32.powi(-12)),
                false => rounded(noise.draw()),
            };
            (0..n).map(|_| one(&mut noise)).collect()
        };
        let queries = float(s.rows * HEADS * DIM);
        let mut weights = float(s.rows * HEADS);
        if exact {
            weights.iter_mut().for_each(|w| *w = *w * 0.5 + 1.0);
        }
        let rows = 0..s.rows as u32;
        Self {
            queries,
            weights,
            keys,
            slots: rows.clone().map(|r| r * 5 % 7 % s.seqs as u32).collect(),
            positions: rows
                .map(|r| live as u32 - 1 - r % 37 * 11 % live as u32)
                .collect(),
            live,
        }
    }

    /// Keys that hold one key's values in other orders.
    pub fn shuffled(s: &Spec, live: usize, seed: u64) -> Self {
        let mut d = Self::new(s, live, seed, false);
        let mut noise = Noise(seed);
        let mut key: Vec<u8> = (0..DIM).map(|_| wild(&mut noise)).collect();
        for row in d.keys.chunks_mut(DIM) {
            for i in (1..DIM).rev() {
                let j = ((noise.draw() + 1.0) * 0.5 * i as f32) as usize;
                key.swap(i, j);
            }
            row.copy_from_slice(&key);
        }
        for q in d.queries.chunks_mut(DIM) {
            q.fill(q[0]);
        }
        d
    }

    /// Rows from the first key on. Most see few.
    pub fn early(mut self) -> Self {
        const AT: [u32; 8] = [0, 15, 16, 127, 2046, 2047, 2048, 4095];
        for (r, at) in self.positions.iter_mut().enumerate() {
            *at = AT[r % AT.len()];
        }
        self
    }

    /// The key each row appends, which its slot holds already.
    pub fn own_keys(&self, width: usize) -> Vec<f32> {
        let rows = self.slots.iter().zip(&self.positions);
        let row = |(&slot, &at): (&u32, &u32)| {
            let from = (slot as usize * width + at as usize) * DIM;
            self.keys[from..from + DIM].iter().map(|&c| fp8_value(c))
        };
        rows.flat_map(row).collect()
    }

    /// The first `count` rows from `first`.
    pub fn rows(&self, first: usize, count: usize) -> Self {
        let cut = |v: &[f32], n: usize| v[first * n..(first + count) * n].to_vec();
        Self {
            queries: cut(&self.queries, HEADS * DIM),
            weights: cut(&self.weights, HEADS),
            keys: self.keys.clone(),
            slots: self.slots[first..first + count].to_vec(),
            positions: self.positions[first..first + count].to_vec(),
            live: self.live,
        }
    }

    /// Buffers the launches read. A tier holds every third page.
    pub fn buffers(&self, s: &Spec, tiered: bool) -> [Vec<u8>; 7] {
        let words = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|w| w.to_le_bytes()).collect() };
        let row = DIM * s.width;
        let (pools, table) = match s.layout.page() {
            None => ([self.keys.clone(), Vec::new()], words(&self.slots)),
            Some(page) => {
                let span = s.width.div_ceil(page);
                let room = s.seqs * span * page * DIM;
                // Rows of the other pool are not numbers.
                let mut pools = [room, if tiered { room } else { 0 }].map(|n| vec![0x7F; n]);
                // Pages lie in reverse, so neighbors never touch.
                let place = |p: u32| p | u32::from(tiered && p % 3 == 1) << 30;
                let pages: Vec<u32> = (0..(s.seqs * span) as u32).rev().map(place).collect();
                for (i, &p) in pages.iter().enumerate() {
                    let from = i / span * row + i % span * page * DIM;
                    let bytes = (page * DIM).min((i / span + 1) * row - from);
                    let to = (p & 0x3FFF_FFFF) as usize * page * DIM;
                    pools[(p >> 30) as usize][to..to + bytes]
                        .copy_from_slice(&self.keys[from..from + bytes]);
                }
                (pools, words(&pages))
            }
        };
        let [store, host] = pools.map(|p| {
            // Long pools are FP8 already.
            if s.key.name() == "fp8" {
                return p;
            }
            let values: Vec<f32> = p.into_iter().map(fp8_value_or_nan).collect();
            floats(&values, s.key)
        });
        [
            floats(&self.queries, s.float),
            store,
            floats(&self.weights, s.float),
            words(&self.slots),
            words(&self.positions),
            table,
            host,
        ]
    }
}

fn fp8_value_or_nan(code: u8) -> f32 {
    if code & 0x7F == 0x7F {
        f32::NAN
    } else {
        fp8_value(code)
    }
}

/// Values as `form`. It must represent them exactly.
fn floats(values: &[f32], form: &dyn Stored) -> Vec<u8> {
    match form.name() {
        "f32" => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        "bf16" => values
            .iter()
            .flat_map(|v| bf16_bits(*v).to_le_bytes())
            .collect(),
        "fp8" => values.iter().map(|v| fp8_code(*v)).collect(),
        other => panic!("no {other} test values"),
    }
}

fn fp8_code(v: f32) -> u8 {
    let sign = if v.is_sign_negative() { 0x80 } else { 0 };
    match v.abs() {
        a if a.is_nan() => 0x7F,
        a if a < 2f32.powi(-6) => sign | (a * 512.0) as u8,
        a => {
            let bits = a.to_bits() >> 20;
            sign | (bits - (120 << 3)) as u8
        }
    }
}

/// Order-preserving bits. Zero marks NaN and -inf.
pub(super) fn order(v: f32) -> u32 {
    let bits = (v + 0.0).to_bits();
    match v > f32::NEG_INFINITY {
        true if bits >> 31 == 1 => !bits,
        true => bits | 1 << 31,
        false => 0,
    }
}

/// One row's order keys, summed in the kernel's order.
pub(crate) fn row_keys(d: &Data, width: usize, r: usize) -> Vec<u32> {
    let values: Vec<f32> = (0..=255).map(fp8_value).collect();
    let q = &d.queries[r * HEADS * DIM..][..HEADS * DIM];
    let w = &d.weights[r * HEADS..][..HEADS];
    let slot = &d.keys[d.slots[r] as usize * width * DIM..];
    let score = |key: &[u8]| {
        let mut sum = 0.0f32;
        for h in 0..HEADS {
            let mut dot = 0.0f32;
            for i in 0..DIM {
                dot = q[h * DIM + i].mul_add(values[key[i] as usize], dot);
            }
            let hit = dot.max(0.0);
            sum = if h == 0 {
                hit * w[0]
            } else {
                hit.mul_add(w[h], sum)
            };
        }
        order(sum)
    };
    let seen = d.live.min(d.positions[r] as usize + 1);
    slot.chunks(DIM).take(seen).map(score).collect()
}

/// The best keys, oldest first among equals, by position.
pub(crate) fn best(keys: &[u32], keep: usize, whole: usize) -> Vec<u32> {
    let mut ids: Vec<usize> = (0..keys.len()).filter(|&i| keys[i] != 0).collect();
    ids.sort_by_key(|&i| (Reverse(keys[i]), i));
    ids.truncate(keep);
    ids.sort_unstable();
    ids.resize(keep, whole);
    ids.into_iter().map(|i| i as u32).collect()
}

/// Picks and order keys of a run on the CPU.
struct Ran {
    picks: Vec<u32>,
    table: Vec<u32>,
}

/// The kernel for `s`'s forms.
fn built(s: &Spec, edit: Option<[&str; 2]>) -> Host {
    let plan = s.plan("");
    Host::new("parity", pick_step(&plan).expect("a fused pick"), edit)
}

/// Lowers `s` and runs its launches.
fn ran(host: &Host, s: &Spec, d: &Data, knobs: &str) -> Result<Ran, String> {
    let plan = s.plan(knobs);
    let step = pick_step(&plan).expect("a fused pick");
    let forms = [0, 1, 2].map(|i| step.reads[i].form.name());
    assert_eq!(forms, [s.float, s.key, s.float].map(|f| f.name()));
    let writes = [step.write.bytes(), step.also[0].bytes()];
    let [picks, table] = host.run(&step.launches(), d.live, &d.buffers(s, true), writes)?;
    Ok(Ran { picks, table })
}

/// Order keys of every row.
fn wanted(s: &Spec, d: &Data) -> Vec<Vec<u32>> {
    (0..s.rows).map(|r| row_keys(d, s.width, r)).collect()
}

/// Scores that match the reference, or the first fault.
fn compared(s: &Spec, want: &[Vec<u32>], got: &Ran) -> Result<usize, String> {
    let stride = s.width.next_multiple_of(128);
    let held = got.table.len() / stride;
    let mut scores = 0;
    for (r, want) in want.iter().enumerate() {
        // Later slices of rows reuse the table.
        if s.rows <= held {
            let have = &got.table[r * stride..][..want.len()];
            let odd = want.iter().zip(have).position(|(a, b)| a != b);
            if let Some(k) = odd {
                return Err(format!("row {r} scores key {k} otherwise"));
            }
            scores += want.len();
        }
        if got.picks[r * s.keep..][..s.keep] != best(want, s.keep, s.width) {
            return Err(format!("row {r} picks other keys"));
        }
    }
    Ok(scores)
}

const PAGED: Spec = Spec {
    seqs: 3,
    rows: 5,
    width: 2304,
    keep: 2048,
    layout: &kept::PAGED16,
    key: FP8_FORM,
    float: BF16_FORM,
};

fn check(host: &Host, s: &Spec, d: &Data, knobs: &str) -> usize {
    let got = ran(host, s, d, knobs);
    let scores = got.and_then(|g| compared(s, &wanted(s, d), &g));
    scores.unwrap_or_else(|e| panic!("{s:?} {} live, {knobs}: {e}", d.live))
}

/// Every key and query form in every layout.
pub fn forms_agree() -> usize {
    let paged = kept::named("paged").expect("a paged layout");
    let mut scores = 0;
    for (key, float) in FORMS {
        let s = Spec {
            key,
            float,
            ..PAGED
        };
        let d = Data::new(&s, 2290, 3, false);
        let want = wanted(&s, &d);
        let host = built(&s, None);
        for layout in [kept::DENSE, &kept::PAGED16, paged] {
            let s = Spec { layout, ..s };
            let got = ran(&host, &s, &d, "").and_then(|g| compared(&s, &want, &g));
            scores += got.unwrap_or_else(|e| panic!("{s:?}: {e}"));
        }
    }
    scores
}

/// Contexts around the pick count, pages and blocks.
const LIVE: [usize; 15] = [
    1, 15, 16, 17, 127, 129, 2047, 2048, 2049, 2064, 2065, 2175, 2177, 2303, 2304,
];

/// Weights that leave few scores in the first histogram.
const SIZES: [f32; 9] = [
    0.0,
    -1.0,
    1e-13,
    -1e-20,
    1e10,
    1e36,
    -1e-43,
    f32::NAN,
    f32::INFINITY,
];

/// Edge contexts, odd weights, and slices of the table.
pub fn edges_agree() -> usize {
    let host = built(&PAGED, None);
    let mut scores = 0;
    for live in LIVE {
        for exact in [false, true] {
            let d = Data::new(&PAGED, live, live as u64, exact);
            scores += check(&host, &PAGED, &d, "");
        }
    }
    let s = Spec { rows: 115, ..PAGED };
    let d = Data::new(&s, 2290, 5, false);
    let want = wanted(&s, &d);
    for knobs in [
        "table_mb=32",
        "table_mb=1",
        "table_mb=1 share=3 tile=64",
        "share=1 tile=16 wide_rows=200",
    ] {
        let got = ran(&host, &s, &d, knobs).unwrap();
        scores += compared(&s, &want, &got).unwrap_or_else(|e| panic!("{knobs}: {e}"));
    }
    let s = Spec {
        float: F32_FORM,
        ..PAGED
    };
    let host = built(&s, None);
    for size in SIZES {
        let mut d = Data::new(&s, 2300, 9, false);
        d.weights.iter_mut().for_each(|w| *w *= size);
        scores += check(&host, &s, &d, "");
    }
    scores
}

/// Launch sizes that must not change a row.
const LAUNCHES: [usize; 8] = [1, 2, 4, 5, 8, 16, 33, 64];

/// Runs 64 rows at every launch size. Gives rows compared.
fn rows_differ(edit: Option<[&str; 2]>) -> Result<usize, String> {
    let all = Spec { rows: 64, ..PAGED };
    let host = built(&all, edit);
    let d = Data::new(&all, 2290, 11, false);
    let whole = ran(&host, &all, &d, "share=16")?;
    let stride = all.width.next_multiple_of(128);
    let mut compared = 0;
    for rows in LAUNCHES {
        for first in (0..64 - rows + 1).step_by(rows.max(8)) {
            let s = Spec { rows, ..all };
            let knobs = ["", "share=4", "share=16"][(first / 8 + rows) % 3];
            let part = ran(&host, &s, &d.rows(first, rows), knobs)?;
            for r in 0..rows {
                let at = first + r;
                let seen = d.live.min(d.positions[at] as usize + 1);
                let keys = |ran: &Ran, r: usize| ran.table[r * stride..][..seen].to_vec();
                let picks = |ran: &Ran, r: usize| ran.picks[r * s.keep..][..s.keep].to_vec();
                if keys(&part, r) != keys(&whole, at) || picks(&part, r) != picks(&whole, at) {
                    return Err(format!("{rows} rows change row {at}"));
                }
                compared += 1;
            }
        }
    }
    Ok(compared)
}

/// A row's scores and picks at every launch size.
pub fn rows_agree() -> usize {
    rows_differ(None).unwrap()
}

/// Rounds up in launches of more than 4 rows.
const BY_ROWS: [&str; 2] = [
    "uint key = dsa_order(dsa_score_row(staged + r * DSA_ROW_WORDS, side, pairs));",
    "uint key = dsa_order(dsa_score_row(staged + r * DSA_ROW_WORDS, side, pairs)) \
     + (s.count > 4u ? 1u : 0u);",
];

/// Kernel faults the reference must show, by name.
const FAULTS: [(&str, [&str; 2]); 7] = [
    (
        "a range runs past its end and counts zeros twice",
        ["min(span - past, (1u << shift) - 1u)", "(1u << shift) - 1u"],
    ),
    (
        "every key equal to the cut is taken",
        ["same < equal", "true"],
    ),
    (
        "the next pass clears bins that are still read",
        [
            "// The next pass clears these bins.\n    barrier(CLK_LOCAL_MEM_FENCE);",
            "",
        ],
    ),
    (
        "keys past the row's own are kept",
        ["(k + lane < seen) ? key : 0u", "key"],
    ),
    (
        "F32 queries lose the bits that BF16 drops",
        [
            "intel_sub_group_block_read8(from + h * DSA_DIM)",
            "(intel_sub_group_block_read8(from + h * DSA_DIM) & 0xFFFF0000u)",
        ],
    ),
    (
        "keys on the host are read from the card",
        ["keys = (entry >> 30u) != 0u ? host : keys;", ""],
    ),
    (
        "a bin that fits whole is dropped",
        ["return low - 1u;", "return low + span;"],
    ),
];

/// Broken kernel texts, which the checks above must catch.
pub fn broken_kernels_fail() -> Vec<String> {
    let mut faults = vec![rows_differ(Some(BY_ROWS)).expect_err("scores differ by rows")];
    let s = Spec {
        float: F32_FORM,
        ..PAGED
    };
    for (i, (name, edit)) in FAULTS.into_iter().enumerate() {
        let host = built(&s, Some(edit));
        // Not every draw reaches the faulty path.
        let fault = (9..25).find_map(|seed| {
            let mut d = Data::new(&s, 2300, seed, i == 1);
            d.positions[1] = 2170;
            if i == 0 {
                d.weights.fill(-1e-43);
            }
            let got = ran(&host, &s, &d, "").and_then(|g| compared(&s, &wanted(&s, &d), &g));
            got.err()
        });
        faults.push(format!("{name}: {}", fault.expect(name)));
    }
    faults
}

/// Sets picked from exact scores, against the interpreter.
pub fn matches_interpreter() -> [usize; 2] {
    let (mut rows, mut tied) = (0, 0);
    for (layout, seed) in [(kept::DENSE, 1), (&kept::PAGED16 as _, 2)] {
        let s = Spec {
            width: 320,
            keep: 64,
            layout,
            ..PAGED
        };
        let host = built(&s, None);
        for live in [40, 64, 65, 200, 320] {
            let d = Data::new(&s, live, seed + live as u64, true);
            let want = interpreted(&s, &d);
            // The longest rows also take a sample.
            let got = ran(&host, &s, &d, "probe=64").unwrap();
            let plain = ran(&host, &s, &d, "").unwrap();
            assert!(
                got.picks == plain.picks,
                "live {live}: a sample changes picks"
            );
            for r in 0..s.rows {
                // Missing picks hold the planned context.
                let ids = want[r * s.keep..][..s.keep].iter();
                let ids = ids.map(|&i| {
                    if i as usize >= live {
                        s.width as u32
                    } else {
                        i
                    }
                });
                let mut set: Vec<u32> = ids.collect();
                set.sort_unstable();
                assert_eq!(
                    got.picks[r * s.keep..][..s.keep],
                    set,
                    "live {live} row {r}"
                );
                rows += 1;
                let keys = row_keys(&d, s.width, r);
                let cut = set.iter().filter_map(|&i| keys.get(i as usize)).min();
                let all = |k: &&u32| Some(*k) == cut;
                let ids = set.iter().filter_map(|&i| keys.get(i as usize));
                tied += usize::from(ids.filter(all).count() < keys.iter().filter(all).count());
            }
        }
    }
    [rows, tied]
}

/// The interpreter's picks: every slot's keys, then the rows.
fn interpreted(s: &Spec, d: &Data) -> Vec<u32> {
    let g = s.graph(false);
    let mut store = Store::default();
    let key = |slot: u32, at: u32| {
        let from = (slot as usize * s.width + at as usize) * DIM;
        d.keys[from..from + DIM].iter().map(|&c| fp8_value(c))
    };
    let mut step = |q: Vec<f32>, w: Vec<f32>, by: [&[u32]; 2]| {
        let rows = by[0].len();
        let k: Vec<f32> = (0..rows).flat_map(|r| key(by[0][r], by[1][r])).collect();
        let ids = |v: &[u32]| Tensor::u32(vec![rows], v.to_vec());
        let inputs = [
            Tensor::f32(vec![rows, HEADS, DIM], q),
            Tensor::f32(vec![rows, DIM], k),
            Tensor::f32(vec![rows, 1, HEADS], w),
            ids(by[0]),
            ids(by[1]),
        ];
        run_kept(&g, &[], &mut store, 0, &inputs).unwrap().remove(0)
    };
    for slot in 0..s.seqs as u32 {
        let at: Vec<u32> = (0..d.live as u32).collect();
        let (q, w) = (
            vec![0.0; at.len() * HEADS * DIM],
            vec![0.0; at.len() * HEADS],
        );
        step(q, w, [&vec![slot; at.len()], &at]);
    }
    let picks = step(
        d.queries.clone(),
        d.weights.clone(),
        [&d.slots, &d.positions],
    );
    picks
        .indices()
        .unwrap()
        .into_iter()
        .map(|i| i as u32)
        .collect()
}
