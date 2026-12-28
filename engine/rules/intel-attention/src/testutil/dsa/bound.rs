//! A sampled lower bound must never change a pick.

use super::parity::{best, order};
use super::times::spec;
use super::{Host, Spec, pick_step};
use tessera_testkit::Noise;

/// Order keys of 2^-16, 2^16 and zero.
const LOW: u32 = 0xB780_0000;
const HIGH: u32 = 0xC780_0000;
const ZERO: u32 = 0x8000_0000;
const INFINITE: u32 = 0xFF80_0000;
/// Span of one of its counters.
const BIN: u32 = 1 << 18;
const KEEP: usize = 2048;

/// Planned keys of a row with `live` keys.
fn width(live: usize) -> usize {
    live.next_power_of_two().max(16_384)
}

/// Order keys of one row, and whether it counts twice.
struct Case {
    name: String,
    keys: Vec<u32>,
    twice: bool,
}

/// A row's visible keys, sampled keys and picks.
#[derive(Clone, Copy)]
struct Look {
    live: usize,
    probe: usize,
    keep: usize,
}

/// The usual sample of a row with `live` keys.
fn usual(live: usize) -> Look {
    Look {
        live,
        probe: 4096,
        keep: KEEP,
    }
}

impl Look {
    /// Lines of 16 keys the kernel samples.
    fn lines(self) -> usize {
        let blocks = self.live.div_ceil(128);
        let few = blocks * 128 < 6 * self.keep;
        if few {
            0
        } else {
            (self.probe / 16).min(blocks)
        }
    }

    /// Where the kernel samples the row.
    fn places(self) -> Vec<usize> {
        let lines = self.lines();
        let all = self.live.div_ceil(128) * 8;
        let stretch = all.checked_div(lines).unwrap_or(0);
        let hash = |i: usize| (i as u32).wrapping_mul(0x9E37_79B1) as usize;
        let line = |i: usize| i * stretch + ((hash(i) * stretch) >> 32);
        (0..lines)
            .flat_map(|i| line(i) * 16..line(i) * 16 + 16)
            .collect()
    }

    /// The sampled key, from the top, that sets the bound.
    fn rank(self) -> usize {
        let due = (self.keep * self.lines()).div_ceil(self.live.div_ceil(128) * 8);
        due + due / 2 + 48
    }

    /// Whether too few keys reach the bound.
    fn counts_twice(self, keys: &[u32]) -> bool {
        let at = |p: &usize| keys.get(*p).copied().unwrap_or(0);
        let mut seen: Vec<u32> = self.places().iter().map(at).collect();
        seen.sort_unstable_by(|a, b| b.cmp(a));
        let bound = match seen.get(self.rank() - 1) {
            Some(k) => floor(*k),
            None if seen.is_empty() => ZERO,
            None => 1,
        };
        bound > 1 && keys.iter().filter(|k| **k >= bound).count() < self.keep
    }
}

/// The lowest key that shares a counter with `key`.
fn floor(key: u32) -> u32 {
    let last = |from: u32| from + 1023 * BIN;
    match key {
        k if k >= last(LOW) => last(LOW),
        k if k >= LOW + BIN => k / BIN * BIN,
        k if k > ZERO => ZERO + 1,
        // Negative keys mirror positive ones.
        k if !k < LOW + BIN => !(LOW + BIN - 1),
        k if !k < last(LOW) - BIN => !(!k | (BIN - 1)),
        _ => 1,
    }
}

/// Draws rows of order keys.
struct Rows {
    look: Look,
    live: usize,
    /// The sampled places, then all others.
    places: Vec<usize>,
    /// How many of `places` are sampled.
    hits: usize,
    noise: Noise,
    cases: Vec<Case>,
}

impl Rows {
    fn new(look: Look) -> Self {
        let (live, mut places) = (look.live, look.places());
        places.retain(|p| *p < live);
        let hits = places.len();
        let mut rest = vec![true; live];
        places.iter().for_each(|p| rest[*p] = false);
        places.extend((0..live).filter(|p| rest[*p]));
        Self {
            look,
            live,
            places,
            hits,
            noise: Noise(live as u64 + 7),
            cases: Vec::new(),
        }
    }

    fn below(&mut self, n: u32) -> u32 {
        ((u64::from(self.noise.word()) * u64::from(n)) >> 32) as u32
    }

    /// A key within `[from, to)`.
    fn within(&mut self, from: u32, to: u32) -> u32 {
        from + self.below(to - from)
    }

    fn add(&mut self, name: &str, keys: Vec<u32>) {
        assert_eq!(keys.len(), self.live);
        self.cases.push(Case {
            name: format!("{name}, {} keys", self.live),
            twice: self.look.counts_twice(&keys),
            keys,
        });
    }

    /// `n` keys drawn by `tops` at `places`, others by `rest`.
    fn split(
        &mut self,
        places: &[usize],
        mut tops: impl FnMut(&mut Self) -> u32,
        mut rest: impl FnMut(&mut Self) -> u32,
    ) -> Vec<u32> {
        let mut keys: Vec<u32> = (0..self.live).map(|_| rest(self)).collect();
        places.iter().for_each(|p| keys[*p] = tops(self));
        keys
    }

    /// `n` of all places, anywhere.
    fn spread(&mut self, n: usize) -> Vec<usize> {
        let mut all: Vec<usize> = (0..self.live).collect();
        for i in 0..n {
            let j = i + self.below((self.live - i) as u32) as usize;
            all.swap(i, j);
        }
        all.truncate(n);
        all
    }

    /// One value, or none that counts.
    fn flat(&mut self) {
        let n = self.live;
        for (name, key) in [
            ("every key equal", order(1.5)),
            ("every key equal and negative", order(-1.5)),
            ("every score zero", ZERO),
            ("no score a number", 0),
            ("every score infinite", INFINITE),
        ] {
            self.add(name, vec![key; n]);
        }
        let ranges = [
            ("every score negative", 1, ZERO),
            ("every score negative, in range", !HIGH, !LOW),
            ("every score tiny", ZERO + 1, LOW),
            ("every score tiny and negative", !LOW, ZERO),
            ("every score huge", HIGH, INFINITE + 1),
            ("every score huge and negative", 1, !HIGH),
            ("every score in range", LOW, HIGH),
        ];
        for (name, from, to) in ranges {
            let keys = (0..n).map(|_| self.within(from, to)).collect();
            self.add(name, keys);
        }
    }

    /// Around as many positive keys as picks.
    fn borders(&mut self) {
        let keep = self.look.keep;
        for n in [keep - 1, keep, keep + 1] {
            let sampled = self.places[..n].to_vec();
            let places: [(&str, Vec<usize>); 4] = [
                ("first", (0..n).collect()),
                ("last", (self.live - n..self.live).collect()),
                ("anywhere", self.spread(n)),
                ("where the sample looks", sampled),
            ];
            for (at, places) in &places {
                for (rest, from, to) in [
                    ("zero", ZERO, ZERO + 1),
                    ("negative", 1, ZERO),
                    ("not numbers", 0, 1),
                    ("tiny", ZERO + 1, LOW),
                ] {
                    let tops = |r: &mut Self| r.within(LOW, HIGH);
                    let keys = self.split(places, tops, |r| r.within(from, to));
                    self.add(&format!("{n} positive keys {at}, others {rest}"), keys);
                }
                let tops = |r: &mut Self| r.within(HIGH, INFINITE + 1);
                let keys = self.split(places, tops, |r| r.within(LOW, HIGH));
                self.add(&format!("{n} huge keys {at}"), keys);
            }
        }
    }

    /// Samples unlike the rest of the row.
    fn misled(&mut self) {
        let hit = self.places[..self.hits].to_vec();
        let (keep, rank) = (self.look.keep, self.look.rank());
        // Either sign, the better keys far from the others.
        for (sign, worse, better) in [("", 1.0, 1024.0), ("negative ", -1024.0, -1.0)] {
            let [worse, better] = [worse, better].map(order);
            let small = move |r: &mut Self| r.within(worse, worse + 30 * BIN);
            let large = move |r: &mut Self| r.within(better, better + 100 * BIN);
            for n in [500, keep - 1, keep, keep + 1] {
                let some: Vec<usize> = hit.iter().copied().take(n).collect();
                let keys = self.split(&some, large, small);
                self.add(&format!("the sample sees {n} better {sign}keys"), keys);
            }
            let keys = self.split(&hit, small, large);
            self.add(&format!("the sample sees the worse {sign}keys"), keys);
            let keys = self.split(&hit, |_| 0, small);
            self.add(&format!("the sample misses every {sign}number"), keys);
        }
        // The bound itself is a key, many times.
        for (sign, at) in [("", order(1.0) + 9 * BIN), ("negative ", !order(1.5) + 1)] {
            assert_eq!(floor(at), at, "not a bound");
            let some: Vec<usize> = hit.iter().copied().take(rank + 100).collect();
            let under = |r: &mut Self| r.within(at - 40 * BIN, at);
            let keys = self.split(&some, |_| at, under);
            self.add(&format!("the bound is a {sign}key"), keys);
            let others = self.places[self.hits..][..keep - rank + 100].to_vec();
            let mut keys = self.split(&others, under, |_| 1);
            some.iter().for_each(|p| keys[*p] = at);
            self.add(&format!("the bound is a {sign}key, few below"), keys);
        }
    }

    /// Orders, ties, ends of counters, and runs of keys.
    fn shapes(&mut self) {
        let n = self.live;
        let step = (HIGH - LOW) / n as u32;
        let up: Vec<u32> = (0..n as u32).map(|k| LOW + k * step).collect();
        let mirrored = up.iter().map(|k| !k).collect();
        let down = up.iter().rev().copied().collect();
        self.add("rising keys", up);
        self.add("falling keys", down);
        self.add("falling negative keys", mirrored);
        for three in [[1.0, 1.5, 3.0], [-3.0, -1.5, -1.0]] {
            let three = three.map(order);
            let keys = (0..n).map(|_| three[[0, 0, 0, 1, 1, 1, 1, 2][self.below(8) as usize]]);
            let keys = keys.collect();
            self.add(&format!("three values from {:x}", three[0]), keys);
        }
        let ends = [LOW - 1, LOW, LOW + 1, HIGH - 1, HIGH, HIGH + 1];
        let mut ends: Vec<u32> = ends.iter().flat_map(|k| [*k, !k]).collect();
        ends.extend([ZERO, 0]);
        let keys = (0..n).map(|_| ends[self.below(14) as usize]).collect();
        self.add("the ends of the range", keys);
        for (sign, flip) in [("", 0), ("negative ", u32::MAX)] {
            let keys = (0..n).map(|_| {
                let edge = LOW + (1 + self.below(1023)) * BIN - self.below(2);
                edge ^ flip
            });
            let keys = keys.collect();
            self.add(&format!("the ends of {sign}counters"), keys);
        }
        for long in [8, 16, 51, 400] {
            let starts = self.spread(self.look.keep / long + 1);
            let runs = starts.iter().flat_map(|s| *s..(s + long).min(n));
            let runs: Vec<usize> = runs.collect();
            for ends in [[0.1, 8.0, 64.0], [-64.0, -8.0, -0.1]] {
                let [from, mid, to] = ends.map(order);
                let keys = self.split(&runs, |r| r.within(mid, to), |r| r.within(from, mid));
                self.add(&format!("runs of {long} up to {}", ends[2]), keys);
            }
        }
        for every in [8, 16, 128] {
            let one: Vec<u32> = (0..every).map(|_| self.within(LOW, HIGH)).collect();
            let keys = (0..n).map(|k| one[k % every]).collect();
            self.add(&format!("a text of {every} keys"), keys);
        }
    }

    /// Sums of four heads with weights of either sign.
    fn heads(&mut self) {
        for weights in [
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 0.7, -0.6, -1.1],
            [0.1, -0.7, -0.9, -1.1],
            [-0.4, -0.7, -0.9, -1.1],
        ] {
            for _ in 0..4 {
                let keys = (0..self.live).map(|_| {
                    let hits = weights.map(|w: f32| w * (self.noise.draw() + 0.6).max(0.0));
                    order(hits.iter().sum())
                });
                let keys = keys.collect();
                self.add(&format!("sums of heads {weights:?}"), keys);
            }
        }
    }

    fn all(look: Look) -> Vec<Case> {
        let mut rows = Self::new(look);
        rows.flat();
        rows.heads();
        // Shorter rows are picked whole.
        if look.live > 2 * look.keep {
            rows.borders();
            rows.misled();
            rows.shapes();
        }
        rows.cases
    }
}

/// Counts the rows that a second count runs for.
const COUNTED: [&str; 2] = [
    "// Too few keys, so the rest comes from below.",
    "g_looks[get_group_id(0)] += get_local_id(0) == 0u;",
];

/// The kernel with a count, and a fault if given.
fn built(fault: Option<[&str; 2]>) -> Host {
    let plan = rows(1, 1, KEEP).plan("");
    let step = pick_step(&plan).expect("a fused pick");
    let edits: Vec<_> = [Some(COUNTED), fault].into_iter().flatten().collect();
    Host::edited("bound", step, &edits)
}

/// `count` rows of one slot that holds `live` keys.
fn rows(count: usize, live: usize, keep: usize) -> Spec {
    let seqs = 1;
    Spec {
        seqs,
        keep,
        ..spec(count, width(live))
    }
}

/// Rows that count twice, or the first wrong pick.
fn compared(host: &Host, cases: &[Case], keep: usize, knobs: &str) -> Result<usize, String> {
    let seen = |c: &Case| c.keys.len();
    let live = cases.iter().map(seen).max().unwrap_or(1);
    let width = width(live);
    let mut table = Vec::with_capacity(cases.len() * width);
    for c in cases {
        table.extend_from_slice(&c.keys);
        table.resize(table.len().next_multiple_of(128), 0);
        // Stale scores past the row's own must stay unread.
        table.resize(table.len().next_multiple_of(width), u32::MAX);
    }
    let plan = rows(cases.len(), live, keep).plan(knobs);
    let step = pick_step(&plan).expect("a fused pick");
    let positions: Vec<u32> = cases.iter().map(|c| seen(c) as u32 - 1).collect();
    let [picks, looks] = host.pick(step, live, &positions, &table)?;
    for (r, c) in cases.iter().enumerate() {
        if picks[r * keep..][..keep] != best(&c.keys, keep, width) {
            return Err(format!("{}: other picks", c.name));
        }
        if u32::from(c.twice) != looks[r] {
            return Err(format!("{}: {} second counts", c.name, looks[r]));
        }
    }
    Ok(looks.iter().sum::<u32>() as usize)
}

/// Every case equals a sort. Gives rows, and second counts.
fn agree(cases: &[Case], keep: usize, arms: &[&str]) -> [usize; 2] {
    let host = built(None);
    let parts = cases.chunks(96);
    let (mut rows, mut twice) = (0, 0);
    for (part, knobs) in parts.flat_map(|p| arms.iter().map(move |k| (p, k))) {
        let seen = compared(&host, part, keep, knobs);
        twice += seen.unwrap_or_else(|e| panic!("{knobs}: {e}"));
        rows += part.len();
    }
    [rows, twice]
}

/// The shortest row that is sampled, one less, and more.
const LIVE: [usize; 4] = [4155, 12_160, 12_161, 16_384];

fn summed(all: impl IntoIterator<Item = [usize; 2]>) -> [usize; 2] {
    let add = |sum: [usize; 2], seen: [usize; 2]| [sum[0] + seen[0], sum[1] + seen[1]];
    all.into_iter().fold([0; 2], add)
}

/// Both group sizes, with the usual sample.
pub fn bounds_agree() -> [usize; 2] {
    let arms = ["probe=4096", "probe=4096 wide_rows=0"];
    summed(LIVE.map(|live| agree(&Rows::all(usual(live)), KEEP, &arms)))
}

/// Samples from none to every block, and other picks.
pub fn samples_agree() -> [usize; 2] {
    let one = |[live, probe, keep]: [usize; 3], arms: &[&str]| {
        let look = Look { live, probe, keep };
        agree(&Rows::all(look), keep, arms)
    };
    let mut all = Vec::new();
    for live in [LIVE[2], LIVE[3]] {
        all.push(one([live, 0, KEEP], &["probe=0", "probe=0 wide_rows=0"]));
        all.push(one([live, 600, KEEP], &["probe=600"]));
        all.push(one([live, 65_536, KEEP], &["probe=65536"]));
    }
    // Less than a line, and one that sets no bound.
    all.push(one([LIVE[3], 1, KEEP], &["probe=1", "probe=15"]));
    all.push(one([LIVE[3], 16, KEEP], &["probe=16"]));
    all.push(one([40_000, 4096, KEEP], &["probe=4096"]));
    // The most picks, with and without a sample.
    for live in [24_448, 24_449] {
        all.push(one([live, 4096, 4095], &["probe=4096"]));
    }
    summed(all)
}

/// Rows of one launch that see one key to all.
pub fn mixed_rows_agree() -> [usize; 2] {
    let short = [1, 16, 129, 2047, 2048, 2049];
    let long = [4155, 12_160, 12_161, 16_385, 20_000];
    let rows = |live: &usize| Rows::all(usual(*live)).into_iter();
    let mut left: Vec<_> = short.iter().chain(&long).map(rows).collect();
    let mut cases = Vec::new();
    while left.iter().any(|rows| rows.len() > 0) {
        cases.extend(left.iter_mut().filter_map(Iterator::next));
    }
    agree(&cases, KEEP, &["probe=4096", "probe=4096 wide_rows=0"])
}

/// Faults that the cases must show, by name.
const FAULTS: [(&str, [&str; 2]); 7] = [
    (
        "keys below a high bound are lost",
        ["bin == DSA_NONE && low > 1u", "rank > keep"],
    ),
    (
        "keys at the bound are counted twice",
        ["1u, low - 1u, hist", "1u, low, hist"],
    ),
    (
        "keys above the bound stay in the rank",
        [
            "dsa_count_wide(keys, blocks, 1u,",
            "rank = keep; dsa_count_wide(keys, blocks, 1u,",
        ],
    ),
    (
        "zeros count as negative",
        ["if (key == DSA_ZERO) {", "if (key == 0u) {"],
    ),
    (
        "negative counters begin one key late",
        ["<< DSA_STEP) + 1u;", "<< DSA_STEP) + 2u;"],
    ),
    (
        "keys above 2^16 are lost",
        ["(bin == 2047u) ? DSA_NONE : ", ""],
    ),
    (
        "a sampled zero sets a bound above it",
        [
            "uint up = (key > DSA_ZERO) ? 1u : 0u;",
            "uint up = (key >= DSA_ZERO) ? 1u : 0u;",
        ],
    ),
];

/// Broken bounds, each of which the cases must catch.
pub fn broken_bounds_fail() -> Vec<String> {
    let cases = Rows::all(usual(LIVE[3]));
    let caught = |(name, edit)| {
        let host = built(Some(edit));
        let fault = cases.chunks(96).find_map(|part| {
            let ran = compared(&host, part, KEEP, "probe=4096 wide_rows=200");
            ran.err()
        });
        format!("{name}: {}", fault.expect(name))
    };
    FAULTS.map(caught).to_vec()
}
