//! Simulated rounds: chosen depths against every fixed depth.

use super::{LoadDepth, SpecLen};
use tessera_engine_hooks::{mtp_row_bucket, row_bucket};

const CAP: usize = 3;

/// Round costs of one machine in milliseconds.
#[derive(Clone, Copy, Debug)]
struct Machine {
    /// A check: base, each row to 16, each beyond.
    check: [f64; 3],
    /// A draft step: its base, then each row.
    draft: [f64; 2],
    /// Each row read whole by the host.
    whole_row: f64,
    /// Rounds the host slows: every, count, factor.
    slow: (usize, usize, f64),
}

const fn machine(check: [f64; 3], draft: [f64; 2], whole_row: f64) -> Machine {
    Machine {
        check,
        draft,
        whole_row,
        slow: (1, 0, 1.0),
    }
}

/// All kernels generic but the experts.
const OLD: Machine = machine([14.3, 2.2, 1.6], [1.7, 0.12], 7.5);
/// Kernels for one to sixteen rows.
const NEW: Machine = machine([8.9, 1.05, 1.2], [1.2, 0.10], 7.5);
/// Rounds slowed by work the rule cannot name.
const SLOW: Machine = machine([21.8, 9.7, 9.1], [1.7, 0.12], 0.0);
/// Drafts that cost one stream more than they bring.
const COSTLY: Machine = machine([8.9, 8.0, 2.0], [6.0, 0.10], 0.0);

const PROSE: [f64; CAP] = [0.62, 0.60, 0.55];
const CODE: [f64; CAP] = [0.80, 0.78, 0.72];

impl Machine {
    fn check_ms(&self, rows: usize, whole: bool) -> f64 {
        let b = row_bucket(rows) as f64;
        let [base, row, beyond] = self.check;
        let read = if whole { self.whole_row * b } else { 0.0 };
        base + row * (b.min(16.0) - 1.0) + beyond * (b - 16.0).max(0.0) + read
    }

    fn draft_ms(&self, kept: usize, depths: &[usize]) -> f64 {
        let one = |rows: usize| self.draft[0] + self.draft[1] * mtp_row_bucket(rows) as f64;
        let steps = depths.iter().copied().max().unwrap_or(0);
        let later = (1..steps).map(|s| one(depths.iter().filter(|&&d| d > s).count()));
        // A round without drafts still feeds the drafter's KV.
        let first = if steps == 0 { 0.6 } else { 1.0 };
        first * one(kept) + later.sum::<f64>()
    }

    fn slowed(&self, round: usize) -> f64 {
        let (every, count, factor) = self.slow;
        if round % every < count { factor } else { 1.0 }
    }
}

/// Streams that decode in rounds under one depth rule.
struct Sim {
    load: LoadDepth,
    dice: u64,
    rates: [f64; CAP],
    specs: Vec<SpecLen>,
    drafts: Vec<usize>,
}

impl Sim {
    fn new(load: LoadDepth, users: usize, rates: [f64; CAP], seed: u64) -> Self {
        Self {
            load,
            dice: 0x9E37_79B9_7F4A_7C15 ^ (seed << 32),
            rates,
            specs: vec![SpecLen::fixed(CAP).with_mtp_seeds(); users],
            drafts: vec![0; users],
        }
    }

    /// The next number of a fixed sequence in `0..1`.
    fn roll(&mut self) -> f64 {
        self.dice ^= self.dice << 13;
        self.dice ^= self.dice >> 7;
        self.dice ^= self.dice << 17;
        (self.dice >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Tokens a second of `rounds`. `fixed` overrides the rule.
    fn run(&mut self, (m, whole): (Machine, bool), rounds: usize, fixed: Option<usize>) -> f64 {
        let n = self.specs.len();
        let slots: Vec<u32> = (0..n as u32).collect();
        let (mut ms, mut tokens) = (0.0, 0usize);
        for round in 0..rounds {
            let rows = n + self.drafts.iter().sum::<usize>();
            let v = m.check_ms(rows, whole) * (1.0 + 0.04 * self.roll()) * m.slowed(round);
            self.load.set_kind(usize::from(whole));
            let mut kept = 0;
            for i in 0..n {
                let k = self.drafts[i];
                let ok = (0..k).take_while(|&j| self.roll() < self.rates[j]).count();
                if k > 0 {
                    self.specs[i].observe_held(k, ok, None, true);
                }
                kept += ok + 1;
            }
            // Answers end now and then.
            if round % 97 == 96 {
                self.specs[(round / 97) % n] = SpecLen::fixed(CAP).with_mtp_seeds();
            }
            let specs: Vec<&SpecLen> = self.specs.iter().collect();
            let (picked, _) = self.load.pick_hetero(&slots, &specs, &vec![CAP; n], false);
            let depths = fixed.map_or(picked, |d| vec![d; n]);
            let d = m.draft_ms(kept, &depths) * (1.0 + 0.04 * self.roll()) * m.slowed(round);
            self.load.record_kept(&slots, &depths);
            self.load.time_split(n, rows, v, &depths, Some(d));
            if let Some(sent) = self.load.take() {
                self.load.observe(sent);
            }
            (ms, tokens) = (ms + v + d, tokens + kept);
            self.drafts = depths;
        }
        tokens as f64 / ms * 1e3
    }
}

/// Speed against the best fixed depth after each of `before`.
fn shares<const N: usize>(
    (fresh, seed): (bool, u64),
    users: usize,
    m: Machine,
    rates: [f64; CAP],
    before: [Option<(Machine, bool)>; N],
) -> [f64; N] {
    let fixed = |d| Sim::new(LoadDepth::new(0), users, rates, 0).run((m, false), 2000, Some(d));
    let best = (0..=CAP).map(fixed).fold(0.0, f64::max);
    before.map(|b| {
        let mut load = LoadDepth::new(LoadDepth::DEFAULT_PROBE);
        load.set_fresh(fresh);
        let mut sim = Sim::new(load, users, rates, seed);
        if let Some(slow) = b {
            sim.run(slow, 300, None);
        }
        sim.run((m, false), 1000, None) / best
    })
}

#[test]
fn fresh_times_near_best() {
    let (mut low, after) = (Vec::new(), |m| Some((m, false)));
    let hosts = [(40, 1, 5.0), (40, 5, 1.6), (20, 4, 1.6), (200, 5, 3.0)];
    let slowed = hosts.map(|slow| Machine { slow, ..NEW });
    for (users, seed) in [1, 2, 4, 8, 16].into_iter().zip(0..) {
        for rates in [PROSE, CODE] {
            for m in [OLD, NEW, COSTLY].into_iter().chain(slowed) {
                let before = [None, Some((m, true)), after(SLOW), after(COSTLY)];
                let got = shares((true, seed), users, m, rates, before);
                if got.iter().any(|&s| s < 0.88) {
                    low.push(format!("{users} {rates:?} {m:?}: {got:.3?}"));
                }
            }
        }
    }
    assert!(low.is_empty(), "{low:#?}");
}

/// A slow start is timed again, whatever the dice.
#[test]
fn slow_start_forgotten() {
    let slow = |m, n, by| Machine {
        slow: (usize::MAX, n, by),
        ..m
    };
    let (mut sum, mut low, mut n) = (0.0, 1.0f64, 0.0);
    for seed in 0..6 {
        for (users, m) in [(4, OLD), (4, NEW), (8, NEW), (16, OLD), (16, NEW)] {
            let before = [(5, 3.0), (8, 5.0)].map(|(n, by)| Some((slow(m, n, by), false)));
            for share in shares((true, seed), users, m, CODE, before) {
                (sum, low, n) = (sum + share, low.min(share), n + 1.0);
            }
        }
    }
    assert!(sum / n > 0.975 && low > 0.93, "{} {low}", sum / n);
}

#[test]
fn means_stay_stale() {
    let old = |users, rates, before| shares((false, 0), users, NEW, rates, [before])[0];
    // Whole rows teach high times for deep drafts.
    assert!(old(1, CODE, Some((NEW, true))) < 0.93);
    assert!(old(4, CODE, Some((NEW, true))) < 0.90);
    // Single slots timed again widen most checks.
    assert!(old(16, PROSE, None) < 0.90);
}
