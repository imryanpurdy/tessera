//! Sums of joined lengths on four Intel cards.

#![cfg(feature = "intel")]

use std::sync::Barrier;
use std::thread;
use std::time::Duration;
use tessera_device_grid::p2p::P2p;
use tessera_engine_comm::{Blocking, Memory, exchange_regions};
use tessera_gpukit::device::DeviceBuffer;
use tessera_gpukit::intel::Context;
use tessera_gpukit::testing;
use tessera_lower::Knobs;
use tessera_mem::DType;
use tessera_run::Sum;

const RANKS: usize = 4;
/// Values a row of two sums that a plan joins.
const PARTS: [usize; 2] = [3072, 768];
/// Rows up to which a plan joins them.
const MOST: usize = 64;
const ROUNDS: usize = 8;

fn bf16(v: f32) -> u16 {
    let b = v.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

fn float(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

/// `n` bf16 values of very different sizes.
fn noise(seed: u64, n: usize) -> Vec<u16> {
    let one = |i: usize| {
        let mut z = (seed << 32 | i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 29)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let scale = [1.0, 64.0, 1_048_576.0][(z >> 8) as usize % 3];
        bf16(((z >> 40) as f32 / 8_388_608.0 - 1.0) * scale)
    };
    (0..n).map(one).collect()
}

/// Each rank's part. The sum shows the order of additions.
fn parts(n: usize) -> Vec<Vec<u16>> {
    let mut parts: Vec<_> = (1..=RANKS as u64).map(|seed| noise(seed, n)).collect();
    for i in (0..n).step_by(3) {
        // Two ranks cancel, and leave what the others rounded.
        let one = i % RANKS;
        let two = (one + 1 + i / RANKS % (RANKS - 1)) % RANKS;
        parts[two][i] = parts[one][i] ^ 0x8000;
    }
    parts
}

/// The sum in the order `ranks`, rounded once.
fn total(parts: &[Vec<u16>], ranks: [usize; RANKS]) -> Vec<u16> {
    let add = |at: usize| ranks.iter().fold(0.0, |sum, &r| sum + float(parts[r][at]));
    (0..parts[0].len()).map(|at| bf16(add(at))).collect()
}

type Buffer = DeviceBuffer<Context>;

/// Row counts of round `n`, long and short ones mixed.
fn burst(n: usize) -> impl Iterator<Item = usize> {
    (0..MOST).map(move |k| (k * 19 + n) % MOST + 1)
}

/// One rank on its own card.
struct Card<'a> {
    want: &'a [u16],
    p2p: P2p<Context>,
    from: Buffer,
    /// Per row count, the joined sum, then its parts.
    outs: Vec<[Buffer; 2]>,
}

impl Card<'_> {
    /// Queues every length, joined and apart, and checks all.
    fn round(&mut self, n: usize) -> Result<(), String> {
        let from = self.from.device_ptr();
        for rows in burst(n) {
            let [joined, apart] = self.outs[rows - 1].each_ref().map(|b| b.device_ptr());
            let [first, rest] = PARTS.map(|part| part * rows);
            for (to, start, len) in [
                (joined, 0, first + rest),
                (apart, 0, first),
                (apart, first, rest),
            ] {
                let at = start as u64 * 2;
                let sum = self.p2p.sum_bf16(from + at, to + at, len, DType::Bf16);
                sum.map_err(|e| e.to_string())?;
            }
        }
        self.p2p.check().map_err(|e| e.to_string())?;
        for rows in burst(n) {
            for (out, name) in self.outs[rows - 1].iter().zip(["joined", "apart"]) {
                let mut bytes = vec![0; (PARTS[0] + PARTS[1]) * rows * 2];
                out.read_bytes(&mut bytes).map_err(|e| e.to_string())?;
                let (pairs, _) = bytes.as_chunks::<2>();
                let got = pairs.iter().map(|&b| u16::from_ne_bytes(b));
                let bad = got.zip(self.want).filter(|(got, want)| got != *want);
                match bad.count() {
                    0 => {}
                    bad => return Err(format!("round {n}, {rows} rows {name}: {bad} values off")),
                }
            }
        }
        Ok(())
    }
}

/// Runs on four cards, only when asked.
#[test]
fn joined_lengths_device() {
    if !testing::intel_requested() {
        return;
    }
    testing::require_gpu();
    let len = (PARTS[0] + PARTS[1]) * MOST;
    let parts = parts(len);
    let want = total(&parts, [0, 1, 2, 3]);
    assert_ne!(want, total(&parts, [3, 1, 2, 0]));
    let turn = Barrier::new(RANKS);
    let run = &|r: usize, link: Memory| -> Result<(), String> {
        let ctx = Context::new(r).expect("a card for each rank");
        let mut boot = Blocking::new(link, 256, Duration::from_secs(60));
        let mut knobs = Knobs::default();
        // Ranks give up long before the driver does.
        knobs.parse("p2p_sum:intel_spins=1000000").unwrap();
        let buffer = |bytes: usize| DeviceBuffer::alloc(&ctx, bytes).unwrap();
        let from = buffer(len * 2);
        let bytes: Vec<u8> = parts[r].iter().flat_map(|w| w.to_ne_bytes()).collect();
        from.write_bytes(&bytes).unwrap();
        let out = |rows| [0; 2].map(|_| buffer((PARTS[0] + PARTS[1]) * rows * 2));
        let outs = (1..=MOST).map(out).collect();
        // Last, so that all four ranks reach the barrier.
        let p2p = P2p::on(&ctx, &mut boot, &knobs).unwrap();
        let mut card = Card {
            want: &want,
            p2p,
            from,
            outs,
        };
        let mut done = Ok(());
        for n in 0..ROUNDS {
            turn.wait();
            // A rank that failed still meets the others.
            if done.is_ok() {
                done = card.round(n);
            }
        }
        // Ranks keep memory until all writes to it end.
        turn.wait();
        done
    };
    let links = Memory::ranks(RANKS as u32, &exchange_regions(RANKS as u32, 256));
    let ranks: Vec<_> = thread::scope(|s| {
        let start = |(r, link)| s.spawn(move || run(r, link));
        let threads: Vec<_> = links.into_iter().enumerate().map(start).collect();
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    });
    for (r, rank) in ranks.iter().enumerate() {
        assert_eq!(rank, &Ok(()), "rank {r}");
    }
}
