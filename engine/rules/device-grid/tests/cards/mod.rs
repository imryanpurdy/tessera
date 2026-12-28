//! Four ranks on four Intel cards, with known data.

pub(crate) mod round;
pub(crate) mod wide;

use std::sync::Barrier;
use std::thread;
use std::time::{Duration, Instant};
use tessera_device_grid::p2p::P2p;
use tessera_engine_comm::{Blocking, Memory, exchange_regions};
use tessera_gpukit::device::DeviceBuffer;
use tessera_gpukit::intel::Context;
use tessera_lower::Knobs;

pub(crate) const RANKS: usize = 4;

pub(crate) type Buffer = DeviceBuffer<Context>;

pub(crate) fn bf16(v: f32) -> u16 {
    let b = v.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

pub(crate) fn float(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

/// `n` bf16 values between -2 and 2.
pub(crate) fn noise(seed: u64, n: usize) -> Vec<u16> {
    let one = |i: usize| {
        let mut z = (seed << 32 | i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 29)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        bf16(((z >> 40) as f32 / 8_388_608.0 - 1.0) * 2.0)
    };
    (0..n).map(one).collect()
}

pub(crate) fn upload(ctx: &Context, words: &[u16]) -> Buffer {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_ne_bytes()).collect();
    let buffer = DeviceBuffer::alloc(ctx, bytes.len()).unwrap();
    buffer.write_bytes(&bytes).unwrap();
    buffer
}

pub(crate) fn download(buffer: &Buffer, len: usize) -> Result<Vec<u16>, String> {
    let mut bytes = vec![0; len * 2];
    buffer.read_bytes(&mut bytes).map_err(|e| e.to_string())?;
    let (pairs, _) = bytes.as_chunks::<2>();
    Ok(pairs.iter().map(|&b| u16::from_ne_bytes(b)).collect())
}

/// Runs `bursts` on every rank. `card` sets them up.
pub(crate) fn four<C, T: Send>(
    switches: &[&str],
    bursts: usize,
    card: impl Fn(usize, &Context) -> C + Sync,
    burst: impl Fn(&mut C, &mut P2p<Context>, usize) -> Result<(), String> + Sync,
    end: impl Fn(C) -> T + Sync,
) -> Vec<Result<T, String>> {
    let turn = Barrier::new(RANKS);
    let run = &|r: usize, link: Memory| {
        let ctx = Context::new(r).expect("a card for each rank");
        let mut boot = Blocking::new(link, 256, Duration::from_secs(60));
        let mut knobs = Knobs::default();
        // Ranks give up long before the driver does.
        for knob in [&["intel_spins=1000000"], switches].concat() {
            knobs.parse(&format!("p2p_sum:{knob}")).unwrap();
        }
        let mut own = card(r, &ctx);
        // Last, so that all four ranks reach the barrier.
        let mut p2p = P2p::on(&ctx, &mut boot, &knobs).unwrap();
        let mut done = Ok(());
        for n in 0..bursts {
            turn.wait();
            // A rank that failed still meets the others.
            if done.is_ok() {
                done = burst(&mut own, &mut p2p, n);
            }
        }
        // Ranks keep memory until all writes to it end.
        turn.wait();
        let start = Instant::now();
        drop(p2p);
        // Each rank's last acks let the others go at once.
        if done.is_ok() && start.elapsed() > Duration::from_secs(1) {
            done = Err("the last acks are missing".into());
        }
        done.map(|()| end(own))
    };
    let links = Memory::ranks(RANKS as u32, &exchange_regions(RANKS as u32, 256));
    thread::scope(|s| {
        let start = |(r, link)| s.spawn(move || run(r, link));
        let threads: Vec<_> = links.into_iter().enumerate().map(start).collect();
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    })
}

/// Holds if every rank ends well and alike.
pub(crate) fn alike<T: PartialEq + std::fmt::Debug>(ranks: &[Result<T, String>]) {
    for (r, rank) in ranks.iter().enumerate() {
        assert!(rank.is_ok(), "rank {r}: {:?}", rank.as_ref().err());
        assert_eq!(rank, &ranks[0], "rank {r} and rank 0 differ");
    }
}
