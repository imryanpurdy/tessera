//! Uploads in turn, and marks between queued works.

#![cfg(feature = "intel")]

use std::time::Instant;
use tessera_gpukit::Error;
use tessera_gpukit::device::{Device, DeviceBuffer};
use tessera_gpukit::intel::{Context, Kernel};
use tessera_gpukit::launch::{KernelArgs, launch_1d};
use tessera_gpukit::testing;

/// Spins, then adds what it reads.
const LATE: &str = "
kernel void late(global uint *spun, global const uint *in, global uint *out, uint turns) {
    uint x = spun[0] | 1u;
    for (uint i = 0u; i < turns; i++) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
    }
    spun[0] = x;
    out[0] += in[x == 0u ? 1 : 0];
}
";

/// Writes over an upload.
const WIPE: &str = "
kernel void wipe(global uint *in) {
    in[get_global_id(0)] = 1000u;
}
";

struct Rig<'a> {
    ctx: &'a Context,
    late: Kernel,
    wipe: Kernel,
    spun: DeviceBuffer<Context>,
    input: DeviceBuffer<Context>,
    sum: DeviceBuffer<Context>,
}

impl Rig<'_> {
    fn new(ctx: &Context, bytes: usize) -> Result<Rig<'_>, Error> {
        let alloc = |bytes| DeviceBuffer::alloc(ctx, bytes);
        let (spun, input, sum) = (alloc(64)?, alloc(bytes)?, alloc(64)?);
        ctx.zero(spun.device_ptr(), 64)?;
        ctx.zero(sum.device_ptr(), 64)?;
        let late = ctx.compile(LATE, "late")?;
        let wipe = ctx.compile(WIPE, "wipe")?;
        Ok(Rig {
            ctx,
            late,
            wipe,
            spun,
            input,
            sum,
        })
    }

    fn late(&self, turns: u32) -> Result<(), Error> {
        let mut args = KernelArgs::new();
        args.device_ptr(self.spun.device_ptr());
        args.device_ptr(self.input.device_ptr());
        args.device_ptr(self.sum.device_ptr()).u32(turns);
        launch_1d(self.ctx, &self.late, 1, &mut args)
    }

    fn wipe(&self, bytes: usize) -> Result<(), Error> {
        let mut args = KernelArgs::new();
        args.device_ptr(self.input.device_ptr());
        launch_1d(self.ctx, &self.wipe, bytes / 4, &mut args)
    }

    fn give(&self, word: u32, bytes: usize) -> Result<(), Error> {
        let bytes = word.to_ne_bytes().repeat(bytes / 4);
        self.ctx.upload(self.input.device_ptr(), &bytes)
    }

    fn sum(&self) -> Result<u32, Error> {
        let mut sum = [0; 4];
        self.ctx.download(self.sum.device_ptr(), &mut sum)?;
        Ok(u32::from_ne_bytes(sum))
    }
}

/// Runs `test` with uploads in turn, where a card is.
fn in_turn(test: impl FnOnce(&Context) -> Result<(), Error>) -> Result<(), Error> {
    if !testing::intel_requested() {
        return Ok(());
    }
    testing::require_gpu();
    let ctx = Context::new(0)?;
    ctx.order_uploads(true);
    let done = test(&ctx);
    ctx.order_uploads(false);
    done
}

/// Each kernel meets the upload before it, no later one.
#[test]
fn uploads_keep_turns() -> Result<(), Error> {
    in_turn(|ctx| {
        for bytes in [4, 4096, 64 << 10, 3 << 20] {
            let rig = Rig::new(ctx, bytes)?;
            for word in 1..=40u32 {
                rig.give(word, bytes)?;
                rig.late(1 << 16)?;
                rig.wipe(bytes)?;
                if word % 8 == 0 {
                    ctx.mark()?;
                }
            }
            assert_eq!(rig.sum()?, 820, "{bytes} bytes");
        }
        Ok(())
    })
}

/// Small uploads arrive on both sides of 4 GiB.
#[test]
fn uploads_reach_far() -> Result<(), Error> {
    in_turn(|ctx| {
        const EDGE: u64 = 1 << 32;
        let far = DeviceBuffer::alloc(ctx, (5 << 30) as usize)?;
        let word = |at: u64| -> Result<u32, Error> {
            let mut word = [0; 4];
            ctx.download(far.device_ptr() + at, &mut word)?;
            Ok(u32::from_ne_bytes(word))
        };
        for bytes in [4, 4096, 64 << 10] {
            let spots = [512, EDGE - bytes as u64, EDGE + 512, EDGE + (1 << 29)];
            // The place cut to 32 bits, then the place itself.
            for at in spots {
                ctx.zero(far.device_ptr() + at % EDGE, bytes)?;
                ctx.zero(far.device_ptr() + at, bytes)?;
            }
            for (i, at) in spots.into_iter().enumerate() {
                let given = (i as u32 + 1).to_ne_bytes().repeat(bytes / 4);
                ctx.upload(far.device_ptr() + at, &given)?;
            }
            ctx.finish()?;
            let last = bytes as u64 - 4;
            for (i, at) in spots.into_iter().enumerate() {
                let got = [word(at)?, word(at + last)?];
                assert_eq!(got, [i as u32 + 1; 2], "{bytes} bytes at {at}");
            }
            assert_eq!(word((1 << 29) + last)?, 0, "{bytes} bytes hit a low place");
        }
        Ok(())
    })
}

/// The host goes on while uploads wait behind running work.
#[test]
fn uploads_never_wait() -> Result<(), Error> {
    in_turn(|ctx| {
        for bytes in [4, 4036, 8192, 36 << 10, 64 << 10, (64 << 10) + 4, 3 << 20] {
            let rig = Rig::new(ctx, bytes)?;
            rig.give(1, bytes)?;
            rig.late(1 << 22)?;
            ctx.finish()?;
            let from = Instant::now();
            rig.late(1 << 22)?;
            rig.give(2, bytes)?;
            rig.late(1 << 10)?;
            let early = from.elapsed();
            ctx.finish()?;
            let late = from.elapsed();
            eprintln!("{bytes} bytes: on after {early:?} of {late:?}");
            let mut all = vec![0; bytes];
            ctx.download(rig.input.device_ptr(), &mut all)?;
            assert_eq!(all, 2u32.to_ne_bytes().repeat(bytes / 4));
            assert_eq!(rig.sum()?, 4, "{bytes} bytes");
            assert!(early < late / 2, "{early:?} of {late:?}");
        }
        Ok(())
    })
}

/// The host passes a mark while later work runs.
#[test]
fn marks_pass_early() -> Result<(), Error> {
    in_turn(|ctx| {
        let rig = Rig::new(ctx, 64)?;
        rig.give(1, 64)?;
        let graph = ctx.capture(|| rig.late(1 << 22))?;
        ctx.replay(&graph)?;
        ctx.finish()?;
        let whole = Instant::now();
        rig.late(1 << 14)?;
        let first = ctx.mark()?;
        ctx.replay(&graph)?;
        let second = ctx.mark()?;
        ctx.reach(first)?;
        let early = whole.elapsed();
        ctx.reach(second)?;
        let late = whole.elapsed();
        assert!(early < late / 4, "{early:?} of {late:?}");
        // The same list again waits for its own mark only.
        ctx.replay(&graph)?;
        ctx.mark()?;
        rig.give(2, 64)?;
        ctx.replay(&graph)?;
        assert_eq!(rig.sum()?, 1 + 1 + 1 + 1 + 2);
        Ok(())
    })
}

/// More marks than words. The host waits, and goes on.
#[test]
fn marks_come_around() -> Result<(), Error> {
    in_turn(|ctx| {
        let rig = Rig::new(ctx, 64)?;
        rig.give(1, 64)?;
        let marked = |_| rig.late(1 << 10).and_then(|()| ctx.mark());
        let marks = (0..200).map(marked).collect::<Result<Vec<_>, _>>()?;
        assert!(marks.is_sorted_by(|a, b| a < b), "{marks:?}");
        // Both a mark long passed and the last one.
        ctx.reach(marks[3])?;
        ctx.reach(marks[199])?;
        assert_eq!(rig.sum()?, 200);
        Ok(())
    })
}

/// `bytes` bytes that are unique to `seed`.
fn words(seed: u32, bytes: usize) -> Vec<u8> {
    let word = |at: u32| (at.wrapping_mul(0x9E37_79B1) ^ seed).to_ne_bytes();
    (0..bytes as u32 / 4).flat_map(word).collect()
}

/// Queued uploads arrive though larger ones replace their ring.
#[test]
fn larger_rings_wait() -> Result<(), Error> {
    in_turn(|ctx| {
        let rig = Rig::new(ctx, 64)?;
        rig.give(1, 64)?;
        let mut given = Vec::new();
        // The first ring has room for the first one only.
        for (seed, mib) in [(1, 1), (2, 5), (3, 3), (4, 40)] {
            let to = DeviceBuffer::alloc(ctx, mib << 20)?;
            let held = words(seed, mib << 20);
            // The card is busy, so copies behind this stay queued.
            rig.late(1 << 22)?;
            let from = Instant::now();
            ctx.upload(to.device_ptr(), &held)?;
            given.push((to, held, from.elapsed()));
        }
        for (to, held, _) in &given {
            let mut seen = vec![0; held.len()];
            ctx.download(to.device_ptr(), &mut seen)?;
            assert!(seen == *held, "{} bytes", held.len());
        }
        let took: Vec<_> = given.iter().map(|(.., took)| *took).collect();
        println!("uploads of 1, 5, 3 and 40 MiB took {took:?}");
        // Only a ring that grows waits for the card.
        assert!(took[0].max(took[2]) < took[1].min(took[3]) / 2, "{took:?}");
        Ok(())
    })
}
