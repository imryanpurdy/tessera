//! Recurrent states stored behind running work, on a card.

#![cfg(feature = "intel")]

use std::time::Instant;
use tessera_gpukit::device::{Device, cached_context};
use tessera_gpukit::intel::{Context, Kernel};
use tessera_gpukit::launch::{KernelArgs, launch_1d};
use tessera_gpukit::testing;
use tessera_lower::{KeptInfo, Knobs, Plan, Slot};
use tessera_run::Run;
use tessera_run_device::testing::{device, host};

/// Spins, then numbers a tensor's words from `value` on.
const FILL: &str = "
kernel void fill(global uint *words, uint turns, uint value) {
    uint x = value | 1u;
    for (uint i = 0u; i < turns; i++) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
    }
    uint at = (uint)get_global_id(0);
    words[at] = value + at + (x == 0u ? 1u : 0u);
}
";
/// Two tensors in each of 32 layers.
const TENSORS: u32 = 64;
/// Words of a tensor per slot, 6.25 MiB in all.
const WIDTH: u32 = 25_600;
const BYTES: usize = 4 * WIDTH as usize;
/// Between the first words of two tensors.
const APART: u32 = 1 << 24;

/// A runner that holds two slots, and its device.
struct Rig {
    ctx: &'static Context,
    run: Box<dyn Run>,
    fill: Kernel,
    at: Vec<u64>,
}

impl Rig {
    fn new(mib: usize) -> Self {
        let mut plan = Plan {
            id: Plan::fresh(),
            zones: vec![0; TENSORS as usize],
            buffers: vec![2 * BYTES; TENSORS as usize],
            ..Plan::default()
        };
        let info = KeptInfo {
            slots: 2,
            context: 1,
            width: WIDTH,
            page_rows: 0,
            interleaved: false,
            sparse: false,
            replicated: false,
        };
        let slots = (0..TENSORS).map(|i| Slot::floats(i, 2 * WIDTH as usize));
        plan.kept = slots.enumerate().map(|(i, s)| (i as u32, s)).collect();
        plan.kept_info = vec![info; TENSORS as usize];
        let kept: Vec<Slot> = plan.kept.iter().map(|k| k.1).collect();
        let mut run = device::<Context>(plan, &host()).unwrap();
        let mut knobs = Knobs::default();
        let room = format!("state_snaps:pinned_mib={mib}");
        knobs.parse(&room).unwrap();
        run.knobs(&knobs, "0xe223");
        let at = kept.iter().map(|s| run.address(*s).unwrap()).collect();
        let ctx = cached_context::<Context>().unwrap();
        let fill = ctx.compile(FILL, "fill").unwrap();
        Self { ctx, run, fill, at }
    }

    /// Queues new words for slot 0, the first after `turns`.
    fn write(&self, turns: u32, value: u32) {
        for (i, at) in self.at.iter().enumerate() {
            let turns = if i == 0 { turns } else { 0 };
            let mut args = KernelArgs::new();
            args.device_ptr(*at).u32(turns);
            args.u32(value + i as u32 * APART);
            launch_1d(self.ctx, &self.fill, WIDTH as usize, &mut args).unwrap();
        }
    }

    fn save(&mut self, snap: u32) {
        assert!(self.run.copy_state(0, snap, true).unwrap());
    }

    /// Whether `slot` holds the words that `write` gave slot 0.
    fn holds(&self, slot: usize, value: u32) -> bool {
        self.at.iter().enumerate().all(|(i, at)| {
            let mut words = vec![0; BYTES];
            let from = at + (slot * BYTES) as u64;
            self.ctx.download(from, &mut words).unwrap();
            words == numbered(value + i as u32 * APART)
        })
    }
}

fn numbered(from: u32) -> Vec<u8> {
    let words = (0..WIDTH).map(|k| from + k);
    words.flat_map(u32::to_ne_bytes).collect()
}

/// Queued and read snapshots, given away and taken again.
fn stores(mib: usize) {
    let mut rig = Rig::new(mib);
    rig.write(1 << 22, 0);
    let whole = Instant::now();
    rig.ctx.finish().unwrap();
    let spun = whole.elapsed();
    // Memory is pinned once, by the first two.
    rig.save(4);
    rig.save(5);
    rig.ctx.finish().unwrap();
    let from = Instant::now();
    rig.write(1 << 22, 100_000);
    rig.save(4);
    rig.write(0, 200_000);
    rig.save(5);
    rig.write(0, 300_000);
    assert!(rig.run.restore_state(1, 0, 4).unwrap());
    rig.run.clear_state_snaps(0, &[]);
    rig.write(0, 400_000);
    rig.save(4);
    rig.write(0, 500_000);
    let queued = from.elapsed();
    println!("room {mib} MiB: spun {spun:?}, all queued after {queued:?}");
    assert_eq!(queued < spun / 2, mib > 0);
    assert!(rig.holds(1, 100_000) && rig.holds(0, 500_000));
    let mut bytes = vec![0; TENSORS as usize * BYTES];
    assert!(rig.run.download_state(0, Some(4), &mut bytes).unwrap());
    for (i, words) in bytes.chunks(BYTES).enumerate() {
        assert!(words == numbered(400_000 + i as u32 * APART), "tensor {i}");
    }
    assert!(rig.run.restore_state(0, 0, 4).unwrap() && rig.holds(0, 400_000));
}

/// Prints what one snapshot costs the host and the card.
fn times(mib: usize) {
    let mut rig = Rig::new(mib);
    let first = Instant::now();
    rig.save(4);
    let first = first.elapsed();
    rig.ctx.finish().unwrap();
    let from = Instant::now();
    (0..50).for_each(|_| rig.save(4));
    let host = from.elapsed() / 50;
    rig.ctx.finish().unwrap();
    let all = from.elapsed() / 50;
    println!("room {mib} MiB: first {first:?}, then {host:?} of the host and {all:?} in all");
}

/// Copies keep their turns, and bytes, beside running work.
#[test]
fn states_store_on_card() {
    if !testing::intel_requested() {
        return println!("skipped without a card");
    }
    testing::require_gpu();
    [64, 0].into_iter().for_each(stores);
    [64, 0].into_iter().for_each(times);
}
