use super::Runner;
use crate::graphs_test::stateful_plan;
use crate::tiny_test::{TinyDevice, lock_ctx, settings};
use tessera_gpukit::device::Device;
use tessera_lower::{Knobs, Slot};
use tessera_run::Run;

/// Floats of one slot's state, 1 MiB.
const WIDTH: u32 = 1 << 18;
const BYTES: usize = 4 * WIDTH as usize;

/// A runner whose card falls behind, and its states.
struct Late {
    ctx: &'static TinyDevice,
    run: Runner<TinyDevice>,
    slot: Slot,
}

impl Late {
    fn new(ctx: &'static TinyDevice, mib: usize) -> Self {
        let plan = stateful_plan(WIDTH);
        let slot = plan.kept[0].1;
        let mut run = Runner::<TinyDevice>::new(plan, &settings(None)).unwrap();
        let mut knobs = Knobs::default();
        let room = format!("state_snaps:pinned_mib={mib}");
        knobs.parse(&room).unwrap();
        run.knobs(&knobs, "0xe223");
        ctx.order_uploads(true);
        ctx.state().defer_replays = true;
        Self { ctx, run, slot }
    }

    /// Queues `value` as slot 0's state, then a snapshot.
    fn save(&mut self, snap: u32, value: u8) {
        let at = self.run.address(self.slot).unwrap();
        self.ctx.upload(at, &vec![value; BYTES]).unwrap();
        assert!(self.run.copy_state(0, snap, true).unwrap());
    }

    /// Every byte of `slot`'s state, once all work ended.
    fn state(&self, slot: usize) -> u8 {
        self.ctx.finish().unwrap();
        let mut bytes = vec![0; BYTES];
        let held = self.run.held();
        held.download(self.slot, slot * BYTES, &mut bytes).unwrap();
        assert!(bytes.iter().all(|b| *b == bytes[0]));
        bytes[0]
    }

    fn back(&mut self, snap: u32) -> u8 {
        assert!(self.run.restore_state(0, 0, snap).unwrap());
        self.state(0)
    }

    /// Waits and reads so far, and pinned blocks.
    fn counts(&self) -> [usize; 3] {
        let s = self.ctx.state();
        let waits = s.events.iter().filter(|e| e.starts_with("finish"));
        [waits.count(), s.downloads, s.pinned.len()]
    }
}

impl Drop for Late {
    fn drop(&mut self) {
        self.ctx.order_uploads(false);
    }
}

/// The chip decides, also before any knob is set.
#[test]
fn chips_choose_room() {
    let (_guard, ctx) = lock_ctx();
    let room = |chip| {
        ctx.reset();
        ctx.state().chip = chip;
        let run = Runner::<TinyDevice>::new(stateful_plan(WIDTH), &settings(None)).unwrap();
        (run.snaps.pinned >> 20, run.snaps.batch_d2d)
    };
    let all = ["0xe223", "0xe20b", "sm_90"].map(room);
    assert_eq!(all, [(2048, true), (0, false), (0, false)]);
}

/// Queued copies store what blocking reads store.
#[test]
fn stores_need_no_wait() {
    let (_guard, ctx) = lock_ctx();
    for (mib, reads, pinned) in [(8, 0, 3), (0, 4, 0)] {
        ctx.reset();
        let mut late = Late::new(ctx, mib);
        let [waits, before, _] = late.counts();
        for (snap, value) in [(4, 40), (5, 50), (6, 60), (5, 51)] {
            late.save(snap, value);
        }
        assert_eq!(late.counts(), [waits, before + reads, pinned]);
        let mut bytes = vec![0; BYTES];
        assert!(late.run.download_state(0, Some(5), &mut bytes).unwrap());
        assert_eq!(bytes, [51; BYTES]);
        assert_eq!([4, 5, 6].map(|snap| late.back(snap)), [40, 51, 60]);
    }
}

/// A slot goes to another prompt while its copies wait.
#[test]
fn dropped_states_keep_turns() {
    let (_guard, ctx) = lock_ctx();
    let mut late = Late::new(ctx, 2);
    late.save(4, 1);
    late.save(5, 2);
    let before = late.counts();
    // One is still read, then both are dropped.
    assert!(late.run.restore_state(1, 0, 4).unwrap());
    late.run.clear_state_snaps(0, &[]);
    assert!(!late.run.has_state_snap(0, 0, 4));
    // The next two take the same memory, without a wait.
    late.save(4, 7);
    late.save(6, 8);
    assert_eq!(late.counts(), before);
    assert_eq!(late.state(1), 1, "the read came too late");
    assert_eq!([4, 6].map(|snap| late.back(snap)), [7, 8]);
}

/// States past the room take plain bytes.
#[test]
fn full_room_reads_states() {
    let (_guard, ctx) = lock_ctx();
    let mut late = Late::new(ctx, 2);
    let [waits, reads, _] = late.counts();
    (4..8).for_each(|snap| late.save(snap, snap as u8));
    assert_eq!(late.counts(), [waits, reads + 2, 2]);
    // Dropped ones make room for the next.
    late.run.clear_state_snaps(0, &[5, 7]);
    late.save(8, 20);
    assert_eq!(late.counts(), [waits, reads + 2, 2]);
    assert_eq!([5, 7, 8].map(|snap| late.back(snap)), [5, 7, 20]);
    // Less room later leaves what is stored alone.
    let mut none = Knobs::default();
    none.parse("state_snaps:pinned_mib=0").unwrap();
    late.run.knobs(&none, "0xe223");
    assert_eq!(late.back(8), 20);
    drop(late);
    assert_eq!(ctx.state().pinned.len(), 0);
}
