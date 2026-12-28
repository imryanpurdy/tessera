use super::Runner;
use super::io_stage::MIN_STAGE_BYTES;
use crate::paged_test::step;
use crate::tiny_test::{TinyDevice, lock_ctx, make_plan, settings};
use tessera_gpukit::device::Device;
use tessera_lower::{Knobs, Slot};
use tessera_mem::Tensor;
use tessera_run::Run;

/// Numbers in an input that is wide enough to stage.
const LEN: usize = MIN_STAGE_BYTES / 4;

fn open(lend: bool) -> (Runner<TinyDevice>, Slot) {
    let slot = Slot::floats(0, LEN);
    let mut plan = make_plan(vec![MIN_STAGE_BYTES, 256], vec![step(vec![slot], slot)]);
    plan.inputs = vec![slot];
    let mut run = Runner::<TinyDevice>::new(plan, &settings(None)).unwrap();
    let mut knobs = Knobs::default();
    let knob = format!("stage:lend={}", u8::from(lend));
    knobs.parse(&knob).unwrap();
    run.knobs(&knobs, "0xe223");
    (run, slot)
}

fn fill(lent: &mut Tensor, value: f32) {
    lent.view_mut().as_f32_mut().unwrap().fill(value);
}

fn first(run: &Runner<TinyDevice>, slot: Slot) -> f32 {
    let mut bytes = [0; 4];
    run.held()
        .download(slot, 4 * (LEN - 1), &mut bytes)
        .unwrap();
    f32::from_le_bytes(bytes)
}

/// A loan is sent in place. Its block comes back.
#[test]
fn loans_skip_stage() {
    let (_guard, ctx) = lock_ctx();
    let (mut run, slot) = open(true);
    let pins = ctx.state().pins;
    for value in [1.0, 2.0, 3.0] {
        let mut lent = run.lend(&[LEN / 4, 4]).unwrap();
        fill(&mut lent, value);
        run.write(slot, lent.view()).unwrap();
        assert_eq!(first(&run, slot), value);
    }
    // One block for all three, and no stage.
    assert_eq!(ctx.state().pins, pins + 1);
    assert!(!run.io_stage.borrow().has_pin());
    let plain = Tensor::f32(vec![LEN], vec![4.0; LEN]);
    run.write(slot, plain.view()).unwrap();
    assert!(run.io_stage.borrow().has_pin());
    drop(run);
    assert_eq!(ctx.state().pinned.len(), 0);
}

/// A queued write keeps its rows for good.
#[test]
fn loans_take_turns() {
    let (_guard, ctx) = lock_ctx();
    let (mut run, slot) = open(true);
    ctx.order_uploads(true);
    ctx.state().defer_replays = true;
    for value in [5.0, 6.0] {
        let mut lent = run.lend(&[LEN]).unwrap();
        fill(&mut lent, value);
        run.write(slot, lent.view()).unwrap();
    }
    fill(&mut run.lend(&[LEN]).unwrap(), 7.0);
    ctx.order_uploads(false);
    ctx.finish().unwrap();
    assert_eq!(first(&run, slot), 6.0);
}

/// Small inputs and runners without the knob get nothing.
#[test]
fn loans_need_knob() {
    let (_guard, _) = lock_ctx();
    assert!(open(false).0.lend(&[LEN]).is_none());
    let mut run = open(true).0;
    assert!(run.lend(&[LEN - 1]).is_none());
    // Two loans at once have a block each.
    let [mut a, mut b] = [0; 2].map(|_| run.lend(&[LEN]).unwrap());
    fill(&mut a, 1.0);
    fill(&mut b, 2.0);
    assert_eq!((a.floats().unwrap()[0], b.floats().unwrap()[0]), (1.0, 2.0));
}
