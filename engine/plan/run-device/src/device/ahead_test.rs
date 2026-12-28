use super::Runner;
use super::io_stage::MIN_STAGE_BYTES;
use crate::paged_test::{ar_step, mk_rk, step};
use crate::tiny_test::{
    CountTransport, MockSum, TinyDevice, graphed, held, lock_ctx, make_plan, settings,
};
use tessera_gpukit::device::Device;
use tessera_lower::{Plan, Slot};
use tessera_mem::Tensor;
use tessera_run::{Rank, Run, run_ahead};

/// Numbers in an input that is wide enough to stage.
const LEN: usize = MIN_STAGE_BYTES / 4;

/// Two layers. Each doubles the input's first numbers.
fn layers() -> Plan {
    let [from, early, temp, late] = [0, 1, 2, 3].map(|b| Slot::floats(b, 4));
    let steps = vec![
        ar_step(from, early),
        step(vec![early], temp),
        step(vec![temp], temp),
        ar_step(from, late),
    ];
    let mut plan = make_plan(vec![MIN_STAGE_BYTES, 256, 256, 256], steps);
    for (at, step) in plan.steps.iter_mut().enumerate() {
        step.site = Some(format!("layer.{}.x@n{at}", at / 2));
    }
    (plan.inputs, plan.ranks) = (vec![Slot::floats(0, LEN)], 2);
    plan
}

fn open(ctx: &'static TinyDevice, plan: &Plan) -> Rank<CountTransport> {
    let dev = Runner::<TinyDevice>::new(plan.clone(), &settings(None)).unwrap();
    let mut rank = mk_rk(dev, MockSum::new(ctx, true, false).0);
    rank.launching(graphed(true));
    rank
}

fn order(run: &mut dyn Run, on: bool) {
    run.ahead().unwrap().order(on);
}

/// Feeds `value` as a piece and leaves its last layer running.
fn piece(rank: &mut Rank<CountTransport>, value: f32, turns: bool) {
    order(rank, turns);
    let input = Tensor::f32(vec![LEN], vec![value; LEN]);
    rank.feed(&[input.view()]).unwrap();
    run_ahead(rank, 2).unwrap();
    order(rank, false);
}

/// The first number the last layer wrote so far.
fn last(rank: &Rank<CountTransport>) -> f32 {
    let bytes = held(rank, Slot::floats(3, 4), 0);
    f32::from_le_bytes(bytes[..4].try_into().unwrap())
}

fn waits(ctx: &TinyDevice) -> usize {
    let ends = |e: &&String| e.starts_with("finish") || e.starts_with("work");
    ctx.state().events.iter().filter(ends).count()
}

/// The next piece's input leaves a running piece alone.
#[test]
fn inputs_take_turns() {
    let (_guard, ctx) = lock_ctx();
    let plan = layers();
    for turns in [true, false] {
        ctx.reset();
        let mut rank = open(ctx, &plan);
        // The first launches record their graphs.
        piece(&mut rank, 1.0, turns);
        ctx.finish().unwrap();
        assert_eq!(last(&rank), 2.0);
        ctx.state().defer_replays = true;
        ctx.state().events.clear();
        piece(&mut rank, 3.0, turns);
        assert_eq!(last(&rank), 2.0, "its last layer still runs");
        piece(&mut rank, 5.0, turns);
        assert_eq!(last(&rank), 6.0);
        // Without turns the second input waits for everything.
        assert_eq!(waits(ctx) == 0, turns);
        ctx.finish().unwrap();
        assert_eq!(last(&rank), 10.0);
    }
}

#[test]
fn failed_wait_ends_piece() {
    let (_guard, ctx) = lock_ctx();
    let mut rank = open(ctx, &layers());
    piece(&mut rank, 1.0, true);
    ctx.state().defer_replays = true;
    ctx.state().fail_reach = true;
    assert!(run_ahead(&mut rank, 2).is_err());
    // All work ended behind the error, so this runs on.
    piece(&mut rank, 3.0, true);
    // Once the device is lost, nothing runs on.
    ctx.state().fail_reach = true;
    ctx.state().fail_finish = 2;
    assert!(run_ahead(&mut rank, 2).is_err());
    assert!(rank.submit(0..4).is_err());
}

/// The queue holds its graphs, but nothing holds buffers.
#[test]
fn evicted_graphs_need_no_wait() {
    let (_guard, ctx) = lock_ctx();
    let s = Slot::floats(0, 16);
    let small = [0; 3].map(|_| make_plan(vec![64, 64], vec![step(vec![s], s)]));
    let large = make_plan(vec![256, 256], vec![step(vec![s], s)]);
    for turns in [true, false] {
        ctx.reset();
        let mut run = Runner::<TinyDevice>::new(small[0].clone(), &settings(None)).unwrap();
        run.launching(graphed(true));
        run.graphs.set_budget(1, usize::MAX);
        run.submit(0..1).unwrap();
        ctx.state().events.clear();
        order(&mut run, turns);
        for plan in &small[1..] {
            run.replan(plan).unwrap();
            run.queue(0..1).unwrap();
        }
        let gone = |e: &String| e.starts_with("drop_graph");
        assert!(ctx.state().events.iter().any(gone));
        assert_eq!(waits(ctx) == 0, turns);
        ctx.state().events.clear();
        run.replan(&large).unwrap();
        assert!(waits(ctx) > 0, "old buffers went before their launch ended");
        order(&mut run, false);
    }
}
