//! Verifies canonical crossing-op ordering and defensive rank guards.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use tessera_graph::NodeId;
use tessera_interp::Tensor;
use tessera_lower::kernels::{AllGather, AllReduce, AllToAll, GatherRows, Map, ReduceScatter};
use tessera_lower::{
    Home, Kernel, KernelRef, Op, Plan, Selected, Slot, Val, Value, assign, schedule, schedule_waves,
};
use tessera_mem::DType;
use tessera_run::testing::{
    Pair, Scripted, all_reduce, disordered, host, op as base_op, pair, value,
};
use tessera_run::{
    Base, Drawn, Error as RunError, Loopback, Rank, RankRun, Run, SampleRow, Sum, VerifyRow,
};
use tessera_steps::{join_sums, keep_own};

/// `ops` in order on rank `rank`, writing the last value.
fn ranked(rank: u32, ranks: u32, inputs: u32, values: Vec<Value>, ops: Vec<Op>) -> Plan {
    let last = values.len() - 1;
    let outputs = vec![(Val(last as u32), vec![values[last].len])];
    let order: Vec<usize> = (0..ops.len()).collect();
    let s = Selected {
        values,
        ops,
        inputs: (0..inputs).map(Val).collect(),
        outputs,
        ranks,
        rank,
        ..Selected::default()
    };
    assign(&s, &order)
}

/// One `cross` op of `kernel` reading input `read_in`.
fn single_cross(
    rank: u32,
    ranks: u32,
    in_lens: &[usize],
    read_in: u32,
    out_len: usize,
    kernel: KernelRef,
    cover: u32,
) -> Plan {
    let mut values: Vec<Value> = Vec::new();
    for (i, &n) in in_lens.iter().enumerate() {
        values.push(value(n, Home::Input(i as u32)));
    }
    let out = push(&mut values, out_len, Home::Temp);
    let cross = Op {
        rule: "cross",
        ..op(kernel, vec![Val(read_in)], out, cover)
    };
    ranked(rank, ranks, in_lens.len() as u32, values, vec![cross])
}

fn map() -> KernelRef {
    KernelRef::new(Map::plain(Vec::new()))
}

/// An op of `kernel` covering node `cover`.
fn op(kernel: KernelRef, reads: Vec<Val>, write: Val, cover: u32) -> Op {
    Op {
        covers: vec![NodeId(cover)],
        ..base_op(kernel, reads, write)
    }
}

/// Pushes a value of `len` floats. Returns its id.
fn push(vals: &mut Vec<Value>, len: usize, home: Home) -> Val {
    vals.push(value(len, home));
    Val(vals.len() as u32 - 1)
}

/// Input `Val(0)` of `input` floats, then temps of `temps` floats.
fn fed(input: usize, temps: &[usize]) -> Vec<Value> {
    let mut vals = vec![value(input, Home::Input(0))];
    vals.extend(temps.iter().map(|&n| value(n, Home::Temp)));
    vals
}

/// An F32 all-gather of `len` floats over `rows` rows.
fn ag(len: usize, rows: usize) -> KernelRef {
    let widths = Vec::new();
    KernelRef::new(AllGather {
        len,
        rows,
        wire: DType::F32,
        bf16: false,
        widths,
    })
}

/// An F32 reduce-scatter from `start` of `total` floats.
fn rs(start: usize, total: usize) -> KernelRef {
    let wire = DType::F32;
    KernelRef::new(ReduceScatter {
        start,
        total,
        wire,
        bf16: false,
    })
}

/// Output 0 of `plans` over a loopback, fed f32 `inputs`.
fn looped(plans: [Plan; 2], inputs: &[&[f32]]) -> Result<Vec<f32>, RunError> {
    let mut lb = Loopback::open(&plans, &host()).unwrap();
    let fed: Vec<Tensor> = (inputs.iter())
        .map(|v| Tensor::f32(vec![v.len()], v.to_vec()))
        .collect();
    let views: Vec<_> = fed.iter().map(Tensor::view).collect();
    Ok(lb.run(&views)?[0].floats().unwrap().to_vec())
}

fn parallel_branches(a_len: usize, b_len: usize) -> Selected {
    let ar = || all_reduce(64);
    // Two independent branches ending in crossing ops.
    let values = fed(64, &[a_len, 64, 64, b_len, 64, 64, 64]);
    let ops = vec![
        op(map(), vec![Val(0)], Val(1), 18),
        op(map(), vec![Val(1)], Val(2), 19),
        op(ar(), vec![Val(2)], Val(3), 20),
        op(map(), vec![Val(0)], Val(4), 8),
        op(map(), vec![Val(4)], Val(5), 9),
        op(ar(), vec![Val(5)], Val(6), 10),
        op(map(), vec![Val(3), Val(6)], Val(7), 21),
    ];
    Selected {
        values,
        ops,
        inputs: vec![Val(0)],
        outputs: vec![(Val(7), vec![64])],
        ranks: 6,
        ..Selected::default()
    }
}

#[test]
fn schedule_ignores_ragged() {
    // Flip branch sizes between ranks.
    let r0 = parallel_branches(128, 256);
    let r1 = parallel_branches(256, 128);
    let covers = |s: &Selected, ord: &[usize]| -> Vec<Vec<NodeId>> {
        ord.iter()
            .filter(|&&i| s.ops[i].kernel.crosses())
            .map(|&i| s.ops[i].covers.clone())
            .collect()
    };
    for (o0, o1) in [
        (schedule(&r0), schedule(&r1)),
        (schedule_waves(&r0), schedule_waves(&r1)),
    ] {
        let want = vec![vec![NodeId(10)], vec![NodeId(20)]];
        assert_eq!(covers(&r0, &o0), want);
        assert_eq!(covers(&r1, &o1), want);
    }
}

#[test]
fn loopback_checks_covers() {
    let make_plan = |rank, first, second| {
        let op = |reads, write, cover| Op {
            rule: "all_reduce",
            ..op(all_reduce(8), reads, write, cover)
        };
        let ops = vec![
            op(vec![Val(0)], Val(1), first),
            op(vec![Val(1)], Val(2), second),
        ];
        ranked(rank, 2, 1, fed(8, &[8, 8]), ops)
    };
    let plans = [make_plan(0, 10, 20), make_plan(1, 20, 10)];
    assert!(disordered(looped(plans, &[&[1.0; 8]])));
}

#[test]
fn rank_checks_len() {
    let plan = single_cross(0, 2, &[8], 0, 8, all_reduce(8), 1);
    let peer = Scripted {
        packets: vec![Vec::new(), vec![0u8; 64]],
    };
    let mut rank = Rank::open(plan, &host(), peer).unwrap();
    let input = Tensor::f32(vec![8], vec![1.0; 8]);
    assert!(disordered(rank.run(&[input.view()])));
}

#[test]
fn gather_checks_elem() {
    // Reject packets that split F32 elements across rows.
    let bad = Scripted {
        packets: vec![Vec::new(), vec![0u8; 4], vec![0u8; 12]],
    };
    let plan = || single_cross(0, 3, &[4], 0, 8, ag(8, 2), 3);
    let mut r_bad = Rank::open(plan(), &host(), bad).unwrap();
    let in4 = Tensor::f32(vec![4], vec![1.0, 2.0, 3.0, 4.0]);
    assert!(disordered(r_bad.run(&[in4.view()])));

    // Allow ragged whole-element packets per rank.
    let f_bytes = |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let good = Scripted {
        packets: vec![Vec::new(), f_bytes(&[5.0, 6.0]), f_bytes(&[7.0, 8.0])],
    };
    let mut r_ok = Rank::open(plan(), &host(), good).unwrap();
    let out = r_ok.run(&[in4.view()]).unwrap();
    assert_eq!(
        out[0].floats().unwrap(),
        &[1.0, 2.0, 5.0, 7.0, 3.0, 4.0, 6.0, 8.0]
    );

    // Reject odd-element counts per row in Loopback AllGather.
    let p = |rank| single_cross(rank, 2, &[3, 5], rank, 8, ag(8, 2), 4);
    assert!(disordered(looped([p(0), p(1)], &[&[1.0; 3], &[2.0; 5]])));
}

#[test]
fn allgather_checks_rows() {
    // Reject mismatched row counts across Loopback ranks.
    let p = |rank, rows| single_cross(rank, 2, &[4], 0, 8, ag(8, rows), 7);
    assert!(disordered(looped(
        [p(0, 2), p(1, 4)],
        &[&[1.0, 2.0, 3.0, 4.0]]
    )));

    // Allow unequal whole-element widths with matching rows.
    let q = |rank| single_cross(rank, 2, &[6, 2], rank, 8, ag(8, 2), 8);
    let out = looped(
        [q(0), q(1)],
        &[&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[7.0, 8.0]],
    );
    assert_eq!(out.unwrap(), [1.0, 2.0, 3.0, 7.0, 4.0, 5.0, 6.0, 8.0]);
}

#[test]
fn scatter_checks_bounds() {
    let rs = |start| rs(start, 4);
    // Reject out-of-range ReduceScatter slice instead of panicking.
    let p0 = single_cross(0, 2, &[4], 0, 3, rs(0), 9);
    let p1 = single_cross(1, 2, &[4], 0, 2, rs(3), 9);
    let input: &[f32] = &[1.0, 2.0, 3.0, 4.0];
    assert!(disordered(looped([p0, p1], &[input])));

    // Allow unequal valid ReduceScatter slices across ranks.
    let gather_rows = |start| {
        let wire = DType::F32;
        KernelRef::new(GatherRows {
            start,
            len: 4,
            wire,
            bf16: false,
        })
    };
    let scatter_gather = |rank, start, len| {
        let cross = |kernel, read, write, cover| Op {
            rule: "cross",
            ..op(kernel, vec![Val(read)], Val(write), cover)
        };
        let ops = vec![
            cross(rs(start), 0, 1, 9),
            cross(gather_rows(start), 1, 2, 10),
        ];
        ranked(rank, 2, 1, fed(4, &[len, 4]), ops)
    };
    let q = [scatter_gather(0, 0, 3), scatter_gather(1, 3, 1)];
    assert_eq!(looped(q, &[input]).unwrap(), [2.0, 4.0, 6.0, 8.0]);
}

/// Two ranks' own rows of `len` floats each.
fn own_rows(len: usize, rows: usize) -> KernelRef {
    let (wire, bf16) = (DType::F32, false);
    KernelRef::new(AllToAll {
        len,
        rows,
        wire,
        bf16,
    })
}

/// Each rank gets the rows it cuts from the whole.
#[test]
fn own_rows_cross_alone() {
    let floats = |from: u8| -> Vec<f32> { (from..from + 8).map(f32::from).collect() };
    let (a, b) = (floats(0), floats(10));
    let whole = [0, 1].map(|rank| single_cross(rank, 2, &[8, 8], rank, 16, ag(16, 4), 5));
    let whole = looped(whole, &[&a, &b]).unwrap();
    let kept = [0, 1].map(|rank| {
        let mut values: Vec<Value> = (0..2).map(|i| value(8, Home::Input(i))).collect();
        let (own, all) = (
            push(&mut values, 8, Home::Temp),
            push(&mut values, 16, Home::Temp),
        );
        let back = KernelRef::new(GatherRows {
            start: 8 * rank as usize,
            len: 16,
            wire: DType::F32,
            bf16: false,
        });
        let ops = vec![
            op(own_rows(8, 2), vec![Val(rank)], own, 5),
            op(back, vec![own], all, 6),
        ];
        ranked(rank, 2, 2, values, ops)
    });
    assert_eq!(looped(kept, &[&a, &b]).unwrap(), whole);
    // Over a transport the host cuts the same rows.
    let peer = Scripted {
        packets: vec![Vec::new(), b.iter().flat_map(|x| x.to_le_bytes()).collect()],
    };
    let plan = single_cross(0, 2, &[8], 0, 8, own_rows(8, 2), 5);
    let mut rank = Rank::open(plan, &host(), peer).unwrap();
    let got = rank.run(&[Tensor::f32(vec![8], a).view()]).unwrap();
    assert_eq!(got[0].floats().unwrap(), &whole[..8]);
}

/// A gather goes only if one cut alone reads it.
#[test]
fn cut_gathers_pair() {
    let gather = |outputs: &[u32], readers: &[u32]| {
        let mut values = fed(FLOATS, &[FLOATS, 2 * FLOATS]);
        let mut ops = vec![
            op(map(), vec![Val(0)], Val(1), 1),
            op(ag(2 * FLOATS, 4), vec![Val(1)], Val(2), 2),
        ];
        for &cover in readers {
            let cut = push(&mut values, FLOATS, Home::Temp);
            ops.push(Op {
                counters: 3,
                ..op(map(), vec![Val(2)], cut, cover)
            });
        }
        let outputs = outputs.iter().map(|&v| (Val(v), vec![FLOATS])).collect();
        let s = Selected {
            values,
            ops,
            inputs: vec![Val(0)],
            outputs,
            ranks: 2,
            ..Selected::default()
        };
        keep_own(&s, |gather, cut| {
            assert!(gather.kernel.crosses() && !cut.kernel.crosses());
            (cut.covers != [NodeId(9)]).then(|| own_rows(FLOATS, 2))
        })
    };
    let paired = gather(&[3], &[3]).unwrap();
    assert_eq!(paired.ops.len(), 2);
    let Op {
        kernel,
        reads,
        write,
        covers,
        counters,
        ..
    } = &paired.ops[1];
    assert_eq!(
        (kernel.name(), &reads[..], *write),
        (AllToAll::NAME, &[Val(1)][..], Val(3))
    );
    assert_eq!((&covers[..], *counters), (&[NodeId(2), NodeId(3)][..], 3));
    // Two readers, an output, an unfit cut.
    for (outputs, readers) in [(&[3, 4][..], &[3, 4][..]), (&[2, 3], &[3]), (&[3], &[9])] {
        assert!(gather(outputs, readers).is_none());
    }
}

type Log = Arc<Mutex<Vec<(bool, bool)>>>;
struct FailRun(Box<dyn Run>, [bool; 4], Option<usize>, Option<Log>);

macro_rules! fwd_fail {
    (mut $f:ident($($a:ident: $t:ty),*) -> $r:ty) => {
        fn $f(&mut self, $($a: $t),*) -> $r { self.0.$f($($a),*) }
    };
    (ref $f:ident($($a:ident: $t:ty),*) -> $r:ty) => {
        fn $f(&self, $($a: $t),*) -> $r { self.0.$f($($a),*) }
    };
    (ret $f:ident($($a:ident: $t:ty),*) -> $r:ty = |$s:ident| $e:expr) => {
        fn $f(&mut self, $($a: $t),*) -> $r { let $s = self; $e }
    };
    (ref_ret $f:ident($($a:ident: $t:ty),*) -> $r:ty = |$s:ident| $e:expr) => {
        fn $f(&self, $($a: $t),*) -> $r { let $s = self; $e }
    };
}

impl Run for FailRun {
    fwd_fail!(ref base() -> &Base);
    fwd_fail!(mut base_mut() -> &mut Base);
    fwd_fail!(ref validate_plan(p: &Plan) -> Result<(), RunError>);
    fwd_fail!(mut replan(p: &Plan) -> Result<(), RunError>);
    fwd_fail!(mut repeat(s: usize, t: usize) -> Result<f64, RunError>);
    fwd_fail!(ref device() -> String);
    fwd_fail!(ref platform() -> tessera_gpukit::Platform);
    fwd_fail!(ref precision() -> tessera_lower::Precision);
    fn submit(&mut self, s: std::ops::Range<usize>) -> Result<(), RunError> {
        if self.1[0] {
            return Err(RunError::NoGrids);
        }
        self.0.submit(s)
    }
    fn read(&self, s: Slot) -> Result<Tensor, RunError> {
        if self.1[1] {
            return Err(RunError::NoGrids);
        }
        self.0.read(s)
    }
    fwd_fail!(ref_ret address(s: Slot) -> Option<u64> = |me| me.1[3].then(|| 0x1000 + u64::from(s.buffer) * 256));
    fwd_fail!(ref_ret can_sample_rows() -> bool = |_me| true);
    fwd_fail!(ret sample_rows(_s: Slot, _v: usize, r: &[SampleRow]) -> Opt<u32> = |_me| Ok(Some(vec![42; r.len()])));
    fwd_fail!(ret sample_rows_into(_s: Slot, _v: usize, _r: &[SampleRow], _d: u64, _p: (usize, usize)) -> Result<bool, RunError> = |_me| Ok(true));
    fwd_fail!(ret verify_rows(_s: Slot, _v: usize, r: &[VerifyRow]) -> Opt<Drawn> = |_me| Ok(Some(vec![Drawn::new(9, 1000, 250); r.len()])));
    fn settle_forward(&mut self, m: bool, r: bool, g: Option<&mut Grid>) -> Result<(), RunError> {
        if let Some(log) = &self.3 {
            if m && let Some(g) = g {
                g.pause()?;
            }
            log.lock().unwrap().push((m, r));
        }
        Ok(())
    }
}
type Grid = dyn Sum + 'static;
type StepRes = Result<Option<usize>, RunError>;
type Rng = Range<usize>;
type Opt<T> = Result<Option<Vec<T>>, RunError>;

impl RankRun for FailRun {
    fwd_fail!(ref_ret can_graph(_r: Rng) -> bool = |me| me.1[2]);
    fwd_fail!(ref_ret has_pager() -> bool = |me| me.3.is_some());
    fwd_fail!(ret refresh_with(_g: Option<&mut Grid>) -> Result<(), RunError> = |_me| Ok(()));
    fwd_fail!(ret replan_with(p: &Plan, _g: Option<&mut Grid>) -> Result<(), RunError> = |me| me.0.replan(p));
    fn run_with(&mut self, s: Rng, w: bool, c: bool, g: &mut Grid) -> StepRes {
        self.run_span_with(s, (w, w), c, Some(g))
    }
    fn run_span_with(&mut self, s: Rng, _: (bool, bool), _: bool, _: Option<&mut Grid>) -> StepRes {
        if self.1[0] {
            return Err(RunError::NoGrids);
        }
        self.2
            .take()
            .map_or_else(|| self.0.submit(s).map(|()| None), |at| Ok(Some(at)))
    }
    fn finish_device(&self) -> Result<(), RunError> {
        Ok(())
    }
    fn retain(&mut self) {}
}

struct DeclineGrid(bool, Option<(Arc<AtomicUsize>, Arc<AtomicBool>)>);
impl Sum for DeclineGrid {
    fn sum(&mut self, _: u64, _: u64, _: usize, _: DType) -> Result<(), RunError> {
        Ok(())
    }
    fn gather(&mut self, _: u64, _: u64, _: usize, _: usize, _: usize) -> Result<bool, RunError> {
        Ok(false)
    }
    fn capturable(&self) -> bool {
        self.0
    }
    fn pause(&mut self) -> Result<(), RunError> {
        if let Some((n, f)) = &self.1 {
            n.fetch_add(1, Relaxed);
            return (!f.load(Relaxed)).then_some(()).ok_or(RunError::NoGrids);
        }
        Ok(())
    }
    fn check(&mut self) -> Result<(), RunError> {
        if self.0 { self.pause() } else { Ok(()) }
    }
}

/// Counts the wires a rank asks its grid about.
struct Asked(Arc<AtomicUsize>);
impl Sum for Asked {
    fn sum(&mut self, _: u64, _: u64, _: usize, _: DType) -> Result<(), RunError> {
        Ok(())
    }
    fn carries(&self, _: DType) -> bool {
        self.0.fetch_add(1, Relaxed);
        true
    }
}

fn two_step_cross(rank: u32, in_n: usize, out_n: usize, cross: KernelRef) -> Plan {
    let mk = |k, r, w, c| Op {
        rule: "t",
        ..op(k, vec![Val(r)], Val(w), c)
    };
    let ops = vec![mk(map(), 0, 1, 1), mk(cross, 1, 2, 2)];
    ranked(rank, 2, 1, fed(in_n, &[in_n, out_n]), ops)
}

fn fail_rank(p: Plan, l: Pair, flags: [bool; 4], split_at: Option<usize>) -> Rank<Pair> {
    let run = tessera_run::open(p, &host()).unwrap();
    let fail = FailRun(run, flags, split_at, None);
    let r = Rank::with_runner(Box::new(fail), l).unwrap();
    let g = flags[3].then(|| Box::new(DeclineGrid(flags[2], None)) as Box<Grid>);
    r.with_grid(g).unwrap()
}

fn check_abort(steps: usize, r: &mut Rank<Pair>, want_order: bool) {
    let ran = r.submit(0..steps);
    if want_order {
        assert!(matches!(r.agree_prep(ran), Err(RunError::RankOrder)));
    } else {
        assert!(matches!(ran, Err(RunError::NoGrids)));
        assert!(matches!(r.agree_prep(ran), Err(RunError::NoGrids)));
    }
    r.agree_prep(Ok(())).unwrap();
}

#[test]
fn tp_precross_abort() {
    for prof in [false, true] {
        for fail in [true, false] {
            let (l0, l1, _) = pair();
            let (p0, p1) = (
                two_step_cross(0, 8, 8, all_reduce(8)),
                two_step_cross(1, 8, 8, all_reduce(8)),
            );
            let h = std::thread::spawn(move || {
                let mut r1 = Rank::open(p1, &host(), l1).unwrap();
                r1.profiling(prof);
                let v = Tensor::f32(vec![8], vec![1.0; 8]);
                r1.feed(&[v.view()]).unwrap();
                check_abort(r1.plan().steps.len(), &mut r1, true);
            });
            let mut r0 = fail_rank(p0, l0, [fail, !fail, false, false], None);
            r0.profiling(prof);
            let v = Tensor::f32(vec![8], vec![1.0; 8]);
            r0.feed(&[v.view()]).unwrap();
            check_abort(r0.plan().steps.len(), &mut r0, false);
            h.join().unwrap();
        }
    }
}

#[test]
fn tp_grid_abort() {
    for g in [false, true] {
        let (l0, l1, _) = pair();
        let (p0, p1) = (
            two_step_cross(0, 4, 8, ag(8, 1)),
            two_step_cross(1, 4, 8, ag(8, 1)),
        );
        let h = std::thread::spawn(move || {
            let mut r1 = fail_rank(p1, l1, [false, false, g, true], g.then_some(1));
            let v = Tensor::f32(vec![4], vec![2.0; 4]);
            r1.feed(&[v.view()]).unwrap();
            check_abort(2, &mut r1, true);
        });
        let mut r0 = fail_rank(p0, l0, [true, false, g, true], None);
        check_abort(2, &mut r0, false);
        h.join().unwrap();
    }
}

#[test]
fn wires_checked_once() {
    let plan = |id| Plan {
        id,
        ..two_step_cross(0, 8, 8, all_reduce(8))
    };
    let run = tessera_run::open(plan(1), &host()).unwrap();
    let run = FailRun(run, [false; 4], None, None);
    let rank = Rank::with_runner(Box::new(run), Scripted::quiet(2)).unwrap();
    let asked = Arc::new(AtomicUsize::new(0));
    let grid = Box::new(Asked(Arc::clone(&asked)));
    let mut rank = rank.with_grid(Some(grid)).unwrap();
    // Opening the grid asks once, plans without an id always.
    for (id, want) in [(1, 2), (2, 3), (1, 3), (2, 3), (0, 4), (0, 5)] {
        rank.replan(&plan(id)).unwrap();
        assert_eq!(asked.load(Relaxed), want, "plan {id}");
    }
}

#[test]
fn unlike_plans_stop() {
    let plan = |rank, [read, write]: [usize; 2], cross| Plan {
        batch_rows: Some(51 + u64::from(rank)),
        ..two_step_cross(rank, read, write, cross)
    };
    let sum = |rank, len| plan(rank, [len; 2], all_reduce(len));
    let parts = [plan(0, [9, 5], rs(0, 9)), plan(1, [9, 4], rs(5, 9))];
    let sums = [sum(0, 8), sum(1, 9)];
    // Rank 1 alone keeps only its own rows.
    let rows = [plan(0, [8, 16], ag(16, 4)), plan(1, [8, 8], own_rows(8, 2))];
    // Uneven parts of one scatter agree, unlike sums do not.
    let cases = [(&parts, true), (&sums, false), (&rows, false)];
    for ((plans, alike), queued) in cases.iter().flat_map(|c| [(c, false), (c, true)]) {
        let (l0, l1, sent) = pair();
        let run = |plan: &Plan, link: Pair| {
            let mut r = Rank::open(plan.clone(), &host(), link).unwrap();
            r.replan(plan).unwrap();
            // A drafter queues its launch before the ranks vote.
            let launch = |r: &mut Rank<Pair>| r.queue(0..0);
            let ran = match queued {
                true => launch(&mut r).and_then(|()| r.agree_prep(Ok(()))),
                false => r.agree_prep(Ok(())).and_then(|()| launch(&mut r)),
            };
            assert!(match ran {
                Ok(()) => *alike,
                Err(RunError::PlansDiffer(u)) => !alike && [u.rows, u.rest] == [52, 51],
                Err(e) => panic!("{e}"),
            });
            // The next vote has no new plan to compare.
            r.agree_prep(Ok(())).unwrap();
        };
        let [p0, p1] = plans;
        std::thread::scope(|s| {
            s.spawn(|| run(p1, l1));
            run(p0, l0);
        });
        assert_eq!(sent.load(Relaxed), 4);
    }
}

#[test]
fn rank_pager_settles() {
    let (ps, fl): (Arc<AtomicUsize>, Arc<AtomicBool>) = Default::default();
    let mk = |cm, cg, sp, cap: Option<bool>| {
        let (mut p, log) = (two_step_cross(0, 8, 8, all_reduce(8)), Log::default());
        p.commits = cm;
        let run = tessera_run::open(p, &host()).unwrap();
        let spy = FailRun(run, [false, false, cg, true], sp, Some(Arc::clone(&log)));
        let g = cap.map(|c| Box::new(DeclineGrid(c, Some((ps.clone(), fl.clone())))) as Box<Grid>);
        let mut sc = Scripted::quiet(2);
        sc.packets[1].resize(32, 0);
        let rk = Rank::with_runner(Box::new(spy), sc).unwrap();
        (rk.with_grid(g).unwrap(), log)
    };
    let (mut r, log) = mk(0, false, None, Some(false));
    let ev = |l: &Log| l.lock().unwrap().clone();
    assert!(r.submit(0..2).is_ok() && ps.load(Relaxed) == 1 && ev(&log) == [(true, true)]);
    fl.store(true, Relaxed);
    let ng = |res: Result<(), RunError>| matches!(res, Err(RunError::NoGrids));
    assert!(ng(r.submit(0..2)) && ng(r.repeat(0, 1).map(|_| ())));
    assert!(ng(r.clocked(0..1).map(|_| ())) && ng(r.marks(0).map(|_| ())));
    (assert_eq!(ps.load(Relaxed), 5), fl.store(false, Relaxed));
    let (s, z) = (Slot::floats(0, 4), &[0; 16]);
    let _ = (r.repeat(0, 1), r.clocked(0..1), r.marks(0));
    let _ = r.upload_weight(0, s, z);
    let _ = r.upload_held_weight(0, None, s, 16, z);
    assert_eq!(ps.load(Relaxed), 10);
    let (mut r, log) = mk(0, true, Some(1), Some(true));
    assert!(r.submit(0..2).is_ok() && r.submit(0..2).is_ok() && r.queue(0..2).is_ok());
    assert!(*log.lock().unwrap() == [(true, true), (true, true), (false, true)]);
    let (mut r, log) = mk(0, false, None, None);
    assert!(r.queue(0..2).is_ok() && *log.lock().unwrap() == [(false, true)]);
    let (mut r, log) = mk(1, false, None, Some(false));
    assert!(r.submit(0..2).is_ok() && *log.lock().unwrap() == [(true, false)]);
    let (sr, b) = (SampleRow::new(0.6, 0.95, 0.05, 0.25, 20), ps.load(Relaxed));
    let (vr, d) = (VerifyRow::new(sr, 3, 0), Drawn::new(9, 1000, 250));
    assert!(
        r.can_sample_rows()
            && r.sample_rows(s, 4, &[sr]).unwrap() == Some(vec![42])
            && r.sample_rows_into(s, 4, &[sr], 0x2000, (0, 1)).unwrap()
    );
    assert!(r.verify_rows(s, 4, &[vr]).unwrap() == Some(vec![d]) && ps.load(Relaxed) == b + 3);
    let (mut r, _) = mk(0, true, None, Some(true));
    assert!(
        r.queue(0..2).is_ok()
            && r.sample_rows(s, 4, &[sr]).unwrap() == Some(vec![42])
            && ps.load(Relaxed) == b + 4
            && r.queue(0..2).is_ok()
    );
    fl.store(true, Relaxed);
    assert!(ng(r.verify_rows(s, 4, &[vr]).map(|_| ())) && ps.load(Relaxed) == b + 5);
    // Queued sums are checked once, after any other wait.
    assert!(r.check_sums().is_ok() && r.queue(0..2).is_ok());
    assert!(ng(r.check_sums()) && r.check_sums().is_ok());
    assert_eq!(ps.load(Relaxed), b + 6);
}

/// Floats that fill whole aligned slots.
const FLOATS: usize = 128;
const F32: Option<DType> = Some(DType::F32);
const BF16: Option<DType> = Some(DType::Bf16);

/// A sum over a wire, or a plain copy.
type Link = (Option<DType>, u32);

fn sum_over(len: usize, wire: DType) -> KernelRef {
    let bf16 = false;
    KernelRef::new(AllReduce { len, wire, bf16 })
}

fn resized(of: &dyn Kernel, len: usize) -> Option<KernelRef> {
    let wire = of.wire().filter(|_| of.name() == AllReduce::NAME)?;
    Some(sum_over(len, wire))
}

/// Four inputs, then a value per link, the last outputs.
fn linked(links: &[Link], outputs: usize) -> Selected {
    let mut values: Vec<Value> = (0..4).map(|i| value(FLOATS, Home::Input(i))).collect();
    values.extend(links.iter().map(|_| value(FLOATS, Home::Temp)));
    let link = |(at, &(wire, from)): (usize, &Link)| {
        let kernel = wire.map_or_else(map, |wire| sum_over(FLOATS, wire));
        op(kernel, vec![Val(from)], Val(4 + at as u32), at as u32)
    };
    let last = (values.len() - outputs..values.len()).map(|v| Val(v as u32));
    Selected {
        ops: links.iter().enumerate().map(link).collect(),
        inputs: (0..4).map(Val).collect(),
        outputs: last.map(|v| (v, vec![FLOATS])).collect(),
        values,
        ..Selected::default()
    }
}

/// How many sums `ranks` ranks run, and their outputs.
fn summed(s: &Selected, ranks: u32) -> (usize, Vec<Tensor>) {
    let order = schedule(s);
    let on = |rank| Selected {
        ranks,
        rank,
        ..s.clone()
    };
    let plans: Vec<Plan> = (0..ranks).map(|r| assign(&on(r), &order)).collect();
    let sums = plans[0].steps.iter().filter(|s| s.kernel.crosses()).count();
    let floats = |i: usize| (0..FLOATS).map(|k| (i * FLOATS + k + 1) as f32).collect();
    let inputs = [0, 1, 2, 3].map(|i| Tensor::f32(vec![FLOATS], floats(i)));
    let mut ranks = Loopback::open(&plans, &host()).unwrap();
    let out = ranks.run(&inputs.each_ref().map(Tensor::view));
    (sums, out.unwrap())
}

/// Sums before and after joining, with outputs that must agree.
fn joined(links: &[Link], outputs: usize) -> [usize; 2] {
    let apart = linked(links, outputs);
    let joined = join_sums(&apart, usize::MAX, resized).expect("a joined sum");
    let counts = [2, 3, 4].map(|ranks| {
        let ((all, want), (fewer, got)) = (summed(&apart, ranks), summed(&joined, ranks));
        assert_eq!(got, want, "{ranks} ranks");
        [all, fewer]
    });
    assert!(counts.iter().all(|c| *c == counts[0]));
    counts[0]
}

#[test]
fn free_sums_join() {
    let links = [
        (None, 0),
        (None, 1),
        (F32, 4),
        (F32, 5),
        (None, 6),
        (None, 7),
    ];
    assert_eq!(joined(&links, 2), [2, 1]);
}

/// The second pair reads what the first one writes.
#[test]
fn sums_of_joined_sums() {
    let two = [(None, 0), (None, 1), (F32, 4), (F32, 5)];
    let more = [(None, 7), (F32, 6), (F32, 8)];
    let outs = [(None, 6), (None, 9), (None, 10)];
    assert_eq!(joined(&[&two[..], &more, &outs].concat(), 3), [4, 3]);
}

/// Both pairs read the same values.
#[test]
fn values_summed_twice() {
    let two = [(None, 0), (None, 1), (F32, 4), (F32, 5)];
    let more = [(F32, 4), (F32, 5)];
    let outs = [6, 7, 8, 9].map(|v| (None, v));
    assert_eq!(joined(&[&two[..], &more, &outs].concat(), 4), [4, 3]);
}

/// One value crosses on two wires, each with partners.
#[test]
fn value_on_two_wires() {
    let ins = [0, 1, 2, 3].map(|v| (None, v));
    let sums = [(F32, 4), (F32, 5), (BF16, 4), (BF16, 6), (BF16, 7)];
    let outs = [8, 9, 10, 11, 12].map(|v| (None, v));
    // The shared value stays alone, the others join.
    assert_eq!(joined(&[&ins[..], &sums, &outs].concat(), 5), [5, 3]);
}

/// A `GatherRows` on one branch still lets parallel sums join.
#[test]
fn gather_beside_sums() {
    use tessera_lower::kernels::GatherRows;

    const TOTAL: usize = 192;
    let build = |ranks: u32, rank: u32, join: bool| -> Plan {
        let part = TOTAL / ranks as usize;
        let start = rank as usize * part;
        let gather = KernelRef::new(GatherRows {
            len: TOTAL,
            start,
            wire: DType::F32,
            bf16: false,
        });
        let values = vec![
            value(part, Home::Input(0)),
            value(TOTAL, Home::Input(1)),
            value(TOTAL, Home::Temp),
            value(TOTAL, Home::Temp),
            value(TOTAL, Home::Temp),
            value(TOTAL, Home::Temp),
            value(TOTAL, Home::Temp),
            value(TOTAL, Home::Temp),
            value(TOTAL, Home::Temp),
        ];
        // Branch A gathers then sums beside branch B.
        let ops = vec![
            op(gather, vec![Val(0)], Val(2), 0),
            op(map(), vec![Val(2)], Val(3), 1),
            op(sum_over(TOTAL, DType::F32), vec![Val(3)], Val(4), 2),
            op(map(), vec![Val(1)], Val(5), 3),
            op(sum_over(TOTAL, DType::F32), vec![Val(5)], Val(6), 4),
            op(map(), vec![Val(4)], Val(7), 5),
            op(map(), vec![Val(6)], Val(8), 6),
        ];
        let sel = Selected {
            ops,
            inputs: vec![Val(0), Val(1)],
            outputs: vec![(Val(7), vec![TOTAL]), (Val(8), vec![TOTAL])],
            values,
            ranks,
            rank,
            ..Selected::default()
        };
        let sel = if join {
            join_sums(&sel, usize::MAX, resized).expect("parallel sums join")
        } else {
            sel
        };
        assign(&sel, &schedule(&sel))
    };

    for ranks in [2u32, 3, 4] {
        let apart: Vec<Plan> = (0..ranks).map(|r| build(ranks, r, false)).collect();
        let merged: Vec<Plan> = (0..ranks).map(|r| build(ranks, r, true)).collect();
        let crosses = |p: &Plan| p.steps.iter().filter(|s| s.kernel.crosses()).count();
        assert_eq!((crosses(&apart[0]), crosses(&merged[0])), (3, 2));
        let part = TOTAL / ranks as usize;
        let in0 = Tensor::f32(vec![part], (0..part).map(|i| (i + 1) as f32).collect());
        let in1 = Tensor::f32(vec![TOTAL], (0..TOTAL).map(|i| (i + 10) as f32).collect());
        let want = Loopback::open(&apart, &host())
            .unwrap()
            .run(&[in0.view(), in1.view()])
            .unwrap();
        let got = Loopback::open(&merged, &host())
            .unwrap()
            .run(&[in0.view(), in1.view()])
            .unwrap();
        assert_eq!(got, want, "{ranks} ranks bit-exact");
    }
}
