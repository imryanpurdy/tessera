//! Plans across ranks that pause between layers.

use tessera_engine_comm::{Error as CommError, Transport};
use tessera_lower::kernels::{Map, MapStage};
use tessera_lower::{Home, KernelRef, Op, Plan, Selected, Slot, Val, assign};
use tessera_mem::Tensor;
use tessera_run::slice::{SliceOut, fit_slices, next_slice, start_slice};
use tessera_run::testing::{all_reduce, host, op, value};
use tessera_run::{Error, Rank, Run};

const LEN: usize = 16;

/// The other rank's answer to one packet.
type Reply = Box<dyn FnMut(&[u8]) -> Vec<u8> + Send>;

/// Rank 0 beside a rank that gives `reply`.
struct Twin(Reply);

impl Transport for Twin {
    fn rank(&self) -> u32 {
        0
    }
    fn ranks(&self) -> u32 {
        2
    }
    fn exchange(&mut self, part: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
        Ok(vec![part.to_vec(), (self.0)(part)])
    }
}

/// A rank that always does as this one.
fn same() -> Reply {
    Box::new(|part| part.to_vec())
}

/// `layers` layers that scale, the odd ones end in sums.
fn plan(layers: u32, scale: f32, pauses: bool) -> Plan {
    let mut values = vec![value(LEN, Home::Input(0))];
    let mut ops: Vec<Op> = Vec::new();
    let mut add = |site: String, kernel: KernelRef, reads: Vec<u32>| {
        values.push(value(LEN, Home::Temp));
        let write = Val(values.len() as u32 - 1);
        ops.push(Op {
            site: Some(site),
            ..op(kernel, reads.into_iter().map(Val).collect(), write)
        });
        write.0
    };
    let map = |stage| KernelRef::new(Map::plain(vec![stage]));
    let mut at = 0;
    for l in 0..layers {
        let from = at;
        at = add(
            format!("layer.{l}.a"),
            map(MapStage::Scale(scale)),
            vec![from],
        );
        at = add(format!("layer.{l}.sum"), all_reduce(LEN), vec![at]);
        if l % 2 == 0 {
            // Later layers read the input, too.
            at = add(format!("layer.{l}.b"), map(MapStage::Add), vec![at, 0]);
        }
    }
    let order: Vec<usize> = (0..ops.len()).collect();
    let picked = Selected {
        values,
        ops,
        inputs: vec![Val(0)],
        outputs: vec![(Val(at), vec![LEN])],
        ranks: 2,
        pauses,
        ..Selected::default()
    };
    assign(&picked, &order)
}

fn input(from: f32) -> Tensor {
    Tensor::f32(vec![LEN], (0..LEN).map(|i| from + i as f32).collect())
}

fn open(plan: &Plan, reply: Reply) -> Rank<Twin> {
    let mut rank = Rank::open(plan.clone(), &host(), Twin(reply)).unwrap();
    rank.feed(&[input(1.0).view()]).unwrap();
    rank
}

/// `plan`'s answer in one run.
fn whole(plan: &Plan) -> Tensor {
    let mut rank = open(plan, same());
    rank.submit(plan.forward()).unwrap();
    rank.read(plan.outputs[0].slot).unwrap()
}

/// Pauses of `plan` beside `reply`, and its answer.
fn sliced(plan: &Plan, reply: Reply, slices: usize) -> Result<(usize, Tensor), Error> {
    let other = self::plan(2, -3.0, false);
    let mut rank = open(plan, reply);
    let outs: Vec<Slot> = plan.outputs.iter().map(|o| o.slot).collect();
    let mut pauses = 0;
    let done = match start_slice(&mut rank, Vec::new(), outs, slices)? {
        SliceOut::Done(outs) => outs,
        SliceOut::Pending(mut state) => loop {
            pauses += 1;
            rank.replan(&other)?;
            rank.feed(&[input(-9.0).view()])?;
            rank.submit(other.forward())?;
            rank.replan(state.plan())?;
            if let Some(outs) = next_slice(&mut rank, &mut state, false)? {
                assert_eq!(state.ran_on(), pauses + 1 < fit_slices(plan, slices));
                break outs;
            }
        },
    };
    Ok((pauses, rank.read(done[0])?))
}

#[test]
fn ranks_pause_when_asked() {
    let (asked, plain) = (plan(6, 0.5, true), plan(6, 0.5, false));
    assert_eq!([3, 64].map(|n| fit_slices(&asked, n)), [3, 4]);
    assert_eq!(fit_slices(&plain, 3), 1);
    assert_eq!(
        (&asked.steps, &asked.buffers),
        (&plain.steps, &plain.buffers)
    );
    let want = whole(&asked);
    assert_eq!(whole(&plain), want);
    // One pause each behind layers 0, 2 and 4.
    for (slices, pauses) in [(2, 1), (3, 2), (6, 3)] {
        let got = sliced(&asked, same(), slices).unwrap();
        assert_eq!(got, (pauses, want.clone()), "{slices} slices");
    }
    assert_eq!(sliced(&plain, same(), 3).unwrap(), (0, want));
}

#[test]
fn ranks_pause_together() {
    let plan = plan(6, 0.5, true);
    let want = whole(&plan);
    // The other rank cuts elsewhere, so nobody pauses.
    let cuts = |part: &[u8]| match part {
        [1, steps @ ..] if steps.len() == 8 => [&[1], &[0; 8][..]].concat(),
        _ => part.to_vec(),
    };
    let got = sliced(&plan, Box::new(cuts), 3).unwrap();
    assert_eq!(got, (0, want.clone()));
    // It cannot save its spans the first time.
    let full = |part: &[u8]| match part == 2u64.to_le_bytes() {
        true => 1u64.to_le_bytes().to_vec(),
        false => part.to_vec(),
    };
    let got = sliced(&plan, Box::new(full), 3).unwrap();
    assert_eq!(got, (0, want));
}

#[test]
fn ranks_fail_together() {
    let plan = plan(6, 0.5, true);
    // The other rank's save or restore fails, or is lost.
    let answers = |at: usize, vote: u64| -> Reply {
        let mut votes = 0;
        Box::new(move |part| {
            votes += usize::from(part == 2u64.to_le_bytes());
            match part == 2u64.to_le_bytes() && votes == at {
                true => vote.to_le_bytes().to_vec(),
                false => part.to_vec(),
            }
        })
    };
    for at in [1, 2] {
        let got = sliced(&plan, answers(at, 0), 3);
        assert!(matches!(got, Err(Error::RankOrder)), "{at}: {got:?}");
    }
    let got = sliced(&plan, answers(2, 1), 3);
    assert!(matches!(got, Err(Error::Sizing)), "{got:?}");
    // Without room for a later pause it runs on.
    let got = sliced(&plan, answers(3, 1), 3).unwrap();
    assert_eq!(got, (1, whole(&plan)));
}
