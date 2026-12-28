//! The cut's knob and answers.

use super::*;
use crate::device::io_stage::MIN_STAGE_BYTES;
use crate::device::replay_test::{OneLaunch, lanes_ctx};
use crate::tiny_test::{TinyDevice, make_plan, step_of};
use tessera_engine_settings::Settings;
use tessera_lower::{KernelRef, Knobs};
use tessera_run::Run;

/// Only the served chip cuts rows by default.
#[test]
fn cut_by_chip() {
    let at = |k: &Knobs, chip| CutKnobs::at(k, Target { rows: 0, chip }).cut();
    let mut knobs = Knobs::default();
    assert_eq!((at(&knobs, "0xe223"), at(&knobs, "0xe20b")), (128, 0));
    knobs.parse("sample:cut=0").unwrap();
    assert_eq!(at(&knobs, "0xe223"), 0);
}

/// Overfull and unwritten rows read whole.
#[test]
fn answers_decode() {
    let mut row = vec![0u32; WORDS];
    (row[0], row[1]) = (1, (-2.0f32).to_bits());
    (row[2], row[3]) = (7, (-1.5f32).to_bits());
    let bytes = |r: &[u32]| -> Vec<u8> { r.iter().flat_map(|w| w.to_le_bytes()).collect() };
    let best = Best {
        bar: -2.0,
        logits: vec![(7, -1.5)],
    };
    assert_eq!(kept(&bytes(&row)), Some(best));
    for n in [ROOM as u32 + 1, u32::MAX] {
        row[0] = n;
        assert_eq!(kept(&bytes(&row)), None);
    }
}

/// The host and the kernel agree on the answer's room.
#[test]
fn kernel_room() {
    for (name, n) in [("CUT_ROOM", ROOM), ("CUT_LANES", LANES as usize)] {
        assert!(SOURCE.contains(&format!("#define {name} {n}u")), "{name}");
    }
}

/// Guided cuts and staged reads turn on by chip alone.
#[test]
fn reads_by_chip() {
    let at = |k: &Knobs, chip| {
        let k = CutKnobs::at(k, Target { rows: 0, chip });
        (k.guided(), k.stage())
    };
    let mut knobs = Knobs::default();
    assert_eq!(
        (at(&knobs, "0xe223"), at(&knobs, "0xe20b")),
        ((1, 1), (0, 0))
    );
    knobs.parse("sample:guided=0").unwrap();
    assert_eq!(at(&knobs, "0xe223"), (0, 1));
    knobs.parse("sample:stage=0").unwrap();
    assert_eq!(at(&knobs, "0xe223"), (0, 0));
}

/// Neighbour rows copy as one.
#[test]
fn rows_run_together() {
    assert_eq!(runs(&[0, 1, 2, 5, 6, 9]), [(0, 3), (5, 2), (9, 1)]);
    assert_eq!(runs(&[3, 2, 3, 4]), [(3, 1), (2, 3)]);
    assert!(runs(&[]).is_empty());
}

/// Even a failed cut waits for the launch before it.
#[test]
fn failed_cut_waits() {
    let (_guard, ctx) = lanes_ctx();
    let logits = Slot::floats(0, 8);
    let row = CutRow {
        row: 1,
        keep: 2,
        drop: 0.0,
    };
    let waits = || {
        let s = ctx.state();
        s.events.iter().filter(|e| e.starts_with("finish_")).count()
    };
    // The step launches first, its cut second.
    for (fail, early) in [(0, false), (0, true), (2, false), (2, true)] {
        let step = KernelRef::new(OneLaunch("step"));
        let steps = vec![step_of(0, step, Vec::new(), logits)];
        let plan = make_plan(vec![MIN_STAGE_BYTES], steps);
        let mut r = Runner::<TinyDevice>::new(plan, &Settings::default()).unwrap();
        r.knobs(&Knobs::default(), "0xe223");
        {
            let mut s = ctx.state();
            s.fail_launch = fail;
            s.launched.clear();
            s.events.clear();
        }
        let (at, staged) = (r.slot_ptr(logits), [0; MIN_STAGE_BYTES]);
        assert!(r.io_stage.get_mut().upload(at, &staged).unwrap());
        r.queue(0..1).unwrap();
        assert_eq!(waits(), 0);
        let cut = match early {
            true => RowCut::start(&mut r, logits, 4, &[row]).and_then(|on| {
                assert!(on, "the cut is queued");
                RowCut::take(&mut r)
            }),
            false => RowCut::cut(&mut r, logits, 4, &[row]),
        };
        assert_eq!((cut.is_err(), waits()), (fail > 0, 1));
        // A wait that passed frees the staged bytes.
        assert_eq!(r.io_stage.get_mut().has_pending(), fail > 0);
        assert!(r.check_ready().is_ok());
    }
}
