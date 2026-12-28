//! Plan and compile gates for the fused sparse-attention pick.

use super::{FORMS, Spec, pick_step, text_of};
use crate::dsa::{DSA_KILL, PICK_SLM};
use crate::testutil::qsa_intel_gate::compiles;
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM};
use tessera_lower::kept;
use tessera_lower::{Arg, Plan, Shape, lower};

const LONG: Spec = Spec {
    seqs: 16,
    rows: 1,
    width: 65_536,
    keep: 2048,
    layout: &kept::PAGED16,
    key: FP8_FORM,
    float: BF16_FORM,
};

fn kernels(plan: &Plan) -> Vec<String> {
    let steps = plan.steps.iter();
    steps
        .map(|s| format!("{} {}", s.rule, s.kernel.entry()))
        .collect()
}

/// Launch groups and threads, and MiB of score table.
fn shapes(s: &Spec) -> (Vec<[usize; 2]>, usize) {
    let plan = s.plan("");
    let step = pick_step(&plan).unwrap_or_else(|| panic!("{:?}", kernels(&plan)));
    assert_eq!(step.kernel.needs().group_bytes, PICK_SLM);
    let launches = step.launches();
    for l in &launches {
        let buffers = [0, 1, 2, 3, 4].map(|i| step.read(i));
        assert_eq!(l.args[..5], buffers);
        assert_eq!(l.args[6], Arg::KeptHost(step.reads[1]));
        assert_eq!(l.args[7..9], [step.out(), step.out_at(1)]);
        assert!(
            matches!(l.args[9], Arg::Size(_)),
            "live keys are read at launch"
        );
    }
    let grids = launches.iter().map(|l| match l.shape {
        Shape::Grid {
            across, threads, ..
        } => [across, threads],
        _ => panic!("not a grid"),
    });
    (grids.collect(), step.also[0].bytes() >> 20)
}

/// The rule's choice, launch sizes, memory and off switches.
#[allow(clippy::disallowed_methods, reason = "sets the kill switch")]
pub fn plan_gate() {
    let at = |rows, width| {
        shapes(&Spec {
            rows,
            width,
            ..LONG
        })
    };
    assert_eq!(at(1, 65_536), (vec![[128, 256], [1, 1024]], 0));
    // Short contexts spread rows, long ones share keys.
    assert_eq!(at(16, 4096), (vec![[128, 256], [16, 1024]], 0));
    assert_eq!(at(16, 65_536), (vec![[128, 256], [16, 1024]], 4));
    assert_eq!(at(64, 65_536), (vec![[512, 256], [64, 1024]], 16));
    // Three waves of full-size groups beat one of small ones.
    assert_eq!(at(96, 65_536), (vec![[768, 256], [96, 1024]], 24));
    assert_eq!(at(97, 65_536), (vec![[896, 256], [97, 256]], 24));
    // A short last slice takes full-size groups too.
    let (grids, _) = at(130, 65_536);
    assert_eq!([grids[1], grids[3]], [[128, 256], [2, 1024]]);
    // Four slices of 128 rows, then sixteen of 32.
    let (grids, held) = at(512, 65_536);
    assert_eq!(
        (grids.len(), grids[0], grids[1], held),
        (8, [1024, 256], [128, 256], 32)
    );
    let (grids, held) = at(512, 262_144);
    assert_eq!(
        (grids.len(), grids[0], grids[1], held),
        (32, [1024, 256], [32, 1024], 32)
    );

    // F32 queries take twice the group memory per row.
    let (grids, held) = shapes(&Spec {
        rows: 512,
        float: F32_FORM,
        ..LONG
    });
    assert_eq!(
        (grids.len(), grids[0], grids[1], held),
        (8, [2048, 256], [128, 256], 32)
    );
    // F32 keys keep every bit in the generic kernel.
    let whole = Spec {
        key: F32_FORM,
        ..LONG
    };
    assert!(pick_step(&whole.plan("")).is_none());

    // Drafted and plain rows must meet the same kernel.
    for rows in (1..=16).chain([17, 31, 32, 33, 63, 64, 128, 512]) {
        for width in (12..=18).map(|bits| 1 << bits) {
            at(rows, width);
        }
    }

    super::card::cases_readable();

    let chunk = Spec {
        rows: 512,
        width: 262_144,
        ..LONG
    };
    let fused = chunk.plan("");
    let off = chunk.plan("on=0,chip=0xe223");
    assert!(pick_step(&off).is_none());
    // The generic table alone is 512 MiB.
    let saved = off.scratch() - fused.scratch();
    assert!(saved >= 480 << 20, "saved {saved} bytes");

    // SAFETY: nextest isolates each test in its own process.
    unsafe { std::env::set_var(DSA_KILL, "1") };
    let killed = kernels(&chunk.plan(""));
    let other = |s: &Spec| kernels(&s.plan_on(&s.device("0xe20b", "")));
    let other_killed = other(&chunk);
    // SAFETY: nextest isolates each test in its own process.
    unsafe { std::env::remove_var(DSA_KILL) };
    assert_eq!(killed, kernels(&off));
    assert_eq!(other(&chunk), other_killed);

    // Picks that leave the graph keep the order it defines.
    let sizes = [
        (tessera_graph::DimName::Seqs, 16),
        (tessera_graph::DimName::Rows, 1),
        (tessera_graph::DimName::Context, 65_536),
    ];
    let returned = lower(&LONG.graph(false), 0, &sizes, &LONG.device("0xe223", "")).unwrap();
    assert!(pick_step(&returned).is_none());
}

/// Offline compiles of every form, without spills or warnings.
pub fn compile_gate() {
    for (key, float) in FORMS {
        let plan = Spec { key, float, ..LONG }.plan("");
        let step = pick_step(&plan).expect("a fused pick");
        let name = format!("dsa-{}-{}", key.name(), float.name());
        compiles(&name, &step.kernel.entry(), text_of(step));
    }
}
