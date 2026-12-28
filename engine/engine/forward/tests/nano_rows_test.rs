//! Nano rows keep their bits at any launch size.

mod nano_rows;

use nano_rows::blame::{Pair, first};
use nano_rows::model::Spec;
use nano_rows::ranks::Seen;
use nano_rows::{Scope, knobs, number, rules, run, same, text};
use std::collections::HashSet;
use std::time::Instant;
use tessera_gpukit::testing;
use tessera_lower::Weight;
use tessera_rules as _;
use tessera_run_device as _;

/// The host changes its rules above this row count.
const HOST_ROWS: usize = 17;

/// Runs the cases named by `names` on one card.
fn on_card(names: &'static str) {
    if !testing::intel_requested() {
        println!("skipped without a card");
        return;
    }
    testing::require_gpu();
    let scope = Scope {
        most: usize::MAX,
        plain: true,
        names,
        start: Instant::now(),
    };
    if let Err(result) = run(&Spec::card(), &knobs(), &scope) {
        panic!("{result}");
    }
}

/// `NANO_KNOBS` sets knobs, `NANO_CASES` picks cases by name.
#[test]
fn rows_on_card() {
    on_card("");
}

/// One user's drafts, their commits, and tapped prompt ends.
#[test]
fn drafts_on_card() {
    on_card("a.,k.,t.");
}

/// Plain steps, many users, prompt pieces, long contexts.
#[test]
fn users_on_card() {
    on_card("s.,b.,c.,d.");
}

/// Served switches without a chip default.
const WIDE: &str = "lines:down";

/// The card's model with 64 slots, and the switches.
fn wide() -> (Spec, String) {
    let own = text("NANO_KNOBS");
    let knobs = if own.is_empty() { WIDE.into() } else { own };
    let spec = Spec {
        slots: 64,
        vocab: number("NANO_VOCAB", 262_144),
        ..Spec::card()
    };
    (spec, knobs)
}

/// Steps of up to 64 users, each kernel by itself.
#[test]
fn wide_rows_card() {
    if !testing::intel_requested() {
        println!("skipped without a card");
        return;
    }
    testing::require_gpu();
    let (spec, knobs) = wide();
    // Few rows run as they are, more are padded, 57 to 64.
    let counts = [5, 16, 17, 24, 32, 33, 40, 48, 49, 56, 57, 63, 64];
    let [differ, control] = same::run(&spec, &knobs, &counts);
    assert!(control > 2, "the control differs in {control} kernels only");
    assert_eq!(differ, 0, "see the lines above");
}

/// A fault in every kernel must show in its row.
#[test]
fn wide_faults_card() {
    if !testing::intel_requested() {
        println!("skipped without a card");
        return;
    }
    testing::require_gpu();
    let (start, (spec, knobs)) = (Instant::now(), wide());
    let late = || start.elapsed().as_secs() > number("NANO_SECONDS", 540);
    let missed = same::faults(&spec, &knobs, &[64, 40, 32, 16], late);
    assert_eq!(missed, 0, "see the lines above");
}

/// From these rows of a slot, the recurrence adds otherwise.
const CARRY: u32 = 64;

/// Forced tokens give one user many rows in a step.
#[test]
fn wide_slot_card() {
    if !testing::intel_requested() {
        println!("skipped without a card");
        return;
    }
    testing::require_gpu();
    let (spec, knobs) = wide();
    let sizes = [2, 4, 8, 15, 16, 17, 24, 32, 33, 48, 63, CARRY];
    let other = nano_rows::one_slot(&spec, &knobs, &sizes);
    assert!(other.contains(&CARRY), "the control must differ");
    let below: Vec<_> = other.iter().filter(|&&n| n < CARRY).collect();
    assert!(below.is_empty(), "other bits at {below:?} rows");
}

/// Equal rows would hide a wrong choice between tokens.
#[test]
fn head_rows_differ() {
    let spec = Spec {
        vocab: 65_536,
        ..Spec::wide_host()
    };
    let Weight::Packed(form, bytes) = spec.head() else {
        panic!("a packed head");
    };
    let row = bytes.len() / spec.vocab as usize;
    let rows: HashSet<_> = bytes.chunks_exact(row).collect();
    assert_eq!(rows.len(), spec.vocab as usize, "{}", form.name());
}

/// Nobody reads the scores of the index pick.
#[test]
fn wide_scratch_unread() {
    let (spec, knobs) = wide();
    for rows in [5, 16, 64] {
        let unread = rules::unread(&spec, &knobs, rows);
        println!("{rows} rows: nobody reads {unread:?}");
        assert!(unread.iter().any(|k| k.contains("dsa_pick")));
    }
}

/// The interpreter's `cpu_dense` adds many rows' experts in another order.
#[test]
fn wide_rows_host() {
    let spec = Spec {
        slots: 8,
        // A rank's 512 parts of the tokens hold four each.
        vocab: 8192,
        ..Spec::host()
    };
    let [differ, _] = same::run(&spec, "bar:cpu_dense", &[2, 8]);
    let missed = same::faults(&spec, "bar:cpu_dense", &[8, 2], || false);
    let other = nano_rows::one_slot(&spec, "bar:cpu_dense", &[2, 4, 7, 8]).len();
    assert_eq!([differ, missed, other], [0; 3], "see the lines above");
}

/// `NANO_HOST` 1 adds cases, 2 launches with other rules.
#[test]
fn rows_on_host() {
    let more = number("NANO_HOST", 0);
    let scope = Scope {
        most: if more > 1 { usize::MAX } else { HOST_ROWS },
        plain: more > 0,
        names: if more > 0 { "" } else { "4 rows,kept,k." },
        start: Instant::now(),
    };
    let spec = match number("NANO_WIDE", 0) {
        0 => Spec::host(),
        _ => Spec::wide_host(),
    };
    if let Err(result) = run(&spec, &knobs(), &scope) {
        panic!("{result}");
    }
}

/// `NANO_SAME=16` fails when plans of up to 16 rows differ.
#[test]
fn rules_by_rows() {
    let same = number("NANO_SAME", 0) as usize;
    let most = if same == 0 { usize::MAX } else { same };
    let lines = rules::changes(&Spec::card(), &knobs(), most);
    lines.iter().for_each(|line| println!("{line}"));
    assert!(same == 0 || lines.is_empty(), "{} places", lines.len());
}

/// Early reads go by the plan, so ranks read alike.
#[test]
fn ranks_plan_alike() {
    let lines = rules::uneven(&Spec::card(), &knobs());
    assert!(lines.is_empty(), "{lines:?}");
}

/// A check's commit fits in one wave.
#[test]
fn commits_fit_wave() {
    let lines = rules::commits(&Spec::card(), &knobs());
    assert!(lines.is_empty(), "{lines:?}");
}

/// One step's write of rows of two values.
fn wrote(step: usize, form: &'static str, floats: &[f32]) -> Seen {
    Seen {
        rank: 0,
        at: (0, step),
        rule: ["first", "second", "third"][step],
        entry: format!("entry_{step}"),
        site: format!("layer.0@n{step}"),
        covers: vec![step as u32],
        output: 0,
        form,
        integer: false,
        read: true,
        floats: floats.to_vec(),
    }
}

/// The first differing step wins, whichever row shows it.
#[test]
fn names_first_step() {
    let ones = [
        (
            0,
            vec![wrote(0, "bf16", &[1.0, 2.0]), wrote(1, "f32", &[5.0, 6.0])],
        ),
        (
            1,
            vec![wrote(0, "bf16", &[3.0, 4.0]), wrote(1, "f32", &[7.0, 8.0])],
        ),
    ];
    let same = [
        wrote(0, "f32", &[1.0, 2.000_001, 3.0, 4.0]),
        wrote(1, "f32", &[5.0, 6.0, 7.0, 8.0]),
    ];
    assert!(first(&ones, &same, 2, Pair::Node).is_none());
    let mut other = same.to_vec();
    other[1].floats[3] = 8.000_001;
    let found = first(&ones, &other, 2, Pair::Node).expect("a culprit");
    assert_eq!(
        (found.rule.as_str(), found.row, found.gap.values),
        ("second", 1, 1)
    );
}
