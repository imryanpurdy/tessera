//! Gates and card timing for decay and beta of prompts.

use tessera_gpukit::testing;
use tessera_intel_delta::testutil::{
    gdp_gates as tu, gdp_wide, hh_four, intel_settings, report_card,
};
use tessera_interp::Tensor;
use tessera_rules as _;
use tessera_run_device::open;
use tessera_testkit::x_pair_of;

const RULE: &str = "intel_gdp_decay_beta";

/// Rows of one launch on the card.
const CARD: [usize; 6] = [1, 16, 64, 65, 512, 2048];

/// A label and the knob that picks its kernel.
type Arm = (&'static str, &'static str);
const SMALL: Arm = ("small", "intel_gdp_decay_beta:wide_min_rows=4097");
const WIDE: Arm = ("wide", "intel_gdp_decay_beta:wide_min_rows=1");
const APART: Arm = ("apart", "intel_gdp_decay_beta:on=0");

#[test]
fn wide_gates() {
    gdp_wide::wide_lower_gate();
    gdp_wide::wide_ocloc_gate();
}

#[test]
fn wide_bits() {
    gdp_wide::wide_bits_gate();
}

/// Each arm's plan holds its own kernel.
#[test]
fn card_plans() {
    let card = hh_four::card_platform();
    for rows in CARD {
        for (tag, knob) in [SMALL, WIDE, APART] {
            for bf16 in [true, false] {
                let plan = tu::gdp_plan_on(&card, rows as u64, bf16, Some(knob));
                let took = plan.steps.iter().any(|s| s.rule == RULE);
                println!("{tag} bf16={bf16} rows={rows}: {took}");
                assert!(took == (tag != "apart") || (tag == "small" && rows > 64));
            }
        }
    }
}

/// The input rows, and whether they are BF16.
type Input<'a> = (&'a [f32], bool);

/// Decay and beta of all rows, fed `piece` a launch.
fn card_bits((x, bf16): Input, ws: &[Tensor], piece: usize, (tag, knob): Arm) -> [Vec<u8>; 2] {
    let rows = x.len() / 3072;
    let plan = tu::gdp_plan_on(&hh_four::card_platform(), piece as u64, bf16, Some(knob));
    let gates = plan.steps.iter().position(|s| s.rule == RULE);
    assert_eq!(gates.is_some(), tag != "apart", "{tag} at {piece} rows");
    let steps = gates.map_or(0..plan.steps.len(), |at| at..at + 1);
    let mut dev = open(plan, &intel_settings()).unwrap();
    for (i, w) in ws.iter().enumerate() {
        dev.load(i as u32, w.view()).unwrap();
    }
    let mut out = [Vec::new(), Vec::new()];
    for part in x.chunks(piece * 3072) {
        let xt = x_pair_of(vec![piece, 3072], part.to_vec(), bf16).1;
        let got = dev.run(&[xt.view()]).unwrap();
        for (all, one) in out.iter_mut().zip(&got) {
            all.extend_from_slice(one.bytes());
        }
    }
    if piece == rows {
        let mut secs = 0.0;
        for step in steps {
            dev.repeat(step, 5).unwrap();
            secs += dev.repeat(step, 50).unwrap();
        }
        let bytes = (24 + rows) * 3072 * 2;
        report_card(&format!("gdp {tag} bf16={bf16} rows={rows}"), bytes, secs);
    }
    out
}

/// Many rows in one launch equal one-row launches.
#[test]
fn matches_on_card() {
    if !testing::intel_requested() {
        println!("skipped without a card");
        return;
    }
    testing::require_gpu();
    for rows in CARD {
        let (x, ws) = tu::gdp_card_data(rows);
        let shapes = [vec![18, 3072], vec![6, 3072], vec![6], vec![6]];
        let mut loads = Vec::new();
        for (shape, w) in shapes.into_iter().zip(&ws) {
            loads.push(x_pair_of(shape, w.clone(), true).0);
        }
        for bf16 in [true, false] {
            let single = card_bits((&x, bf16), &loads, 1, SMALL);
            // Above 64 rows the small text is no choice.
            let arms = if rows > 64 {
                &[WIDE][..]
            } else {
                &[SMALL, WIDE]
            };
            for &arm in arms {
                let got = card_bits((&x, bf16), &loads, rows, arm);
                assert!(got == single, "{} bf16={bf16}: {rows} rows", arm.0);
            }
        }
        // Other bits by design: only its time counts here.
        let _ = card_bits((&x, true), &loads, rows, APART);
    }
}
