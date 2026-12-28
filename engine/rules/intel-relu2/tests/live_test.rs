//! Compiles and host parity of down products over live inputs.

use tessera_intel_relu2::testutil::live::{self, CUTS};
use tessera_rules as _;

#[test]
fn live_compiles() {
    live::compile_gate();
}

#[test]
fn every_row_count_has_a_plan() {
    live::plans();
}

#[test]
fn quarters_agree() {
    live::rows_agree(CUTS[0]);
}

#[test]
fn narrow_halves_agree() {
    live::rows_agree(CUTS[1]);
}

#[test]
fn halves_agree() {
    live::rows_agree(CUTS[2]);
}

#[test]
fn wide_halves_agree() {
    live::rows_agree(CUTS[3]);
}
