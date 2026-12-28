//! Plans, compiles and host parity of the lanes kernels.

use tessera_intel_relu2::testutil::lanes;
use tessera_rules as _;

#[test]
fn lanes_plan_and_compile() {
    lanes::plan_gate();
    lanes::compile_gate();
}

#[test]
fn lanes_rows_agree() {
    lanes::rows_agree();
}

#[test]
fn lanes_more_rows_agree() {
    lanes::more_rows_agree();
}
