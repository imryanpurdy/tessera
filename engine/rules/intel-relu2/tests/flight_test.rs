//! Plans, compiles and host parity of `flight.kernel`.

use tessera_intel_relu2::testutil::flight;
use tessera_rules as _;

#[test]
fn flight_plan_and_compile() {
    flight::plan_gate();
    flight::compile_gate();
}

#[test]
fn flight_rows_agree() {
    flight::rows_agree();
}

#[test]
fn flight_more_rows_agree() {
    flight::more_rows_agree();
}
