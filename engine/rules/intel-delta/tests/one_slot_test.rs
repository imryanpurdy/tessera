//! A stream's rows give the same bits together and alone.

use tessera_intel_delta::testutil::one_slot;
use tessera_rules as _;

#[test]
fn hh_one_slot() {
    one_slot::hh_one_slot();
}

#[test]
fn conv_one_slot() {
    one_slot::conv_one_slot();
}
