//! Kernel texts that hold their launches' numbers.

use tessera_intel_delta::testutil::fixed as tu;
use tessera_rules as _;

#[test]
fn fixed_keeps_bits() {
    tu::fixed_keeps_bits();
}

#[test]
fn fixed_in_plans() {
    tu::fixed_in_plans();
}

#[test]
fn fixed_compiles() {
    tu::fixed_compiles();
}
