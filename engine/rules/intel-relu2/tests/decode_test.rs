//! Lowering tests for picked MXFP4 products of few rows.

use tessera_intel_relu2::testutil::decode as tu;
use tessera_rules as _;

/// Verifies B70 lowering, row invariance, and kill-switch spawn.
#[test]
fn dec_lowering() {
    tu::lower_gate();
    tu::kill_gate();
}

/// Child entry re-invoked with `TESSERA_DISABLE_INTEL_MXFP4=1`.
#[test]
fn dec_kill_probe() {
    tu::kill_probe();
}
