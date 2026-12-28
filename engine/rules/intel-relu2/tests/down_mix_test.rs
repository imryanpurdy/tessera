//! Lowering tests for picked MXFP4 down products with their mix.

use tessera_intel_relu2::testutil::down_mix;
use tessera_rules as _;

#[test]
fn dmix_plan() {
    down_mix::dmix_lowering_gate();
    down_mix::dmix_abi_gate();
    down_mix::dmix_kill_gate();
}

/// Child entry re-invoked with `TESSERA_DISABLE_INTEL_MXFP4=1`.
#[test]
fn dmix_kill_probe() {
    down_mix::dmix_kill_probe();
}
