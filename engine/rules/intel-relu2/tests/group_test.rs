//! Thin test wrappers for `intel_mxfp4_group` parity and `ocloc` gates.

use tessera_gpukit::testing;
use tessera_intel_relu2::testutil::group;
use tessera_rules as _;

#[test]
fn host_parity() {
    group::group_host_parity();
    group::group_neg_ctrl();
}

#[test]
fn ze_and_draft() {
    group::group_ze_limits();
    group::group_draft_spec();
    group::pieces::plans();
}

/// Live Intel card determinism, parity, and timing for `intel_mxfp4_group`.
#[test]
fn matches_on_card() {
    if testing::intel_requested() {
        testing::require_gpu();
        tessera_intel_relu2::run_card_test!(group::card_parity);
    } else {
        println!("skipped without a card");
    }
}

/// Every word of the list at 65 to 4,096 rows.
#[test]
fn pieces_on_card() {
    if testing::intel_requested() {
        testing::require_gpu();
        tessera_intel_relu2::run_card_test!(group::pieces::parity);
    } else {
        println!("skipped without a card");
    }
}
