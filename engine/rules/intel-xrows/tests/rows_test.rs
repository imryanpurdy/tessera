//! Lowering, compiler, host and card checks of the rows kernel.

use tessera_gpukit::testing;
use tessera_intel_xrows::testutil as tu;
use tessera_rules as _;

#[test]
fn rows_share_rule() {
    tu::rows_share_text();
    tu::ties_share_rule();
    tu::scopes_share_rule();
    tu::epilogues_fuse();
}

#[test]
fn few_outputs_share_rule() {
    tu::few_outputs_share_rule();
}

#[test]
fn grids_spread() {
    tu::grids_spread();
}

#[test]
fn texts_compile() {
    tu::texts_compile(true);
}

#[test]
fn wide_texts_compile() {
    tu::texts_compile(false);
}

#[test]
fn switches_restore_gemv() {
    tu::switches_restore_gemv();
    tu::kill_switch("kill_probe");
}

/// Child entry of the switch test.
#[test]
fn kill_probe() {
    tu::kill_probe();
}

#[test]
fn edges_hold() {
    tu::edges_hold();
}

#[test]
fn forms_hold() {
    tu::forms_hold();
}

#[test]
fn sizes_hold() {
    tu::sizes_hold(0..4);
}

#[test]
fn middle_sizes_hold() {
    tu::sizes_hold(4..8);
}

#[test]
fn small_sizes_hold() {
    tu::sizes_hold(8..12);
}

#[test]
fn knobs_hold() {
    tu::knobs_hold();
}

#[test]
fn controls_fail() {
    tu::controls_fail();
}

#[test]
fn joins_by_knob() {
    tu::joins_by_knob();
}

#[test]
fn parts_keep_bits() {
    tu::parts_keep_bits(0..1);
}

#[test]
fn five_parts_keep_bits() {
    tu::parts_keep_bits(1..2);
}

#[test]
fn mixed_parts_keep_bits() {
    tu::parts_keep_bits(2..4);
}

#[test]
fn routed_parts_keep_bits() {
    tu::parts_keep_bits(4..5);
}

#[test]
fn sums_keep_bits() {
    tu::sums_keep_bits(&[[192, 1024], [1024, 192]]);
}

#[test]
fn long_sums_keep_bits() {
    tu::sums_keep_bits(&[[768, 4096]]);
}

#[test]
fn geometry_keeps_bits() {
    tu::geometry_keeps_bits();
}

#[test]
fn clamps_keep_bits() {
    tu::clamps_keep_bits();
}

#[test]
fn join_controls_fail() {
    tu::join_controls_fail();
}

#[test]
fn join_texts_compile() {
    tu::join_texts_compile();
}

#[test]
fn joined_ways_keep_bits() {
    tu::joined_ways(0..2);
}

#[test]
fn mixed_ways_keep_bits() {
    tu::joined_ways(2..4);
}

#[test]
fn whole_ways_keep_bits() {
    tu::joined_ways(4..5);
}

/// Whole outputs, so tiles number as in the model.
#[test]
fn fewer_parts_keep_bits() {
    tu::fewer_parts(192);
}

#[test]
fn fewer_parts_wide() {
    tu::fewer_wide(192);
}

#[test]
fn sum_ways_keep_bits() {
    tu::sum_ways(&[([192, 1024], 38), ([1024, 192], 22)]);
}

/// Tile numbers grow past one group.
#[test]
fn whole_sum_ways() {
    tu::sum_ways(&[([192, 1024], 1024)]);
}

#[test]
fn single_ways_keep_bits() {
    tu::single_ways(0..3);
}

#[test]
fn clamped_ways_keep_bits() {
    tu::single_ways(3..5);
}

#[test]
fn way_controls_fail() {
    tu::way_controls_fail();
}

#[test]
fn way_texts_compile() {
    tu::way_texts_compile();
}

#[test]
fn heads_plan() {
    tu::heads_plan();
}

#[test]
fn card_rehearsal() {
    tu::card_rehearsal();
}

#[test]
fn wide_plans_lower() {
    tu::wide_plans_lower();
}

#[test]
fn wide_steps_whole() {
    tu::wide_steps_whole();
}

#[test]
fn chunks_compile() {
    tu::wide_texts_compile();
}

#[test]
fn wide_one_hold() {
    tu::wide_one_hold();
}

#[test]
fn wide_join_hold() {
    tu::wide_join_hold();
}

#[test]
fn wide_head_hold() {
    tu::wide_head_hold();
}

/// Multi-chunk 17..64 bits and times on one card.
#[test]
fn wide_on_card() {
    on_card(tu::wide_on_card);
}

/// Bits and times on one card, in about two minutes.
#[test]
fn rows_on_card() {
    on_card(tu::card_parity);
}

/// Tiles, teams, strips and grids of eight matrices.
#[test]
fn geometry_on_card() {
    on_card(tu::card_geometry);
}

/// Heads read and unpacked in three ways: ten seconds.
#[test]
fn heads_on_card() {
    on_card(tu::card_heads);
}

/// Joined and separate launches, in about two minutes.
#[test]
fn joins_on_card() {
    on_card(tu::joins_parity);
}

fn on_card(check: fn()) {
    if testing::intel_requested() {
        testing::require_gpu();
        check();
    } else {
        println!("skipped without a card");
    }
}
