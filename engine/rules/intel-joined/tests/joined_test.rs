//! Plans, compiled texts and host runs of the joined writes.

use tessera_intel_joined::testutil as tu;
use tessera_rules as _;

#[test]
fn joined_match_plain() {
    tu::joined_match_plain();
}

#[test]
fn kept_match_nodes() {
    tu::kept_match_nodes();
}

#[test]
fn rows_stand_alone() {
    tu::rows_stand_alone();
}

#[test]
fn same_plan_everywhere() {
    tu::same_plan_everywhere();
}

#[test]
fn wider_writes_stay() {
    tu::wider_writes_stay();
}

#[test]
fn texts_never_spill() {
    tu::texts_never_spill();
}

#[test]
fn equal_rows_yield() {
    tu::equal_rows_yield();
}

#[test]
fn cards_join_writes() {
    tu::cards_join_writes();
}

#[test]
fn uneven_pairs_stay() {
    tu::uneven_pairs_stay();
}

#[test]
fn tables_by_reader() {
    tu::tables_by_reader();
}
