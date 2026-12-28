//! Sums and exchanges on four Intel cards.

#![cfg(feature = "intel")]

mod cards;

use cards::{round, wide};
use tessera_gpukit::testing;

/// Runs a case on four cards, only when asked.
fn on_cards(case: fn()) {
    if testing::intel_requested() {
        testing::require_gpu();
        case();
    }
}

#[test]
fn joined_sums_device() {
    on_cards(wide::joined_sums);
}

#[test]
fn joined_next_device() {
    on_cards(wide::joined_next);
}

#[test]
fn joined_forms_device() {
    on_cards(wide::joined_forms);
}

#[test]
fn joined_halves_device() {
    on_cards(wide::joined_halves);
}

#[test]
fn bulk_device() {
    on_cards(round::bulk);
}

#[test]
fn own_rows_device() {
    on_cards(round::own_rows);
}
