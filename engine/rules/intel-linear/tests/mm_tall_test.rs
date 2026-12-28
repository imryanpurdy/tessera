//! Tests of the matmul tiles with 256 registers.

use tessera_gpukit::testing;
use tessera_intel_linear::testutil::{mm_tall as harness, mm_tall_card as card};

/// Every prompt shape takes one launch of tall tiles.
#[test]
fn tall_grids() {
    harness::tall_grids();
}

/// A knob names the rows of a thread.
#[test]
fn tile_grids() {
    harness::tile_grids();
}

/// Groups follow the card's round times if a knob says.
#[test]
fn timed_groups() {
    harness::timed_groups();
}

/// Each variant fits 256 registers without spills.
#[test]
fn tall_compile_gate() {
    harness::tall_compile_gate();
}

/// So does each low tile.
#[test]
fn low_compile_gate() {
    harness::low_compile_gate();
}

/// Tall tiles equal a plain loop bit for bit.
#[test]
fn tall_matches_plain() {
    harness::tall_matches_plain();
}

/// So do register moves and low tiles.
#[test]
fn low_matches_plain() {
    harness::low_matches_plain();
}

/// Each path plans its own kernels at every row count.
#[test]
fn tall_card_plans() {
    card::tall_card_plans();
}

/// The card test below meets every code and scale.
#[test]
fn pairs_complete() {
    card::pairs_complete();
}

fn on_card(test: fn()) {
    if testing::intel_requested() {
        testing::require_gpu();
        test();
    } else {
        println!("skipped without a card");
    }
}

/// Unit inputs read out every code under every scale.
#[test]
fn codes_on_card() {
    on_card(card::codes_on_card);
}

/// Bits and times of every tile beside the staged ones.
#[test]
fn tiles_on_card() {
    on_card(card::tiles_on_card);
}

/// The same for BF16 weights.
#[test]
fn routers_on_card() {
    on_card(card::routers_on_card);
}
