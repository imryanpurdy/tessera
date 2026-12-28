//! Verifies the fused Intel Xe2 sparse-attention pick.

use tessera_gpukit::backend::{Backend, built};
use tessera_gpukit::testing;
use tessera_intel_attention::testutil::{dsa, intel_settings};
use tessera_lower::Settings;

#[test]
fn plans_and_compiles() {
    dsa::plan_gate();
    dsa::compile_gate();
}

/// Runs `test` on the CPU, always in Intel builds.
fn on_host(test: impl FnOnce()) {
    let ready = dsa::has_clang();
    assert!(ready || !built(Backend::Intel), "this test needs clang");
    match ready {
        true => test(),
        false => println!("no clang here, skipped"),
    }
}

#[test]
fn matches_interpreter() {
    on_host(|| {
        let [rows, tied] = dsa::matches_interpreter();
        println!("{rows} rows, {tied} with a tie at the cut");
        assert!(tied > 9);
    });
}

#[test]
fn matches_reference() {
    on_host(|| {
        let [forms, edges] = [dsa::forms_agree(), dsa::edges_agree()];
        println!("{forms} scores in every form, {edges} at the edges");
    });
}

#[test]
fn rows_never_differ() {
    on_host(|| {
        println!("{} rows", dsa::rows_agree());
        println!("{:#?}", dsa::broken_kernels_fail());
    });
}

/// A sampled bound saves counting and keeps every pick.
#[test]
fn bounds_keep_picks() {
    on_host(|| {
        let [rows, twice] = dsa::bounds_agree();
        println!("{rows} rows, {twice} counted a second time");
        assert!(twice > 20);
    });
}

#[test]
fn other_bounds_agree() {
    on_host(|| {
        let [rows, twice] = dsa::samples_agree();
        println!("{rows} rows, {twice} counted a second time");
        assert!(twice > 20);
    });
}

/// Rows of one launch each see their own keys.
#[test]
fn mixed_rows_agree() {
    on_host(|| {
        let [rows, twice] = dsa::mixed_rows_agree();
        println!("{rows} rows, {twice} counted a second time");
        assert!(twice > 20);
    });
}

/// Every planted fault changes a pick or a count.
#[test]
fn broken_bounds_fail() {
    on_host(|| {
        let caught = dsa::broken_bounds_fail();
        println!("{caught:#?}");
        assert_eq!(caught.len(), 7);
    });
}

/// Settings of the card, if a run asks for one.
fn card() -> Option<Settings> {
    if !testing::intel_requested() {
        println!("skipped without a card");
        return None;
    }
    testing::require_gpu();
    Some(intel_settings())
}

#[test]
fn matches_on_card() {
    card().iter().for_each(dsa::card_parity);
}

/// Served plans with lists keep index keys on the card.
#[test]
fn host_pages_on_card() {
    card().iter().for_each(dsa::card_pages);
}

#[test]
fn card_data_on_host() {
    dsa::host_picks();
}

/// The card tests catch lost, doubled and wrong picks.
#[test]
fn card_checks_catch_faults() {
    dsa::faults_show();
}

/// Prints the card's times by rows and keys.
#[test]
fn times_on_card() {
    card().iter().for_each(dsa::card_times);
}

#[test]
fn card_scores_arrive() {
    let worst = dsa::scores_arrive();
    println!("scores differ by at most {worst}");
    assert!(worst < 1e-3);
}

/// Compares picks with and without a sample, and their times.
fn bounds(keys: &[dsa::Keys]) {
    card().iter().for_each(|card| dsa::card_bounds(card, keys));
}

#[test]
fn bounds_short() {
    bounds(&dsa::SHORT);
}

#[test]
fn bounds_100k() {
    bounds(&dsa::LONG[..1]);
}

#[test]
fn bounds_200k() {
    bounds(&dsa::LONG[1..]);
}

#[test]
fn halves_are_scores() {
    let [whole, scores] = dsa::halves_split();
    assert_eq!([whole, scores], [16, 8]);
}

/// Prints how long scoring takes and how long picking.
#[test]
fn halves_on_card() {
    card().iter().for_each(dsa::card_halves);
}
