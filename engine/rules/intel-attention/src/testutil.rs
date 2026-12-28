//! Shared builders for Intel Xe2 attention rule tests.

pub mod dsa;
mod fibers;
mod listed_fp8_card;
mod listed_fp8_gate;
mod listed_fp8_harness;
mod listed_fp8_tiles;
mod listed_split_gate;
mod listed_split_harness;
mod qsa_intel_gate;
mod qsa_intel_harness;
mod qsa_keys_gpu;
mod qsa_keys_harness;
mod timed;

pub use listed_fp8_card::{
    early_on_card, listed_bounds, listed_on_card, listed_on_host, listed_plans, ordered_on_card,
};
pub use listed_fp8_gate::{
    fp8_compile_gate, fp8_ordered_compile, fp8_ordered_keys, fp8_ordered_rows, fp8_ordered_splits,
    fp8_plan_gate, reference,
};
pub use listed_fp8_harness::{Build, Case, Host, Inputs};
pub use listed_fp8_tiles::{tiles_compile_gate, tiles_plan_gate};
pub use listed_split_gate::{listed_compile_gate, listed_plan_gate};
pub use listed_split_harness::{ListedCase, ListedStats, ListedVariant, run_listed};
pub use qsa_intel_gate::{compile_gate, plan_gate};
pub use qsa_intel_harness::parity_suite;
pub use qsa_keys_gpu::{intel_settings, keys_parity_ragged, keys_parity_whole};
pub use qsa_keys_harness::{
    emits_slm_tables, prepares_exlr8_keys, prepares_expand_short_context, prepares_ragged_keys,
    prepares_split_mrope, prepares_whole_keys, runs_bf16_pinned, table_port_bits,
};
