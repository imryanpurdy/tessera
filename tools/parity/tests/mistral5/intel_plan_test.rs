//! Kernels of the experts and recurrences in four-card Nano plans.

use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{DType, Graph, Parts};
use tessera_graph_passes::{MoeShard, coalesce_moe_sums, shard_mode};
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Cluster, Compute, Device, Pins, Platform, Recipe, ZoneKind, lower};
use tessera_models::mistral5::{Config, Moe, mtp_config, mtp_stepper, stepper};

/// Expert layers of the model.
const LAYERS: usize = 28;

/// Layers with a recurrence.
const RECURRENT: usize = 32;

fn four_card_graph() -> Graph {
    slots_graph(1)
}

fn slots_graph(slots: u64) -> Graph {
    four_shards(&stepper::<Moe>(&Config::nano(slots, 4096)))
}

fn four_shards(whole: &Graph) -> Graph {
    let split = shard_mode(whole, &Parts::even(4), &|_, _, _, _| true, MoeShard::Tp);
    coalesce_moe_sums(&split.expect("shards").graph.wired(DType::Bf16), 4)
}

fn four_card_device(knob: Option<&str>) -> Device {
    device("mxfp4", knob)
}

/// Four cards with `down` experts stored as `down`.
fn device(down: &str, knob: Option<&str>) -> Device {
    let form = |name| named(name).expect("a stored form");
    let pins = Pins::all(BF16_FORM)
        .pin("*.moe.up", form("mxfp4"))
        .pin("*.moe.down", form(down))
        // A drafter is one layer.
        .pin("moe.up", form("mxfp4"))
        .pin("moe.down", form(down));
    let mut recipe = Recipe {
        pins: pins.activations(BF16_FORM).kept(BF16_FORM),
        compute: Compute::Bf16,
        ..Recipe::default()
    };
    // As the server for this model sets it.
    for knob in ["intel_picked_mxfp4:on=0"].into_iter().chain(knob) {
        recipe.shape.parse(knob).expect("a knob");
    }
    recipe.settle();
    Device::default()
        .on(Platform::preset("intel", "0xe223").expect("the chip"))
        .with(&recipe)
        .zoned(Cluster::mesh(4, ZoneKind::Gpu))
        .ranked(vec![0, 1, 2, 3])
        .as_rank(0)
}

/// Entry names in step order, with checked weight alignment.
fn entries(g: &Graph, dev: &Device, rows: u64) -> Vec<String> {
    slots_entries(g, dev, 1, rows)
}

fn slots_entries(g: &Graph, dev: &Device, slots: u64, rows: u64) -> Vec<String> {
    let sizes = [(Seqs, slots), (Rows, rows), (Context, 4096)];
    let plan = lower(g, 0, &sizes, dev).expect("a plan");
    let names = plan.steps.iter().map(|s| {
        let entry = s.kernel.entry().to_string();
        if entry.ends_with("_lanes") {
            assert!(s.reads[1].offset.is_multiple_of(64), "{entry} at {rows}");
        }
        // These launches check where their buffers start.
        if entry.starts_with("intel_delta_hh_fours") {
            assert_eq!(s.launches().len(), 1, "{entry} at {rows}");
        }
        entry
    });
    names.collect()
}

#[test]
fn intel_tp4_experts() {
    let (g, dev) = (four_card_graph(), four_card_device(None));
    for rows in [1, 2, 4, 8, 16, 17, 64, 65] {
        let all = entries(&g, &dev, rows);
        let layers = if rows <= 64 { LAYERS } else { 0 };
        for entry in ["intel_mxfp4_up_lanes", "intel_mxfp4_mix_lanes"] {
            assert_eq!(count(&all, entry), layers, "{entry} at {rows}: {all:?}");
        }
    }
}

/// To 64 rows, experts in lines keep one kernel each.
// The loader leaves a drafter's experts in their usual form.
#[test]
fn intel_tp4_lined_experts() {
    let target = four_card_graph();
    let drafter = four_shards(&mtp_stepper::<Moe>(&mtp_config(&Config::nano(1, 4096))));
    let [usual, lined] = ["mxfp4", "mxfp4_lines"].map(|down| device(down, None));
    for rows in [1, 16, 64, 65] {
        let few = rows <= 64;
        let all = entries(&target, &lined, rows);
        for entry in ["intel_mxfp4_up_lanes", "intel_mxfp4_mix_live"] {
            let layers = if few { LAYERS } else { 0 };
            assert_eq!(count(&all, entry), layers, "{entry} at {rows}: {all:?}");
        }
        let own = entries(&drafter, &usual, rows);
        let ups = count(&own, "intel_mxfp4_up_lanes");
        assert_eq!(ups, usize::from(few), "a drafter at {rows}: {own:?}");
    }
}

/// Kernels of a recurrent layer below 64 rows.
const SMALL: [&str; 3] = [
    "intel_conv_tri",
    "intel_delta_hh_dec128",
    "intel_gdp_decay_beta_bf16",
];

/// The recurrence by four rows, from 64 on.
const BY_FOUR: [&str; 2] = ["intel_delta_hh_fours_gather", "intel_delta_hh_fours_run"];

/// The gates of a recurrent layer from 65 rows on.
const WIDE: [&str; 1] = ["intel_gdp_decay_beta_wide_bf16"];

/// A prompt's convolution, one a launch.
const CONV: &str = "intel_conv_t4_d1";

fn count(all: &[String], entry: &str) -> usize {
    all.iter().filter(|e| *e == entry).count()
}

/// Below 64 rows, recurrent layers keep one set of kernels.
#[test]
fn intel_tp4_small_rows() {
    let g = four_card_graph();
    let dev = four_card_device(None);
    let others = || WIDE.into_iter().chain([CONV]);
    for rows in [1, 2, 4, 8, 16, 17, 32, 56] {
        let all = entries(&g, &dev, rows);
        for entry in SMALL {
            assert_eq!(count(&all, entry), RECURRENT, "{entry} at {rows}: {all:?}");
        }
        for entry in others().chain(BY_FOUR) {
            assert_eq!(count(&all, entry), 0, "{entry} at {rows}");
        }
    }
    // A prompt's last 64 rows: only the recurrence is another.
    let all = entries(&g, &dev, 64);
    for entry in [SMALL[0], SMALL[2]].into_iter().chain(BY_FOUR) {
        assert_eq!(count(&all, entry), RECURRENT, "{entry} at 64: {all:?}");
    }
    for entry in others().chain([SMALL[1]]) {
        assert_eq!(count(&all, entry), 0, "{entry} at 64");
    }
}

/// Prompts add four rows at once, or by knob one.
#[test]
fn intel_tp4_prompts() {
    let g = four_card_graph();
    for (knob, by_four) in [(None, true), (Some("intel_delta_hh:run=0"), false)] {
        let dev = four_card_device(knob);
        let [fours, ones] = [by_four, !by_four].map(|on| if on { RECURRENT } else { 0 });
        for rows in [65, 512, 1024, 2048, 4096] {
            let all = entries(&g, &dev, rows);
            let seen = |entry| count(&all, entry);
            assert_eq!(BY_FOUR.map(seen), [fours; 2], "{rows}, {knob:?}: {all:?}");
            assert_eq!(SMALL.map(seen), [0, ones, 0], "{rows}, {knob:?}");
            assert_eq!(WIDE.map(seen), [RECURRENT], "{rows}, {knob:?}");
            assert_eq!(seen(CONV), 3 * RECURRENT, "{rows}, {knob:?}");
            // All layers read the same slots and positions.
            let lists = seen("intel_delta_hh_fours");
            assert_eq!(lists, usize::from(by_four), "{rows}, {knob:?}");
        }
    }
}

/// A served plan's sixteen slots leave every launch aligned.
#[test]
fn intel_tp4_slots() {
    let (g, dev) = (slots_graph(16), four_card_device(None));
    for rows in [64, 65, 2048] {
        let all = slots_entries(&g, &dev, 16, rows);
        for entry in BY_FOUR {
            assert_eq!(count(&all, entry), RECURRENT, "{entry} at {rows}");
        }
    }
}
