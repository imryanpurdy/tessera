//! Wide-residual steps that Nano's sums run themselves.

use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{DType, Graph, Parts};
use tessera_graph_passes::{MoeShard, Shared, Unshard, own_rows_attn_with, shard_mode};
use tessera_lower::form::BF16_FORM;
use tessera_lower::kernels::AllReduce;
use tessera_lower::{
    Arg, Cluster, Compute, Device, Pins, Plan, Platform, Recipe, Slot, Tag, ZoneKind, lower,
};
use tessera_models::mistral5::{Config, Moe, stepper};
use tessera_profile::fuse::check_wide;

/// The model's step, cut over four cards.
fn graph() -> Graph {
    let whole = stepper::<Moe>(&Config::nano(1, 4096));
    let cut = shard_mode(&whole, &Parts::even(4), &|_, _, _, _| true, MoeShard::Tp);
    cut.unwrap().graph.wired(DType::Bf16)
}

/// Card `rank` of four.
fn card(rank: u32, more: &[&str]) -> Device {
    let mut recipe = Recipe {
        pins: Pins::all(BF16_FORM).activations(BF16_FORM).kept(BF16_FORM),
        compute: Compute::Bf16,
        ..Recipe::default()
    };
    for knob in more {
        recipe.shape.parse(knob).unwrap();
    }
    recipe.settle();
    // The link that a server plans with.
    let cards = Cluster::mesh_with(4, ZoneKind::Gpu, 2e-6, 2.5e10, Tag::Assumed);
    Device::default()
        .on(Platform::preset("intel", "0xe223").unwrap())
        .with(&recipe)
        .zoned(cards)
        .ranked(vec![0, 1, 2, 3])
        .as_rank(rank)
}

fn plan(g: &Graph, rows: u64, rank: u32, more: &[&str]) -> Plan {
    let sizes = [(Seqs, 1), (Rows, rows), (Context, 4096)];
    lower(g, 0, &sizes, &card(rank, more)).unwrap()
}

/// Per sum, what the step behind it leaves to add.
fn joined(plan: &Plan) -> Vec<Option<usize>> {
    let behind = |i: usize| {
        let next = plan.steps.get(i + 1)?;
        let launches = next.launches();
        let vals: Vec<u32> = launches.first()?.args.iter().filter_map(Arg::u32).collect();
        let at = |s: Slot| s.offset as u64;
        let sum = check_wide(plan, &plan.steps[i], (i + 1, next), &vals, at)?;
        Some(sum.more)
    };
    let sums = (0..plan.steps.len()).filter(|&i| plan.steps[i].kernel.name() == AllReduce::NAME);
    sums.map(behind).collect()
}

/// Every card takes the same sums with their steps.
#[test]
fn nano_sums_run_steps() {
    let g = graph();
    // Sums, and those with more than the update to add.
    let (joined_sums, apart) = ((72, 28), (100, 0));
    for (rows, knobs, want) in [
        (1, &[][..], joined_sums),
        (16, &[], joined_sums),
        (64, &[], joined_sums),
        // Past that, the experts' sums travel alone.
        (65, &[], apart),
        (64, &["join_sums:max_bytes=393216"], apart),
        (16, &["join_sums:on=0"], apart),
    ] {
        let all = [0, 1, 2, 3].map(|rank| joined(&plan(&g, rows, rank, knobs)));
        assert!(all.iter().all(|j| *j == all[0]), "{rows} rows");
        let of = |more| all[0].iter().filter(|&&j| j == Some(more)).count();
        assert_eq!((all[0].len(), of(768)), want, "{rows} rows");
        // The other joined sums take just the update.
        assert!(want == apart || of(0) == 43, "{rows} rows");
    }
}

/// The step where each card computes its own rows.
fn own_rows() -> Graph {
    let whole = Unshard {
        shared: Shared::Sums,
        narrow: true,
        turn: true,
        ..Unshard::default()
    };
    own_rows_attn_with(&graph(), whole).unwrap()
}

/// Each card gets its own rows, up to a cap.
#[test]
fn nano_pairs_own_rows() {
    let g = own_rows();
    let count = |knobs: [&str; 2]| {
        let all = [0, 1, 2, 3].map(|rank| {
            let steps = plan(&g, 512, rank, &knobs).steps;
            let named = |name| steps.iter().filter(|s| s.kernel.name() == name).count();
            ["all_gather", "strided", "all_to_all"].map(named)
        });
        assert!(all.iter().all(|c| *c == all[0]), "{all:?}");
        all[0]
    };
    let (bulk, most) = ("p2p_sum:intel_bulk=1", "all_to_all:max_bytes=393216");
    let apart = count([bulk, "all_to_all:max_bytes=393215"]);
    // One for each of the 32 recurrences.
    let [gathers, cuts, _] = apart;
    assert_eq!(count([bulk, most]), [gathers - 32, cuts - 32, 32]);
    assert_eq!(apart[2], 0);
    assert_eq!(count(["p2p_sum:intel_bulk=0", most]), apart);
}
