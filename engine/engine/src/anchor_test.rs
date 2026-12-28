//! Drafted prompt ends pick on the launches plain ends use.

use crate::anchor::Apart;
use crate::mistral5;
use crate::qwen4_exp::{self, Moe, Ple, RotatedMoe, mtp_tap_layer};
use crate::ranks::pick_graph;
use crate::testing::{float_weights, ple_table, row};
use crate::{Engine, Head, Hooks, Place, PleStore, Recipe, Settings, Stack};
use tessera_engine_forward::owned::vary;
use tessera_engine_hooks::own_whole;
use tessera_graph::DimName::{Context, Picks, Rows, Segments, Seqs};
use tessera_graph::{DType, Graph, Parts, Role, trim};
use tessera_graph_passes::{Unshard, coalesce_moe_sums};
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{
    Arg, Cache, Cluster, Compute, Device, Knobs, Pins, Plan, Platform, Wants, ZoneKind,
};

const EXACT: [&str; 2] = ["spec:exact_sampled=0", "spec:exact_sampled=1"];

/// Eight layers at served widths. The last one attends.
fn model(tapped: bool) -> Graph {
    let mut cfg = qwen4_exp::Config::qwen4_27b(16, 8192);
    cfg.stack = Stack::sized([248_320, 2560, 8, 16, 256, 512], 16, 8192);
    (cfg.kv_heads, cfg.hc_rank, cfg.linear.value_heads) = (2, 320, 32);
    (cfg.experts, cfg.top_k, cfg.shared_ffn) = (512, 10, 512);
    cfg.layers.truncate(8);
    cfg.ple = Some(Ple {
        layers: vec![1],
        dim: 256,
        window: 4,
        dilation: 3,
        heads: 16,
        ngram_vocab_size_base: 20_000_000,
        seed: 1234,
    });
    if tapped {
        cfg.stack.taps = vec![mtp_tap_layer(&cfg)];
    }
    qwen4_exp::stepper::<RotatedMoe>(&cfg)
}

fn recipe() -> Recipe {
    let form = |name| named(name).expect("trellis form");
    let mut pins = Pins::all(BF16_FORM);
    for k in ["gate", "up", "down"] {
        pins = pins.pin(&format!("*.moe.{k}"), form("trellis_k3_pmcgx"));
        pins = pins.pin(&format!("*.moe.shared.{k}"), form("trellis_k4_pmcgx_rot"));
    }
    for k in ["*_su", "*_sv", "*signs*"] {
        pins = pins.pin(k, F32_FORM);
    }
    let mut r = Recipe {
        pins: pins.activations(BF16_FORM).kept(BF16_FORM),
        compute: Compute::Bf16,
        kept: Engine::paged_layout(),
        ..Recipe::default()
    };
    r.settle();
    r
}

/// The last six Mistral 5 blocks at served widths.
pub(crate) fn gated(tapped: bool) -> Graph {
    let mut cfg = mistral5::Config::nano(16, 8192);
    cfg.blocks.drain(..cfg.blocks.len() - 6);
    cfg.stack.layers = 6;
    if tapped {
        cfg.stack.taps = vec![mistral5::mtp_tap_layer(&cfg)];
    }
    mistral5::stepper::<mistral5::Moe>(&cfg)
}

pub(crate) fn gated_recipe() -> Recipe {
    let pins = Pins::all(BF16_FORM).activations(BF16_FORM);
    let mut r = Recipe {
        pins: pins.kept(BF16_FORM),
        compute: Compute::Bf16,
        kept: Engine::paged_layout(),
        ..Recipe::default()
    };
    r.settle();
    r
}

/// One prompt end over four ranks.
pub(crate) fn plan(
    (graph, recipe): (Graph, Recipe),
    (tapped, exact): (bool, usize),
    rows: u64,
    whole: Option<Unshard>,
) -> Plan {
    let chip = Platform::preset("intel", "0xe223").expect("chip preset");
    let mut device = Device::default().on(chip).with(&recipe);
    device.knobs.parse(EXACT[exact]).expect("knob");
    let place = Place::new(Cluster::mesh(4, ZoneKind::Gpu), Parts::even(4));
    let place = place.with_moe_tp(true).with_wire(Some(DType::Bf16));
    let (own, half) = device.knobs.rank_thresholds(&device.platform.arch);
    let choice = (Some(own), Some(half), whole);
    let mut apart = Apart::cut(&graph, &[0], &device, (Some(&place), &recipe)).expect("cut");
    assert_eq!(apart.is_some(), tapped && exact == 1);
    let joined = trim(&graph, 0).expect("trim");
    let source = place.split(&joined, (&recipe.pins, &recipe.sums, &device));
    let source = source.expect("split");
    let base = coalesce_moe_sums(&source, 4);
    let [owned, split, both] = vary(&source, 0, choice);
    if let Some(apart) = &mut apart {
        apart.vary(0, choice);
    }
    let graphs = crate::anchor::graphs((&base, &owned, &split, &both), &apart, true);
    let device = place.device(device);
    let mut sizes = vec![
        (Seqs, 1),
        (Rows, rows),
        (Context, 8192),
        (Segments, 1),
        (Picks, 1),
    ];
    let g = pick_graph(graphs, &device, true, rows as usize, &mut sizes);
    sizes.retain(|(d, _)| g.dims.iter().any(|x| x.name == *d));
    let roles = [&[Role::Logits][..], &[Role::Taps][..usize::from(tapped)]].concat();
    let wants = Wants::roles(g, 0, &roles);
    let mut cache = Cache::default();
    let (plan, _) = cache
        .wanting(g, 0, wants, &sizes, &[], &device)
        .unwrap_or_else(|e| panic!("{rows} rows: {e}"));
    plan.clone()
}

/// The launches of a plan.
fn launches(plan: &Plan) -> Vec<String> {
    let name = |s: &tessera_lower::Step| {
        let slots = s.reads.iter().chain([&s.write]).chain(&s.also);
        let lens: Vec<_> = slots.map(|s| (s.len, s.form.name())).collect();
        let runs = s.launches();
        let shapes: Vec<_> = runs.iter().map(|l| l.shape).collect();
        let args = runs.iter().flat_map(|l| &l.args);
        let flags: Vec<_> = args.filter(|a| matches!(a, Arg::Value(_))).collect();
        format!("{} {lens:?} {shapes:?} {flags:?}", s.kernel.name())
    };
    plan.steps.iter().map(name).collect()
}

/// The launches of `plain` that `other` lacks.
fn missing(plain: &[String], mut other: Vec<String>) -> Vec<String> {
    let mut gone = plain.to_vec();
    gone.retain(|l| match other.iter().position(|o| o == l) {
        Some(at) => {
            other.swap_remove(at);
            false
        }
        None => true,
    });
    gone
}

/// Drafted prompt ends run every launch of plain ones.
fn same_ends(served: impl Fn(bool) -> (Graph, Recipe), rows: u64, attn: bool) {
    let whole = attn.then(|| own_whole(&Knobs::default(), "0xe223"));
    let end = |tapped, exact| launches(&plan(served(tapped), (tapped, exact), rows, whole));
    let plain = end(false, 1);
    let lacks = |exact| missing(&plain, end(true, exact));
    assert_eq!(lacks(1), Vec::<String>::new(), "{rows} rows");
    assert!(!lacks(0).is_empty(), "{rows} rows: the control matches");
}

#[test]
fn prompt_end_launches() {
    for (rows, attn) in [(17, false), (589, false), (2048, false), (2048, true)] {
        same_ends(|tapped| (model(tapped), recipe()), rows, attn);
    }
}

/// The picked row keeps its fused gates beside the taps.
#[test]
fn gated_end_launches() {
    for (rows, attn) in [
        (33, false),
        (41, false),
        (64, false),
        (96, true),
        (512, true),
    ] {
        same_ends(|tapped| (gated(tapped), gated_recipe()), rows, attn);
    }
}

/// Logits, taps and the next logits of one tapped prompt.
fn values(
    g: &Graph,
    taps: usize,
    (mut recipe, ple): (Recipe, bool),
    exact: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let rows: Vec<_> = (0..8).map(|i| row(0, i + 1, i)).collect();
    recipe.shape.parse(EXACT[exact]).expect("knob");
    let mut e = Engine::open(g.clone(), 64, &recipe, &Settings::default()).unwrap();
    e.load(&float_weights(g, 17)).unwrap();
    if ple {
        e.set_ple(PleStore::open(ple_table().1).unwrap());
    }
    e.warm(8, true).unwrap();
    let warmed = e.plans.len();
    for picks in [&[7][..], &[0, 1, 2, 3, 4, 5, 6, 7]] {
        let (head, wants) = (Head::Full(None), e.wants_full());
        let feeds = e.build_sliced_feeds(&rows, picks, head, wants, (false, false));
        assert_eq!(feeds.unwrap().0.graph.0, exact == 1 && picks.len() == 1);
    }
    let head = Head::Full(None);
    e.launch_local(&rows, &[7], head, true, false).unwrap();
    assert_eq!(e.plans.len(), warmed, "the launch lowers a new plan");
    let (logits, _, all) = e.logits_local(&rows, &[7], true, false).unwrap();
    let all = all.unwrap().into_host(e.runner(), taps).unwrap();
    let next = e.logits_local(&[row(0, 3, 8)], &[0], false, false).unwrap();
    (logits, all, next.0)
}

/// Parting keeps logits, taps and state on the host.
#[test]
fn prompt_end_values() {
    let mut cfg = qwen4_exp::Config::tiny();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (2, 64);
    cfg.stack.taps = vec![mtp_tap_layer(&cfg)];
    let g = qwen4_exp::stepper::<Moe>(&cfg);
    let taps = cfg.stack.hidden as usize;
    let of = |exact| values(&g, taps, (Recipe::default(), true), exact);
    assert_eq!(of(1), of(0));
}

/// As above for gated residuals, in f32 and in bf16.
#[test]
fn gated_end_values() {
    let mut cfg = mistral5::Config::mistral5_small();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (2, 64);
    cfg.stack.taps = vec![mistral5::mtp_tap_layer(&cfg)];
    let g = mistral5::stepper::<mistral5::Moe>(&cfg);
    let taps = cfg.stack.hidden as usize;
    for recipe in [Recipe::default(), gated_recipe()] {
        let of = |exact| values(&g, taps, (recipe.clone(), false), exact);
        assert_eq!(of(1), of(0));
    }
}
