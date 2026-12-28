//! Owned attention staging: probe shapes, admission and fallbacks.

use crate::probe::launch_of;
use crate::recipe::ring_chunk;
use crate::variants::{
    Buckets, Variant, bucket_ranks, build_owned, build_split, graph_row_cap, own_thresholds,
    pick_graph, row_bucket_capped,
};
use tessera_engine_hooks::{Error, Row};
use tessera_engine_settings::FAST_MAX_ROWS;
use tessera_graph::DimName::{Context, Picks, Rows, Segments};
use tessera_graph::{Graph, Role};
use tessera_graph_passes::{Shared, Unshard};
use tessera_lower::module::Target;
use tessera_lower::{Cache, Device, Plan, Wants};
use tessera_run::{PlanSpec, Run, sizer, wanting_batch};

/// Maximum probe plans lowered at once.
const PROBE_BATCH: usize = 32;

/// Prefill/verify row bounds and reserve bytes for staging admission.
fn probe_shapes(
    g: &Graph,
    full: usize,
    (slots, context): (usize, usize),
    device: &Device,
) -> ((usize, usize), (u64, u64)) {
    let chip = &device.platform.arch;
    let at = |r, name| {
        device.knobs.at(
            "batch",
            name,
            &Target {
                rows: r as u64,
                chip,
            },
        )
    };
    let max_k = |name| (0..=slots).filter_map(|r| at(r, name)).max().unwrap_or(0);
    let batch = (0..=slots)
        .map(|r| {
            let rows = at(r, "rows").unwrap_or(FAST_MAX_ROWS);
            let fold = at(r, "tail_fold").unwrap_or(25);
            let hi = rows.saturating_add(rows.saturating_mul(fold) / 100);
            rows.max(hi.min(FAST_MAX_ROWS))
        })
        .max()
        .unwrap_or(FAST_MAX_ROWS);
    let tapped = g.entries[full].outputs.iter().any(|o| o.role == Role::Taps);
    let verify = match max_k("verify_rows") {
        0 if tapped => slots.saturating_mul(65),
        0 => slots,
        kv => kv,
    };
    let reserve = (max_k("reserve_mib") as u64).saturating_mul(1 << 20);
    let held_reserve = (max_k("held_mib") as u64).saturating_mul(1 << 20);
    let ranks = bucket_ranks(device);
    let cap = graph_row_cap(g, slots, context, ring_chunk(g, &device.knobs));
    let bucket_clamped = |raw: usize| {
        let clamped = raw.clamp(1, cap.max(1));
        let bucket = row_bucket_capped(clamped, ranks, cap);
        if bucket <= cap { bucket } else { clamped }
    };
    let prefill = bucket_clamped(batch.max(max_k("probe_rows")));
    ((prefill, bucket_clamped(verify)), (reserve, held_reserve))
}

/// Ways to keep weights whole on `device`, most memory first.
fn ways(device: &Device) -> Vec<Unshard> {
    let all = tessera_engine_hooks::own_whole(&device.knobs, &device.platform.arch);
    let more = all.shared > Shared::Pairs || all.turn;
    let less = Unshard {
        shared: Shared::Off,
        turn: false,
        ..all
    };
    let less = more.then_some(less);
    [Some(all), less].into_iter().flatten().collect()
}

/// Whether `g` keeps weights whole that `base` splits.
fn keeps_more(g: &Graph, base: &Graph) -> bool {
    let mut pairs = g.weights.iter().zip(&base.weights);
    pairs.any(|(w, b)| w.ty.placement != b.ty.placement)
}

/// The least rows from `min` that every rank shares evenly.
fn first_rows(device: &Device, min: usize) -> Option<usize> {
    let p = device.division();
    let ranks = p.ranks();
    let rows = min.max(ranks).next_multiple_of(ranks.max(1));
    let each = if ranks > 1 { p.rows(rows, 0).1 } else { 0 };
    let even = each > 0 && (1..ranks).all(|k| p.rows(rows, k).1 == each);
    (min > 0 && even).then_some(rows)
}

/// `n` rows over every slot, at the end of `context`.
fn full_rows(n: usize, slots: usize, context: usize) -> Vec<Row> {
    let position = context.saturating_sub(1) as u32;
    let row = |i: usize| Row {
        slot: (i % slots.max(1)) as u32,
        token: 0,
        position,
    };
    (0..n).map(row).collect()
}

/// Row buckets of a device up to a cap.
type Sizing = fn(&Device, usize) -> Buckets;

/// The least owned launch of `g`, naming its whole weights.
fn seed_plan(
    (g, base): (&Graph, &Graph),
    full: usize,
    (slots, context, r0): (usize, usize, usize),
    device: &Device,
    buckets: Sizing,
) -> Option<Plan> {
    let cap = graph_row_cap(g, slots, context, ring_chunk(g, &device.knobs));
    let rows = full_rows(r0, slots, context);
    let (mut sizes, _) = launch_of(&rows, &[0], slots, context, buckets(device, cap));
    crate::add_frame_dim(base, &mut sizes);
    sizes.iter_mut().for_each(|(k, v)| match *k {
        Rows => *v = r0 as u64,
        Picks => *v = (*v).min(r0 as u64),
        _ => {}
    });
    let (device, upto) = (device.clone().with_kept_alloc(None), &[Context, Segments]);
    let mut cache = Cache::default();
    let plan = cache.wanting(g, full, Wants::ALL, &sizes, upto, &device);
    plan.ok().map(|(p, _)| p.clone())
}

/// Stages (or defers) the whole weights of `rung` that fit.
fn stage_owned(
    (runtime_base, base, split): (&Graph, &Graph, &Variant),
    rung: &Rung,
    full: usize,
    (slots, context, r0): (usize, usize, usize),
    device: &Device,
    runner: &mut dyn Run,
    buckets: Sizing,
) -> Result<Option<(Option<Plan>, u64)>, Error> {
    let defer = !runner.device().contains("sizing");
    let Some(g) = rung.owned.as_ref().map(|v| &v.graph) else {
        return Ok(None);
    };
    // Probe full KV capacity without initial dynamic-pool capping.
    let probe_dev = device.clone().with_kept_alloc(None);
    let stateful = g.nodes.iter().any(|n| n.op.recurrent()) || ring_chunk(g, &device.knobs) > 0;
    let ((prefill, verify), reserve) = probe_shapes(g, full, (slots, context), device);
    let hi = prefill.max(verify);
    if hi < r0 {
        return Ok(None);
    }
    let upto = &[Context, Segments];
    let bctx = buckets(
        device,
        graph_row_cap(g, slots, context, ring_chunk(g, &device.knobs)),
    );
    let sizes_for = |rows: &[Row], picks: &[u32]| {
        let (mut sizes, _) = launch_of(rows, picks, slots, context, bctx);
        crate::add_frame_dim(base, &mut sizes);
        sizes
    };
    let at = (slots, context, r0);
    let Some(plan) = seed_plan((g, base), full, at, device, buckets) else {
        return Ok(None);
    };
    let delta = if runner.held().total() > 0 {
        runner.held().stage_delta(&plan)
    } else {
        sizer::stage_plan_delta(runner.plan(), &plan)
    };
    let stats = (
        delta,
        sizer::largest_full_weight(base, runner.plan(), &plan, device.division().ranks()),
    );
    let (mut high, mut need) = ([0u64; 5], 0u64);
    let mut admit = |p: &Plan| {
        let pp = sizer::plan_parts(p);
        high = std::array::from_fn(|i| high[i].max(pp[i + 1]));
        let Some(n) = sizer::stage_fits(runner, stats, high, reserve) else {
            return false;
        };
        need = need.max(n);
        true
    };
    if !admit(&plan) {
        return Ok(None);
    }
    let variants = (runtime_base, &rung.owned, split, &rung.split_owned);
    let fb_variants = (runtime_base, &None, split, &None);
    let mut probes = Vec::new();
    let mut r = 1usize;
    while r <= hi {
        let filled = bctx.rows(r);
        r = filled.saturating_add(1);
        let picks: Vec<u32> = (0..filled.min(verify.max(slots).max(1)) as u32).collect();
        let rows = full_rows(filled, slots, context);
        let peeks = stateful && filled <= bctx.rows(verify);
        for peek in [false, true].into_iter().filter(|&p| !p || peeks) {
            let sized = || {
                let mut sizes = sizes_for(&rows, &picks);
                sizes.extend(peek.then_some((tessera_lower::PEEK, 1)));
                sizes
            };
            let mut sizes = sized();
            let gr = pick_graph(variants, device, !peek, filled, &mut sizes);
            // Agreed threshold can rise, falling back to base or split.
            let mut fb_sz = sized();
            let fb_gr = pick_graph(fb_variants, device, !peek, filled, &mut fb_sz);
            let fell = (!std::ptr::eq(fb_gr, gr)).then_some((fb_gr, fb_sz));
            for (gr, sz) in [(gr, sizes)].into_iter().chain(fell) {
                probes.push(PlanSpec::new(gr, full, Wants::ALL, sz, upto));
            }
        }
    }
    for some in probes.chunks(PROBE_BATCH) {
        let plans = wanting_batch(&mut Cache::default(), some, &probe_dev);
        if !plans.iter().all(|p| p.as_ref().is_ok_and(|p| admit(p))) {
            return Ok(None);
        }
    }
    let staged = match defer {
        true => runner.base().validate_stage(&plan),
        false => runner.stage_weights(&plan),
    };
    match staged {
        Ok(()) => {
            let host_need = need.saturating_sub(runner.held().total());
            Ok(Some((defer.then_some(plan), host_need)))
        }
        Err(tessera_run::Error::OverBudget { .. } | tessera_run::Error::Gpu(_)) => Ok(None),
        Err(e) => Err(e.into()),
    }
}

/// Least rows for ownership and splits, and weights kept whole.
pub type Choice = (Option<usize>, Option<usize>, Option<Unshard>);

/// The owned, split and split-owned forms of `source`.
pub fn vary(source: &Graph, full: usize, (own, half, whole): Choice) -> [Variant; 3] {
    let owned = own.and_then(|m| build_owned(source, m, whole));
    let split = half.and_then(|m| build_split(source, full, m));
    let both = split.as_ref().filter(|_| owned.is_some());
    let split_owned = both.and_then(|v| build_owned(&v.graph, v.min, whole));
    [owned, split, split_owned]
}

/// Owned graphs, and the weights they keep whole.
#[derive(Default)]
pub struct Rung {
    /// Weights whole beyond the base graph's, if any.
    pub whole: Option<Unshard>,
    pub owned: Variant,
    pub split_owned: Variant,
    /// The plan whose whole weights still have to load.
    pub pending: Option<Plan>,
}

/// Owned forms of `source`, from most extra memory to none.
fn rungs(source: &Graph, split: &Variant, min: usize, device: &Device) -> Vec<Rung> {
    let mut out = Vec::new();
    for way in ways(device).into_iter().map(Some).chain([None]) {
        let owned = build_owned(source, min, way);
        if way.is_some() && owned.is_none() {
            continue;
        }
        let more = owned.as_ref();
        let more = more.is_some_and(|v| keeps_more(&v.graph, source));
        let whole = way.filter(|_| more);
        let both = split.as_ref().filter(|_| owned.is_some());
        let split_owned = both.and_then(|v| build_owned(&v.graph, v.min, whole));
        out.push(Rung {
            whole,
            owned,
            split_owned,
            pending: None,
        });
        if !more {
            break;
        }
    }
    out
}

/// The forms a rank has room for, until all agree.
#[derive(Default)]
pub struct Ladder {
    pub host_need: u64,
    /// The plan whose whole weights the graphs in use need.
    pub pending: Option<Plan>,
    /// Lesser forms, the next one first.
    pub lower: Vec<Rung>,
    /// How many forms have whole weights.
    pub ways: usize,
}

/// Split and owned variants, and lesser forms to agree on.
#[derive(Default)]
pub struct Ranked {
    pub split: Variant,
    pub owned: Variant,
    pub split_owned: Variant,
    pub owned_sync: Option<Ladder>,
    /// Weights the owned graphs keep whole.
    pub whole: Option<Unshard>,
}

/// Builds the split and owned variants and stages owned weights.
pub fn stage_ranked(
    (graph, own_src): (&Graph, &Graph),
    full: usize,
    (slots, context): (usize, usize),
    device: &Device,
    runner: &mut dyn Run,
    buckets: Sizing,
) -> Result<Ranked, Error> {
    // Read once, before any owned graph.
    tessera_graph_passes::set_own_sketch(device.knobs.own_sketch(), device.knobs.own_sketch_bare());
    let (own_rows, split_rows) = own_thresholds(device);
    let split = build_split(own_src, full, split_rows);
    let mut lower = rungs(own_src, &split, own_rows, device).into_iter();
    let ways = lower.len() - 1;
    let first = first_rows(device, own_rows);
    let (mut best, mut ladder) = (Rung::default(), Ladder::default());
    for rung in lower.by_ref() {
        let room = match first.filter(|_| rung.whole.is_some()) {
            Some(r0) => {
                let (graphs, at) = ((graph, own_src, &split), (slots, context, r0));
                stage_owned(graphs, &rung, full, at, device, runner, buckets)?
            }
            None => rung.whole.is_none().then_some((None, 0)),
        };
        if let Some(room) = room {
            ((ladder.pending, ladder.host_need), best) = (room, rung);
            break;
        }
    }
    let planned = |mut rung: Rung| {
        let more = rung.owned.as_ref().filter(|_| rung.whole.is_some());
        rung.pending = first.zip(more).and_then(|(r0, v)| {
            let at = (slots, context, r0);
            seed_plan((&v.graph, own_src), full, at, device, buckets)
        });
        (rung.whole.is_none() || rung.pending.is_some()).then_some(rung)
    };
    let left = lower.len();
    ladder.lower = lower.filter_map(planned).collect();
    ladder.ways = first.map_or(0, |_| ways + ladder.lower.len() - left);
    Ok(Ranked {
        split,
        owned: best.owned,
        split_owned: best.split_owned,
        owned_sync: (ways > 0).then_some(ladder),
        whole: best.whole,
    })
}
