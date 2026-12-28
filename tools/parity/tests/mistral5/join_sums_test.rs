//! Joined sums of Mistral 5 steps over several ranks.

use tessera_engine::p2p::sum_plan;
use tessera_gpukit::backend::Backend as Gpu;
use tessera_graph::DimName::{Context, EditWords, Picks, Rows, Segments, Seqs};
use tessera_graph::{DType, DimName, Graph, Parts, PathSeg, trim, trim_taps_apart};
use tessera_graph_passes::{MoeShard, coalesce_moe_sums, shard_mode};
use tessera_interp::Tensor as T;
use tessera_lower::form::{BF16_FORM, FP8_FORM, named};
use tessera_lower::{
    Cluster, Compute, Device, PEEK, Pins, Plan, Platform, Recipe, Slot, Step, ZoneKind, lower,
};
use tessera_models::Steps;
use tessera_models::mistral5::{
    Config, Moe, mtp_tap_layer, parse_pattern, stepper, stepper_host_embed,
};
use tessera_run::{Loopback, testing::host};
use tessera_testkit::{Noise, weights};

const RANKS: u32 = 4;

/// `step`, cut over `ranks` ranks.
fn cut(step: &Graph, ranks: u32) -> Graph {
    let parts = Parts::even(ranks as usize);
    let cut = shard_mode(step, &parts, &|_, _, _, _| true, MoeShard::Tp);
    cut.unwrap().graph.wired(DType::Bf16)
}

/// The plan of `rank` out of `ranks` for `sizes`.
fn plan(g: &Graph, sizes: &[(DimName, u64)], device: &Device, (rank, ranks): (u32, u32)) -> Plan {
    let mesh = Cluster::mesh(ranks as usize, ZoneKind::Cpu);
    let device = device.clone().zoned(mesh).ranked((0..ranks).collect());
    let of = |name: DimName| name == PEEK || g.dims.iter().any(|d| d.name == name);
    let sizes: Vec<_> = sizes.iter().copied().filter(|s| of(s.0)).collect();
    lower(g, 0, &sizes, &device.as_rank(rank)).unwrap()
}

/// Each rank's plan for `rows` rows on `device`.
fn plans(g: &Graph, rows: usize, device: &Device) -> Vec<Plan> {
    let sizes = [(Seqs, 1), (Rows, rows as u64), (Context, 64)];
    let plan = |rank| plan(g, &sizes, device, (rank, RANKS));
    (0..RANKS).map(plan).collect()
}

/// The elements of each sum of `plan`.
fn sums(plan: &Plan) -> Vec<usize> {
    let sums = plan
        .steps
        .iter()
        .filter(|s| s.kernel.name() == "all_reduce");
    sums.map(|s| s.write.len).collect()
}

#[test]
fn joined_sums_match() {
    let mut c = Config::mistral5_small();
    c.stack.max_context = 64;
    let whole = stepper::<Moe>(&c);
    let (g, ws) = (cut(&whole, RANKS), weights(&whole, &mut Noise(31)));
    let (plain, mut joined) = (Device::guess(&host()), Device::guess(&host()));
    let grid = "p2p_sum:one_shot_max_bytes=393216";
    for knob in ["join_sums:on=1", "scratch:apart_rows=64", grid] {
        joined.knobs.parse(knob).unwrap();
    }
    let u = |v: Vec<u32>| T::u32(vec![v.len()], v);
    for rows in [1usize, 2, 3, 4, 8, 16, 33, 64] {
        let ids = u((0..rows as u32).map(|i| (i * 7 + 3) % 64).collect());
        let inputs = [ids, u((0..rows as u32).collect()), u(vec![0; rows])];
        let run = |device: &Device| {
            let plans = plans(&g, rows, device);
            let mut ranks = Loopback::open(&plans, &host()).unwrap();
            for (w, data) in ws.iter().enumerate() {
                ranks.load(w as u32, data.view()).unwrap();
            }
            let inputs: Vec<_> = inputs.iter().map(T::view).collect();
            (sums(&plans[0]).len(), ranks.run(&inputs).unwrap())
        };
        let ((all, want), (fewer, got)) = (run(&plain), run(&joined));
        // Two routed blocks lose one sum each.
        assert_eq!((all, fewer), (9, 7), "{rows} rows");
        assert_eq!(got, want, "{rows} rows");
    }
}

/// Six blocks of Nano, one of each kind and more.
fn nano() -> Config {
    let mut c = Config::nano(16, 4096);
    c.blocks = parse_pattern("M-*EME", None).unwrap();
    c.stack.layers = c.blocks.len() as u64;
    c
}

/// The step graph of `nano`, cut over `ranks` ranks.
fn blocks(ranks: u32) -> Graph {
    cut(&stepper::<Moe>(&nano()), ranks)
}

/// A bf16 device of `chip`.
fn on(backend: &str, chip: &str) -> Device {
    let pins = Pins::all(BF16_FORM).activations(BF16_FORM);
    let chip = Platform::preset(backend, chip).unwrap();
    Device::default().on(chip).pinned(pins)
}

#[test]
fn chip_joins_sums() {
    let g = blocks(RANKS);
    let widths = |device: &Device, rows: usize| -> Vec<usize> {
        let all: Vec<_> = plans(&g, rows, device).iter().map(sums).collect();
        assert!(all.iter().all(|s| *s == all[0]), "{rows} rows");
        all[0].iter().map(|len| len / rows).collect()
    };
    let (b70, other) = (on("intel", "0xe223"), on("cuda", "sm_121"));
    let apart = [3072, 3072, 3072, 768, 3072, 3072, 768, 3072];
    let joined = [3072, 3072, 3840, 3072, 3840, 3072];
    for rows in [1, 2, 3, 4, 8, 16, 33, 64] {
        assert_eq!(widths(&b70, rows), joined, "{rows} rows");
    }
    // Longer sums would leave the one-shot exchange.
    assert_eq!(widths(&b70, 65).len(), apart.len());
    assert_eq!(widths(&other, 1).len(), apart.len());
}

/// Whether sums join, and whether that keeps their exchange.
fn joins(g: &Graph, ranks: u32, rows: usize, knobs: &[&str]) -> (bool, bool) {
    let mut device = on("intel", "0xe223");
    for knob in knobs {
        device.knobs.parse(knob).unwrap();
    }
    let sizes = [(Seqs, 1), (Rows, rows as u64), (Context, 64)];
    let sums = sums(&plan(g, &sizes, &device, (0, ranks)));
    let (knobs, chip) = (&device.knobs, &device.platform.arch);
    let way = |width: usize| {
        let len = width * rows;
        sum_plan(knobs, chip, Gpu::Intel, ranks, len, DType::Bf16, true).0
    };
    let alike = [3072, 768].iter().all(|&part| way(part) == way(3840));
    (sums.contains(&(3840 * rows)), alike)
}

/// Joined sums take the exchange their parts would take alone.
#[test]
fn joined_sums_keep_order() {
    let [two, four, eight] = [2, 4, 8].map(blocks);
    let kept = (true, true);
    for rows in [1, 16, 33, 40, 64] {
        assert_eq!(joins(&two, 2, rows, &[]), kept, "{rows} rows");
        assert_eq!(joins(&four, 4, rows, &[]), kept, "{rows} rows");
        assert!(!joins(&eight, 8, rows, &[]).0, "{rows} rows");
    }
    // Here eight ranks would add the joined sum another way.
    assert_eq!(joins(&eight, 8, 40, &[]), (false, false));
    // The smaller of both limits counts, for the same reason.
    let short = ["join_sums:max_bytes=393216"];
    assert!(!joins(&four, 4, 64, &short).0);
    let short = ["p2p_sum:one_shot_max_bytes=393216"];
    assert_eq!(joins(&four, 4, 64, &short), (false, false));
    let low = ["p2p_sum:one_shot_max_bytes=16384"];
    assert_eq!(joins(&four, 4, 2, &low), kept);
    assert_eq!(joins(&four, 4, 3, &low), (false, false));
}

/// A served step's work on its rows.
#[derive(Clone, Copy, Debug)]
enum Kind {
    Decode,
    /// Drafts wait in spares until a commit.
    Check,
    PromptEnd,
    /// A prompt end whose drafter reads every row.
    TappedEnd,
}

impl Kind {
    /// `nano`'s graph for this step, on one card.
    fn whole(self) -> Graph {
        let mut c = nano();
        c.stack.steps = Steps::Masked;
        if matches!(self, Kind::Check | Kind::TappedEnd) {
            c.stack.taps = vec![mtp_tap_layer(&c)];
        }
        let whole = stepper_host_embed::<Moe>(&c);
        let step = match self {
            Kind::TappedEnd => trim_taps_apart(&whole, 0),
            _ => trim(&whole, 0),
        };
        step.unwrap()
    }

    fn sizes(self, rows: u64) -> Vec<(DimName, u64)> {
        let (picks, peek) = match self {
            Kind::Decode => (rows, None),
            Kind::Check => (rows, Some((PEEK, 1))),
            Kind::PromptEnd | Kind::TappedEnd => (1, None),
        };
        let sizes = [(Seqs, 16), (Rows, rows), (Context, 1024), (Segments, 1)];
        let more = [(Picks, picks), (EditWords, 0)];
        sizes.into_iter().chain(more).chain(peek).collect()
    }
}

/// A served device: MXFP4 experts, MXFP8 matmuls, FP8 KV.
fn served(whole: &Graph) -> Device {
    let mut pins = Pins::all(BF16_FORM);
    for w in &whole.weights {
        let axes = w.ty.shape.0.iter();
        let shape = axes.map(|d| d.value(&whole.dims, &|_| None).unwrap());
        let path = PathSeg::dotted(&w.path);
        let form = match shape.collect::<Vec<_>>()[..] {
            [_, _, _] => "mxfp4",
            [_, _] if path.contains("router") => continue,
            [r, c] if r % 16 == 0 && c % 32 == 0 && c >= 256 => "mxfp8",
            _ => continue,
        };
        pins = pins.pin(&path, named(form).unwrap());
    }
    let mut recipe = Recipe {
        pins: pins.activations(BF16_FORM).kept(FP8_FORM),
        compute: Compute::Bf16,
        ..Recipe::default()
    };
    recipe.settle();
    let chip = Platform::preset("intel", "0xe223").unwrap();
    Device::default().on(chip).with(&recipe)
}

/// Launches that write scratch their span used before.
fn clashes(plan: &Plan) -> usize {
    let kept = |a: Slot| plan.kept.iter().any(|(_, k)| k.buffer == a.buffer);
    let apart = |a: Slot, b: Slot| a.offset + a.bytes() <= b.offset;
    let hit = |a: Slot, b: Slot| a.buffer == b.buffer && !apart(a, b) && !apart(b, a);
    let writes = |s: &Step| -> Vec<Slot> { s.also.iter().copied().chain([s.write]).collect() };
    let clash = |early: &Step, late: &Step| {
        let over = |a: Slot| !kept(a) && writes(late).iter().any(|&w| hit(w, a));
        // Who reads what it overwrites waits anyway.
        let blind = |a: Slot| over(a) && !late.reads.iter().any(|&r| hit(r, a));
        early.reads.iter().any(|&r| over(r)) || writes(early).into_iter().any(blind)
    };
    let steps = &plan.steps[plan.forward()];
    let count = |s: &[Step]| {
        let late = |i: &usize| s[..*i].iter().any(|early| clash(early, &s[*i]));
        (0..s.len()).filter(late).count()
    };
    steps.split(|s| s.kernel.crosses()).map(count).sum()
}

#[test]
fn freed_scratch_waits() {
    let mut early = Vec::new();
    for kind in [Kind::Decode, Kind::Check, Kind::PromptEnd, Kind::TappedEnd] {
        let whole = kind.whole();
        let g = coalesce_moe_sums(&cut(&whole, RANKS), RANKS as usize);
        for (form, device) in [("bf16", on("intel", "0xe223")), ("mxfp", served(&whole))] {
            let of = |rows, rank| clashes(&plan(&g, &kind.sizes(rows), &device, (rank, RANKS)));
            for rows in 1..=64 {
                let rank = rows as u32 % RANKS;
                let clashes = of(rows, rank);
                let step = format!("{kind:?} {form}, {rows} rows, rank {rank}: {clashes}");
                early.extend((clashes > 0).then_some(step));
            }
            // Launches of more rows never overlap.
            assert!(of(65, 0) > 0, "{kind:?}");
        }
    }
    assert!(early.is_empty(), "{early:#?}");
}
