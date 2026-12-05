//! Intel Xe2 Gated DeltaNet rules: ragged recurrence and WY prefill.

use tessera_attention::hand::{DeltaKernels, propose_delta};
use tessera_device::f32_only;
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Backend, Compute, Draft, GUESS, Keeping, Kernel, KernelRef, Launch, Needs, Read, Shape,
    Source, Step, T, Tree, sites,
};

const KERNEL: &str = include_str!("delta.kernel");
const COMMON: &str = include_str!("common.kernel");
const WY: &str = include_str!("delta_wy.kernel");
const INTEL_LACKS: &[Backend] = Backend::Intel.others();
const THREADS: usize = 128;
const WY_THREADS: usize = 512;
const WY_COLS: usize = 64;
const WY_KEY: usize = 128;

fn intel_delta(entry: &'static str) -> Source {
    Source::only(Backend::Intel, KERNEL, entry)
}

static INTEL_DELTA: DeltaKernels = DeltaKernels {
    name: "intel_delta_rows",
    source: intel_delta,
    lacks: INTEL_LACKS,
    guess: GUESS * 0.25,
    entries: ["intel_delta_dec_128", "intel_delta_128", "intel_delta_64"],
    groups: [[THREADS, 64], [THREADS, 64]],
    stages_state: true,
};

fn propose_intel_delta(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_delta(&INTEL_DELTA, tree, at)
}

tessera_device::device_rule!(INTEL_LACKS, "intel_delta", propose_intel_delta);

tessera_lower::knob_table! {
    kernel "intel_delta_wy";
    wy_min_rows = 32, knob 17..=65536;
    wy_chunk = 32, knob 1..=64;
}

/// Chunk rows a WY prefill entry specializes on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WyMode {
    Chunk16,
    Chunk32,
}

impl WyMode {
    fn entry(self) -> &'static str {
        match self {
            WyMode::Chunk16 => "intel_delta_wy16",
            WyMode::Chunk32 => "intel_delta_wy32",
        }
    }

    fn chunk(self) -> usize {
        match self {
            WyMode::Chunk16 => 16,
            WyMode::Chunk32 => 32,
        }
    }

    /// Shared bytes, matching each entry's `ocloc` `slm_size`.
    fn smem(self) -> usize {
        match self {
            WyMode::Chunk16 => 31_872,
            WyMode::Chunk32 => 48_064,
        }
    }

    fn of(chunk: usize) -> Option<Self> {
        match chunk {
            32.. => Some(WyMode::Chunk32),
            16..=31 => Some(WyMode::Chunk16),
            _ => None,
        }
    }
}

fn wy_source(mode: WyMode) -> Source {
    static CACHE: [std::sync::OnceLock<(&'static str, &'static str)>; 2] =
        [std::sync::OnceLock::new(), std::sync::OnceLock::new()];
    let slot = &CACHE[usize::from(mode == WyMode::Chunk16)];
    let (text, entry) = *slot.get_or_init(|| {
        let entry = mode.entry();
        let prefix = format!("#define WY_CH {}u\n#define WY_NAME {entry}\n", mode.chunk());
        let full = Box::leak(format!("{prefix}{COMMON}{WY}").into_boxed_str());
        (full, entry)
    });
    Source::only(Backend::Intel, text, entry)
}

/// Intel Xe2 XMX BF16 WY GDN prefill over ragged rows.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "intel_delta_wy",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * 4,
    guess = GUESS * 0.125,
    accepts = wy_accepts,
    emits = f32_only,
    needs = wy_needs(self),
    order = Order::PerConfig,
    source = wy_source(self.mode),
    launches = wy_launches,
    commit = wy_commit,
    no_spare,
)]
struct IntelDeltaWy {
    site: sites::Delta,
    keeping: Keeping,
    mode: WyMode,
}

fn wy_accepts(_: &IntelDeltaWy, input: usize, form: &dyn Stored) -> bool {
    match input {
        5 | 6 => !form.narrow(),
        _ => form.name() == "f32",
    }
}

fn wy_needs(k: &IntelDeltaWy) -> Needs {
    Needs {
        lanes: 0,
        group_bytes: k.mode.smem(),
        group_threads: WY_THREADS,
        compiler: true,
        lacks: INTEL_LACKS,
        bf16_tile: true,
        ..Needs::default()
    }
}

fn wy_launches(k: &IntelDeltaWy, step: &Step) -> Vec<Launch> {
    let d = &k.site;
    let mut args: Vec<Arg> = Vec::with_capacity(17);
    for i in 0..8 {
        args.push(step.read(i));
    }
    args.push(step.out());
    args.push(k.keeping.keep(step));
    args.push(Arg::value(&d.scale));
    args.push(Arg::count(d.seqs));
    args.push(Arg::count(d.heads));
    args.push(Arg::count(d.kv_heads));
    args.push(Arg::count(d.width));
    args.push(Arg::size(k.keeping.rows(d.rows)));
    args.push(Arg::count(usize::from(k.keeping != Keeping::Peeks)));
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: d.seqs * d.heads * d.width.div_ceil(WY_COLS),
            down: 1,
            threads: WY_THREADS,
        },
    }]
}

fn wy_commit(k: &IntelDeltaWy) -> Option<KernelRef> {
    k.keeping.twin(|keeping| IntelDeltaWy { keeping, ..*k })
}

fn propose_intel_wy(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.compute_at(at) != Compute::Bf16 {
        return None;
    }
    let site: sites::Delta = tree.site(at)?;
    if site.vector_decay
        || site.width == 0
        || site.key_width != WY_KEY
        || !site.width.is_multiple_of(WY_COLS)
        || site.kv_heads == 0
    {
        return None;
    }
    let (idx, [slots, positions]) = site.state?;
    if tree.node(at).form.name() != "f32" {
        return None;
    }
    for r in site.reads {
        if tree.node(r).form.name() != "f32" {
            return None;
        }
    }
    let target = Target {
        rows: site.rows.most() as u64,
        chip: &tree.chip,
    };
    let tune = Tune::at(&tree.knobs, target);
    if site.rows.most() < tune.wy_min_rows() {
        return None;
    }
    let mode = WyMode::of(tune.wy_chunk())?;
    let mut reads: Vec<Read> = site.reads.into_iter().map(Read::Node).collect();
    reads.extend([Read::Node(slots), Read::Node(positions), Read::Kept(idx)]);
    let kernel = IntelDeltaWy {
        site,
        keeping: tree.keeping(),
        mode,
    };
    Some(vec![Draft::new(kernel, reads, site.out())])
}

tessera_device::device_rule!(INTEL_LACKS, "intel_delta_wy", propose_intel_wy);
