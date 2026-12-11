//! CUDA snapshot KV compaction (1-launch <=64, 2-stage >64).

use crate::common::{CompactSpec, LOCAL, compact_drafts, match_compact, page_shift};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::{F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, ByBackend, Draft, GUESS, Kernel, Launch, Load, Shape, Source, Step, T, Tree,
};

const COMPACT_THREADS: usize = 64;
const COMPACT_SMEM: usize = 16_384;

tessera_device::device_module!(
    tree_compact_text = Cuda("tree_compact.cu", include_str!("tree_compact.cu"), LOCAL)
);

fn compact_name(stage: u8) -> &'static str {
    match stage {
        0 => "cuda_kv_compact",
        1 => "cuda_kv_compact_read",
        _ => "cuda_kv_compact_write",
    }
}

fn compact_source(stage: u8) -> Source {
    let entry = match stage {
        0 => "tree_kv_compact",
        1 => "tree_kv_compact_read",
        _ => "tree_kv_compact_write",
    };
    Source::Fixed {
        text: ByBackend::from_fn(|_| tree_compact_text()),
        entry,
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = compact_name(self.stage),
    sizes = [self.s.rows, self.s.row_bytes],
    work = self.s.rows * self.s.row_bytes * if self.stage == 0 { 2 } else { 1 },
    guess = GUESS * if self.stage == 0 { 0.10 } else { 0.12 },
    accepts = compact_accepts,
    emits = compact_emits,
    needs = needs(Backend::Cuda, if self.stage == 0 { COMPACT_SMEM } else { 0 }, COMPACT_THREADS),
    order = Order::PerConfig,
    source = compact_source(self.stage),
    launches = compact_launches,
    load = compact_load,
)]
struct CudaKvCompact {
    s: CompactSpec,
    /// 0: in-place, 1: read scratch, 2: write scratch.
    stage: u8,
}

fn compact_accepts(k: &CudaKvCompact, input: usize, form: &dyn Stored) -> bool {
    match (k.stage, input) {
        (0, 3) | (1, 2) | (2, 3) => form.name() == k.s.kept_form.name(),
        (2, 2) => form.name() == F32_FORM.name(),
        _ => !form.narrow(),
    }
}

fn compact_emits(k: &CudaKvCompact, form: &dyn Stored) -> bool {
    if k.stage == 1 {
        form.name() == F32_FORM.name()
    } else {
        !form.narrow()
    }
}

fn compact_load(k: &CudaKvCompact, _: usize) -> Option<Load> {
    let s = &k.s;
    let bytes = (s.rows * s.row_bytes) as f64;
    let blocks = if k.stage == 0 {
        s.row_bytes.div_ceil(256).max(1)
    } else {
        s.row_bytes.div_ceil(COMPACT_THREADS).max(1)
    };
    Some(Load {
        threads: blocks * COMPACT_THREADS,
        group: COMPACT_THREADS,
        trips: s.rows as f64,
        reads: vec![bytes],
        written: bytes,
        flight: 256.0,
        ..Load::default()
    })
}

fn compact_launches(k: &CudaKvCompact, step: &Step) -> Vec<Launch> {
    let s = &k.s;
    let table = step
        .kept_for(s.kept, !s.sparse)
        .unwrap_or_else(|| step.read(0));
    let mut args = match k.stage {
        1 => vec![
            step.read(0),
            step.read(1),
            step.read(2),
            Arg::KeptHost(step.reads[2]),
            step.out(),
        ],
        _ => vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            Arg::KeptHost(step.reads[3]),
            step.out(),
        ],
    };
    args.extend([
        Arg::count(s.rows),
        Arg::count(s.context),
        Arg::count(s.row_bytes),
        table,
        Arg::count(page_shift(s.kept)),
    ]);
    let across = if k.stage == 0 {
        s.row_bytes.div_ceil(256).max(1)
    } else {
        s.row_bytes.div_ceil(COMPACT_THREADS).max(1)
    };
    let shape = Shape::Grid {
        across,
        down: 1,
        threads: COMPACT_THREADS,
    };
    vec![Launch { args, shape }]
}

fn check_kv_compact(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let m = match_compact(tree, at, true)?;
    Some(Ok(compact_drafts(m, |s, stage| CudaKvCompact { s, stage })))
}

cuda_rule!("cuda_kv_compact", check = check_kv_compact);
