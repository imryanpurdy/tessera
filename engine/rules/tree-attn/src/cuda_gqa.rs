//! CUDA tree-topology GQA/MHA attention (head_dim <= 256, sinks, split-K, F32/BF16/FP8).

use crate::common::{
    AttendSpec, LOCAL, TreeAttendSite, io_match, match_tree_attend, split_count, tree_tune,
    wave_splits,
};
use crate::cuda_mla::attend_drafts;
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, ByBackend, Draft, GUESS, Kernel, Launch, Load, Ops, Shape, Source, Step, T, Tree,
};

const GQA_THREADS: usize = 128;

tessera_device::device_module!(
    tree_gqa_text = Cuda("tree_gqa.cu", include_str!("tree_gqa.cu"), LOCAL)
);

fn gqa_entry(kv_name: &str) -> Option<&'static str> {
    match kv_name {
        "fp8" => Some("tree_gqa_attend_fp8"),
        "bf16" => Some("tree_gqa_attend_bf16"),
        "f32" => Some("tree_gqa_attend_f32"),
        _ => None,
    }
}

fn gqa_source(entry: &'static str, min_blocks: Option<usize>) -> Source {
    let text = tessera_device::cuda_prefixed(
        tree_gqa_text(),
        min_blocks.map(|v| ("TREE_GQA_MIN_BLOCKS", v)),
    );
    Source::Fixed {
        text: ByBackend::from_fn(move |_| text),
        entry,
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_tree_gqa_attend",
    sizes = [self.s.rows, self.s.heads, self.s.k_dim, self.s.out_dim],
    work = self.s.rows * self.s.heads * self.s.keys.most() * self.s.k_dim,
    guess = GUESS * 0.18,
    accepts = gqa_accepts,
    emits = gqa_emits,
    needs = needs(Backend::Cuda, 0, GQA_THREADS),
    order = Order::PerConfig,
    source = gqa_source(self.s.entry, self.s.min_blocks),
    launches = gqa_launches,
    load = gqa_load,
    load_key = self.s.load_key(self.kv_heads),
)]
struct CudaTreeGqaAttend {
    s: AttendSpec,
    kv_heads: usize,
}

fn gqa_accepts(k: &CudaTreeGqaAttend, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match(k.s.q_bf16, form),
        1 | 2 => form.name() == k.s.kv_form.name(),
        6 => io_match(k.s.sink_bf16, form),
        _ => !form.narrow(),
    }
}

fn gqa_emits(k: &CudaTreeGqaAttend, form: &dyn Stored) -> bool {
    k.s.emits(form)
}

fn gqa_load(k: &CudaTreeGqaAttend, _: usize) -> Option<Load> {
    let s = &k.s;
    let across = s.rows * s.heads.div_ceil(4);
    let kv_rows = s.kv_rows();
    let kv_bytes = s
        .kv_form
        .bytes(k.kv_heads * kv_rows * (s.k_dim + s.out_dim)) as f64;
    let trips = (kv_rows / s.splits.max(1)).max(1) as f64;
    Some(s.load(across, GQA_THREADS, trips, Ops::default(), kv_bytes))
}

fn gqa_launches(k: &CudaTreeGqaAttend, step: &Step) -> Vec<Launch> {
    let s = &k.s;
    let across = s.rows * s.heads.div_ceil(4);
    let table = step
        .kept_for(s.kept, !s.sparse)
        .unwrap_or_else(|| step.read(4));
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        Arg::KeptHost(step.reads[1]),
        Arg::KeptHost(step.reads[2]),
        step.read(3),
        step.read(4),
        step.read(5),
        step.read(6),
        step.read(7),
        step.out(),
        Arg::value(&s.scale),
        Arg::count(s.rows),
        Arg::size(s.keys),
        Arg::count(s.context),
        Arg::count(s.heads),
        Arg::count(k.kv_heads),
        Arg::count(s.k_dim),
        Arg::count(s.out_dim),
    ];
    s.push_tail_args(&mut args, table);
    let shape = Shape::Grid {
        across,
        down: s.splits,
        threads: GQA_THREADS,
    };
    vec![Launch { args, shape }]
}

fn check_tree_gqa(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let s: TreeAttendSite = match_tree_attend(tree, at, false)?;
    if s.k_dim > 256 || s.v_dim > 256 || s.k_form.name() != s.v_form.name() {
        return None;
    }
    let entry = gqa_entry(s.k_form.name())?;
    let keys_hint = if s.ids.is_some() {
        s.picks
    } else {
        s.keys.most()
    };
    let tune = tree_tune(tree, s.rows);
    let splits = {
        let w = tune.gqa_split_wave();
        if w > 0 {
            wave_splits(
                s.rows * s.heads.div_ceil(4),
                keys_hint,
                w,
                tune.split_cap(),
                tune.split_min_keys(),
            )
        } else {
            split_count(s.rows, s.heads, keys_hint, 4)
        }
    };
    let spec = AttendSpec::from_site(&s, s.v_dim, splits, entry, tune.gqa_min_blocks())?;
    let ids = s.ids.unwrap_or(s.slots);
    let sinks = s.sinks.unwrap_or(s.q);
    let reads = [s.q, s.k, s.v, ids, s.slots, s.positions, sinks, s.tree_meta];
    let attend = CudaTreeGqaAttend {
        s: spec,
        kv_heads: s.kv_heads,
    };
    Some(Ok(attend_drafts(attend, reads, &spec)))
}

cuda_rule!("cuda_tree_gqa", check = check_tree_gqa);
