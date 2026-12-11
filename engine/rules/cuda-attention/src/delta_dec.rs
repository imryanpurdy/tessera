//! Coalesced CUDA Gated DeltaNet decode rule.

use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, ByBackend, Draft, GUESS, Keeping, Kernel, KernelRef, Launch, Needs, Read, Shape, Source,
    Step, T, Tree, sites,
};

const DEC_MAX_ROWS: usize = 32;
const CFG: [(usize, usize, usize, usize); 2] = [(64, 16, 1_280, 640), (256, 32, 3_072, 1_536)];

tessera_registry::knob_table! {
    kernel "cuda_delta_dec_fast";
    dec_max_rows = DEC_MAX_ROWS, knob 0..=32;
    wide_min_rows = 2, knob 1..=33;
    wide_min_rows = 1, chip "sm_121";
    groups = 8, knob 1..=24;
    v4_warps = 8, knob 2..=8;
    v4_warps = 2, chip "sm_121";
    v4_groups = 3, knob 1..=12;
    v4_groups = 4, chip "sm_121";
}

fn dec_cfg(wide: bool, v4_warps: usize) -> (usize, usize, usize, usize) {
    if !wide {
        CFG[0]
    } else {
        (
            v4_warps * 32,
            32,
            1024 + 256 * v4_warps,
            512 + 128 * v4_warps,
        )
    }
}

tessera_device::device_module!(
    delta_dec_text = Cuda("delta_dec.cu", include_str!("delta_dec.cu"), &[])
);

fn form_bf16(form: &dyn Stored) -> Option<bool> {
    let n = form.name();
    (n == BF16_FORM.name())
        .then_some(true)
        .or_else(|| (n == F32_FORM.name()).then_some(false))
}

fn dec_source(wide: bool, flags: u8, commit: bool, v4_warps: usize, groups: usize) -> Source {
    const NAMES: [&str; 8] = [
        "cuda_delta_dec128_fast",
        "cuda_delta_dec128_fast_bf16",
        "cuda_delta_dec128_v4",
        "cuda_delta_dec128_v4_bf16",
        "cuda_delta_dec128_fast_commit",
        "cuda_delta_dec128_fast_commit_bf16",
        "cuda_delta_dec128_v4_commit",
        "cuda_delta_dec128_v4_commit_bf16",
    ];
    let has_bf16 = if commit {
        (flags & 0x1e) != 0
    } else {
        flags != 0
    };
    let idx = (usize::from(commit) << 2) | (usize::from(wide) << 1) | usize::from(has_bf16);
    let mut defs = Vec::new();
    if wide {
        if v4_warps != 8 {
            defs.push(("DDEC_V4_WARPS", v4_warps));
        }
        if groups != 3 {
            defs.push(("DDEC_V4_GROUPS", groups));
        }
    } else if groups != 8 {
        defs.push(("DDEC_GROUPS", groups));
    }
    let text = tessera_device::cuda_prefixed(delta_dec_text(), defs);
    Source::Fixed {
        text: ByBackend::from_fn(move |_| text),
        entry: NAMES[idx],
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_delta_dec_fast",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * 4,
    guess = GUESS * 0.20,
    accepts = dec_accepts,
    emits = dec_emits,
    needs = dec_needs(self.wide, self.v4_warps, self.keeping == Keeping::Commits),
    order = Order::PerConfig,
    source = dec_source(self.wide, self.flags, self.keeping == Keeping::Commits, self.v4_warps, self.groups),
    launches = dec_launches,
    commit = dec_commit,
    no_spare,
)]
struct CudaDeltaDecFast {
    site: sites::Delta,
    keeping: Keeping,
    wide: bool,
    flags: u8,
    v4_warps: usize,
    groups: usize,
}

fn dec_needs(wide: bool, v4_warps: usize, commit: bool) -> Needs {
    let (threads, _, smem, c_smem) = dec_cfg(wide, v4_warps);
    needs(Backend::Cuda, if commit { c_smem } else { smem }, threads)
}

fn dec_accepts(k: &CudaDeltaDecFast, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=4 => form_bf16(form) == Some((k.flags & (1u8 << input)) != 0),
        5 | 6 => !form.narrow(),
        7 => form.name() == F32_FORM.name(),
        _ => false,
    }
}

fn dec_emits(k: &CudaDeltaDecFast, form: &dyn Stored) -> bool {
    form_bf16(form) == Some((k.flags & (1u8 << 5)) != 0)
}

fn dec_launches(k: &CudaDeltaDecFast, step: &Step) -> Vec<Launch> {
    let (s, rows) = (&k.site, k.keeping.rows(k.site.rows));
    let sf = usize::from(k.keeping != Keeping::Peeks) | (usize::from(k.flags) << 8);
    let (threads, tile_w, _, _) = dec_cfg(k.wide, k.v4_warps);
    let across = s.seqs.min(rows.most()) * s.heads * (s.width / tile_w);
    let tail = [
        step.out(),
        k.keeping.keep(step),
        Arg::value(&s.scale),
        Arg::count(s.seqs),
        Arg::count(s.heads),
        Arg::count(s.kv_heads),
        Arg::count(s.width),
        Arg::size(rows),
        Arg::count(sf),
    ];
    let args = (0..8).map(|i| step.read(i)).chain(tail).collect();
    let shape = Shape::Grid {
        across,
        down: 1,
        threads,
    };
    vec![Launch { args, shape }]
}

fn dec_commit(k: &CudaDeltaDecFast) -> Option<KernelRef> {
    k.keeping.twin(|keeping| CudaDeltaDecFast { keeping, ..*k })
}

fn propose_dec_fast(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let s: sites::Delta = tree.site(at)?;
    let ok = !s.vector_decay
        && s.key_width == 128
        && s.width >= 16
        && s.width.is_multiple_of(16)
        && s.kv_heads > 0
        && s.heads > 0
        && s.heads.is_multiple_of(s.kv_heads)
        && s.seqs > 0
        && (s.seqs >= 5 || s.heads >= 8);
    let rows = s.rows.most();
    let target = Target {
        rows: rows as u64,
        chip: &tree.chip,
    };
    let tune = Tune::at(&tree.knobs, target);
    let wide = rows >= tune.wide_min_rows() && s.width.is_multiple_of(32);
    let blocks = s
        .seqs
        .min(rows)
        .checked_mul(s.heads)?
        .checked_mul(s.width / CFG[usize::from(wide)].1)?;
    let in_bounds = ok
        && rows > 0
        && rows <= DEC_MAX_ROWS
        && blocks > 0
        && blocks.max(s.seqs) <= i32::MAX as usize
        && s.heads.max(s.width) <= u32::MAX as usize;
    let dec_max = tune.dec_max_rows();
    if !in_bounds || dec_max > DEC_MAX_ROWS || rows > dec_max {
        return None;
    }
    let v4_warps = match tune.v4_warps() {
        2 | 3 => 2,
        4..=7 => 4,
        _ => 8,
    };
    let groups = if wide {
        tune.v4_groups()
    } else {
        tune.groups()
    };
    let (idx, [slots, positions]) = s.state?;
    let mut flags = u8::from(form_bf16(tree.node(at).form)?) << 5;
    for (i, r) in s.reads.into_iter().enumerate() {
        flags |= u8::from(form_bf16(tree.node(r).form)?) << i;
    }
    let mut reads: Vec<Read> = s.reads.into_iter().map(Read::Node).collect();
    reads.extend([Read::Node(slots), Read::Node(positions), Read::Kept(idx)]);
    let k = CudaDeltaDecFast {
        site: s,
        keeping: tree.keeping(),
        wide,
        flags,
        v4_warps,
        groups,
    };
    Some(vec![Draft::new(k, reads, s.out())])
}

cuda_rule!("cuda_delta_dec_fast", propose_dec_fast);
