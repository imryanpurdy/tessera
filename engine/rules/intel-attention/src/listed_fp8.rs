//! Intel Xe2 SIMD16 listed attention over FP8 keys (width 256).

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use tessera_attention::listed;
use tessera_graph::{Mask, Op, Order, Select, Stage};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load as Stored};
use tessera_lower::kept::Layout;
use tessera_lower::{
    Arg, Backend, Draft, Extent, GUESS, Kernel, Lanes, Launch, Load, Needs, Ops, Read, Shape,
    Source, Step, T, Term, Tree,
};

use crate::listed_split::{INTEL_LACKS, LISTED_WIDTH as WIDTH, kept_geom, killed};

tessera_lower::knob_table! {
    kernel "intel_listed_fp8";
    on = 0, knob 0..=1;
    on = 1, chip "0xe223";
    splits = 16, knob 1..=16;
    fill_rows = 65, knob 65..=8192;
    // Key blocks a DPAS thread scores. Zero keeps the fill.
    tiles = 0, knob 0..=2;
    tiles = 1, chip "0xe223";
    // 1 gives split threads keys in list order.
    order = 0, knob 0..=1;
    order = 1, chip "0xe223";
}

/// Lanes per Intel Xe2 subgroup, one listed key to each.
const LANES: usize = 16;
/// Threads per work-group.
const WARPS: usize = 8;
/// Work items per group.
pub(crate) const THREADS: usize = WARPS * LANES;
/// Most heads a thread attends with one key read.
const MOST_SHARE: usize = 4;
/// Heads a DPAS prompt group attends with one key read.
const TILE_SHARE: usize = 16;
/// Peak and mass floats per head, for every lane.
const STATE: usize = 2 * LANES;

const SOURCE: &str = concat!(
    include_str!("listed_fp8.kernel"),
    include_str!("listed_fp8_tiles.kernel")
);

/// Group memory for `share` heads and `blocks` key blocks.
pub(crate) const fn group_slm(share: usize, blocks: usize) -> usize {
    let regs = if blocks > LANES { blocks } else { LANES };
    4 * WARPS * share * LANES * regs
}

/// Group memory of a DPAS group, `near` blocks per thread.
pub(crate) const fn tiles_slm(near: usize) -> usize {
    // Per block 256 words of scores and 16 pointers.
    4 * WARPS * (near * (TILE_SHARE * LANES + 2 * LANES) + LANES)
}

/// The kernel a text is compiled for.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Part {
    Split,
    Merge,
    Fill,
    Tiles,
}

#[derive(Clone, Copy, Debug)]
struct Spec {
    len: usize,
    rows: usize,
    seqs: usize,
    queries: usize,
    keys: Extent,
    /// Most keys one row reads.
    seen: usize,
    heads: usize,
    kv_heads: usize,
    /// Heads attended by one thread.
    share: usize,
    picks: usize,
    splits: usize,
    /// Split threads take keys in list order.
    order: bool,
    /// Blocks per thread of the DPAS prompt form, or zero.
    near: usize,
    ragged: bool,
    from_list: bool,
    /// The list ranks the row's own keys.
    ranked: bool,
    scale: f32,
    window: (usize, usize),
    kept: &'static dyn Layout,
    paged: bool,
    kept_param: usize,
    page_shift: usize,
    page_mask: usize,
    q_bf16: bool,
    out_bf16: bool,
}

impl Spec {
    /// Rows times groups of heads sharing one key read.
    fn units(&self) -> usize {
        self.rows * self.heads / self.share
    }

    /// Floats of the parts the splits write.
    fn parts(&self) -> usize {
        self.units() * self.share * (STATE + self.splits * WIDTH)
    }

    fn out_name(&self) -> &'static str {
        let form = if self.out_bf16 { BF16_FORM } else { F32_FORM };
        form.name()
    }

    fn out_bytes(&self) -> usize {
        self.len * if self.out_bf16 { 2 } else { 4 }
    }

    /// Blocks of sixteen keys one prompt thread attends.
    fn blocks(&self) -> usize {
        self.picks.div_ceil(THREADS)
    }

    /// Blocks of 128 keys each split attends.
    fn rounds(&self) -> usize {
        if self.order {
            self.picks.div_ceil(self.splits * THREADS).max(1)
        } else {
            1
        }
    }

    fn defines(&self, part: Part) -> String {
        let common = format!("#define LF_SHARE {}u\n", self.share);
        let inputs = format!(
            "#define LF_PAGED {}\n#define LF_QBF {}\n#define LF_QWORDS {}u\n",
            usize::from(self.paged),
            usize::from(self.q_bf16),
            if self.q_bf16 { WIDTH / 2 } else { WIDTH },
        );
        let splits = format!("#define LF_SPLITS {}u\n", self.splits);
        let order = format!("#define LF_ORDER {}\n", u8::from(self.order));
        let rounds = format!("#define LF_ROUNDS {}u\n", self.rounds());
        let out = format!("#define LF_OBF {}\n", usize::from(self.out_bf16));
        match part {
            Part::Split => {
                format!("#define LF_BUILD_SPLIT 1\n{common}{inputs}{splits}{order}{rounds}")
            }
            Part::Merge => format!("#define LF_BUILD_MERGE 1\n{common}{splits}{order}{out}"),
            Part::Fill => format!(
                "#define LF_BUILD_FILL 1\n{common}{inputs}{out}#define LF_BLOCKS {}u\n",
                self.blocks()
            ),
            Part::Tiles => format!(
                "#define LF_BUILD_TILES 1\n{common}{inputs}{out}#define LT_NEAR {}u\n",
                self.near
            ),
        }
    }

    fn entry(&self, part: Part) -> String {
        let form = |bf16: bool| if bf16 { "bf16" } else { "f32" };
        let kept = if self.paged { "paged" } else { "dense" };
        let (q, o, h) = (form(self.q_bf16), form(self.out_bf16), self.share);
        match part {
            Part::Split => match (self.order, self.rounds()) {
                (false, _) => format!("intel_listed_fp8_split_{kept}_{q}_h{h}_s{}", self.splits),
                (true, 1) => format!("intel_listed_fp8_split_{kept}_{q}_h{h}_s{}_o", self.splits),
                (true, r) => format!(
                    "intel_listed_fp8_split_{kept}_{q}_h{h}_s{}_o{r}",
                    self.splits
                ),
            },
            Part::Merge => {
                let tag = if self.order { "_o" } else { "" };
                format!("intel_listed_fp8_merge_{o}_h{h}_s{}{tag}", self.splits)
            }
            Part::Fill => format!(
                "intel_listed_fp8_fill_{kept}_{q}_{o}_h{h}_b{}",
                self.blocks()
            ),
            Part::Tiles => format!("intel_listed_fp8_tiles_{kept}_{q}_{o}_n{}", self.near),
        }
    }

    fn source(&self, part: Part) -> Source {
        type Cache = Mutex<HashMap<String, (&'static str, &'static str)>>;
        static CACHE: OnceLock<Cache> = OnceLock::new();
        let entry = self.entry(part);
        let mut held = CACHE
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (text, entry) = *held.entry(entry.clone()).or_insert_with(|| {
            let text = format!("#define LF_ENTRY {entry}\n{}{SOURCE}", self.defines(part));
            (
                Box::leak(text.into_boxed_str()),
                Box::leak(entry.into_boxed_str()),
            )
        });
        Source::only(Backend::Intel, text, entry)
    }

    fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        match input {
            0 if self.q_bf16 => form.name() == BF16_FORM.name(),
            0 => form.name() == F32_FORM.name(),
            1 | 2 => form.name() == FP8_FORM.name(),
            3 if !self.from_list => true,
            4 | 5 if !self.ragged => true,
            _ => !form.narrow(),
        }
    }

    fn args(&self, step: &Step) -> Vec<Arg> {
        let mut args: Vec<Arg> = (0..6).map(|i| step.read(i)).collect();
        if self.paged {
            args.push(Arg::KeptHost(step.reads[1]));
            args.push(Arg::KeptHost(step.reads[2]));
            args.push(
                step.kept_for(self.kept, !self.from_list)
                    .expect("paged kept layout carries a table"),
            );
        }
        args.push(step.out());
        args.push(Arg::value(&self.scale));
        args.push(Arg::count(self.units()));
        args.push(Arg::count(self.queries));
        args.push(Arg::size(self.keys));
        let counts = [
            self.heads,
            self.kv_heads,
            self.picks,
            usize::from(self.ragged),
            usize::from(self.from_list) + usize::from(self.ranked),
            self.window.0.min(u32::MAX as usize),
            self.window.1.min(u32::MAX as usize),
            self.kept_param,
            self.page_shift,
            self.page_mask,
        ];
        args.extend(counts.into_iter().map(Arg::count));
        args
    }

    /// The load of `groups` groups attending every unit's keys.
    fn load(&self, groups: usize, written: usize, slm: usize) -> Load {
        let keys = self.seen as f64;
        let slots = self.rows.min(self.seqs.max(1)) as f64;
        let share = self.share as f64;
        let q_bytes = if self.q_bf16 { 2.0 } else { 4.0 };
        Load {
            threads: groups * THREADS,
            group: THREADS,
            // A trip takes one key and value row per thread.
            trips: (keys * self.units() as f64 / (groups * WARPS) as f64).max(1.0),
            trip: Ops {
                float: 32.0 * share,
                int: 64.0,
                loads: 2.0,
                fresh: 1.0,
                width: 16.0,
                ..Ops::default()
            },
            reads: vec![
                q_bytes * self.len as f64,
                2.0 * keys * slots * (self.kv_heads * WIDTH) as f64,
            ],
            written: written as f64,
            flight: 256.0,
            group_bytes: slm as f64,
        }
    }

    fn load_key(&self, part: Part) -> u64 {
        tessera_lower::load_key((
            (self.len, self.rows, self.seqs, self.seen),
            (self.heads, self.kv_heads, self.share),
            (self.picks, self.splits, self.near, part as usize),
            (self.q_bf16, self.out_bf16, self.order),
        ))
    }
}

fn group_needs(threads: usize, group_bytes: usize) -> Needs {
    Needs {
        lanes: Lanes::Any,
        group_bytes,
        group_threads: threads,
        compiler: true,
        lacks: INTEL_LACKS,
        ..Needs::default()
    }
}

fn split_accepts(k: &IntelListedFp8Split, input: usize, form: &dyn Stored) -> bool {
    k.0.accepts(input, form)
}

fn split_emits(_: &IntelListedFp8Split, form: &dyn Stored) -> bool {
    form.name() == F32_FORM.name()
}

fn split_load(k: &IntelListedFp8Split, _: usize) -> Option<Load> {
    let s = &k.0;
    let slm = group_slm(s.share, 0);
    Some(s.load(s.units() * s.splits, 4 * s.parts(), slm))
}

fn split_launches(k: &IntelListedFp8Split, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: k.0.args(step),
        shape: Shape::grid((k.0.units() * k.0.splits, 1), THREADS),
    }]
}

fn fill_accepts(k: &IntelListedFp8Fill, input: usize, form: &dyn Stored) -> bool {
    k.0.accepts(input, form)
}

fn fill_emits(k: &IntelListedFp8Fill, form: &dyn Stored) -> bool {
    form.name() == k.0.out_name()
}

fn fill_load(k: &IntelListedFp8Fill, _: usize) -> Option<Load> {
    let s = &k.0;
    let slm = group_slm(s.share, s.blocks());
    Some(s.load(s.units(), s.out_bytes(), slm))
}

fn fill_launches(k: &IntelListedFp8Fill, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: k.0.args(step),
        shape: Shape::grid((k.0.units(), 1), THREADS),
    }]
}

/// Instructions per listed key and row, from compiled loops.
const TILE_FLOAT: f64 = 95.0;
const TILE_INT: f64 = 115.0;

fn tiles_load(k: &IntelListedFp8Tiles, _: usize) -> Option<Load> {
    let s = &k.0;
    let mut load = s.load(s.units(), s.out_bytes(), tiles_slm(s.near));
    load.trip.float = TILE_FLOAT;
    load.trip.int = TILE_INT;
    // Scores once, values once per weight part.
    load.trip.bf16_flops = (3 * 2 * TILE_SHARE * WIDTH / LANES) as f64;
    Some(load)
}

fn tiles_accepts(k: &IntelListedFp8Tiles, input: usize, form: &dyn Stored) -> bool {
    k.0.accepts(input, form)
}

fn tiles_emits(k: &IntelListedFp8Tiles, form: &dyn Stored) -> bool {
    form.name() == k.0.out_name()
}

fn tiles_launches(k: &IntelListedFp8Tiles, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: k.0.args(step),
        shape: Shape::grid((k.0.units(), 1), THREADS),
    }]
}

fn tiles_needs(near: usize) -> Needs {
    Needs {
        bf16_tile: true,
        ..group_needs(THREADS, tiles_slm(near))
    }
}

fn merge_accepts(_: &IntelListedFp8Merge, _: usize, form: &dyn Stored) -> bool {
    !form.narrow()
}

fn merge_emits(k: &IntelListedFp8Merge, form: &dyn Stored) -> bool {
    form.name() == k.0.out_name()
}

fn merge_launches(k: &IntelListedFp8Merge, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![step.read(0), step.out(), Arg::count(k.0.units())],
        shape: Shape::grid((k.0.units(), 1), k.0.share * WIDTH / 4),
    }]
}

fn merge_load(k: &IntelListedFp8Merge, _: usize) -> Option<Load> {
    let s = &k.0;
    Some(Load {
        threads: s.len / 4,
        group: s.share * WIDTH / 4,
        trips: s.splits as f64,
        trip: Ops {
            float: 8.0,
            loads: 1.0,
            fresh: 1.0,
            width: 16.0,
            ..Ops::default()
        },
        reads: vec![4.0 * s.parts() as f64],
        written: s.out_bytes() as f64,
        flight: 256.0 * s.splits as f64,
        group_bytes: 0.0,
    })
}

/// Scores and mixes sixteen listed keys on each thread.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "intel_listed_fp8_split",
    sizes = [self.0.len, self.0.keys.most(), self.0.picks, self.0.splits],
    work = self.0.len * self.0.picks,
    guess = GUESS * 0.1,
    accepts = split_accepts,
    emits = split_emits,
    needs = group_needs(THREADS, group_slm(self.0.share, 0)),
    order = Order::PerConfig,
    source = self.0.source(Part::Split),
    launches = split_launches,
    load = split_load,
    load_key = self.0.load_key(Part::Split),
)]
struct IntelListedFp8Split(Spec);

/// Joins the splits of every row.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "intel_listed_fp8_merge",
    sizes = [self.0.len, self.0.splits],
    work = self.0.len * self.0.splits,
    guess = GUESS * 0.1,
    accepts = merge_accepts,
    emits = merge_emits,
    needs = group_needs(self.0.share * WIDTH / 4, 0),
    order = Order::PerConfig,
    source = self.0.source(Part::Merge),
    launches = merge_launches,
    load = merge_load,
    load_key = self.0.load_key(Part::Merge),
)]
struct IntelListedFp8Merge(Spec);

/// Attends each prompt row in one group.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "intel_listed_fp8_fill",
    sizes = [self.0.len, self.0.keys.most(), self.0.picks],
    work = self.0.len * self.0.picks,
    guess = GUESS * 0.1,
    accepts = fill_accepts,
    emits = fill_emits,
    needs = group_needs(THREADS, group_slm(self.0.share, self.0.blocks())),
    order = Order::PerConfig,
    source = self.0.source(Part::Fill),
    launches = fill_launches,
    load = fill_load,
    load_key = self.0.load_key(Part::Fill),
)]
struct IntelListedFp8Fill(Spec);

/// Attends a prompt row per group on matrix units.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "intel_listed_fp8_tiles",
    sizes = [self.0.len, self.0.keys.most(), self.0.picks],
    work = self.0.len * self.0.picks,
    guess = GUESS * 0.1,
    accepts = tiles_accepts,
    emits = tiles_emits,
    needs = tiles_needs(self.0.near),
    order = Order::PerConfig,
    source = self.0.source(Part::Tiles),
    launches = tiles_launches,
    load = tiles_load,
    load_key = self.0.load_key(Part::Tiles),
)]
struct IntelListedFp8Tiles(Spec);

/// Whether the list ranks each row's own causal keys.
fn ranks_keys(tree: &Tree, at: T) -> bool {
    let node = tree.node(at);
    let Term::Op(Op::Attend(a)) = &node.term else {
        return false;
    };
    let causal = a.ragged && a.mask == Mask::Causal;
    let Some(ids) = a.ids_arg().filter(|_| causal) else {
        return false;
    };
    let top = tree.node(node.args[ids]);
    if !matches!(top.term, Term::Op(Op::Select(Select::TopK { .. }))) {
        return false;
    }
    let seen = tree.node(top.args[0]);
    matches!(seen.term, Term::Stage(Stage::Causal))
        && seen.shape.last() == tree.node(node.args[1]).shape.get(1)
        && seen.args.get(1) == Some(&node.args[4])
}

/// Heads sharing a key read, and blocks per DPAS thread.
fn sharing(
    group: usize,
    tiles: usize,
    fill: bool,
    multi: bool,
    q_bf16: bool,
) -> Option<(usize, usize)> {
    if fill && tiles > 0 && q_bf16 && group.is_multiple_of(TILE_SHARE) {
        return Some((TILE_SHARE, tiles));
    }
    // Four f32 queries spill multi-block loops.
    let most = if (fill || multi) && !q_bf16 {
        2
    } else {
        MOST_SHARE
    };
    let share = [4, 2, 1].into_iter();
    let mut share = share.filter(|n| *n <= most && group.is_multiple_of(*n));
    share.next().map(|n| (n, 0))
}

/// The FP8 site and its reads. True marks prompts.
fn spec(tree: &Tree, at: T) -> Option<(Spec, [T; 6], bool)> {
    let (s, reads) = listed::site(tree, at)?;
    let plain = s.rel_win == 0 && s.bias_stride.is_none() && s.sink_mode == 0;
    if s.width != WIDTH || !plain || s.kv_heads == 0 || !s.heads.is_multiple_of(s.kv_heads) {
        return None;
    }
    let fp8 = |f: &dyn Stored| f.name() == FP8_FORM.name();
    let wide = |f: &dyn Stored| f.name() == BF16_FORM.name() || f.name() == F32_FORM.name();
    if !fp8(s.k_form) || !fp8(s.v_form) || !wide(s.q_form) || !wide(s.out_form) {
        return None;
    }
    let (paged, kept_param, page_shift, page_mask) = kept_geom(s.kept, s.context)?;
    let rows = s.len / WIDTH / s.heads;
    let tune = Tune::at(&tree.knobs, tessera_lower::plan_target(tree, rows));
    if tune.on() != 1 {
        return None;
    }
    let q_bf16 = s.q_form.name() == BF16_FORM.name();
    let fill = rows >= tune.fill_rows();
    let order = tune.order() == 1;
    let splits = tune.splits();
    let multi = !fill && order && s.picks > splits * THREADS;
    let (share, near) = sharing(s.heads / s.kv_heads, tune.tiles(), fill, multi, q_bf16)?;
    let spec = Spec {
        len: s.len,
        rows,
        seqs: s.seqs,
        queries: s.queries,
        keys: s.keys,
        seen: if s.from_list {
            s.picks.min(s.seen())
        } else {
            s.seen()
        },
        heads: s.heads,
        kv_heads: s.kv_heads,
        share,
        picks: s.picks,
        splits,
        order,
        near,
        ragged: s.ragged,
        from_list: s.from_list,
        ranked: ranks_keys(tree, at),
        scale: s.scale,
        window: s.window,
        kept: s.kept,
        paged,
        kept_param,
        page_shift,
        page_mask,
        q_bf16,
        out_bf16: s.out_form.name() == BF16_FORM.name(),
    };
    let [q, k, v, ids, slots, positions, ..] = reads;
    Some((spec, [q, k, v, ids, slots, positions], fill))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if killed() {
        return None;
    }
    let (s, reads, fill) = spec(tree, at)?;
    let reads = reads.map(Read::Node);
    if s.near > 0 {
        return Some(vec![Draft::new(IntelListedFp8Tiles(s), reads, s.len)]);
    }
    if fill {
        return Some(vec![Draft::new(IntelListedFp8Fill(s), reads, s.len)]);
    }
    // Split threads hold up to sixteen key blocks.
    let cap = if s.order { LANES } else { 1 };
    if s.picks > s.splits * THREADS * cap {
        return None;
    }
    Some(vec![
        Draft::new(IntelListedFp8Split(s), reads, s.parts()),
        Draft::new(IntelListedFp8Merge(s), [Read::Draft(0)], s.len),
    ])
}

tessera_lower::rule!("intel_listed_fp8", propose, lacks = INTEL_LACKS);
