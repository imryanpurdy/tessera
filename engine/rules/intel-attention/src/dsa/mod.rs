//! Intel Xe2 sparse-attention picks from a small score table.

use std::sync::OnceLock;
use tessera_attention::indexer::{Sizes, find_site};
use tessera_graph::{Op, Order};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::sites::Top;
use tessera_lower::{
    Arg, Backend, Draft, Kernel, Lanes, Launch, Load, Needs, Ops, Shape, Source, Step, T, Tree,
};

tessera_lower::knob_table! {
    kernel "dsa_pick";
    on = 0, knob 0..=1;
    // Serves by default on the `0xe223` chip only.
    on = 1, chip "0xe223";
    // MiB of scores held at once.
    table_mb = 32, knob 1..=1024;
    // Keys one subgroup scores, in steps of 16.
    tile = 32, knob 16..=1024;
    // Rows one group scores against the same keys.
    share, knob 1..=16, dynamic;
    // Slices up to this many rows use full-size groups.
    wide_rows = 96, knob 0..=4096;
    // Keys sampled to skip those no pick needs, 0 for none.
    probe = 0, knob 0..=65536;
    probe = 2048, chip "0xe223";
}

const SOURCE: &str = concat!(include_str!("score.kernel"), include_str!("select.kernel"));
const INTEL_LACKS: &[Backend] = Backend::Intel.others();
/// Runtime kill switch restoring the generic score and top-k.
pub(crate) const DSA_KILL: &str = "TESSERA_DISABLE_DSA_PICK";

const HEADS: usize = 4;
const DIM: usize = 128;
/// Keys per table block.
const BLOCK: usize = 128;
const LANES: usize = 16;
const THREADS: usize = 256;
const WIDE_THREADS: usize = 1024;
/// Scoring groups that fill every hardware thread.
const FULL: usize = 128;
/// Bytes per dimension of the queries one group stages.
const STAGED: usize = 32;
/// Exact `ocloc` `slm_size`.
pub(crate) const PICK_SLM: usize = 16_896;
/// Picks fit 12 bits, equal scores 20.
const MOST_PICKS: usize = 4095;
const MOST_KEYS: usize = (1 << 20) - 1;

/// One layer's pick over kept index keys.
#[derive(Clone, Copy, Debug)]
struct PickSite {
    sizes: Sizes,
    keep: usize,
    /// Rows of one slice of the table.
    slice: usize,
    share: usize,
    tile: usize,
    /// Most rows of a slice that picks with full-size groups.
    wide: usize,
    /// Keys sampled for a lower bound of the picks.
    probe: usize,
}

impl PickSite {
    fn width(&self) -> usize {
        self.sizes.out_keys()
    }

    /// Table entries of one row.
    fn stride(&self) -> usize {
        self.width().next_multiple_of(BLOCK)
    }

    /// Groups one set of rows needs to reach every key.
    fn across(&self) -> usize {
        across(self.width(), self.tile)
    }

    /// Threads of a picking group, given a slice's rows.
    fn picking(&self, count: usize) -> usize {
        // Short slices would leave hardware threads idle.
        if count <= self.wide {
            WIDE_THREADS
        } else {
            THREADS
        }
    }

    /// Threads of the shortest slice's groups, the largest.
    fn most_threads(&self) -> usize {
        self.picking((self.sizes.rows - 1) % self.slice + 1)
    }

    /// Pages per slot and page bits, or rows and zero.
    fn paging(&self) -> [usize; 2] {
        let context = self.sizes.context;
        match self.sizes.kept.page() {
            Some(page) => [context.div_ceil(page), page.trailing_zeros() as usize],
            None => [context, 0],
        }
    }

    /// Times each key is read, by rows sharing one slot.
    fn key_reads(&self) -> usize {
        let rows = self.sizes.rows;
        rows.div_ceil(self.share).max(rows.min(self.sizes.seqs))
    }
}

fn across(width: usize, tile: usize) -> usize {
    width.div_ceil(tile * THREADS / LANES)
}

/// Bytes per element of a plain form, if scored natively.
fn width_of(form: &dyn Stored) -> Option<usize> {
    match form.name() {
        "fp8" => Some(1),
        "bf16" => Some(2),
        "f32" => Some(4),
        _ => None,
    }
}

/// The kernel text for forms that `served` lets through.
fn pick_source(s: &Sizes) -> Source {
    static CACHE: [OnceLock<&str>; 8] = [const { OnceLock::new() }; 8];
    let [key, query, weight] = [s.k_form, s.q_form, s.w_form].map(|f| width_of(f).unwrap_or(4));
    let slot = key / 2 + 2 * (query / 4) + 4 * (weight / 4);
    let text = *CACHE[slot].get_or_init(|| {
        let head = format!(
            "#define DSA_KEY {key}\n#define DSA_QUERY {query}\n#define DSA_WEIGHT {weight}\n"
        );
        Box::leak(format!("{head}{SOURCE}").into_boxed_str())
    });
    Source::only(Backend::Intel, text, "dsa_pick")
}

/// Best kept rows of each query row, lowest position first.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "dsa_pick",
    sizes = [self.0.sizes.rows, self.0.width(), self.0.keep],
    work = self.0.sizes.rows * self.0.width() * HEADS * DIM,
    accepts = self.0.sizes.accepts(input, form),
    emits = matches!(form.name(), "u32"),
    needs = pick_needs(self.0.most_threads()),
    order = Order::PerConfig,
    source = pick_source(&self.0.sizes),
    launches = pick_launches,
    load = pick_load,
)]
struct IntelDsaPick(PickSite);

fn pick_needs(threads: usize) -> Needs {
    Needs {
        lanes: Lanes::Any,
        group_bytes: PICK_SLM,
        group_threads: threads,
        compiler: true,
        bf16_tile: true,
        lacks: INTEL_LACKS,
        ..Needs::default()
    }
}

/// Instructions of the compiled loops, per lane.
const ROW_STEPS: f64 = 35.0;
const KEY_STEPS: f64 = 546.0;
const PASS_STEPS: f64 = 6.0;
/// Reads of the table: two counts, marks, picks.
const PASSES: f64 = 4.0;

fn pick_load(k: &IntelDsaPick, _: usize) -> Option<Load> {
    let p = &k.0;
    let s = &p.sizes;
    let rows = p.sizes.rows;
    let scores = (rows * p.width()) as f64;
    let reads = p.key_reads() as f64;
    let key_bytes = s.k_form.bytes(p.width() * DIM) as f64;
    let groups = rows.div_ceil(p.share) * p.across();
    let threads = groups * THREADS;
    let loads = KEY_STEPS * reads / rows as f64;
    Some(Load {
        threads,
        group: THREADS,
        trips: scores / threads as f64,
        trip: Ops {
            float: ROW_STEPS + loads + PASSES * PASS_STEPS,
            bf16_flops: (2 * HEADS * DIM) as f64,
            ..Ops::default()
        },
        reads: vec![key_bytes * reads, 4.0 * scores * PASSES],
        written: 4.0 * (scores + (rows * p.keep) as f64),
        flight: 512.0,
        group_bytes: PICK_SLM as f64,
    })
}

/// A scoring and a picking launch per slice of rows.
fn pick_launches(k: &IntelDsaPick, step: &Step) -> Vec<Launch> {
    let p = &k.0;
    let s = &p.sizes;
    let table = step.kept_for(s.kept, true);
    let mut buffers: Vec<Arg> = (0..5).map(|i| step.read(i)).collect();
    // A dense cache has no table and no host pages.
    buffers.push(table.unwrap_or_else(|| step.read(3)));
    buffers.push(match s.kept.page() {
        Some(_) => Arg::KeptHost(step.reads[1]),
        None => step.read(1),
    });
    buffers.extend([step.out(), step.out_at(1)]);
    let [span, shift] = p.paging();
    let mut launches = Vec::new();
    for first in (0..s.rows).step_by(p.slice) {
        let count = p.slice.min(s.rows - first);
        let grids = [
            (count.div_ceil(p.share) * p.across(), THREADS),
            (count, p.picking(count)),
        ];
        for (mode, (groups, threads)) in grids.into_iter().enumerate() {
            let mut args = buffers.clone();
            args.push(Arg::size(s.keys));
            args.extend(
                [
                    p.width(),
                    first,
                    count,
                    p.share,
                    p.tile,
                    p.stride(),
                    p.keep,
                    p.width(),
                    usize::from(s.masked),
                    span,
                    shift,
                    p.probe,
                    mode,
                ]
                .map(Arg::count),
            );
            launches.push(Launch {
                args,
                shape: Shape::grid((groups, 1), threads),
            });
        }
    }
    launches
}

/// Whether the kernel text reads this site's shapes and forms.
fn served(s: &Sizes, top: &Top) -> bool {
    let paged = match s.kept.page() {
        Some(page) => page.is_power_of_two() && page.is_multiple_of(LANES),
        None => s.kept.name() == "dense",
    };
    // The generic kernel serves F32 keys. DPAS drops their bits.
    let forms = [s.k_form, s.q_form, s.w_form].map(width_of);
    let forms = matches!(forms, [Some(1), Some(2 | 4), Some(2 | 4)])
        || matches!(forms, [Some(2), Some(2), Some(2 | 4)]);
    s.ragged
        && (s.heads, s.dim) == (HEADS, DIM)
        && forms
        && paged
        && (top.rows, top.first, top.whole) == (s.rows, 0, s.out_keys())
        && (1..=MOST_PICKS).contains(&top.k)
        && s.out_keys() <= MOST_KEYS
}

/// Whether attention alone reads the picks, whatever their order.
fn any_order(tree: &Tree, at: T) -> bool {
    let picks = tree.node(at).from;
    let listed = tree.g.nodes.iter().all(|n| {
        let ids = match &n.op {
            Op::Attend(a) => a.ids_arg(),
            _ => None,
        };
        let mut reads = n.args.iter().enumerate();
        reads.all(|(i, a)| *a != picks || ids == Some(i))
    });
    listed
        && tree
            .g
            .entries
            .iter()
            .all(|e| e.outputs.iter().all(|o| o.node != picks))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if crate::qsa_intel::kill_set(DSA_KILL) {
        return None;
    }
    let top: Top = tree.site(at)?;
    let (sizes, reads) = find_site(tree, top.x)?;
    let target = Target {
        rows: sizes.rows as u64,
        chip: &tree.chip,
    };
    let tune = Tune::at(&tree.knobs, target);
    if tune.on() != 1 || !served(&sizes, &top) || !any_order(tree, at) {
        return None;
    }
    let rows = sizes.rows;
    let tile = tune.tile().next_multiple_of(LANES);
    // Fill the card with groups first, then share keys.
    let groups = rows * across(sizes.out_keys(), tile);
    let most = STAGED / width_of(sizes.q_form)?;
    let share = tune.share(|| (groups / FULL).clamp(1, most)).min(most);
    let stride = sizes.out_keys().next_multiple_of(BLOCK);
    let held = tune.table_mb() * (1 << 18) / stride;
    // Whole groups, unless one alone is too large.
    let slice = if held >= share {
        held / share * share
    } else {
        held.max(1)
    };
    let slice = slice.min(rows);
    let site = PickSite {
        sizes,
        keep: top.k,
        slice,
        share,
        tile,
        wide: tune.wide_rows(),
        probe: tune.probe(),
    };
    let draft = Draft::new(IntelDsaPick(site), reads, rows * top.k);
    Some(vec![draft.scratch(site.slice * stride)])
}

tessera_lower::rule!("dsa_pick", propose, lacks = INTEL_LACKS);
