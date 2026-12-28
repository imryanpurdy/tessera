//! Picked MXFP4 products for prompts, one expert's tile a group.

use std::fmt::Write;

use tessera_device::io::x_accepts;
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Draft, Kernel, Launch, Load, Ops, Read, Shape, Source, Step, Tree, load_key};

use crate::common::{COMMON_KERNEL, LINES, Mx4Site, Mx4Tune, build_defs, mx4_tune};
use crate::group::{group_draft, meta_len};
use crate::prefill::{IntelMxfp4Pf, PfKey, match_prefill};
use crate::{GUESS, Leaked, group_needs, intel, leak_cached};

/// OpenCL source body.
const TILE_KERNEL: &str = include_str!("prefill_tile.kernel");

/// Outputs of one thread.
const WIDE: usize = 32;

/// Threads of a core with 256 registers.
const CORE: usize = 32;

/// Inputs in one run of four blocks.
const RUN: usize = 128;

/// Block reads take surfaces below this many bytes and rows.
const MAX_SURFACE: usize = 1 << 24;

/// How groups work on one tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Cut {
    pub(crate) n: usize,
    pub(crate) k: usize,
    /// Rows of a full tile.
    pub(crate) rows: usize,
    /// Groups that share the outputs of a tile.
    pub(crate) parts: usize,
}

impl Cut {
    /// The cut of `site` that the knobs ask for.
    fn of(site: &Mx4Site, tune: &Mx4Tune) -> Option<Self> {
        let cut = Self {
            n: site.n,
            k: site.k,
            rows: tune.pf_tile_rows(),
            parts: site.n.div_ceil(WIDE * CORE),
        };
        cut.legal(site.stride, site.offset).then_some(cut)
    }

    /// Bytes of a weight row.
    fn line(self) -> usize {
        line(self.k)
    }

    /// Threads of one group.
    fn threads(self) -> usize {
        self.n / WIDE / self.parts
    }

    /// Whether block reads and one core fit it.
    fn legal(self, stride: usize, offset: usize) -> bool {
        readable(self.n, self.k, stride, offset)
            && self.n.is_multiple_of(WIDE * self.parts)
            && self.threads() <= CORE
            && self.rows.is_power_of_two()
    }
}

/// Bytes of a row of weights for `k` inputs.
fn line(k: usize) -> usize {
    k / 32 * 17
}

/// Whether block reads fit a matrix.
fn readable(n: usize, k: usize, stride: usize, offset: usize) -> bool {
    // Every second weight row is one surface.
    let pitch = 2 * line(k);
    let whole = |rows: usize| (rows * line(k)).is_multiple_of(64);
    k.is_multiple_of(RUN)
        && n.is_multiple_of(WIDE)
        && pitch.is_multiple_of(16)
        && pitch.max(n) < MAX_SURFACE
        && whole(stride)
        && whole(offset)
}

/// Whether block reads fit experts stored in lines.
fn readable_lines(then: Then) -> bool {
    then.k.is_multiple_of(RUN)
        && then.n.is_multiple_of(4 * WIDE)
        && (then.n * line(then.k)).is_multiple_of(64)
        && then.n.max(then.k) < MAX_SURFACE
}

/// Launch numbers in the text, as arguments cost a load.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Fixed {
    pub(crate) count: usize,
    pub(crate) stride: usize,
    pub(crate) offset: usize,
    pub(crate) repeat: usize,
}

/// A second product over the first one's outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Then {
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) stride: usize,
    pub(crate) offset: usize,
    /// Whether experts have lines, and those enter the first cache.
    pub(crate) lines: Option<bool>,
}

/// Bounds, as BF16 bits, of the epilogue's table.
fn table(key: PfKey) -> Option<[u32; 2]> {
    let cap = f32::from_bits(key.clamp_bits);
    let exact = cap.is_normal() && cap > 0.0 && key.clamp_bits.trailing_zeros() >= 23;
    // Tanh is its argument below, and one above these bounds.
    let (least, most) = (cap / 4096.0, cap * 8.0);
    let fits = key.relu2 && key.mid_bf16 && exact && least.is_normal() && most.is_finite();
    fits.then(|| [least, most].map(|v| v.to_bits() >> 16))
}

/// Local memory of a group in values of two bytes.
fn space(cut: Cut, key: PfKey, then: Option<Then>) -> usize {
    let cells = table(key).map_or(0, |[least, most]| (most - least + 1) as usize);
    (cut.rows * cut.k + cells).max(then.map_or(0, |t| cut.rows * t.k))
}

/// Entry symbol of one build.
pub(crate) fn tile_entry(key: PfKey, both: bool) -> &'static str {
    static CACHE: Leaked<(PfKey, bool), str> = Leaked::new();
    leak_cached(&CACHE, (key, both), || {
        let name = if both {
            "intel_mxfp4_pair"
        } else {
            "intel_mxfp4_tile"
        };
        key.source().1.replace("intel_mxfp4_pf", name)
    })
}

/// Builds and caches the source text of one shape.
pub(crate) fn tile_text(cut: Cut, fixed: Fixed, key: PfKey, then: Option<Then>) -> &'static str {
    type Asked = (Cut, Fixed, PfKey, Option<Then>);
    static CACHE: Leaked<Asked, str> = Leaked::new();
    leak_cached(&CACHE, (cut, fixed, key, then), || {
        let mut defs = build_defs(
            key.x_bf16,
            key.y_bf16,
            false,
            key.relu2,
            key.mid_bf16,
            key.clamp_bits,
        );
        let _ = writeln!(defs, "#define T_ENTRY {}", tile_entry(key, then.is_some()));
        for (name, value) in [
            ("N", cut.n),
            ("K", cut.k),
            ("ROWS", cut.rows),
            ("THREADS", cut.threads()),
            ("SPACE", space(cut, key, then)),
            ("COUNT", fixed.count),
            ("STRIDE", fixed.stride),
            ("OFFSET", fixed.offset),
            ("REPEAT", fixed.repeat),
        ] {
            let _ = writeln!(defs, "#define T_{name} {value}u");
        }
        if let Some([least, most]) = table(key) {
            let _ = writeln!(defs, "#define T_TABLE 1");
            let _ = writeln!(defs, "#define T_LEAST {least}u\n#define T_MOST {most}u");
        }
        if let Some(t) = then {
            let _ = writeln!(defs, "#define P_N {}u\n#define P_K {}u", t.n, t.k);
            let _ = writeln!(defs, "#define P_STRIDE {}u", t.stride);
            let _ = writeln!(defs, "#define P_OFFSET {}u", t.offset);
            if let Some(near) = t.lines {
                // Hidden values reach the square of the clamp.
                let most = f32::from_bits(key.clamp_bits).powi(2);
                let lift = 2f32.powi(126) / most;
                let _ = writeln!(defs, "#define P_LINES 1\n#define P_NEAR {}", u8::from(near));
                let _ = writeln!(defs, "#define P_LIFT as_float({}u)", lift.to_bits());
                let _ = writeln!(defs, "#define P_DROP as_float({}u)", most.to_bits());
            }
        }
        format!("{defs}{COMMON_KERNEL}{TILE_KERNEL}")
    })
}

/// Intel Xe2 prompt kernel, one group for a tile's outputs.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "intel_mxfp4_tile",
    sizes = [self.rows, self.cut.n, self.cut.k],
    work = self.rows * self.cut.n * self.cut.k,
    guess = GUESS,
    accepts = tile_accepts,
    emits = x_accepts(true, form),
    needs = group_needs(self.slm(), self.group()),
    order = Order::PerConfig,
    source = tile_source(self),
    launches = tile_launches,
    shape = self.grid(),
    load = tile_load,
    load_key = load_key((
        (self.rows, self.max_tiles),
        (self.cut, self.fixed, self.key),
        self.form.name(),
    )),
)]
pub(crate) struct IntelMxfp4Tile {
    pub(crate) rows: usize,
    pub(crate) max_tiles: usize,
    pub(crate) cut: Cut,
    pub(crate) fixed: Fixed,
    pub(crate) key: PfKey,
    pub(crate) form: &'static dyn Stored,
}

impl IntelMxfp4Tile {
    /// Local memory for a tile's inputs and the epilogue's table.
    pub(crate) fn slm(&self) -> usize {
        2 * space(self.cut, self.key, None)
    }

    fn group(&self) -> usize {
        16 * self.cut.threads()
    }

    fn grid(&self) -> Shape {
        Shape::grid((self.cut.parts, self.max_tiles), self.group())
    }
}

fn tile_accepts(k: &IntelMxfp4Tile, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(true, form),
        1 => form.name() == k.form.name(),
        2 => matches!(form.name(), "u32" | "f32"),
        _ => false,
    }
}

fn tile_source(k: &IntelMxfp4Tile) -> Source {
    intel((
        tile_text(k.cut, k.fixed, k.key, None),
        tile_entry(k.key, false),
    ))
}

/// Checks inputs, weights and outputs, which blocks read or write.
fn lined_up(step: &Step) {
    let groups = step.reads.len() - 1;
    let read = step.reads[..groups].iter().map(|slot| slot.offset);
    // The planner places slots later, at multiples of 256 bytes.
    for at in read.chain([step.write.offset]) {
        assert!(at.is_multiple_of(64), "a block at byte {at} of an arena");
    }
}

fn tile_launches(k: &IntelMxfp4Tile, step: &Step) -> Vec<Launch> {
    lined_up(step);
    vec![Launch::plain(step, &[k.max_tiles], k.grid())]
}

fn tile_load(k: &IntelMxfp4Tile, _: usize) -> Option<Load> {
    let (n, depth) = (k.cut.n, k.cut.k);
    let experts = k.rows.min(k.fixed.count).max(1);
    let tiles = k.rows.div_ceil(k.cut.rows).max(experts);
    let meta_words = meta_len(k.rows, k.fixed.count, k.cut.rows)?;
    Some(Load {
        threads: n / 2 * tiles,
        group: k.group(),
        trips: (depth / RUN) as f64,
        reads: vec![
            (2 * k.rows / k.fixed.repeat * depth) as f64,
            (tiles * n * k.cut.line()) as f64,
            (4 * meta_words) as f64,
        ],
        written: (2 * k.rows * n) as f64,
        flight: 512.0,
        group_bytes: k.slm() as f64,
        trip: Ops {
            float: 770.0,
            int: 1050.0,
            loads: 70.0,
            width: 16.0,
            fresh: 1.0,
            ..Ops::default()
        },
    })
}

/// Both products of the experts in one launch.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "intel_mxfp4_pair",
    sizes = [self.up.rows, self.then.n, self.then.k],
    work = self.up.rows * (self.up.cut.n * self.up.cut.k + self.then.n * self.then.k),
    guess = GUESS,
    accepts = pair_accepts,
    emits = x_accepts(true, form),
    needs = group_needs(self.slm(), self.up.group()),
    order = Order::PerConfig,
    source = pair_source(self),
    launches = pair_launches,
    shape = self.up.grid(),
    load = pair_load,
    load_key = load_key((
        (self.up.rows, self.up.max_tiles, self.then),
        (self.up.cut, self.up.fixed, self.up.key),
        self.up.form.name(),
    )),
)]
pub(crate) struct IntelMxfp4Pair {
    /// The product whose outputs stay in local memory.
    pub(crate) up: IntelMxfp4Tile,
    pub(crate) then: Then,
}

impl IntelMxfp4Pair {
    pub(crate) fn slm(&self) -> usize {
        2 * space(self.up.cut, self.up.key, Some(self.then))
    }

    /// Whether every thread's outputs are inputs of the second.
    fn legal(&self) -> bool {
        let (cut, then) = (self.up.cut, self.then);
        // Lines need hidden values with a bound, none below zero.
        let stored = match then.lines {
            Some(_) => table(self.up.key).is_some() && readable_lines(then),
            None => readable(then.n, then.k, then.stride, then.offset),
        };
        cut.parts == 1 && then.k == cut.n && then.n <= cut.n && stored
    }
}

fn pair_accepts(k: &IntelMxfp4Pair, input: usize, form: &dyn Stored) -> bool {
    if input == 2 && k.then.lines.is_some() {
        return form.name() == LINES;
    }
    // Input 2 is the second matrix, the groups come last.
    tile_accepts(&k.up, [0, 1, 1, 2].get(input).map_or(3, |i| *i), form)
}

fn pair_source(k: &IntelMxfp4Pair) -> Source {
    let up = &k.up;
    intel((
        tile_text(up.cut, up.fixed, up.key, Some(k.then)),
        tile_entry(up.key, true),
    ))
}

fn pair_launches(k: &IntelMxfp4Pair, step: &Step) -> Vec<Launch> {
    lined_up(step);
    vec![Launch::plain(step, &[k.up.max_tiles], k.up.grid())]
}

fn pair_load(k: &IntelMxfp4Pair, input: usize) -> Option<Load> {
    let (cut, then) = (k.up.cut, k.then);
    let mut load = tile_load(&k.up, input)?;
    let tiles = load.reads[1] / (cut.n * cut.line()) as f64;
    // Its runs as if all threads shared them.
    load.trips += (then.n * then.k / RUN) as f64 / cut.n as f64;
    load.reads.insert(2, tiles * (then.n * line(then.k)) as f64);
    load.written = (2 * k.up.rows * then.n) as f64;
    load.group_bytes = k.slm() as f64;
    Some(load)
}

/// The groups of `site`'s picks and the kernel for them.
fn tile_made(
    tree: &Tree,
    site: &Mx4Site,
    pf: &IntelMxfp4Pf,
    tune: &Mx4Tune,
) -> Option<(Draft, IntelMxfp4Tile)> {
    if !pf.x_bf16 || !pf.y_bf16 {
        return None;
    }
    let cut = Cut::of(site, tune)?;
    let (group, max_tiles, _) = group_draft(site.rows, site.count, site.first, cut.rows, site.ids)?;
    u16::try_from(max_tiles).ok()?;
    let made = IntelMxfp4Tile {
        rows: site.rows,
        max_tiles,
        cut,
        fixed: Fixed {
            count: site.count,
            stride: site.stride,
            offset: site.offset,
            repeat: site.repeat,
        },
        key: pf.key(),
        form: site.form,
    };
    (made.slm() <= tree.group_bytes).then_some((group, made))
}

/// One launch for `site` and the product before it.
fn pair_drafts(
    tree: &Tree,
    site: &Mx4Site,
    pf: &IntelMxfp4Pf,
    tune: &Mx4Tune,
) -> Option<Vec<Draft>> {
    if pf.relu2 || !pf.x_bf16 || !pf.y_bf16 || site.repeat != 1 || tree.root(site.x) {
        return None;
    }
    let (from, first) = match_prefill(tree, site.x)?;
    let picks = |s: &Mx4Site| (s.ids, s.rows, s.count, s.first);
    if picks(&from) != picks(site) {
        return None;
    }
    let (group, up) = tile_made(tree, &from, &first, tune)?;
    let then = Then {
        n: site.n,
        k: site.k,
        stride: site.stride,
        offset: site.offset,
        lines: (site.form.name() == LINES).then(|| tune.pf_line_near() == 1),
    };
    let made = IntelMxfp4Pair { up, then };
    if !made.legal() || made.slm() > tree.group_bytes {
        return None;
    }
    let reads = [
        Read::Node(from.x),
        Read::Node(from.w),
        Read::Node(site.w),
        Read::Draft(0),
    ];
    Some(vec![group, Draft::new(made, reads, site.rows * site.n)])
}

/// Both products of experts whose second is stored in lines.
pub(crate) fn line_drafts(tree: &Tree, site: &Mx4Site, pf: &IntelMxfp4Pf) -> Option<Vec<Draft>> {
    pair_drafts(tree, site, pf, &mx4_tune(tree, site.x_rows))
}

/// The drafts for `pf`'s site, if asked for and possible.
pub(crate) fn tile_drafts(tree: &Tree, site: &Mx4Site, pf: &IntelMxfp4Pf) -> Option<Vec<Draft>> {
    let tune = mx4_tune(tree, site.x_rows);
    if tune.pf_tile() == 0 {
        return None;
    }
    if tune.pf_tile() == 2
        && let Some(both) = pair_drafts(tree, site, pf, &tune)
    {
        return Some(both);
    }
    let (group, made) = tile_made(tree, site, pf, &tune)?;
    let reads = [Read::Node(site.x), Read::Node(site.w), Read::Draft(0)];
    Some(vec![group, Draft::new(made, reads, site.rows * site.n)])
}
