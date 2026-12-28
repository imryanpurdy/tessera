//! Recurrence that adds four rows of a slot at once.

use tessera_device::{flag_bf16, flag_bytes, form_bf16};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, Extent, GUESS, Keeping, Kernel, Launch, Load, Ops, Read, Shape, Step, load_key,
    sites,
};

use crate::common::{COMMON_KERNEL, FADE_KERNEL, HhSite, HhTune, QkNorm, emits_hh_io};
use crate::{Leaked, group_needs, intel, leak_cached};

const KERNEL: &str = include_str!("hh_four.kernel");
const THREADS: usize = 64;
const KEY: usize = 128;
const LANES: usize = 16;
/// Floats of all gathered rows, counted in 32 bits.
const MAX_FLOATS: usize = (1 << 31) - 1;
/// Groups a launch may have along its second axis.
const MAX_DOWN: usize = 65_535;
/// Rows of a slot in one addition.
const ROWS: usize = 4;
/// Vectors of a chunk: its queries, then its keys.
const VECS: usize = 16;
/// Columns of one walk, one a sub-group.
const COLUMNS: usize = 16;
const WALKERS: usize = COLUMNS * LANES;
/// Lanes that fill a core, two walks at most.
const CORE: usize = 2 * WALKERS;
/// Words of a chunk's record.
const RECORD: usize = 16;
/// Sub-groups that list the slots' rows, at most.
const TEAM: usize = 32;
/// Slots whose counts fit the scan's shared memory.
const MAX_SEQS: usize = 4_096;
/// Shared bytes of a gathering group: vectors and products.
const GATHER_SLM: usize = (VECS * KEY + 256) * 4;

static SRC_CACHE: Leaked<RunText, str> = Leaked::new();

/// Everything the generated text depends on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct RunText {
    /// Whether the text only lists the slots' rows.
    pub(crate) scan: bool,
    pub(crate) seqs: usize,
    pub(crate) steps: usize,
    pub(crate) heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) width: usize,
    pub(crate) io_flags: u8,
    /// Whether queries and keys are normed.
    pub(crate) norms: [bool; 2],
    /// Rounding after norm and scale, for queries and keys.
    pub(crate) rounds: [[bool; 2]; 2],
    /// Bits of the output scale, then epsilon and scale each.
    pub(crate) bits: [u32; 5],
    /// Rows a slot needs for a carried update.
    pub(crate) carry: usize,
}

impl RunText {
    pub(crate) fn of(site: &sites::Delta, io_flags: u8, qk: &QkNorm, carry: usize) -> Self {
        Self {
            scan: false,
            seqs: site.seqs,
            steps: site.householder,
            heads: site.heads,
            kv_heads: site.kv_heads,
            width: site.width,
            io_flags,
            norms: [qk.q_norm, qk.k_norm],
            rounds: [[qk.q_rms_bf, qk.q_sc_bf], [qk.k_rms_bf, qk.k_sc_bf]],
            bits: [site.scale, qk.q_eps, qk.q_scale, qk.k_eps, qk.k_scale].map(f32::to_bits),
            carry,
        }
    }

    /// The list's text, the same for every layer.
    pub(crate) fn scan(seqs: usize, carry: usize) -> Self {
        Self {
            scan: true,
            seqs,
            steps: 2,
            heads: 1,
            kv_heads: 1,
            width: 4,
            io_flags: 0,
            norms: [false; 2],
            rounds: [[false; 2]; 2],
            bits: [0; 5],
            carry,
        }
    }

    /// Cached OpenCL source, with every size a constant.
    pub(crate) fn source(self) -> &'static str {
        leak_cached(&SRC_CACHE, self, || {
            let round = |r: [bool; 2]| usize::from(r[0]) | (usize::from(r[1]) << 1);
            let [scale, q_eps, q_scale, k_eps, k_scale] = self.bits;
            let ints = [
                ("SCAN", usize::from(self.scan)),
                ("SEQS", self.seqs),
                ("HH", self.steps),
                ("HEADS", self.heads),
                ("KV", self.kv_heads),
                ("WIDTH", self.width),
                ("IO", usize::from(self.io_flags)),
                ("Q_NORM", usize::from(self.norms[0])),
                ("K_NORM", usize::from(self.norms[1])),
                ("Q_RND", round(self.rounds[0])),
                ("K_RND", round(self.rounds[1])),
                ("CARRY", self.carry),
            ]
            .map(|(name, v)| format!("#define HHR_{name} {v}u\n"))
            .concat();
            let floats = [
                ("SCALE", scale),
                ("Q_EPS", q_eps),
                ("Q_SCALE", q_scale),
                ("K_EPS", k_eps),
                ("K_SCALE", k_scale),
            ]
            .map(|(name, v)| format!("#define HHR_{name} as_float(0x{v:08x}u)\n"))
            .concat();
            format!("{ints}{floats}{COMMON_KERNEL}\n{FADE_KERNEL}\n{KERNEL}")
        })
    }
}

/// Entry point listing each slot's rows by four.
pub(crate) const SCAN: &str = "intel_delta_hh_fours";

/// Entry point gathering a chunk's inputs and its solution.
pub(crate) const GATHER: &str = "intel_delta_hh_fours_gather";

/// Entry point walking each slot's chunks.
pub(crate) const FOURS: &str = "intel_delta_hh_fours_run";

/// Chunks that `rows` rows need at most.
pub(crate) fn most_chunks(rows: usize, seqs: usize) -> usize {
    rows / ROWS + 2 * seqs
}

/// Words of the scan's table.
pub(crate) fn table_words(rows: usize, seqs: usize) -> usize {
    seqs * 8 + most_chunks(rows, seqs) * RECORD + rows
}

/// Floats of one gathered chunk.
pub(crate) fn chunk_floats(text: &RunText) -> usize {
    text.kv_heads * 2 * VECS * KEY + text.heads * (text.width + VECS) * LANES
}

/// Lists every slot's rows, once for all layers.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "intel_delta_hh_fours",
    sizes = [self.seqs, self.rows.most()],
    work = self.rows.most() * self.seqs,
    guess = GUESS * 0.001,
    accepts = scan_accepts,
    emits = f32_out,
    needs = group_needs(self.seqs * 4, self.team() * LANES),
    source = intel((RunText::scan(self.seqs, self.carry).source(), SCAN)),
    launches = scan_launches,
    load = scan_load,
    load_key = load_key((45u8, self.seqs, self.rows, self.carry)),
    shared,
)]
struct IntelDeltaFours {
    seqs: usize,
    rows: Extent,
    carry: usize,
}

impl IntelDeltaFours {
    fn team(&self) -> usize {
        self.seqs.min(TEAM)
    }
}

fn scan_accepts(_: &IntelDeltaFours, input: usize, form: &dyn Stored) -> bool {
    input < 2 && form.name() == "u32"
}

fn f32_out<K>(_: &K, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

/// Block writes need their buffer on 16 bytes.
fn on_blocks(step: &Step) {
    for slot in step.reads.iter().chain([&step.write]).chain(&step.also) {
        let at = slot.offset;
        assert!(
            at.is_multiple_of(16),
            "rows by four at byte {at} of an arena"
        );
    }
}

fn scan_launches(k: &IntelDeltaFours, step: &Step) -> Vec<Launch> {
    on_blocks(step);
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.out(),
            Arg::size(Keeping::Stores.rows(k.rows)),
        ],
        shape: Shape::grid((1, 1), k.team() * LANES),
    }]
}

fn scan_load(k: &IntelDeltaFours, _: usize) -> Option<Load> {
    let rows = k.rows.most().max(1);
    let ids = (rows * 4) as f64;
    Some(Load {
        threads: k.team() * LANES,
        group: k.team() * LANES,
        // Two passes over all rows, sixteen a step.
        trips: (2 * rows.div_ceil(LANES)) as f64,
        trip: Ops {
            int: 80.0,
            loads: 2.0,
            stores: 2.0,
            width: 4.0,
            held: 16.0,
            ..Ops::default()
        },
        reads: vec![ids, ids],
        written: (table_words(rows, k.seqs) * 4) as f64,
        flight: 64.0,
        group_bytes: (k.seqs * 4) as f64,
    })
}

/// Bytes of the five inputs: query, keys, values and gates.
fn input_bytes(site: &sites::Delta, io_flags: u8) -> Vec<f64> {
    let rows = site.rows.most().max(1);
    let (keys, heads, steps) = (
        rows * site.kv_heads * KEY,
        rows * site.heads,
        site.householder,
    );
    [
        keys,
        keys * steps,
        heads * steps * site.width,
        heads,
        heads * steps,
    ]
    .into_iter()
    .enumerate()
    .map(|(bit, n)| flag_bytes(io_flags, bit as u8, n))
    .collect()
}

/// Gathers four rows of a key head, and solves them.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "intel_delta_hh_fours_gather",
    sizes = [self.site.rows.most(), self.site.heads, self.site.width],
    work = most_chunks(self.site.rows.most(), self.site.seqs) * chunk_floats(&self.text),
    guess = GUESS * 0.01,
    accepts = gather_accepts,
    emits = f32_out,
    needs = group_needs(GATHER_SLM, THREADS),
    source = intel((self.text.source(), GATHER)),
    launches = gather_launches,
    load = gather_load,
    load_key = load_key((46u8, self.site.seqs, self.site.rows, self.text)),
)]
struct IntelDeltaFoursGather {
    site: sites::Delta,
    text: RunText,
}

fn gather_accepts(k: &IntelDeltaFoursGather, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=4 => form_bf16(form) == Some(flag_bf16(k.text.io_flags, input as u8)),
        _ => form.name() == "f32",
    }
}

fn gather_launches(k: &IntelDeltaFoursGather, step: &Step) -> Vec<Launch> {
    on_blocks(step);
    let mut args: Vec<Arg> = (0..6).map(|i| step.read(i)).collect();
    args.push(step.out());
    let down = most_chunks(k.site.rows.most(), k.site.seqs);
    vec![Launch {
        args,
        shape: Shape::grid((k.site.kv_heads, down), THREADS),
    }]
}

/// Counts the chunks of one slot that holds every row.
fn gather_load(k: &IntelDeltaFoursGather, _: usize) -> Option<Load> {
    let d = &k.site;
    let rows = d.rows.most().max(1);
    let chunks = rows.div_ceil(ROWS);
    let per_group = d.heads as f64 / d.kv_heads as f64;
    let floats = chunk_floats(&k.text) / d.kv_heads;
    let mut reads = input_bytes(d, k.text.io_flags);
    reads.push((table_words(rows, d.seqs) * 4) as f64);
    Some(Load {
        threads: chunks * d.kv_heads * THREADS,
        group: THREADS,
        trips: 1.0,
        trip: Ops {
            float: 420.0 + 160.0 * per_group,
            int: 200.0 + 120.0 * per_group,
            special: 6.0,
            loads: 24.0,
            stores: (floats / THREADS) as f64 / 4.0,
            width: 16.0,
            held: 64.0,
            ..Ops::default()
        },
        reads,
        written: (chunks * chunk_floats(&k.text) * 4) as f64,
        flight: 64.0,
        group_bytes: GATHER_SLM as f64,
    })
}

/// Walks one slot's chunks with the state in registers.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "intel_delta_hh_fours_run",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * self.site.householder * 4,
    guess = GUESS * 0.02,
    accepts = f32_in,
    emits = walk_emits,
    needs = group_needs(8, CORE),
    source = intel((self.text.source(), FOURS)),
    launches = walk_launches,
    load = walk_load,
    load_key = load_key((47u8, self.site.seqs, self.site.rows, self.cores, self.text)),
)]
struct IntelDeltaFoursRun {
    site: sites::Delta,
    /// Cores that take walks from a counter.
    cores: usize,
    text: RunText,
}

fn f32_in(_: &IntelDeltaFoursRun, _: usize, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn walk_emits(k: &IntelDeltaFoursRun, form: &dyn Stored) -> bool {
    emits_hh_io(k.text.io_flags, form)
}

fn walk_launches(k: &IntelDeltaFoursRun, step: &Step) -> Vec<Launch> {
    on_blocks(step);
    let mut args: Vec<Arg> = (0..3).map(|i| step.read(i)).collect();
    args.push(step.out());
    args.push(Keeping::Stores.keep(step));
    args.push(Arg::size(Keeping::Stores.rows(k.site.rows)));
    vec![Launch {
        args,
        shape: Shape::grid((k.cores, 1), CORE),
    }]
}

/// One slot holds every row, as in a prompt's piece.
fn walk_load(k: &IntelDeltaFoursRun, _: usize) -> Option<Load> {
    let d = &k.site;
    let rows = d.rows.most().max(1);
    let chunks = rows.div_ceil(ROWS);
    let groups = d.heads * d.width.div_ceil(COLUMNS);
    let steps = ROWS * d.householder;
    // A column pass a vector and step, then the sums.
    let float = ((VECS + steps + 8) * KEY / LANES + steps + 12) as f64;
    // Two rounds of loads: for the products, then the sums.
    let round = ((VECS + steps + 2) * KEY * 4 / LANES + 8) as f64 / 2.0;
    let seen = (d.heads * (VECS + steps) * KEY + d.heads * (d.width + VECS) * LANES) as f64;
    let state = (d.heads * KEY * d.width * 4) as f64;
    Some(Load {
        threads: groups * WALKERS,
        group: WALKERS,
        trips: chunks as f64,
        trip: Ops {
            float,
            int: 112.0,
            loads: 2.0,
            stores: 1.0,
            width: round,
            held: 72.0,
            ..Ops::default()
        },
        reads: vec![
            chunks as f64 * seen * 4.0,
            (table_words(rows, d.seqs) * 4) as f64,
            state,
        ],
        written: state + flag_bytes(k.text.io_flags, 5, rows * d.heads * d.width),
        flight: 64.0,
        ..Load::default()
    })
}

/// Whether every size fits its registers, grids and counts.
fn fours_fit(site: &sites::Delta, text: &RunText) -> bool {
    let (rows, seqs) = (site.rows.most(), site.seqs);
    let state = (seqs * site.heads).checked_mul(KEY * site.width);
    site.key_width == KEY
        && (2..=3).contains(&site.householder)
        && site.width.is_multiple_of(4)
        && (1..=MAX_SEQS).contains(&seqs)
        && (1..=MAX_DOWN).contains(&(seqs * site.heads))
        && most_chunks(rows, seqs) <= MAX_DOWN
        && most_chunks(rows, seqs)
            .checked_mul(chunk_floats(text))
            .is_some_and(|n| n <= MAX_FLOATS)
        && state.is_some_and(|n| n <= u32::MAX as usize)
}

/// Proposes additions of four rows for scans of many rows.
pub(crate) fn propose_run(hh: &HhSite, tune: &HhTune<'_>, exact: bool) -> Option<Vec<Draft>> {
    let (site, carry) = (hh.site, tune.run_min_rows());
    // Exact plans keep the decode kernel's bits.
    if tune.run() == 0 || exact || hh.keeping != Keeping::Stores || site.rows.most() < carry {
        return None;
    }
    let text = RunText::of(&site, hh.io_flags, &hh.qk_norm, carry);
    if !fours_fit(&site, &text) {
        return None;
    }
    let (rows, seqs, reads) = (site.rows.most(), site.seqs, &hh.reads);
    let scan = IntelDeltaFours {
        seqs,
        rows: site.rows,
        carry,
    };
    let mut gathered = reads[..5].to_vec();
    gathered.push(Read::Draft(0));
    Some(vec![
        Draft::new(scan, [reads[5], reads[6]], table_words(rows, seqs)),
        Draft::new(
            IntelDeltaFoursGather { site, text },
            gathered,
            most_chunks(rows, seqs) * chunk_floats(&text),
        ),
        Draft::new(
            IntelDeltaFoursRun {
                site,
                cores: hh.cores,
                text,
            },
            [Read::Draft(1), Read::Draft(0), reads[7]],
            site.out(),
        ),
    ])
}
