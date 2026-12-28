//! Geometry, text and cost shared by the crate's launches.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use tessera_intel_linear::{COMMON, rows_target};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Backend, Lanes, Load, Needs, Ops, Shape, Source, Tree};

const ROWS: &str = include_str!("rows.kernel");
const SHORT: &str = include_str!("short.kernel");
const STRIPS: &str = include_str!("strips.kernel");
const SINGLE: &str = include_str!("single.kernel");
const PARTS: &str = include_str!("parts.kernel");
const SUM: &str = include_str!("sum.kernel");
const ONE: &str = include_str!("one.kernel");
const CHUNKS: &str = include_str!("chunks.kernel");
pub(crate) const INTEL_LACKS: &[Backend] = Backend::Intel.others();
pub(crate) const GUESS: f64 = 1.0e-12;
/// Lanes a sub-group holds, one `x` row each.
pub(crate) const LANES: usize = 16;
/// Smaller teams leave each thread too many steps.
const LEAST_TEAM: usize = 4;
/// Inputs one step of the kernel covers.
pub(crate) const STEP_K: usize = 64;
/// Cores of a B70 and the threads of each.
const CORES: usize = 32;
const CORE_THREADS: usize = 64;
/// Half the register file, for a step and its sums.
const HELD_BYTES: usize = 4096;

tessera_lower::knob_table! {
    kernel "intel_xrows";
    // Weight rows a group holds: wide, middle and thin launches.
    tile_wide = 16, knob 4..=16;
    tile_mid = 8, knob 4..=16;
    tile_thin = 4, knob 4..=16;
    wide_min_n = 2305, knob 0..=65_536;
    thin_max_n = 511, knob 0..=65_536;
    // Strips of K: most, least steps. Only these move bits.
    strips = 12, knob 1..=16;
    strip_steps = 4, knob 1..=16;
    // Threads of a launch: its groups' teams stay under it.
    threads = 1536, knob 64..=65_536;
    // 1 deals groups evenly to the cores.
    spread = 1, knob 0..=1;
    // 1 fuses a following clamped squared ReLU.
    clamp = 1, knob 0..=1;
    // 1: launches up to `one_max_n` outputs share one text.
    one = 0, knob 0..=1;
    one = 1, chip "0xe223";
    one_max_n = 8192, knob 0..=65_536;
    one_threads = 2048, knob 64..=65_536;
    // Most tiles in one of its groups.
    one_tiles = 4, knob 1..=8;
    // 1 unpacks weights by register moves.
    short = 0, knob 0..=1;
    short = 1, chip "0xe223";
}

pub(crate) fn tune<'a>(tree: &'a Tree<'_>) -> Tune<'a> {
    Tune::at(&tree.knobs, rows_target(tree))
}

/// Weight storages of the kernel, by its names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Kind {
    Mxfp8,
    /// Rows of an odd step count start mid word.
    Mxfp8Odd,
    Int4,
    Bf16,
}

impl Kind {
    pub(crate) fn of(form: &str, k: usize) -> Option<Self> {
        let odd = !(k / STEP_K).is_multiple_of(2);
        match form {
            "mxfp8" if odd => Some(Self::Mxfp8Odd),
            "mxfp8" => Some(Self::Mxfp8),
            "int4_g32" => Some(Self::Int4),
            "bf16" => Some(Self::Bf16),
            _ => None,
        }
    }

    /// Kernel name, decode instructions and register bytes per step.
    fn info(self) -> (&'static str, f64, usize) {
        match self {
            Self::Mxfp8 => ("MXFP8", 36.0, 64),
            Self::Mxfp8Odd => ("MXFP8_ODD", 36.0, 64),
            Self::Int4 => ("INT4", 28.0, 32),
            Self::Bf16 => ("BF16", 0.0, 128),
        }
    }
}

/// One stored matrix of a launch.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Mat {
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) form: &'static dyn Stored,
}

/// A launch's results from its matrices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Entry {
    /// One product, or its clamp, the product rounded or not.
    Single { clamp: Option<bool> },
    /// An output per matrix. Bits mark matrices of kind two.
    Parts { count: usize, second: u32 },
    /// Two products added, the second rounded first or not.
    Sum { strips: usize, round: bool },
}

/// One specialized text. Bits depend on `split` alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Tile {
    pub(crate) entry: Entry,
    pub(crate) kinds: [Kind; 2],
    pub(crate) x_bf16: bool,
    pub(crate) y_bf16: bool,
    /// Weight rows of one group.
    pub(crate) rows: usize,
    /// Strips of K, a function of K alone.
    pub(crate) split: usize,
    /// Sub-groups that share a group's strips.
    pub(crate) team: usize,
    /// Whether the grid deals groups evenly to the cores.
    pub(crate) spread: bool,
    /// Whether the text all shapes share runs it.
    pub(crate) one: bool,
    /// Whether tiles take every other row.
    pub(crate) skip: bool,
    /// Tiles of one group.
    pub(crate) held: usize,
    /// Whether the shared text unpacks by register moves.
    pub(crate) short: bool,
    /// Most tiles in a group of the shared text.
    pub(crate) most: usize,
    /// Groups of 16 `x` rows per workgroup, 1..=4.
    pub(crate) chunks: usize,
}

/// Strips of `k` whose sums are added in order.
pub(crate) fn strips(tune: &Tune, k: usize) -> usize {
    let (steps, least) = (k / STEP_K, tune.strip_steps());
    // Short rows take a strip for every step.
    let least = if steps < 2 * least { 1 } else { least };
    let equal = |s: &usize| steps.is_multiple_of(*s) && steps / s >= least;
    (1..=tune.strips()).rev().find(equal).unwrap_or(1)
}

/// Groups the driver hands a core at once.
fn batch(groups: usize, across: usize, team: usize) -> usize {
    let grid = across > 1 && across < groups;
    let fits = |b: &usize| {
        let shared = groups / b >= CORES && b * team <= CORE_THREADS;
        shared && (!grid || across.is_multiple_of(*b))
    };
    [8, 4, 2].into_iter().find(fits).unwrap_or(1)
}

/// Groups of the busiest core, batches dealt in turn.
pub(crate) fn busiest(groups: usize, across: usize, team: usize) -> usize {
    let batch = batch(groups, across, team);
    groups.div_ceil(batch).div_ceil(CORES) * batch
}

/// The grid width that loads the busiest core least.
pub(crate) fn even_width(groups: usize, team: usize) -> usize {
    let widths = (2..=CORE_THREADS).filter(|w| groups.is_multiple_of(*w));
    // A plain line wins ties, its batches are largest.
    let all = std::iter::once(groups).chain(widths);
    let load = |w: &usize| busiest(groups, *w, team);
    all.min_by_key(load).unwrap_or(groups)
}

impl Tile {
    /// The tile for `mats`, of the shared text if allowed.
    pub(crate) fn new(
        tune: &Tune,
        entry: Entry,
        kinds: [Kind; 2],
        mats: &[[usize; 2]],
        xy: [bool; 2],
        m: usize,
    ) -> Self {
        let tile = Self::fixed(tune, entry, kinds, mats, xy, m);
        tile.shared(tune, mats).unwrap_or(tile)
    }

    /// A specialized tile. The first `k` sets the strips.
    pub(crate) fn fixed(
        tune: &Tune,
        entry: Entry,
        kinds: [Kind; 2],
        mats: &[[usize; 2]],
        [x_bf16, y_bf16]: [bool; 2],
        m: usize,
    ) -> Self {
        let chunks = m.div_ceil(LANES);
        let parts = match entry {
            Entry::Parts { .. } => mats,
            _ => &mats[..1],
        };
        let n: usize = parts.iter().map(|m| m[0]).sum();
        // A sum's threads run few steps, so it wants more.
        let summed = matches!(entry, Entry::Sum { .. });
        let rows = if n >= tune.wide_min_n() && !summed {
            tune.tile_wide()
        } else if n <= tune.thin_max_n() {
            tune.tile_thin()
        } else {
            tune.tile_mid()
        };
        // A row holds its step and one float a lane.
        let step = kinds.map(|k| k.info().2).into_iter().max().unwrap_or(0);
        let extra = if chunks > 1 && !x_bf16 { LANES * 4 } else { 0 };
        let rows = rows.min(HELD_BYTES / (step + chunks * LANES * 4 + extra));
        // The kernel holds 4 rows or whole DPAS blocks.
        let rows = if rows < 8 { 4 } else { rows / 8 * 8 };
        let rows = if chunks >= 3 { rows.min(8) } else { rows };
        let split = strips(tune, mats[0][1]);
        let widest = match entry {
            Entry::Sum { strips, .. } => split.max(strips),
            _ => split,
        };
        let groups: usize = parts.iter().map(|m| m[0].div_ceil(rows)).sum();
        // Equal shares keep every sub-group busy until the barrier.
        let equal = |t: &usize| widest.is_multiple_of(*t);
        let mut teams = (1..=widest).rev().filter(equal);
        // Launches of many rounds take whole teams.
        let team = (teams.find(|t| groups * t <= tune.threads()))
            .filter(|t| *t >= widest.min(LEAST_TEAM))
            .unwrap_or(widest);
        Self {
            entry,
            kinds,
            x_bf16,
            y_bf16,
            rows,
            split,
            team,
            spread: tune.spread() != 0,
            one: false,
            skip: false,
            held: 1,
            short: false,
            most: 1,
            chunks,
        }
    }

    pub(crate) fn threads(&self) -> usize {
        self.team * self.held * LANES
    }

    /// Strips a group keeps, of all its matrices.
    pub(crate) fn columns(&self) -> usize {
        match self.entry {
            Entry::Sum { strips, .. } => self.split + strips,
            _ => self.split,
        }
    }

    pub(crate) fn group_bytes(&self) -> usize {
        if self.one {
            return crate::one::group_bytes(self.most, self.chunks);
        }
        if self.chunks <= 1 {
            return self.rows * self.columns() * LANES * 4;
        }
        let totals = match self.entry {
            Entry::Sum { .. } => 2 * self.chunks,
            _ => self.chunks,
        };
        (self.team + totals) * self.rows * LANES * 4
    }

    pub(crate) fn needs(&self) -> Needs {
        Needs {
            lanes: Lanes::Any,
            group_bytes: self.group_bytes(),
            group_threads: self.threads(),
            bf16_tile: true,
            compiler: true,
            lacks: INTEL_LACKS,
            ..Needs::default()
        }
    }

    /// Whole tiles that hold `n` outputs.
    pub(crate) fn tiles_of(&self, n: usize) -> usize {
        match self.skip {
            // A pair of tiles covers twice the rows.
            true => 2 * n.div_ceil(2 * self.rows),
            false => n.div_ceil(self.rows),
        }
    }

    /// Tiles of each output.
    pub(crate) fn tiles(&self, mats: &[Mat]) -> Vec<usize> {
        let outputs = match self.entry {
            Entry::Parts { .. } => mats.len(),
            _ => 1,
        };
        let outputs = mats[..outputs].iter();
        outputs.map(|m| self.tiles_of(m.n)).collect()
    }

    pub(crate) fn groups(&self, mats: &[Mat]) -> usize {
        self.tiles(mats).iter().sum::<usize>().div_ceil(self.held)
    }

    pub(crate) fn shape(&self, mats: &[Mat]) -> Shape {
        let groups = self.groups(mats);
        let across = if self.spread {
            even_width(groups, self.team * self.held)
        } else {
            groups
        };
        Shape::grid((across, groups / across), self.threads())
    }

    pub(crate) fn source(&self) -> Source {
        let (text, entry) = self.text();
        Source::only(Backend::Intel, text, entry)
    }

    /// Name, kernel and the entry's own defines.
    fn parts(&self) -> (String, &'static str, String) {
        let [a, b] = self.kinds.map(|k| k.info().0.to_lowercase());
        match self.entry {
            Entry::Single { clamp } => {
                let (tag, defines) = match clamp {
                    None => ("", ""),
                    Some(false) => ("_clamp", "#define CLAMP 1\n#define MID_BF16 0u\n"),
                    Some(true) => ("_clampr", "#define CLAMP 1\n#define MID_BF16 1u\n"),
                };
                (format!("intel_xrows_{a}{tag}"), SINGLE, defines.into())
            }
            Entry::Parts { count, second } => (
                format!("intel_xjoin_{a}_{b}_p{count}b{second}"),
                PARTS,
                format!("#define PARTS {count}\n#define SECOND_KIND {second}u\n"),
            ),
            Entry::Sum { strips, round } => (
                format!("intel_xsum_{a}_{b}_s{strips}r{}", u8::from(round)),
                SUM,
                format!("#define MID_BF16 {}u\n", u8::from(round)),
            ),
        }
    }

    /// The specialized text and its entry, one per tile.
    pub(crate) fn text(&self) -> (&'static str, &'static str) {
        type Texts = Mutex<HashMap<Tile, (&'static str, &'static str)>>;
        static TEXTS: OnceLock<Texts> = OnceLock::new();
        let mut texts = TEXTS
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // Grids share a text, and one text is for all.
        let key = match self.one {
            true => self.any(),
            false => Self {
                spread: false,
                ..*self
            },
        };
        *texts.entry(key).or_insert_with(|| {
            let (name, kernel, mut defines) = self.parts();
            let (rows, split, team, chunks) = (self.rows, self.split, self.team, self.chunks);
            let (tag, kernel) = if chunks > 1 {
                let mode = match self.entry {
                    _ if self.one => "CHUNK_ONE",
                    Entry::Single { .. } => "CHUNK_SINGLE",
                    Entry::Parts { .. } => "CHUNK_PARTS",
                    Entry::Sum { .. } => "CHUNK_SUM",
                };
                defines.push_str(&format!(
                    "#define M_CHUNKS {chunks}u\n#define CHUNK_GROUP {}u\n#define {mode} 1\n",
                    crate::one::GROUP
                ));
                (format!("_m{chunks}"), CHUNKS)
            } else {
                (String::new(), if self.one { ONE } else { kernel })
            };
            let mut entry = match self.one {
                true => format!("intel_xone{tag}"),
                false => format!("{name}{tag}_r{rows}s{split}t{team}"),
            };
            let short = if self.short {
                entry.push_str("_moves");
                defines.push_str("#define SHORT_DECODE 1\n");
                SHORT
            } else {
                ""
            };
            let flags = [("_x", "X_BF16", self.x_bf16), ("_y", "Y_BF16", self.y_bf16)];
            for (suffix, define, _) in flags.into_iter().filter(|f| f.2) {
                entry.push_str(suffix);
                defines.push_str(&format!("#define {define} 1\n"));
            }
            defines.push_str(&match self.one {
                true => crate::one::defines(self.most),
                false => {
                    let [a, b] = self.kinds.map(|k| k.info().0);
                    let strips = self.columns();
                    format!(
                        "#define KIND_A {a}\n#define KIND_B {b}\n#define TILE {rows}\n\
                         #define SPLIT {split}u\n#define STRIPS {strips}\n#define TEAM {team}\n"
                    )
                }
            });
            defines.push_str(&format!("#define XROWS_ENTRY {entry}\n"));
            (
                Box::leak(
                    format!("{defines}{COMMON}{ROWS}{short}{STRIPS}{kernel}").into_boxed_str(),
                ),
                Box::leak(entry.into_boxed_str()),
            )
        })
    }

    /// Cost of `mats` over `inputs` operands of `m` rows.
    pub(crate) fn load(&self, m: usize, mats: &[Mat], inputs: &[usize], epi: Vec<f64>) -> Load {
        let elem = |bf16: bool| if bf16 { 2 } else { 4 };
        let weights: Vec<f64> = (mats.iter())
            .map(|w| w.form.bytes(w.n * w.k) as f64)
            .collect();
        let threads = self.groups(mats) * self.threads();
        let steps = |w: &Mat| (w.n.div_ceil(self.rows) * (w.k / STEP_K)) as f64;
        // A sub-group runs its strips' steps one after another.
        let trips = mats.iter().map(steps).sum::<f64>() * LANES as f64 / threads as f64;
        // Idle lanes reread one row, so only `m` rows move.
        let input = (elem(self.x_bf16) * STEP_K * m.min(LANES)) as f64 / LANES as f64;
        let weight = weights.iter().sum::<f64>() / (threads as f64 * trips);
        let decode = self.kinds.map(|k| k.info().1);
        let outputs: usize = match self.entry {
            Entry::Parts { .. } => mats.iter().map(|w| w.n).sum(),
            _ => mats[0].n,
        };
        let mut reads = weights;
        reads.extend(inputs.iter().map(|k| (elem(self.x_bf16) * m * k) as f64));
        reads.extend(epi);
        Load {
            threads,
            group: self.threads(),
            trips,
            trip: Ops {
                decode: decode[0].max(decode[1]) * self.rows as f64,
                bf16_flops: (2 * STEP_K * self.rows) as f64,
                loads: 1.0,
                width: weight + input,
                fresh: 1.0,
                ..Ops::default()
            },
            reads,
            written: (elem(self.y_bf16) * m * outputs) as f64,
            flight: weight,
            group_bytes: self.group_bytes() as f64,
        }
    }
}

/// The B70's geometry knobs under `specs`.
#[cfg(any(test, feature = "testutil"))]
pub(crate) fn chip_tune(specs: &[&str]) -> Tune<'static> {
    let target = tessera_lower::module::Target {
        rows: 1,
        chip: "0xe223",
    };
    let mut knobs = tessera_lower::Knobs::default();
    // Unless `specs` say more, every shape has its own text.
    let own = "intel_xrows:one=";
    if !specs.iter().any(|spec| spec.starts_with(own)) {
        knobs.parse(&format!("{own}0")).expect("a knob");
    }
    for spec in specs {
        knobs.parse(spec).expect("a knob");
    }
    Tune::at(Box::leak(Box::new(knobs)), target)
}
