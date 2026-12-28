//! Picked MXFP4 products for few token rows, reads in flight.

use std::fmt::Write;

use tessera_device::io::x_accepts;
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Kernel, Launch, Load, Ops, Shape, Source, Step, load_key};

use crate::common::{COMMON_KERNEL, Mx4Site, Mx4Tune, build_defs};
use crate::{GUESS, Leaked, group_needs, intel, leak_cached};

/// OpenCL source body for both entries.
const LANES_KERNEL: &str = include_str!("flight.kernel");

/// Output rows of one thread.
const LANES: usize = 16;

/// Inputs in one run of four blocks.
const RUN: usize = 128;

/// Largest work-group of the chip.
const MAX_GROUP: usize = 1024;

/// Block reads take surfaces below this many bytes and rows.
const MAX_SURFACE: usize = 1 << 24;

/// Entry symbol for up products.
pub(crate) const UP_ENTRY: &str = "intel_mxfp4_up_lanes";

/// Entry symbol for down products with their mix.
pub(crate) const MIX_ENTRY: &str = "intel_mxfp4_mix_lanes";

/// How threads share one expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Cut {
    pub(crate) n: usize,
    pub(crate) k: usize,
    /// Weight rows between two lanes.
    pub(crate) step: usize,
    /// Threads sharing sixteen output rows.
    pub(crate) split: usize,
    /// Input runs a thread reads at once.
    pub(crate) units: usize,
    pub(crate) chunks: usize,
    /// Threads that add up to one part.
    pub(crate) team: usize,
    /// Neighbouring tiles that start one after the other.
    pub(crate) near: usize,
}

impl Cut {
    /// The cut of an expert, if block reads fit it.
    pub(crate) fn of(
        [n, k]: [usize; 2],
        [stride, offset]: [usize; 2],
        split: usize,
    ) -> Option<Self> {
        let row = k / 32 * 17;
        // Surfaces need a pitch of whole 16 bytes.
        let step = (1..=4).find(|s| (s * row).is_multiple_of(16))?;
        let whole = |rows: usize| (rows * row).is_multiple_of(64);
        let runs = k / RUN;
        if (step * row).max(n) >= MAX_SURFACE
            || !k.is_multiple_of(RUN)
            || !n.is_multiple_of(LANES * step)
            || !whole(stride)
            || !whole(offset)
            || !runs.is_multiple_of(split)
        {
            return None;
        }
        let (units, chunks) = match runs / split {
            each @ 1..=3 => (each, 1),
            each if each.is_multiple_of(4) => (2, each / 2),
            _ => return None,
        };
        Some(Self {
            n,
            k,
            step,
            split,
            units,
            chunks,
            team: 1,
            near: 1,
        })
    }

    /// Up to `most` neighbouring tiles run side by side.
    pub(crate) fn beside(self, most: usize) -> Self {
        let tiles = self.n / LANES;
        let near = (1..=most).rev().find(|t| tiles.is_multiple_of(*t));
        Self {
            near: near.unwrap_or(1),
            ..self
        }
    }

    /// Twice the threads, with additions in the same order.
    pub(crate) fn finer(self) -> Self {
        match self {
            Self { chunks: 2, .. } => Self {
                split: 2 * self.split,
                chunks: 1,
                team: 2,
                ..self
            },
            _ => self,
        }
    }
}

/// Launch numbers in the text, as arguments cost a load.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Fixed {
    pub(crate) count: usize,
    pub(crate) stride: usize,
    pub(crate) offset: usize,
    pub(crate) repeat: usize,
    pub(crate) first: usize,
    /// Picks mixed into one output row, for down products.
    pub(crate) top: Option<usize>,
}

/// Number formats and epilogue of one build.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Forms {
    pub(crate) x_bf16: bool,
    pub(crate) y_bf16: bool,
    pub(crate) g_bf16: bool,
    pub(crate) relu2: bool,
    pub(crate) mid_bf16: bool,
    pub(crate) clamp_bits: u32,
}

/// Builds and caches the source text of one shape.
pub(crate) fn lanes_text(cut: Cut, fixed: Fixed, forms: Forms) -> &'static str {
    static CACHE: Leaked<(Cut, Fixed, Forms), str> = Leaked::new();
    leak_cached(&CACHE, (cut, fixed, forms), || {
        let mut defs = build_defs(
            forms.x_bf16,
            forms.y_bf16,
            forms.g_bf16,
            forms.relu2,
            forms.mid_bf16,
            forms.clamp_bits,
        );
        for (name, value) in [
            ("N", Some(cut.n)),
            ("K", Some(cut.k)),
            ("ROW", Some(cut.k / 128 * 17)),
            ("STEP", Some(cut.step)),
            ("SPLIT", Some(cut.split)),
            ("UNITS", Some(cut.units)),
            ("CHUNKS", Some(cut.chunks)),
            ("TEAM", Some(cut.team)),
            ("NEAR", Some(cut.near)),
            ("COUNT", Some(fixed.count)),
            ("STRIDE", Some(fixed.stride)),
            ("OFFSET", Some(fixed.offset)),
            ("REPEAT", Some(fixed.repeat)),
            ("FIRST", Some(fixed.first)),
            ("TOP", fixed.top),
        ] {
            if let Some(value) = value {
                let _ = writeln!(defs, "#define L_{name} {value}u");
            }
        }
        format!("{defs}{COMMON_KERNEL}{LANES_KERNEL}")
    })
}

/// Intel Xe2 kernel with one lane per output row.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.entry(),
    sizes = [self.site.rows, self.site.n, self.site.k],
    work = self.site.rows * self.site.n * self.site.k,
    guess = GUESS,
    accepts = lanes_accepts,
    emits = x_accepts(self.forms.y_bf16, form),
    needs = group_needs(self.threads() * 4, self.threads()),
    order = Order::PerConfig,
    source = lanes_source(self),
    launches = lanes_launches,
    shape = self.grid(),
    load = lanes_load,
    load_key = load_key((
        (self.site.rows, self.site.x_rows),
        (self.cut, self.fixed, self.forms),
        self.site.form.name(),
    )),
)]
pub(crate) struct IntelMxfp4Lanes {
    site: Mx4Site,
    cut: Cut,
    fixed: Fixed,
    forms: Forms,
}

impl IntelMxfp4Lanes {
    /// The kernel for `site`, where its knobs allow `toks` rows.
    pub(crate) fn fit(
        site: Mx4Site,
        toks: usize,
        top: Option<usize>,
        forms: Forms,
        tune: &Mx4Tune,
    ) -> Option<Self> {
        if !(tune.lane_min_rows()..=tune.lane_max_rows()).contains(&toks) {
            return None;
        }
        let split = match top {
            Some(_) => tune.lane_mix_split(),
            None => tune.lane_up_split(),
        };
        let mut cut = Cut::of([site.n, site.k], [site.stride, site.offset], split)?;
        if toks >= tune.lane_fine_rows() {
            cut = cut.finer();
        }
        let fixed = Fixed {
            count: site.count,
            stride: site.stride,
            offset: site.offset,
            repeat: site.repeat,
            first: site.first,
            top,
        };
        let made = Self {
            site,
            cut: cut.beside(tune.lane_near()),
            fixed,
            forms,
        };
        let fits = made.picks() <= LANES && made.threads() <= MAX_GROUP;
        fits.then_some(made)
    }

    fn entry(&self) -> &'static str {
        match self.fixed.top {
            Some(_) => MIX_ENTRY,
            None => UP_ENTRY,
        }
    }

    fn picks(&self) -> usize {
        self.fixed.top.unwrap_or(1)
    }

    fn threads(&self) -> usize {
        LANES * self.cut.split * self.picks()
    }

    /// Few tiles a row, so shared experts are still cached.
    fn grid(&self) -> Shape {
        let rows = self.site.rows / self.picks();
        let Cut { n, near, .. } = self.cut;
        Shape::grid((rows * near, n / LANES / near), self.threads())
    }
}

fn lanes_accepts(k: &IntelMxfp4Lanes, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(k.forms.x_bf16, form),
        1 => form.name() == k.site.form.name(),
        2 => form.name() == "u32",
        3 => k.fixed.top.is_some() && x_accepts(k.forms.g_bf16, form),
        _ => false,
    }
}

fn lanes_source(k: &IntelMxfp4Lanes) -> Source {
    intel((lanes_text(k.cut, k.fixed, k.forms), k.entry()))
}

fn lanes_launches(k: &IntelMxfp4Lanes, step: &Step) -> Vec<Launch> {
    // Arenas start at a page, their slots at 256 bytes.
    let at = step.reads[1].offset;
    assert!(at.is_multiple_of(64), "experts at byte {at} of an arena");
    vec![Launch::plain(step, &[], k.grid())]
}

fn lanes_load(k: &IntelMxfp4Lanes, _: usize) -> Option<Load> {
    let s = &k.site;
    let bytes = |bf16: bool, len: usize| (if bf16 { 2 * len } else { 4 * len }) as f64;
    let mut reads = vec![
        bytes(k.forms.x_bf16, s.x_rows * s.k),
        s.form.bytes(s.rows * s.n * s.k) as f64,
        (4 * s.rows) as f64,
    ];
    if k.fixed.top.is_some() {
        reads.push(bytes(k.forms.g_bf16, s.rows));
    }
    Some(Load {
        threads: s.rows * s.n * k.cut.split,
        group: k.threads(),
        trips: (k.cut.units * k.cut.chunks) as f64,
        trip: Ops {
            float: 140.0,
            int: 390.0,
            loads: 3.0,
            width: 32.0,
            fresh: 1.0,
            ..Ops::default()
        },
        reads,
        written: bytes(k.forms.y_bf16, s.rows / k.picks() * s.n),
        flight: (k.cut.units * k.cut.chunks.min(2) * 68) as f64,
        group_bytes: (k.threads() * 4) as f64,
    })
}
