//! Down products of few rows, with mix, over live inputs.

use std::fmt::Write;

use tessera_device::form_bf16;
use tessera_device::io::x_accepts;
use tessera_graph::Order;
use tessera_linear::match_mix;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Compute, Draft, Kernel, Launch, Load, Ops, Read, Shape, Source, Step, T, Tree, load_key,
};

use crate::common::{
    COMMON_KERNEL, LINES, LINES_KERNEL, Mx4Site, Mx4Tune, build_defs, lined_site, mx4_on, mx4_tune,
    token_rows,
};
use crate::flight::{Fixed, Forms};
use crate::{GUESS, INTEL_LACKS, Leaked, group_needs, intel, leak_cached};

/// OpenCL source body.
const LIVE_KERNEL: &str = include_str!("live.kernel");

/// Entry symbol of every build.
pub const LIVE_ENTRY: &str = "intel_mxfp4_mix_live";

/// Inputs of a chunk, four of them make an expert.
const CHUNK: usize = 256;

/// How threads share the picks of a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Cut {
    pub(crate) n: usize,
    pub(crate) k: usize,
    /// Threads that share the inputs of one expert.
    pub(crate) split: usize,
    /// Outputs of a thread.
    pub(crate) wide: usize,
}

impl Cut {
    /// The cut that is fastest for `toks` rows.
    fn of(site: &Mx4Site, toks: usize, tune: &Mx4Tune) -> Self {
        let (split, wide) = if toks <= tune.live_quarter_rows() {
            (4, 64)
        } else if toks <= tune.live_narrow_rows() {
            (2, 64)
        } else if toks <= tune.live_half_rows() {
            (2, 128)
        } else {
            (2, 256)
        };
        Self {
            n: site.n,
            k: site.k,
            split,
            wide,
        }
    }

    /// Lanes of one group.
    fn group(self, picks: usize) -> usize {
        16 * picks * self.split
    }

    /// Local memory for a row's sums.
    fn slm(self, picks: usize) -> usize {
        4 * picks * self.split * self.wide
    }

    /// Whether one group holds a row of `picks`.
    fn legal(self, picks: usize) -> bool {
        self.k == 4 * CHUNK
            && self.n.is_multiple_of(self.wide)
            && picks <= 16
            && self.group(picks) <= 1024
            && self.group(picks) >= self.wide
    }
}

/// Builds and caches the source text of one shape.
pub(crate) fn live_text(cut: Cut, fixed: Fixed, forms: Forms) -> &'static str {
    static CACHE: Leaked<(Cut, Fixed, Forms), str> = Leaked::new();
    leak_cached(&CACHE, (cut, fixed, forms), || {
        let Forms {
            x_bf16,
            y_bf16,
            g_bf16,
            mid_bf16,
            ..
        } = forms;
        let mut defs = build_defs(x_bf16, y_bf16, g_bf16, false, mid_bf16, 0);
        for (name, value) in [
            ("N", cut.n),
            ("K", cut.k),
            ("COUNT", fixed.count),
            ("FIRST", fixed.first),
            ("TOP", fixed.top.unwrap_or(1)),
            ("SPLIT", cut.split),
        ] {
            let _ = writeln!(defs, "#define V_{name} {value}u");
        }
        // The text compares it with numbers.
        let _ = writeln!(defs, "#define V_WIDE {}", cut.wide);
        format!("{defs}{COMMON_KERNEL}{LINES_KERNEL}{LIVE_KERNEL}")
    })
}

/// Intel Xe2 kernel that mixes a row's live inputs.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = LIVE_ENTRY,
    sizes = [self.toks, self.picks(), self.cut.n, self.cut.k],
    work = self.toks * self.picks() * self.cut.n * self.cut.k,
    guess = GUESS,
    accepts = live_accepts,
    emits = x_accepts(self.forms.y_bf16, form),
    needs = group_needs(self.cut.slm(self.picks()), self.cut.group(self.picks())),
    order = Order::PerConfig,
    source = live_source(self),
    launches = live_launches,
    shape = self.grid(),
    load = live_load,
    load_key = load_key((self.toks, self.cut, self.fixed, self.forms)),
)]
struct IntelMxfp4Live {
    toks: usize,
    cut: Cut,
    fixed: Fixed,
    forms: Forms,
}

impl IntelMxfp4Live {
    fn picks(&self) -> usize {
        self.fixed.top.unwrap_or(1)
    }

    fn grid(&self) -> Shape {
        let across = self.cut.n / self.cut.wide;
        Shape::grid((self.toks, across), self.cut.group(self.picks()))
    }
}

fn live_accepts(k: &IntelMxfp4Live, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(true, form),
        1 => form.name() == LINES,
        2 => form.name() == "u32",
        3 => x_accepts(k.forms.g_bf16, form),
        _ => false,
    }
}

fn live_source(k: &IntelMxfp4Live) -> Source {
    intel((live_text(k.cut, k.fixed, k.forms), LIVE_ENTRY))
}

fn live_launches(k: &IntelMxfp4Live, step: &Step) -> Vec<Launch> {
    // Lines of the cache are lines of the experts.
    for at in [step.reads[0].offset, step.reads[1].offset] {
        assert!(at.is_multiple_of(64), "a block at byte {at} of an arena");
    }
    vec![Launch::plain(step, &[], k.grid())]
}

fn live_load(k: &IntelMxfp4Live, _: usize) -> Option<Load> {
    let (picks, cut) = (k.toks * k.picks(), k.cut);
    let bytes = |bf16: bool, len: usize| (if bf16 { 2 * len } else { 4 * len }) as f64;
    let line = (cut.k / 32 * 17 * cut.n) as f64;
    Some(Load {
        threads: picks * cut.split * cut.n / cut.wide * 16,
        group: cut.group(k.picks()),
        trips: (cut.k / CHUNK / cut.split) as f64,
        // One of six inputs lives.
        trip: Ops {
            float: 300.0,
            int: 1800.0,
            loads: 60.0,
            width: 16.0,
            fresh: 1.0,
            ..Ops::default()
        },
        reads: vec![
            bytes(true, picks * cut.k),
            picks as f64 * line / 5.0,
            (4 * picks) as f64,
            bytes(k.forms.g_bf16, picks),
        ],
        written: bytes(k.forms.y_bf16, k.toks * cut.n),
        flight: 2048.0,
        group_bytes: cut.slm(k.picks()) as f64,
    })
}

fn propose_live(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let mix = match_mix(tree, at)?;
    let site = lined_site(tree, mix.down_at)?;
    let picks = mix.rows.checked_mul(mix.k_top)?;
    if site.rows != picks || site.n != mix.out_dim || site.repeat != 1 || !site.x_bf16 {
        return None;
    }
    let (tune, toks) = (mx4_tune(tree, mix.rows), token_rows(tree, mix.rows));
    let units = tree.compute_at(mix.down_at) == Compute::Bf16;
    if !units || !mx4_on(tree, mix.rows) || toks > tune.live_max_rows() {
        return None;
    }
    let kernel = IntelMxfp4Live {
        toks: mix.rows,
        cut: Cut::of(&site, toks, &tune),
        fixed: Fixed {
            count: site.count,
            stride: site.stride,
            offset: site.offset,
            repeat: site.repeat,
            first: site.first,
            top: Some(mix.k_top),
        },
        forms: Forms {
            x_bf16: true,
            y_bf16: mix.out_bf16,
            g_bf16: mix.w_bf16,
            relu2: false,
            mid_bf16: form_bf16(tree.node(mix.down_at).form)?,
            clamp_bits: 0,
        },
    };
    if !kernel.cut.legal(mix.k_top) {
        return None;
    }
    let reads = [site.x, site.w, site.ids, mix.w_t].map(Read::Node);
    Some(vec![Draft::new(kernel, reads, mix.rows * site.n)])
}

tessera_device::device_rule!(INTEL_LACKS, "intel_mxfp4_live", propose_live);
