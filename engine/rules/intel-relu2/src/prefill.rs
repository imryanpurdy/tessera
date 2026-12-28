//! Expert-grouped XMX DPAS prefill MXFP4 matmul rule.

use tessera_device::form_bf16;
use tessera_device::io::x_accepts;
use tessera_graph::Order;
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Ops, Read, Shape, Step, T, Tree, load_key,
};

use crate::common::{
    COMMON_KERNEL, Mx4Site, Mx4Tune, build_defs, check_site, lined_site, match_relu2, mx4_on,
    mx4_tune, token_rows, use_prefill,
};
use crate::group::{group_draft, max_tiles, meta_len};
use crate::prefill_tile::{line_drafts, tile_drafts};
use crate::{GUESS, INTEL_LACKS, Leaked, group_needs, intel, leak_cached};

/// Rows per expert super-tile in grouped XMX DPAS prefill.
pub(crate) const PF_BM: usize = 64;

/// Output columns per work-group in grouped XMX DPAS prefill.
pub(crate) const PF_BN: usize = 64;

/// Work-group thread count (8 SIMD16 sub-groups).
pub(crate) const PF_THREADS: usize = 128;

/// Shared local memory bytes for tiles, LUT, scales, and rows.
pub(crate) const PF_SLM: usize = 2 * (2048 * 2 + 1024 * 4 + 64 * 4) + 256 * 4 + 64 * 4 * 2;

const PF_KERNEL: &str = include_str!("prefill.kernel");

/// Compiled OpenCL text and entry key for one prefill variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PfKey {
    pub(crate) x_bf16: bool,
    pub(crate) y_bf16: bool,
    pub(crate) relu2: bool,
    pub(crate) mid_bf16: bool,
    pub(crate) clamp_bits: u32,
}

impl PfKey {
    /// Returns the cached OpenCL kernel source and entry name.
    pub(crate) fn source(self) -> (&'static str, &'static str) {
        static CACHE: Leaked<PfKey, str> = Leaked::new();
        static ENTRY: Leaked<PfKey, str> = Leaked::new();
        let entry = leak_cached(&ENTRY, self, || {
            let io = match (self.x_bf16, self.y_bf16) {
                (false, false) => "ff",
                (true, false) => "bf",
                (false, true) => "fb",
                (true, true) => "bb",
            };
            let act = match (self.relu2, self.mid_bf16, self.clamp_bits) {
                (false, _, _) => String::new(),
                (true, false, 0) => "_r2".to_string(),
                (true, true, 0) => "_mr2".to_string(),
                (true, false, cb) => format!("_cr2_{cb:08x}"),
                (true, true, cb) => format!("_mcr2_{cb:08x}"),
            };
            format!("intel_mxfp4_pf_{io}{act}")
        });
        let text = leak_cached(&CACHE, self, || {
            let defs = build_defs(
                self.x_bf16,
                self.y_bf16,
                false,
                self.relu2,
                self.mid_bf16,
                self.clamp_bits,
            );
            format!("#define PF_ENTRY {entry}\n{defs}{COMMON_KERNEL}\n{PF_KERNEL}")
        });
        (text, entry)
    }
}

/// Grouped Xe2 XMX BF16 DPAS picked MXFP4 prefill kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "intel_mxfp4_pf",
    sizes = [self.rows, self.n, self.k],
    work = self.rows * self.n * self.k,
    guess = GUESS,
    accepts = pf_accepts,
    emits = x_accepts(self.y_bf16, form),
    needs = group_needs(PF_SLM, PF_THREADS),
    order = Order::PerConfig,
    source = intel(self.key().source()),
    launches = pf_launches,
    shape = Shape::grid((self.n.div_ceil(PF_BN), self.max_tiles), PF_THREADS),
    load = pf_load,
    load_key = load_key((
        self.rows,
        self.n,
        self.k,
        self.count,
        self.stride,
        self.offset,
        self.repeat,
        self.max_tiles,
        self.key(),
        self.form.name(),
    )),
)]
pub(crate) struct IntelMxfp4Pf {
    pub(crate) rows: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) count: usize,
    pub(crate) stride: usize,
    pub(crate) offset: usize,
    pub(crate) repeat: usize,
    pub(crate) max_tiles: usize,
    pub(crate) x_bf16: bool,
    pub(crate) y_bf16: bool,
    pub(crate) relu2: bool,
    pub(crate) mid_bf16: bool,
    pub(crate) clamp_bits: u32,
    pub(crate) form: &'static dyn Stored,
}

impl IntelMxfp4Pf {
    pub(crate) fn key(self) -> PfKey {
        PfKey {
            x_bf16: self.x_bf16,
            y_bf16: self.y_bf16,
            relu2: self.relu2,
            mid_bf16: self.mid_bf16,
            clamp_bits: self.clamp_bits,
        }
    }
}

fn pf_accepts(k: &IntelMxfp4Pf, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(k.x_bf16, form),
        1 => form.name() == k.form.name(),
        2 => matches!(form.name(), "u32" | "f32"),
        _ => false,
    }
}

fn pf_launches(k: &IntelMxfp4Pf, step: &Step) -> Vec<Launch> {
    let mut args = vec![step.read(0), step.read(1), step.read(2), step.out()];
    args.extend([k.n, k.k, k.count, k.stride, k.offset, k.repeat, k.max_tiles].map(Arg::count));
    vec![Launch {
        args,
        shape: Shape::grid((k.n.div_ceil(PF_BN), k.max_tiles), PF_THREADS),
    }]
}

pub(crate) fn pf_load(k: &IntelMxfp4Pf, _: usize) -> Option<Load> {
    let active = k.rows.min(k.count).max(1);
    let tiles = k.rows.div_ceil(PF_BM).max(active);
    let across = k.n.div_ceil(PF_BN);
    let xb = if k.x_bf16 { 2 } else { 4 };
    let yb = if k.y_bf16 { 2 } else { 4 };
    let w_row = (k.k / 32) * 17;
    let meta_words = meta_len(k.rows, k.count, PF_BM).unwrap_or(k.rows);
    Some(Load {
        threads: across * tiles * PF_THREADS,
        group: PF_THREADS,
        trips: (k.k / 32).max(1) as f64,
        reads: vec![
            (xb * k.rows * k.k) as f64,
            (tiles * k.n * w_row) as f64,
            (4 * meta_words) as f64,
        ],
        written: (yb * k.rows * k.n) as f64,
        flight: 512.0,
        group_bytes: PF_SLM as f64,
        trip: Ops {
            float: 16.0,
            int: 4.0,
            loads: 2.0,
            width: 16.0,
            fresh: 1.0,
            ..Ops::default()
        },
    })
}

/// Validates and builds the prefill kernel plus validated site.
pub(crate) fn match_prefill(tree: &Tree, at: T) -> Option<(Mx4Site, IntelMxfp4Pf)> {
    let many = |site: &Mx4Site, tune: &Mx4Tune| use_prefill(site.rows, tune);
    match_stored(tree, at, check_site, many)
}

/// The same for experts in lines, above few token rows.
pub(crate) fn match_lines(tree: &Tree, at: T) -> Option<(Mx4Site, IntelMxfp4Pf)> {
    let many = |site: &Mx4Site, tune: &Mx4Tune| {
        let few = tune.live_max_rows();
        few > 0 && token_rows(tree, site.x_rows) > few
    };
    match_stored(tree, at, lined_site, many)
}

fn match_stored(
    tree: &Tree,
    at: T,
    stored: fn(&Tree, T) -> Option<Mx4Site>,
    many: impl Fn(&Mx4Site, &Mx4Tune) -> bool,
) -> Option<(Mx4Site, IntelMxfp4Pf)> {
    let y_bf16 = form_bf16(writable(tree.node(at).form))?;
    let (mat, relu2, mid_bf16, clamp_bits) = match match_relu2(tree, at) {
        Some((m, mid, cb)) => (m, true, mid, cb),
        None => (at, false, false, 0),
    };
    if tree.compute_at(mat) != Compute::Bf16 {
        return None;
    }
    let site = stored(tree, mat)?;
    if !mx4_on(tree, site.x_rows) || !many(&site, &mx4_tune(tree, site.x_rows)) {
        return None;
    }
    if tree.elements(at) != site.rows.checked_mul(site.n)? {
        return None;
    }
    let mt = max_tiles(site.rows, site.count, PF_BM)?;
    let ml = meta_len(site.rows, site.count, PF_BM)?;
    u16::try_from(mt).ok()?;
    u32::try_from(ml).ok()?;
    u32::try_from(site.n.div_ceil(PF_BN)).ok()?;
    let kern = IntelMxfp4Pf {
        rows: site.rows,
        n: site.n,
        k: site.k,
        count: site.count,
        stride: site.stride,
        offset: site.offset,
        repeat: site.repeat,
        max_tiles: mt,
        x_bf16: site.x_bf16,
        y_bf16,
        relu2,
        mid_bf16,
        clamp_bits,
        form: site.form,
    };
    Some((site, kern))
}

fn propose_prefill(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if let Some((site, kern)) = match_lines(tree, at) {
        return line_drafts(tree, &site, &kern);
    }
    let (site, kern) = match_prefill(tree, at)?;
    if let Some(drafts) = tile_drafts(tree, &site, &kern) {
        return Some(drafts);
    }
    let (grp, mt, _) = group_draft(site.rows, site.count, site.first, PF_BM, site.ids)?;
    if mt != kern.max_tiles {
        return None;
    }
    Some(vec![
        grp,
        Draft::new(
            kern,
            [Read::Node(site.x), Read::Node(site.w), Read::Draft(0)],
            site.rows * site.n,
        ),
    ])
}

fn why_prefill(tree: &Tree, at: T) -> Option<String> {
    let mat = match_relu2(tree, at).map_or(at, |(m, _, _)| m);
    if let Some(site) = lined_site(tree, mat) {
        let few = mx4_tune(tree, site.x_rows).live_max_rows();
        return Some(format!(
            "experts in lines go with a mix up to {few} rows, with the product before them above"
        ));
    }
    let site = check_site(tree, mat)?;
    let mut why = Vec::new();
    if tree.compute_at(mat) != Compute::Bf16 {
        why.push("compute is not bf16".to_string());
    }
    if !mx4_on(tree, site.x_rows) {
        why.push("intel_picked_mxfp4:on=0".to_string());
    }
    let tune = mx4_tune(tree, site.x_rows);
    if !use_prefill(site.rows, &tune) {
        why.push(format!("rows {} below prefill threshold", site.rows));
    }
    (!why.is_empty()).then(|| why.join("; "))
}

tessera_device::device_rule!(
    INTEL_LACKS,
    "intel_mxfp4_pf",
    propose_prefill,
    why = why_prefill
);
