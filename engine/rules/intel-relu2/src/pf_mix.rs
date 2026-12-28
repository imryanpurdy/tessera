//! Coalesced Intel Xe2 weighted mix rule after MXFP4 prefill.

use tessera_device::io::x_accepts;
use tessera_graph::Order;
use tessera_linear::match_mix;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Draft, Kernel, Launch, Load, Ops, Read, Shape, Step, T, Tree, load_key};

use crate::common::{COMMON_KERNEL, build_defs};
use crate::prefill::{match_lines, match_prefill};
use crate::{GUESS, INTEL_LACKS, Leaked, group_needs, intel, leak_cached};

/// Work-group thread count (two SIMD16 sub-groups).
pub(crate) const PF_MIX_THREADS: usize = 32;

/// Output columns processed per work-group (8 columns per thread).
pub(crate) const PF_MIX_TILE: usize = PF_MIX_THREADS * 8;

/// Maximum X work-groups per 2D launch.
pub(crate) const PF_MIX_MAX_GX: usize = 65_535;

const PF_MIX_KERNEL: &str = include_str!("pf_mix.kernel");

/// Precision key for one `intel_mxfp4_pf_mix` kernel build.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PfMixKey {
    pub(crate) mid_bf16: bool,
    pub(crate) g_bf16: bool,
    pub(crate) y_bf16: bool,
}

impl PfMixKey {
    /// Returns the cached OpenCL kernel source and entry name.
    pub(crate) fn source(self) -> (&'static str, &'static str) {
        static CACHE: Leaked<PfMixKey, str> = Leaked::new();
        static ENTRY: Leaked<PfMixKey, str> = Leaked::new();
        let entry = leak_cached(&ENTRY, self, || {
            let tag = |b| if b { 'b' } else { 'f' };
            format!(
                "intel_mxfp4_pf_mix_{}{}{}",
                tag(self.mid_bf16),
                tag(self.g_bf16),
                tag(self.y_bf16),
            )
        });
        let text = leak_cached(&CACHE, self, || {
            let defs = build_defs(self.mid_bf16, self.y_bf16, self.g_bf16, false, false, 0);
            format!("#define PF_MIX_ENTRY {entry}\n{defs}{COMMON_KERNEL}\n{PF_MIX_KERNEL}")
        });
        (text, entry)
    }
}

/// Coalesced Intel Xe2 top-k weighted sum for prefill down outputs.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "intel_mxfp4_pf_mix",
    sizes = [self.rows, self.k_top, self.out_dim],
    work = self.rows * self.k_top * self.out_dim,
    guess = GUESS,
    accepts = pf_mix_accepts,
    emits = x_accepts(self.y_bf16, form),
    needs = group_needs(0, PF_MIX_THREADS),
    order = Order::PerConfig,
    source = intel(self.key().source()),
    launches = pf_mix_launches,
    shape = pf_mix_shape(self.rows, self.out_dim),
    load = pf_mix_load,
    load_key = load_key((self.rows, self.k_top, self.out_dim, self.key())),
)]
pub(crate) struct IntelMxfp4PfMix {
    pub(crate) rows: usize,
    pub(crate) k_top: usize,
    pub(crate) out_dim: usize,
    pub(crate) mid_bf16: bool,
    pub(crate) g_bf16: bool,
    pub(crate) y_bf16: bool,
}

impl IntelMxfp4PfMix {
    fn key(self) -> PfMixKey {
        PfMixKey {
            mid_bf16: self.mid_bf16,
            g_bf16: self.g_bf16,
            y_bf16: self.y_bf16,
        }
    }
}

/// Computes `(gx, gy, col_tiles)` for a 2D-bounded work-group grid.
pub(crate) fn pf_mix_grid(rows: usize, out_dim: usize) -> (usize, usize, usize) {
    let col_tiles = out_dim.div_ceil(PF_MIX_TILE).max(1);
    let total = rows.saturating_mul(col_tiles).max(1);
    if total <= PF_MIX_MAX_GX {
        (total, 1, col_tiles)
    } else {
        (PF_MIX_MAX_GX, total.div_ceil(PF_MIX_MAX_GX), col_tiles)
    }
}

fn pf_mix_shape(rows: usize, out_dim: usize) -> Shape {
    let (gx, gy, _) = pf_mix_grid(rows, out_dim);
    Shape::grid((gx, gy), PF_MIX_THREADS)
}

fn pf_mix_accepts(k: &IntelMxfp4PfMix, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(k.mid_bf16, form),
        1 => x_accepts(k.g_bf16, form),
        _ => false,
    }
}

fn pf_mix_launches(k: &IntelMxfp4PfMix, step: &Step) -> Vec<Launch> {
    let (gx, gy, col_tiles) = pf_mix_grid(k.rows, k.out_dim);
    let counts = [k.rows, k.k_top, k.out_dim, col_tiles, gx];
    vec![Launch::plain(
        step,
        &counts,
        Shape::grid((gx, gy), PF_MIX_THREADS),
    )]
}

fn pf_mix_load(k: &IntelMxfp4PfMix, _: usize) -> Option<Load> {
    let mb = if k.mid_bf16 { 2 } else { 4 };
    let gb = if k.g_bf16 { 2 } else { 4 };
    let yb = if k.y_bf16 { 2 } else { 4 };
    let threads = k.rows * k.out_dim.div_ceil(8).max(1);
    Some(Load {
        threads,
        group: PF_MIX_THREADS,
        trips: k.k_top as f64,
        trip: Ops {
            loads: 1.0,
            float: 2.0,
            width: 16.0,
            fresh: 1.0,
            ..Ops::default()
        },
        reads: vec![
            (mb * k.rows * k.k_top * k.out_dim) as f64,
            (gb * k.rows * k.k_top) as f64,
        ],
        written: (yb * k.rows * k.out_dim) as f64,
        flight: 64.0,
        group_bytes: 0.0,
    })
}

pub(crate) fn propose_pf_mix(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let mix = match_mix(tree, at)?;
    let down = mix.down_at;
    let (site, pf_kern) = match_prefill(tree, down).or_else(|| match_lines(tree, down))?;
    if pf_kern.relu2 {
        return None;
    }
    let want_rows = mix.rows.checked_mul(mix.k_top)?;
    if site.rows != want_rows || site.n != mix.out_dim {
        return None;
    }
    let (gx, gy, col_tiles) = pf_mix_grid(mix.rows, mix.out_dim);
    let total_wg = mix.rows.checked_mul(col_tiles)?;
    u16::try_from(gy).ok()?;
    for v in [
        mix.rows,
        mix.k_top,
        mix.out_dim,
        col_tiles,
        gx,
        gy,
        total_wg,
    ] {
        u32::try_from(v).ok()?;
    }
    let kernel = IntelMxfp4PfMix {
        rows: mix.rows,
        k_top: mix.k_top,
        out_dim: mix.out_dim,
        mid_bf16: pf_kern.y_bf16,
        g_bf16: mix.w_bf16,
        y_bf16: mix.out_bf16,
    };
    let reads = [Read::Node(mix.down_at), Read::Node(mix.w_t)];
    Some(vec![Draft::new(kernel, reads, mix.rows * mix.out_dim)])
}

tessera_device::device_rule!(INTEL_LACKS, "intel_mxfp4_pf_mix", propose_pf_mix);
