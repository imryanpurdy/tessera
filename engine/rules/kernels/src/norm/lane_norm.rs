//! RMS norm, one SIMD group or one block per row.

use crate::WIDE;
use crate::norm::add_rms_norm::{round_bf16, round_bf16_inline};

const NO_RELOAD: bool = false;
use tessera_codegen::prelude::*;
use tessera_graph::Order;
use tessera_lower::form::{F32_FORM, Load as Stored, plain, plan_entry, writable};
use tessera_lower::{
    Draft, Kernel, Launch, Load, Needs, Shape, Source, Step, T, ToArg, Tree, sites,
};

pub(crate) use super::{
    CACHE_TRIPS, MAX_WARPS, RowCfg, WARPS, block_threads, cache_trips, exact_trips, rms_plus_one,
    row_tag,
};

/// Reduces per-thread partial sums across all warps in a block.
#[kernel]
pub(crate) fn block_sum(
    acc: f32,
    #[build] lanes: u32,
    #[build] warps: u32,
    #[build] cap: u32,
) -> f32 {
    let mut red = shared::<f32>(cap);
    if lane() == 0 {
        red[lid() / lanes] = acc;
    }
    barrier();
    let mut tot = 0.0f32;
    for w_i in 0..warps {
        tot += red[w_i];
    }
    tot
}

/// Sums the row inputs, or the fused hyper-connection prologue.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn recompute4(
    #[form(hyper_form)] hyper: Buf<Dyn>,
    #[form(inj_form)] inj: Buf<Dyn>,
    #[form(a_form)] a: Buf<Dyn>,
    #[form(b_form)] b: Buf<Dyn>,
    #[form(c_form)] c: Buf<Dyn>,
    #[form(in_bias_form)] in_bias: Buf<Dyn>,
    #[form(sum_form)] sum_out: BufMut<Dyn>,
    off: u64,
    inoff: u64,
    col: u64,
    ycol: u64,
    inj_at: u64,
    #[build] hyper_form: &'static dyn Stored,
    #[build] inj_form: &'static dyn Stored,
    #[build] a_form: &'static dyn Stored,
    #[build] b_form: &'static dyn Stored,
    #[build] c_form: &'static dyn Stored,
    #[build] in_bias_form: &'static dyn Stored,
    #[build] sum_form: &'static dyn Stored,
    #[build] add2: bool,
    #[build] add3: bool,
    #[build] add_bias: bool,
    #[build] reload_sum: bool,
    #[build] hc_post: bool,
    #[build] hc_bf16: bool,
    #[build] hc_at: u32,
) -> F32x4 {
    let mut s = F32x4::new(0.0f32, 0.0f32, 0.0f32, 0.0f32);
    if reload_sum {
        s = sum_out.load4(off);
    } else {
        if hc_post {
            let g = hyper.load4(off);
            let y = a.load4(ycol);
            let w = inj[inj_at];
            let mut h = F32x4::new(g.x + y.x * w, g.y + y.y * w, g.z + y.z * w, g.w + y.w * w);
            if hc_bf16 {
                h = F32x4::new(
                    round_bf16(h.x),
                    round_bf16(h.y),
                    round_bf16(h.z),
                    round_bf16(h.w),
                );
            }
            s = h;
            if add2 {
                let vb = b.load4(off);
                if hc_at == 2 {
                    s = F32x4::new(vb.x, vb.y, vb.z, vb.w);
                } else {
                    s = F32x4::new(h.x + vb.x, h.y + vb.y, h.z + vb.z, h.w + vb.w);
                }
            }
            if add3 {
                let vc = c.load4(off);
                s = F32x4::new(s.x + vc.x, s.y + vc.y, s.z + vc.z, s.w + vc.w);
                if hc_at >= 2 {
                    s = F32x4::new(s.x + h.x, s.y + h.y, s.z + h.z, s.w + h.w);
                }
            }
        } else {
            // A packed load decodes per lane and cannot take `+=`.
            let va = a.load4(inoff);
            s = F32x4::new(va.x, va.y, va.z, va.w);
            if add2 {
                let vb = b.load4(inoff);
                s = F32x4::new(s.x + vb.x, s.y + vb.y, s.z + vb.z, s.w + vb.w);
            }
            if add3 {
                let vc = c.load4(inoff);
                s = F32x4::new(s.x + vc.x, s.y + vc.y, s.z + vc.z, s.w + vc.w);
            }
            if add_bias {
                let vd = in_bias.load4(col);
                s = F32x4::new(s.x + vd.x, s.y + vd.y, s.z + vd.z, s.w + vd.w);
            }
        }
    }
    s
}

/// Scales four values by `inv`, optional weight and bias.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn scale_store4(
    #[form(w_form)] w: Buf<Dyn>,
    #[form(bias_form)] bias: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    off: u64,
    col: u64,
    x: f32,
    y: f32,
    z: f32,
    v: f32,
    inv: f32,
    #[build] w_form: &'static dyn Stored,
    #[build] bias_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
    #[build] weighted: bool,
    #[build] plus_one: bool,
    #[build] biased: bool,
) {
    let mut o = F32x4::zero();
    let rx = x * inv;
    let ry = y * inv;
    let rz = z * inv;
    let rv = v * inv;
    if weighted {
        let g = w.load4(col);
        if plus_one {
            o.x = rx + rx * g.x;
            o.y = ry + ry * g.y;
            o.z = rz + rz * g.z;
            o.w = rv + rv * g.w;
        } else {
            o.x = rx * g.x;
            o.y = ry * g.y;
            o.z = rz * g.z;
            o.w = rv * g.w;
        }
    } else {
        o.x = rx;
        o.y = ry;
        o.z = rz;
        o.w = rv;
    }
    if biased {
        let d = bias.load4(col);
        o.x += d.x;
        o.y += d.y;
        o.z += d.z;
        o.w += d.w;
    }
    out.store4(off, o);
}

/// Sums rows, optionally saves the sum, and norms.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn rms_norm_lanes<const WIDE: u32>(
    #[form(a_form)] a: Buf<Dyn>,
    #[form(b_form)] b: Buf<Dyn>,
    #[form(c_form)] c: Buf<Dyn>,
    #[form(in_bias_form)] in_bias: Buf<Dyn>,
    #[form(w_form)] w: Buf<Dyn>,
    #[form(bias_form)] bias: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    #[form(sum_form)] mut sum_out: BufMut<Dyn>,
    #[form(hyper_form)] hyper: Buf<Dyn>,
    #[form(inj_form)] inj: Buf<Dyn>,
    rows: u32,
    width: u32,
    eps: f32,
    in_stride: u32,
    in_off: u32,
    #[build] lanes: u32,
    #[build] a_form: &'static dyn Stored,
    #[build] b_form: &'static dyn Stored,
    #[build] c_form: &'static dyn Stored,
    #[build] in_bias_form: &'static dyn Stored,
    #[build] w_form: &'static dyn Stored,
    #[build] bias_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
    #[build] sum_form: &'static dyn Stored,
    #[build] hyper_form: &'static dyn Stored,
    #[build] inj_form: &'static dyn Stored,
    #[build] add2: bool,
    #[build] add3: bool,
    #[build] add_bias: bool,
    #[build] center: bool,
    #[build] weighted: bool,
    #[build] plus_one: bool,
    #[build] w_groups: u32,
    #[build] biased: bool,
    #[build] save_sum: bool,
    #[build] reload_sum: bool,
    #[build] strided_in: bool,
    #[build] hc_post: bool,
    #[build] round_bf16: bool,
    #[build] hc_at: u32,
    #[build] hc: u32,
    #[build] block: bool,
    #[build] warps: u32,
    #[build] shared_cap: u32,
    #[build] use_cache: bool,
    #[build] cached: u32,
    #[build] cache_cap: u32,
    #[build] cache_slots: usize,
    #[build] ahead: u32,
    #[build] exact: bool,
) {
    let group_w = if block { warps * lanes } else { lanes };
    let row = gid() / group_w;
    if row >= rows {
        return;
    }
    let at = row as u64 * width as u64;
    let w_at = if w_groups > 1 {
        (row % w_groups) as u64 * width as u64
    } else {
        0u64
    };
    let mut in_at = at;
    if strided_in {
        in_at = row as u64 * in_stride as u64 + in_off as u64;
    }
    // Prologue reads stream `row / hc` row of `y`.
    let y_at = if hc_post {
        (row / hc) as u64 * width as u64
    } else {
        in_at
    };
    let inj_at = row as u64;
    let first = if block { lid() } else { lane() };
    let mut vals = local::<f32>(cache_slots);
    let mut acc = 0.0f32;
    let mut mean = 0.0f32;
    if use_cache {
        for t in (0..cached).unroll(cache_cap) {
            let i = first * WIDE + t * (group_w * WIDE);
            if exact || i < width {
                let off = at + i as u64;
                let s = recompute4(
                    hyper,
                    inj,
                    a,
                    b,
                    c,
                    in_bias,
                    sum_out,
                    off,
                    in_at + i as u64,
                    i as u64,
                    y_at + i as u64,
                    inj_at,
                    hyper_form,
                    inj_form,
                    a_form,
                    b_form,
                    c_form,
                    in_bias_form,
                    sum_form,
                    add2,
                    add3,
                    add_bias,
                    NO_RELOAD,
                    hc_post,
                    round_bf16,
                    hc_at,
                );
                if save_sum {
                    sum_out.store4(off, s);
                }
                let idx = (t * WIDE) as usize;
                vals[idx] = s.x;
                vals[idx + 1] = s.y;
                vals[idx + 2] = s.z;
                vals[idx + 3] = s.w;
                if center {
                    acc += (s.x + s.y) + (s.z + s.w);
                } else {
                    acc += s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
                }
            }
        }
    } else {
        for i in (first * WIDE..width).by(group_w * WIDE).unroll(ahead) {
            let off = at + i as u64;
            let s = recompute4(
                hyper,
                inj,
                a,
                b,
                c,
                in_bias,
                sum_out,
                off,
                in_at + i as u64,
                i as u64,
                y_at + i as u64,
                inj_at,
                hyper_form,
                inj_form,
                a_form,
                b_form,
                c_form,
                in_bias_form,
                sum_form,
                add2,
                add3,
                add_bias,
                NO_RELOAD,
                hc_post,
                round_bf16,
                hc_at,
            );
            if save_sum {
                sum_out.store4(off, s);
            }
            if center {
                acc += (s.x + s.y) + (s.z + s.w);
            } else {
                acc += s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
            }
        }
    }
    if center {
        acc = sum32(acc);
        let sum_x = if block {
            block_sum(acc, lanes, warps, shared_cap)
        } else {
            acc
        };
        mean = sum_x / width as f32;
        acc = 0.0f32;
        if use_cache {
            for t in (0..cached).unroll(cache_cap) {
                let i = first * WIDE + t * (group_w * WIDE);
                if exact || i < width {
                    let idx = (t * WIDE) as usize;
                    let dx = vals[idx] - mean;
                    let dy = vals[idx + 1] - mean;
                    let dz = vals[idx + 2] - mean;
                    let dw = vals[idx + 3] - mean;
                    vals[idx] = dx;
                    vals[idx + 1] = dy;
                    vals[idx + 2] = dz;
                    vals[idx + 3] = dw;
                    acc += dx * dx + dy * dy + dz * dz + dw * dw;
                }
            }
        } else {
            for i in (first * WIDE..width).by(group_w * WIDE).unroll(ahead) {
                let s = recompute4(
                    hyper,
                    inj,
                    a,
                    b,
                    c,
                    in_bias,
                    sum_out,
                    at + i as u64,
                    in_at + i as u64,
                    i as u64,
                    y_at + i as u64,
                    inj_at,
                    hyper_form,
                    inj_form,
                    a_form,
                    b_form,
                    c_form,
                    in_bias_form,
                    sum_form,
                    add2,
                    add3,
                    add_bias,
                    reload_sum,
                    hc_post,
                    round_bf16,
                    hc_at,
                );
                let dx = s.x - mean;
                let dy = s.y - mean;
                let dz = s.z - mean;
                let dw = s.w - mean;
                acc += dx * dx + dy * dy + dz * dz + dw * dw;
            }
        }
    }
    acc = sum32(acc);
    let tot = if block {
        block_sum(acc, lanes, warps, shared_cap)
    } else {
        acc
    };
    let inv = rsqrt(tot / width as f32 + eps);
    if use_cache {
        for t in (0..cached).unroll(cache_cap) {
            let i = first * WIDE + t * (group_w * WIDE);
            if exact || i < width {
                let idx = (t * WIDE) as usize;
                scale_store4(
                    w,
                    bias,
                    out,
                    at + i as u64,
                    w_at + i as u64,
                    vals[idx],
                    vals[idx + 1],
                    vals[idx + 2],
                    vals[idx + 3],
                    inv,
                    w_form,
                    bias_form,
                    out_form,
                    weighted,
                    plus_one,
                    biased,
                );
            }
        }
    } else {
        for i in (first * WIDE..width).by(group_w * WIDE).unroll(ahead) {
            let off = at + i as u64;
            let mut s = recompute4(
                hyper,
                inj,
                a,
                b,
                c,
                in_bias,
                sum_out,
                off,
                in_at + i as u64,
                i as u64,
                y_at + i as u64,
                inj_at,
                hyper_form,
                inj_form,
                a_form,
                b_form,
                c_form,
                in_bias_form,
                sum_form,
                add2,
                add3,
                add_bias,
                reload_sum,
                hc_post,
                round_bf16,
                hc_at,
            );
            if center {
                s.x -= mean;
                s.y -= mean;
                s.z -= mean;
                s.w -= mean;
            }
            scale_store4(
                w,
                bias,
                out,
                off,
                w_at + i as u64,
                s.x,
                s.y,
                s.z,
                s.w,
                inv,
                w_form,
                bias_form,
                out_form,
                weighted,
                plus_one,
                biased,
            );
        }
    }
}

/// An RMS norm over `rows` of `width`, one launch.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = match (self.weighted, self.block, self.plus_one) {
        (true, true, true) => "block_norm1",
        (true, true, false) => "block_norm",
        (false, true, _) => "block_rms",
        (true, false, true) => "lane_norm1",
        (true, false, false) => "lane_norm",
        (false, false, _) => "lane_rms",
    },
    launches = norm_launches,
    shape = row_shape(self.rows, self.block, self.warps, self.lanes),
    work = self.rows * self.width,
    needs = row_needs(self.block, self.warps, self.lanes),
    // Rows sum alike at any count. Other kernels differ.
    order = Order::PerConfig,
    accepts = norm_accepts,
    emits = form.name() == self.out_form.name(),
    source = norm_source,
    source_key = norm_spec(self).source_key(self.name()),
    load = norm_load,
    load_key = norm_spec(self).load_key(self.name(), self.rows, self.eps),
    unproven,
)]
pub(crate) struct LaneNorm {
    pub lanes: usize,
    pub rows: usize,
    pub width: usize,
    pub eps: f32,
    pub weighted: bool,
    pub plus_one: bool,
    pub w_groups: u32,
    pub block: bool,
    pub warps: u32,
    pub cache_trips: u32,
    pub ahead: u32,
    pub in_stride: usize,
    pub in_off: usize,
    pub x_form: &'static dyn Stored,
    pub w_form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
}

impl LaneNorm {
    fn strided_in(&self) -> bool {
        self.in_stride != self.width || self.in_off != 0
    }
}

/// Launch grid for `rows` in block or lane mode.
pub(crate) fn row_shape(rows: usize, block: bool, warps: u32, lanes: usize) -> Shape {
    if block {
        Shape::grid((rows, 1), block_threads(warps, lanes) as usize)
    } else {
        Shape::Line(rows * lanes)
    }
}

/// Device requirements for block or lane row kernels.
pub(crate) fn row_needs(block: bool, warps: u32, lanes: usize) -> Needs {
    if block {
        Needs {
            lanes,
            group_bytes: 4 * warps.max(MAX_WARPS) as usize,
            group_threads: block_threads(warps, lanes) as usize,
            ..Needs::default()
        }
    } else {
        Needs::lanes(lanes)
    }
}

fn norm_accepts(k: &LaneNorm, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.x_form.name(),
        1 => form.name() == k.w_form.name(),
        _ => !form.narrow(),
    }
}

/// Fused hyper-connection prologue parameters for `RowSpec`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HcSpec {
    pub on: bool,
    pub hc: u32,
    pub at: u32,
    pub round_bf16: bool,
    pub hyper: &'static dyn Stored,
    pub inj: &'static dyn Stored,
}

impl HcSpec {
    pub(crate) const OFF: Self = Self {
        on: false,
        hc: 1,
        at: 0,
        round_bf16: false,
        hyper: F32_FORM,
        inj: F32_FORM,
    };
}

/// Parameters for lowering a row-wise RMS norm body.
#[derive(Clone, Copy)]
pub(crate) struct RowSpec {
    pub lanes: usize,
    pub width: usize,
    pub block: bool,
    pub warps: u32,
    pub cache_trips: u32,
    pub ahead: u32,
    pub a_form: &'static dyn Stored,
    pub b_form: &'static dyn Stored,
    pub c_form: &'static dyn Stored,
    pub in_bias_form: &'static dyn Stored,
    pub w_form: &'static dyn Stored,
    pub bias_form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
    pub sum_form: &'static dyn Stored,
    pub add2: bool,
    pub add3: bool,
    pub add_bias: bool,
    pub center: bool,
    pub weighted: bool,
    pub plus_one: bool,
    pub w_groups: u32,
    pub keep_w: bool,
    pub biased: bool,
    pub save_sum: bool,
    pub reload_sum: bool,
    pub strided_in: bool,
    pub hc: HcSpec,
}

impl RowSpec {
    /// Base spec for plain row norm, overridable for fused variants.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn base(
        lanes: usize,
        width: usize,
        block: bool,
        warps: u32,
        cache_trips: u32,
        ahead: u32,
        a_form: &'static dyn Stored,
        w_form: &'static dyn Stored,
        out_form: &'static dyn Stored,
        weighted: bool,
    ) -> Self {
        Self {
            lanes,
            width,
            block,
            warps,
            cache_trips,
            ahead,
            a_form,
            b_form: F32_FORM,
            c_form: F32_FORM,
            in_bias_form: F32_FORM,
            w_form,
            bias_form: F32_FORM,
            out_form,
            sum_form: out_form,
            add2: false,
            add3: false,
            add_bias: false,
            center: false,
            weighted,
            plus_one: false,
            w_groups: 1,
            keep_w: weighted,
            biased: false,
            save_sum: false,
            reload_sum: false,
            strided_in: false,
            hc: HcSpec::OFF,
        }
    }

    /// Key over every field affecting `row_body` and entry name.
    pub(crate) fn source_key(&self, base: &str) -> tessera_lower::SourceKey {
        let s = self;
        let cached = cache_trips(s.width, s.block, s.warps, s.cache_trips, s.lanes);
        let exact = exact_trips(s.width, s.block, s.warps, s.lanes);
        let f = <dyn Stored>::name;
        let f1 = (f(s.a_form), f(s.b_form), f(s.c_form), f(s.in_bias_form));
        let f2 = (f(s.w_form), f(s.bias_form), f(s.out_form), f(s.sum_form));
        let f3 = (f(s.hc.hyper), f(s.hc.inj));
        let b1 = (s.add2, s.add3, s.add_bias, s.center, s.weighted, s.plus_one);
        let b2 = (s.keep_w, s.biased, s.save_sum, s.reload_sum, s.strided_in);
        let b3 = (exact, s.cache_trips != CACHE_TRIPS, s.block);
        let b4 = (s.hc.on, s.hc.round_bf16, s.hc.at, s.hc.hc);
        let k = (base, s.lanes, s.warps, s.ahead, cached, s.w_groups);
        tessera_lower::source_key((k, f1, f2, f3, b1, b2, b3, b4))
    }

    /// Key over every field affecting `row_load`.
    pub(crate) fn load_key(&self, base: &str, rows: usize, eps: f32) -> u64 {
        tessera_lower::load_key((self.source_key(base), self.width, rows, eps.to_bits()))
    }
}

/// Builds the IR body for a row-wise RMS norm kernel.
pub(crate) fn row_body(s: RowSpec) -> tessera_codegen::ir::Body {
    let cached = cache_trips(s.width, s.block, s.warps, s.cache_trips, s.lanes);
    let exact = exact_trips(s.width, s.block, s.warps, s.lanes);
    let (shared_cap, cache_cap) = (s.warps.max(MAX_WARPS), cached.max(1));
    let mut body = rms_norm_lanes_ir::<WIDE>(
        s.lanes as u32,
        s.a_form,
        s.b_form,
        s.c_form,
        s.in_bias_form,
        s.w_form,
        s.bias_form,
        s.out_form,
        s.sum_form,
        s.hc.hyper,
        s.hc.inj,
        s.add2,
        s.add3,
        s.add_bias,
        s.center,
        s.weighted,
        s.plus_one,
        s.w_groups,
        s.biased,
        s.save_sum,
        s.reload_sum,
        s.strided_in,
        s.hc.on,
        s.hc.round_bf16,
        s.hc.at,
        s.hc.hc,
        s.block,
        s.warps,
        shared_cap,
        cached > 0,
        cached,
        cache_cap,
        (cache_cap * WIDE) as usize,
        s.ahead,
        exact,
    );
    debug_assert!(!(s.hc.on && (cached > 0 || s.center)), "invalid hc_post");
    body.params.retain(|p| match p.name() {
        "b" => s.add2,
        "c" => s.add3,
        "in_bias" => s.add_bias,
        "w" => s.keep_w,
        "bias" => s.biased,
        "sum_out" => s.save_sum,
        "in_stride" | "in_off" => s.strided_in,
        "hyper" | "inj" => s.hc.on,
        _ => true,
    });
    body
}

/// Builds the single launch for a row-wise RMS norm kernel.
pub(crate) fn row_launches<K: Kernel + 'static>(
    k: &K,
    spec: RowSpec,
    step: &Step,
    rows: usize,
    eps: f32,
    (in_stride, in_off): (usize, usize),
) -> Vec<Launch> {
    let scalar = |name: &str| match name {
        "rows" => rows.arg(),
        "width" => spec.width.arg(),
        "eps" => eps.arg(),
        "in_stride" => in_stride.arg(),
        "in_off" => in_off.arg(),
        other => panic!("row norm has no field `{other}`"),
    };
    let shape = row_shape(rows, spec.block, spec.warps, spec.lanes);
    let ty = std::any::TypeId::of::<K>();
    let body = || row_body(spec);
    vec![Launch::of_cached(
        ty,
        k.source_key(),
        body,
        step,
        false,
        &scalar,
        shape,
    )]
}

fn norm_launches(k: &LaneNorm, step: &Step) -> Vec<Launch> {
    let at = (k.in_stride, k.in_off);
    row_launches(k, norm_spec(k), step, k.rows, k.eps, at)
}

fn norm_source(k: &LaneNorm) -> Source {
    let body = row_body(norm_spec(k));
    let tag = row_tag(k.width, k.block, k.warps, k.cache_trips, k.ahead, k.lanes);
    let grp = if k.w_groups > 1 {
        format!("_g{}", k.w_groups)
    } else {
        String::new()
    };
    let st = if k.strided_in() { "_strided" } else { "" };
    let entry = plan_entry(
        &format!("{}{tag}{grp}{st}", k.name()),
        &[k.x_form.name(), k.w_form.name(), k.out_form.name()],
    );
    Source::named(body, entry)
}

/// Builds the cost-model load for a row-wise norm spec.
pub(crate) fn row_load(s: &RowSpec, rows: usize, uncached_passes: usize) -> Option<Load> {
    let body = row_body(*s);
    let elems = rows * s.width;
    let cached = cache_trips(s.width, s.block, s.warps, s.cache_trips, s.lanes) > 0;
    let mut reads = Vec::new();
    for _ in 0..if cached { 1 } else { uncached_passes } {
        for (on, f) in [(true, s.a_form), (s.add2, s.b_form), (s.add3, s.c_form)] {
            if on {
                reads.push(f.bytes(elems) as f64);
            }
        }
    }
    let extras = [
        (s.hc.on, s.hc.hyper, elems),
        (s.hc.on, s.hc.inj, elems / s.width.max(1)),
        (s.add_bias, s.in_bias_form, s.width),
        (s.weighted, s.w_form, s.width * s.w_groups as usize),
        (s.biased, s.bias_form, s.width),
    ];
    for (on, f, n) in extras {
        if on {
            reads.push(f.bytes(n) as f64);
        }
    }
    let sum_b = if s.save_sum {
        s.sum_form.bytes(elems) as f64
    } else {
        0.0
    };
    let written = s.out_form.bytes(elems) as f64 + sum_b;
    let span = (WIDE * s.ahead) as usize;
    let mut flight = 0.0;
    for (on, f) in [
        (true, s.a_form),
        (s.hc.on, s.hc.hyper),
        (s.add2, s.b_form),
        (s.add3, s.c_form),
    ] {
        if on {
            flight += f.bytes(span) as f64;
        }
    }
    let threads = block_threads(s.warps, s.lanes) as usize;
    let per_row = if s.block { threads } else { s.lanes };
    let step = (per_row * WIDE as usize) as f64;
    let trips = if cached {
        1.0
    } else {
        (s.width as f64 / step).ceil()
    };
    Some(Load {
        threads: rows * per_row,
        group: threads,
        trips,
        trip: body.trip(),
        reads,
        written,
        flight,
        ..Load::default()
    })
}

fn norm_spec(k: &LaneNorm) -> RowSpec {
    RowSpec {
        keep_w: true,
        plus_one: k.plus_one,
        w_groups: k.w_groups,
        strided_in: k.strided_in(),
        ..RowSpec::base(
            k.lanes,
            k.width,
            k.block,
            k.warps,
            k.cache_trips,
            k.ahead,
            k.x_form,
            k.w_form,
            k.out_form,
            k.weighted,
        )
    }
}

fn norm_load(k: &LaneNorm, _: usize) -> Option<Load> {
    row_load(&norm_spec(k), k.rows, 2)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (x, w, eps, weighted, plus_one, w_groups, len, width) =
        if let Some((x, g, eps, len, width, groups)) = rms_plus_one(tree, at) {
            (x, Some(g), eps, true, true, groups, len, width)
        } else {
            let site: sites::Stage = tree.site(at)?;
            let (eps, weighted) = site.rms()?;
            let w = site.operand.map(|(o, _)| o);
            (site.x, w, eps, weighted, false, 1, site.len, site.width)
        };
    if !width.is_multiple_of(WIDE as usize) {
        return None;
    }
    let x_form = plain(tree.node(x).form);
    let w_form = w.map_or(x_form, |o| plain(tree.node(o).form));
    let out_form = writable(tree.node(at).form);
    let rows = len / width;
    let cfg = RowCfg::at(&tree.knobs, "lane_norm", crate::plan_target(tree, rows));
    let block = cfg.use_block(rows, width);
    let kernel = LaneNorm {
        lanes: tree.lanes,
        rows,
        width,
        eps,
        weighted,
        plus_one,
        w_groups,
        block,
        warps: cfg.warps(width),
        cache_trips: cfg.cache_trips,
        ahead: cfg.ahead,
        in_stride: width,
        in_off: 0,
        x_form,
        w_form,
        out_form,
    };
    let mut drafts = vec![Draft::new(kernel, [x, w.unwrap_or(x)], len).choice(0)];
    if let Some((src, in_stride, in_off)) = super::peel_row_slice(tree, x, rows, width, x_form) {
        let strided = LaneNorm {
            in_stride,
            in_off,
            ..kernel
        };
        let reads = [src, w.unwrap_or(src)];
        drafts.push(Draft::new(strided, reads, len).choice(1));
    }
    Some(drafts)
}

tessera_lower::rule!("lane_norm", propose);
