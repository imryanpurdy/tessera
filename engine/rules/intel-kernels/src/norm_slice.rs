//! Fused Intel Xe2 full-row RMSNorm and trailing slice rule.

use tessera_device::form_bf16;
use tessera_graph::{Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Ops, Read, Shape, Source, Step, T, Term, Tree,
    load_key, plan_target,
};

use crate::common::{COMMON_KERNEL, kernels_allowed, repeats_axis};
use crate::{INTEL_LACKS, Leaked, group_needs, intel, leak_cached};

/// Workgroup thread count (4 SIMD16 subgroups).
pub(crate) const NS_THREADS: usize = 64;

/// Static SLM bytes used for four-subgroup sum and max reductions.
pub(crate) const NS_SLM: usize = 32;

/// Maximum X workgroup count per 2D dispatch.
const NS_MAX_GX: usize = 65_535;

/// Entry symbol for BF16 `x` inputs.
pub(crate) const NS_ENTRY_BF16: &str = "intel_norm_slice_bf16";

/// Entry symbol for F32 `x` inputs.
pub(crate) const NS_ENTRY_F32: &str = "intel_norm_slice_f32";

/// OpenCL source body for fused RMSNorm and trailing slice.
pub(crate) const NS_KERNEL: &str = include_str!("norm_slice.kernel");

tessera_lower::knob_table! {
    kernel "intel_norm_slice" as NsTune;
    on = 0, knob 0..=1;
    on = 1, chip "0xe223";
}

/// The shape behind one `intel_norm_slice` text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct NsSourceKey {
    pub(crate) x_bf16: bool,
    pub(crate) width: usize,
    pub(crate) start: usize,
    pub(crate) out_len: usize,
    pub(crate) eps_bits: u32,
    pub(crate) flags: u32,
}

/// Builds cached OpenCL source with compile-time constants.
pub(crate) fn norm_slice_source(key: NsSourceKey) -> &'static str {
    static CACHE: Leaked<NsSourceKey, str> = Leaked::new();
    leak_cached(&CACHE, key, || {
        let x_def = if key.x_bf16 {
            "#define NS_X_BF16 1\n"
        } else {
            ""
        };
        format!(
            "{x_def}#define NS_WIDTH {}u\n\
             #define NS_START {}u\n\
             #define NS_OUT_LEN {}u\n\
             #define NS_EPS_BITS {:#010x}u\n\
             #define NS_FLAGS {}u\n\
             {COMMON_KERNEL}\n{NS_KERNEL}",
            key.width, key.start, key.out_len, key.eps_bits, key.flags
        )
    })
}

fn flag_on(flags: u32, bit: u32) -> bool {
    ((flags >> bit) & 1) != 0
}

fn elem_w(bf16: bool) -> f64 {
    if bf16 { 2.0 } else { 4.0 }
}

/// Intel Xe2 fused full-row RMSNorm with trailing slice write.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "intel_norm_slice",
    sizes = [self.rows, self.width, self.out_len],
    work = self.rows * (self.width + self.out_len),
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    accepts = ns_accepts,
    emits = form_bf16(form) == Some(flag_on(self.flags, 1)),
    needs = group_needs(NS_SLM, NS_THREADS),
    source = ns_source(self),
    launches = ns_launches,
    shape = ns_shape(self),
    load = ns_load,
    load_key = load_key((
        self.rows,
        self.width,
        self.start,
        self.out_len,
        self.eps.to_bits(),
        self.x_bf16,
        self.flags,
    )),
)]
struct IntelNormSlice {
    rows: usize,
    width: usize,
    start: usize,
    out_len: usize,
    eps: f32,
    x_bf16: bool,
    flags: u32,
}

fn ns_source(k: &IntelNormSlice) -> Source {
    let entry = if k.x_bf16 {
        NS_ENTRY_BF16
    } else {
        NS_ENTRY_F32
    };
    let src = norm_slice_source(NsSourceKey {
        x_bf16: k.x_bf16,
        width: k.width,
        start: k.start,
        out_len: k.out_len,
        eps_bits: k.eps.to_bits(),
        flags: k.flags,
    });
    intel((src, entry))
}

fn ns_shape(k: &IntelNormSlice) -> Shape {
    if k.rows <= NS_MAX_GX {
        Shape::grid((k.rows, 1), NS_THREADS)
    } else {
        Shape::grid((NS_MAX_GX, k.rows.div_ceil(NS_MAX_GX)), NS_THREADS)
    }
}

fn ns_accepts(k: &IntelNormSlice, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_bf16(form) == Some(k.x_bf16),
        1 if flag_on(k.flags, 2) => form_bf16(form) == Some(flag_on(k.flags, 0)),
        _ => false,
    }
}

fn ns_launches(k: &IntelNormSlice, step: &Step) -> Vec<Launch> {
    let w = if flag_on(k.flags, 2) {
        step.read(1)
    } else {
        step.read(0)
    };
    let args = vec![step.read(0), w, step.out(), Arg::count(k.rows)];
    vec![Launch {
        args,
        shape: ns_shape(k),
    }]
}

fn ns_load(k: &IntelNormSlice, _: usize) -> Option<Load> {
    let xb = elem_w(k.x_bf16);
    let wb = elem_w(flag_on(k.flags, 0));
    let yb = elem_w(flag_on(k.flags, 1));
    let mut reads = vec![(k.rows * k.width) as f64 * xb];
    if flag_on(k.flags, 2) {
        reads.push(k.out_len as f64 * wb);
    }
    let quads = k.width / 4;
    Some(Load {
        threads: k.rows * NS_THREADS,
        group: NS_THREADS,
        trips: quads.div_ceil(NS_THREADS * 3) as f64,
        trip: Ops {
            float: 12.0,
            loads: 1.0,
            width: 12.0 * xb,
            fresh: 1.0,
            ..Ops::default()
        },
        reads,
        written: (k.rows * k.out_len) as f64 * yb,
        flight: 12.0 * xb,
        group_bytes: NS_SLM as f64,
    })
}

fn is_unshared(tree: &Tree, t: T) -> bool {
    !tree.root(t) && !tree.outputs.iter().any(|(o, _)| *o == t) && !tree.appends(t)
}

/// Peels unshared lossless reshapes down to the producing node.
fn peel_unshared_reshapes(tree: &Tree, mut cur: T) -> Option<T> {
    while is_unshared(tree, cur) {
        let nd = tree.node(cur);
        if !matches!(nd.term, Term::Op(Op::View(View::Reshape(_)))) {
            break;
        }
        let next = nd.args[0];
        let cur_bf = form_bf16(nd.form)?;
        let next_bf = form_bf16(tree.node(next).form)?;
        if cur_bf && !next_bf {
            return None;
        }
        cur = next;
    }
    Some(cur)
}

/// Peels broadcast views targeting a trailing vector of length `width`.
fn peel_gain_bcast(tree: &Tree, mut cur: T, width: usize) -> Option<T> {
    while !tree.root(cur) {
        let nd = tree.node(cur);
        match nd.term {
            Term::Op(Op::View(View::Expand { axis, .. })) => {
                let tail: usize = nd.shape.get(axis as usize + 1..)?.iter().product();
                if !tail.is_multiple_of(width) {
                    return None;
                }
            }
            Term::Op(Op::View(View::Slice { axis: 0, .. }))
                if repeats_axis(tree, nd.args[0], 0) => {}
            Term::Op(Op::View(View::Reshape(_))) => {}
            _ => break,
        }
        let next = nd.args[0];
        let cur_bf = form_bf16(nd.form)?;
        let next_bf = form_bf16(tree.node(next).form)?;
        if cur_bf && !next_bf {
            return None;
        }
        cur = next;
    }
    (tree.elements(cur) == width && tree.node(cur).shape.last() == Some(&width)).then_some(cur)
}

struct NormCore {
    x: T,
    w: Option<T>,
    eps: f32,
    mid_bf16: bool,
}

fn match_norm_core(tree: &Tree, norm_t: T, rows: usize, width: usize) -> Option<NormCore> {
    let nd = tree.node(norm_t);
    let check_x =
        |x: T| tree.elements(x) == rows * width && tree.node(x).shape.last() == Some(&width);
    match nd.term {
        Term::Stage(Stage::RmsNorm { eps }) => {
            let &[x, w] = nd.args.as_slice() else {
                return None;
            };
            if !eps.is_finite() || eps < 0.0 || !check_x(x) || tree.elements(w) != width {
                return None;
            }
            Some(NormCore {
                x,
                w: Some(w),
                eps,
                mid_bf16: false,
            })
        }
        Term::Stage(Stage::Rms { eps }) => {
            let &[x] = nd.args.as_slice() else {
                return None;
            };
            if !eps.is_finite() || eps < 0.0 || !check_x(x) {
                return None;
            }
            Some(NormCore {
                x,
                w: None,
                eps,
                mid_bf16: false,
            })
        }
        Term::Stage(Stage::Mul) => {
            let &[lhs, rhs] = nd.args.as_slice() else {
                return None;
            };
            for (rms_t, w_cand) in [(lhs, rhs), (rhs, lhs)] {
                if !is_unshared(tree, rms_t) {
                    continue;
                }
                let rnode = tree.node(rms_t);
                let Term::Stage(Stage::Rms { eps }) = rnode.term else {
                    continue;
                };
                let &[x] = rnode.args.as_slice() else {
                    continue;
                };
                if !eps.is_finite() || eps < 0.0 || !check_x(x) {
                    continue;
                }
                let Some(mid_bf16) = form_bf16(rnode.form) else {
                    continue;
                };
                let Some(w) = peel_gain_bcast(tree, w_cand, width) else {
                    continue;
                };
                return Some(NormCore {
                    x,
                    w: Some(w),
                    eps,
                    mid_bf16,
                });
            }
            None
        }
        _ => None,
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if !kernels_allowed() {
        return None;
    }
    let node = tree.node(at);
    let Term::Op(Op::View(View::Slice { axis, start, .. })) = &node.term else {
        return None;
    };
    let axis = *axis as usize;
    let start = tree.eval(start)? as usize;
    let &[src_t] = node.args.as_slice() else {
        return None;
    };
    let src = tree.node(src_t);
    let tail: usize = src.shape.get(axis + 1..)?.iter().product();
    if tail != 1 {
        return None;
    }
    let width = *src.shape.get(axis)?;
    let out_len = *node.shape.get(axis)?;
    if width == 0
        || out_len == 0
        || !width.is_multiple_of(4)
        || !start.is_multiple_of(4)
        || !out_len.is_multiple_of(4)
        || start.checked_add(out_len)? > width
    {
        return None;
    }
    let y_elems = tree.elements(at);
    if y_elems == 0 || !y_elems.is_multiple_of(out_len) {
        return None;
    }
    let rows = y_elems / out_len;
    let tune = NsTune::at(&tree.knobs, plan_target(tree, rows));
    if tune.on() != 1 {
        return None;
    }

    let norm_t = peel_unshared_reshapes(tree, src_t)?;
    if !is_unshared(tree, norm_t)
        || tree.elements(norm_t) != rows * width
        || tree.node(norm_t).shape.last() != Some(&width)
    {
        return None;
    }
    let core = match_norm_core(tree, norm_t, rows, width)?;
    let x_bf16 = form_bf16(tree.node(core.x).form)?;
    let w_bf16 = match core.w {
        Some(w) => form_bf16(tree.node(w).form)?,
        None => false,
    };
    let y_bf16 = form_bf16(writable(node.form))?;
    let norm_bf16 = form_bf16(tree.node(norm_t).form)? && !y_bf16;
    u32::try_from(rows).ok()?;
    u32::try_from(width).ok()?;
    if rows.div_ceil(NS_MAX_GX) > NS_MAX_GX {
        return None;
    }

    let flags = u32::from(w_bf16)
        | (u32::from(y_bf16) << 1)
        | (u32::from(core.w.is_some()) << 2)
        | (u32::from(core.mid_bf16) << 3)
        | (u32::from(norm_bf16) << 4);
    let kernel = IntelNormSlice {
        rows,
        width,
        start,
        out_len,
        eps: core.eps,
        x_bf16,
        flags,
    };
    let mut reads = vec![Read::Node(core.x)];
    if let Some(w) = core.w {
        reads.push(Read::Node(w));
    }
    Some(vec![Draft::new(kernel, reads, y_elems)])
}

tessera_device::device_rule!(INTEL_LACKS, "intel_norm_slice", propose);
