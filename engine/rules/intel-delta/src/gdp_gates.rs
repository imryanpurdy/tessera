//! Fused Intel Xe2 GDP decay and beta projection rule.

use tessera_device::form_bf16;
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{BF16_FORM, Load as Stored, writable};
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Kernel, Launch, Load, Ops, Read, Shape, Source, Step, T, Term,
    Tree, load_key, plan_target,
};

use crate::common::{COMMON_KERNEL, fixed_args, gdp_fuse_allowed};
use crate::{INTEL_LACKS, Leaked, group_needs, intel, leak_cached};

/// OpenCL source body for fused GDP decay and beta gates.
pub(crate) const GDP_KERNEL: &str = include_str!("gdp_gates.kernel");

/// Workgroup thread count (8 SIMD16 subgroups).
pub(crate) const GDP_THREADS: usize = 128;

/// Rows grouped per workgroup to amortize weight reads.
pub(crate) const GDP_TILE_M: usize = 4;

/// Static SLM bytes used for four-row subgroup reductions.
pub(crate) const GDP_SLM: usize = 128;

/// OpenCL source body for the same gates over many rows.
const WIDE_KERNEL: &str = include_str!("gdp_wide.kernel");

/// Rows one wide workgroup takes, one a lane.
pub(crate) const WIDE_ROWS: usize = 16;

/// Threads of a wide workgroup: 32 SIMD16 subgroups.
pub(crate) const WIDE_THREADS: usize = 512;

/// Most columns one wide thread sums in registers.
const WIDE_COLS: usize = 12;

/// Elements the 128 chains take a step.
const WIDE_STRIDE: usize = GDP_THREADS * 8;

/// Longest input of the wide text, for 32-bit offsets.
const WIDE_MAX_K: usize = 1 << 20;

/// Maximum per-projection output width supported by this rule.
const MAX_WIDTH: usize = 256;

/// Entry symbol for BF16 `x` inputs.
pub(crate) const ENTRY_BF16: &str = "intel_gdp_decay_beta_bf16";

/// Entry symbol for F32 `x` inputs.
pub(crate) const ENTRY_F32: &str = "intel_gdp_decay_beta_f32";

tessera_lower::knob_table! {
    kernel "intel_gdp_decay_beta" as GdpGateTune;
    on = 0, knob 0..=1;
    on = 1, chip "0xe223";
    max_rows = 64, knob 1..=4096;
    max_rows = 4096, chip "0xe223";
    wide_min_rows = 4097, knob 1..=4097;
    wide_min_rows = 65, chip "0xe223";
    fixed = 0, knob 0..=1;
    fixed = 1, chip "0xe223";
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Constants of the many-row text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct WideText {
    pub(crate) k: usize,
    pub(crate) n_decay: usize,
    pub(crate) n_beta: usize,
    pub(crate) flags: u32,
    /// Bits of the decay's lower bound.
    pub(crate) lower: u32,
}

impl WideText {
    /// Columns a thread sums, and neighbours sharing a weight.
    pub(crate) fn cols(&self) -> (usize, usize) {
        let all = self.n_decay + self.n_beta;
        let per = all.div_ceil(all.div_ceil(WIDE_COLS));
        (per, gcd(gcd(self.n_decay, self.n_beta), per))
    }

    pub(crate) fn entry(&self) -> &'static str {
        if bit_set(self.flags, 0) {
            "intel_gdp_decay_beta_wide_bf16"
        } else {
            "intel_gdp_decay_beta_wide_f32"
        }
    }

    /// Cached OpenCL source with every size a constant.
    pub(crate) fn source(self) -> &'static str {
        static CACHE: Leaked<WideText, str> = Leaked::new();
        leak_cached(&CACHE, self, || {
            let (cpt, run) = self.cols();
            let x = if bit_set(self.flags, 0) {
                "#define GDP_X_BF16 1\n"
            } else {
                ""
            };
            format!(
                "#define GDP_WIDE 1\n{x}#define GDP_K {}\n#define GDP_ND {}u\n\
                 #define GDP_NB {}u\n#define GDP_CPT {cpt}\n#define GDP_RUN {run}\n\
                 #define GDP_FLAGS {}u\n#define GDP_LOWER as_float(0x{:08x}u)\n\
                 {COMMON_KERNEL}{GDP_KERNEL}{WIDE_KERNEL}",
                self.k, self.n_decay, self.n_beta, self.flags, self.lower
            )
        })
    }
}

/// Cached OpenCL source text for `x_bf16`, behind `fixed`.
pub(crate) fn gdp_text(x_bf16: bool, fixed: &str) -> &'static str {
    static CACHE: Leaked<(bool, String), str> = Leaked::new();
    leak_cached(&CACHE, (x_bf16, fixed.to_owned()), || {
        let x = if x_bf16 { "#define GDP_X_BF16 1\n" } else { "" };
        format!("{x}{fixed}{COMMON_KERNEL}{GDP_KERNEL}")
    })
}

/// The numbers of every launch of one shape, rows aside.
pub(crate) fn gdp_fixed([n_decay, n_beta, k]: [usize; 3], flags: u32) -> String {
    let values = [
        ("n_decay", n_decay),
        ("n_beta", n_beta),
        ("k", k),
        ("flags", flags as usize),
    ];
    fixed_args("GDP_FIXED", &values)
}

fn bit_set(flags: u32, pos: u32) -> bool {
    ((flags >> pos) & 1) != 0
}

fn byte_size(bf16: bool) -> f64 {
    if bf16 { 2.0 } else { 4.0 }
}

/// Intel Xe2 fused GDP decay and beta projection kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "intel_gdp_decay_beta",
    sizes = [self.rows, self.n_decay + self.n_beta, self.k],
    work = self.rows * (self.n_decay + self.n_beta) * self.k,
    guess = GUESS * 0.03,
    order = Order::PerConfig,
    accepts = gate_accepts,
    emits = form_bf16(form) == Some(bit_set(self.flags, 3)),
    emits_at = gate_emits_at,
    needs = group_needs(self.group_bytes(), self.group()),
    source = gate_source(self),
    launches = gate_launches,
    shape = Shape::grid(self.grid(), self.group()),
    load = gate_load,
    load_key = load_key((
        self.rows,
        self.n_decay,
        self.n_beta,
        self.k,
        self.flags,
        self.decay_lower.to_bits(),
        self.wide,
    )),
)]
struct IntelGdpGates {
    /// Whether lanes are rows, for many of them.
    wide: bool,
    /// Whether the text holds sizes and flags.
    fixed: bool,
    rows: usize,
    n_decay: usize,
    n_beta: usize,
    k: usize,
    decay_lower: f32,
    flags: u32,
}

impl IntelGdpGates {
    fn text(&self) -> WideText {
        WideText {
            k: self.k,
            n_decay: self.n_decay,
            n_beta: self.n_beta,
            flags: self.flags,
            lower: self.decay_lower.to_bits(),
        }
    }

    fn group(&self) -> usize {
        if self.wide { WIDE_THREADS } else { GDP_THREADS }
    }

    /// Group memory: one float a column, row and subgroup.
    fn group_bytes(&self) -> usize {
        if self.wide {
            self.text().cols().0 * WIDE_ROWS * (WIDE_THREADS / 16) * 4
        } else {
            GDP_SLM
        }
    }

    fn grid(&self) -> (usize, usize) {
        let cols = self.n_decay + self.n_beta;
        if self.wide {
            let across = cols.div_ceil(self.text().cols().0);
            (across, self.rows.div_ceil(WIDE_ROWS))
        } else {
            (cols, self.rows.div_ceil(GDP_TILE_M))
        }
    }
}

fn gate_source(k: &IntelGdpGates) -> Source {
    if k.wide {
        return intel((k.text().source(), k.text().entry()));
    }
    let x_bf = bit_set(k.flags, 0);
    let entry = if x_bf { ENTRY_BF16 } else { ENTRY_F32 };
    let fixed = if k.fixed {
        gdp_fixed([k.n_decay, k.n_beta, k.k], k.flags)
    } else {
        String::new()
    };
    intel((gdp_text(x_bf, &fixed), entry))
}

fn gate_accepts(k: &IntelGdpGates, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_bf16(form) == Some(bit_set(k.flags, 0)),
        1 | 4 => form.name() == BF16_FORM.name(),
        2 => form_bf16(form) == Some(bit_set(k.flags, 1)),
        3 => form_bf16(form) == Some(bit_set(k.flags, 2)),
        _ => false,
    }
}

fn gate_emits_at(k: &IntelGdpGates, output: usize, form: &dyn Stored) -> bool {
    match output {
        0 => form_bf16(form) == Some(bit_set(k.flags, 3)),
        1 => form_bf16(form) == Some(bit_set(k.flags, 4)),
        _ => false,
    }
}

/// Three pointers and two numbers start in registers.
fn wide_args(k: &IntelGdpGates, step: &Step) -> Vec<Arg> {
    vec![
        step.read(0),
        step.read(1),
        step.read(4),
        Arg::count(k.rows),
        Arg::count(0),
        step.read(2),
        step.read(3),
        step.out_at(0),
        step.out_at(1),
    ]
}

fn small_args(k: &IntelGdpGates, step: &Step) -> Vec<Arg> {
    vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.out_at(0),
        step.out_at(1),
        Arg::count(k.rows),
        Arg::count(k.n_decay),
        Arg::count(k.n_beta),
        Arg::count(k.k),
        Arg::value(&k.decay_lower),
        Arg::value(&k.flags),
    ]
}

fn gate_launches(k: &IntelGdpGates, step: &Step) -> Vec<Launch> {
    let args = if k.wide {
        wide_args(k, step)
    } else {
        small_args(k, step)
    };
    vec![Launch {
        args,
        shape: Shape::grid(k.grid(), k.group()),
    }]
}

fn gate_load(k: &IntelGdpGates, _: usize) -> Option<Load> {
    let (across, down) = k.grid();
    let x_w = byte_size(bit_set(k.flags, 0));
    let cols = k.text().cols().0 as f64;
    let trip = if k.wide {
        // Four chains of eight values, and a pair a column.
        let loads = 4.0 + cols;
        Ops {
            float: 32.0 * cols,
            int: 2.0 * cols,
            loads,
            width: (32.0 * x_w + 4.0 * cols) / loads,
            // The trip sends its loads together.
            fresh: 1.0,
            ..Ops::default()
        }
    } else {
        Ops {
            float: 8.0,
            int: 1.0,
            loads: 1.0,
            width: 16.0,
            fresh: 1.0,
            ..Ops::default()
        }
    };
    let written = (k.rows * k.n_decay) as f64 * byte_size(bit_set(k.flags, 3))
        + (k.rows * k.n_beta) as f64 * byte_size(bit_set(k.flags, 4));
    Some(Load {
        threads: across * down * k.group(),
        group: k.group(),
        trips: k.k.div_ceil(WIDE_STRIDE) as f64,
        trip,
        reads: vec![
            (k.rows * k.k) as f64 * x_w,
            (2 * k.n_decay * k.k) as f64,
            k.n_decay as f64 * byte_size(bit_set(k.flags, 1)),
            k.n_decay as f64 * byte_size(bit_set(k.flags, 2)),
            (2 * k.n_beta * k.k) as f64,
        ],
        written,
        flight: if k.wide { 128.0 } else { 1024.0 },
        group_bytes: k.group_bytes() as f64,
    })
}

fn node_private(tree: &Tree, t: T) -> bool {
    !tree.root(t)
        && !tree.outputs.iter().any(|(o, _)| *o == t)
        && !tree.appends(t)
        && tree.users(t).len() == 1
}

/// Peels broadcast views targeting a trailing vector of length `len`.
fn peel_vec_bcast(tree: &Tree, mut cur: T, len: usize) -> Option<T> {
    while !tree.root(cur) {
        let nd = tree.node(cur);
        match nd.term {
            Term::Op(Op::View(View::Expand { axis, .. })) => {
                let tail: usize = nd.shape.get(axis as usize + 1..)?.iter().product();
                if !tail.is_multiple_of(len) {
                    return None;
                }
            }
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
    (tree.node(cur).shape == [len]).then_some(cur)
}

/// Peels optional `Shift(lb)(Relu(Shift(-lb)(x)))` lower clamp.
fn peel_clamp(tree: &Tree, at: T) -> Option<(T, Option<f32>, u32)> {
    let n0 = tree.node(at);
    let Term::Stage(Stage::Shift(lb)) = n0.term else {
        return Some((at, None, 0));
    };
    let r = n0.args[0];
    if !node_private(tree, r) || tree.node(r).term != Term::Stage(Stage::Act(Act::Relu)) {
        return Some((at, None, 0));
    }
    let s = tree.node(r).args[0];
    if !node_private(tree, s) {
        return Some((at, None, 0));
    }
    let Term::Stage(Stage::Shift(neg_lb)) = tree.node(s).term else {
        return Some((at, None, 0));
    };
    if !lb.is_finite() || neg_lb != -lb {
        return Some((at, None, 0));
    }
    let inner = tree.node(s).args[0];
    if !node_private(tree, inner) {
        return Some((at, None, 0));
    }
    let mut cf = 0u32;
    for (shift_bit, node_t) in [(11u32, inner), (12, s), (13, r)] {
        if form_bf16(tree.node(node_t).form)? {
            cf |= 1u32 << shift_bit;
        }
    }
    Some((inner, Some(lb), cf))
}

/// Matches `Scale(-1.0)(Exp(a_log))` behind a vector broadcast.
fn parse_a_neg(tree: &Tree, t: T, width: usize) -> Option<(T, bool)> {
    let s = peel_vec_bcast(tree, t, width)?;
    let sn = tree.node(s);
    if sn.term != Term::Stage(Stage::Scale(-1.0)) || sn.shape != [width] {
        return None;
    }
    let sc_bf = form_bf16(sn.form)?;
    let e = sn.args[0];
    if tree.root(e) || tree.node(e).term != Term::Stage(Stage::Act(Act::Exp)) {
        return None;
    }
    let exp_bf = form_bf16(tree.node(e).form)?;
    let a_log = tree.node(e).args[0];
    (tree.node(a_log).shape == [width]).then_some((a_log, exp_bf || sc_bf))
}

/// Matched decay projection subgraph anchored at `at`.
struct DecaySite {
    x: T,
    w_decay: T,
    dt_bias: T,
    a_log: T,
    rows: usize,
    n_decay: usize,
    k: usize,
    decay_lower: Option<f32>,
    flags: u32,
}

fn find_decay(tree: &Tree, at: T) -> Option<DecaySite> {
    let (mul_t, decay_lower, clamp_flags) = peel_clamp(tree, at)?;
    let mn = tree.node(mul_t);
    if mn.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let &[lhs, rhs] = mn.args.as_slice() else {
        return None;
    };
    for (sp_t, aneg_t) in [(lhs, rhs), (rhs, lhs)] {
        if !node_private(tree, sp_t) {
            continue;
        }
        let spn = tree.node(sp_t);
        if spn.term != Term::Stage(Stage::Act(Act::Softplus)) {
            continue;
        }
        let Some(sp_bf) = form_bf16(spn.form) else {
            continue;
        };
        let add_t = spn.args[0];
        if !node_private(tree, add_t) || tree.node(add_t).term != Term::Stage(Stage::Add) {
            continue;
        }
        let Some(add_bf) = form_bf16(tree.node(add_t).form) else {
            continue;
        };
        let &[u, v] = tree.node(add_t).args.as_slice() else {
            continue;
        };
        for (mat_t, bias_t) in [(u, v), (v, u)] {
            if !node_private(tree, mat_t) || tree.node(mat_t).term != Term::Op(Op::Matmul) {
                continue;
            }
            let Some(mat_bf) = form_bf16(tree.node(mat_t).form) else {
                continue;
            };
            let &[x, w_decay] = tree.node(mat_t).args.as_slice() else {
                continue;
            };
            if !tree.leaf(w_decay) || tree.node(w_decay).form.name() != BF16_FORM.name() {
                continue;
            }
            let &[n_decay, k] = tree.node(w_decay).shape.as_slice() else {
                continue;
            };
            let x_elems = tree.elements(x);
            if n_decay == 0
                || n_decay > MAX_WIDTH
                || k == 0
                || !k.is_multiple_of(8)
                || x_elems == 0
                || !x_elems.is_multiple_of(k)
                || tree.node(x).shape.last() != Some(&k)
                || tree.node(at).shape.last() != Some(&n_decay)
                || tree.compute_at(mat_t) == Compute::Exact
            {
                continue;
            }
            let rows = x_elems / k;
            if tree.elements(at) != rows * n_decay {
                continue;
            }
            let Some(dt_bias) = peel_vec_bcast(tree, bias_t, n_decay) else {
                continue;
            };
            let Some((a_log, a_neg_bf)) = parse_a_neg(tree, aneg_t, n_decay) else {
                continue;
            };
            let (Some(x_bf), Some(db_bf), Some(al_bf)) = (
                form_bf16(tree.node(x).form),
                form_bf16(tree.node(dt_bias).form),
                form_bf16(tree.node(a_log).form),
            ) else {
                continue;
            };
            let flags = clamp_flags
                | u32::from(x_bf)
                | (u32::from(db_bf) << 1)
                | (u32::from(al_bf) << 2)
                | (u32::from(mat_bf) << 5)
                | (u32::from(add_bf) << 6)
                | (u32::from(sp_bf) << 7)
                | (u32::from(a_neg_bf) << 8)
                | (u32::from(decay_lower.is_some()) << 10);
            return Some(DecaySite {
                x,
                w_decay,
                dt_bias,
                a_log,
                rows,
                n_decay,
                k,
                decay_lower,
                flags,
            });
        }
    }
    None
}

/// Matched sibling beta projection paired with `DecaySite`.
struct BetaSite {
    out: T,
    w_beta: T,
    n_beta: usize,
    mat_bf16: bool,
    out_bf16: bool,
}

fn find_beta(tree: &Tree, at: T, dec: &DecaySite) -> Option<BetaSite> {
    let mut last = None;
    for &u in tree.users(dec.x) {
        if Some(u) == last || u.0 >= at.0 {
            continue;
        }
        last = Some(u);
        let un = tree.node(u);
        if un.term != Term::Op(Op::Matmul)
            || un.args.first() != Some(&dec.x)
            || !node_private(tree, u)
            || tree.compute_at(u) == Compute::Exact
        {
            continue;
        }
        let w_beta = un.args[1];
        if w_beta == dec.w_decay
            || !tree.leaf(w_beta)
            || tree.node(w_beta).form.name() != BF16_FORM.name()
        {
            continue;
        }
        let &[n_beta, k] = tree.node(w_beta).shape.as_slice() else {
            continue;
        };
        if n_beta == 0 || n_beta > MAX_WIDTH || k != dec.k || tree.elements(u) != dec.rows * n_beta
        {
            continue;
        }
        let Some(mat_bf16) = form_bf16(un.form) else {
            continue;
        };
        let &[sig] = tree.users(u) else {
            continue;
        };
        if tree.node(sig).term != Term::Stage(Stage::Act(Act::Sigmoid)) {
            continue;
        }
        let out = match tree.users(sig) {
            &[r] if !tree.outputs.iter().any(|(o, _)| *o == sig)
                && !tree.appends(sig)
                && matches!(tree.node(r).term, Term::Op(Op::View(View::Reshape(_))))
                && tree.elements(r) == dec.rows * n_beta
                && tree.node(r).form.name() == tree.node(sig).form.name() =>
            {
                r
            }
            _ => sig,
        };
        if out.0 >= at.0
            || tree.outputs.iter().any(|(o, _)| *o == out)
            || tree.appends(out)
            || tree.users(out).iter().any(|&usr| usr.0 <= at.0)
        {
            continue;
        }
        let Some(out_bf16) = form_bf16(writable(tree.node(out).form)) else {
            continue;
        };
        return Some(BetaSite {
            out,
            w_beta,
            n_beta,
            mat_bf16,
            out_bf16,
        });
    }
    None
}

fn propose_gdp(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.compute_at(at) == Compute::Exact || !gdp_fuse_allowed() {
        return None;
    }
    let y_dec_bf = form_bf16(writable(tree.node(at).form))?;
    let dec = find_decay(tree, at)?;
    let tune = GdpGateTune::at(&tree.knobs, plan_target(tree, dec.rows));
    if tune.on() != 1 || dec.rows > tune.max_rows() {
        return None;
    }
    let beta = find_beta(tree, at, &dec)?;
    u32::try_from(dec.rows).ok()?;
    u32::try_from(dec.n_decay + beta.n_beta).ok()?;
    u32::try_from(dec.k.checked_add(WIDE_STRIDE)?).ok()?;
    let flags = dec.flags
        | (u32::from(y_dec_bf) << 3)
        | (u32::from(beta.out_bf16) << 4)
        | (u32::from(beta.mat_bf16) << 9);
    let kernel = IntelGdpGates {
        wide: dec.rows >= tune.wide_min_rows()
            && dec.k.is_multiple_of(WIDE_STRIDE)
            && dec.k <= WIDE_MAX_K,
        fixed: tune.fixed() == 1,
        rows: dec.rows,
        n_decay: dec.n_decay,
        n_beta: beta.n_beta,
        k: dec.k,
        decay_lower: dec.decay_lower.unwrap_or(0.0),
        flags,
    };
    let reads = [dec.x, dec.w_decay, dec.dt_bias, dec.a_log, beta.w_beta].map(Read::Node);
    let draft =
        Draft::new(kernel, reads, dec.rows * dec.n_decay).also(beta.out, dec.rows * beta.n_beta);
    Some(vec![draft])
}

tessera_device::device_rule!(INTEL_LACKS, "intel_gdp_decay_beta", propose_gdp);
