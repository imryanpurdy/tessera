//! Three-way fused Intel Xe2 causal conv4 + SiLU rule.

use std::sync::OnceLock;

use tessera_device::form_bf16;
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, Draft, Extent, GUESS, Keeping, Kernel, Launch, Load, Ops, Read, Shape, Step, T, Term,
    Tree, load_key, plan_target,
};

use crate::common::{COMMON_KERNEL, gdp_fuse_allowed};
use crate::{INTEL_LACKS, group_needs, intel};

const KERNEL: &str = include_str!("conv_tri.kernel");
const THREADS: usize = 64;

/// Kernel entry symbol for `intel_conv_tri`.
pub(crate) const ENTRY: &str = "intel_conv_tri";

tessera_lower::knob_table! {
    kernel "intel_conv_tri" as ConvTriTune;
    on = 0, knob 0..=1;
    on = 1, chip "0xe223";
    max_rows = 64, knob 1..=65536;
}

/// Builds cached OpenCL source text for `intel_conv_tri`.
pub(crate) fn conv_tri_source() -> &'static str {
    static SRC: OnceLock<String> = OnceLock::new();
    SRC.get_or_init(|| format!("{COMMON_KERNEL}\n{KERNEL}"))
}

/// Packs 12-bit dtype mask plus `out_write` and `keep_write` bits.
pub(crate) fn conv_tri_flags(io_bits: u16, keeping: Keeping) -> usize {
    usize::from(io_bits)
        | (usize::from(keeping != Keeping::Commits) << 12)
        | (usize::from(keeping != Keeping::Peeks) << 13)
}

fn bit_set(bits: u16, pos: u16) -> bool {
    ((bits >> pos) & 1) != 0
}

/// Fused three-branch causal conv4 + SiLU kernel for Intel Xe2.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = "intel_conv_tri",
    sizes = vec![self.seqs, self.rows.most(), self.widths[0] + self.widths[1] + self.widths[2]],
    work = self.rows.most() * (self.widths[0] + self.widths[1] + self.widths[2]) * 8,
    guess = GUESS * 0.05,
    order = Order::PerConfig,
    needs = group_needs(0, THREADS),
    source = intel((conv_tri_source(), ENTRY)),
    launches = conv_tri_launches,
    accepts = conv_tri_accepts,
    emits = form_bf16(form) == Some(bit_set(self.io_bits, 6)),
    emits_at = conv_tri_emits,
    load = conv_tri_load,
    load_key = load_key((self.seqs, self.rows, self.widths, self.io_bits, self.keeping as u8)),
    commit = self.keeping.twin(|keeping| IntelConvTri { keeping, ..*self }),
    no_spare,
)]
struct IntelConvTri {
    seqs: usize,
    rows: Extent,
    widths: [usize; 3],
    io_bits: u16,
    keeping: Keeping,
}

fn accepts_io(io_bits: u16, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_bf16(form) == Some(bit_set(io_bits, 0)),
        1 => form_bf16(form) == Some(bit_set(io_bits, 3)),
        2 => form_bf16(form) == Some(bit_set(io_bits, 1)),
        3 => form_bf16(form) == Some(bit_set(io_bits, 4)),
        4 => form_bf16(form) == Some(bit_set(io_bits, 2)),
        5 => form_bf16(form) == Some(bit_set(io_bits, 5)),
        6 | 7 => form.name() == "u32",
        8..=10 => form.name() == "f32",
        _ => false,
    }
}

fn emits_io(io_bits: u16, output: usize, form: &dyn Stored) -> bool {
    match output {
        0..=2 => form_bf16(form) == Some(bit_set(io_bits, 6 + output as u16)),
        _ => false,
    }
}

fn conv_tri_accepts(k: &IntelConvTri, input: usize, form: &dyn Stored) -> bool {
    accepts_io(k.io_bits, input, form)
}

fn conv_tri_emits(k: &IntelConvTri, output: usize, form: &dyn Stored) -> bool {
    emits_io(k.io_bits, output, form)
}

fn base_args(
    step: &Step,
    seqs: usize,
    widths: [usize; 3],
    rows: Extent,
    keeping: Keeping,
    tail: usize,
) -> Vec<Arg> {
    let mut args: Vec<Arg> = (0..11).map(|i| step.read(i)).collect();
    // Commits twin dummies out1 and out2 to out0.
    let (out1, out2) = if keeping == Keeping::Commits {
        (step.out_at(0), step.out_at(0))
    } else {
        (step.out_at(1), step.out_at(2))
    };
    args.extend([
        step.out_at(0),
        out1,
        out2,
        step.read(8),
        step.read(9),
        step.read(10),
        Arg::count(seqs),
        Arg::count(widths[0]),
        Arg::count(widths[1]),
        Arg::count(widths[2]),
        Arg::size(keeping.rows(rows)),
        Arg::count(tail),
    ]);
    args
}

fn conv_tri_launches(k: &IntelConvTri, step: &Step) -> Vec<Launch> {
    let quads = (k.widths[0] + k.widths[1] + k.widths[2]) / 4;
    let flags = conv_tri_flags(k.io_bits, k.keeping);
    let args = base_args(step, k.seqs, k.widths, k.rows, k.keeping, flags);
    let shape = Shape::Grid {
        across: quads.div_ceil(THREADS),
        down: k.seqs,
        threads: THREADS,
    };
    vec![Launch { args, shape }]
}

fn conv_tri_load(k: &IntelConvTri, _: usize) -> Option<Load> {
    let rows = k.rows.most().max(1);
    let total_w = k.widths[0] + k.widths[1] + k.widths[2];
    let byte = |b: u16| if bit_set(k.io_bits, b) { 2.0 } else { 4.0 };
    let x_bytes: f64 = (0..3)
        .map(|i| (rows * k.widths[i]) as f64 * byte(i as u16))
        .sum();
    let w_bytes: f64 = (0..3)
        .map(|i| (4 * k.widths[i]) as f64 * byte(3 + i as u16))
        .sum();
    let o_bytes: f64 = if k.keeping == Keeping::Commits {
        0.0
    } else {
        (0..3)
            .map(|i| (rows * k.widths[i]) as f64 * byte(6 + i as u16))
            .sum()
    };
    let st_bytes = (4 * 3 * k.seqs * total_w) as f64;
    let kp_bytes = if k.keeping == Keeping::Peeks {
        0.0
    } else {
        st_bytes
    };
    let mut load = Load {
        threads: k.seqs * (total_w / 4).max(1),
        group: THREADS,
        trips: (rows / k.seqs.max(1)).max(1) as f64,
        reads: vec![x_bytes, w_bytes, st_bytes],
        written: o_bytes + kp_bytes,
        flight: 64.0,
        ..Load::default()
    };
    load.trip = Ops {
        loads: 5.0,
        stores: 1.0,
        float: 32.0,
        width: 16.0,
        ..Ops::default()
    };
    Some(load)
}

#[derive(Clone, Copy)]
struct ConvArm {
    out: T,
    conv_id: T,
    x: T,
    w: T,
    slots: T,
    positions: T,
    kept: u32,
    seqs: usize,
    rows: Extent,
    width: usize,
    x_bf: bool,
    w_bf: bool,
    mid_bf: bool,
    out_bf: bool,
}

fn conv_unshared(tree: &Tree, t: T) -> bool {
    !tree.outputs.iter().any(|(o, _)| *o == t)
}

/// Parses one `Silu(ConvRows(taps=4, dil=1))` ending at `silu`.
fn parse_arm(tree: &Tree, silu: T) -> Option<ConvArm> {
    let sn = tree.node(silu);
    if sn.term != Term::Stage(Stage::Act(Act::Silu)) {
        return None;
    }
    let &[conv_id] = sn.args.as_slice() else {
        return None;
    };
    if !conv_unshared(tree, conv_id) || tree.users(conv_id) != [silu] {
        return None;
    }
    let cn = tree.node(conv_id);
    let Term::Op(Op::Conv(c)) = cn.term else {
        return None;
    };
    if c.dilation != 1 || c.tree {
        return None;
    }
    let kept = c.state?;
    let &[x, w, slots, positions] = cn.args.as_slice() else {
        return None;
    };
    let &[w_dim, taps] = tree.node(w).shape.as_slice() else {
        return None;
    };
    let width = *cn.shape.last()?;
    if taps != 4
        || width == 0
        || !width.is_multiple_of(4)
        || w_dim != width
        || tree.node(x).shape.len() != 2
        || cn.shape.len() != 2
    {
        return None;
    }
    let rows = tree.node(x).extents[0];
    if tree.elements(conv_id) != rows.most() * width {
        return None;
    }
    if tree.node(slots).form.name() != "u32" || tree.node(positions).form.name() != "u32" {
        return None;
    }
    let kept_sh = tree.fixed_kept(kept)?;
    let &[seqs, hist, k_w] = kept_sh.as_slice() else {
        return None;
    };
    if seqs == 0 || seqs > 65_535 || hist != 3 || k_w != width {
        return None;
    }
    let x_bf = form_bf16(tree.node(x).form)?;
    let w_bf = form_bf16(tree.node(w).form)?;
    let mid_bf = form_bf16(cn.form)?;
    let out_bf = form_bf16(writable(sn.form))?;
    Some(ConvArm {
        out: silu,
        conv_id,
        x,
        w,
        slots,
        positions,
        kept,
        seqs,
        rows,
        width,
        x_bf,
        w_bf,
        mid_bf,
        out_bf,
    })
}

/// Absorbs unshared trailing reshapes before `at`.
fn absorb_reshape(tree: &Tree, arm: &mut ConvArm, at: T) {
    while let &[r] = tree.users(arm.out)
        && r.0 < at.0
        && !tree.outputs.iter().any(|(o, _)| *o == arm.out)
        && !tree.appends(arm.out)
        && matches!(tree.node(r).term, Term::Op(Op::View(View::Reshape(_))))
        && tree.elements(r) == arm.rows.most() * arm.width
        && tree.node(r).form.name() == tree.node(arm.out).form.name()
    {
        arm.out = r;
    }
}

/// Finds two earlier sibling `ConvRows + SiLU` arms sharing `[slots, positions]`.
fn find_siblings(tree: &Tree, at: T, p0: ConvArm) -> Option<[ConvArm; 2]> {
    let mut cands: Vec<ConvArm> = Vec::new();
    let mut last = None;
    for &u in tree.users(p0.slots) {
        if Some(u) == last || u == p0.conv_id || u.0 >= at.0 {
            continue;
        }
        last = Some(u);
        let &[silu] = tree.users(u) else {
            continue;
        };
        let Some(mut arm) = parse_arm(tree, silu) else {
            continue;
        };
        if arm.slots != p0.slots
            || arm.positions != p0.positions
            || arm.kept == p0.kept
            || arm.seqs != p0.seqs
            || arm.rows != p0.rows
        {
            continue;
        }
        absorb_reshape(tree, &mut arm, at);
        if arm.out.0 >= at.0
            || tree.outputs.iter().any(|(o, _)| *o == arm.out)
            || tree.appends(arm.out)
            || tree.users(arm.out).iter().any(|&usr| usr.0 <= at.0)
        {
            continue;
        }
        if !cands.iter().any(|c| c.kept == arm.kept || c.out == arm.out) {
            cands.push(arm);
        }
    }
    if cands.len() < 2 {
        return None;
    }
    cands.sort_by_key(|c| c.out.0);
    let n = cands.len();
    Some([cands[n - 2], cands[n - 1]])
}

fn propose_conv_tri(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if !gdp_fuse_allowed() {
        return None;
    }
    let a0 = parse_arm(tree, at)?;
    let rows_most = a0.rows.most();
    let target = plan_target(tree, rows_most);
    let tune = ConvTriTune::at(&tree.knobs, target);
    if tune.on() != 1 || !(1..=tune.max_rows()).contains(&rows_most) {
        return None;
    }
    let [a1, a2] = find_siblings(tree, at, a0)?;
    let arms = [a0, a1, a2];
    let mut io_bits = 0u16;
    for (i, arm) in arms.iter().enumerate() {
        let s = i as u16;
        io_bits |= u16::from(arm.x_bf) << s;
        io_bits |= u16::from(arm.w_bf) << (3 + s);
        io_bits |= u16::from(arm.out_bf) << (6 + s);
        io_bits |= u16::from(arm.mid_bf) << (9 + s);
    }
    let widths = [a0.width, a1.width, a2.width];
    let total_w = widths[0].checked_add(widths[1])?.checked_add(widths[2])?;
    u32::try_from(total_w).ok()?;
    u32::try_from(a0.seqs).ok()?;
    u32::try_from(rows_most).ok()?;
    u16::try_from((total_w / 4).div_ceil(THREADS)).ok()?;
    // The three histories come last.
    let reads = [
        Read::Node(a0.x),
        Read::Node(a0.w),
        Read::Node(a1.x),
        Read::Node(a1.w),
        Read::Node(a2.x),
        Read::Node(a2.w),
        Read::Node(a0.slots),
        Read::Node(a0.positions),
        Read::Kept(a0.kept),
        Read::Kept(a1.kept),
        Read::Kept(a2.kept),
    ];
    let kernel = IntelConvTri {
        seqs: a0.seqs,
        rows: a0.rows,
        widths,
        io_bits,
        keeping: tree.keeping(),
    };
    let draft = Draft::new(kernel, reads, rows_most * a0.width)
        .also(a1.out, rows_most * a1.width)
        .also(a2.out, rows_most * a2.width);
    Some(vec![draft])
}

tessera_device::device_rule!(INTEL_LACKS, "intel_conv_tri", propose_conv_tri);
