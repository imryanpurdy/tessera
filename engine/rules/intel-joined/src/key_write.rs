//! One launch that norms an index key and writes it.

use tessera_codegen::kept;
use tessera_codegen::prelude::*;
use tessera_graph::{Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, plain, plan_entry};
use tessera_lower::{Arg, Draft, Kernel, Launch, Shape, Source, Step, T, Term, Tree, plan_target};

use crate::rows::{Append, Rows};
use crate::{INTEL_LACKS, needs};

/// Lanes of one row, four values each.
const LANES: usize = 32;

tessera_lower::knob_table! {
    kernel "intel_key_write" as KeyTune;
    // 1 norms a key and writes it together.
    on = 0, knob 0..=1;
    on = 1, chip "0xe223";
}

/// The stored form of `v` between norm and write.
#[kernel]
fn between(v: f32, #[build] bf16: bool) -> f32 {
    if bf16 {
        f32::from_bits(bf16_pair(v, 0.0f32) & 0xffff_0000u32)
    } else {
        v
    }
}

/// Norms and writes one row in one sub-group.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn key_write(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(w_form)] w: Buf<Dyn>,
    #[form(b_form)] bias: Buf<Dyn>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    rows: u32,
    width: u32,
    eps: f32,
    #[build] lanes: u32,
    #[build] mid_bf16: bool,
    #[build] x_form: &'static dyn Stored,
    #[build] w_form: &'static dyn Stored,
    #[build] b_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    let r = gid() / lanes;
    if r >= rows {
        return;
    }
    let col = lane() as u64 * 4u64;
    // All loads leave before a thread waits for one.
    let next = if r + 1u32 < rows { r + 1u32 } else { r };
    let slot = slots[r as u64];
    let position = positions[r as u64];
    let next_slot = slots[next as u64];
    let next_position = positions[next as u64];
    let v = x.load4(r as u64 * width as u64 + col);
    let g = w.load4(col);
    let d = bias.load4(col);
    // These sums and divisions are the plain layer norm's.
    let mut acc = 0.0f32;
    acc += (v.x + v.y) + (v.z + v.w);
    acc = sum32(acc);
    let mean = acc / width as f32;
    acc = 0.0f32;
    let dx = v.x - mean;
    let dy = v.y - mean;
    let dz = v.z - mean;
    let dw = v.w - mean;
    acc += dx * dx + dy * dy + dz * dz + dw * dw;
    acc = sum32(acc);
    let inv = rsqrt(acc / width as f32 + eps);
    let rx = dx * inv;
    let ry = dy * inv;
    let rz = dz * inv;
    let rw = dw * inv;
    let mut o = F32x4::zero();
    o.x = rx * g.x;
    o.y = ry * g.y;
    o.z = rz * g.z;
    o.w = rw * g.w;
    o.x += d.x;
    o.y += d.y;
    o.z += d.z;
    o.w += d.w;
    let dst = kept_row(slot, position) as u64 * width as u64 + col;
    // Only the last of repeated rows writes.
    let last = next == r || next_slot != slot || next_position != position;
    if last {
        out.store4(
            dst,
            F32x4::new(
                between(o.x, mid_bf16),
                between(o.y, mid_bf16),
                between(o.z, mid_bf16),
                between(o.w, mid_bf16),
            ),
        );
    }
}

/// Normed keys of `to.rows` rows into kept rows.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "intel_key_write",
    sizes = [self.to.rows, self.to.width],
    work = self.to.rows * self.to.width,
    order = Order::PerConfig,
    accepts = key_accepts,
    emits = form.name() == self.forms[3].name(),
    needs = needs(LANES),
    source = key_source,
    launches = key_launches,
)]
struct KeyWrite {
    to: Rows,
    eps: f32,
    /// Whether the graph stores the normed key as bf16.
    mid_bf16: bool,
    /// Forms of the row, weight, bias, and kept row.
    forms: [&'static dyn Stored; 4],
}

fn key_accepts(k: &KeyWrite, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=2 => form.name() == k.forms[input].name(),
        _ => !form.narrow(),
    }
}

fn key_source(k: &KeyWrite) -> Source {
    let [x, w, bias, out] = k.forms;
    let body = key_write_ir(LANES as u32, k.mid_bf16, x, w, bias, out);
    let mid = if k.mid_bf16 { "_mid" } else { "" };
    let base = format!("intel_key_write{mid}_{}", k.to.kept.name());
    let entry = plan_entry(&base, &k.forms.map(|f| f.name()));
    Source::named(kept::attach(body, k.to.kept), entry)
}

fn key_launches(k: &KeyWrite, step: &Step) -> Vec<Launch> {
    let mut args: Vec<Arg> = (0..5).map(|i| step.read(i)).collect();
    args.push(step.out());
    args.extend(k.to.table(step));
    let sizes = [k.to.rows, k.to.width].map(Arg::count);
    args.extend(sizes);
    args.push(Arg::value(&k.eps));
    args.extend(k.to.scalars());
    vec![Launch {
        args,
        shape: Shape::Line(k.to.rows * LANES),
    }]
}

/// A layer norm with weight and bias.
struct Normed {
    x: T,
    weight: T,
    bias: T,
    eps: f32,
    bf16: bool,
}

/// `at` below reshapes only one node reads.
fn below_views(tree: &Tree, mut at: T) -> T {
    while !tree.root(at) && matches!(tree.node(at).term, Term::Op(Op::View(View::Reshape(_)))) {
        at = tree.node(at).args[0];
    }
    at
}

impl Normed {
    fn at(tree: &Tree, at: T, width: usize) -> Option<Self> {
        let sum = tree.node(at);
        if tree.root(at) || sum.term != Term::Stage(Stage::Add) {
            return None;
        }
        let &[norm_at, bias] = sum.args.as_slice() else {
            return None;
        };
        let norm = tree.node(norm_at);
        let Term::Stage(Stage::RmsNorm { eps }) = norm.term else {
            return None;
        };
        let &[center_at, weight] = norm.args.as_slice() else {
            return None;
        };
        let center = tree.node(center_at);
        let single = !tree.root(norm_at) && !tree.root(center_at);
        if !single || center.term != Term::Stage(Stage::Center) {
            return None;
        }
        let x = center.args[0];
        let wide = |t: T| tree.node(t).shape.last() == Some(&width);
        let lines = [weight, bias].iter().all(|&t| tree.elements(t) == width);
        let bf16 = match sum.form.name() {
            "bf16" => true,
            "f32" => false,
            _ => return None,
        };
        (lines && wide(x) && wide(center_at)).then_some(Self {
            x,
            weight,
            bias,
            eps,
            bf16,
        })
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let append = Append::at(tree, at)?;
    let to = append.to;
    let on = KeyTune::at(&tree.knobs, plan_target(tree, to.rows)).on() == 1;
    if !on || tree.lanes != LANES || to.width != LANES * 4 {
        return None;
    }
    let key = Normed::at(tree, below_views(tree, append.src), to.width)?;
    let form = |t: T| plain(tree.node(t).form);
    let forms = [form(key.x), form(key.weight), form(key.bias), append.output];
    let float = |f: &&dyn Stored| matches!(f.name(), "f32" | "bf16");
    if !forms[..3].iter().all(|f| float(&&**f)) || tree.elements(key.x) != to.rows * to.width {
        return None;
    }
    let kernel = KeyWrite {
        to,
        eps: key.eps,
        mid_bf16: key.bf16,
        forms,
    };
    let reads = [key.x, key.weight, key.bias, append.by[0], append.by[1]];
    Some(vec![Draft::new(kernel, reads, to.rows * to.width).owning()])
}

tessera_device::device_rule!(INTEL_LACKS, "intel_key_write", propose);
