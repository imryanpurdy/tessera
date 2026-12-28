//! One launch that writes a row's keys and its values.

use tessera_codegen::kept;
use tessera_codegen::prelude::*;
use tessera_graph::{Op, Order};
use tessera_lower::form::{Load as Stored, plan_entry};
use tessera_lower::{Arg, Draft, Kernel, Launch, Shape, Source, Step, T, Term, Tree, plan_target};

use crate::rows::{Append, Rows, from_matmul};
use crate::{INTEL_LACKS, needs};

tessera_lower::knob_table! {
    kernel "intel_kv_write" as KvTune;
    // 1 writes a row's keys and values together.
    on = 0, knob 0..=1;
    on = 1, chip "0xe223";
}

/// The first half of a row's threads writes its keys.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn kv_write(
    #[form(in_form)] keys: Buf<Dyn>,
    #[form(in_form)] values: Buf<Dyn>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    #[form(out_form)] mut keys_out: BufMut<Dyn>,
    rows: u32,
    #[build] width: u32,
    #[build] in_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    let quads = width / 4;
    let r = gid() / (quads * 2);
    if r >= rows {
        return;
    }
    let first = gid() % (quads * 2) < quads;
    let col = (gid() % quads) as u64 * 4u64;
    let src = r as u64 * width as u64 + col;
    // All loads leave before a thread waits for one.
    let next = if r + 1u32 < rows { r + 1u32 } else { r };
    let slot = slots[r as u64];
    let position = positions[r as u64];
    let next_slot = slots[next as u64];
    let next_position = positions[next as u64];
    let mut v = F32x4::zero();
    if first {
        let k = keys.load4(src);
        v = F32x4::new(k.x, k.y, k.z, k.w);
    } else {
        let k = values.load4(src);
        v = F32x4::new(k.x, k.y, k.z, k.w);
    }
    // Only the last of repeated rows writes.
    if next != r && next_slot == slot && next_position == position {
        return;
    }
    let dst = kept_row(slot, position) as u64 * width as u64 + col;
    if first {
        keys_out.store4(dst, v);
    } else {
        out.store4(dst, v);
    }
}

/// Keys and values of `to.rows` rows into kept rows.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "intel_kv_write",
    sizes = [self.to.rows, self.to.width],
    work = 2 * self.to.rows * self.to.width,
    order = Order::PerConfig,
    accepts = kv_accepts,
    emits = form.name() == self.output.name(),
    emits_at = output < 2 && form.name() == self.output.name(),
    needs = needs(0),
    source = kv_source,
    launches = kv_launches,
)]
struct KvWrite {
    to: Rows,
    input: &'static dyn Stored,
    output: &'static dyn Stored,
}

fn kv_accepts(k: &KvWrite, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 1 => form.name() == k.input.name(),
        _ => !form.narrow(),
    }
}

fn kv_source(k: &KvWrite) -> Source {
    let body = kv_write_ir(k.to.width as u32, k.input, k.output);
    let base = format!("intel_kv_write_w{}_{}", k.to.width, k.to.kept.name());
    let entry = plan_entry(&base, &[k.input.name(), k.output.name()]);
    Source::named(kept::attach(body, k.to.kept), entry)
}

fn kv_launches(k: &KvWrite, step: &Step) -> Vec<Launch> {
    let mut args: Vec<Arg> = (0..4).map(|i| step.read(i)).collect();
    args.extend([step.out(), step.out_at(1)]);
    args.extend(k.to.table(step));
    args.push(Arg::count(k.to.rows));
    args.extend(k.to.scalars());
    vec![Launch {
        args,
        shape: Shape::Line(k.to.rows * k.to.width / 2),
    }]
}

/// The keys an attention reads beside the values at `at`.
fn keys_beside(tree: &Tree, at: T) -> Option<T> {
    tree.users(at).iter().find_map(|&reader| {
        let node = tree.node(reader);
        let pair = matches!(node.term, Term::Op(Op::Attend(_))) && node.args.get(2) == Some(&at);
        pair.then(|| node.args[1]).filter(|k| k.0 < at.0)
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let values = Append::at(tree, at)?;
    let to = values.to;
    if KvTune::at(&tree.knobs, plan_target(tree, to.rows)).on() != 1 {
        return None;
    }
    let keys_at = keys_beside(tree, at)?;
    let keys = Append::at(tree, keys_at)?;
    let same_form =
        keys.input.name() == values.input.name() && keys.output.name() == values.output.name();
    // Whole sub-groups write one side only.
    let halves = to.width.is_power_of_two() && to.width >= 256;
    let bare = [keys.src, values.src].iter().all(|&t| from_matmul(tree, t));
    // One width, page table and layout serve both.
    if keys.to != to || keys.by != values.by || !same_form || !halves || !bare {
        return None;
    }
    let kernel = KvWrite {
        to,
        input: values.input,
        output: values.output,
    };
    let len = to.rows * to.width;
    let reads = [keys.src, values.src, values.by[0], values.by[1]];
    Some(vec![
        Draft::new(kernel, reads, len).also(keys_at, len).owning(),
    ])
}

tessera_device::device_rule!(INTEL_LACKS, "intel_kv_write", propose);
