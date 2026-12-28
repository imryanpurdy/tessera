//! Sends independent sums in one exchange.

use crate::selected::{Home, Op, Selected, Val, Value};
use crate::{Kernel, KernelRef, pack_shape, slot_span};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};

/// The same sum over a length, or `None`.
pub type Resize = fn(&dyn Kernel, usize) -> Option<KernelRef>;

/// `s` with independent sums joined up to `most` bytes.
pub fn join_sums(s: &Selected, most: usize, resize: Resize) -> Option<Selected> {
    debug_assert!(s.strip_edges.is_empty(), "strips name ops by place");
    let depth = depths(s, resize);
    let groups = groups(s, &depth, most, resize);
    if groups.is_empty() {
        return None;
    }
    let mut out = s.clone();
    let mut rep: Vec<usize> = (0..s.ops.len()).collect();
    let mut gone = vec![false; s.ops.len()];
    let mut merged = false;
    for mut group in groups {
        // A value has one place: its first group keeps it.
        group.retain(|&i| unplaced(&out, &s.ops[i]));
        if group.len() > 1 {
            merge(&mut out, &group, resize);
            merged = true;
            for &i in &group[1..] {
                rep[i] = group[0];
                gone[i] = true;
            }
        }
    }
    if !merged {
        return None;
    }
    let order = topo_order(s, &rep, &gone);
    out.ops = order.iter().map(|&i| out.ops[i].clone()).collect();
    Some(out)
}

/// Resizable sums on the longest path to each op.
fn depths(s: &Selected, resize: Resize) -> Vec<u32> {
    let mut wrote = vec![0u32; s.values.len()];
    let mut read = wrote.clone();
    let mut out = Vec::with_capacity(s.ops.len());
    for op in &s.ops {
        let (reads, writes) = (bases(s, &op.reads), bases(s, &s.writes(op)));
        let after_reads = reads.iter().map(|&v| wrote[v]);
        let after_writes = writes.iter().map(|&v| wrote[v].max(read[v]));
        let depth = after_reads.chain(after_writes).max().unwrap_or(0);
        let len = s.values[op.write.0 as usize].len;
        let is_sum = op.kernel.crosses() && resize(&*op.kernel, len).is_some();
        let next = depth + u32::from(is_sum);
        reads.iter().for_each(|&v| read[v] = read[v].max(next));
        writes.iter().for_each(|&v| wrote[v] = next);
        out.push(depth);
    }
    out
}

/// Topological order over contracted RAW, WAR, and WAW edges.
fn topo_order(s: &Selected, rep: &[usize], gone: &[bool]) -> Vec<usize> {
    let n = s.ops.len();
    let mut last_writer = vec![None::<usize>; s.values.len()];
    let mut readers_since = vec![Vec::<usize>::new(); s.values.len()];
    let mut after = vec![Vec::<usize>::new(); n];
    let mut waiting = vec![0usize; n];
    let mut add = |from: usize, to: usize| {
        let (a, b) = (rep[from], rep[to]);
        if a != b && !after[a].contains(&b) {
            after[a].push(b);
            waiting[b] += 1;
        }
    };
    for (i, op) in s.ops.iter().enumerate() {
        for v in bases(s, &op.reads) {
            if let Some(w) = last_writer[v] {
                add(w, i);
            }
            readers_since[v].push(i);
        }
        for v in bases(s, &s.writes(op)) {
            if let Some(prev_w) = last_writer[v] {
                add(prev_w, i);
            }
            for prev_r in readers_since[v].drain(..) {
                if prev_r != i {
                    add(prev_r, i);
                }
            }
            last_writer[v] = Some(i);
        }
    }
    let mut ready: BinaryHeap<Reverse<usize>> = (0..n)
        .filter(|&i| !gone[i] && waiting[i] == 0)
        .map(Reverse)
        .collect();
    let mut order = Vec::with_capacity(n);
    while let Some(Reverse(u)) = ready.pop() {
        order.push(u);
        for &v in &after[u] {
            waiting[v] -= 1;
            if waiting[v] == 0 {
                ready.push(Reverse(v));
            }
        }
    }
    debug_assert_eq!(order.len(), gone.iter().filter(|&&g| !g).count());
    order
}

/// The places of the values that hold `vals`.
fn bases(s: &Selected, vals: &[Val]) -> Vec<usize> {
    vals.iter().map(|&v| s.base_val(v).0 as usize).collect()
}

/// Like sums of one depth and row count, within `most`.
fn groups(s: &Selected, depth: &[u32], most: usize, resize: Resize) -> Vec<Vec<usize>> {
    let held = held(s);
    let len = |op: &Op| s.values[op.write.0 as usize].len;
    let sum = |op: &Op| plain(s, op, &held) && resize(&*op.kernel, len(op)).is_some();
    let mut sums: Vec<usize> = (0..s.ops.len()).filter(|&i| sum(&s.ops[i])).collect();
    // Ranks join alike: equal lengths, in the graph's order.
    sums.sort_by_key(|&i| (depth[i], s.ops[i].covers.iter().min().copied(), i));
    let mut groups = Vec::new();
    for i in sums {
        let op = &s.ops[i];
        let Value { form, shape, .. } = s.values[op.write.0 as usize];
        // A picked row keeps its own sum beside other rows.
        let kind = (depth[i], shape[0], op.kernel.wire(), form.name(), op.zone);
        let bytes = form.bytes(len(op));
        let fits = |(of, sum, ops): &&mut (_, usize, Vec<usize>)| {
            let twice = ops.iter().any(|&j: &usize| s.ops[j].reads == op.reads);
            *of == kind && *sum + bytes <= most && !twice
        };
        match groups.iter_mut().find(fits) {
            Some((_, sum, ops)) => {
                *sum += bytes;
                ops.push(i);
            }
            None => groups.push((kind, bytes, vec![i])),
        }
    }
    let ops = groups.into_iter().map(|(.., ops)| ops);
    ops.filter(|ops| ops.len() > 1).collect()
}

/// Values that need a slot of their own.
pub(crate) fn held(s: &Selected) -> HashSet<Val> {
    let outputs = s.outputs.iter().map(|&(v, _)| v);
    let mut out: HashSet<Val> = outputs.chain(s.early_outputs.iter().copied()).collect();
    for op in s.ops.iter().filter(|op| op.kernel.overwrites()) {
        out.extend([op.reads[0], op.write]);
    }
    for value in &s.values {
        if let Home::Slice(of, _) = value.home {
            out.insert(of);
        }
    }
    out
}

/// Whether `op` turns one free temporary value into another.
pub(crate) fn plain(s: &Selected, op: &Op, held: &HashSet<Val>) -> bool {
    let free = |v: Val| {
        let value = &s.values[v.0 as usize];
        let bytes = value.form.bytes(value.len);
        let own = value.home == Home::Temp && value.bytes.is_none();
        own && slot_span(bytes) == bytes && !held.contains(&v)
    };
    op.reads.len() == 1 && op.also.is_empty() && free(op.reads[0]) && free(op.write)
}

/// Whether every value of `op` is still outside joined buffers.
fn unplaced(s: &Selected, op: &Op) -> bool {
    let temp = |v: Val| s.values[v.0 as usize].home == Home::Temp;
    temp(op.reads[0]) && temp(op.write)
}

/// Puts the sums of `group` into its first op.
fn merge(s: &mut Selected, group: &[usize], resize: Resize) {
    let reads: Vec<Val> = group.iter().map(|&i| s.ops[i].reads[0]).collect();
    let writes: Vec<Val> = group.iter().map(|&i| s.ops[i].write).collect();
    let covers = group.iter().flat_map(|&i| s.ops[i].covers.clone());
    let covers = covers.collect();
    let (read, write) = (stack(s, &reads), stack(s, &writes));
    let len = s.values[write.0 as usize].len;
    let op = &mut s.ops[group[0]];
    op.kernel = resize(&*op.kernel, len).expect("a sum");
    (op.reads, op.write, op.covers) = (vec![read], write, covers);
}

/// A new value with `parts` one behind the other.
fn stack(s: &mut Selected, parts: &[Val]) -> Val {
    let whole = Val(s.values.len() as u32);
    let mut len = 0;
    for v in parts {
        let part = &mut s.values[v.0 as usize];
        part.home = Home::Slice(whole, len);
        len += part.len;
    }
    let (dims, shape) = pack_shape(&[len], len);
    s.values.push(Value {
        len,
        home: Home::Temp,
        dims,
        shape,
        ..s.values[parts[0].0 as usize]
    });
    whole
}
