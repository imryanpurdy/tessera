//! Sends each rank only the rows it keeps.

use crate::KernelRef;
use crate::join_sums::{held, plain};
use crate::selected::{Op, Selected, Val};

/// `s` with each gather and its only cut paired.
pub fn keep_own(s: &Selected, pair: impl Fn(&Op, &Op) -> Option<KernelRef>) -> Option<Selected> {
    debug_assert!(s.strip_edges.is_empty(), "strips name ops by place");
    let held = held(s);
    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); s.values.len()];
    for (i, op) in s.ops.iter().enumerate() {
        op.reads.iter().for_each(|v| readers[v.0 as usize].push(i));
    }
    let form = |v: Val| s.values[v.0 as usize].form.name();
    let mut out = s.clone();
    let mut gone = vec![false; s.ops.len()];
    for (i, gather) in s.ops.iter().enumerate() {
        let &[k] = &readers[gather.write.0 as usize][..] else {
            continue;
        };
        let cut = &s.ops[k];
        let alone = cut.reads.len() == 1 && cut.also.is_empty() && cut.zone == gather.zone;
        if !gather.kernel.crosses() || !alone || !plain(s, gather, &held) {
            continue;
        }
        if form(gather.reads[0]) != form(cut.write) {
            continue;
        }
        let Some(kernel) = pair(gather, cut) else {
            continue;
        };
        let mut covers = gather.covers.clone();
        covers.extend(cut.covers.iter().filter(|c| !gather.covers.contains(c)));
        out.ops[k] = Op {
            kernel,
            covers,
            write: cut.write,
            counters: gather.counters.max(cut.counters),
            ..gather.clone()
        };
        gone[i] = true;
    }
    let mut at = gone.iter();
    out.ops.retain(|_| at.next() == Some(&false));
    (out.ops.len() < s.ops.len()).then_some(out)
}
