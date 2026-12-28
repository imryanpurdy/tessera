//! Dense matmuls run whole on owned rows.

use super::{compact, weight_of};
use tessera_graph::{Composite, Graph, NodeId, Op, Placement, Region, Row, Stage, View, poly};

/// Matmuls run whole on owned rows, each level adding some.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Shared {
    #[default]
    Off,
    /// Up/down pairs of MoE regions with their own sum.
    Pairs,
    /// Terms of a sum merged across a MoE region's end.
    Sums,
    /// Dense MLPs.
    Mlps,
}

/// Matmuls that row-owned graphs run with whole weights.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Unshard {
    /// Most elements of a gathered weight made whole, 0 off.
    pub elems: usize,
    /// Which up/down matmuls run whole.
    pub shared: Shared,
    /// Gathers a narrow product, not its wide input.
    pub narrow: bool,
    /// Gathers split columns, not their wide product's sum.
    pub turn: bool,
}

/// Weights made whole, and which regions read owned rows.
pub(super) struct Kept {
    whole: Vec<bool>,
    narrow: bool,
}

/// Fixed width of `id`'s last axis.
pub(super) fn width(g: &Graph, id: NodeId) -> Option<u64> {
    let last = g.node(id).ty.shape.0.last()?;
    poly(&g.dims, last).ok()?.as_const()
}

impl Kept {
    /// Whether node `i` shrinks an input by a whole weight.
    fn narrows(&self, g: &Graph, r: &Region, i: usize) -> bool {
        let n = &g.nodes[i];
        if !self.narrow || r.kind != Composite::Moe || n.op != Op::Matmul || n.args[0] >= r.start {
            return false;
        }
        let whole = weight_of(g, n.args[1]).is_some_and(|w| {
            g.weights[w as usize].ty.placement == Placement::Replicated && !self.whole[w as usize]
        });
        let rows = n.ty.rank() == 2 && g.node(n.args[0]).ty.rank() == 2;
        let (to, from) = (width(g, NodeId(i as u32)), width(g, n.args[0]));
        whole && rows && to.zip(from).is_some_and(|(to, from)| to < from)
    }

    /// Nodes of `r` on owned rows: `cone` and whole matmuls.
    pub(super) fn readers(
        &self,
        g: &Graph,
        r: &Region,
        cone: Option<&[bool]>,
    ) -> Option<Vec<bool>> {
        let (start, end) = (r.start.0 as usize, r.end.0 as usize);
        let kind = matches!(r.kind, Composite::Moe | Composite::Mlp);
        let up = |i: usize| {
            let n = &g.nodes[i];
            kind && n.op == Op::Matmul
                && n.args[0] < r.start
                && weight_of(g, n.args[1]).is_some_and(|w| self.whole[w as usize])
        };
        let owns = |i: usize| cone.is_some_and(|c| c[i - start]) || up(i);
        let either = |i: usize| owns(i) || self.narrows(g, r, i);
        // Another reader gathers the input, so nothing is saved.
        let alone = |i: usize| {
            let reads = |j: &usize| g.nodes[*j].args.contains(&g.nodes[i].args[0]);
            (start..end).filter(reads).all(either)
        };
        let keep: Vec<bool> = (start..end)
            .map(|i| owns(i) || (self.narrows(g, r, i) && alone(i)))
            .collect();
        (cone.is_some() || keep.contains(&true)).then_some(keep)
    }
}

pub(super) fn sum_op() -> Op {
    Op::Row(Row(vec![Stage::AllReduce]))
}

/// Live readers of each node, and which are outputs.
pub(super) struct Reads {
    by: Vec<Vec<usize>>,
    out: Vec<bool>,
}

impl Reads {
    pub(super) fn of(g: &Graph) -> Self {
        let n = g.nodes.len();
        let mut out = vec![false; n];
        for o in g.entries.iter().flat_map(|e| &e.outputs) {
            out[o.node.0 as usize] = true;
        }
        let (mut by, mut live) = (vec![Vec::new(); n], out.clone());
        for i in (0..n).rev() {
            let facts = g.nodes[i].op.facts();
            live[i] |= facts.appends || facts.state.is_some();
            if live[i] {
                for a in g.nodes[i].args.iter().map(|a| a.0 as usize) {
                    live[a] = true;
                    by[a].push(i);
                }
            }
        }
        Self { by, out }
    }

    /// Whether only `next` reads `id`.
    pub(super) fn sole(&self, id: usize, next: usize) -> bool {
        !self.out[id] && self.by[id].iter().all(|&u| u == next) && !self.by[id].is_empty()
    }
}

/// Matmuls whose sum `from` is, each read once.
fn terms(g: &Graph, reads: &Reads, from: usize, by: usize) -> Option<Vec<usize>> {
    let (mut todo, mut found) = (vec![(from, by)], Vec::new());
    while let Some((id, by)) = todo.pop() {
        if !reads.sole(id, by) {
            return None;
        }
        let n = &g.nodes[id];
        match &n.op {
            Op::Matmul => found.push(id),
            Op::Row(Row(s)) if s[..] == [Stage::Add] && n.args.len() == 2 => {
                todo.extend(n.args.iter().map(|a| (a.0 as usize, id)));
            }
            _ => return None,
        }
    }
    Some(found)
}

/// The weight of 2D matmul `mm`, if split along `axis`.
pub(super) fn split_weight(g: &Graph, mm: usize, axis: u32) -> Option<u32> {
    let n = &g.nodes[mm];
    let w = (n.op == Op::Matmul)
        .then(|| weight_of(g, n.args[1]))
        .flatten()?;
    let ty = &g.weights[w as usize].ty;
    (ty.rank() == 2 && ty.placement == Placement::split(axis)).then_some(w)
}

/// Split weights of the pair or lone down at `d`.
fn pair_weights(g: &Graph, reads: &Reads, r: &Region, d: usize, lone: bool) -> Option<Vec<u32>> {
    let start = r.start.0 as usize;
    let down = split_weight(g, d, 1)?;
    let (mut x, mut next) = (g.nodes[d].args[0].0 as usize, d);
    // A row whole on every rank needs no up beside.
    if lone && g.nodes[x].ty.placement == Placement::Replicated {
        return Some(vec![down]);
    }
    loop {
        let n = &g.nodes[x];
        if x < start || !reads.sole(x, next) {
            return None;
        }
        if n.op == Op::Matmul {
            let up = split_weight(g, x, 0)?;
            return (n.args[0] < r.start).then(|| vec![up, down]);
        }
        let unary = matches!(n.op, Op::Row(_))
            && !n.args.is_empty()
            && n.args.iter().all(|a| *a == n.args[0]);
        if !unary {
            return None;
        }
        (next, x) = (x, n.args[0].0 as usize);
    }
}

/// A sum that goes, and weights made whole for it.
struct Group {
    sum: usize,
    terms: Vec<usize>,
    weights: Vec<u32>,
}

/// Sums whose terms all run whole, before use counts.
fn groups(g: &Graph, reads: &Reads, on: Shared) -> Vec<Group> {
    let (merged, mlps) = (on >= Shared::Sums, on >= Shared::Mlps);
    let kind = |r: &Region| r.kind == Composite::Moe || (mlps && r.kind == Composite::Mlp);
    let within = |r: &Region, i: usize| (r.start.0 as usize..r.end.0 as usize).contains(&i);
    let named = |i: usize| g.regions.iter().any(|r| r.named.is_some() && within(r, i));
    let mut found = Vec::new();
    for (sum, n) in g.nodes.iter().enumerate() {
        if n.op != sum_op() || named(sum) || (reads.by[sum].is_empty() && !reads.out[sum]) {
            continue;
        }
        let Some(terms) = terms(g, reads, n.args[0].0 as usize, sum) else {
            continue;
        };
        if !merged && terms.len() > 1 {
            continue;
        }
        let mut weights = Vec::new();
        let whole = terms.iter().all(|&d| {
            let home = g.regions.iter().find(|r| kind(r) && within(r, d));
            let home = home.filter(|r| merged || within(r, sum));
            let got = home.and_then(|r| pair_weights(g, reads, r, d, merged));
            got.map(|w| weights.extend(w)).is_some()
        });
        if whole {
            found.push(Group {
                sum,
                terms,
                weights,
            });
        }
    }
    found
}

/// Reads of each weight by nodes other than views.
pub(super) fn weight_uses(g: &Graph) -> Vec<usize> {
    let mut uses = vec![0usize; g.weights.len()];
    for n in &g.nodes {
        if matches!(n.op, Op::View(_)) && !matches!(n.op, Op::View(View::Concat)) {
            continue;
        }
        for w in n.args.iter().filter_map(|&a| weight_of(g, a)) {
            uses[w as usize] += 1;
        }
    }
    uses
}

/// Replicates the split weights of whole groups, dropping their sums.
pub(super) fn unshard_pairs(g: &mut Graph, owned_attn: &mut Vec<bool>, on: Unshard) -> Kept {
    let mut kept = Kept {
        whole: vec![false; g.weights.len()],
        narrow: on.narrow,
    };
    if on.shared == Shared::Off {
        return kept;
    }
    let uses = weight_uses(g);
    let mut groups = groups(g, &Reads::of(g), on.shared);
    // A weight replicates only if groups cover every use.
    loop {
        let mut paired = vec![0usize; g.weights.len()];
        for &w in groups.iter().flat_map(|p| &p.weights) {
            paired[w as usize] += 1;
        }
        let before = groups.len();
        groups.retain(|p| {
            let covered = |&w: &u32| paired[w as usize] == uses[w as usize];
            p.weights.iter().all(covered)
        });
        if groups.len() == before {
            break;
        }
    }
    if groups.is_empty() {
        return kept;
    }
    let mut drop = vec![false; g.nodes.len()];
    for p in &groups {
        drop[p.sum] = true;
        p.weights
            .iter()
            .for_each(|&w| kept.whole[w as usize] = true);
        // Unread sums of the terms go too.
        for (i, n) in g.nodes.iter().enumerate() {
            drop[i] |= n.op == sum_op() && p.terms.contains(&(n.args[0].0 as usize));
        }
    }
    for (weight, _) in g.weights.iter_mut().zip(&kept.whole).filter(|(_, w)| **w) {
        weight.ty.placement = Placement::Replicated;
    }
    for n in &mut g.nodes {
        if let Op::Weight(w) = n.op
            && kept.whole[w as usize]
        {
            n.ty.placement = Placement::Replicated;
        }
    }
    compact(g, &drop, owned_attn);
    kept
}
