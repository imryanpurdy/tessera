//! Split columns gather instead of summing their wider products.

use super::pairs::{Reads, split_weight, sum_op, weight_uses, width};
use super::{compact, open_row, own_op};
use tessera_graph::{Composite, DimExpr, DimName, Graph, NodeId, Op, Placement, Row, Stage};

/// A sum, the matmul it adds, and that matmul's weight.
struct Turn {
    sum: usize,
    mm: usize,
    weight: u32,
}

/// Whether node `i` lies in plain attention regions only.
fn in_attention(g: &Graph, i: usize) -> bool {
    let mut found = false;
    for r in &g.regions {
        if (r.start.0 as usize..r.end.0 as usize).contains(&i) {
            if r.named.is_some() {
                return false;
            }
            found |= r.kind == Composite::Attention;
        }
    }
    found
}

/// The first attention sum twice its split input's width.
fn next(g: &Graph) -> Option<Turn> {
    let (reads, uses) = (Reads::of(g), weight_uses(g));
    (0..g.nodes.len()).find_map(|sum| {
        let n = &g.nodes[sum];
        let picks = n.ty.shape.0.first() == Some(&DimExpr::Dim(DimName::Picks));
        if n.op != sum_op() || picks {
            return None;
        }
        let mm = n.args[0].0 as usize;
        let weight = split_weight(g, mm, 1)?;
        let x = g.nodes[mm].args[0];
        let split = g.node(x).ty.rank() == 2 && g.node(x).ty.placement == Placement::split(1);
        let narrow = 2 * width(g, x)? <= width(g, NodeId(sum as u32))?;
        let alone = uses[weight as usize] == 1 && reads.sole(mm, sum);
        let ours = split && narrow && alone && in_attention(g, mm);
        ours.then_some(Turn { sum, mm, weight })
    })
}

/// Runs such matmuls whole on owned rows of gathered columns.
pub(super) fn turn_columns(g: &mut Graph, owned_attn: &mut Vec<bool>) {
    while let Some(Turn { sum, mm, weight }) = next(g) {
        g.weights[weight as usize].ty.placement = Placement::Replicated;
        for n in g.nodes.iter_mut().filter(|n| n.op == Op::Weight(weight)) {
            n.ty.placement = Placement::Replicated;
        }
        let (x, numerics) = (g.nodes[mm].args[0], g.nodes[sum].numerics);
        let join = Op::Row(Row(vec![Stage::AllGather]));
        let all = open_row(g, join, x, mm, numerics);
        g.nodes[all.0 as usize].ty.placement = Placement::Replicated;
        let own = open_row(g, own_op(), all, mm + 1, None);
        g.nodes[mm + 2].args[0] = own;
        let mut drop = vec![false; g.nodes.len()];
        drop[sum + 2] = true;
        compact(g, &drop, owned_attn);
    }
}
