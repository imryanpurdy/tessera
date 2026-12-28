//! Heads split by rows: read whole, picked by each rank.

use super::{entry_needed, redirect, remove_dead};
use crate::shard::retype_node;
use tessera_graph::{
    DimExpr, DimName, EntryKind, Graph, NodeId, Op, Output, Placement, Role, Row, Stage,
    VerifyError, View, verify,
};

/// A weight whose bounded row prefix `id` only matmuls read.
fn prefixed(g: &Graph, id: NodeId) -> Option<(NodeId, DimName)> {
    let Op::View(View::Slice {
        axis: 0,
        start: DimExpr::Const(0),
        len: DimExpr::Dim(name),
    }) = &g.node(id).op
    else {
        return None;
    };
    let weight = g.node(id).args[0];
    let ty = &g.node(weight).ty;
    let rows = ty.shape.0.first()?.value(&g.dims, &|_| None)?;
    let most = g.dims.iter().find(|d| d.name == *name)?.size.max();
    let whole = matches!(g.node(weight).op, Op::Weight(_)) && ty.rank() == 2 && most == rows;
    let mut readers = g.nodes.iter().filter(|n| n.args.contains(&id));
    let factor = readers.all(|n| n.op == Op::Matmul && n.args[0] != id);
    (whole && factor).then_some((weight, *name))
}

/// `g` with matmuls by a row prefix reading all rows.
pub fn whole_prefixes(g: &Graph) -> Result<Graph, VerifyError> {
    let mut out = g.clone();
    let mut names = Vec::new();
    let mut at = 0;
    while at < out.nodes.len() {
        let id = NodeId(at as u32);
        let Some((weight, name)) = prefixed(&out, id) else {
            at += 1;
            continue;
        };
        redirect(&mut out, id, weight);
        remove_dead(&mut out, id);
        names.push(name);
    }
    for i in 0..out.nodes.len() {
        let node = Some(i as u32);
        retype_node(&mut out, i).map_err(|error| VerifyError { node, error })?;
    }
    out.dims.retain(|d| !names.contains(&d.name));
    verify(&out)?;
    Ok(out)
}

/// The weights `entry` reads.
pub fn entry_weights(g: &Graph, entry: usize) -> Vec<u32> {
    let needed = &entry_needed(g)[entry];
    let read = g.nodes.iter().zip(needed).filter(|(_, needed)| **needed);
    read.filter_map(|(n, _)| match n.op {
        Op::Weight(at) => Some(at),
        _ => None,
    })
    .collect()
}

/// A rank's own part of gathered `logits`.
fn own_part(g: &Graph, logits: NodeId) -> Option<NodeId> {
    let gathered = g.node(logits);
    if gathered.op != Op::Row(Row(vec![Stage::AllGather])) {
        return None;
    }
    let part = gathered.args[0];
    let split = matches!(g.node(part).ty.placement, Placement::Split { axis: 1, .. });
    split.then_some(part)
}

/// `g` whose `kind` entries return each rank's own logits too.
pub fn own_columns(g: &Graph, kind: EntryKind) -> Result<Graph, VerifyError> {
    let mut out = g.clone();
    for entry in out.entries.iter_mut().filter(|e| e.kind == kind) {
        let logits = entry.outputs.iter().find(|o| o.role == Role::Logits);
        let part = logits.and_then(|o| own_part(g, o.node));
        let role = Role::OwnLogits;
        entry.outputs.extend(part.map(|node| Output { role, node }));
    }
    verify(&out)?;
    Ok(out)
}
