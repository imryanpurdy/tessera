//! Floats that stay f32 from a head to its pick.

use crate::form::F32_FORM;
use crate::{Pins, Site};
use tessera_graph::{Graph, Lower, Op, Role, Stage};

/// Whether `role` returns logits, gathered or not.
pub(super) fn scores(role: Role) -> bool {
    matches!(role, Role::Logits | Role::OwnLogits)
}

/// Whether `pins` keep floats f32 from head to pick.
fn exact_picks(pins: &Pins) -> bool {
    let form = pins.site_form(Site::Pick);
    form.is_some_and(|f| f.name() == F32_FORM.name())
}

/// Nodes from each head's input to the picks it feeds.
fn head_to_picks(g: &Graph, entry: usize) -> Vec<bool> {
    let (mut after, mut before) = (vec![false; g.nodes.len()], vec![false; g.nodes.len()]);
    let outputs = &g.entries[entry].outputs;
    let pick = |role| matches!(role, Role::Tokens | Role::Candidates | Role::Picks);
    // Scores nothing picks from keep their pins.
    let picks = outputs.iter().any(|o| pick(o.role));
    for o in outputs.iter().filter(|_| picks) {
        after[o.node.0 as usize] |= pick(o.role) || scores(o.role);
    }
    for (i, n) in g.nodes.iter().enumerate().rev() {
        let copies = matches!(n.op, Op::View(_) | Op::Select(_));
        let passes = copies || matches!(n.op, Op::Cast(_) | Op::Mask(_) | Op::Row(_));
        if after[i] && n.op == Op::Matmul {
            before[n.args[0].0 as usize] = true;
        }
        for a in &n.args {
            after[a.0 as usize] |= after[i] && passes;
            before[a.0 as usize] |= before[i] && copies;
        }
    }
    after.iter().zip(before).map(|(a, b)| *a || b).collect()
}

/// Marks in `out` the nodes that a pinned pick keeps f32.
pub(super) fn keep_exact(g: &Graph, entry: usize, pins: &Pins, out: &mut [bool]) {
    if exact_picks(pins) {
        let picks = head_to_picks(g, entry);
        out.iter_mut().zip(picks).for_each(|(o, p)| *o |= p);
    }
}

/// Whether `stage` sends the floats of a pinned pick.
pub(super) fn crosses(exact: bool, pins: &Pins, stage: &Stage) -> bool {
    exact && exact_picks(pins) && stage.facts().lower == Lower::Crossing
}
