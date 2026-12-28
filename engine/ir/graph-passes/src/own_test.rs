use crate::shard_test::two_layers;
use crate::{Shared, Unshard, own_rows_attn_with, shard};
use tessera_graph::{Composite, Dim, DimName, NodeId, Op, Parts, Region, Row, Stage};

/// Exchanges of `two_layers` whose matmuls lie in `kind` regions.
fn exchanges(kind: Composite, shared: Shared, turn: bool) -> [usize; 3] {
    let mut g = two_layers();
    g.dims[1] = Dim::fixed(DimName::Hidden, 12);
    for up in [6, 11].map(NodeId) {
        let (end, out) = (NodeId(up.0 + 3), NodeId(up.0 + 2));
        g.regions.push(Region {
            kind,
            start: up,
            end,
            inputs: g.reads(up, end),
            outputs: vec![out],
            named: None,
        });
    }
    let whole = Unshard {
        shared,
        turn,
        ..Unshard::default()
    };
    let sh = shard(&g, &Parts::even(2)).unwrap().graph;
    let own = own_rows_attn_with(&sh, whole).unwrap();
    [Stage::ReduceScatter, Stage::AllGather, Stage::GatherRows].map(|s| {
        let op = Op::Row(Row(vec![s]));
        own.nodes.iter().filter(|n| n.op == op).count()
    })
}

#[test]
fn whole_rows_by_region() {
    use Composite::{Attention, Mlp, Moe};
    assert_eq!(exchanges(Attention, Shared::Mlps, false), [2, 0, 2]);
    // Six columns gather in place of a sum of twelve.
    assert_eq!(exchanges(Attention, Shared::Off, true), [0, 2, 2]);
    assert_eq!(exchanges(Moe, Shared::Off, true), [2, 0, 2]);
    assert_eq!(exchanges(Moe, Shared::Pairs, true), [0, 0, 0]);
    assert_eq!(exchanges(Mlp, Shared::Sums, true), [2, 0, 2]);
    assert_eq!(exchanges(Mlp, Shared::Mlps, true), [0, 0, 0]);
}
