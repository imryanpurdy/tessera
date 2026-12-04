//! QSA picked-key decode plan, shape and sentinel tests.

use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Picks, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Mask, Port, Role, TensorType};
use tessera_intel_linear as _;
use tessera_lower::{Device, Knobs, Recipe, lower};
use tessera_trace::Model;

mod common;
use common::b70_platform;

fn base_ports(kv: TensorType) -> Vec<Port> {
    vec![
        Port {
            role: Role::Tokens,
            ty: TensorType::new([Rows, Heads, HeadDim], DType::F32),
        },
        Port {
            role: Role::Tokens,
            ty: kv.clone(),
        },
        Port {
            role: Role::Tokens,
            ty: kv,
        },
        Port {
            role: Role::Slots,
            ty: TensorType::new([Rows], DType::U32),
        },
        Port {
            role: Role::Positions,
            ty: TensorType::new([Rows], DType::U32),
        },
    ]
}

fn picked_graph(ctx: u64, picks: u64, sinks: bool) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Context, ctx),
        Dim::bounded(Picks, picks),
        Dim::bounded(Rows, 1),
        Dim::fixed(Seqs, 1),
        Dim::fixed(Heads, 4),
        Dim::fixed(KvHeads, 1),
        Dim::fixed(HeadDim, 256),
    ]);
    let kv = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let mut ports = base_ports(kv);
    ports.push(Port {
        role: Role::Picks,
        ty: TensorType::new([Rows, Picks], DType::U32),
    });
    if sinks {
        ports.push(Port {
            role: Role::Tokens,
            ty: TensorType::new([Heads], DType::F32),
        });
    }
    let t = m.entry_many(EntryKind::Step, &ports);
    let out = if sinks {
        m.attend_rows_sinks(
            Mask::Causal,
            0.0625,
            [&t[0], &t[1], &t[2]],
            [&t[3], &t[4]],
            Some(&t[5]),
            &t[6],
        )
    } else {
        m.attend_rows(
            Mask::Causal,
            0.0625,
            [&t[0], &t[1], &t[2]],
            [&t[3], &t[4]],
            Some(&t[5]),
        )
    };
    m.finish([(Role::Logits, &out)])
}

fn dense_graph(ctx: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, 1),
        Dim::fixed(Seqs, 1),
        Dim::fixed(Heads, 4),
        Dim::fixed(KvHeads, 1),
        Dim::fixed(HeadDim, 256),
    ]);
    let kv = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let t = m.entry_many(EntryKind::Step, &base_ports(kv));
    let out = m.attend_rows(
        Mask::Causal,
        0.0625,
        [&t[0], &t[1], &t[2]],
        [&t[3], &t[4]],
        None,
    );
    m.finish([(Role::Logits, &out)])
}

fn plan_for(
    g: &Graph,
    dims: &[(tessera_graph::DimName, u64)],
    recipe: Option<&Recipe>,
) -> tessera_lower::Plan {
    let mut dev = Device::default().on(b70_platform());
    if let Some(r) = recipe {
        dev = dev.with(r);
    }
    lower(g, 0, dims, &dev).unwrap()
}

fn names(plan: &tessera_lower::Plan) -> Vec<&'static str> {
    plan.steps.iter().map(|s| s.kernel.name()).collect()
}

#[test]
fn picked_decode_plans() {
    let g = picked_graph(512, 64, false);
    let plan = plan_for(&g, &[(Context, 512), (Rows, 1), (Picks, 64)], None);
    assert_eq!(names(&plan), ["intel_attn_dec", "intel_attn_reduce"]);
    let launch = &plan.steps[0].launches()[0];
    assert_eq!(launch.args.len(), 20);
}

#[test]
fn dense_decode_plans() {
    let g = dense_graph(512);
    let plan = plan_for(&g, &[(Context, 512), (Rows, 1)], None);
    assert_eq!(names(&plan), ["intel_attn_dec", "intel_attn_reduce"]);
    let launch = &plan.steps[0].launches()[0];
    assert_eq!(launch.args.len(), 20);
}

#[test]
fn picked_sinks_fallback() {
    let g = picked_graph(512, 64, true);
    let plan = plan_for(&g, &[(Context, 512), (Rows, 1), (Picks, 64)], None);
    assert!(!names(&plan).iter().any(|n| n.starts_with("intel_attn")));
}

#[test]
fn long_context_splits() {
    let g = picked_graph(1024, 64, false);
    let dims = [(Context, 1024), (Rows, 1), (Picks, 64)];
    let base = plan_for(&g, &dims, None);
    assert_eq!(base.steps[0].write.len, 4 * 8 * 258);
    let mut knobs = Knobs::default();
    knobs.parse("intel_attn:long_ctx_keys=512").unwrap();
    knobs.parse("intel_attn:split_goal_long=4").unwrap();
    let recipe = Recipe {
        shape: knobs,
        ..Recipe::default()
    };
    let tuned = plan_for(&g, &dims, Some(&recipe));
    assert_eq!(tuned.steps[0].write.len, 4 * 4 * 258);
}

fn pick_stop(ids: &[u32], keys: u32) -> usize {
    if ids[ids.len() - 1] < keys {
        return ids.len();
    }
    let (mut lo, mut hi) = (0, ids.len());
    while lo < hi {
        let mid = (lo + hi) / 2;
        if ids[mid] < keys {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

fn prefix_len(ids: &[u32], keys: u32) -> usize {
    ids.iter().take_while(|&&id| id < keys).count()
}

#[test]
fn picked_sentinel_prefix() {
    let cases = [
        (vec![0, 3, 9, 255, 256, 300], 256u32),
        (vec![7, 8], 256),
        (vec![256, 256], 256),
        (vec![5, 5, 6], 5),
        ((0..300).collect::<Vec<u32>>(), 300),
    ];
    for (ids, keys) in cases {
        assert_eq!(pick_stop(&ids, keys), prefix_len(&ids, keys), "{ids:?}");
    }
}
