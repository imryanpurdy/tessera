//! Plans of the joined writes: four cards, and uneven pairs.

use tessera_graph::DimName::{Context, HeadDim, Heads, Hidden, KvHeads, Rows, Seqs};
use tessera_graph::{Composite, DType, Dim, DimExpr, Graph, Op, Parts, PathSeg, TensorType};
use tessera_graph_passes::{own_rows_attn, shard};
use tessera_lower::form::Load;
use tessera_lower::kernels::Map;
use tessera_lower::rule::ProposeFn;
use tessera_lower::{Arg, Cluster, Device, Draft, Kernel, Launch, Plan, Rule, Source, Step};
use tessera_lower::{T, Term, Tree, ZoneKind, lower};
use tessera_trace::{EntryKind, Linear, Mask, Model, Port, Role, Tensor};

use super::{card, normed, port};

/// Rows a slot can hold, more than a window needs.
const LONG: u64 = 512;
/// Width of one key head here.
const HEAD: u64 = 256;
/// Width of an index key.
const INDEX: u64 = 128;

fn model() -> Model {
    Model::new(vec![
        Dim::fixed(Seqs, 4),
        Dim::bounded(Context, LONG),
        Dim::fixed(Hidden, 256),
        Dim::fixed(Heads, 4),
        Dim::fixed(KvHeads, 1),
        Dim::fixed(HeadDim, HEAD),
        Dim::bounded(Rows, 64),
    ])
}

fn plan(g: &Graph, dev: &Device, rows: usize) -> Plan {
    let sizes = [(Context, LONG), (Rows, rows as u64)];
    lower(g, 0, &sizes, dev).expect("lower")
}

/// The weight `name` from `inp` to `out` values.
fn linear(m: &Model, name: &str, inp: impl Into<DimExpr>, out: impl Into<DimExpr>) -> Linear {
    let ty = TensorType::new(vec![out.into(), inp.into()], DType::F32);
    Linear::of(m.weight(&[PathSeg::Field(name.into())], ty))
}

/// Keeps `x` as rows shaped `row`, by slot and position.
fn keep(m: &Model, x: &Tensor, row: &[DimExpr], by: [&Tensor; 2]) -> Tensor {
    let shaped = |lead: &[DimExpr]| [lead, row].concat();
    let ty = TensorType::new(shaped(&[Seqs.into(), Context.into()]), DType::F32);
    x.reshape(shaped(&[Rows.into()])).append(&m.kept(ty), by)
}

/// The served attention layer behind one hidden row.
fn layer() -> Graph {
    let m = model();
    let ids = |role| port(role, &[], DType::U32);
    let hidden = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, Hidden], DType::F32),
    };
    let ports = [hidden, ids(Role::Slots), ids(Role::Positions)];
    let [x, slots, positions] = m.entry(EntryKind::Step, ports);
    let by = [&slots, &positions];
    let [out, index] = m.composite(Composite::Attention, || {
        let through = |name: &str, out: DimExpr| x.matmul(&linear(&m, name, Hidden, out));
        let q = through("wq", DimExpr::from(Heads) * HeadDim);
        let [k, v] = ["wk", "wv"].map(|w| through(w, DimExpr::from(KvHeads) * HeadDim));
        let index = normed(&m, &through("index", INDEX.into()), INDEX);
        let index = keep(&m, &index, &[INDEX.into()], by);
        let [keys, values] = [k, v].map(|t| keep(&m, &t, &[KvHeads.into(), HeadDim.into()], by));
        let q = q.reshape(vec![Rows.into(), Heads.into(), HeadDim.into()]);
        let out = m.attend_rows(Mask::Causal, 0.0625, [&q, &keys, &values], by, None);
        let flat = out.reshape(vec![Rows.into(), DimExpr::from(Heads) * HeadDim]);
        let back = linear(&m, "wo", DimExpr::from(Heads) * HeadDim, Hidden);
        [flat.matmul(&back), index.gather(&slots)]
    });
    // The residual add makes the cards split and sum it.
    m.finish([(Role::Logits, &x.add(&out)), (Role::Logits, &index)])
}

/// Every rule that norms an index key or keeps rows.
fn keepers(plan: &Plan) -> Vec<&'static str> {
    let ours = |r: &&str| ["layer_norm", "append"].contains(r) || r.ends_with("_write");
    let mut rules: Vec<_> = plan.steps.iter().map(|s| s.rule).filter(ours).collect();
    rules.sort_unstable();
    rules
}

/// Four cards join the writes, whole and split rows alike.
pub fn cards_join_writes() {
    let whole = shard(&layer(), &Parts::even(4)).expect("shard").graph;
    let whole = whole.wired(DType::Bf16);
    let split = own_rows_attn(&whole).expect("owned rows");
    let mesh = card("0xe223").zoned(Cluster::mesh(4, ZoneKind::Gpu));
    let mesh = mesh.ranked((0..4).collect());
    let both: &[&str] = &["intel_key_write", "intel_kv_write"];
    // Split rows are gathered between the norm and its write.
    let apart: &[&str] = &["append", "intel_kv_write", "layer_norm"];
    let cases: [(&Graph, &[usize], _, _); 2] = [
        (&whole, &[1, 16, 64], both, "all_reduce"),
        (&split, &[64], apart, "gather_rows"),
    ];
    for (g, sizes, want, crossing) in cases {
        for (&rows, rank) in sizes.iter().flat_map(|r| (0..4).map(move |rank| (r, rank))) {
            let plan = plan(g, &mesh.clone().as_rank(rank), rows);
            assert_eq!(keepers(&plan), want, "{rows} rows, card {rank}");
            let crosses = plan.steps.iter().any(|s| s.rule == crossing);
            assert!(crosses, "{rows} rows, card {rank}: no {crossing}");
        }
    }
}

/// How an attention reads its keys and values.
#[derive(Clone, Copy, Debug)]
struct Reads {
    mask: Mask,
    /// Whether it reads listed rows only.
    listed: bool,
    /// Width of one value head.
    head: u64,
    /// Whether a second attention reads the same values whole.
    shared: bool,
}

/// One attention that `reads` its rows, and an index key.
fn attention(reads: Reads) -> Graph {
    let m = model();
    let floats = |dims: &[u64]| port(Role::Tokens, dims, DType::F32);
    let ids = |role, dims: &[u64]| port(role, dims, DType::U32);
    let row = [&[4, HEAD][..], &[256], &[INDEX]].map(floats);
    let by = [ids(Role::Slots, &[]), ids(Role::Positions, &[])];
    let ports = [&row[..], &by, &[ids(Role::Keys, &[8])]].concat();
    let ins = m.entry_many(EntryKind::Step, &ports);
    let [q, x, index, slots, positions, list] = &ins[..] else {
        panic!("six inputs")
    };
    let by = [slots, positions];
    let kept = |name: &str, head: u64| {
        let wide = x.matmul(&linear(&m, name, 256u64, 2 * head));
        keep(&m, &wide, &[2u64.into(), head.into()], by)
    };
    let index = keep(&m, &normed(&m, index, INDEX), &[INDEX.into()], by);
    let (keys, other) = (kept("wk", HEAD), kept("other", HEAD));
    let values = kept("wv", reads.head);
    let list = reads.listed.then_some(list);
    let mut outs = vec![index.gather(slots)];
    outs.push(m.attend_rows(reads.mask, 0.0625, [q, &keys, &values], by, list));
    if reads.shared {
        outs.push(m.attend_rows(Mask::Causal, 0.0625, [q, &other, &values], by, None));
    } else {
        outs.push(other.gather(slots));
    }
    let logits: Vec<_> = outs.iter().map(|t| (Role::Logits, t)).collect();
    m.finish_many(&logits)
}

/// The B70 plan of one attention over four rows.
fn four_rows(reads: Reads, dev: &Device) -> Plan {
    plan(&attention(reads), dev, 4)
}

/// The served reads: all keys, and values as wide.
const SERVED: Reads = Reads {
    mask: Mask::Causal,
    listed: false,
    head: HEAD,
    shared: false,
};

/// Stands for an attention. The rules here skip narrower values.
#[derive(Debug)]
struct StandIn;

impl Kernel for StandIn {
    fn name(&self) -> &'static str {
        "stand_in"
    }

    fn source(&self) -> Source {
        Map::plain(Vec::new()).source()
    }

    fn launches(&self, _: &Step) -> Vec<Launch> {
        Vec::new()
    }

    fn accepts(&self, _: usize, _: &dyn Load) -> bool {
        true
    }

    fn emits(&self, _: &dyn Load) -> bool {
        true
    }
}

fn stand_in(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let &[q, k, v, ..] = &node.args[..] else {
        return None;
    };
    let ours = matches!(node.term, Term::Op(Op::Attend(_)));
    ours.then(|| vec![Draft::new(StandIn, [q, k, v], tree.elements(at))])
}

/// Keys join values that lie alike, and no others.
pub fn uneven_pairs_stay() {
    let window = Reads {
        mask: Mask::Back(7),
        ..SERVED
    };
    let listed = Reads {
        listed: true,
        ..SERVED
    };
    let shared = |reads: Reads| Reads {
        shared: true,
        ..reads
    };
    let half = Reads {
        head: HEAD / 2,
        ..SERVED
    };
    let any = Rule::made("stand_in", module_path!(), stand_in as ProposeFn);
    let dev = card("0xe223").adding(any);
    let same = [SERVED, shared(SERVED), window, listed].map(|r| (r, true));
    // Narrower values, then another ring, then another reader kind.
    let differ = [half, shared(window), shared(listed)].map(|r| (r, false));
    for (reads, joins) in same.into_iter().chain(differ) {
        let want: &[&str] = match joins {
            true => &["append", "intel_key_write", "intel_kv_write"],
            false => &["append", "append", "append", "intel_key_write"],
        };
        let plan = four_rows(reads, &dev);
        assert_eq!(keepers(&plan), want, "{reads:?}");
    }
}

/// Listed keys and index keys read their own page tables.
pub fn tables_by_reader() {
    let mut dev = card("0xe223");
    dev.index_rows = Some((LONG as usize, LONG as usize));
    let reads = Reads {
        listed: true,
        ..SERVED
    };
    let plan = four_rows(reads, &dev);
    let tables = [plan.table, plan.index_table].map(|t| t.expect("two tables"));
    for (rule, want) in [
        ("intel_kv_write", [true, false]),
        ("intel_key_write", [false, true]),
    ] {
        let step = plan.steps.iter().find(|s| s.rule == rule).expect(rule);
        let args = &step.launches()[0].args;
        let reads = tables.map(|t| args.contains(&Arg::at(t, 0)));
        assert_eq!(reads, want, "{rule}");
    }
}
