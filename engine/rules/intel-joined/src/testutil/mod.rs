//! Graphs, plans and host runs of the joined writes.

mod host;
mod plans;

use tessera_codegen::Dialect;
use tessera_device::Backend;
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_intel_linear::testutil::check_ze_limits;
use tessera_lower::form::{BF16_FORM, FP8_FORM, Load};
use tessera_lower::{Device, Pins, Plan, Platform, Source, Step, kept, lower};
use tessera_trace::{EntryKind, Linear, Mask, Model, Norm, Port, Role, Tensor, Vector};

pub use host::{equal_rows_yield, joined_match_plain, kept_match_nodes, rows_stand_alone};
pub use plans::{cards_join_writes, tables_by_reader, uneven_pairs_stay};

/// Rows a slot can hold in these graphs.
const ROOM: usize = 64;
/// Layer norm epsilon of the index key.
const EPS: f32 = 1e-6;
/// Served forms of stored rows and kept rows.
const SERVED_FORMS: [&dyn Load; 2] = [BF16_FORM, FP8_FORM];

/// An input with `dims` values a row.
fn port(role: Role, dims: &[u64], dtype: DType) -> Port {
    let rows = std::iter::once(DimExpr::from(Rows));
    let shape: Vec<DimExpr> = rows.chain(dims.iter().map(|&d| d.into())).collect();
    let ty = TensorType::new(shape, dtype);
    Port { role, ty }
}

/// Weight and bias of a norm over `width` values.
fn gain_and_bias(m: &Model, width: &DimExpr) -> (Norm, Vector) {
    let line = |name: &str| {
        let ty = TensorType::new(vec![width.clone()], DType::F32);
        m.weight(&[PathSeg::Field(name.into())], ty)
    };
    (Norm::of(line("k_norm")), Vector::of(line("k_bias")))
}

/// The layer norm of an index key of `width` values.
fn normed(m: &Model, x: &Tensor, width: impl Into<DimExpr>) -> Tensor {
    let (gain, bias) = gain_and_bias(m, &width.into());
    x.center().rms_norm(&gain, EPS).add_vector(&bias)
}

/// A matmul from 256 to 256 values.
fn square(m: &Model, name: &str) -> Linear {
    let ty = TensorType::new(vec![DimExpr::from(256u64); 2], DType::F32);
    Linear::of(m.weight(&[PathSeg::Field(name.into())], ty))
}

/// Three appends, with a norm on the keys if `norm`.
fn attention(seqs: u64, norm: bool) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Seqs, seqs),
        Dim::bounded(Context, ROOM as u64),
        Dim::fixed(Heads, 4),
        Dim::fixed(KvHeads, 2),
        Dim::fixed(HeadDim, 128),
        Dim::bounded(Rows, 64),
    ]);
    let floats = |dims: &[u64]| port(Role::Tokens, dims, DType::F32);
    let rows = [&[4, 128][..], &[256], &[256], &[128]].map(floats);
    let ids = [Role::Slots, Role::Positions].map(|role| port(role, &[], DType::U32));
    let ports = [&rows[..], &ids].concat();
    let ins = m.entry_many(EntryKind::Step, &ports);
    let [q, k, v, idx, slots, positions] = &ins[..] else {
        panic!("six inputs")
    };
    let wide = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let narrow = TensorType::new([Seqs, Context, HeadDim], DType::F32);
    let (keys, values, index) = (m.kept(wide.clone()), m.kept(wide), m.kept(narrow));
    let by = [slots, positions];
    // Halving first makes another launch store each row.
    let index = normed(&m, &idx.scale(0.5), HeadDim).append(&index, by);
    let heads = |t: &Tensor| t.reshape(vec![Rows.into(), KvHeads.into(), HeadDim.into()]);
    let k = heads(&k.matmul(&square(&m, "wk")));
    let v = heads(&v.matmul(&square(&m, "wv")));
    let k = match norm {
        true => k.rms_norm(&gain_and_bias(&m, &HeadDim.into()).0, EPS),
        false => k,
    };
    let (keys, values) = (k.append(&keys, by), v.append(&values, by));
    let out = m.attend_rows(Mask::Causal, 0.125, [q, &keys, &values], by, None);
    let rows = [&keys, &values, &index].map(|t| t.gather(slots));
    let logits = [&rows[0], &rows[1], &rows[2], &out].map(|t| (Role::Logits, t));
    m.finish(logits)
}

/// `dev` with stored rows and kept rows in `forms`.
fn pinned(dev: Device, layout: &str, forms: [&'static dyn Load; 2]) -> Device {
    let [stored, held] = forms;
    let pins = Pins::all(BF16_FORM).activations(stored).kept(held);
    let mut dev = dev.pinned(pins);
    dev.kept = kept::named(layout).expect("layout");
    dev
}

/// `dev` with both joined writes on or off.
fn joined(mut dev: Device, on: bool) -> Device {
    for name in ["intel_kv_write", "intel_key_write"] {
        let knob = format!("{name}:on={}", u8::from(on));
        dev.knobs.parse(&knob).expect("knob");
    }
    dev
}

/// An Intel card as served, with the knobs of `arch`.
fn card(arch: &str) -> Device {
    let mut chip = Platform::preset("intel", "0xe223").expect("the B70");
    chip.arch = arch.into();
    pinned(Device::default().on(chip), "paged", SERVED_FORMS)
}

fn plan(g: &Graph, dev: &Device, rows: usize) -> Plan {
    let sizes = [(Context, ROOM as u64), (Rows, rows as u64)];
    lower(g, 0, &sizes, dev).expect("lower")
}

/// The joined writes of `plan`.
fn ours(plan: &Plan) -> impl Iterator<Item = &Step> {
    plan.steps.iter().filter(|s| s.rule.ends_with("_write"))
}

/// One B70 takes both joined writes at every row count.
pub fn same_plan_everywhere() {
    let g = attention(4, false);
    let entries = |dev: &Device, rows: usize| -> Vec<String> {
        let plan = plan(&g, dev, rows);
        ours(&plan).map(|s| s.kernel.entry().to_string()).collect()
    };
    let b70 = card("0xe223");
    let want = entries(&b70, 1);
    assert_eq!(want.len(), 2, "{want:?}");
    for rows in 1..=64 {
        assert_eq!(entries(&b70, rows), want, "{rows} rows");
        let plan = plan(&g, &b70, rows);
        let plain = plan.steps.iter().filter(|s| s.rule == "append").count();
        assert_eq!(plain, 0, "{rows} rows");
    }
    assert!(entries(&card("0xe20b"), 4).is_empty(), "another chip");
    assert!(entries(&joined(b70, false), 4).is_empty(), "knobs off");
}

/// A normed key keeps the fused write that also norms.
pub fn wider_writes_stay() {
    let plan = plan(&attention(4, true), &card("0xe223"), 4);
    let rules: Vec<&str> = plan.steps.iter().map(|s| s.rule).collect();
    assert!(rules.contains(&"kv_norm_scatter"), "{rules:?}");
    assert!(!rules.contains(&"intel_kv_write"), "{rules:?}");
}

/// Both served texts build for the B70 without a spill.
pub fn texts_never_spill() {
    let plan = plan(&attention(4, false), &card("0xe223"), 1);
    assert_eq!(ours(&plan).count(), 2);
    for step in ours(&plan) {
        let Source::Made(body) = step.kernel.source() else {
            panic!("{} has a generated text", step.rule);
        };
        let text = body.text().render(Dialect::of(Backend::Intel));
        check_ze_limits(&text, step.rule);
    }
}
