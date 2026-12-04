//! Intel Xe2 kernel text and lowering tests.

use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{self, Hidden, Rows, TopK, Vocab};
use tessera_graph::{DType, Dim, EntryKind, Graph, Port, Role, TensorType};
use tessera_intel_kernels::kernel_text;
use tessera_kernels as _;
use tessera_lower::form::{BF16_FORM, Pins};
use tessera_lower::module::module;
use tessera_lower::{Device, Limits, lower};
use tessera_trace::{Embed, Model, Weights};

const WIDTH: DimName = DimName::named("Width");
const UNPAD: DimName = DimName::named("Unpad");

fn b70() -> Platform {
    let limits = Limits {
        lanes: 32,
        group_bytes: 128 * 1024,
        ..Limits::assumed()
    };
    Platform::new(Asked {
        backend: "intel",
        arch: "0xe223".into(),
        name: "Intel(R) Arc(TM) Pro B70 Graphics".into(),
        driver: String::new(),
        limits,
        units: 32,
        bandwidth: 608e9,
        integrated: false,
        memory: 30 << 30,
    })
}

fn device() -> Device {
    Device::default().on(b70())
}

fn argmax_graph(rows: u64, width: u64) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Rows, rows),
        Dim::fixed(WIDTH, width),
        Dim::fixed(TopK, 1),
    ]);
    let [x] = m.entry(
        EntryKind::Step,
        [Port {
            role: Role::Logits,
            ty: TensorType::new([Rows, WIDTH], DType::F32),
        }],
    );
    let out = x.top_k(TopK);
    m.finish([(Role::Tokens, &out)])
}

fn topk_graph(rows: u64, width: u64, k: u64) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Rows, rows),
        Dim::fixed(WIDTH, width),
        Dim::fixed(TopK, k),
    ]);
    let [x] = m.entry(
        EntryKind::Step,
        [Port {
            role: Role::Logits,
            ty: TensorType::new([Rows, WIDTH], DType::F32),
        }],
    );
    m.finish([(Role::Tokens, &x.top_k(TopK))])
}

fn lmhead_graph(rows: u64, k: u64, vocab: u64, unpadded: u64) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Rows, rows),
        Dim::fixed(Hidden, k),
        Dim::fixed(Vocab, vocab),
        Dim::fixed(UNPAD, unpadded),
        Dim::fixed(TopK, 1),
    ]);
    let head = Embed::declare(&m, &mut Vec::new(), &[Vocab.into(), Hidden.into()]);
    let [x] = m.entry(
        EntryKind::Step,
        [Port {
            role: Role::Logits,
            ty: TensorType::new([Rows, Hidden], DType::F32),
        }],
    );
    let logits = x
        .unembed(&head)
        .slice(1, 0u64, UNPAD)
        .scale(30.0f32.recip())
        .act(tessera_graph::Act::Tanh)
        .scale(30.0);
    m.finish([(Role::Tokens, &logits.top_k(TopK))])
}

fn text(key: &str) -> &'static str {
    kernel_text(module(key, Backend::Intel).unwrap())
}

#[test]
fn intel_argmax_lowers() {
    let src = text("kernels/argmax");
    for name in ["intel_argmax_row", "intel_argmax_part", "intel_argmax_fin"] {
        assert!(src.contains(name), "missing {name}");
    }
    let dev = device();
    let steps = |rows: u64, width: u64| -> Vec<&'static str> {
        let g = argmax_graph(rows, width);
        lower(&g, 0, &[], &dev)
            .unwrap()
            .steps
            .iter()
            .map(|s| s.kernel.name())
            .collect()
    };
    assert_eq!(
        steps(1, 200_058),
        vec!["intel_argmax_part", "intel_argmax_fin"]
    );
    assert_eq!(steps(64, 200_058), vec!["intel_argmax_row"]);
    assert_eq!(steps(4, 513), vec!["intel_argmax_row"]);
}

#[test]
fn intel_lmhead_lowers() {
    let src = text("kernels/lmhead");
    assert!(src.contains("intel_lmhead_part") && src.contains("intel_lmhead_fin"));
    assert!(src.contains("peak_group_best"));
    let dev = Device::default().on(b70()).pinned(Pins::all(BF16_FORM));
    let plan = lower(&lmhead_graph(1, 2304, 201_024, 200_058), 0, &[], &dev).unwrap();
    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(names.contains(&"intel_lmhead_part"), "got {names:?}");
}

#[test]
fn intel_route_lowers() {
    let src = text("kernels/route");
    for name in [
        "intel_route_wave",
        "intel_route_wave_bf16",
        "intel_route_wave512",
        "intel_route_wide",
        "intel_route_wide_bf16",
    ] {
        assert!(src.contains(name), "missing {name}");
    }
    let plan = lower(&topk_graph(1, 128, 2), 0, &[], &device()).unwrap();
    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(names.contains(&"intel_topk_small"), "got {names:?}");
}

#[test]
fn intel_gate_text() {
    let src = text("kernels/gate");
    for name in [
        "intel_rms_concat_k",
        "intel_gate_norm_k",
        "intel_gate_blend_k",
    ] {
        assert!(src.contains(name), "missing {name}");
    }
    assert!(src.contains("GATE_VEC_REG") && src.contains("peak_group_sum"));
}

#[test]
fn intel_attn_res_text() {
    let src = text("kernels/attn_res");
    assert!(src.contains("intel_attn_res_n1") && src.contains("intel_attn_res_n3"));
    assert!(src.contains("AR_WARPS") && src.contains("peak_sub_sum"));
}
