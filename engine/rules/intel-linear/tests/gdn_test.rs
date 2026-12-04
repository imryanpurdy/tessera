//! Intel Xe2 Gated DeltaNet and causal conv rule routing.

use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{Hidden, Rows, Seqs};
use tessera_graph::{DType, Dim, DimExpr, Graph, PathSeg, Role};
use tessera_intel_linear as _;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::{Device, Limits, Shape, lower};
use tessera_testkit::graphs::ragged_delta;
use tessera_trace::{EntryKind, Model, Port, Taps, TensorType, Weights};

fn b70() -> Platform {
    let mut limits = Limits::assumed();
    limits.lanes = 32;
    limits.group_bytes = 64 << 10;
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

fn plan_of(g: &Graph, rows: u64) -> tessera_lower::Plan {
    let dev = Device::default().on(b70());
    lower(g, 0, &[(Rows, rows)], &dev).unwrap()
}

fn picks(g: &Graph, rows: u64) -> Vec<String> {
    plan_of(g, rows)
        .steps
        .iter()
        .map(|s| s.kernel.entry().to_string())
        .collect()
}

fn across(g: &Graph, rows: u64) -> usize {
    match plan_of(g, rows).steps[0].launches()[0].shape {
        Shape::Grid { across, .. } => across,
        _ => panic!("delta runs a grid"),
    }
}

fn conv_graph(seqs: u64, width: u64, taps: u64, dilation: u64, max_rows: u64) -> Graph {
    let dims = vec![
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Hidden, width),
        Dim::bounded(Rows, max_rows),
    ];
    let m = Model::new(dims);
    let ids = TensorType::new([Rows], DType::U32);
    let [x, slots, pos] = m.entry(
        EntryKind::Step,
        [
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, Hidden], DType::F32),
            },
            Port {
                role: Role::Slots,
                ty: ids.clone(),
            },
            Port {
                role: Role::Positions,
                ty: ids,
            },
        ],
    );
    let mut path = vec![PathSeg::Field("taps".into())];
    let w = Taps::declare(&m, &mut path, &[width.into(), taps.into()]);
    let hist = (taps - 1) * dilation;
    let state = m.kept(TensorType::new(
        vec![
            DimExpr::from(Seqs),
            DimExpr::Const(hist),
            DimExpr::from(Hidden),
        ],
        DType::F32,
    ));
    let out = x.conv_rows(&w, dilation as u32, &state, [&slots, &pos]);
    m.finish([(Role::Logits, &out)])
}

#[test]
fn delta_routes_native() {
    let g = ragged_delta(4, [32, 16, 128, 128], 2048);
    for rows in [1u64, 4, 8, 16] {
        assert_eq!(picks(&g, rows), ["intel_delta_dec_128"], "decode {rows}");
        assert_eq!(across(&g, rows), 4 * 32 * 2, "decode tiles {rows}");
    }
    for rows in [17u64, 64, 2048] {
        assert_eq!(picks(&g, rows), ["intel_delta_128"], "chunk {rows}");
        assert_eq!(across(&g, rows), 4 * 32 * 2, "chunk tiles {rows}");
    }
    let g64 = ragged_delta(4, [32, 16, 64, 64], 2048);
    assert_eq!(picks(&g64, 8), ["intel_delta_64"]);
}

#[test]
fn conv_routes_native() {
    for (taps, dilation, entry) in [(4u64, 1u64, "intel_conv_t4_d1"), (4, 3, "intel_conv_t4_d3")] {
        for rows in [1u64, 16, 17, 2048] {
            let g = conv_graph(4, 128, taps, dilation, 2048);
            assert_eq!(picks(&g, rows), [entry], "taps {taps} rows {rows}");
        }
    }
    let ple = conv_graph(2, 2048, 4, 3, 4096);
    assert_eq!(picks(&ple, 512), ["intel_conv_t4_d3"]);
}
