//! Intel Xe2 WY prefill dispatch over ragged delta rows.

use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::Rows;
use tessera_graph::Graph;
use tessera_intel_linear as _;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::{Compute, Device, Plan, Shape, lower};
use tessera_testkit::graphs::ragged_delta;

fn xe2() -> Platform {
    Platform::preset("intel", "0xe223").expect("B70 preset")
}

fn plan(g: &Graph, rows: u64, compute: Compute, knob: Option<(&str, u64)>) -> Plan {
    let mut dev = Device::default().on(xe2()).with_compute(compute);
    if let Some((spot, value)) = knob {
        dev.knobs.set(spot, value).expect("knob");
    }
    lower(g, 0, &[(Rows, rows)], &dev).expect("plan")
}

fn picks(g: &Graph, rows: u64, compute: Compute) -> Vec<String> {
    plan(g, rows, compute, None)
        .steps
        .iter()
        .map(|s| s.kernel.entry().to_string())
        .collect()
}

fn grid(g: &Graph, rows: u64, compute: Compute) -> (usize, usize) {
    match plan(g, rows, compute, None).steps[0].launches()[0].shape {
        Shape::Grid {
            across, threads, ..
        } => (across, threads),
        _ => panic!("delta runs a grid"),
    }
}

#[test]
fn wy_prefill_routes_bf16() {
    let g = ragged_delta(4, [32, 16, 128, 128], 2048);
    for rows in [32u64, 64, 2048] {
        assert_eq!(
            picks(&g, rows, Compute::Bf16),
            ["intel_delta_wy32"],
            "rows {rows}"
        );
        assert_eq!(
            grid(&g, rows, Compute::Bf16),
            (4 * 32 * 2, 512),
            "rows {rows}"
        );
    }
    let short = ragged_delta(4, [32, 16, 128, 64], 2048);
    assert_eq!(picks(&short, 64, Compute::Bf16), ["intel_delta_wy32"]);
    assert_eq!(grid(&short, 64, Compute::Bf16).0, 4 * 32);
}

#[test]
fn wy_decode_and_exact() {
    let g = ragged_delta(4, [32, 16, 128, 128], 2048);
    for rows in [1u64, 8, 16] {
        assert_eq!(
            picks(&g, rows, Compute::Bf16),
            ["intel_delta_dec_128"],
            "decode {rows}"
        );
    }
    for rows in [17u64, 24, 64] {
        assert_eq!(
            picks(&g, rows, Compute::Exact),
            ["intel_delta_128"],
            "exact {rows}"
        );
    }
}

#[test]
fn wy_knob_bounds() {
    let g = ragged_delta(4, [32, 16, 128, 128], 2048);
    assert_eq!(picks(&g, 24, Compute::Bf16), ["intel_delta_128"]);
    let raised = plan(
        &g,
        24,
        Compute::Bf16,
        Some(("intel_delta_wy:wy_min_rows", 17)),
    );
    assert_eq!(
        raised.steps[0].kernel.entry().to_string(),
        "intel_delta_wy32"
    );
    let small = plan(&g, 64, Compute::Bf16, Some(("intel_delta_wy:wy_chunk", 16)));
    assert_eq!(
        small.steps[0].kernel.entry().to_string(),
        "intel_delta_wy16"
    );
}

#[test]
fn wy_value_tiles() {
    let g = ragged_delta(4, [32, 16, 128, 96], 2048);
    assert_eq!(picks(&g, 64, Compute::Bf16), ["intel_delta_128"]);
    let k64 = ragged_delta(4, [32, 16, 64, 128], 2048);
    assert_eq!(picks(&k64, 64, Compute::Bf16), ["intel_delta_64"]);
}
