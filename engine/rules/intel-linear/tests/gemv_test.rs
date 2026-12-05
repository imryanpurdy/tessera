//! Intel Xe2 GEMV dispatch and occupancy tests.

use tessera_gpukit::testing;
use tessera_intel_linear as _;
use tessera_kernels as _;
use tessera_lower::form::named;
use tessera_lower::{Device, Pick, Pins, Settings, Shape, lower};
use tessera_run_device as _;

fn xe2_platform() -> tessera_gpukit::platform::Platform {
    let limits = tessera_lower::Limits {
        lanes: 16,
        group_bytes: 64 << 10,
        group_threads: 1024,
        ..tessera_lower::Limits::assumed()
    };
    let asked = tessera_gpukit::platform::Asked {
        backend: "intel",
        arch: "0xe223".into(),
        name: "Intel(R) Arc(TM) Pro B70 Graphics".into(),
        driver: String::new(),
        units: 32,
        bandwidth: 604e9,
        memory: 30 << 30,
        integrated: false,
        limits,
    };
    tessera_gpukit::platform::Platform::new(asked)
}

fn gemv_step(
    plat: &tessera_gpukit::platform::Platform,
    fname: &str,
    m: u64,
    n: usize,
    k: usize,
) -> (String, usize, usize) {
    let rows = [tessera_graph::Dim::bounded(
        tessera_graph::DimName::Rows,
        64,
    )];
    let g = tessera_testkit::graphs::linear(&rows, k as u64, n as u64);
    let dev = Device::default()
        .on(plat.clone())
        .pinned(Pins::all(named(fname).unwrap()));
    let plan = lower(&g, 0, &[(tessera_graph::DimName::Rows, m)], &dev).unwrap();
    let step = plan
        .steps
        .iter()
        .find(|s| s.rule == "intel_gemv")
        .expect("intel_gemv step");
    let launch = step.launches().into_iter().next().unwrap();
    let (across, threads) = match launch.shape {
        Shape::Grid {
            across, threads, ..
        } => (across, threads),
        other => panic!("unexpected shape {other:?}"),
    };
    (step.kernel.entry().to_string(), across, threads)
}

#[test]
fn xe2_gemv_dispatch() {
    let plat = xe2_platform();
    let cases = [
        (
            "bf16",
            1u64,
            10240usize,
            320usize,
            "intel_gemv_bf16_r2_8x5",
            256,
            128,
        ),
        ("bf16", 1, 320, 10240, "intel_gemv_bf16_coop_6x1", 320, 96),
        ("bf16", 1, 2048, 512, "intel_gemv_bf16_r2_8x1", 256, 128),
        ("mxfp8", 1, 640, 2560, "intel_gemv_mxfp8_coop_3x1", 640, 48),
        ("mxfp8", 1, 4120, 2560, "intel_gemv_mxfp8_r2_16x4", 65, 256),
        ("mxfp8", 1, 1536, 2560, "intel_gemv_mxfp8_r1_8x1", 192, 128),
        ("bf16", 4, 128, 256, "intel_gemv_bf16_m_8x1", 16, 128),
    ];
    for (fname, m, n, k, entry, across, threads) in cases {
        let (got, got_across, got_threads) = gemv_step(&plat, fname, m, n, k);
        assert_eq!(got, entry, "{fname} {m}x{n}x{k}");
        assert_eq!((got_across, got_threads), (across, threads), "{got}");
    }
}

#[test]
fn mxfp4_off_gemv() {
    let plat = xe2_platform();
    let rows = [tessera_graph::Dim::bounded(tessera_graph::DimName::Rows, 8)];
    let g = tessera_testkit::graphs::linear(&rows, 256, 256);
    let dev = Device::default()
        .on(plat)
        .pinned(Pins::all(named("mxfp4").unwrap()));
    if let Ok(plan) = lower(&g, 0, &[(tessera_graph::DimName::Rows, 1)], &dev) {
        assert!(plan.steps.iter().all(|s| s.rule != "intel_gemv"));
    }
}

#[test]
fn gemv_bandwidth_shapes_parity() {
    if !testing::intel_requested() {
        return;
    }
    testing::require_gpu();
    let settings = Settings {
        backend: Pick::Gpu(tessera_gpukit::backend::Backend::Intel),
        ..Settings::default()
    };
    let plat = Device::guess(&settings).platform;
    let rows = [tessera_graph::Dim::bounded(tessera_graph::DimName::Rows, 8)];
    let shapes = [(1u64, 10240usize, 320usize), (1, 320, 10240)];
    for fname in ["bf16", "mxfp8"] {
        let form = named(fname).unwrap();
        let dev = Device::default().on(plat.clone()).pinned(Pins::all(form));
        for &(m, n, k) in &shapes {
            let g = tessera_testkit::graphs::linear(&rows, k as u64, n as u64);
            let plan = lower(&g, 0, &[(tessera_graph::DimName::Rows, m)], &dev).unwrap();
            let mut draws = tessera_testkit::Noise(7);
            let x = tessera_interp::Tensor::f32(
                vec![m as usize, k],
                (0..m as usize * k).map(|_| draws.draw()).collect(),
            );
            let raw: Vec<f32> = (0..n * k).map(|_| draws.draw() * 0.5).collect();
            let w = tessera_interp::Tensor::f32(vec![n, k], form.roundtrip(&raw));
            let want =
                tessera_interp::run(&g, std::slice::from_ref(&w), 0, std::slice::from_ref(&x))
                    .unwrap();
            let mut runner = tessera_run::open(plan, &settings).unwrap();
            runner.load(0, w.view()).unwrap();
            let got = runner.run(&[x.view()]).unwrap().remove(0);
            let cos = tessera_testkit::cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(cos >= 0.9999, "{fname} {m}x{n}x{k} cos={cos}");
        }
    }
}
