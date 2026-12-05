//! Intel Xe2 DPAS matmul lowering and parity tests.

use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::{Asked, Platform};
use tessera_gpukit::testing;
use tessera_graph::DimName::{Ffn, Hidden, Rows, Seqs};
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, Stage, TensorType};
use tessera_intel_linear as _;
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::named;
use tessera_lower::{Device, Limits, Pick, Pins, Settings, Source, lower};
use tessera_run::open;
use tessera_run_device as _;
use tessera_testkit::graphs::{chain, linear, with_bf16_x, with_stage};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind, Linear, Model, Port, Role, declare};

fn b70_platform() -> Platform {
    let mut limits = Limits::assumed();
    limits.lanes = 32;
    limits.group_bytes = 128 * 1024;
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

fn check_linear_parity(
    plat: &tessera_gpukit::LowerPlatform,
    settings: &Settings,
    prefix: &str,
    forms: &[(&str, f32)],
    shapes: &[(u64, usize, usize)],
    seed: u64,
    max_rows: u64,
) {
    let rows = [Dim::bounded(Rows, max_rows)];
    let mut draws = Noise(seed);
    for &(fname, tol) in forms {
        let form = named(fname).unwrap();
        let dev = Device::default().on(plat.clone()).pinned(Pins::all(form));
        for &(m, n, k) in shapes {
            let g = linear(&rows, k as u64, n as u64);
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            assert!(
                plan.steps
                    .iter()
                    .any(|s| s.kernel.name().starts_with(prefix)),
                "{fname} {m}x{n}x{k} got {:?}",
                plan.steps
                    .iter()
                    .map(|s| s.kernel.name())
                    .collect::<Vec<_>>()
            );
            let x = Tensor::f32(
                vec![m as usize, k],
                (0..m as usize * k).map(|_| draws.draw()).collect(),
            );
            let raw: Vec<f32> = (0..n * k).map(|_| draws.draw() * 0.5).collect();
            let w = Tensor::f32(vec![n, k], form.roundtrip(&raw));
            let want = run(&g, std::slice::from_ref(&w), 0, std::slice::from_ref(&x)).unwrap();
            let mut runner = open(plan, settings).unwrap();
            runner.load(0, w.view()).unwrap();
            let got = runner.run(&[x.view()]).unwrap().remove(0);
            let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
            let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            println!("{prefix} {fname:9} {m:3}x{n:4}x{k:3} cos={cos:.6} max_abs={diff:.3e}");
            assert!(
                cos >= tol,
                "{prefix} {fname} {m}x{n}x{k}: cos={cos} max_abs={diff}"
            );
        }
    }
}

#[test]
fn xe2_selection() {
    let rows = [Dim::bounded(Rows, 2048)];
    let plat = b70_platform();
    let g = linear(&rows, 256, 256);
    for fname in ["bf16", "f16", "fp8", "int4_g32", "q4_0", "q8_0", "mxfp8"] {
        let dev = Device::default()
            .on(plat.clone())
            .pinned(Pins::all(named(fname).unwrap()));
        for m in [16u64, 32, 128] {
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert!(
                names.iter().any(|n| n.starts_with("intel_mm_")),
                "{fname} m={m} got {names:?}"
            );
        }
    }
}

#[test]
fn dpas_hardware_parity() {
    if !testing::intel_requested() {
        return;
    }
    testing::require_gpu();
    let settings = Settings {
        backend: Pick::Gpu(Backend::Intel),
        ..Settings::default()
    };
    let plat = Device::guess(&settings).platform;
    let forms = [
        ("bf16", 0.9999f32),
        ("f16", 0.9999),
        ("fp8", 0.9999),
        ("int4_g32", 0.9999),
        ("q4_0", 0.9999),
        ("q8_0", 0.9999),
        ("mxfp8", 0.9999),
    ];
    let shapes = [
        (13u64, 73usize, 128usize),
        (29, 96, 128),
        (128, 256, 256),
        (256, 2048, 96),
    ];
    check_linear_parity(&plat, &settings, "intel_mm_", &forms, &shapes, 42, 512);
    // Check SiLU*mul epilogue fusion on bf16.
    let rows = [Dim::bounded(Rows, 512)];
    let mut draws = Noise(77);
    let form = named("bf16").unwrap();
    let base = linear(&rows, 128, 128);
    let out_ty = base.nodes[base.entries[0].outputs[0].node.0 as usize]
        .ty
        .clone();
    let g = with_stage(
        with_stage(base, Stage::Act(Act::Silu), None),
        Stage::Mul,
        Some(out_ty),
    );
    let dev = Device::default().on(plat).pinned(Pins::all(form));
    let plan = lower(&g, 0, &[(Rows, 64)], &dev).unwrap();
    assert_eq!(plan.steps.len(), 1, "expected fused epilogue");
    let x = Tensor::f32(vec![64, 128], (0..64 * 128).map(|_| draws.draw()).collect());
    let o = Tensor::f32(vec![64, 128], (0..64 * 128).map(|_| draws.draw()).collect());
    let raw: Vec<f32> = (0..128 * 128).map(|_| draws.draw() * 0.5).collect();
    let w = Tensor::f32(vec![128, 128], form.roundtrip(&raw));
    let want = run(&g, std::slice::from_ref(&w), 0, &[x.clone(), o.clone()]).unwrap();
    let mut runner = open(plan, &settings).unwrap();
    runner.load(0, w.view()).unwrap();
    let got = runner.run(&[x.view(), o.view()]).unwrap().remove(0);
    let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
    assert!(cos >= 0.9999, "silu_mul cos={cos}");
}

#[test]
fn gemv_hardware_parity() {
    if !testing::intel_requested() {
        return;
    }
    testing::require_gpu();
    let settings = Settings {
        backend: Pick::Gpu(Backend::Intel),
        ..Settings::default()
    };
    let plat = Device::guess(&settings).platform;
    let forms = [
        ("bf16", 0.99999f32),
        ("f16", 0.99999),
        ("fp8", 0.99999),
        ("f32", 0.99999),
        ("int4_g32", 0.99999),
        ("q4_0", 0.99999),
        ("q8_0", 0.99999),
        ("mxfp8", 0.99999),
    ];
    let shapes = [
        (1u64, 64usize, 512usize),
        (1, 700, 128),
        (1, 4096, 512),
        (2, 128, 256),
    ];
    check_linear_parity(&plat, &settings, "intel_gemv_", &forms, &shapes, 99, 64);
}

fn port(role: Role, shape: Vec<DimExpr>, dtype: DType) -> Port {
    Port {
        role,
        ty: TensorType::new(shape, dtype),
    }
}

/// Ragged conv with a fused residual, activations in `xw`.
fn conv_graph(width: u64, max_rows: u64, xw: DType) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Hidden, width),
    ]);
    let rows: DimExpr = Rows.into();
    let xp = port(Role::Tokens, vec![rows.clone(), Hidden.into()], xw);
    let wp = port(Role::Tokens, vec![Hidden.into(), 4u64.into()], xw);
    let sp = port(Role::Slots, vec![rows.clone()], DType::U32);
    let pp = port(Role::Positions, vec![rows.clone()], DType::U32);
    let rp = port(Role::Tokens, vec![rows, Hidden.into()], xw);
    let [x, w, s, p, r] = m.entry(EntryKind::Step, [xp, wp, sp, pp, rp]);
    let state = TensorType::new(vec![Seqs.into(), 3u64.into(), Hidden.into()], DType::F32);
    let y = x.conv_rows_dynamic(&w, 1u32, &m.kept(state), [&s, &p]);
    m.finish([(Role::Logits, &r.add(&x.add(&y).scale(0.5f32)))])
}

fn lowered(
    plat: &Platform,
    g: &Graph,
    pins: Pins,
    sizes: &[(tessera_graph::DimName, u64)],
) -> Vec<(String, String)> {
    let dev = Device::default().on(plat.clone()).pinned(pins);
    let plan = lower(g, 0, sizes, &dev).unwrap();
    plan.steps
        .iter()
        .map(|s| {
            let src = s.kernel.source();
            (s.kernel.name().to_string(), src.entry().to_string())
        })
        .collect()
}

#[test]
fn bf16_head_gemv() {
    let plat = b70_platform();
    let act = named("bf16").unwrap();
    let rows = [Dim::bounded(Rows, 1)];
    for (fname, n, k) in [
        ("bf16", 154_880usize, 6144usize),
        ("mxfp8", 154_880, 6144),
        ("int4_g32", 6144, 6144),
        ("q8_0", 2048, 6144),
        ("q4_0", 2048, 6144),
    ] {
        let g = with_bf16_x(linear(&rows, k as u64, n as u64));
        let pins = Pins::all(named(fname).unwrap()).activations(act);
        let steps = lowered(&plat, &g, pins, &[(Rows, 1)]);
        assert!(
            steps
                .iter()
                .any(|(_, e)| e.starts_with("intel_gemv_") && e.contains("_x_")),
            "{fname} {n}x{k} got {steps:?}"
        );
    }
}

#[test]
fn bf16_chain_gemv() {
    let plat = b70_platform();
    let act = named("bf16").unwrap();
    let rows = [Dim::bounded(Rows, 1)];
    for fname in ["bf16", "mxfp8", "int4_g32"] {
        let g = with_bf16_x(chain(&rows, 6144, 6144, 2));
        let pins = Pins::all(named(fname).unwrap())
            .activations(act)
            .outputs(act);
        let steps = lowered(&plat, &g, pins, &[(Rows, 1)]);
        assert!(
            steps
                .iter()
                .any(|(_, e)| e.starts_with("intel_gemv_") && e.contains("_a_")),
            "{fname} got {steps:?}"
        );
    }
}

#[test]
fn bf16_prefill_mm() {
    let plat = b70_platform();
    let act = named("bf16").unwrap();
    let rows = [Dim::bounded(Rows, 256)];
    for (fname, act_tag) in [("bf16", "_x_"), ("mxfp8", "_x_"), ("int4_g32", "_a_")] {
        let g = if act_tag == "_a_" {
            with_bf16_x(chain(&rows, 2048, 4096, 2))
        } else {
            with_bf16_x(linear(&rows, 2048, 4096))
        };
        let mut pins = Pins::all(named(fname).unwrap()).activations(act);
        if act_tag == "_a_" {
            pins = pins.outputs(act);
        }
        let steps = lowered(&plat, &g, pins, &[(Rows, 128)]);
        assert!(
            steps
                .iter()
                .any(|(_, e)| e.starts_with("intel_mm_") && e.contains(act_tag)),
            "{fname} {act_tag} got {steps:?}"
        );
    }
}

#[test]
fn bf16_conv_rows() {
    let plat = b70_platform();
    let act = named("bf16").unwrap();
    for (form, dtype) in [(named("f32").unwrap(), DType::F32), (act, DType::Bf16)] {
        let g = conv_graph(6144, 2048, dtype);
        let pins = Pins::all(form).activations(form).outputs(form);
        let steps = lowered(&plat, &g, pins, &[(Seqs, 4), (Rows, 2048)]);
        assert!(
            steps.iter().any(|(n, _)| n == "intel_conv_rows"),
            "{form:?} got {steps:?}"
        );
    }
}

/// `x @ w + b`, with `b` a per-column weight row.
#[derive(tessera_trace::Weights)]
struct WB {
    #[shape(Hidden, Ffn)]
    w: Linear,
    #[shape(Ffn)]
    b: tessera_trace::Vector,
}

fn bias_graph(max_rows: u64, k: u64, n: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Hidden, k),
        Dim::fixed(Ffn, n),
    ]);
    let w: WB = declare(&m);
    let rows: DimExpr = Rows.into();
    let xp = port(Role::Tokens, vec![rows, Hidden.into()], DType::F32);
    let [x] = m.entry(EntryKind::Step, [xp]);
    let out = x.matmul(&w.w).add(w.b.stored());
    m.finish([(Role::Logits, &out)])
}

/// Entry, read forms, write form of the first `prefix` step.
fn step_forms(g: &Graph, pins: Pins, rows: u64, prefix: &str) -> (String, Vec<String>, String) {
    let dev = Device::default().on(b70_platform()).pinned(pins);
    let plan = lower(g, 0, &[(Rows, rows)], &dev).unwrap();
    let s = plan
        .steps
        .iter()
        .find(|s| s.kernel.name().starts_with(prefix))
        .unwrap_or_else(|| panic!("{prefix} missing in plan"));
    (
        s.kernel.source().entry().to_string(),
        s.reads.iter().map(|r| r.form.name().to_string()).collect(),
        s.write.form.name().to_string(),
    )
}

fn conv_forms(form: &str, dtype: DType) -> (u64, String, String) {
    let f = named(form).unwrap();
    let dev = Device::default()
        .on(b70_platform())
        .pinned(Pins::all(f).activations(f).outputs(f));
    let g = conv_graph(6144, 2048, dtype);
    let plan = lower(&g, 0, &[(Seqs, 4), (Rows, 2048)], &dev).unwrap();
    let s = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "intel_conv_rows")
        .expect("intel conv rows");
    (
        s.kernel.source().hash(),
        s.reads[0].form.name().to_string(),
        s.write.form.name().to_string(),
    )
}

#[test]
fn conv_rows_io() {
    // f32 sites get the plain source, bf16 the flagged one.
    let body = format!(
        "{}{}",
        include_str!("../src/common.kernel"),
        include_str!("../src/conv.kernel")
    );
    let plain = Box::leak(body.clone().into_boxed_str());
    let flagged = Box::leak(format!("#define X_BF16 1\n#define Y_BF16 1\n{body}").into_boxed_str());
    let (hash, read, write) = conv_forms("f32", DType::F32);
    assert_eq!(
        hash,
        Source::only(Backend::Intel, plain, "intel_conv_t4_d1").hash()
    );
    assert_eq!((read.as_str(), write.as_str()), ("f32", "f32"));
    let (hash, read, write) = conv_forms("bf16", DType::Bf16);
    assert_eq!(
        hash,
        Source::only(Backend::Intel, flagged, "intel_conv_t4_d1").hash()
    );
    assert_eq!((read.as_str(), write.as_str()), ("bf16", "bf16"));
}

#[test]
fn gemv_bias_bf16() {
    let bf16 = named("bf16").unwrap();
    let g = bias_graph(8, 6144, 2048);
    let (entry, reads, write) = step_forms(&g, Pins::all(bf16), 1, "intel_gemv_");
    assert_eq!(write, "f32");
    assert_eq!(reads[2], "bf16", "bias blob widened: {entry} {reads:?}");
}

#[test]
fn mm_bias_bf16() {
    let bf16 = named("bf16").unwrap();
    let g = bias_graph(512, 2048, 4096);
    let (entry, reads, write) = step_forms(&g, Pins::all(bf16), 256, "intel_mm_");
    assert_eq!(write, "f32");
    assert_eq!(reads[2], "bf16", "bias blob widened: {entry} {reads:?}");
}

#[test]
fn gemv_store_f32() {
    let bf16 = named("bf16").unwrap();
    let g = with_bf16_x(bias_graph(8, 6144, 2048));
    let pins = Pins::all(bf16).activations(bf16);
    let (entry, _, write) = step_forms(&g, pins, 1, "intel_gemv_");
    assert_eq!(write, "f32");
    assert!(
        !entry.contains("_y_") && !entry.contains("_a_"),
        "{entry} stores bf16 into the f32 Add buffer"
    );
}

#[test]
fn mm_store_f32() {
    let bf16 = named("bf16").unwrap();
    let g = with_bf16_x(bias_graph(512, 2048, 4096));
    let pins = Pins::all(bf16).activations(bf16);
    let (entry, _, write) = step_forms(&g, pins, 256, "intel_mm_");
    assert_eq!(write, "f32");
    assert!(
        !entry.contains("_y_") && !entry.contains("_a_"),
        "{entry} stores bf16 into the f32 Add buffer"
    );
}
