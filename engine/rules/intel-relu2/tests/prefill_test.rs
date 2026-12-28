//! Gates for Intel Xe2 grouped MXFP4 prefill and coalesced mix.

use tessera_gpukit::testing;
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, DimExpr, Entry, EntryKind, Graph, Op, Output, Port, Role, Row, Stage,
    TensorType,
};
use tessera_intel_relu2::testutil::base::{PLAIN, b70_platform, bf16_bytes};
use tessera_intel_relu2::testutil::pf_mix::{
    bf16_ulp, pf_chain_parity, pf_host_bf16, pf_mix_cpu_parity, pf_mix_host, pf_mix_lowering_gate,
    pf_mix_ocloc_gate,
};
use tessera_intel_relu2::testutil::prefill::{
    PfCardCase, pf_card_cases, pf_card_graph, pf_card_inputs, pf_card_plan, pf_case_graph,
    pf_cases_readable, pf_cpu_parity, pf_lowering_gate, pf_ocloc_gate, pf_scale_fold, picked_graph,
};
use tessera_intel_relu2::testutil::tile::{
    both_host_parity, both_plans, lines_host_parity, tile_cuts_agree, tile_epilogue,
    tile_host_parity, tile_ocloc, tile_plans, tile_strange,
};
use tessera_interp::run as interp_run;
use tessera_lower::form::named;
use tessera_lower::{Backend, Compute, Device, Pick, Pins, Settings, Tensor, Weight, lower};
use tessera_rules as _;
use tessera_run::{Run, open};
use tessera_run_device as _;
use tessera_testkit::graphs::push_node;
use tessera_testkit::{cosine_f32, max_abs_diff};

#[test]
fn pf_scale() {
    pf_scale_fold();
    pf_cases_readable();
}

#[test]
fn pf_ocloc() {
    pf_ocloc_gate();
    pf_mix_ocloc_gate();
}

#[test]
fn pf_lowering() {
    pf_lowering_gate();
    pf_mix_lowering_gate();
}

/// Two expert passes over the same picks take one grouping.
#[test]
fn pf_shares_groups() {
    let mut g = picked_graph(512, 1024, 768, 10, false, true, None);
    let mat = g.nodes[g.entries[0].outputs[0].node.0 as usize].clone();
    let pick = g.nodes[mat.args[1].0 as usize].clone();
    let mut second = g.weights[0].clone();
    second.path.push(second.path[0].clone());
    let ty = second.ty.clone();
    g.weights.push(second);
    let w = push_node(&mut g, Op::Weight(1), vec![], ty);
    let picked = push_node(&mut g, pick.op, vec![w, pick.args[1]], pick.ty);
    let node = push_node(&mut g, mat.op, vec![mat.args[0], picked], mat.ty);
    g.entries[0].outputs.push(Output {
        role: Role::Logits,
        node,
    });
    let (mx4, bf16) = (named("mxfp4").unwrap(), named("bf16").unwrap());
    let mut dev = Device::default()
        .on(b70_platform())
        .pinned(Pins::all(mx4).activations(bf16).outputs(bf16))
        .with_compute(Compute::Bf16);
    dev.knobs.parse(PLAIN).expect("a knob");
    let plan = lower(&g, 0, &[(Rows, 100)], &dev).expect("lower two passes");
    let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    let count = |want: &str| names.iter().filter(|n| **n == want).count();
    assert_eq!(count("intel_mxfp4_pf"), 2, "{names:?}");
    assert_eq!(count("intel_mxfp4_group"), 1, "{names:?}");
}

#[test]
fn pf_parity() {
    pf_cpu_parity();
}

#[test]
fn pf_mix_gate() {
    pf_mix_cpu_parity();
    pf_chain_parity();
}

#[test]
fn tile_rows() {
    tile_host_parity();
}

#[test]
fn tile_cuts() {
    tile_cuts_agree();
}

#[test]
fn tile_odd_inputs() {
    tile_strange();
}

#[test]
fn tile_table() {
    tile_epilogue();
}

#[test]
fn tile_chip() {
    tile_ocloc();
}

#[test]
fn tile_plan() {
    tile_plans();
}

#[test]
fn tile_both() {
    both_host_parity();
}

#[test]
fn tile_both_lines() {
    lines_host_parity();
}

#[test]
fn tile_both_plan() {
    both_plans();
}

/// Rounds every f32 through BF16 storage and returns f32.
fn round_vec(vals: &[f32]) -> Vec<f32> {
    bf16_bytes(vals)
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16))
        .collect()
}

/// Converts f32 values to BF16 bit patterns.
fn to_bf16_u16(vals: &[f32]) -> Vec<u16> {
    bf16_bytes(vals)
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| u16::from_le_bytes(b))
        .collect()
}

/// Appends input ports and finalizes a single-output forward graph.
fn build_stage_graph(
    ins: Vec<TensorType>,
    build: impl FnOnce(&mut Graph, &[tessera_graph::NodeId]) -> tessera_graph::NodeId,
) -> Graph {
    let mut g = Graph::new(vec![Dim::bounded(Rows, 256)]);
    let ids: Vec<_> = ins
        .iter()
        .enumerate()
        .map(|(port, ty)| {
            push_node(
                &mut g,
                Op::Input {
                    entry: 0,
                    port: port as u32,
                },
                vec![],
                ty.clone(),
            )
        })
        .collect();
    let node = build(&mut g, &ids);
    let inputs = ins
        .into_iter()
        .map(|ty| Port {
            role: Role::Logits,
            ty,
        })
        .collect();
    let outputs = vec![Output {
        role: Role::Logits,
        node,
    }];
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs,
        outputs,
    });
    g
}

/// Builds standalone clamped ReLU^2 graph for staged interp checks.
fn relu2_graph(k_top: u64, n: u64, cap: f32) -> Graph {
    let ty = TensorType::new(
        vec![
            DimExpr::from(Rows),
            DimExpr::Const(k_top),
            DimExpr::Const(n),
        ],
        DType::F32,
    );
    build_stage_graph(vec![ty.clone()], |g, ids| {
        let mut st = |s: Stage, a: Vec<_>| push_node(g, Op::Row(Row(vec![s])), a, ty.clone());
        let s1 = st(Stage::Scale(cap.recip()), vec![ids[0]]);
        let th = st(Stage::Act(Act::Tanh), vec![s1]);
        let s2 = st(Stage::Scale(cap), vec![th]);
        let rl = st(Stage::Act(Act::Relu), vec![s2]);
        st(Stage::Mul, vec![rl, rl])
    })
}

/// Builds standalone `Op::Mix(1)` graph for staged interp checks.
fn mix_only_graph(k_top: u64, n: u64) -> Graph {
    let [r, tk, nd] = [
        DimExpr::from(Rows),
        DimExpr::Const(k_top),
        DimExpr::Const(n),
    ];
    let d_ty = TensorType::new(vec![r.clone(), tk.clone(), nd.clone()], DType::F32);
    let g_ty = TensorType::new(vec![r.clone(), tk], DType::F32);
    let o_ty = TensorType::new(vec![r, nd], DType::F32);
    build_stage_graph(vec![d_ty, g_ty], |g, ids| {
        push_node(g, Op::Mix(1), vec![ids[0], ids[1]], o_ty)
    })
}

/// Builds GPU plan input tensors matching `plan.inputs` dtypes.
fn plan_tensors(
    plan: &tessera_lower::Plan,
    c: &PfCardCase,
    x: &[f32],
    ids: &[u32],
    gates: &[f32],
) -> Vec<Tensor> {
    let mk = |idx: usize, shape: Vec<usize>, vals: &[f32]| -> Tensor {
        if plan.inputs[idx].form.dtype() == DType::Bf16 {
            Tensor::from_bytes(shape, DType::Bf16, &bf16_bytes(vals))
        } else {
            Tensor::f32(shape, vals.to_vec())
        }
    };
    let x_shape = if c.with_mix {
        vec![c.rows, c.k_top, c.k]
    } else {
        vec![c.rows, c.k]
    };
    let xt = mk(0, x_shape, x);
    let it = Tensor::u32(vec![c.rows, c.k_top], ids.to_vec());
    if c.with_mix {
        vec![xt, it, mk(2, vec![c.rows, c.k_top], gates)]
    } else {
        vec![xt, it]
    }
}

/// Checks compiled host-C kernels against BF16-storage `tessera_interp`.
#[test]
fn pf_interp_parity() {
    let mx4 = named("mxfp4").expect("mxfp4");
    for (with_mix, cap) in [(false, Some(16.0)), (true, None)] {
        let c = PfCardCase {
            name: if with_mix { "interp_mix" } else { "interp_up" },
            rows: 20,
            experts: 8,
            k_top: 10,
            n: if with_mix { 256 } else { 64 },
            k: if with_mix { 256 } else { 64 },
            cap,
            with_mix,
        };
        let g_bf = pf_card_graph(&c);
        let plan = pf_card_plan(&g_bf, c.rows, true);
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        let want_steps: &[&str] = if with_mix {
            &["intel_mxfp4_group", "intel_mxfp4_pf", "intel_mxfp4_pf_mix"]
        } else {
            &["intel_mxfp4_group", "intel_mxfp4_pf"]
        };
        assert_eq!(names, want_steps, "{}: unexpected steps {names:?}", c.name);
        let (mut w, mut x, ids, gates) = pf_card_inputs(&c, 77 + u64::from(with_mix));
        // Pin (row=0, col=0) of `up` to exact s=1.0, cap=16.0 -> 0x3f7f.
        if !with_mix {
            let rb = (c.k / 32) * 17;
            let off = (ids[0] as usize) * c.n * rb;
            w[off..off + rb].fill(0);
            w[off] = 127;
            w[off + 1] = 2;
            x[..c.k].fill(0.0);
            x[0] = 1.0;
        }
        let wt = Tensor::f32(vec![c.experts, c.n, c.k], mx4.unpack_all(&w));
        let x_shape = if with_mix {
            vec![c.rows, c.k_top, c.k]
        } else {
            vec![c.rows, c.k]
        };
        // Stage 1: picked matmul with BF16-stored inputs and intermediate.
        let mat_case = PfCardCase {
            cap: None,
            with_mix: false,
            ..c
        };
        let g_mat = if with_mix {
            let mut m = pf_case_graph(&c, false);
            m.entries[0].outputs[0].node = m.nodes[m.entries[0].outputs[0].node.0 as usize].args[0];
            m.entries[0].inputs.pop();
            m
        } else {
            pf_case_graph(&mat_case, false)
        };
        let mat_ins = [
            Tensor::f32(x_shape, round_vec(&x)),
            Tensor::u32(vec![c.rows, c.k_top], ids.clone()),
        ];
        let mat_f32 = interp_run(&g_mat, &[wt], 0, &mat_ins)
            .expect("interp mat")
            .remove(0)
            .view()
            .to_f32()
            .expect("mat f32");
        let mat_bf = Tensor::f32(vec![c.rows, c.k_top, c.n], round_vec(&mat_f32));
        // Stage 2: FP32 activation or `Op::Mix(1)` followed by BF16 store.
        let stage2 = if with_mix {
            let g_mx = mix_only_graph(c.k_top as u64, c.n as u64);
            let gt = Tensor::f32(vec![c.rows, c.k_top], round_vec(&gates));
            interp_run(&g_mx, &[], 0, &[mat_bf, gt]).expect("interp mix")
        } else {
            let g_act = relu2_graph(c.k_top as u64, c.n as u64, cap.expect("cap"));
            interp_run(&g_act, &[], 0, &[mat_bf]).expect("interp act")
        };
        let want_bits = to_bf16_u16(&stage2[0].view().to_f32().expect("s2 f32"));
        let got_bits = pf_host_bf16(&c, &x, &w, &ids, &gates);
        assert_eq!(got_bits.len(), want_bits.len());
        if !with_mix {
            assert_eq!(want_bits[0], 0x3f7f, "interp s=1.0 cap=16 must be 0x3f7f");
            assert_eq!(got_bits[0], 0x3f7f, "pf s=1.0 cap=16 must be 0x3f7f");
        }
        // `pf_mix` uses FMA vs interp mul+add (<=1 BF16 ULP).
        let mut max_ulp = 0u32;
        for (i, (&g, &w)) in got_bits.iter().zip(&want_bits).enumerate() {
            let ulp = bf16_ulp(g, w);
            max_ulp = max_ulp.max(ulp);
            assert!(
                ulp <= 1,
                "{}: idx={i} got=0x{g:04x} want=0x{w:04x} ulp={ulp}",
                c.name
            );
        }
        assert!(max_ulp <= 1, "{}: max_ulp={max_ulp}", c.name);
    }
}

/// Times each plan step via `Run::repeat` GPU event clock.
fn time_steps(runner: &mut dyn Run, warmup: usize, iters: usize) -> Vec<f64> {
    let n_steps = runner.plan().steps.len();
    (0..n_steps)
        .map(|si| {
            let _ = runner.repeat(si, warmup).expect("warmup");
            runner.repeat(si, iters).expect("repeat") * 1e3
        })
        .collect()
}

/// Runs B70 card bit-checks and GPU-clocked timing for prefill shapes.
#[test]
fn pf_card_timing() {
    if !testing::intel_requested() {
        println!("skipped without a card");
        return;
    }
    testing::require_gpu();
    let cfg = Settings {
        backend: Pick::Gpu(Backend::Intel),
        ..Settings::default()
    };
    let mx4 = named("mxfp4").expect("mxfp4");
    let mut layer_2048_ms = 0.0f64;
    let mut up_256 = Vec::new();
    let mut dn_mid_256 = Vec::new();
    let mut dn_out_256 = Vec::new();
    for c in pf_card_cases() {
        let seed = if c.with_mix { 302 } else { 301 };
        let g = pf_card_graph(&c);
        let (p_fast, p_ref) = (
            pf_card_plan(&g, c.rows, true),
            pf_card_plan(&g, c.rows, false),
        );
        let down_slot = c.with_mix.then(|| p_fast.steps[1].write);
        let out_slot = p_fast.outputs[0].slot;
        let (w, x, ids, gates) = pf_card_inputs(&c, seed);
        let ins_ref = plan_tensors(&p_ref, &c, &x, &ids, &gates);
        let ins_fast = plan_tensors(&p_fast, &c, &x, &ids, &gates);
        let views_ref: Vec<_> = ins_ref.iter().map(Tensor::view).collect();
        let views_fast: Vec<_> = ins_fast.iter().map(Tensor::view).collect();
        let wt = Weight::Packed(mx4, w);
        let mut r_ref = open(p_ref, &cfg).expect("open ref");
        r_ref.load_weight(0, &wt).expect("load ref w");
        let want = r_ref
            .run(&views_ref)
            .expect("run ref")
            .remove(0)
            .view()
            .to_f32()
            .expect("ref f32");
        let mut r_fast = open(p_fast, &cfg).expect("open fast");
        r_fast.load_weight(0, &wt).expect("load fast w");
        let out_t = r_fast.run(&views_fast).expect("run fast").remove(0);
        // `run` widens BF16 values, the slot keeps them.
        let out_bytes = r_fast.held().bytes(out_slot).expect("read output");
        // Check 256/2048 bit-identity and exact `pf_mix` host FMA.
        if let Some(ds) = down_slot {
            let dn_bytes = r_fast.held().bytes(ds).expect("read down");
            let want_mix = pf_mix_host(&dn_bytes, &gates, c.rows, c.k_top, c.n);
            assert!(
                out_bytes == want_mix,
                "{}: pf_mix host FMA mismatch",
                c.name
            );
            if c.rows == 256 {
                dn_mid_256 = dn_bytes;
                dn_out_256 = out_bytes.clone();
            } else {
                assert_eq!(
                    &dn_bytes[..dn_mid_256.len()],
                    dn_mid_256.as_slice(),
                    "{}: down 256 vs 2048 prefix mismatch",
                    c.name
                );
                assert_eq!(
                    &out_bytes[..dn_out_256.len()],
                    dn_out_256.as_slice(),
                    "{}: mix 256 vs 2048 prefix mismatch",
                    c.name
                );
            }
        } else if c.rows == 256 {
            up_256 = out_bytes.clone();
        } else {
            assert_eq!(
                &out_bytes[..up_256.len()],
                up_256.as_slice(),
                "{}: up 256 vs 2048 prefix mismatch",
                c.name
            );
        }
        let got = out_t.view().to_f32().expect("fast f32");
        assert!(got.iter().all(|v| v.is_finite()), "{}: non-finite", c.name);
        let cos = cosine_f32(&got, &want);
        let mad = max_abs_diff(&got, &want);
        assert!(cos >= 0.9995, "{}: cos={cos} max={mad}", c.name);
        let iters = if c.rows >= 2048 { 10 } else { 20 };
        let steps = time_steps(&mut *r_fast, 3, iters);
        let ms: f64 = steps.iter().sum();
        let pf_ms = steps[1];
        let w_bytes = (c.experts * c.n * (c.k / 32) * 17) as f64;
        let io_bytes = if c.with_mix {
            2.0 * (c.rows * c.k_top * (c.k + c.n) + c.rows * c.n) as f64
        } else {
            2.0 * (c.rows * c.k + c.rows * c.k_top * c.n) as f64
        };
        let gbs = (w_bytes + io_bytes) / (pf_ms * 1e-3) / 1e9;
        let tflops = (2.0 * (c.rows * c.k_top * c.n * c.k) as f64) / (pf_ms * 1e-3) / 1e12;
        println!(
            "{}: cos={cos:.6} max={mad:.3e} steps={steps:.3?} total={ms:.3} ms pf={pf_ms:.3} ms {gbs:.1} GB/s {tflops:.2} TFLOPS PASS",
            c.name
        );
        if c.rows == 2048 {
            layer_2048_ms += ms;
        }
    }
    println!(
        "2048-tok projection: {layer_2048_ms:.3} ms/layer, 28 layers = {:.2} ms PASS",
        layer_2048_ms * 28.0
    );
}
