//! Integration gates for `intel_delta_hh_decode`.

use tessera_gpukit::testing;
use tessera_graph::DimName::Rows;
use tessera_graph::{
    DType, Dim, DimExpr, Entry, EntryKind, Graph, Op, Output, Port, Role, Row, Stage, TensorType,
};
use tessera_intel_delta::testutil::{
    CARD_ROWS, hh_decode, intel_settings, norm_gate::check_bf16_ulps, report_card,
};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::Settings;
use tessera_rules as _;
use tessera_run_device::open;
use tessera_testkit::graphs::push_node;
use tessera_testkit::{max_abs_diff, x_pair_of};

fn stage_graph(tail: &[u64], st: Stage) -> Graph {
    let mut g = Graph::new(vec![Dim::bounded(Rows, 64)]);
    let mut sh = vec![DimExpr::from(Rows)];
    sh.extend(tail.iter().map(|&d| DimExpr::Const(d)));
    let ty = TensorType::new(sh, DType::F32);
    let x = push_node(&mut g, Op::Input { entry: 0, port: 0 }, vec![], ty.clone());
    let y = push_node(&mut g, Op::Row(Row(vec![st])), vec![x], ty.clone());
    let inp = Port {
        role: Role::Tokens,
        ty,
    };
    let out = Output {
        role: Role::Logits,
        node: y,
    };
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![inp],
        outputs: vec![out],
    });
    g
}

fn run_stage(x: Tensor, tail: &[u64], st: Stage, bf16: bool) -> Tensor {
    let o = run(&stage_graph(tail, st), &[], 0, &[x]).unwrap().remove(0);
    x_pair_of(o.shape.clone(), o.view().to_f32().unwrap(), bf16).0
}

fn norm_stage(x: Tensor, tail: &[u64], scale: f32, bf16: bool) -> Tensor {
    let r = run_stage(x, tail, Stage::Rms { eps: 1e-6 }, bf16);
    run_stage(r, tail, Stage::Scale(scale), bf16)
}

fn hh_interp(ins: [Tensor; 7], qk_norm: bool, bf16: bool, out_bf16: bool) -> Vec<f32> {
    let [mut q, mut k, v, d, r, sl, po] = ins;
    if qk_norm {
        q = norm_stage(q, &[3, 128], (128.0f32).sqrt().recip(), bf16);
        k = norm_stage(k, &[3, 3, 128], (2.0f32 / 128.0).sqrt(), bf16);
    }
    let g = hh_decode::hh_card_graph(false, false);
    let o = run_kept(&g, &[], &mut Store::default(), 0, &[q, k, v, d, r, sl, po])
        .unwrap()
        .remove(0);
    x_pair_of(o.shape.clone(), o.view().to_f32().unwrap(), out_bf16)
        .0
        .view()
        .to_f32()
        .unwrap()
}

fn run_interp() {
    let (q, k, v, d, r, sl, po) = hh_decode::hh_card_inputs(5, 503);
    let cases = [
        (false, false, false),
        (true, false, false),
        (true, true, false),
        (true, true, true),
    ];
    for (qk_norm, bf16, out_bf16) in cases {
        let (qf, _) = x_pair_of(vec![5, 3, 128], q.clone(), bf16);
        let (kf, _) = x_pair_of(vec![5, 3, 3, 128], k.clone(), bf16);
        let (vf, _) = x_pair_of(vec![5, 6, 3, 64], v.clone(), bf16);
        let ins = [
            qf,
            kf,
            vf,
            Tensor::f32(vec![5, 6], d.clone()),
            Tensor::f32(vec![5, 6, 3], r.clone()),
            Tensor::u32(vec![5], sl.clone()),
            Tensor::u32(vec![5], po.clone()),
        ];
        let want = hh_interp(ins, qk_norm, bf16, out_bf16);
        hh_decode::check_interp(
            (&q, &k, &v, &d, &r, &sl, &po),
            &want,
            qk_norm,
            bf16,
            out_bf16,
        );
    }
}

fn run_card(settings: &Settings) {
    let (q, k, v, d, r, sl, po) = hh_decode::hh_card_inputs(16, 8101);
    for bf16 in [true, false] {
        let g = hh_decode::hh_card_graph(bf16, true);
        let elem = if bf16 { 2 } else { 4 };
        let mut prev_bytes: Option<Vec<u8>> = None;
        for &m in &CARD_ROWS {
            let plan = hh_decode::hh_card_plan(&g, m as u64, bf16);
            let g_bf = plan.inputs[3].form.name() == "bf16";
            let (qf, qt) = x_pair_of(vec![m, 3, 128], q[..m * 3 * 128].to_vec(), bf16);
            let (kf, kt) = x_pair_of(vec![m, 3, 3, 128], k[..m * 9 * 128].to_vec(), bf16);
            let (vf, vt) = x_pair_of(vec![m, 6, 3, 64], v[..m * 18 * 64].to_vec(), bf16);
            let (df, dt) = x_pair_of(vec![m, 6], d[..m * 6].to_vec(), g_bf);
            let (rf, rt) = x_pair_of(vec![m, 6, 3], r[..m * 18].to_vec(), g_bf);
            let slt = Tensor::u32(vec![m], sl[..m].to_vec());
            let pot = Tensor::u32(vec![m], po[..m].to_vec());
            let want = hh_interp(
                [qf, kf, vf, df, rf, slt.clone(), pot.clone()],
                true,
                bf16,
                bf16,
            );
            let ins = [qt, kt, vt, dt, rt, slt, pot];
            let views: Vec<_> = ins.iter().map(Tensor::view).collect();
            let step_idx = plan
                .steps
                .iter()
                .position(|s| s.rule == "intel_delta_hh_decode")
                .unwrap();
            let mut dev = open(plan, settings).unwrap();
            let out = dev.run(&views).unwrap().remove(0);
            let got = out.view().to_f32().unwrap();
            if bf16 {
                check_bf16_ulps(&got, &want, 2, &format!("hh_card_m{m}"));
            } else {
                assert!(max_abs_diff(&got, &want) <= 1e-4, "hh card f32 m={m}");
            }
            if let Some(prev) = &prev_bytes {
                assert_eq!(
                    &out.bytes()[..prev.len()],
                    prev.as_slice(),
                    "hh card prefix drift bf={bf16} m={m}"
                );
            }
            prev_bytes = Some(out.bytes().to_vec());
            let st_bytes = m.min(4) * 6 * 128 * 64 * 4 * 2;
            let io_bytes = m * (3 * 128 + 9 * 128 + 18 * 64 + 6 * 64) * elem;
            let tag = format!("hh_decode bf={} m={m}", u8::from(bf16));
            dev.repeat(step_idx, 5).unwrap();
            let secs = dev.repeat(step_idx, 50).unwrap();
            report_card(&tag, st_bytes + io_bytes, secs);
        }
    }
}

#[test]
fn hh_gates() {
    hh_decode::hh_lower_gate();
    hh_decode::hh_invar_gate();
    hh_decode::cases_readable();
    hh_decode::hh_ocloc_gate();
}

#[test]
fn hh_kill_probe() {
    hh_decode::hh_kill_probe();
}

#[test]
fn hh_parity() {
    hh_decode::hh_parity_gate();
    hh_decode::hh_row_inv();
    run_interp();
}

#[test]
fn matches_on_card() {
    if testing::intel_requested() {
        testing::require_gpu();
        run_card(&intel_settings());
    } else {
        println!("skipped without a card");
    }
}
