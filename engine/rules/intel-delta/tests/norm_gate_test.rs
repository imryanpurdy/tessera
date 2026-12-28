//! Host parity, lowering, `ocloc`, and card tests for `intel_norm_gate`.

use tessera_gpukit::testing;
use tessera_graph::Bf16;
use tessera_intel_delta::testutil::{
    CARD_ROWS, intel_settings, norm_gate as ng, norm_gate::check_bf16_ulps, report_card,
};
use tessera_interp::run;
use tessera_lower::Settings;
use tessera_rules as _;
use tessera_run_device::open;
use tessera_testkit::{max_abs_diff, x_pair_of};

fn run_interp() {
    let g_ref = ng::ng_card_graph(false);
    let (scan, gate, weight) = ng::ng_card_data(5, 607);
    for bf16 in [false, true] {
        let (sf, _) = x_pair_of(vec![5, 384], scan.clone(), bf16);
        let (gf, _) = x_pair_of(vec![5, 384], gate.clone(), bf16);
        let (wf, _) = x_pair_of(vec![384], weight.clone(), bf16);
        let want = run(&g_ref, &[wf], 0, &[sf, gf]).unwrap()[0]
            .view()
            .to_f32()
            .unwrap();
        ng::check_interp(&scan, &gate, &weight, &want, bf16);
    }
}

fn run_card(settings: &Settings) {
    let g_ref = ng::ng_card_graph(false);
    let (scan, gate, weight) = ng::ng_card_data(64, 8209);
    for bf16 in [true, false] {
        let g = ng::ng_card_graph(bf16);
        let (wf, wt) = x_pair_of(vec![384], weight.clone(), bf16);
        let elem = if bf16 { 2 } else { 4 };
        let mut prev_bytes: Option<Vec<u8>> = None;
        for m in CARD_ROWS.into_iter().chain([64]) {
            let (sf, st) = x_pair_of(vec![m, 384], scan[..m * 384].to_vec(), bf16);
            let (gf, gt) = x_pair_of(vec![m, 384], gate[..m * 384].to_vec(), bf16);
            let want = run(&g_ref, std::slice::from_ref(&wf), 0, &[sf, gf]).unwrap()[0]
                .view()
                .to_f32()
                .unwrap();
            let outs = [false, true].map(|short| {
                let plan = ng::ng_card_plan(&g, m as u64, bf16, short);
                let idx = plan
                    .steps
                    .iter()
                    .position(|s| s.rule == "intel_norm_gate")
                    .unwrap();
                let entry = plan.steps[idx].kernel.entry().to_string();
                let mut dev = open(plan, settings).unwrap();
                dev.load(0, wt.view()).unwrap();
                let out = dev.run(&[st.view(), gt.view()]).unwrap().remove(0);
                dev.repeat(idx, 5).unwrap();
                let secs = (0..5).map(|_| dev.repeat(idx, 200).unwrap());
                let secs = secs.min_by(f64::total_cmp).unwrap();
                report_card(
                    &format!("{entry} bf={} m={m}", u8::from(bf16)),
                    (3 * m * 384 + 384) * elem,
                    secs,
                );
                out
            });
            assert_eq!(outs[0].bytes(), outs[1].bytes(), "forms bf={bf16} m={m}");
            let [out, _] = outs;
            let got = out.view().to_f32().unwrap();
            if bf16 {
                let want_bf: Vec<f32> = want.into_iter().map(|v| Bf16::from(v).to_f32()).collect();
                check_bf16_ulps(&got, &want_bf, 1, &format!("ng_card_m{m}"));
            } else {
                assert!(max_abs_diff(&got, &want) <= 1e-5, "ng card f32 m={m}");
            }
            if let Some(prev) = &prev_bytes {
                assert_eq!(
                    &out.bytes()[..prev.len()],
                    prev.as_slice(),
                    "prefix bf={bf16} m={m}"
                );
            }
            prev_bytes = Some(out.bytes().to_vec());
        }
    }
}

#[test]
fn ng_gates() {
    ng::ng_lowering_gate();
    ng::ng_invar_gate();
    ng::cases_readable();
    ng::ng_ze_gate();
    ng::ng_host_parity();
    ng::ng_v4_bit_exact();
    run_interp();
}

#[test]
fn ng_kill_probe() {
    ng::ng_kill_probe();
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
