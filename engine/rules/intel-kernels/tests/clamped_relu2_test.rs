//! Gates, interp parity, and card tests for `intel_clamped_relu2`.

mod card_help;

use tessera_gpukit::testing;
use tessera_intel_kernels::testutil::audit as au;
use tessera_intel_kernels::testutil::audit_ops as ao;
use tessera_intel_kernels::testutil::clamped_relu2;
use tessera_intel_kernels::testutil::round_bf16_vec;
use tessera_interp::{Tensor, run};
use tessera_rules as _;

#[test]
fn cr2_lowering_and_ze() {
    clamped_relu2::cr2_lowering_gate();
    clamped_relu2::cr2_ze_gate();
    ao::cr2_invar_audit();
    ao::cr2_cases_readable();
}

#[test]
fn cr2_kill_probe() {
    clamped_relu2::cr2_kill_probe();
}

#[test]
fn cr2_host_parity() {
    clamped_relu2::cr2_host_parity();
    let cols = 131usize;
    let g = ao::cr2_graph_f32(cols as u64, 16.0, false, false);
    for bf16 in [false, true] {
        let mut inp = au::det_vec(5 * cols, 83, 40.0);
        inp[0] = 1000.0;
        inp[1] = -1000.0;
        inp[2] = 0.0;
        let x_in = if bf16 {
            round_bf16_vec(&inp)
        } else {
            inp.clone()
        };
        let want = run(&g, &[], 0, &[Tensor::f32(vec![5, cols], x_in)]).unwrap();
        let want_v = if bf16 {
            round_bf16_vec(want[0].floats().unwrap())
        } else {
            want[0].floats().unwrap().to_vec()
        };
        let got = ao::cr2_host_eval(
            if bf16 { "cr2_bf" } else { "cr2_f32" },
            16.0,
            bf16,
            bf16,
            &inp,
        );
        let tol = if bf16 { 2e-1 } else { 2e-4 };
        au::check_close(&got, &want_v, tol, &format!("cr2 bf16={bf16}"));
    }
}

#[test]
fn matches_on_card() {
    if !testing::intel_requested() {
        println!("skipped without a card");
        return;
    }
    testing::require_gpu();
    let cols = 1024usize;
    let g_ref = ao::cr2_graph_f32(cols as u64, 16.0, false, false);
    for bf16 in [false, true] {
        let g = ao::cr2_graph_f32(cols as u64, 16.0, false, bf16);
        let eb = if bf16 { 2 } else { 4 };
        for rows in [1usize, 16, 512] {
            let x = au::det_vec(rows * cols, 97 + rows as u64, 24.0);
            let x_ref = if bf16 { round_bf16_vec(&x) } else { x.clone() };
            let ins = if bf16 {
                [card_help::bf16_tensor(vec![rows, cols], &x)]
            } else {
                [Tensor::f32(vec![rows, cols], x)]
            };
            let want = run(&g_ref, &[], 0, &[Tensor::f32(vec![rows, cols], x_ref)]).unwrap();
            let want_v = if bf16 {
                round_bf16_vec(want[0].floats().unwrap())
            } else {
                want[0].floats().unwrap().to_vec()
            };
            let tag = format!("clamped_relu2 bf16={bf16} rows={rows}");
            let p = au::card_plan(&g, rows as u64, bf16, false, None);
            let p_off = au::card_plan(
                &g,
                rows as u64,
                bf16,
                false,
                Some("intel_clamped_relu2:on=0"),
            );
            let got = card_help::run_card(
                p,
                "intel_clamped_relu2",
                &[],
                &ins,
                rows * cols * eb * 2,
                &tag,
            );
            let base = card_help::run_card(p_off, "", &[], &ins, 0, "");
            let gv = got[0].clone().into_f32().unwrap();
            let bv = base[0].clone().into_f32().unwrap();
            if bf16 {
                au::check_bf16_ulps(&gv, &want_v, 1, &format!("{tag} ref"));
                au::check_bf16_ulps(&gv, &bv, 1, &format!("{tag} base"));
            } else {
                au::check_close(&gv, &want_v, 5e-4, &format!("{tag} ref"));
                au::check_close(&gv, &bv, 5e-4, &format!("{tag} base"));
            }
        }
    }
}
