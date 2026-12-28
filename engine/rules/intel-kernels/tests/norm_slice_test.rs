//! Gates, interp parity, and card tests for `intel_norm_slice`.

mod card_help;

use tessera_gpukit::testing;
use tessera_intel_kernels::testutil::audit as au;
use tessera_intel_kernels::testutil::audit_ops as ao;
use tessera_intel_kernels::testutil::norm_slice::{
    kill_gate, kill_probe, lowering_gate, ns_eval, ns_readable, ocloc_gate, parity_invar,
    parity_main,
};
use tessera_intel_kernels::testutil::round_bf16_vec;
use tessera_interp::{Tensor, run};
use tessera_rules as _;

#[test]
fn ns_gates() {
    lowering_gate();
    kill_gate();
    ocloc_gate();
    ao::ns_invar_audit();
    ao::ns_cases_readable();
    ns_readable();
}

#[test]
fn ns_kill_probe() {
    kill_probe();
}

#[test]
fn ns_parity() {
    parity_main();
    parity_invar();
    // Staged BF16 tessera_interp <=1 ULP parity and negative controls.
    for &(w, ol, starts) in &[
        (768usize, 192usize, [0usize, 192, 384, 576]),
        (3072, 768, [0, 768, 1536, 2304]),
    ] {
        let gain = au::det_vec(w, 107 + w as u64, 1.0);
        let gain_bf = round_bf16_vec(&gain);
        for bf16 in [false, true] {
            for start in starts {
                let g = ao::ns_graph_f32(w as u64, start as u64, ol as u64, false, false);
                let x = au::det_vec(5 * w, 113 + start as u64, 2.0);
                let x_in = if bf16 { round_bf16_vec(&x) } else { x.clone() };
                let g_in = if bf16 { gain_bf.clone() } else { gain.clone() };
                let wts = [Tensor::f32(vec![w], g_in)];
                let want = run(&g, &wts, 0, &[Tensor::f32(vec![5, w], x_in)]).unwrap();
                let want_v = if bf16 {
                    round_bf16_vec(want[0].floats().unwrap())
                } else {
                    want[0].floats().unwrap().to_vec()
                };
                let tag = format!("ns_{w}_{}_{start}", u8::from(bf16));
                let got = ns_eval(&tag, [5, w, start, ol], bf16, &x, &gain);
                if bf16 {
                    au::check_bf16_ulps(&got, &want_v, 1, &tag);
                } else {
                    au::check_close(&got, &want_v, 1e-4, &tag);
                }
                if bf16 && start == starts[1] {
                    // Negative control: F32 kernel disagrees with BF16-rounded ref.
                    let neg = ns_eval(&format!("{tag}_neg"), [5, w, start, ol], false, &x, &gain);
                    assert!(
                        neg.iter().zip(&want_v).any(|(&a, &b)| (a - b).abs() > 1e-3),
                        "{tag}: unrounded control matched BF16 storage"
                    );
                }
            }
        }
    }
}

#[test]
fn matches_on_card() {
    if !testing::intel_requested() {
        println!("skipped without a card");
        return;
    }
    testing::require_gpu();
    for &(w, ol, starts) in &[
        (768usize, 192usize, [0usize, 192, 384, 576]),
        (3072, 768, [0, 768, 1536, 2304]),
    ] {
        let gain = au::det_vec(w, 127 + w as u64, 1.0);
        let wts = [Tensor::f32(vec![w], gain)];
        for start in starts {
            let g = ao::ns_graph_f32(w as u64, start as u64, ol as u64, false, true);
            let g_ref = ao::ns_graph_f32(w as u64, start as u64, ol as u64, false, false);
            let x_full = au::det_vec(512 * w, 131 + start as u64, 2.0);
            let mut prev_bytes: Option<Vec<u8>> = None;
            for rows in [1usize, 3, 16, 512] {
                let x = &x_full[..rows * w];
                let x_ref = round_bf16_vec(x);
                let ins = [card_help::bf16_tensor(vec![rows, w], x)];
                let want = run(&g_ref, &wts, 0, &[Tensor::f32(vec![rows, w], x_ref)]).unwrap();
                let want_v = round_bf16_vec(want[0].floats().unwrap());
                let bytes = rows * (w + ol) * 2 + ol * 4;
                let tag = format!("norm_slice {w}->{ol}@{start} rows={rows}");
                let p = au::card_plan(&g, rows as u64, true, false, None);
                let p_off =
                    au::card_plan(&g, rows as u64, true, false, Some("intel_norm_slice:on=0"));
                let got = card_help::run_card(p, "intel_norm_slice", &wts, &ins, bytes, &tag);
                let base = card_help::run_card(p_off, "", &wts, &ins, 0, "");
                if let Some(prev) = &prev_bytes {
                    assert_eq!(
                        &got[0].bytes()[..prev.len()],
                        prev.as_slice(),
                        "{tag}: prefix drift"
                    );
                }
                prev_bytes = Some(got[0].bytes().to_vec());
                let gv = got[0].clone().into_f32().unwrap();
                let bv = base[0].clone().into_f32().unwrap();
                au::check_bf16_ulps(&gv, &want_v, 2, &format!("{tag} ref"));
                au::check_bf16_ulps(&gv, &bv, 2, &format!("{tag} base"));
            }
        }
    }
}
