//! Lowering, ocloc, interp BF16, and card tests for `intel_route`.

mod card_help;

use tessera_gpukit::testing;
use tessera_intel_kernels::testutil::audit as au;
use tessera_intel_kernels::testutil::audit_ops as ao;
use tessera_intel_kernels::testutil::route as tu;
use tessera_intel_kernels::testutil::{round_bf16, round_bf16_vec};
use tessera_interp::{Tensor, run};
use tessera_rules as _;

/// Verifies B70 lowering, invariance across rows, and kill switch.
#[test]
fn rt_lowering() {
    tu::lower_gate();
    tu::rows_gate();
    tu::kill_gate();
    ao::rt_cases_readable();
}

/// Child entry re-invoked with `TESSERA_DISABLE_INTEL_KERNELS=1`.
#[test]
fn rt_kill_probe() {
    tu::kill_probe();
}

/// Offline `ocloc -device 0xe223` zero-spill check across variants.
#[test]
fn rt_ocloc() {
    tu::ocloc_gate();
}

/// Host-CPU parity across widths and BF16/F32.
#[test]
fn rt_parity_main() {
    tu::parity_main();
}

/// Host-CPU parity for ties, border logits, and BF16 interp.
#[test]
fn rt_parity_edge() {
    tu::parity_edge();
    tu::parity_invar();
    let (w, k) = (512usize, 10usize);
    // Near-tie border logits: 1.0019 vs 1.0037.
    let mut border = vec![-2.0f32; w];
    for slot in border.iter_mut().take(9) {
        *slot = 3.0;
    }
    border[20] = 1.0019;
    border[250] = 1.0037;
    let zero_b = vec![0.0f32; w];
    let g_sc = ao::rt_graph_f32(0, w as u64, k as u32, false);
    let z_wt = [Tensor::f32(vec![w], zero_b.clone())];
    let (ids_f32, _) = ao::rt_host_eval("rt_border_f32", [1, w, k], [false; 3], &border, &zero_b);
    let (ids_bf, _) = ao::rt_host_eval("rt_border_bf", [1, w, k], [true; 3], &border, &zero_b);
    let ref_f32 = run(&g_sc, &z_wt, 0, &[Tensor::f32(vec![1, w], border.clone())]).unwrap();
    let ref_bf = run(
        &g_sc,
        &z_wt,
        0,
        &[Tensor::f32(vec![1, w], round_bf16_vec(&border))],
    )
    .unwrap();
    assert_eq!(ids_f32[9], 250, "f32 higher id must win");
    assert_eq!(ids_bf[9], 20, "bf16 tie lower id must win");
    assert_eq!(ids_f32[9], ref_f32[1].indices().unwrap()[9] as u32);
    assert_eq!(ids_bf[9], ref_bf[1].indices().unwrap()[9] as u32);
    assert_ne!(
        ids_bf[9], ids_f32[9],
        "bf16 negative control must flip pick"
    );

    // Logit -3.492134 shifts BF16 sigmoid 0.029541 to 0.029785.
    let mut neg_lg = vec![-10.0f32; w];
    for slot in neg_lg.iter_mut().take(9) {
        *slot = -1.0;
    }
    neg_lg[9] = -3.492134;
    let (_, g_f32) = ao::rt_host_eval(
        "rt_neg_f32",
        [1, w, k],
        [false, true, true],
        &neg_lg,
        &zero_b,
    );
    let (_, g_bf) = ao::rt_host_eval("rt_neg_bf", [1, w, k], [true; 3], &neg_lg, &zero_b);
    assert_ne!(
        g_f32[9], g_bf[9],
        "bf16 input rounding must shift -3.492134 gate"
    );
    assert_ne!(
        round_bf16(1.0 / (1.0 + 3.492134f32.exp())),
        round_bf16(1.0 / (1.0 + (-round_bf16(-3.492134)).exp()))
    );

    // Fused launch vs two-step interp over stored scores.
    let bias = au::det_vec(w, 41, 0.3);
    let (gs, gt) = ao::rt_split_graphs(w as u64, k as u32);
    let wts = [Tensor::f32(vec![w], bias.clone())];
    for (tag, bf16) in [("rt_score_bf", true), ("rt_score_f32", false)] {
        for &rows in &[1usize, 2, 3, 5, 8, 16] {
            let lg = au::det_vec(rows * w, 53 + rows as u64, 2.5);
            let lg_in = if bf16 {
                round_bf16_vec(&lg)
            } else {
                lg.clone()
            };
            let sc_raw = run(&gs, &[], 0, &[Tensor::f32(vec![rows, w], lg_in)])
                .unwrap()
                .remove(0);
            let sc_in = if bf16 {
                round_bf16_vec(sc_raw.floats().unwrap())
            } else {
                sc_raw.floats().unwrap().to_vec()
            };
            let want = run(&gt, &wts, 0, &[Tensor::f32(vec![rows, w], sc_in)]).unwrap();
            let run_tag = format!("{tag}_r{rows}");
            let (ids, gates) = ao::rt_host_eval(&run_tag, [rows, w, k], [bf16; 3], &lg, &bias);
            let want_ids: Vec<u32> = want[1]
                .indices()
                .unwrap()
                .into_iter()
                .map(|i| i as u32)
                .collect();
            assert_eq!(ids, want_ids, "{tag} rows={rows} ids");
            let want_g = if bf16 {
                round_bf16_vec(want[0].floats().unwrap())
            } else {
                want[0].floats().unwrap().to_vec()
            };
            let tol = if bf16 { 2e-2 } else { 1e-4 };
            au::check_close(&gates, &want_g, tol, &format!("{tag} rows={rows}"));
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
    let (h, w, k) = (3072usize, 512usize, 10usize);
    let g = ao::rt_graph_f32(h as u64, w as u64, k as u32, true);
    let g_ref = ao::rt_graph_f32(h as u64, w as u64, k as u32, false);
    let rw_v = au::det_vec(w * h, 61, 0.05);
    let mut rb_v = au::det_vec(w, 67, 0.05);
    for (slot, slot_i) in rb_v.iter_mut().step_by(47).take(k).enumerate() {
        *slot_i += 1.0 + (slot as f32) * 0.35;
    }
    let wts = [
        Tensor::f32(vec![w, h], rw_v.clone()),
        Tensor::f32(vec![w], rb_v.clone()),
    ];
    let wts_ref = [
        Tensor::f32(vec![w, h], round_bf16_vec(&rw_v)),
        Tensor::f32(vec![w], round_bf16_vec(&rb_v)),
    ];
    let x16 = au::det_vec(16 * h, 71, 0.25);
    let mut row0_ids: Option<Vec<usize>> = None;
    let mut row0_gt: Option<Vec<f32>> = None;
    for rows in [1usize, 2, 3, 4, 5, 8, 16] {
        let x_sl = &x16[..rows * h];
        let ins = [card_help::bf16_tensor(vec![rows, h], x_sl)];
        let ref_ins = [Tensor::f32(vec![rows, h], round_bf16_vec(x_sl))];
        let want = run(&g_ref, &wts_ref, 0, &ref_ins).unwrap();
        let want_ids = want[1].indices().unwrap();
        let want_gt = round_bf16_vec(want[0].floats().unwrap());
        let bytes = rows * w * 2 + w * 2 + rows * k * 6;
        let tag = format!("route+matmul rows={rows}");
        let p = au::card_plan(&g, rows as u64, true, true, None);
        let p_off = au::card_plan(&g, rows as u64, true, true, Some("intel_route:on=0"));
        let got = card_help::run_card(p, "intel_route", &wts, &ins, bytes, &tag);
        let base = card_help::run_card(p_off, "", &wts, &ins, 0, "");
        let gt = got[0].clone().into_f32().unwrap();
        let ids = got[1].indices().unwrap();
        let b_gt = base[0].clone().into_f32().unwrap();
        let b_ids = base[1].indices().unwrap();
        assert_eq!(ids, b_ids, "{tag}: ids != intel_route:on=0");
        assert_eq!(ids, want_ids, "{tag}: ids != interp");
        au::check_bf16_ulps(&gt, &b_gt, 2, &format!("{tag} base"));
        au::check_close(&gt, &want_gt, 3e-2, &format!("{tag} ref"));
        if let Some(ref r0i) = row0_ids {
            assert_eq!(&ids[..k], r0i.as_slice(), "row0 ids changed at rows={rows}");
            assert_eq!(
                &gt[..k],
                row0_gt.as_ref().unwrap().as_slice(),
                "row0 gates not bit-exact at rows={rows}"
            );
        } else {
            row0_ids = Some(ids[..k].to_vec());
            row0_gt = Some(gt[..k].to_vec());
        }
    }
}
