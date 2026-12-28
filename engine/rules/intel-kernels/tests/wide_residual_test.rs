//! Gates, interp BF16 regressions, and card tests for wide_residual.

mod card_help;

use tessera_gpukit::testing;
use tessera_intel_kernels::testutil::audit as au;
use tessera_intel_kernels::testutil::round_bf16_vec;
use tessera_intel_kernels::testutil::wide_residual::{
    wr_lowering_gate, wr_ocloc_gate, wr_read_parity,
};
use tessera_interp::{Tensor, run};
use tessera_rules as _;

#[test]
fn wide_gates() {
    wr_ocloc_gate();
    wr_lowering_gate();
    au::wr_prompt_audit();
    au::wr_invar_audit();
    au::wr_cases_readable();
}

#[test]
fn wide_host_parity() {
    wr_read_parity();
}

#[test]
fn wide_interp_bf16() {
    // A stream of 0.937 is stored as 0.9375.
    let dim = 1024usize;
    let w_sl = [
        vec![(0.0185f32 / (1.0 - 0.0185f32)).ln(); 3],
        vec![-20.0f32; 3],
        vec![0.0f32, 0.0, -20.0],
        vec![1.0f32; dim],
        vec![0.25f32, -0.25, 0.1],
        au::det_vec(dim, 77, 1.0),
    ]
    .map(|v| round_bf16_vec(&v));
    let (gw, gr) = au::wr_split_graphs(dim as u64);
    let wts = w_sl
        .each_ref()
        .map(|v| Tensor::f32(vec![v.len()], v.clone()));
    let write = |rows: usize, s: &[f32], u: &[f32]| -> Tensor {
        let ins = [
            Tensor::f32(vec![rows, 3, dim], round_bf16_vec(s)),
            Tensor::f32(vec![rows, dim], round_bf16_vec(u)),
        ];
        run(&gw, &wts[..2], 0, &ins).unwrap().remove(0)
    };
    let read = |streams: Tensor| -> Vec<Vec<f32>> {
        let norms = run(&gr, &wts[2..], 0, &[streams]).unwrap();
        let norms = norms.iter().map(|t| round_bf16_vec(t.floats().unwrap()));
        norms.collect()
    };

    // Streams that cancel show whether readouts see stored values.
    let mut s_c = vec![0.0f32; 3 * dim];
    s_c[..dim].fill(1.0);
    s_c[dim..2 * dim].fill(-1.085_937_5);
    let u_c = vec![1.0f32; dim];
    let raw = write(1, &s_c, &u_c);
    let so_bf = round_bf16_vec(raw.floats().unwrap());
    assert!((so_bf[0] - 0.9375).abs() < 1e-6, "stored as {}", so_bf[0]);
    let stored = read(Tensor::f32(vec![1, 3, dim], so_bf));
    let bug_err = au::max_diff(&read(raw)[0], &stored[0]);
    assert!(
        bug_err > 1e-2,
        "unrounded negative control must fail, got {bug_err}"
    );

    // Odd and even rows against BF16-storage interp.
    let mut cases = vec![("wr_cancel".to_string(), 1usize, s_c, u_c)];
    cases.extend([1usize, 2, 3, 5, 8].map(|rows| {
        let s_in = au::det_vec(rows * 3 * dim, 10 + rows as u64, 2.0);
        let upd = au::det_vec(rows * dim, 90 + rows as u64, 1.5);
        (format!("wr_r{rows}"), rows, s_in, upd)
    }));
    for (tag, rows, s_in, upd) in cases {
        let so_bf = round_bf16_vec(write(rows, &s_in, &upd).floats().unwrap());
        let want = read(Tensor::f32(vec![rows, 3, dim], so_bf.clone()));
        let slices = w_sl.each_ref().map(|v| &v[..]);
        let [oa, ob, so] = au::wr_host_eval(&tag, [rows, dim], &s_in, &upd, slices);
        au::check_close(&oa, &want[0], 2e-2, &format!("{tag} oa"));
        au::check_close(&ob, &want[1], 2e-2, &format!("{tag} ob"));
        au::check_close(&so, &so_bf, 2e-2, &format!("{tag} so"));
    }
}

/// Checks two BF16 steps where values lie over `near` apart.
fn check_near(got: &[f32], want: &[f32], near: f32, tag: &str) {
    let pairs = got.iter().zip(want);
    let far = pairs.map(|(&g, &w)| if (g - w).abs() <= near { w } else { g });
    au::check_bf16_ulps(&far.collect::<Vec<_>>(), want, 2, tag);
}

#[test]
fn matches_on_card() {
    if !testing::intel_requested() {
        println!("skipped without a card");
        return;
    }
    testing::require_gpu();
    let dim = 3072usize;
    let g = au::wr_graph(dim as u64, true, true, false);
    let (gw, gr) = au::wr_split_graphs(dim as u64);
    let wts = [
        Tensor::f32(vec![3], au::det_vec(3, 11, 1.0)),
        Tensor::f32(vec![3], au::det_vec(3, 13, 1.0)),
        Tensor::f32(vec![3], au::det_vec(3, 17, 1.0)),
        Tensor::f32(vec![dim], au::det_vec(dim, 19, 1.0)),
        Tensor::f32(vec![3], au::det_vec(3, 23, 1.0)),
        Tensor::f32(vec![dim], au::det_vec(dim, 29, 1.0)),
    ];
    // The plan keeps its weights in BF16.
    let kept = wts
        .each_ref()
        .map(|t| Tensor::f32(t.shape.clone(), round_bf16_vec(t.floats().unwrap())));
    for rows in [1usize, 16, 512] {
        let s_v = au::det_vec(rows * 3 * dim, 31 + rows as u64, 1.5);
        let u_v = au::det_vec(rows * dim, 37 + rows as u64, 1.0);
        let ins = [
            card_help::bf16_tensor(vec![rows, 3, dim], &s_v),
            card_help::bf16_tensor(vec![rows, dim], &u_v),
        ];
        let so_raw = run(
            &gw,
            &kept[..2],
            0,
            &[
                Tensor::f32(vec![rows, 3, dim], round_bf16_vec(&s_v)),
                Tensor::f32(vec![rows, dim], round_bf16_vec(&u_v)),
            ],
        )
        .unwrap()
        .remove(0);
        let so_bf = round_bf16_vec(so_raw.floats().unwrap());
        let rd = run(
            &gr,
            &kept[2..],
            0,
            &[Tensor::f32(vec![rows, 3, dim], so_bf.clone())],
        )
        .unwrap();
        let refs = [
            round_bf16_vec(rd[0].floats().unwrap()),
            round_bf16_vec(rd[1].floats().unwrap()),
            so_bf,
        ];
        let bytes = rows * (3 * dim * 4 + dim * 6);
        let tag = format!("wide_residual WrNorm2 rows={rows}");
        let p = au::card_plan(&g, rows as u64, true, true, None);
        let off = Some("intel_wide_residual:on=0");
        let p_off = au::card_plan(&g, rows as u64, true, true, off);
        let got = card_help::run_card(p, "intel_wide_residual", &wts, &ins, bytes, &tag);
        let base = card_help::run_card(p_off, "", &wts, &ins, 0, "");
        for i in 0..3 {
            let gv = got[i].clone().into_f32().unwrap();
            let bv = base[i].clone().into_f32().unwrap();
            check_near(&gv, &refs[i], 1.0 / 128.0, &format!("{tag} ref[{i}]"));
            check_near(&gv, &bv, 1.0 / 16.0, &format!("{tag} base[{i}]"));
        }
    }
}
