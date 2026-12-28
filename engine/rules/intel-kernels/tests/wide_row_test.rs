//! The write-and-norm program: bits, faults, plans and the card.

mod card_help;

use tessera_gpukit::testing;
use tessera_intel_kernels::testutil::audit::det_vec;
use tessera_intel_kernels::testutil::wide_row as wn;
use tessera_interp::Tensor;
use tessera_rules as _;

/// Every bit agrees at 1 to 512 rows.
#[test]
fn bits_hold() {
    wn::bits_hold();
}

/// Planted faults are found.
#[test]
fn faults_show() {
    wn::faults_show();
}

#[test]
fn plans_take_it() {
    wn::arguments_match();
    wn::others_stay();
}

#[test]
fn texts_compile() {
    wn::texts_compile();
}

/// Fewer rows give the same bits on the card.
#[test]
fn wide_row_on_card() {
    if !testing::intel_requested() {
        println!("skipped without a card");
        return;
    }
    testing::require_gpu();
    let dim = 3072usize;
    let weights = [(3, 11), (3, 13), (3, 17), (dim, 19), (3, 23), (dim, 29)]
        .map(|(len, seed)| Tensor::f32(vec![len], det_vec(len, seed, 1.0)));
    let all = [512usize, 64, 17, 16, 8, 5, 4, 3, 2, 1];
    // The last step before a head drops its streams.
    for (two, emit, bf16, counts) in [
        (true, true, true, &all[..]),
        (false, true, true, &all[..]),
        (false, false, false, &[16, 4, 1][..]),
    ] {
        let g = wn::lone_step(two, emit);
        let weights = if two { &weights[..] } else { &weights[..4] };
        let mut most: Option<Vec<Vec<u32>>> = None;
        for &rows in counts {
            // Fewer rows are the first rows of the most.
            let ins = [
                (vec![rows, 3, dim], det_vec(rows * 3 * dim, 31, 1.5)),
                (vec![rows, dim], det_vec(rows * dim, 37, 1.0)),
            ]
            .map(|(shape, v)| card_help::bf16_tensor(shape, &v));
            let norms = 1 + usize::from(two);
            let tag = format!("residual norms={norms} stored={emit} rows={rows}");
            let plan = wn::lone_plan(&g, rows as u64, bf16);
            let bytes = rows * dim * (8 + 6 * usize::from(emit) + 2 * norms);
            let out = card_help::run_card(plan, wn::RULE, weights, &ins, bytes, &tag);
            let floats = out.into_iter().map(|t| t.into_f32().expect("floats"));
            let bits: Vec<Vec<u32>> = floats
                .map(|v| v.iter().map(|x| x.to_bits()).collect())
                .collect();
            let most = most.get_or_insert_with(|| bits.clone());
            let same = bits.iter().zip(most).all(|(few, all)| all.starts_with(few));
            assert!(same, "{rows} rows, two={two}");
        }
    }
}
