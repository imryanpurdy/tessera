//! The one-thread router against the one that shares a row.

mod card_help;

use tessera_gpukit::testing;
use tessera_intel_kernels::testutil::audit as au;
use tessera_intel_kernels::testutil::route_row as rr;
use tessera_interp::Tensor;
use tessera_rules as _;

/// Every bit agrees at 1 to 512 rows.
#[test]
fn bits_hold() {
    rr::bits_hold();
}

/// Planted faults are found.
#[test]
fn faults_show() {
    rr::faults_show();
}

#[test]
fn texts_compile() {
    rr::texts_compile();
}

/// Old against new on the card: bits, then time.
#[test]
fn route_row_on_card() {
    if !testing::intel_requested() {
        println!("skipped without a card");
        return;
    }
    testing::require_gpu();
    let g = rr::lone_router();
    let wts = [Tensor::f32(vec![512], au::det_vec(512, 67, 0.3))];
    for rows in [1usize, 2, 3, 4, 5, 8, 16, 17, 64] {
        let mut logits = au::det_vec(rows * 512, 71 + rows as u64, 4.0);
        // Every third row holds many equal scores.
        for row in logits.chunks_mut(512).step_by(3) {
            row.iter_mut().for_each(|v| *v = v.trunc());
        }
        let ins = [card_help::bf16_tensor(vec![rows, 512], &logits)];
        let run = |old: bool| {
            let tag = format!("route {} rows={rows}", if old { "old" } else { "new" });
            let plan = rr::lone_plan(&g, rows as u64, old);
            card_help::run_card(plan, "intel_route", &wts, &ins, rows * 1024 + 2048, &tag)
        };
        let (old, new) = (run(true), run(false));
        assert_eq!(new[1].indices(), old[1].indices(), "experts at {rows} rows");
        let bits = |t: &Tensor| -> Vec<u32> {
            let t = t.clone().into_f32().expect("gates");
            t.iter().map(|v| v.to_bits()).collect()
        };
        assert_eq!(bits(&new[0]), bits(&old[0]), "gates at {rows} rows");
    }
}
