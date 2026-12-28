//! Lowering, ocloc, parity, and card tests for GDP gates.

use tessera_gpukit::testing;
use tessera_intel_delta::testutil::{CARD_ROWS, gdp_gates as tu, intel_settings, report_card};
use tessera_interp::{Tensor, run};
use tessera_lower::Settings;
use tessera_rules as _;
use tessera_run_device::open;
use tessera_testkit::{max_abs_diff, x_pair_of};

fn run_interp() {
    let (g, x, ws) = tu::gdp_interp_case();
    let weights = [
        Tensor::f32(vec![18, 64], ws[0].clone()),
        Tensor::f32(vec![6, 64], ws[1].clone()),
        Tensor::f32(vec![6], ws[2].clone()),
        Tensor::f32(vec![6], ws[3].clone()),
    ];
    let xt = Tensor::f32(vec![2, 64], x.clone());
    let outs = run(&g, &weights, 0, &[xt]).unwrap();
    let wd = outs[0].view().to_f32().unwrap();
    let wb = outs[1].view().to_f32().unwrap();
    tu::check_interp(&x, &ws, &wd, &wb);
}

fn run_card(settings: &Settings) {
    let (x, ws) = tu::gdp_card_data(16);
    let g_ref = tu::gdp_card_graph(false);
    let w_ref = [
        x_pair_of(vec![18, 3072], ws[0].clone(), true).0,
        x_pair_of(vec![6, 3072], ws[1].clone(), true).0,
        x_pair_of(vec![6], ws[2].clone(), true).0,
        x_pair_of(vec![6], ws[3].clone(), true).0,
    ];
    for bf16 in [true, false] {
        let elem = if bf16 { 2 } else { 4 };
        let mut r0_d: Option<Vec<u8>> = None;
        let mut r0_b: Option<Vec<u8>> = None;
        for &m in &CARD_ROWS {
            let (xf, xt) = x_pair_of(vec![m, 3072], x[..m * 3072].to_vec(), bf16);
            let want = run(&g_ref, &w_ref, 0, &[xf]).unwrap();
            let plan = tu::gdp_card_plan(m as u64, bf16);
            let step_idx = plan
                .steps
                .iter()
                .position(|s| s.rule == "intel_gdp_decay_beta")
                .unwrap();
            let mut dev = open(plan, settings).unwrap();
            for (i, w) in w_ref.iter().enumerate() {
                dev.load(i as u32, w.view()).unwrap();
            }
            let views = [xt.view()];
            let outs = dev.run(&views).unwrap();
            let tol = if bf16 { 2e-2 } else { 1e-4 };
            let gd = outs[0].view().to_f32().unwrap();
            let gb = outs[1].view().to_f32().unwrap();
            let wd = want[0].view().to_f32().unwrap();
            let wb = want[1].view().to_f32().unwrap();
            assert!(max_abs_diff(&gd, &wd) <= tol, "gdp decay bf={bf16} m={m}");
            assert!(max_abs_diff(&gb, &wb) <= tol, "gdp beta bf={bf16} m={m}");
            let bd = outs[0].bytes()[..outs[0].bytes().len() / m].to_vec();
            let bb = outs[1].bytes()[..outs[1].bytes().len() / m].to_vec();
            match (&r0_d, &r0_b) {
                (None, None) => (r0_d, r0_b) = (Some(bd), Some(bb)),
                (Some(pd), Some(pb)) => {
                    assert_eq!(&bd, pd, "gdp decay row0 drift bf={bf16} m={m}");
                    assert_eq!(&bb, pb, "gdp beta row0 drift bf={bf16} m={m}");
                }
                _ => unreachable!(),
            }
            let bytes = (24 * 3072 * 2) + m * 3072 * elem + m * 24 * elem;
            let tag = format!("gdp_gates bf={} m={m}", u8::from(bf16));
            dev.repeat(step_idx, 5).unwrap();
            let secs = dev.repeat(step_idx, 50).unwrap();
            report_card(&tag, bytes, secs);
        }
    }
}

/// Verifies B70 lowering, invariance, and kill switch.
#[test]
fn gdp_lowering() {
    tu::lower_gate();
    tu::invar_gate();
    tu::cases_readable();
    tu::kill_gate();
}

/// Child entry re-invoked with `TESSERA_DISABLE_INTEL_GDP_FUSE=1`.
#[test]
fn gdp_kill_probe() {
    tu::kill_probe();
}

/// Offline `ocloc -device 0xe223` zero-spill check on both entries.
#[test]
fn gdp_ocloc() {
    tu::ocloc_gate();
}

/// Host-CPU parity across TP1/TP4, extreme logits, and interpreter.
#[test]
fn gdp_parity_main() {
    tu::parity_main();
    run_interp();
}

/// Bit-exact row invariance across m=1,2,4,5,8,16 and negatives.
#[test]
fn gdp_parity_invar() {
    tu::parity_invar();
}

/// On-card parity, row invariance, and launch timing check.
#[test]
fn matches_on_card() {
    if testing::intel_requested() {
        testing::require_gpu();
        run_card(&intel_settings());
    } else {
        println!("skipped without a card");
    }
}
