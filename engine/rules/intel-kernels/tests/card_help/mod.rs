//! Shared Intel card runner for `matches_on_card` tests.

use tessera_graph::DType;
use tessera_intel_kernels::testutil::{f2bf, intel_settings};
use tessera_interp::Tensor;
use tessera_lower::Plan;
use tessera_run_device::open;

/// Packs `vals` into a `DType::Bf16` tensor using RNE rounding.
pub fn bf16_tensor(shape: Vec<usize>, vals: &[f32]) -> Tensor {
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        bytes.extend_from_slice(&f2bf(v).to_le_bytes());
    }
    Tensor::from_bytes(shape, DType::Bf16, &bytes)
}

/// Runs `plan` on GPU and times `rule` via events.
pub fn run_card(
    plan: Plan,
    rule: &str,
    weights: &[Tensor],
    inputs: &[Tensor],
    bytes: usize,
    tag: &str,
) -> Vec<Tensor> {
    let step_idx = plan.steps.iter().position(|s| s.rule == rule);
    let mut r = open(plan, &intel_settings()).expect("open Intel card");
    for (i, w) in weights.iter().enumerate() {
        r.load(i as u32, w.view()).expect("load weight");
    }
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let out = r.run(&views).expect("run on Intel card");
    if bytes > 0 {
        let idx = step_idx.unwrap_or_else(|| panic!("{tag}: missing rule {rule}"));
        let _ = r.repeat(idx, 5).expect("warmup GPU step");
        let sec = r.repeat(idx, 50).expect("time GPU step");
        let us = sec * 1e6;
        let ms = sec * 1e3;
        let gbps = (bytes as f64) / (sec * 1e9);
        println!("{tag}: {us:.1} us ({ms:.3} ms), {gbps:.1} GB/s PASS");
    }
    out
}
