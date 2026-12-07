//! Card-0 parity: `conv_span` on real hardware vs the exact CPU reference.
//!
//! Mirrors the gate's r32 `ctl` shape: one sequence, contiguous positions,
//! taps 4, dilation 3, widths 2048/6144/10240, rows 16/32/64, bf16 and f32
//! weight forms. Skips silently when no Intel device is present.

#[allow(dead_code)]
mod common;

use common::{conv_graph, dev, noise, run_of, run_step_w};
use std::sync::atomic::{AtomicUsize, Ordering};
use tessera_attention as _;
use tessera_lower::Backend;
use tessera_graph::DimName::{Rows, Seqs};
use tessera_graph::Graph;
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{COMMIT, Device, PEEK, Pins, Settings, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};

/// Parity failures, counted so the log shows every case, not just the first.
static FAILS: AtomicUsize = AtomicUsize::new(0);

const TAPS: u64 = 4;
const DILATION: u32 = 3;

fn intel_settings() -> Option<Settings> {
    runs().into_iter().find(|s| s.gpu() == Some(Backend::Intel))
}

fn lower_at(g: &Graph, rows: usize, dev: &Device) -> tessera_lower::Plan {
    lower_at_pk(g, rows, dev, false)
}

fn lower_at_pk(g: &Graph, rows: usize, dev: &Device, peek: bool) -> tessera_lower::Plan {
    let mut sizes = vec![(Seqs, 1u64), (Rows, rows as u64)];
    if peek {
        sizes.push((PEEK, 1));
    }
    lower(g, 0, &sizes, dev).unwrap()
}

/// One rows x width case against the interpreter.
fn check(g: &Graph, dev: &Device, st: &Settings, rows: usize, width: usize, peek: bool, tag: &str) {
    let mut draws = Noise(7);
    let at: Vec<(u32, u32)> = run_of(0, 0, rows as u32);
    let n = at.len();
    let weight = noise(vec![width, TAPS as usize], &mut draws);
    let inputs = vec![
        noise(vec![n, width], &mut draws),
        Tensor::u32(vec![n], at.iter().map(|r| r.0).collect()),
        Tensor::u32(vec![n], at.iter().map(|r| r.1).collect()),
    ];
    let mut store = Store::default();
    let want = run_kept(g, &[weight.clone()], &mut store, 0, &inputs).unwrap();
    let plan = lower_at_pk(g, rows, dev, peek);
    let name = plan.steps[0].kernel.name().to_string();
    // Open, load, bind COMMIT (the serve path), then run: the commit twin
    // launches read COMMIT, so it must be bound before any launch.
    let table = plan.table;
    let mut r = open(plan, st).unwrap();
    r.load(0, weight.view()).unwrap();
    if let Some(table) = table {
        let pages: Vec<u8> = (0..table.len as u32)
            .rev()
            .flat_map(u32::to_le_bytes)
            .collect();
        r.held_mut().upload(table, &pages).unwrap();
    }
    if peek {
        r.bind(COMMIT, rows as u32);
    }
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let _first = r.run(&views).unwrap().remove(0);
    // Second identical submit replays the captured command graph: this is
    // the serve path. Compare the REPLAYED output, not the first launch.
    let got = r.run(&views).unwrap().remove(0);
    let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
    let ref_max = want[0]
        .floats()
        .unwrap()
        .iter()
        .fold(0.0f32, |a, v| a.max(v.abs()));
    let rel = off / ref_max.max(1e-9);
    if rel > 2e-2 {
        FAILS.fetch_add(1, Ordering::Relaxed);
        println!("FAIL {tag}: kernel={name} off={off:.6} ref_max={ref_max:.4} rel={rel:.4}");
    } else {
        println!("ok   {tag}: kernel={name} off={off:.6} rel={rel:.2e}");
    }
}

#[test]
fn conv_span_r32_parity() {
    let Some(st) = intel_settings() else {
        eprintln!("no Intel device; skipping conv_span_r32_parity");
        return;
    };
    let base = dev("intel", "bmg", 0, 0.0).favoring("conv_span");
    let f32_dev = base.clone().pinned(Pins::default());
    let bf16_dev = base.clone().pinned(Pins::all(BF16_FORM));
    // (width, dilation): the gate ctl CONVDBG truth (2026-12-06) is that the
    // ten span sites are width=2048 taps=4 DILATION=1; the dilation=3 family
    // keeps the close_span hist=taps*dilation path covered.
    for (width, dilation) in [(2048u64, 1u32), (2048, 3), (6144, 1), (10240, 3)] {
        let g = conv_graph(width, 512, TAPS, dilation, false, 0, true);
        for (rows, want_kernel) in [(16usize, "conv_rows"), (32, "conv_span"), (64, "conv_span")] {
            check(&g, &f32_dev, &st, rows, width as usize, false, &format!("w{width} d{dilation} r{rows} f32"));
            check(&g, &bf16_dev, &st, rows, width as usize, false, &format!("w{width} d{dilation} r{rows} bf16"));
            check(&g, &f32_dev, &st, rows, width as usize, true, &format!("w{width} d{dilation} r{rows} f32 pk"));
            check(&g, &bf16_dev, &st, rows, width as usize, true, &format!("w{width} d{dilation} r{rows} bf16 pk"));
            let plan = lower_at(&g, rows, &base);
            let name = plan.steps[0].kernel.name().to_string();
            assert!(
                name.starts_with(want_kernel),
                "w{width} d{dilation} r{rows}: expected {want_kernel}, got {name}"
            );
        }
    }
    let fails = FAILS.load(Ordering::Relaxed);
    assert_eq!(fails, 0, "{fails} parity failures");
}
