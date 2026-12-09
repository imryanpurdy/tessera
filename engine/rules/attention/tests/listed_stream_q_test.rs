//! Intel Xe2 `.ze_info` checks for `listed_attend`'s streamed query.

#[allow(dead_code)]
mod common;

use tessera_attention as _;
use tessera_codegen::form::INT4_512_FORM;
use tessera_graph::DimName::{Context, Rows, Segments, Seqs};
use tessera_lower::Pins;
use tessera_lower::form::{BF16_FORM, FP8_FORM, Load as Stored};
use tessera_run_device::testing::ze_info;
use tessera_testkit::Noise;
use tessera_trace::Mask;

#[test]
fn listed_stream_bmg() {
    let sizes = [(Seqs, 1), (Rows, 1), (Context, 64), (Segments, 1)];
    for (tag, width, form, sq, bytes) in [
        ("w512_int4", 512, INT4_512_FORM as &dyn Stored, true, 16448),
        ("w512_fp8", 512, FP8_FORM, true, 16448),
        ("w512_bf16", 512, BF16_FORM, true, 16448),
        ("w256_bf16", 256, BF16_FORM, false, 8256),
    ] {
        let g = common::ragged_kept([1, 1, 256], Mask::Causal, [16, 1, width], false);
        let pins = Pins::default().activations(BF16_FORM).kept(form);
        let dev = ze_info::intel("0xe223")
            .favoring("listed_fused")
            .pinned(pins);
        let (entry, cl) = ze_info::opencl_on(dev, &g, &sizes, "listed_attend", "paged", "");
        assert_eq!(entry.ends_with("_sq"), sq, "{tag}: {entry}");
        assert!(cl.contains("float qr[") != sq, "{tag}: {entry} query row");
        ze_info::gate(tag, "0xe223", &cl, &entry, 128, bytes);
    }
}

#[test]
fn listed_stream_exact() {
    let g = common::ragged_kept([1, 1, 256], Mask::Causal, [16, 1, 512], false);
    let runs = [(0u32, 0u32, 6u32), (0, 6, 1)];
    let (inputs, mut sizes) =
        common::kept_feeds(&runs, &[&[16, 512], &[1, 512], &[1, 512]], &mut Noise(17));
    sizes.push((Segments, runs.len() as u64));
    let pins = Pins::default().activations(BF16_FORM).kept(BF16_FORM);
    let knobs = [
        ("listed_fused:stream_q=0", false),
        ("listed_fused:stream_q=1", true),
    ];
    ze_info::agree_bits(
        &g,
        &sizes,
        "listed_fused",
        "listed_attend",
        "paged",
        knobs,
        pins,
        &inputs,
    );
}
