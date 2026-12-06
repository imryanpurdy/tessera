//! CPU-side plan checks for the trellis decode rules.

use tessera_lower::{Knobs, Shape};

use crate::decode::{DenseTune, dense_flags, stripe_count, tile_read};
use crate::mix::mix_flags;
use crate::moe_decode::{down_flags, fc1_flags};
use crate::prefill::{
    PTR_MIX_OUT, PTR_OP_MASK, PTR_OUT_BF16, PTR_ROT_OUT, PTR_TILE_EXTRA, PTR_TILE_OUT, PTR_XSLOT1,
    frag_len, max_tiles, max_tiles_bm, pre_bytes, pre_source,
};
use crate::tune::{MixTune, PickedPrefillTune, PrefillTune};
use crate::{
    BLOCK, MAX_ROWS, PREFILL, THREADS, dense_meta_red, dense_meta_stripes, down_meta, fc1_meta,
    parse_book, rows_for,
};

fn dense_meta(k2: u32, book: u32, rows: usize) -> (&'static str, &'static str) {
    dense_meta_stripes(k2, book, rows, 1, 0)
}

#[test]
fn books_parse() {
    assert_eq!(parse_book("trellis_k4_mul1"), Some((8, 1)));
    assert_eq!(parse_book("trellis_k2"), Some((4, 0)));
    assert_eq!(parse_book("trellis_k1p5_pmul1x_f16"), Some((3, 3)));
    // mul1-f16 is unvalidated here, so rules refuse it.
    assert_eq!(parse_book("trellis_k4_mul1_f16"), None);
    assert_eq!(parse_book("f32"), None);
}

#[test]
fn rows_round_up() {
    assert_eq!(rows_for(1), 1);
    assert_eq!(rows_for(3), 4);
    assert_eq!(rows_for(5), 8);
}

#[test]
fn dense_sources_specialize() {
    let (text, entry) = dense_meta(8, 1, 4);
    assert_eq!(entry, "intel_trellis_k8_b1_r4");
    assert!(text.contains("#define TRELLIS_K2 8u"));
    assert!(text.contains("#define TRELLIS_BOOK 1u"));
    assert!(text.contains("#define TRELLIS_ROWS 4u"));
    assert!(text.contains("#define INTEL_TRELLIS_ENTRY intel_trellis_k8_b1_r4"));
    assert!(text.contains("kernel void INTEL_TRELLIS_ENTRY("));
    assert_eq!(dense_meta(8, 1, 4).1, entry);
    assert_ne!(dense_meta(8, 1, 8).1, entry);
}

#[test]
fn flags_pack_bits() {
    assert_eq!(dense_flags(false, false, false), 0);
    assert_eq!(dense_flags(true, false, false), 1);
    assert_eq!(dense_flags(false, true, false), 2);
    assert_eq!(dense_flags(true, true, true), 7);
}

#[test]
fn shapes_tile_blocks() {
    let k = |n: usize| Shape::grid((n / BLOCK, 1), THREADS);
    assert_eq!(k(256), Shape::grid((2, 1), THREADS));
}

#[test]
fn fc1_flags_posts() {
    assert_eq!(fc1_flags(false, false, 0, false, 2), 0);
    assert_eq!(fc1_flags(true, false, 0, false, 2), 1);
    assert_eq!(fc1_flags(false, true, 0, false, 2), 16);
    assert_eq!(fc1_flags(false, false, 3, false, 2), 2);
    assert_eq!(fc1_flags(false, false, 6, false, 2), 32);
    assert_eq!(fc1_flags(false, false, 0, true, 2), 4);
    assert_eq!(fc1_flags(false, false, 0, false, 4), 8);
    assert_eq!(fc1_flags(false, false, 0, false, 7), 64);
    assert_eq!(fc1_flags(true, true, 3, true, 4), 31);
}

#[test]
fn down_flags_forms() {
    assert_eq!(down_flags(false, false, false), 0);
    assert_eq!(down_flags(true, false, false), 1);
    assert_eq!(down_flags(false, true, false), 2);
    assert_eq!(down_flags(false, false, true), 4);
    assert_eq!(down_flags(true, true, true), 7);
}

#[test]
fn moe_sources_specialize() {
    let text = fc1_meta(4, 1, 6, 2);
    assert!(text.contains("#define TRELLIS_GK2 4u"));
    assert!(text.contains("#define TRELLIS_GBOOK 1u"));
    assert!(text.contains("#define TRELLIS_UK2 6u"));
    assert!(text.contains("#define TRELLIS_UBOOK 2u"));
    assert!(text.contains("#define TRELLIS_FC1 1"));
    assert!(!text.contains("#define TRELLIS_DOWN 1"));
    assert_eq!(fc1_meta(4, 1, 6, 2), text);
    assert_ne!(fc1_meta(4, 1, 6, 3), text);
    let down = down_meta(8, 3);
    assert!(down.contains("#define TRELLIS_DK2 8u"));
    assert!(down.contains("#define TRELLIS_DBOOK 3u"));
    assert!(down.contains("#define TRELLIS_DOWN 1"));
    assert!(!down.contains("#define TRELLIS_FC1 1"));
    assert_eq!(down_meta(8, 3), down);
}

#[test]
fn kernels_stay_portable() {
    for text in [fc1_meta(4, 0, 4, 0), down_meta(4, 0), dense_meta(4, 0, 1).0] {
        assert!(!text.contains("__global__"));
        assert!(!text.contains("hip"));
        assert!(!text.contains("__shfl"));
        assert!(text.contains("intel_reqd_sub_group_size(16)"));
    }
    assert!(crate::MOE.contains("kernel void intel_trellis_fc1("));
    assert!(crate::MOE.contains("kernel void intel_trellis_down("));
}

#[test]
fn prefill_sources_specialize() {
    assert_eq!(pre_source(8, 1, true).entry(), "intel_ptr_pre");
    let dense = pre_source(8, 1, true).hash();
    assert_ne!(dense, pre_source(8, 1, false).hash());
    assert_ne!(dense, pre_source(6, 2, true).hash());
    assert_eq!(dense, pre_source(8, 1, true).hash());
}

#[test]
fn prefill_kernel_markers() {
    // WHT128 butterfly keeps the partner-minus-self sign on set lanes.
    assert!(PREFILL.contains("t[i ^ b] + (((i & b) != 0u) ? -t[i] : t[i])"));
    assert!(PREFILL.contains("intel_sub_group_bf16_bf16_matrix_mad_k16"));
    assert!(PREFILL.contains("wht128_simd16"));
    for entry in [
        "INTEL_TRELLIS_PTR_PRE",
        "INTEL_TRELLIS_PTR_PREP",
        "INTEL_TRELLIS_DTR_PREP",
        "INTEL_TRELLIS_PTR_GROUP",
        "INTEL_TRELLIS_PTR_MIX",
    ] {
        assert!(PREFILL.contains(&format!("kernel void {entry}(")));
        assert!(PREFILL.contains(&format!("#define {entry} ")));
    }
    assert!(!PREFILL.contains("__shfl"));
}

#[test]
fn prefill_slm_rotated_epilogue() {
    // RCA Part 2: out_s owns words 0..8192.
    assert!(PREFILL.contains("#define XROT_OFF 8192u"));
    assert!(PREFILL.contains("#define SLM_WORDS 12416u"));
    assert!(PREFILL.contains("local ushort *xrot = (local ushort *)(slm + XROT_OFF);"));
    assert!(PREFILL.contains("local uint slm[SLM_WORDS];"));
    // RCA Part 26: ids and weights sit past xrot.
    assert!(PREFILL.contains("#define RID_OFF 12288u"));
    assert!(PREFILL.contains("local uint *sm_rids = slm + RID_OFF;"));
    assert!(PREFILL.contains("local float *sm_wts = (local float *)(slm + WTS_OFF);"));
    for k2 in 2..=6 {
        assert!(
            pre_bytes(k2) >= 49152,
            "pre_bytes({k2}) must cover the xrot and id tail"
        );
        // Row ids run through word 12416.
        assert!(
            12416 <= pre_bytes(k2) / 4,
            "pre_bytes({k2}) ends below word 12416"
        );
    }
}

#[test]
fn prefill_tiles_and_fragments() {
    assert_eq!(frag_len(2, 4, 1), 2 * 4 * 4096);
    assert_eq!(frag_len(2, 4, 2), 2 * frag_len(2, 4, 1));
    assert_eq!(max_tiles(0, 1), 1);
    assert_eq!(max_tiles(64, 1), 3);
    assert_eq!(max_tiles(128, 8), 11);
    assert_eq!(max_tiles(32, 64), 32);
    assert!(pre_bytes(8) <= 65536);
    assert!(pre_bytes(16) > pre_bytes(8));
}

#[test]
fn prefill_post_bits_disjoint() {
    let bits = [
        PTR_XSLOT1,
        PTR_TILE_OUT,
        PTR_TILE_EXTRA,
        PTR_ROT_OUT,
        PTR_MIX_OUT,
        PTR_OUT_BF16,
    ];
    for (i, &a) in bits.iter().enumerate() {
        assert_eq!(a.count_ones(), 1);
        assert!(a > PTR_OP_MASK);
        for &b in &bits[i + 1..] {
            assert_eq!(a & b, 0);
        }
    }
}

#[test]
fn prefill_knobs_read_overrides() {
    let knobs = Knobs::default();
    assert_eq!(PrefillTune::of(&knobs).pre_min_rows(), 32);
    assert_eq!(PickedPrefillTune::of(&knobs).pre_min_rows(), 64);
    let mut knobs = Knobs::default();
    knobs.set("intel_trellis_prefill:pre_min_rows", 8).unwrap();
    knobs
        .set("intel_picked_trellis_prefill:pre_min_rows", 256)
        .unwrap();
    assert_eq!(PrefillTune::of(&knobs).pre_min_rows(), 8);
    assert_eq!(PickedPrefillTune::of(&knobs).pre_min_rows(), 256);
}

#[test]
fn dense_cap_reaches_sixteen() {
    let knobs = Knobs::default();
    assert_eq!(DenseTune::of(&knobs).max_rows(), MAX_ROWS);
    assert_eq!(MAX_ROWS, 16);
    assert_eq!(rows_for(9), 16);
    assert_eq!(rows_for(16), 16);
    let (text, entry) = dense_meta(8, 1, 16);
    assert_eq!(entry, "intel_trellis_k8_b1_r16");
    assert!(text.contains("#define TRELLIS_ROWS 16u"));
    let mut knobs = Knobs::default();
    knobs.set("intel_trellis_mma:max_rows", 12).unwrap();
    assert_eq!(DenseTune::of(&knobs).max_rows(), 12);
}

#[test]
fn dense_stripes_clamp() {
    let knobs = Knobs::default();
    let tune = DenseTune::of(&knobs);
    assert_eq!(stripe_count(&tune, 4096, 4096, 1), 8);
    assert_eq!(stripe_count(&tune, 256, 4096, 1), 2);
    assert_eq!(stripe_count(&tune, 1024, 4096, 2), 1);
    assert_eq!(tune.min_wgs(), 32);
    assert_eq!(stripe_count(&tune, 2560, 128, 1), 20);
    assert_eq!(stripe_count(&tune, 2560, 512, 1), 8);
    let mut knobs = Knobs::default();
    knobs.set("intel_trellis_mma:k_stripes", 16).unwrap();
    let tune = DenseTune::of(&knobs);
    assert_eq!(stripe_count(&tune, 1024, 4096, 1), 8);
    assert_eq!(stripe_count(&tune, 512, 4096, 1), 4);
    let (text, entry) = dense_meta_stripes(8, 0, 1, 4, 0);
    assert_eq!(entry, "intel_trellis_k8_b0_r1_s4");
    assert!(text.contains("#define TRELLIS_KSTRIPES 4u"));
    assert!(text.contains("#define TRELLIS_SPLIT 1u"));
    assert!(text.contains("#define INTEL_TRELLIS_ENTRY_RED intel_trellis_k8_b0_r1_s4_red"));
    assert!(
        !dense_meta_stripes(8, 0, 1, 1, 0)
            .0
            .contains("TRELLIS_SPLIT 1u")
    );
    assert_eq!(
        dense_meta_red(8, 0, 1, 4, 0).1,
        "intel_trellis_k8_b0_r1_s4_red"
    );
    assert_eq!(
        dense_meta_stripes(8, 0, 1, 1, 0).1,
        "intel_trellis_k8_b0_r1"
    );
    assert_eq!(
        dense_meta_stripes(8, 0, 1, 4, 1).1,
        "intel_trellis_k8_b0_r1_s4_d2"
    );
    assert!(
        dense_meta_stripes(8, 0, 1, 4, 1)
            .0
            .contains("#define TRELLIS_TILE_READ 1u")
    );
}

#[test]
fn dense_stripes_follow_k() {
    let mut knobs = Knobs::default();
    assert_eq!(DenseTune::of(&knobs).k_stripe_min_k(), 1024);
    assert_eq!(stripe_count(&DenseTune::of(&knobs), 2560, 4096, 1), 8);
    assert_eq!(stripe_count(&DenseTune::of(&knobs), 640, 4096, 1), 5);
    knobs.set("intel_trellis_mma:k_stripe_min_k", 2048).unwrap();
    knobs.set("intel_trellis_mma:k_stripes_small", 2).unwrap();
    let tune = DenseTune::of(&knobs);
    assert_eq!(stripe_count(&tune, 2560, 4096, 1), 8);
    assert_eq!(stripe_count(&tune, 1024, 4096, 1), 2);
    assert_eq!(stripe_count(&tune, 640, 4096, 1), 2);
    assert_eq!(stripe_count(&tune, 1024, 128, 1), 8);
    knobs.set("intel_trellis_mma:min_wgs", 1).unwrap();
    let tune = DenseTune::of(&knobs);
    assert_eq!(stripe_count(&tune, 1024, 128, 1), 2);
}

#[test]
fn dense_tile_read_gates() {
    let mut knobs = Knobs::default();
    assert_eq!(tile_read(&DenseTune::of(&knobs), 8), 0);
    knobs.set("intel_trellis_mma:tile_read", 1).unwrap();
    let tune = DenseTune::of(&knobs);
    assert_eq!(tile_read(&tune, 8), 1);
    assert_eq!(tile_read(&tune, 4), 1);
    assert_eq!(tile_read(&tune, 6), 0);
}

#[test]
fn mix_sources_carry_markers() {
    assert!(crate::MIX.contains("kernel void intel_trellis_mix("));
    assert!(crate::MIX.contains("tweight(win >> stsh"));
    assert!(crate::MIX.contains("intel_reqd_sub_group_size(16)"));
    assert!(crate::ROUTE.contains("kernel void INTEL_TRELLIS_PTR_GROUP("));
    assert!(PREFILL.contains("kernel void INTEL_TRELLIS_PTR_GROUP("));
    assert!(!crate::MIX.contains("__shfl"));
    assert!(!crate::MIX.contains("hip"));
}

#[test]
fn mix_flags_pack_posts() {
    assert_eq!(mix_flags(false, false, false, 0), 0);
    assert_eq!(mix_flags(true, true, true, 0), 7);
    assert_eq!(mix_flags(false, false, false, 2), 16);
    assert_eq!(mix_flags(false, false, false, 7), 56);
    assert_eq!(mix_flags(true, false, true, 7), 61);
}

#[test]
fn mix_knobs_read_overrides() {
    let knobs = Knobs::default();
    assert_eq!(MixTune::of(&knobs).bucket_rows(), 16);
    let mut knobs = Knobs::default();
    knobs.set("intel_trellis_mix:bucket_rows", 4).unwrap();
    assert_eq!(MixTune::of(&knobs).bucket_rows(), 4);
}

#[test]
fn prefill_tiles_bounded() {
    assert_eq!(max_tiles_bm(8, 72, 16), 8);
    assert_eq!(max_tiles_bm(512, 72, 16), 105);
    assert_eq!(max_tiles_bm(512, 72, 64), 81);
    assert_eq!(max_tiles_bm(512, 72, 64), max_tiles(512, 72));
}
