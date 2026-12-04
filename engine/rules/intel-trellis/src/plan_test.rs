//! CPU-side plan checks for the trellis decode rules.

use tessera_lower::Shape;

use crate::decode::dense_flags;
use crate::moe_decode::{down_flags, fc1_flags};
use crate::{BLOCK, THREADS, dense_meta, down_meta, fc1_meta, parse_book, rows_for};

#[test]
fn books_parse() {
    assert_eq!(parse_book("trellis_k4_mul1"), Some((8, 1)));
    assert_eq!(parse_book("trellis_k2"), Some((4, 0)));
    assert_eq!(parse_book("trellis_k1p5_pmul1x_f16"), Some((3, 3)));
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
