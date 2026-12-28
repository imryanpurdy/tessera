//! Every code and scale keeps its output and input.

use crate::form::Form;
use crate::mxfp4_lines::{MXFP4_LINES, repack_tensor};

/// Bytes that differ from their neighbours.
fn bytes(len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| ((i * 2_654_435_761) >> 13) as u8)
        .collect()
}

#[test]
fn lines_hold_one_input() {
    let (experts, rows, cols) = (3, 256, 96);
    let raw = bytes(experts * rows * cols / 32 * 17);
    let lines = repack_tensor(&raw, [experts, rows, cols]);
    let one = rows * cols / 32 * 17;
    for (from, to) in raw.chunks(one).zip(lines.chunks(one)) {
        let (codes, scales) = to.split_at(cols / 2 * rows);
        for output in 0..rows {
            let (piece, group, lane) = (output / 64 * 64, output % 64 / 16, output % 16);
            for input in 0..cols {
                let block = &from[output * (cols / 32 * 17) + input / 32 * 17..][..17];
                let word = output / 128 * 64 + 4 * lane + output % 128 / 64 * 2;
                let word = input * rows / 2 + word;
                let word = u16::from_le_bytes([codes[word], codes[word + 1]]);
                let code = (block[1 + input % 32 / 2] >> (input % 2 * 4)) & 15;
                assert_eq!(((word >> (4 * group)) & 15) as u8, code, "{output} {input}");
                let scale = scales[input / 32 * rows + piece + 4 * lane + group];
                assert_eq!(scale, block[0], "scale {output} {input}");
            }
        }
    }
}

#[test]
fn whole_experts_and_pieces_are_shared() {
    let shape = [512, 768, 4096];
    assert!(MXFP4_LINES.shares(&shape, 0, 128));
    assert!(MXFP4_LINES.shares(&shape, 1, 384));
    assert!(!MXFP4_LINES.shares(&shape, 1, 192));
    assert!(MXFP4_LINES.shares(&shape, 2, 1024));
    assert!(!MXFP4_LINES.shares(&shape, 2, 1000));
    assert!(!MXFP4_LINES.shares(&shape[1..], 0, 64));
}
