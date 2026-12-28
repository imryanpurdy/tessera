//! OCP MXFP4 experts: `[K, N / 2]` code bytes, then `[K / 32, N]` scales.

use crate::block::MXFP4;
use crate::form::{Form, Read, form};
use crate::mxfp4p::{BLOCK, expert_bytes};
use tessera_graph::DType;

/// Bytes of a block of 32 inputs, its scale first.
const BLOCK_BYTES: usize = 17;

/// Bytes of a piece of a line.
const PIECE: usize = 64;

/// Outputs of a piece of codes.
pub const OUTPUTS: usize = 2 * PIECE;

/// Expert storage form with a line for each input.
pub struct Mxfp4Lines;

/// Registered `mxfp4_lines` storage form.
pub const MXFP4_LINES: Mxfp4Lines = Mxfp4Lines;

form!("mxfp4_lines" => Mxfp4Lines);

/// Whether experts of this shape have lines.
pub const fn has_lines(rows: usize, cols: usize) -> bool {
    rows.is_multiple_of(OUTPUTS) && cols.is_multiple_of(BLOCK)
}

/// The low nibbles of four bytes, side by side.
#[inline]
fn squeeze(four: u32) -> u16 {
    let two = (four | (four >> 4)) & 0x00ff_00ff;
    (two | (two >> 8)) as u16
}

/// Losslessly turns one interleaved `mxfp4` expert into lines.
pub fn repack_expert(src: &[u8], dst: &mut [u8], rows: usize, cols: usize) {
    assert!(has_lines(rows, cols), "mxfp4_lines of {rows} x {cols}");
    assert_eq!(src.len(), expert_bytes(rows, cols), "mxfp4_lines source");
    assert_eq!(dst.len(), src.len(), "mxfp4_lines size");
    let row = cols / BLOCK * BLOCK_BYTES;
    let (codes, scales) = dst.split_at_mut(cols / 2 * rows);
    // The rows of some outputs fit in the cache.
    for (piece, from) in src.chunks_exact(OUTPUTS * row).enumerate() {
        for block in 0..cols / BLOCK {
            let byte = |output: usize, at: usize| from[output * row + block * BLOCK_BYTES + at];
            let to = &mut scales[block * rows + piece * OUTPUTS..][..OUTPUTS];
            for (i, to) in to.iter_mut().enumerate() {
                *to = byte(i / PIECE * PIECE + i % PIECE / 4 + i % 4 * 16, 0);
            }
            for pair in 0..BLOCK / 2 {
                let line = (block * BLOCK + 2 * pair) * rows / 2 + piece * PIECE;
                let (even, odd) = codes[line..].split_at_mut(rows / 2);
                let (even, odd) = (&mut even[..PIECE], &mut odd[..PIECE]);
                let words = even.as_chunks_mut::<2>().0.iter_mut();
                for (i, (even, odd)) in words.zip(odd.as_chunks_mut::<2>().0).enumerate() {
                    // Words of a lane are 64 outputs apart, nibbles 16.
                    let first = i / 2 + i % 2 * 64;
                    let four = std::array::from_fn(|g| byte(first + g * 16, 1 + pair));
                    let four = u32::from_le_bytes(four);
                    *even = squeeze(four & 0x0f0f_0f0f).to_le_bytes();
                    *odd = squeeze((four >> 4) & 0x0f0f_0f0f).to_le_bytes();
                }
            }
        }
    }
}

/// Turns a full `[experts, rows, cols]` `mxfp4` tensor into lines.
pub fn repack_tensor(src: &[u8], [experts, rows, cols]: [usize; 3]) -> Vec<u8> {
    let bytes = expert_bytes(rows, cols);
    assert_eq!(src.len(), experts * bytes, "mxfp4_lines tensor");
    let mut out = vec![0u8; src.len()];
    for (from, to) in src.chunks_exact(bytes).zip(out.chunks_exact_mut(bytes)) {
        repack_expert(from, to, rows, cols);
    }
    out
}

impl Form for Mxfp4Lines {
    fn name(&self) -> &'static str {
        "mxfp4_lines"
    }
    fn shares(&self, shape: &[usize], axis: usize, count: usize) -> bool {
        match (shape, axis) {
            ([_, rows, cols], 0) => has_lines(*rows, *cols),
            ([_, _, cols], 1) => has_lines(count, *cols),
            ([_, rows, _], 2) => has_lines(*rows, count),
            _ => false,
        }
    }
    fn packs(&self) -> bool {
        false
    }
    fn dtype(&self) -> DType {
        DType::F32
    }
    fn bytes(&self, elements: usize) -> usize {
        elements.div_ceil(BLOCK) * BLOCK_BYTES
    }
    fn read(&self) -> Read {
        Read::Decode
    }
    fn offset(&self, index: usize) -> usize {
        assert_eq!(index, 0, "mxfp4_lines has no offsets without a shape");
        0
    }
    fn narrow(&self) -> bool {
        true
    }
    fn elements(&self, offset: usize) -> usize {
        offset / BLOCK_BYTES * BLOCK
    }
    fn block(&self) -> usize {
        BLOCK
    }
    fn element_bytes(&self) -> f64 {
        BLOCK_BYTES as f64 / BLOCK as f64
    }
    // Loaders cut the interleaved form before they turn it.
    fn share(&self, _: &[u8], _: [usize; 3], _: [usize; 2]) -> Option<Vec<u8>> {
        None
    }
    fn unpack(&self, _: &[u8], _: usize) -> f32 {
        panic!("mxfp4_lines has no values without a shape")
    }
    fn unpack_all(&self, _: &[u8]) -> Vec<f32> {
        panic!("mxfp4_lines has no values without a shape")
    }
    fn pack(&self, _: &[f32]) -> Vec<u8> {
        panic!("mxfp4_lines packs only expert shapes")
    }
    fn pack_shape(&self, shape: &[usize], data: &[f32]) -> Vec<u8> {
        match *shape {
            [e, n, k] if has_lines(n, k) => repack_tensor(&MXFP4.pack(data), [e, n, k]),
            _ => panic!("mxfp4_lines of shape {shape:?}"),
        }
    }
}
