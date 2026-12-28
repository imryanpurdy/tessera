//! Intel Xe2 DPAS matmuls for 1 to 64 rows.

mod join;
mod one;
mod rows;
mod tile;

#[cfg(any(test, feature = "testutil"))]
pub mod testutil;
