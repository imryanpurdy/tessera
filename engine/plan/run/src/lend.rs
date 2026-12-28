//! Host memory lent out for inputs, then sent in place.

use std::any::Any;
use std::sync::{Arc, Mutex, MutexGuard};
use tessera_graph::DType;
use tessera_lower::Knobs;
use tessera_lower::module::Target;
use tessera_mem::{Backing, Error, Host, Tensor};

tessera_lower::knob_table! {
    kernel "stage" as StageKnobs;
    // 1 looks token rows up in memory the device reads.
    lend = 0, knob 0..=1;
    lend = 1, chip "0xe223";
}

/// Whether runners on `chip` lend memory.
pub fn lends(knobs: &Knobs, chip: &str) -> bool {
    StageKnobs::at(knobs, Target { rows: 0, chip }).lend() != 0
}

/// Blocks kept for later loans.
const KEPT: usize = 2;

/// Memory that the device reads without a copy before.
pub trait Block: 'static {
    fn bytes(&self) -> &[u8];
    fn bytes_mut(&mut self) -> &mut [u8];
}

impl Block for Host {
    fn bytes(&self) -> &[u8] {
        self.mapped().expect("host memory is mapped")
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
        self.mapped_mut().expect("host memory is mapped")
    }
}

/// Blocks that came back, the largest first.
pub struct Loans<B>(Arc<Mutex<Vec<B>>>);

impl<B> Default for Loans<B> {
    fn default() -> Self {
        Self(Arc::default())
    }
}

impl<B: Block> Loans<B> {
    fn blocks(&self) -> MutexGuard<'_, Vec<B>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Floats under `shape` that hold anything. They come back alone.
    pub fn lend(&self, shape: &[usize], open: impl FnOnce(usize) -> Option<B>) -> Option<Tensor> {
        let bytes = shape.iter().product::<usize>() * DType::F32.bytes();
        let mut blocks = self.blocks();
        let block = match blocks.iter().rposition(|b| b.bytes().len() >= bytes) {
            Some(at) => blocks.remove(at),
            None => open(bytes.next_power_of_two())?,
        };
        let lent = Lent {
            block: Some(block),
            from: 0,
            home: Self(self.0.clone()),
        };
        Some(Tensor::over(shape.to_vec(), DType::F32, lent))
    }

    fn give(&self, block: B) {
        let mut blocks = self.blocks();
        blocks.push(block);
        blocks.sort_by_key(|b| std::cmp::Reverse(b.bytes().len()));
        blocks.truncate(KEPT);
    }
}

/// A block on loan, used from one byte on.
struct Lent<B: Block> {
    block: Option<B>,
    from: usize,
    home: Loans<B>,
}

impl<B: Block> Lent<B> {
    fn all(&self) -> &[u8] {
        &self.block.as_ref().expect("a block on loan").bytes()[self.from..]
    }

    fn all_mut(&mut self) -> &mut [u8] {
        let block = self.block.as_mut().expect("a block on loan");
        &mut block.bytes_mut()[self.from..]
    }
}

impl<B: Block> Drop for Lent<B> {
    fn drop(&mut self) {
        if let Some(block) = self.block.take() {
            self.home.give(block);
        }
    }
}

impl<B: Block> Backing for Lent<B> {
    fn bytes(&self) -> usize {
        self.all().len()
    }

    fn mapped(&self) -> Option<&[u8]> {
        Some(self.all())
    }

    fn mapped_mut(&mut self) -> Option<&mut [u8]> {
        Some(self.all_mut())
    }

    fn pinned(&self) -> bool {
        true
    }

    fn slide(&mut self, bytes: usize) -> bool {
        self.from += bytes;
        true
    }

    fn upload(&mut self, at: usize, bytes: &[u8]) -> Result<(), Error> {
        self.all_mut()[at..at + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    fn download(&self, at: usize, out: &mut [u8]) -> Result<(), Error> {
        out.copy_from_slice(&self.all()[at..at + out.len()]);
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
