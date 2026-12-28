//! Which memory the context has allocated.

use std::collections::BTreeMap;

/// Allocations of one card.
#[derive(Default)]
pub(super) struct Memory {
    /// The size of each allocation, by its first address.
    sizes: BTreeMap<u64, u64>,
}

impl Memory {
    pub(super) fn add(&mut self, at: u64, size: usize) {
        self.sizes.insert(at, size as u64);
    }

    pub(super) fn remove(&mut self, at: u64) {
        self.sizes.remove(&at);
    }

    /// The first address of the allocation around `size` bytes.
    fn home(&self, at: u64, size: usize) -> Option<u64> {
        let (&first, &bytes) = self.sizes.range(..=at).next_back()?;
        // From the start, as a buffer can end at 2^64.
        ((at - first).checked_add(size as u64)? <= bytes).then_some(first)
    }

    /// Whether these bytes end within 4 GiB of their buffer.
    pub(super) fn near(&self, at: u64, size: usize) -> bool {
        self.home(at, size)
            .is_some_and(|first| at - first + size as u64 <= 1 << 32)
    }
}
