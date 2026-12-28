//! Uploads that take turns with queued work, and marks.

use super::cards::{Clock, Listed, Slab};
use super::ze::{HostDesc, Owned, Region, check};
use super::{Context, Error, Handle, NO_EVENT, Queues};
use std::collections::VecDeque;
use std::ffi::c_void;
use std::ptr::{null, null_mut};
use std::sync::{Arc, MutexGuard};

/// The smallest ring, and the step it grows by.
const LEAST: usize = 2 << 20;
/// Uploads start at multiples of this.
const ALIGN: u64 = 256;
/// Copies up to 64 KiB wait for all running work.
const SMALL: usize = 64 << 10;
/// Most marks that the card has not passed.
const MARKS: usize = 64;
/// Nanoseconds between two looks at a mark.
const LOOK: u64 = 20_000;
/// The driver's answer while queued work is left.
const NOT_READY: u32 = 1;

pub(super) type Free = unsafe extern "C" fn(Handle, *mut c_void) -> u32;

/// Host memory that the card reads and writes.
pub(super) struct Host {
    pub ptr: *mut c_void,
    free: Free,
    context: Arc<Owned>,
}

// Accesses serialize under the queue mutex.
unsafe impl Send for Host {}

impl Host {
    /// Owns what `alloc` gives. `free` returns it to `context`.
    pub(super) fn new(
        context: &Arc<Owned>,
        free: Free,
        alloc: impl FnOnce(&mut *mut c_void) -> Result<(), Error>,
    ) -> Result<Self, Error> {
        let mut ptr = null_mut();
        alloc(&mut ptr)?;
        Ok(Self {
            ptr,
            free,
            context: context.clone(),
        })
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        unsafe { (self.free)(self.context.raw(), self.ptr) };
    }
}

/// Places in a circle of `bytes`, counted on and on.
#[derive(Default)]
pub(super) struct Ring {
    pub bytes: u64,
    /// The next free place.
    pub next: u64,
    /// The oldest place in use, or `next`.
    pub kept: u64,
}

impl Ring {
    /// Room for three uploads of `size`, with small ones between.
    pub(super) fn fit(size: usize) -> usize {
        (3 * size + LEAST).next_multiple_of(LEAST)
    }

    /// Takes `size` bytes in one piece, where they are free.
    pub(super) fn take(&mut self, size: usize) -> Option<usize> {
        let size = (size as u64).next_multiple_of(ALIGN);
        if size > self.bytes {
            return None;
        }
        let left = self.bytes - self.next % self.bytes;
        let skip = if size > left { left } else { 0 };
        if self.kept == self.next {
            self.kept += skip;
        }
        let from = self.next + skip;
        if from + size - self.kept > self.bytes {
            return None;
        }
        self.next = from + size;
        Some((from % self.bytes) as usize)
    }
}

/// A point in the queued work.
struct Mark {
    id: u64,
    /// The ring's next place then.
    place: u64,
    /// Graphs and kernels handed over before it.
    held: [usize; 2],
}

/// Uploads and marks still ahead of the card.
#[derive(Default)]
pub(super) struct Turns {
    pub ring: Ring,
    host: Option<Host>,
    /// The card writes its clock to a mark's word.
    words: Option<Slab>,
    marks: VecDeque<Mark>,
    last: u64,
}

impl Turns {
    /// Lets `clock` tell when the card comes here, if possible.
    pub(super) fn mark(
        &mut self,
        clock: &impl Clock,
        held: [usize; 2],
    ) -> Result<Option<u64>, Error> {
        if self.marks.len() >= MARKS {
            return Ok(None);
        }
        if self.words.is_none() {
            self.words = Some(clock.slab()?);
        }
        let id = self.last + 1;
        let word = self.words.as_ref().expect("just set").word(id);
        // SAFETY: the card passed this word's last mark before.
        unsafe { word.write_volatile(0) };
        clock.read(word)?;
        self.last = id;
        let place = self.ring.next;
        self.marks.push_back(Mark { id, place, held });
        Ok(Some(id))
    }

    /// The oldest mark, unless `size` asks for a larger ring.
    pub(super) fn before(&self, size: usize) -> Option<u64> {
        let fits = self.ring.bytes >= Ring::fit(size) as u64;
        self.marks.front().filter(|_| fits).map(|m| m.id)
    }

    /// The word of `mark`, unless the card passed it.
    fn word(&self, mark: u64) -> Option<*mut u64> {
        self.marks.iter().find(|m| m.id == mark)?;
        self.words.as_ref().map(|w| w.word(mark))
    }

    /// Whether the card wrote the word of `mark`.
    pub(super) fn passed(&self, mark: u64) -> bool {
        // SAFETY: the slab is alive, and one word long enough.
        self.word(mark)
            .is_none_or(|word| unsafe { word.read_volatile() } != 0)
    }

    /// Forgets the marks up to `mark`. Gives what they held.
    pub(super) fn pass(&mut self, mark: u64) -> [usize; 2] {
        let mut held = [0; 2];
        while self.marks.front().is_some_and(|m| m.id <= mark) {
            let mark = self.marks.pop_front().expect("a mark");
            self.ring.kept = self.ring.kept.max(mark.place);
            held = mark.held;
        }
        for later in &mut self.marks {
            for (count, gone) in later.held.iter_mut().zip(held) {
                *count -= gone;
            }
        }
        held
    }

    /// Forgets everything. The card is done.
    pub(super) fn clear(&mut self) {
        self.marks.clear();
        self.ring.kept = self.ring.next;
    }

    /// The first mark after graph number `at`.
    pub(super) fn behind(&self, at: usize) -> Option<u64> {
        self.marks.iter().find(|m| m.held[0] > at).map(|m| m.id)
    }
}

impl Context {
    fn queues(&self) -> MutexGuard<'_, Queues> {
        self.0.queues.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Queues a copy of `bytes` to `to`. Keeps them itself.
    pub(super) fn upload_in_turn(&self, to: u64, bytes: &[u8]) -> Result<(), Error> {
        let mut queues = self.queues();
        let at = self.room(&mut queues, bytes.len())?;
        // SAFETY: `room` gave this many free bytes.
        unsafe { at.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) };
        let list = queues.list(false)?;
        let near = queues.memory.near(to, bytes.len());
        let to = to as *mut c_void;
        match bytes.len() {
            size @ ..=SMALL if near => self.copy_row(list, to, at.cast(), size),
            size => self.copy(list, to, at.cast(), size),
        }
    }

    /// Queues a copy as a region's one row, without waiting.
    ///
    /// With copy offload the driver cuts a region's offset to 32 bits.
    fn copy_row(
        &self,
        list: Handle,
        to: *mut c_void,
        from: *const c_void,
        size: usize,
    ) -> Result<(), Error> {
        let (row, copy) = (Region([0, 0, 0, size as u32, 1, 1]), self.0.api.copy_region);
        // SAFETY: both hold `size` bytes. The call reads `row` itself.
        let call = unsafe { copy(list, to, &row, 0, 0, from, &row, 0, 0, NO_EVENT, 0, null()) };
        check(call, "zeCommandListAppendMemoryCopyRegion")
    }

    /// Queues batched device-to-device copies on the work list.
    pub(super) fn copy_d2d_batch(&self, spans: &[(u64, u64, usize)]) -> Result<(), Error> {
        let capturing = super::CAPTURING.with(|c| c.borrow().is_some());
        if self.0.platform.arch != "0xe223" || capturing || spans.len() <= 1 {
            for &(dst, src, size) in spans {
                if size > 0 && dst != src {
                    self.transfer(dst as *mut c_void, src as *const c_void, size, false)?;
                }
            }
            return Ok(());
        }
        if !spans.iter().any(|&(d, s, n)| n > 0 && d != s) {
            return Ok(());
        }
        let queues = self.queues();
        let list = queues.list(false)?;
        for &(dst, src, size) in spans {
            if size > 0 && dst != src {
                self.copy(list, dst as *mut c_void, src as *const c_void, size)?;
            }
        }
        super::append_barrier(self.0.api, false)
    }

    /// Free host memory. Waits for the oldest uploads if needed.
    fn room(&self, queues: &mut Queues, size: usize) -> Result<*mut u8, Error> {
        loop {
            if let Some(at) = queues.turns.ring.take(size) {
                let host = queues.turns.host.as_ref().expect("a ring's memory");
                // SAFETY: `at` lies inside the ring's memory.
                return Ok(unsafe { host.ptr.cast::<u8>().add(at) });
            }
            match queues.turns.before(size) {
                Some(mark) => self.wait_mark(queues, mark)?,
                None => {
                    self.wait_queues(queues)?;
                    self.grow(&mut queues.turns, size)?;
                }
            }
        }
    }

    /// Makes an unused ring large enough for `size`.
    fn grow(&self, turns: &mut Turns, size: usize) -> Result<(), Error> {
        let bytes = Ring::fit(size);
        if turns.ring.bytes >= bytes as u64 {
            return Ok(());
        }
        (turns.ring, turns.host) = (Ring::default(), None);
        let (api, context) = (self.0.api, &self.0.context);
        let host = Host::new(context, api.free, |out| {
            let desc = HostDesc::default();
            let call = unsafe { (api.alloc_host)(context.raw(), &desc, bytes, 4096, out) };
            check(call, "zeMemAllocHost")
        })?;
        turns.host = Some(host);
        turns.ring.bytes = bytes as u64;
        Ok(())
    }

    /// Marks this point of the queued work.
    pub(super) fn mark_work(&self) -> Result<u64, Error> {
        let mut queues = self.queues();
        loop {
            let (state, list) = (&*self.0, queues.list(false)?);
            let held = [queues.replayed.len(), queues.pending.len()];
            let marked = queues.turns.mark(&Listed { state, list }, held);
            if let Ok(Some(mark)) = marked {
                return Ok(mark);
            }
            // Marks are used up or impossible: wait for everything.
            self.wait_queues(&mut queues)?;
            marked?;
        }
    }

    /// Waits until the card passed `mark`.
    pub(super) fn reach_mark(&self, mark: u64) -> Result<(), Error> {
        self.wait_mark(&mut self.queues(), mark)
    }

    /// As `reach_mark`. Frees what the queue held until then.
    pub(super) fn wait_mark(&self, queues: &mut Queues, mark: u64) -> Result<(), Error> {
        let list = queues.list(false)?;
        while !queues.turns.passed(mark) {
            let code = unsafe { (self.0.api.wait)(list, LOOK) };
            if code != NOT_READY {
                // The card is done with everything, or it failed.
                return self.wait_queues(queues);
            }
        }
        let [graphs, kernels] = queues.turns.pass(mark);
        queues.replayed.drain(..graphs);
        queues.pending.drain(..kernels);
        Ok(())
    }
}
