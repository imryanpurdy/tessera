//! The card's clock, for tools and for marks.

use super::ahead::{Free, Host};
use super::ze::{Handle, HostDesc, Owned, check};
use super::{Error, NO_EVENT, State};
use std::ffi::c_void;
use std::ptr::null;
use std::sync::Arc;

/// Readings per slab.
const SLAB: usize = 4096;

/// Host memory that the card writes its clock to.
pub(super) struct Slab {
    host: Host,
    used: usize,
}

impl Slab {
    /// Allocates one in `context`. `free` returns it there.
    pub(super) fn alloc(
        context: &Arc<Owned>,
        free: Free,
        alloc: impl FnOnce(usize, &mut *mut c_void) -> Result<(), Error>,
    ) -> Result<Self, Error> {
        let host = Host::new(context, free, |out| alloc(SLAB * size_of::<u64>(), out))?;
        Ok(Self { host, used: 0 })
    }

    /// The word for `at`. Numbers a slab apart share one.
    pub(super) fn word(&self, at: u64) -> *mut u64 {
        // SAFETY: the word lies inside the slab.
        unsafe { self.host.ptr.cast::<u64>().add(at as usize % SLAB) }
    }

    /// All its readings, once the card wrote them.
    fn readings(&self) -> &[u64] {
        // SAFETY: `used` words lie inside the slab.
        unsafe { std::slice::from_raw_parts(self.word(0), self.used) }
    }
}

/// Queues readings of a clock.
pub(super) trait Clock {
    fn slab(&self) -> Result<Slab, Error>;
    /// Writes the time to `at`, after all queued work.
    fn read(&self, at: *mut u64) -> Result<(), Error>;
}

/// A card's clock, read between the commands of `list`.
pub(super) struct Listed<'a> {
    pub state: &'a State,
    pub list: Handle,
}

impl Clock for Listed<'_> {
    fn slab(&self) -> Result<Slab, Error> {
        let (api, context) = (self.state.api, &self.state.context);
        Slab::alloc(context, api.free, |bytes, out| {
            let desc = HostDesc::default();
            check(
                unsafe { (api.alloc_host)(context.raw(), &desc, bytes, 8, out) },
                "zeMemAllocHost",
            )
        })
    }

    fn read(&self, at: *mut u64) -> Result<(), Error> {
        check(
            unsafe { (self.state.api.write_stamp)(self.list, at, NO_EVENT, 0, null()) },
            "zeCommandListAppendWriteGlobalTimestamp",
        )
    }
}

/// Clock readings, in the order they were queued.
#[derive(Default)]
pub(super) struct Readings(Vec<Slab>);

impl Readings {
    /// Queues one. A failed one does not count.
    pub(super) fn add(&mut self, clock: &impl Clock) -> Result<(), Error> {
        if self.0.last().is_none_or(|s| s.used == SLAB) {
            self.0.push(clock.slab()?);
        }
        let slab = self.0.last_mut().expect("a slab with room");
        clock.read(slab.word(slab.used as u64))?;
        slab.used += 1;
        Ok(())
    }

    /// All of them, once the card is done. Frees slots.
    pub(super) fn take(&mut self) -> Vec<u64> {
        let read = self.0.iter().flat_map(Slab::readings).copied().collect();
        self.0.truncate(1);
        if let Some(slab) = self.0.first_mut() {
            slab.used = 0;
        }
        read
    }
}
