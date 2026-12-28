use super::Error;
use super::cards::{Clock, Readings, Slab};
use super::ze::{Handle, Owned};
use std::cell::Cell;
use std::ffi::c_void;
use std::sync::Arc;

unsafe extern "C" fn destroy(_: Handle) -> u32 {
    0
}

unsafe extern "C" fn free(_: Handle, _: *mut c_void) -> u32 {
    0
}

/// A clock that ticks at each reading, or fails.
#[derive(Default)]
struct Ticks {
    now: Cell<u64>,
    fails: Cell<bool>,
}

impl Clock for Ticks {
    fn slab(&self) -> Result<Slab, Error> {
        let context = Arc::new(Owned::new(Handle::default(), destroy));
        Slab::alloc(&context, free, |bytes, out| {
            *out = vec![0u64; bytes / 8].leak().as_mut_ptr().cast();
            Ok(())
        })
    }

    fn read(&self, at: *mut u64) -> Result<(), Error> {
        if self.fails.get() {
            return Err(Error::Intel("no clock".into()));
        }
        self.now.set(self.now.get() + 1);
        unsafe { *at = self.now.get() };
        Ok(())
    }
}

/// Readings come in order, over more than one slab.
#[test]
fn readings_keep_order() {
    let (mut readings, clock) = (Readings::default(), Ticks::default());
    let mut next = 1;
    for count in [2, 4096, 9000, 1] {
        (0..count).for_each(|_| readings.add(&clock).unwrap());
        assert_eq!(readings.take(), Vec::from_iter(next..next + count));
        next += count;
    }
    assert!(readings.take().is_empty());
}

/// A failed reading does not count.
#[test]
fn failed_readings_are_left_out() {
    let (mut readings, clock) = (Readings::default(), Ticks::default());
    readings.add(&clock).unwrap();
    clock.fails.set(true);
    readings.add(&clock).unwrap_err();
    clock.fails.set(false);
    readings.add(&clock).unwrap();
    assert_eq!(readings.take(), [1, 2]);
}
