//! Engine loops, and a stop for all of them.

use std::cell::Cell;
use std::marker::PhantomData;
use std::sync::{Mutex, MutexGuard};

/// This process's engine.
pub static PULSE: Pulse = Pulse::new();

thread_local! {
    /// Whether this thread runs an engine loop.
    static LOOPS: Cell<bool> = const { Cell::new(false) };
}

/// The engine loops of a process.
pub struct Pulse(Mutex<Loops>);

/// The engine loops, and those in their wait.
struct Loops {
    running: usize,
    waiting: usize,
    /// A loop in its wait stays there.
    halted: bool,
}

/// Counts this thread as an engine loop until dropped.
pub struct Looping {
    pulse: &'static Pulse,
    one_thread: PhantomData<*const ()>,
}

impl Drop for Looping {
    fn drop(&mut self) {
        LOOPS.set(false);
        self.pulse.loops().running -= 1;
    }
}

/// An engine loop in its wait, longer during a halt.
struct Waiting(&'static Pulse);

impl Drop for Waiting {
    fn drop(&mut self) {
        let mut loops = self.0.loops();
        if loops.halted && !std::thread::panicking() {
            drop(loops);
            loop {
                std::thread::park();
            }
        }
        loops.waiting -= 1;
    }
}

impl Pulse {
    pub const fn new() -> Self {
        Self(Mutex::new(Loops {
            running: 0,
            waiting: 0,
            halted: false,
        }))
    }

    fn loops(&self) -> MutexGuard<'_, Loops> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Counts this thread as an engine loop.
    pub fn looping(&'static self) -> Looping {
        self.loops().running += 1;
        LOOPS.set(true);
        Looping {
            pulse: self,
            one_thread: PhantomData,
        }
    }

    /// Holds engine loops in their next wait. True once held.
    pub fn halt(&self) -> bool {
        let mut loops = self.loops();
        loops.halted = true;
        loops.waiting >= loops.running
    }

    /// Runs `wait`, in which a halt may keep an engine loop.
    pub fn rest<T>(&'static self, wait: impl FnOnce() -> T) -> T {
        let _waiting = LOOPS.get().then(|| {
            self.loops().waiting += 1;
            Waiting(self)
        });
        wait()
    }
}

impl Default for Pulse {
    fn default() -> Self {
        Self::new()
    }
}
