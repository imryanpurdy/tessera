//! Halts the engine loops, then closes the GPU queues.

use std::cell::Cell;
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};
use tessera_engine::pulse::PULSE;
use tessera_http::Drain;

/// Longest wait for an engine loop.
const HUNG: Duration = Duration::from_secs(120);

/// Waits for SIGTERM, open requests and the engine's step.
pub(crate) fn wait(
    drain: &Drain,
    failed: &Receiver<String>,
    running: impl Fn() -> bool,
    loaded: impl Fn() -> bool,
    close_gpu: impl FnOnce() -> Result<(), String>,
) -> Option<Result<(), String>> {
    let halt = Halt::new(HUNG);
    let ready = || loaded() && halt.ended();
    let closed = drain.wait_stop(Duration::from_millis(20), failed, running, ready, close_gpu);
    if halt.hangs.get() {
        eprintln!("stop: leaving beside a hung engine");
        Drain::quit(1);
    }
    closed
}

/// The wait for engine loops to stop between two steps.
pub(crate) struct Halt {
    limit: Duration,
    since: Cell<Option<Instant>>,
    /// Set when a loop misses its time.
    pub(crate) hangs: Cell<bool>,
}

impl Halt {
    pub(crate) fn new(limit: Duration) -> Self {
        Self {
            limit,
            since: Cell::new(None),
            hangs: Cell::new(false),
        }
    }

    /// Halts the loops. True once the queues may close.
    pub(crate) fn ended(&self) -> bool {
        if PULSE.halt() {
            eprintln!("stop: the engine has stopped between two steps");
            return true;
        }
        let since = self.since.get().unwrap_or_else(Instant::now);
        self.since.set(Some(since));
        if since.elapsed() < self.limit {
            return false;
        }
        let secs = self.limit.as_secs();
        eprintln!("stop: the engine did not end its step in {secs} s");
        self.hangs.set(true);
        true
    }
}
