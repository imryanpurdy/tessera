//! Runs answers' sinks beside the engine thread.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use tessera_engine::{Event, Sink};

/// One answer's sink, and whether it still takes tokens.
struct Route {
    sink: Mutex<Sink>,
    refused: AtomicBool,
}

impl Route {
    fn hand(&self, event: Event) {
        let last = matches!(event, Event::Done(_) | Event::Error { .. });
        if self.refused.load(Ordering::Relaxed) && !last {
            return;
        }
        let mut sink = self.sink.lock().unwrap_or_else(|e| e.into_inner());
        if !sink(event) {
            self.refused.store(true, Ordering::Relaxed);
        }
    }
}

enum Msg {
    One(Arc<Route>, Event),
    Many(Vec<(Arc<Route>, Event)>),
}

struct State {
    out: mpsc::Sender<Msg>,
    defer: AtomicBool,
    has_pending: AtomicBool,
    pending: Mutex<Vec<(Arc<Route>, Event)>>,
}

impl State {
    fn drain_locked(&self, q: &mut Vec<(Arc<Route>, Event)>) -> Result<(), mpsc::SendError<Msg>> {
        if q.is_empty() {
            self.has_pending.store(false, Ordering::Release);
            return Ok(());
        }
        let batch = std::mem::take(q);
        let sent = self.out.send(Msg::Many(batch));
        self.has_pending.store(false, Ordering::Release);
        sent
    }

    fn push(&self, route: Arc<Route>, event: Event, deferrable: bool) {
        if !self.defer.load(Ordering::Acquire) && !self.has_pending.load(Ordering::Acquire) {
            let sent = self.out.send(Msg::One(route, event));
            sent.expect("the thread that sends answers panicked");
            return;
        }
        let mut q = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if deferrable && self.defer.load(Ordering::Acquire) {
            q.push((route, event));
            self.has_pending.store(true, Ordering::Release);
            return;
        }
        q.push((route, event));
        let sent = self.drain_locked(&mut q);
        drop(q);
        sent.expect("the thread that sends answers panicked");
    }

    fn flush_inner(&self, expect: bool) {
        if !self.has_pending.load(Ordering::Acquire) {
            return;
        }
        let mut q = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        let sent = self.drain_locked(&mut q);
        drop(q);
        if expect {
            sent.expect("the thread that sends answers panicked");
        }
    }

    fn flush(&self) {
        self.flush_inner(true);
    }

    /// Flushes without panicking during drop or unwind.
    fn flush_drop(&self) {
        self.flush_inner(false);
    }

    fn set_defer(&self, on: bool) {
        let mut q = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        self.defer.store(on, Ordering::Release);
        let sent = if on {
            Ok(())
        } else {
            self.drain_locked(&mut q)
        };
        drop(q);
        sent.expect("the thread that sends answers panicked");
    }
}

struct SinkFlush {
    state: Arc<State>,
    used: bool,
}

impl SinkFlush {
    fn mark(&mut self) {
        self.used = true;
    }
}

impl Drop for SinkFlush {
    fn drop(&mut self) {
        if self.used {
            self.state.flush_drop();
        }
    }
}

/// A thread that hands events to their sinks in order.
pub struct Courier(Arc<State>);

impl Drop for Courier {
    fn drop(&mut self) {
        self.0.flush_drop();
    }
}

impl Courier {
    pub fn start() -> std::io::Result<Self> {
        let (out, events) = mpsc::channel::<Msg>();
        std::thread::Builder::new()
            .name("answers".into())
            .spawn(move || {
                for msg in events {
                    match msg {
                        Msg::One(route, event) => route.hand(event),
                        Msg::Many(batch) => {
                            for (route, event) in batch {
                                route.hand(event);
                            }
                        }
                    }
                }
            })?;
        Ok(Self(Arc::new(State {
            out,
            defer: AtomicBool::new(false),
            has_pending: AtomicBool::new(false),
            pending: Mutex::new(Vec::new()),
        })))
    }

    /// Toggles steady-token deferring and flushes when disabling.
    pub fn set_defer(&self, on: bool) {
        self.0.set_defer(on);
    }

    /// Whether steady tokens currently buffer until the next flush.
    #[cfg(test)]
    pub fn is_deferring(&self) -> bool {
        self.0.defer.load(Ordering::Acquire)
    }

    /// Flushes any deferred events in FIFO order.
    pub fn flush(&self) {
        self.0.flush();
    }

    /// Callback that flushes deferred events after device submission.
    pub fn flusher(&self) -> Arc<dyn Fn() + Send + Sync> {
        let state = Arc::clone(&self.0);
        Arc::new(move || state.flush())
    }

    /// Callback that toggles deferring on live retune.
    pub fn defer_setter(&self) -> Arc<dyn Fn(bool) + Send + Sync> {
        let state = Arc::clone(&self.0);
        Arc::new(move |on| state.set_defer(on))
    }

    /// `sink`, run by this thread. Refusals and panics arrive late.
    pub fn carry(&self, sink: Sink) -> Sink {
        let route = Arc::new(Route {
            sink: Mutex::new(sink),
            refused: AtomicBool::new(false),
        });
        let state = Arc::clone(&self.0);
        let mut guard = SinkFlush {
            state: Arc::clone(&self.0),
            used: false,
        };
        let mut first_sent = false;
        Box::new(move |event| {
            guard.mark();
            let deferrable = match &event {
                Event::Token(_) => {
                    let was = first_sent;
                    first_sent = true;
                    was
                }
                Event::Logprob(_) | Event::Spec { .. } => first_sent,
                Event::Kept(_)
                | Event::PromptLogprobs(_)
                | Event::Scores(_)
                | Event::Done(_)
                | Event::Error { .. } => false,
            };
            state.push(route.clone(), event, deferrable);
            !route.refused.load(Ordering::Relaxed)
        })
    }
}
