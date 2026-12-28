use super::Courier;
use std::sync::mpsc;
use std::thread;
use tessera_engine::{Event, Reason};

/// Events arrive in order, on another thread.
#[test]
fn sends_in_order() {
    let courier = Courier::start().unwrap();
    let (said, heard) = mpsc::channel();
    let here = thread::current().id();
    let mut sink = courier.carry(Box::new(move |e| {
        said.send((e, thread::current().id())).is_ok()
    }));
    assert!((0..100).all(|id| sink(Event::Token(id))));
    sink(Event::Done(Reason::Stop));
    drop(sink);
    let (got, on): (Vec<_>, Vec<_>) = heard.iter().unzip();
    let want = (0..100).map(Event::Token);
    assert!(got.into_iter().eq(want.chain([Event::Done(Reason::Stop)])));
    assert!(on.iter().all(|id| *id != here));
}

/// After a refusal the end alone arrives.
#[test]
fn refusal_stops_tokens() {
    let courier = Courier::start().unwrap();
    let (said, heard) = mpsc::channel();
    let mut sink = courier.carry(Box::new(move |e| {
        let go = e != Event::Token(2);
        said.send(e).is_ok() && go
    }));
    assert!(sink(Event::Token(1)));
    // The refusal needs a moment to come back.
    while sink(Event::Token(2)) {}
    assert!(!sink(Event::Done(Reason::Stop)));
    drop(sink);
    let want = [Event::Token(1), Event::Token(2), Event::Done(Reason::Stop)];
    assert!(heard.iter().eq(want));
}

/// A sink's panic stops the engine thread as before.
#[test]
#[should_panic(expected = "the thread that sends answers panicked")]
fn panic_comes_back() {
    let courier = Courier::start().unwrap();
    let mut sink = courier.carry(Box::new(|_| panic!("a broken sink")));
    while sink(Event::Token(0)) {}
}

/// Deferred mode flushes first token immediately, batching steady tokens.
#[test]
fn defer_order_flushes() {
    let courier = Courier::start().unwrap();
    assert!(!courier.is_deferring());
    courier.set_defer(true);
    assert!(courier.is_deferring());
    let (sa, ha) = mpsc::channel();
    let (sb, hb) = mpsc::channel();
    let mut a = courier.carry(Box::new(move |e| sa.send(e).is_ok()));
    let mut b = courier.carry(Box::new(move |e| sb.send(e).is_ok()));
    // First token arrives immediately for TTFT.
    assert!(a(Event::Token(10)));
    assert_eq!(ha.recv().unwrap(), Event::Token(10));
    // Steady tokens wait for submit flush, preserving FIFO order.
    assert!(a(Event::Token(11)) && a(Event::Token(12)));
    assert!(b(Event::Token(20)));
    assert_eq!(hb.recv().unwrap(), Event::Token(20));
    assert_eq!(ha.recv().unwrap(), Event::Token(11));
    assert_eq!(ha.recv().unwrap(), Event::Token(12));
    // Flush on explicit hook, Done, Error, set_defer(false), and drop.
    assert!(a(Event::Token(13)) && b(Event::Token(21)));
    courier.flush();
    assert_eq!(ha.recv().unwrap(), Event::Token(13));
    assert_eq!(hb.recv().unwrap(), Event::Token(21));
    assert!(a(Event::Token(14)) && a(Event::Done(Reason::Stop)));
    assert_eq!(ha.recv().unwrap(), Event::Token(14));
    assert_eq!(ha.recv().unwrap(), Event::Done(Reason::Stop));
    assert!(b(Event::Token(22)));
    courier.set_defer(false);
    assert_eq!(hb.recv().unwrap(), Event::Token(22));
    courier.set_defer(true);
    assert!(b(Event::Token(23)));
    drop(b);
    assert_eq!(hb.recv().unwrap(), Event::Token(23));
    let (sc, hc) = mpsc::channel();
    let mut c = courier.carry(Box::new(move |e| sc.send(e).is_ok()));
    assert!(c(Event::Token(30)) && c(Event::Token(31)));
    let err = Event::Error {
        message: "boom".into(),
        retryable: false,
    };
    assert!(c(err.clone()));
    assert_eq!(hc.recv().unwrap(), Event::Token(30));
    assert_eq!(hc.recv().unwrap(), Event::Token(31));
    assert_eq!(hc.recv().unwrap(), err);
}

/// Concurrent sink drops and defer toggles preserve strict FIFO order.
#[test]
fn defer_concurrent_fifo() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

    let courier = Arc::new(Courier::start().unwrap());
    courier.set_defer(true);
    let stop = Arc::new(AtomicBool::new(false));
    let (c2, s2) = (Arc::clone(&courier), Arc::clone(&stop));
    let racer = thread::spawn(move || {
        while !s2.load(Relaxed) {
            let mut drop_sink = c2.carry(Box::new(|_| true));
            let _ = drop_sink(Event::Token(99));
            let _ = drop_sink(Event::Token(100));
            drop(drop_sink);
            c2.set_defer(false);
            c2.set_defer(true);
        }
    });
    let mut chans = Vec::new();
    for i in 0..400u32 {
        let (tx, rx) = mpsc::channel();
        let mut sink = courier.carry(Box::new(move |e| tx.send(e).is_ok()));
        assert!(sink(Event::Token(i * 4)));
        assert!(sink(Event::Token(i * 4 + 1)));
        assert!(sink(Event::Token(i * 4 + 2)));
        assert!(sink(Event::Done(Reason::Stop)));
        chans.push((i, rx));
    }
    stop.store(true, Relaxed);
    racer.join().unwrap();
    courier.flush();
    for (i, rx) in chans {
        let want = [
            Event::Token(i * 4),
            Event::Token(i * 4 + 1),
            Event::Token(i * 4 + 2),
            Event::Done(Reason::Stop),
        ];
        assert!(rx.iter().eq(want), "stream {i} lost or reordered events");
    }
}
