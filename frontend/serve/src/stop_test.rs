use crate::start::spawn_worker;
use crate::stop::{Halt, wait};
use std::cell::Cell;
use std::sync::mpsc::{Receiver, channel};
use std::time::Duration;
use tessera_engine::pulse::PULSE;
use tessera_http::Drain;
use tessera_routes::Fault;

/// Starts an engine that reads an abandoned prompt.
fn reads(step: Duration) -> (Receiver<&'static str>, Receiver<String>) {
    let ((says, steps), (fails, failed)) = (channel(), channel());
    let work = move || loop {
        PULSE.rest(|| ());
        let _ = says.send("begins");
        std::thread::sleep(step);
        let _ = says.send("ends");
    };
    spawn_worker("engine".into(), "m".into(), Fault::default(), fails, work);
    assert_eq!(steps.recv(), Ok("begins"));
    (steps, failed)
}

#[cfg(unix)]
#[test]
fn queues_outlast_steps() {
    unsafe extern "C" {
        fn raise(signal: i32) -> i32;
    }
    let step = Duration::from_millis(300);
    let (steps, failed) = reads(step);
    Drain::catch_stop();
    // SAFETY: `catch_stop` handles this SIGTERM.
    unsafe { raise(15) };
    let seen = Cell::new(Vec::new());
    let close = || {
        seen.set(steps.try_iter().collect());
        Ok(())
    };
    let drain = Drain::default();
    let closed = wait(&drain, &failed, || true, || true, close);
    assert_eq!(closed, Some(Ok(())));
    assert_eq!(seen.take(), ["ends"], "the queues closed inside a step");
    assert!(steps.recv_timeout(2 * step).is_err(), "a step came later");
}

#[test]
fn hung_step_ends_wait() {
    let (_steps, _failed) = reads(Duration::from_secs(3600));
    let halt = Halt::new(Duration::from_millis(200));
    assert!(!halt.ended() && !halt.hangs.get());
    std::thread::sleep(Duration::from_millis(250));
    assert!(halt.ended() && halt.hangs.get());
}
