//! The host's clock ends a lost wait on every rank.

use super::*;
use crate::p2p::agree::agree_test::together;
use std::process::{Command, Stdio};

/// Marks a wait for `flag` in group 3 while `on`.
fn count(words: &[AtomicU64], flag: u64, on: impl Fn(u64) -> bool) {
    for look in (1..).take_while(|&look| on(look)) {
        assert!(look < 20_000, "no stop");
        words[3].store(flag << 32 | look, Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn blank() -> Vec<AtomicU64> {
    (0..PAGE / 8).map(|_| AtomicU64::new(0)).collect()
}

#[test]
fn slot_ages_one_wait() {
    let (mut slot, ms) = (Slot::default(), Duration::from_millis);
    for i in 0..=90 {
        assert_eq!(slot.look(7 << 32 | (i + 1), ms(i)), ms(i));
    }
    // An ended wait does not age, then closes.
    assert_eq!(slot.look(7 << 32 | 91, ms(900)), ms(90));
    assert_eq!(slot.look(7 << 32 | 91, ms(1200)), ms(0));
    // Another flag or a lower count is a new wait.
    for (mark, at, age) in [(92, 1300, 0), (95, 1310, 10), (4, 1320, 0), (9, 1325, 5)] {
        assert_eq!(slot.look(7 << 32 | mark, ms(at)), ms(age));
    }
    assert_eq!(slot.look(8 << 32 | 10, ms(1326)), ms(0));
}

#[test]
fn longest_wait_told() {
    let ms = Duration::from_millis;
    let mut longest = Longest::below(ms(500));
    // Told after its end, and only when twice as long.
    for (age, at, told) in [
        (30, 30, None),
        (0, 90, None),
        (20, 120, None),
        (40, 140, None),
        (40, 190, None),
        (0, 191, Some(40)),
        (0, 300, None),
        (79, 400, None),
        (0, 500, None),
        (80, 600, None),
        (90, 610, None),
        (0, 661, Some(90)),
        (0, 800, None),
    ] {
        assert_eq!(longest.note(ms(age), ms(at)), told.map(ms), "at {at} ms");
    }
}

#[test]
fn lost_wait_alarms_peers() {
    let meet = |dirs| together(dirs, |boot, dir| Pulse::meet(boot, dir).unwrap());
    let all = meet([LOCKS; 3]);
    let [Some(waiting), Some(peer), Some(done)] = &all[..] else {
        panic!("three ranks share locks");
    };
    let words = blank();
    let (page, signals) = (Page(words.as_ptr()), Signals::default());
    done.leave();
    assert_eq!((waiting.lost(), peer.lost()), (None, None));
    std::thread::scope(|scope| {
        let (watch, ms) = (&signals, Duration::from_millis);
        scope.spawn(move || run(&page, watch, 0, waiting, ms(100), &log().0));
        count(&words, 9, |_| words[STOP_WORD].load(Ordering::Acquire) == 0);
    });
    assert!(signals.halted.load(Ordering::Acquire));
    assert_eq!((peer.lost(), done.lost()), (Some(0), Some(0)));
    // One rank without a lock switches all off.
    let off = meet([LOCKS, "/no/such/place", LOCKS]);
    assert!(off.iter().all(Option::is_none));
}

/// A first wait ends and is told, the second stops.
fn told_then_stopped() {
    let ms = Duration::from_millis;
    let all = together([LOCKS; 2], |boot, dir| Pulse::meet(boot, dir).unwrap());
    let [Some(mine), Some(_peer)] = &all[..] else {
        panic!("two ranks share locks");
    };
    let words = blank();
    let (page, signals) = (Page(words.as_ptr()), Signals::default());
    std::thread::scope(|scope| {
        let watch = &signals;
        scope.spawn(move || run(&page, watch, 0, mine, ms(200), &log().0));
        count(&words, 1, |look| look < 50);
        std::thread::sleep(ms(150));
        count(&words, 2, |_| words[STOP_WORD].load(Ordering::Acquire) == 0);
    });
    assert!(signals.halted.load(Ordering::Acquire));
}

/// The watch goes on when its log fills or closes.
#[test]
fn stuck_log_stops_waits() {
    const HERE: &str = "p2p::watch::watch_test::stuck_log_stops_waits";
    const CHILD: &str = "stuck_log_child";
    if std::env::args().any(|a| a == CHILD) {
        return told_then_stopped();
    }
    for full in [true, false] {
        let (read, mut write) = std::io::pipe().unwrap();
        let read = full.then_some(read);
        let mut test = Command::new(std::env::current_exe().unwrap());
        test.args(["--exact", HERE, "--skip", CHILD]);
        test.stdout(Stdio::piped())
            .stderr(write.try_clone().unwrap());
        // Nobody reads, so this fills the pipe and waits.
        let fill = std::thread::spawn(move || while write.write_all(&[b'.'; 4096]).is_ok() {});
        let mut child = test.spawn().unwrap();
        let end = Instant::now() + Duration::from_secs(20);
        while child.try_wait().unwrap().is_none() && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(10));
        }
        let _ = child.kill();
        let said = child.wait_with_output().unwrap().stdout;
        drop(read);
        fill.join().unwrap();
        let said = String::from_utf8_lossy(&said);
        assert!(said.contains("1 passed"), "full: {full}: {said}");
    }
}
