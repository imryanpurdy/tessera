//! Ends lost waits by the host clock.

use super::P2p;
use std::fs::File;
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tessera_device::resident::Error;
use tessera_engine_comm::Transport;
use tessera_gpukit::device::Device;

#[cfg(test)]
mod watch_test;

/// Kernels mark their long waits and read the stop word.
pub(super) const STOP_DEFINE: &str = "#define P2P_HOST_STOP 1\n";
/// Default longest wait in milliseconds.
pub(super) const STOP_MS: usize = 3000;
/// The kernels' own cap must never end a wait first.
const SLACK: u64 = 256;
/// Where the ranks keep their locks.
const LOCKS: &str = "/dev/shm";
/// Mark words, one for each work group.
const GROUPS: usize = 256;
/// The page word that ends every wait.
const STOP_WORD: usize = GROUPS;
/// Host bytes the card marks.
const PAGE: usize = 4096;
/// Time between two looks at the page.
const TICK: Duration = Duration::from_millis(1);
/// A mark unchanged for this long ended its wait.
const QUIET: Duration = Duration::from_secs(1);
/// Looks between two checks of the other ranks.
const PULSE: u32 = 10;
/// A wait unchanged for this long is told.
const STEADY: Duration = Duration::from_millis(50);
/// Longest wait for the watch's last line.
const LAST: Duration = Duration::from_millis(100);

/// One locked file a rank. A dead process holds none.
struct Pulse {
    mine: File,
    peers: Vec<(usize, File)>,
}

impl Pulse {
    /// Shares the files. `None` when any rank has none.
    fn meet(boot: &mut dyn Transport, dir: &str) -> Result<Option<Self>, Error> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = format!("{dir}/tessera-p2p-{}-{id}", std::process::id());
        let made = File::create_new(&path);
        // A file that was there belongs to someone else.
        let ours = made.is_ok();
        let mine = made.and_then(|f| f.lock().map(|()| f));
        let me = boot.rank() as usize;
        if let Err(e) = &mine {
            eprintln!("rank {me}: {path}: {e}");
        }
        let met = Self::share(boot, mine.as_ref().map_or("", |_| &path));
        if ours {
            let _ = std::fs::remove_file(&path);
        }
        let (all, peers) = met?;
        if let Some(r) = all.iter().position(|v| v != &[1]) {
            eprintln!("rank {me}: no host stop: rank {r} cannot share its lock");
            return Ok(None);
        }
        Ok(mine
            .ok()
            .zip(peers)
            .map(|(mine, peers)| Self { mine, peers }))
    }

    /// Tells `path`. Gives who can share, and the others' files.
    #[expect(clippy::type_complexity, reason = "read once, right above")]
    fn share(
        boot: &mut dyn Transport,
        path: &str,
    ) -> Result<(Vec<Vec<u8>>, Option<Vec<(usize, File)>>), Error> {
        let me = boot.rank() as usize;
        let said = boot.exchange(path.as_bytes())?;
        let others = said.iter().enumerate().filter(|(r, _)| *r != me);
        let open = |(r, p): (usize, &Vec<u8>)| {
            let file = File::open(std::str::from_utf8(p).ok()?).ok()?;
            Some((r, file))
        };
        let peers: Option<Vec<_>> = others.map(open).collect();
        let met = !path.is_empty() && peers.is_some();
        Ok((boot.exchange(&[u8::from(met)])?, peers))
    }

    /// A rank that ended without saying so.
    fn lost(&self) -> Option<usize> {
        let gone = |f: &File| {
            // Only an owner that is gone gives way.
            f.try_lock_shared().is_ok() && {
                let _ = f.unlock();
                f.metadata().is_ok_and(|m| m.len() == 0)
            }
        };
        let mut peers = self.peers.iter();
        peers.find(|(_, f)| gone(f)).map(|(rank, _)| *rank)
    }

    /// Ends this rank without alarming the others.
    fn leave(&self) {
        let _ = self.mine.set_len(1);
    }

    /// Alarms the others at once.
    fn alarm(&self) {
        let _ = self.mine.unlock();
    }
}

/// Messages between the watch and its owner.
#[derive(Default)]
struct Signals {
    /// The owner is done.
    done: AtomicBool,
    /// This rank failed, so the others must stop.
    failed: AtomicBool,
    /// The watch ended this rank's waits.
    halted: AtomicBool,
}

/// One group's last mark.
#[derive(Clone, Copy, Default)]
struct Slot {
    mark: u64,
    /// When the open wait was first and last seen.
    open: Option<(Duration, Duration)>,
}

impl Slot {
    /// Takes a mark. Gives the open wait's age.
    fn look(&mut self, mark: u64, now: Duration) -> Duration {
        // The high half names the flag, the low one counts.
        let same = mark >> 32 == self.mark >> 32 && mark > self.mark;
        if mark != self.mark {
            let first = self.open.filter(|_| same).map_or(now, |(first, _)| first);
            self.open = Some((first, now));
            self.mark = mark;
        }
        self.open = self.open.filter(|(_, seen)| now - *seen <= QUIET);
        self.open
            .map_or(Duration::ZERO, |(first, seen)| seen - first)
    }
}

/// The longest wait of all groups, for the log.
struct Longest {
    age: Duration,
    /// When it last grew.
    at: Duration,
    told: Duration,
}

impl Longest {
    /// Tells waits from a sixteenth of `limit`.
    fn below(limit: Duration) -> Self {
        let (age, told) = (Duration::ZERO, limit / 32);
        Self { age, at: age, told }
    }

    /// Gives a longest wait twice the last one told.
    fn note(&mut self, age: Duration, now: Duration) -> Option<Duration> {
        if age > self.age {
            (self.age, self.at) = (age, now);
        }
        let news = self.age >= self.told * 2 && now - self.at > STEADY;
        news.then(|| {
            self.told = self.age;
            self.age
        })
    }
}

/// Lines for stderr, and an end that closes once written.
fn log() -> (Sender<String>, Receiver<()>) {
    let (lines, taken) = channel::<String>();
    let (open, closed) = channel();
    let write = move || {
        let _open: Sender<()> = open;
        for line in taken {
            let _ = std::io::stderr().write_all(line.as_bytes());
        }
    };
    let named = std::thread::Builder::new().name("p2p-wait-log".into());
    // Without a thread the lines are lost.
    drop(named.spawn(write));
    (lines, closed)
}

/// A pinned page's words, which the card also writes.
struct Page(*const AtomicU64);

// The owner joins the thread before it frees the page.
unsafe impl Send for Page {}

impl Page {
    fn word(&self, at: usize) -> &AtomicU64 {
        assert!(at < PAGE / size_of::<u64>());
        unsafe { &*self.0.add(at) }
    }
}

impl<D: Device> P2p<D> {
    /// Has the host end this rank's waits past `limit`.
    pub(super) fn watch_waits(
        &mut self,
        boot: &mut dyn Transport,
        limit: Duration,
    ) -> Result<(), Error> {
        let watch = Watch::open(&self.ctx, boot, self.fault.device_ptr() + 8, limit)?;
        if watch.pulse.is_some() {
            self.timeout_ticks = self.timeout_ticks.saturating_mul(SLACK);
        }
        self.watch = Some(watch);
        Ok(())
    }
}

/// The page and its reader thread.
pub(super) struct Watch<D: Device> {
    ctx: D,
    host: u64,
    signals: Arc<Signals>,
    pulse: Option<Arc<Pulse>>,
    thread: Option<JoinHandle<()>>,
    /// Closes once the watch's lines are written.
    log: Option<Receiver<()>>,
}

impl<D: Device> Watch<D> {
    /// Every rank ends waits past `limit`, or none does.
    fn open(ctx: &D, boot: &mut dyn Transport, at: u64, limit: Duration) -> Result<Self, Error> {
        let rank = boot.rank();
        let pulse = Pulse::meet(boot, LOCKS)?.map(Arc::new);
        // Kernels mark the page even when nobody reads it.
        let (host, dev) = ctx.pin(PAGE)?;
        unsafe { std::ptr::write_bytes(host as *mut u8, 0, PAGE) };
        let mut watch = Self {
            ctx: ctx.clone(),
            host,
            signals: Arc::default(),
            pulse,
            thread: None,
            log: None,
        };
        ctx.upload(at, &dev.to_ne_bytes())?;
        ctx.finish()?;
        if let Some(pulse) = watch.pulse.clone() {
            let (page, signals) = (Page(host as *const AtomicU64), watch.signals.clone());
            let named = std::thread::Builder::new().name("p2p-wait-watch".into());
            let (lines, closed) = log();
            watch.log = Some(closed);
            let thread = named.spawn(move || run(&page, &signals, rank, &pulse, limit, &lines));
            watch.thread = Some(thread.map_err(|e| D::error(format!("wait watch: {e}")))?);
            let ms = limit.as_millis();
            eprintln!("rank {rank}: the host ends p2p waits after {ms} ms");
        }
        Ok(watch)
    }

    /// This rank failed a sum. Frees the others.
    fn fail(&self) {
        self.signals.failed.store(true, Ordering::Release);
        if let Some(pulse) = &self.pulse {
            pulse.alarm();
        }
    }

    /// Whether any rank dropped the step, this one when `failed`.
    pub(super) fn ended(&self, failed: bool) -> bool {
        // The locks know before the thread looks again.
        let lost = |p: &Arc<Pulse>| p.lost().is_some();
        let ended = failed
            || self.signals.halted.load(Ordering::Acquire)
            || self.pulse.as_ref().is_some_and(lost);
        if ended {
            self.fail();
        }
        ended
    }
}

impl<D: Device> Drop for Watch<D> {
    fn drop(&mut self) {
        let idle = self.ctx.finish().is_ok();
        if !idle || std::thread::panicking() {
            self.fail();
        }
        self.signals.done.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        if let Some(log) = self.log.take() {
            let _ = log.recv_timeout(LAST);
        }
        // A lost card may still hold the page.
        if idle {
            self.ctx.unpin(self.host);
        }
    }
}

/// Looks at the page until told to end. Never writes.
fn run(
    page: &Page,
    signals: &Signals,
    rank: u32,
    pulse: &Pulse,
    limit: Duration,
    lines: &Sender<String>,
) {
    let say = |what: String| drop(lines.send(format!("rank {rank}: {what}\n")));
    let (start, mut slots) = (Instant::now(), [Slot::default(); GROUPS]);
    let mut longest = Longest::below(limit);
    let mut looks = 0u32;
    while !signals.done.load(Ordering::Acquire) {
        let now = start.elapsed();
        let mut age = Duration::ZERO;
        for (group, slot) in slots.iter_mut().enumerate() {
            age = age.max(slot.look(page.word(group).load(Ordering::Relaxed), now));
        }
        if let Some(age) = longest.note(age, now) {
            let ms = age.as_millis();
            say(format!("longest wait for another card so far {ms} ms"));
        }
        looks = looks.wrapping_add(1);
        let lost = || looks.is_multiple_of(PULSE).then(|| pulse.lost()).flatten();
        let why = if signals.failed.load(Ordering::Acquire) {
            Some("this rank failed".into())
        } else if age >= limit {
            Some(format!("a wait passed {} ms", limit.as_millis()))
        } else {
            lost().map(|r| format!("rank {r} is gone"))
        };
        if let Some(why) = why {
            // The others must know before this wait ends.
            pulse.alarm();
            signals.halted.store(true, Ordering::Release);
            page.word(STOP_WORD).store(1, Ordering::Release);
            say(format!("sums end here: {why}"));
            return;
        }
        std::thread::sleep(TICK);
    }
    if !signals.failed.load(Ordering::Acquire) {
        pulse.leave();
    }
}
