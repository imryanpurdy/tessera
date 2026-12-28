//! Small rounds between ranks of one box, over shared memory.

use crate::shm::Mapped;
use crate::{Error, Transport};
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed};
use std::time::{Duration, Instant};

/// Bytes of one post: its length, then its payload.
const POST: usize = 4096;
const HEAD: usize = 8;
/// Looks at a round between two looks at the clock.
const LOOKS: u32 = 128;

/// Set in a round that crosses the other transport.
const SLOW: u64 = 1 << 32;
/// One round, above `SLOW`. Below it, the ranks that came.
const ROUND: u64 = SLOW << 1;

/// How the ranks finish a round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fate {
    /// Ranks are missing.
    Open,
    /// Every rank posted. The posts hold the round.
    Posted,
    /// The round crosses the other transport.
    Slow,
}

/// One round's word. The first decision on it stands.
#[derive(Clone, Copy)]
pub(crate) struct Meeting<'a> {
    pub word: &'a AtomicU64,
    pub round: u64,
    pub ranks: u32,
}

impl Meeting<'_> {
    fn fate(&self, state: u64) -> Fate {
        match (state & SLOW != 0, state as u32 == self.ranks) {
            (true, _) => Fate::Slow,
            (false, true) => Fate::Posted,
            (false, false) => Fate::Open,
        }
    }

    /// Counts this rank in.
    pub(crate) fn come(&self) -> Fate {
        self.add(1)
    }

    /// Moves an open round to the other transport.
    pub(crate) fn slow(&self) -> Fate {
        self.add(SLOW)
    }

    /// The round so far, for a rank that came.
    pub(crate) fn look(&self) -> Fate {
        self.fate(self.word.load(Acquire))
    }

    fn add(&self, what: u64) -> Fate {
        let fresh = self.round.wrapping_mul(ROUND);
        let mut old = self.word.load(Acquire);
        loop {
            // The first rank to come finds an older round.
            let state = if old ^ fresh < ROUND { old } else { fresh };
            let fate = self.fate(state);
            if fate != Fate::Open {
                return fate;
            }
            let new = state + what;
            match self.word.compare_exchange_weak(old, new, AcqRel, Acquire) {
                Ok(_) => return self.fate(new),
                Err(now) => old = now,
            }
        }
    }
}

/// Ranks post short rounds in shared memory, others over `slow`.
pub struct Board<S> {
    map: Mapped,
    slow: S,
    /// Ranks that waited this long sleep in `slow`.
    spin: Duration,
    rank: usize,
    ranks: u32,
    round: u64,
    /// An exchange failed. Ranks must start again.
    broken: bool,
}

impl Board<()> {
    /// The mapping size `ranks` need: two words, then the posts.
    pub fn room(ranks: u32) -> usize {
        (1 + 2 * ranks as usize) * POST
    }
}

impl<S: Transport> Board<S> {
    /// Over `map`, zeroed, `room` long and shared by `slow`'s ranks.
    pub fn over(map: Mapped, slow: S, spin: Duration) -> Result<Self, Error> {
        let (rank, ranks) = (slow.rank() as usize, slow.ranks());
        if map.len() != Board::room(ranks) {
            let what = format!("a {} byte board for {ranks} ranks", map.len());
            return Err(Error::Fit(what));
        }
        Ok(Self {
            map,
            slow,
            spin,
            rank,
            ranks,
            round: 0,
            broken: false,
        })
    }

    /// This round's word. Two words take turns, as posts do.
    fn meeting(&self) -> Meeting<'_> {
        Meeting {
            word: self.map.word((self.round % 2) as usize * (POST / 2)),
            round: self.round,
            ranks: self.ranks,
        }
    }

    /// Where `rank` posts this round.
    fn at(&self, rank: usize) -> usize {
        (1 + 2 * rank + (self.round % 2) as usize) * POST
    }

    /// Writes this rank's post. Others read it once all came.
    fn post(&self, mine: &[u8]) {
        let at = self.at(self.rank);
        // SAFETY: only this rank writes here, and the bytes fit.
        unsafe {
            let to = self.map.base().add(at + HEAD);
            std::ptr::copy_nonoverlapping(mine.as_ptr(), to, mine.len());
        }
        let len = self.map.word(at);
        len.store(mine.len() as u64, Relaxed);
    }

    /// Spins until the round is decided, for `spin` at most.
    fn wait(&self) -> Fate {
        let (meeting, since) = (self.meeting(), Instant::now());
        loop {
            for _ in 0..LOOKS {
                let fate = meeting.look();
                if fate != Fate::Open {
                    return fate;
                }
                std::hint::spin_loop();
            }
            if since.elapsed() >= self.spin {
                return meeting.slow();
            }
        }
    }

    /// `rank`'s post of a round that every rank posted.
    fn read(&self, rank: usize) -> Result<Vec<u8>, Error> {
        let at = self.at(rank);
        let len = self.map.word(at).load(Relaxed);
        if len > (POST - HEAD) as u64 {
            return Err(Error::Link(format!("rank {rank} posted {len} bytes")));
        }
        let mut out = vec![0u8; len as usize];
        // SAFETY: the post stands until the next round is over.
        unsafe {
            let from = self.map.base().add(at + HEAD);
            std::ptr::copy_nonoverlapping(from, out.as_mut_ptr(), out.len());
        }
        Ok(out)
    }

    fn turn(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, Error> {
        self.round = self.round.wrapping_add(1);
        let mut fate = if mine.len() <= POST - HEAD {
            self.post(mine);
            self.meeting().come()
        } else {
            self.meeting().slow()
        };
        if fate == Fate::Open {
            fate = self.wait();
        }
        match fate {
            Fate::Slow => self.slow.exchange(mine),
            _ => (0..self.ranks as usize).map(|r| self.read(r)).collect(),
        }
    }
}

impl<S: Transport> Transport for Board<S> {
    fn rank(&self) -> u32 {
        self.rank as u32
    }

    fn ranks(&self) -> u32 {
        self.ranks
    }

    fn max_exchange(&self) -> Option<usize> {
        self.slow.max_exchange()
    }

    fn exchange(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, Error> {
        if self.broken {
            return Err(Error::Link("an earlier exchange failed".into()));
        }
        let out = self.turn(mine);
        self.broken = out.is_err();
        out
    }
}
