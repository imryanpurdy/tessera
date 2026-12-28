use crate::board::{Fate, Meeting};
use crate::comm_test::{connected, rounds, sized};
use crate::*;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Duration;

/// Longer than any test runs.
const LONG: Duration = Duration::from_secs(600);

/// TCP that tells when a rank goes there.
struct Told(Sockets, Sender<u32>);

impl Transport for Told {
    fn rank(&self) -> u32 {
        self.0.rank()
    }

    fn ranks(&self) -> u32 {
        self.0.ranks()
    }

    fn exchange(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, Error> {
        let _ = self.1.send(self.0.rank());
        self.0.exchange(mine)
    }
}

/// `n` ranks over one shared file, and their TCP rounds.
fn boards(name: &str, n: usize, spin: Duration) -> (Vec<Board<Told>>, Receiver<u32>) {
    let file = sized(name, Board::room(n as u32));
    let (tell, told) = channel();
    let over = |(r, peers)| {
        let map = Mapped::over(file.try_clone().unwrap(), Board::room(n as u32)).unwrap();
        let slow = Told(Sockets::over(r as u32, peers).unwrap(), tell.clone());
        Board::over(map, slow, spin).unwrap()
    };
    let ranks = connected(n).into_iter().enumerate().map(over).collect();
    (ranks, told)
}

/// The bytes `rank` sends in `round`, some too long.
fn sent(rank: usize, round: usize) -> Vec<u8> {
    let len = match (rank + round) % 7 {
        0 => 0,
        1 => 4096 - 8,
        2 if round.is_multiple_of(5) => 4096 - 7,
        3 if round.is_multiple_of(9) => 70_000,
        k => k * 11 + rank,
    };
    (0..len)
        .map(|i| (i * 31 + rank * 7 + round) as u8)
        .collect()
}

/// Ranks that come in time never use the other transport.
#[test]
fn board_exchange() {
    let (ranks, told) = boards("board", 3, LONG);
    rounds(ranks);
    assert_eq!(told.iter().count(), 0);
}

#[test]
fn board_wants_its_room() {
    let map = Mapped::over(sized("board-small", 4096), 4096).unwrap();
    let slow = Sockets::over(0, connected(2).remove(0)).unwrap();
    assert!(matches!(Board::over(map, slow, LONG), Err(Error::Fit(_))));
}

/// The first decision stands, whoever is late.
#[test]
fn board_decides_once() {
    let word = AtomicU64::new(0);
    // One word serves many rounds, and their number may wrap.
    for round in [1, 5, (1 << 31) + 1, u64::MAX - 1] {
        let all = Meeting {
            word: &word,
            round,
            ranks: 3,
        };
        assert_eq!([all.come(), all.come()], [Fate::Open; 2]);
        assert_eq!(all.look(), Fate::Open);
        assert_eq!(all.come(), Fate::Posted);
        // A tired rank just missed the last post.
        assert_eq!([all.slow(), all.look()], [Fate::Posted; 2]);
        let tired = Meeting {
            round: round.wrapping_add(2),
            ..all
        };
        assert_eq!(tired.come(), Fate::Open);
        assert_eq!([tired.slow(), tired.look()], [Fate::Slow; 2]);
        assert_eq!([tired.come(), tired.come()], [Fate::Slow; 2]);
    }
}

/// Late ranks, long posts, and ranks that leave when done.
#[test]
fn board_mixes_rounds() {
    const RANKS: usize = 4;
    const ROUNDS: usize = 40;
    let (mut slow, late) = (0, AtomicUsize::new(0));
    for life in 0..40 {
        let (ranks, told) = boards("board-mixed", RANKS, Duration::from_micros(60));
        std::thread::scope(|s| {
            for mut board in ranks {
                let late = &late;
                s.spawn(move || {
                    let me = board.rank() as usize;
                    for round in life..life + ROUNDS {
                        if (round + me).is_multiple_of(5) {
                            let us = late.fetch_add(17, Relaxed) % 120;
                            std::thread::sleep(Duration::from_micros(us as u64));
                        }
                        let want: Vec<_> = (0..RANKS).map(|r| sent(r, round)).collect();
                        assert_eq!(board.exchange(&sent(me, round)).unwrap(), want);
                    }
                });
            }
        });
        slow += told.iter().count();
    }
    // Ranks agree: all of them go to TCP, or none.
    assert!(slow.is_multiple_of(RANKS) && slow > 0, "{slow}");
}

/// A rank that waits long sleeps in the other transport.
#[test]
fn board_sleeps_when_idle() {
    let (mut ranks, told) = boards("board-quiet", 2, Duration::from_millis(1));
    let (mut last, mut first) = (ranks.pop().unwrap(), ranks.pop().unwrap());
    let waits = std::thread::scope(|s| {
        s.spawn(move || assert_eq!(first.exchange(&[7]).unwrap(), [[7], [8]]));
        let waits = told.recv_timeout(Duration::from_secs(4));
        // Rank 0 may still spin. This frees it.
        assert_eq!(last.exchange(&[8]).unwrap(), [[7], [8]]);
        waits
    });
    assert_eq!(waits, Ok(0), "rank 0 never went to sleep");
}

/// Ranks notice a peer that left before its post.
#[test]
fn board_notices_a_lost_rank() {
    let (mut ranks, _told) = boards("board-lost", 3, Duration::from_millis(1));
    drop(ranks.pop());
    std::thread::scope(|s| {
        for mut board in ranks {
            s.spawn(move || {
                let gone = board.exchange(&[1]);
                assert!(matches!(gone, Err(Error::Io(_))), "{gone:?}");
                let later = board.exchange(&[1]);
                assert!(matches!(later, Err(Error::Link(_))), "{later:?}");
            });
        }
    });
}
