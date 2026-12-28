use crate::near::near_in;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use tessera_engine::comm::{Error, Sockets, Transport};
use tessera_testkit::{TCP_TIMEOUT, tcp_pair};

/// The file a rank finds under the board's name.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Finds {
    It,
    Nothing,
    Another,
}

/// TCP that counts its rounds. The first brings the file.
struct Counted {
    tcp: Sockets,
    rounds: Arc<AtomicUsize>,
    finds: Finds,
}

impl Transport for Counted {
    fn rank(&self) -> u32 {
        self.tcp.rank()
    }

    fn ranks(&self) -> u32 {
        self.tcp.ranks()
    }

    fn exchange(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, Error> {
        let first = self.rounds.fetch_add(1, Relaxed) == 0;
        let mut said = self.tcp.exchange(mine)?;
        if first && self.finds != Finds::It {
            type Offer = (bool, Option<(PathBuf, Option<(u64, u64)>)>);
            let mut offer: Offer = serde_json::from_slice(&said[0]).unwrap();
            let path = &mut offer.1.as_mut().unwrap().0;
            let other = path.with_extension("other");
            if self.finds == Finds::Another {
                std::fs::copy(&*path, &other)?;
            }
            *path = other;
            said[0] = serde_json::to_vec(&offer).unwrap();
        }
        Ok(said)
    }
}

/// `n` ranks connected on loopback.
fn ranks(n: usize) -> Vec<Sockets> {
    let mut peers: Vec<Vec<_>> = (0..n).map(|_| (0..n).map(|_| None).collect()).collect();
    for (a, b) in (0..n).flat_map(|b| (0..b).map(move |a| (a, b))) {
        let (caller, answer) = tcp_pair().unwrap();
        (peers[a][b], peers[b][a]) = (Some(caller), Some(answer));
    }
    let over = |(r, p)| Sockets::over(r as u32, p).unwrap();
    peers.into_iter().enumerate().map(over).collect()
}

/// Rounds of `meets`, and how many need TCP.
const ROUNDS: usize = 6;
const LONG: usize = 2;

/// How many rounds each of three ranks has over TCP.
fn meets(dir: &Path, wants: [bool; 3], finds: Finds) -> Vec<usize> {
    std::thread::scope(|s| {
        let ranks = ranks(3).into_iter().zip(wants).map(|(tcp, want)| {
            s.spawn(move || {
                let (me, rounds) = (tcp.rank() as u8, Arc::new(AtomicUsize::new(0)));
                let counted = Counted {
                    tcp,
                    rounds: rounds.clone(),
                    finds: if me == 1 { finds } else { Finds::It },
                };
                let spin = want.then_some(TCP_TIMEOUT);
                let mut met = near_in(dir, Box::new(counted), spin).unwrap();
                let joined = rounds.load(Relaxed);
                for len in [0, 1, 4086, 4087, 100_000, 7] {
                    let sent = |r: u8| vec![r + 1; len + r as usize];
                    let got = met.exchange(&sent(me)).unwrap();
                    assert_eq!(got, [sent(0), sent(1), sent(2)]);
                }
                rounds.load(Relaxed) - joined
            })
        });
        let ranks: Vec<_> = ranks.collect();
        ranks.into_iter().map(|t| t.join().unwrap()).collect()
    })
}

/// A new directory for boards.
fn fresh(name: &str) -> PathBuf {
    let dir = tessera_testkit::scratch(&format!("{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The files left in `dir`.
fn left(dir: &Path) -> usize {
    std::fs::read_dir(dir).unwrap().count()
}

#[test]
fn near_opens_and_removes_its_file() {
    let dir = fresh("near");
    // Other systems stay on TCP.
    let tcp = if cfg!(unix) { LONG } else { ROUNDS };
    assert_eq!(meets(&dir, [true; 3], Finds::It), [tcp; 3]);
    assert_eq!(left(&dir), 0);
}

/// A rank's no or a missing directory keeps TCP.
#[test]
fn near_falls_back_to_tcp() {
    let dir = fresh("near-no");
    for wants in [[false; 3], [true, false, true], [false, true, true]] {
        assert_eq!(meets(&dir, wants, Finds::It), [ROUNDS; 3]);
        assert_eq!(left(&dir), 0);
    }
    let absent = dir.join("absent");
    assert_eq!(meets(&absent, [true; 3], Finds::It), [ROUNDS; 3]);
}

/// One rank without the file keeps all on TCP.
#[test]
fn near_needs_every_rank() {
    let dir = fresh("near-one");
    for (finds, copies) in [(Finds::Nothing, 0), (Finds::Another, 1)] {
        assert_eq!(meets(&dir, [true; 3], finds), [ROUNDS; 3], "{finds:?}");
        assert_eq!(left(&dir), copies);
    }
    std::fs::remove_dir_all(dir).unwrap();
}
