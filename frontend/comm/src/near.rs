//! Opens shared memory for rounds of ranks on one box.

use std::fs::OpenOptions;
use std::io::{ErrorKind, Write};
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tessera_engine::comm::{Board, Error, Mapped, Transport};
use tessera_engine::kv::file_at::file_id;

/// Files here never reach a disk.
const DIR: &str = "/dev/shm";

/// A file's device and inode, where the platform has them.
type FileId = Option<(u64, u64)>;

/// Whether a rank wants a board, then rank 0's file.
type Offer = (bool, Option<(PathBuf, FileId)>);

/// A board's path, removed once every rank opened it.
struct Named(PathBuf);

impl Drop for Named {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn options() -> OpenOptions {
    let mut options = OpenOptions::new();
    options.read(true).write(true);
    #[cfg(unix)]
    options.mode(0o600);
    options
}

/// A new file of `room` zeros in `dir`.
fn create(dir: &Path, room: usize) -> Result<(Named, FileId), Error> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    loop {
        let seq = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!("tessera-board-{}-{seq}", std::process::id()));
        let mut file = match options().create_new(true).open(&path) {
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            opened => opened?,
        };
        let named = Named(path);
        // Writes fail on a full tmpfs. Touching holes would crash.
        file.write_all(&vec![0; room])?;
        return Ok((named, file_id(&file.metadata()?)));
    }
}

/// Rank 0's file, unless this rank sees another one there.
fn open(offer: &Offer, room: usize) -> Result<Mapped, Error> {
    let absent = || Error::Fit("rank 0 has no board".into());
    let (path, id) = offer.1.as_ref().ok_or_else(absent)?;
    let file = options().open(path)?;
    let seen = file.metadata()?;
    if file_id(&seen) != *id || seen.len() != room as u64 {
        return Err(Error::Fit("another file has the board's name".into()));
    }
    Mapped::over(file, room)
}

fn decode(rank: usize, bytes: &[u8]) -> Result<Offer, Error> {
    serde_json::from_slice(bytes).map_err(|e| Error::Fit(format!("rank {rank}'s offer: {e}")))
}

/// `met` over shared memory, if every rank can and `spin`s.
pub fn near(met: Box<dyn Transport>, spin: Option<Duration>) -> Result<Box<dyn Transport>, Error> {
    near_in(Path::new(DIR), met, spin)
}

pub(crate) fn near_in(
    dir: &Path,
    mut met: Box<dyn Transport>,
    spin: Option<Duration>,
) -> Result<Box<dyn Transport>, Error> {
    let (rank, room) = (met.rank(), Board::room(met.ranks()));
    let refused = |e: Error| eprintln!("rank {rank}: no shared memory for rounds: {e}");
    let made = match spin.is_some() && rank == 0 {
        true => create(dir, room).map_err(refused).ok(),
        false => None,
    };
    let file = made.as_ref().map(|(named, id)| (named.0.clone(), *id));
    let mine: Offer = (spin.is_some(), file);
    let said = met.exchange(&serde_json::to_vec(&mine).map_err(std::io::Error::from)?)?;
    let offers: Vec<Offer> = said
        .iter()
        .enumerate()
        .map(|(r, bytes)| decode(r, bytes))
        .collect::<Result<_, _>>()?;
    if !offers.iter().all(|o| o.0) || offers[0].1.is_none() {
        return Ok(met);
    }
    let map = open(&offers[0], room).map_err(refused);
    let opened = met.exchange(&[u8::from(map.is_ok())])?;
    drop(made);
    match (map, spin) {
        (Ok(map), Some(spin)) if opened.iter().all(|o| o == &[1]) => {
            if rank == 0 {
                eprintln!("rank 0: rounds between ranks over shared memory");
            }
            Ok(Box::new(Board::over(map, met, spin)?))
        }
        _ => Ok(met),
    }
}
