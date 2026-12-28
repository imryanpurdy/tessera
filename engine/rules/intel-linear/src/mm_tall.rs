//! Matmul tiles of 16 to 64 rows for prompts.

use crate::mm::{COMMON, SOURCE as STAGED};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use tessera_lower::{Backend, Shape, Source};

/// Decoding, any-scale and store helpers of the tiles.
const PARTS: &str = include_str!("mm_tall_parts.kernel");
const SOURCE: &str = include_str!("mm_tall.kernel");
const MOVES: &str = include_str!("mm_moves.kernel");
/// Rows of a thread, in the tile knobs' order.
pub(crate) const TILES: [usize; 3] = [64, 32, 16];
/// Outputs of a thread.
pub(crate) const OUTS: usize = 16;
/// Inputs of one step.
const STEP: usize = 128;
const CORES: usize = 32;
/// Vector engines of a core, with four such threads each.
const ENGINES: usize = 8;
/// Threads of 256 registers per core.
pub(crate) const CORE_THREADS: usize = 4 * ENGINES;

/// The work of a thread with 256 registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Feed {
    pub bf16: bool,
    /// Steps they prefetch.
    pub ahead: usize,
    /// Blocks of 32 inputs `x` is asked for early instead.
    pub lead: usize,
    /// One of `TILES`.
    pub rows: usize,
    /// Decodes MXFP8 by register moves.
    pub moves: bool,
}

/// A work-group of `gm` thread rows by `gn` thread columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Direct {
    pub gm: usize,
    pub gn: usize,
    pub groups: usize,
    pub feed: Feed,
}

impl Direct {
    pub fn name(self) -> &'static str {
        if self.feed.bf16 {
            "intel_mm_bf16_tall"
        } else {
            "intel_mm_mxfp8_tall"
        }
    }

    /// Work items of one group.
    pub fn threads(self) -> usize {
        self.gm * self.gn * OUTS
    }

    pub fn shape(self) -> Shape {
        Shape::grid((self.groups, 1), self.threads())
    }

    /// Work items of the launch.
    pub fn total(self) -> usize {
        self.groups * self.threads()
    }
}

/// Limits of a launch, from a weight form's knobs.
pub(crate) struct Choice {
    pub bf16: bool,
    /// Fewest rows, or 0 for none.
    pub min_m: usize,
    pub ahead: usize,
    pub lead: usize,
    /// Whether low tiles ask by blocks too.
    pub lead_low: bool,
    /// A place in `TILES`. Past the last: the fastest.
    pub tile: usize,
    /// Whether 64 rows decode by register moves.
    pub moves: bool,
    /// Threads of the largest group.
    pub most: usize,
    /// Whether groups follow the card's times of a round.
    pub timed: bool,
}

impl Choice {
    /// Groups for `m` rows of `n` outputs, where tiles fit.
    pub fn site(&self, [m, n, k]: [usize; 3]) -> Option<Direct> {
        // Block writes need 64-byte rows of whole 16 bytes.
        let wide = n >= 2 * OUTS && n.is_multiple_of(OUTS);
        let deep = k >= STEP && k.is_multiple_of(STEP / 2);
        let many = self.min_m > 0 && m >= self.min_m && m > TILES[0] / 4;
        if !(many && wide && deep) {
            return None;
        }
        // The card's times choose among several tiles.
        let timed = self.timed || self.tile >= TILES.len();
        let tiles = TILES.get(self.tile..=self.tile).unwrap_or(&TILES);
        let cuts = tiles
            .iter()
            .flat_map(|&rows| cuts([m, n], self.feed(rows, k), self.most, timed));
        cuts.min_by_key(|(cost, _)| *cost).map(|(_, cut)| cut)
    }

    fn feed(&self, rows: usize, k: usize) -> Feed {
        // Beside loads of single rows the full tile spills.
        let room = k.is_multiple_of(4 * STEP);
        // Half steps always load without asking first.
        let early = k.is_multiple_of(STEP) && (rows == TILES[0] || self.lead_low);
        Feed {
            bf16: self.bf16,
            ahead: self.ahead,
            lead: if early { self.lead } else { 0 },
            rows,
            moves: !self.bf16 && (rows < TILES[0] || self.moves && room),
        }
    }
}

/// Core time of `groups` with `size` threads each.
fn rounds(groups: usize, size: usize, round: impl Fn(usize) -> usize) -> usize {
    let wave = CORE_THREADS / size;
    groups / wave * round(wave * size) + round(groups % wave * size)
}

/// Tile times of a round, with threads that never overlap.
fn even(threads: usize) -> usize {
    threads.div_ceil(ENGINES)
}

/// Microseconds of rounds with 8, 16, 24 and 32 threads.
fn times(feed: Feed) -> [usize; 4] {
    // Low tiles finish sooner where few threads run.
    match (feed.rows, feed.lead) {
        (64, 0) => [34, 38, 58, 60],
        (64, _) => [32, 38, 48, 51],
        (32, _) => [21, 24, 29, 34],
        _ => [19, 20, 23, 27],
    }
}

/// A round's time in eighths of a microsecond.
fn round_time(feed: Feed, threads: usize) -> usize {
    let times = times(feed);
    // Each of the first threads has an engine to itself.
    let at = |eights: usize| times[eights.clamp(1, 4) - 1];
    let (full, part) = (threads / ENGINES, threads % ENGINES);
    let us = at(full) * (ENGINES - part) + at(full + 1) * part;
    us * usize::from(threads > 0)
}

/// Threads of the groups that `timed` was measured with.
const GROUPS: [usize; 7] = [8, 9, 12, 16, 18, 24, 32];

/// Groups of `size` threads a core gets at once.
fn batch(groups: usize, size: usize) -> usize {
    let fits = |batch: &usize| groups / batch >= CORES && batch * size <= CORE_THREADS;
    [8, 4, 2].into_iter().find(fits).unwrap_or(1)
}

/// Every group shape, with its busiest core's time and loads.
fn cuts(
    [m, n]: [usize; 2],
    feed: Feed,
    most: usize,
    timed: bool,
) -> impl Iterator<Item = ((usize, usize), Direct)> {
    let (tm, tn) = (m.div_ceil(feed.rows), n.div_ceil(OUTS));
    let shapes = [1, 2, 4, 8].into_iter().flat_map(move |gm| {
        let widest = most.min(CORE_THREADS) / gm;
        (1..=widest).map(move |gn| (gm, gn))
    });
    let measured =
        move |(gm, gn): &(usize, usize)| !timed || most < GROUPS[0] || GROUPS.contains(&(gm * gn));
    let row = if feed.bf16 { 2 * STEP } else { STEP / 32 * 33 };
    shapes.filter(measured).map(move |(gm, gn)| {
        let groups = tm.div_ceil(gm) * tn.div_ceil(gn);
        let core = if timed {
            let batch = batch(groups, gm * gn);
            let units = groups.div_ceil(batch).div_ceil(CORES);
            rounds(units, batch * gm * gn, |threads| round_time(feed, threads))
        } else {
            rounds(groups.div_ceil(CORES), gm * gn, even)
        };
        // Threads of a group share the bytes of a step.
        let bytes = gm * feed.rows * 2 * STEP + gn * OUTS * row;
        let cut = Direct {
            gm,
            gn,
            groups,
            feed,
        };
        ((core, bytes * 1024 / (gm * gn)), cut)
    })
}

/// Depth form, output form, epilogue and feed of a text.
type Key = (bool, bool, bool, u32, Feed);

/// Kernel text for one depth, output form and epilogue.
pub(crate) fn source(k: usize, y_bf16: bool, mode: u32, feed: Feed) -> Source {
    static CACHE: OnceLock<Mutex<HashMap<Key, (&'static str, &'static str)>>> = OnceLock::new();
    let Feed {
        bf16,
        ahead,
        lead,
        rows,
        moves,
    } = feed;
    // Half a step at the end shifts odd outputs.
    let halved = !bf16 && !k.is_multiple_of(STEP);
    // Block reads need a row pitch of whole 16 bytes.
    let flat = !bf16 && !k.is_multiple_of(4 * STEP);
    let (ahead, lead) = match (halved, bf16) {
        (true, _) => (0, 0),
        // A turn of bf16 weights takes 48 inputs.
        (_, true) => (2 * ahead, 0),
        _ if lead > 0 => (0, lead),
        _ => (ahead, 0),
    };
    let map = CACHE.get_or_init(Mutex::default);
    let mut texts = map.lock().unwrap_or_else(|e| e.into_inner());
    let fed = Feed {
        ahead,
        lead,
        ..feed
    };
    let key = (halved, flat, y_bf16, mode, fed);
    let (text, entry) = *texts.entry(key).or_insert_with(|| {
        let on = |set: bool, line: &'static str| if set { line } else { "" };
        let height = match rows {
            64 => String::new(),
            _ => rows.to_string(),
        };
        let entry = format!(
            "intel_mm_{}_tall{height}{}{}_{}_e{mode}",
            if bf16 { "bf16" } else { "mxfp8" },
            on(moves, "_moves"),
            match (halved, flat) {
                (true, _) => "_half",
                (_, true) => "_flat",
                _ => "",
            },
            if y_bf16 { "a" } else { "x" },
        );
        let text = format!(
            "#define MM_DIRECT 1\n#define X_BF16 1\n{}{}{}{}{}\
             #define TALL_OCTETS {}\n#define TALL_MODE {mode}u\n\
             #define TALL_AHEAD {ahead}u\n#define TALL_LEAD {lead}u\n\
             #define INTEL_MM_ENTRY {entry}\n\
             {COMMON}{STAGED}{PARTS}{MOVES}{SOURCE}",
            on(y_bf16, "#define Y_BF16 1\n"),
            on(flat, "#define MXD_FLAT 1\n"),
            on(halved, "#define TALL_HALF 1\n"),
            on(bf16, "#define TALL_BF16 1\n"),
            on(moves, "#define TALL_MOVES 1\n"),
            rows / 8,
        );
        (
            Box::leak(text.into_boxed_str()),
            Box::leak(entry.into_boxed_str()),
        )
    });
    Source::only(Backend::Intel, text, entry)
}
