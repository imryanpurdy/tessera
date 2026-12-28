//! Reads the next weights early, beside launches that wait.

#[cfg(test)]
mod early_test;

use std::collections::HashMap;

use tessera_gpukit::Error;
use tessera_gpukit::device::{Device, cached_source};
use tessera_gpukit::launch::{KernelArgs, Launch, launch_grid};
use tessera_kernel_registry::{Knobs, Target};
use tessera_steps::{Loaded, Plan, Ring, Shape, Slot, Step};

const SOURCE: &str = include_str!("prefetch.kernel");
/// Bytes a thread asks for at once.
const PIECE: usize = 1024;
/// Weights one launch can read.
const MOST: usize = 4;
/// Smaller weights, or fewer bytes, are not worth a launch.
const LEAST: usize = 256 * PIECE;
/// Cycles of a B70 in a microsecond.
const CYCLES: usize = 2700;

tessera_kernel_registry::knob_table! {
    kernel "intel_prefetch";
    // 1 reads weights early, beside launches that wait.
    on = 0, knob 0..=1;
    on = 1, chip "0xe223";
    // Threads that read, 1 KB on the way for each.
    threads = 128, knob 1..=1024;
    threads = 256, chip "0xe223";
    // Microseconds of reading beside a sum across cards.
    sum_us = 8, knob 0..=100;
    sum_us = 14, chip "0xe223";
    // Steps of more rows read nothing early.
    max_rows = 64, knob 1..=4096;
    max_rows = 24, chip "0xe223";
    // Nor do steps of fewer sums, as those of drafts.
    sums = 8, knob 0..=1024;
    // Microseconds beside other launches that move little.
    small_us = 3, knob 0..=100;
    // Groups those launches start, or they end too soon.
    groups = 128, knob 0..=65536;
    // Kilobytes those launches move, or memory has no room.
    moves = 1024, knob 0..=65536;
    // Kilobytes a thread reads in a microsecond.
    pace = 2, knob 1..=64;
    // Eighths of a weight that are read early.
    share = 4, knob 1..=8;
    // Waves ahead whose weights are read.
    reach = 8, knob 1..=64;
}

impl Tune<'_> {
    /// Whether `steps` of `rows` rows, 0 unknown, read early.
    fn reads(&self, rows: u64, steps: &[&Step]) -> bool {
        let sums = || steps.iter().filter(|s| adds(s)).count();
        let few = (1..=self.max_rows() as u64).contains(&rows);
        self.on() == 1 && few && sums() >= self.sums()
    }
}

/// Whether the chip builds this text, by its name.
fn builds(target: Target<'_>) -> bool {
    target.chip.starts_with("0x")
}

/// Weights to read beside one wave.
#[derive(Clone, Debug, PartialEq)]
struct Read {
    /// Each weight, its first piece and how many.
    parts: Vec<(Slot, usize, usize)>,
    threads: usize,
    micros: usize,
}

impl Read {
    /// Launches it on `ctx`, slots placed by `address`.
    fn launch<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
        &self,
        ctx: &D,
        address: impl Fn(Slot) -> u64,
    ) -> Result<(), Error> {
        let mut args = KernelArgs::new();
        for i in 0..MOST {
            let unused = (self.parts[0].0, 0, 0);
            let (slot, from, pieces) = self.parts.get(i).copied().unwrap_or(unused);
            args.device_ptr(address(slot) + (from * PIECE) as u64);
            args.bytes(&(pieces as u32).to_ne_bytes());
        }
        args.bytes(&((self.micros * CYCLES) as u32).to_ne_bytes());
        let kernel = cached_source::<D>(SOURCE, "intel_prefetch")?;
        launch_grid(ctx, &kernel, self.threads, 1, 16, 0, &mut args)
    }
}

/// Launches that run at the same time.
#[derive(Clone, Debug)]
struct Wave {
    /// Its first step.
    begins: usize,
    /// Whether it sums across cards.
    sums: bool,
    /// Microseconds it leaves memory idle.
    idle: usize,
    /// Weights it reads from end to end.
    whole: Vec<Slot>,
}

/// The waves of some steps, and what was read early.
pub struct Early<'a> {
    tune: Tune<'a>,
    waves: Vec<Wave>,
    /// Pieces read so far, by buffer and offset.
    done: HashMap<(u32, usize), usize>,
}

impl<'a> Early<'a> {
    /// Waves of `steps` by the marks in `cuts`, on request.
    pub fn new(
        knobs: &'a Knobs,
        target: Target<'a>,
        plan: &Plan,
        steps: &[&Step],
        cuts: &[bool],
    ) -> Option<Self> {
        let tune = Tune::at(knobs, target);
        if !builds(target) || !tune.reads(target.rows, steps) {
            return None;
        }
        let starts = (0..steps.len()).filter(|&i| cuts.get(i) == Some(&true));
        let mut waves = Vec::new();
        let mut end = steps.len();
        for begins in starts.rev() {
            let steps = &steps[begins..end];
            let sums = steps.iter().any(|s| s.kernel.crosses());
            waves.push(Wave {
                begins,
                sums,
                idle: match sums {
                    true if steps.iter().any(|s| adds(s)) => tune.sum_us(),
                    // Exchanges that only copy are short.
                    true => 0,
                    false => idle(&tune, steps),
                },
                whole: steps.iter().flat_map(|s| whole(plan, s)).collect(),
            });
            end = begins;
        }
        waves.reverse();
        let done = HashMap::new();
        (!waves.is_empty()).then_some(Self { tune, waves, done })
    }

    /// Launches the reads around `at`. `opens` asks for a barrier.
    pub fn launch<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
        &mut self,
        ctx: &D,
        at: usize,
        opens: impl FnOnce() -> bool,
        address: impl Fn(Slot) -> u64,
    ) -> Result<(), Error> {
        let [ended, begun] = self.around(at);
        if let Some(read) = ended {
            read.launch(ctx, &address)?;
        }
        let Some(read) = begun else {
            return Ok(());
        };
        if opens() {
            ctx.barrier()?;
        }
        read.launch(ctx, address)
    }

    /// Reads behind the last wave, and before a sum.
    fn around(&mut self, at: usize) -> [Option<Read>; 2] {
        let Ok(wave) = self.waves.binary_search_by_key(&at, |w| w.begins) else {
            return [None, None];
        };
        let ended = wave.checked_sub(1).filter(|&w| !self.waves[w].sums);
        let sum = Some(wave).filter(|&w| self.waves[w].sums);
        [ended, sum].map(|w| self.beside(w?))
    }

    /// The reads beside a wave.
    fn beside(&mut self, wave: usize) -> Option<Read> {
        let (threads, micros) = (self.tune.threads(), self.waves[wave].idle);
        let mut left = micros * threads * self.tune.pace();
        let mut parts: Vec<(Slot, usize, usize)> = Vec::new();
        let ahead = self.waves.iter().skip(wave + 1).take(self.tune.reach());
        for slot in ahead.flat_map(|w| &w.whole) {
            let worth = slot.bytes() / PIECE * self.tune.share() / 8;
            let from = self.done.get(&key(slot)).copied().unwrap_or(0);
            let pieces = left.min(worth.saturating_sub(from));
            // Two launches may share a weight.
            let twice = parts.iter().any(|(s, ..)| key(s) == key(slot));
            if pieces > 0 && parts.len() < MOST && !twice {
                parts.push((*slot, from, pieces));
                left -= pieces;
            }
        }
        if parts.iter().map(|p| p.2).sum::<usize>() * PIECE < LEAST {
            return None;
        }
        for (slot, from, pieces) in &parts {
            self.done.insert(key(slot), from + pieces);
        }
        Some(Read {
            parts,
            threads,
            micros,
        })
    }
}

/// Whether `step` sums across cards.
fn adds(step: &Step) -> bool {
    let crossing = step.kernel.crossing();
    crossing.is_some_and(|c| c.ring == Ring::Full)
}

fn key(slot: &Slot) -> (u32, usize) {
    (slot.buffer, slot.offset)
}

/// Large weights that `step` reads from end to end.
fn whole(plan: &Plan, step: &Step) -> Vec<Slot> {
    let reads = step.kernel.load(step.write.len).map(|l| l.reads);
    let read = |slot: &Slot| {
        let bytes = slot.bytes();
        let full = |w: &Loaded| key(&w.slot) == key(slot) && w.bytes() == bytes;
        let through = reads.as_ref().is_some_and(|r| r.contains(&(bytes as f64)));
        bytes >= LEAST && through && plan.weights.iter().any(full)
    };
    step.reads.iter().copied().filter(read).collect()
}

/// Groups that `shape` starts, as far as it tells.
fn groups(shape: Shape) -> usize {
    match shape {
        Shape::Line(items) => items.div_ceil(256),
        Shape::Grid { across, down, .. } => across * down,
        Shape::Runtime(_) => 0,
    }
}

/// Microseconds that `steps` on this card leave memory idle.
fn idle(tune: &Tune, steps: &[&Step]) -> usize {
    let moved = |s: &&Step| {
        let load = s.kernel.load(s.write.len);
        load.map_or(s.bytes() as f64, |l| {
            l.reads.iter().sum::<f64>() + l.written
        })
    };
    let started = |s: &&Step| s.launches().iter().map(|l| groups(l.shape)).sum::<usize>();
    let little = steps.iter().map(moved).sum::<f64>() <= (tune.moves() * PIECE) as f64;
    // Reads that outlast their launches delay the next ones.
    let long = || steps.iter().map(started).sum::<usize>() >= tune.groups();
    match little && long() {
        true => tune.small_us(),
        false => 0,
    }
}
