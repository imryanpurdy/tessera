//! Four-rank Intel exchanges in one flag round, whole or split.

use super::fused::{
    P2pKnobs, SCHED_FAST_OS, SCHED_FAST_SYNC, SCHED_LEAN_SUM, intel_defines, once_source, seen_once,
};
use super::{
    Device, Error, H16_MAX_FLOATS, KernelArgs, Launch, MAX_BYTES, MAX_FLOATS, P2p, Schedule,
    most_groups,
};
use tessera_mem::DType;
use tessera_run::{GatherOp, SplitGather};

/// One-round entries, by F32 then BF16 words.
pub(super) const ONCE: [&str; 2] = ["tessera_p2p_gather_once", "tessera_p2p_gather_once_bf16"];

/// Send entries, then wait entries.
pub(super) const SPLIT: [[&str; 2]; 2] = [
    ["tessera_p2p_gather_send", "tessera_p2p_gather_send_bf16"],
    ["tessera_p2p_gather_wait", "tessera_p2p_gather_wait_bf16"],
];

/// The one-shot sum's `sched` word, every fast path on.
const ONE_ROUND: u32 = 4 | SCHED_LEAN_SUM | SCHED_FAST_OS | SCHED_FAST_SYNC;

/// Report code past every sum path and copy-engine code.
const SEEN_ONE_ROUND: u64 = 59;

type Pair<K> = Option<[K; 2]>;

/// Even exchanges that land their parts, then those that add.
pub(super) const BULK: [&str; 2] = ["tessera_p2p_bulk_copy", "tessera_p2p_bulk_add_bf16"];
/// Bytes a lane of the small program moves at once.
const WORD: usize = 16;
/// Parts from this many bytes on take several work groups.
const SPREAD_PART: usize = 32 << 10;

/// The small program for even exchanges.
pub(super) struct Bulk<K> {
    pub(super) kernels: [K; 2],
    /// Work groups for large parts.
    pub(super) groups: u32,
}

impl<K> Bulk<K> {
    /// Compiles if `knobs` ask. A failure stops every rank.
    pub(super) fn open<E>(
        rank: u32,
        knobs: &P2pKnobs,
        (cores, lanes, groups): (u32, u32, u32),
        compile: impl Fn(&str, &'static str) -> Result<K, E>,
    ) -> Result<Option<Self>, E> {
        let form = knobs.bulk as u32;
        if form == 0 {
            return Ok(None);
        }
        let define = format!("#define P2P_BULK {form}\n");
        let text = define + &intel_defines(knobs) + &once_source(false);
        let [copy, add] = BULK.map(|entry| compile(&text, entry));
        // Groups wait for each other. 256 registers halve the threads.
        let groups = groups.min(most_groups(cores, lanes) / form).max(1);
        eprintln!("rank {rank}: even exchanges run {BULK:?}, form {form}, on {groups} groups");
        Ok(Some(Self {
            kernels: [copy?, add?],
            groups,
        }))
    }
}

/// An exchange of four equal parts, all lengths in bytes.
#[derive(Clone, Copy, Debug)]
pub(super) struct Even {
    from: u64,
    to: u64,
    /// One rank's share from each other rank.
    part: usize,
    /// Bytes of a part that stay together when they land.
    piece: usize,
    /// From one peer's part to the next, or 0.
    stride: usize,
    /// The general program's message to its peers about a part.
    meta: u64,
    add: bool,
}

impl Even {
    /// Every rank keeps its own part of the sum.
    pub(super) fn sum(from: u64, to: u64, part: usize) -> Self {
        Self {
            stride: part,
            add: true,
            ..Self::rows(from, to, part, 0)
        }
    }

    /// Every rank gets all parts, one behind the other.
    pub(super) fn rows(from: u64, to: u64, part: usize, meta: u64) -> Self {
        Self {
            from,
            to,
            part,
            piece: part,
            stride: 0,
            meta,
            add: false,
        }
    }

    /// Every rank gets all columns of all rows.
    pub(super) fn columns(from: u64, to: u64, (part, rows): (usize, usize), word: usize) -> Self {
        let width = part / rows;
        Self {
            piece: width * word,
            ..Self::rows(from, to, part * word, width as u64)
        }
    }

    /// Every rank gets all columns of its own rows.
    pub(super) fn own(from: u64, to: u64, (part, rows): (usize, usize), word: usize) -> Self {
        let columns = Self::columns(from, to, (part, rows), word);
        Self {
            stride: part * word,
            // A whole gather must not take these for its columns.
            meta: columns.meta << 32,
            ..columns
        }
    }

    /// Whether rank `me` can run it in the small program.
    pub(super) fn fits(&self, me: u32) -> bool {
        let Self {
            from,
            to,
            part,
            piece,
            stride,
            ..
        } = *self;
        let words = [from, to, part as u64, piece as u64, stride as u64];
        let wrote = if self.add { part } else { 4 * part };
        let apart = from + part.max(4 * stride) as u64 <= to || to + wrote as u64 <= from;
        // Rows may already lie where they land.
        let placed = piece == part && stride == 0 && from == to + u64::from(me) * part as u64;
        // The general program needs one slot too.
        let slot = if piece < part { 4 * part } else { part };
        words.iter().all(|n| n.is_multiple_of(WORD as u64))
            && (apart || placed)
            && (1..=MAX_BYTES - 2 * WORD).contains(&slot)
    }
}

/// Queues an even exchange in the small program, or declines.
pub(super) fn even<D>(p: &P2p<D>, x: Even) -> Result<bool, Error>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    let Some(bulk) = &p.bulk else {
        return Ok(false);
    };
    if !ready(p) || p.ctx.active_lane() != 0 || !x.fits(p.rank) {
        return Ok(false);
    }
    p.gathers.ensure_idle()?;
    let mut args = KernelArgs::new();
    args.device_ptr(p.areas.device_ptr())
        .device_ptr(p.counters.device_ptr())
        .device_ptr(p.fault.device_ptr())
        .device_ptr(p.seq.device_ptr())
        .u64(x.from)
        .u64(x.to)
        .u64(x.meta);
    for bytes in [x.part, x.piece, x.stride] {
        args.u32((bytes / WORD) as u32);
    }
    let groups = [1, bulk.groups][usize::from(x.part >= SPREAD_PART)];
    let kernel = &bulk.kernels[usize::from(x.add)];
    p.finish_launch(kernel, 0, groups, args)?;
    Ok(true)
}

/// Queues a gather of this rank's own rows, or declines.
pub(super) fn own_rows<D>(p: &P2p<D>, op: SplitGather) -> Result<bool, Error>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    let equal = op.part == op.total && op.rows > 0 && op.total.is_multiple_of(4 * op.rows);
    if !equal {
        return Ok(false);
    }
    let word = if op.bf16 { 2 } else { 4 };
    even(p, Even::own(op.from, op.to, (op.total / 4, op.rows), word))
}

/// One rank's gather kernels, and its send in flight.
pub(super) struct Gathers<D: Device> {
    once: Pair<D::Kernel>,
    once_max: usize,
    /// Send, then wait.
    split: Option<[[D::Kernel; 2]; 2]>,
    split_rows: usize,
    pending: Option<SplitGather>,
}

impl<D: Device> Gathers<D> {
    /// Compiles what `knobs` asks for. A failure stops every rank.
    pub(super) fn open(
        knobs: &P2pKnobs,
        four_lsc: bool,
        compile: impl Fn(&'static str) -> Result<D::Kernel, tessera_gpukit::Error>,
    ) -> Result<Self, Error> {
        // The kernels use the fast one-shot sum's flags and fences.
        let fast = four_lsc && knobs.lean_sum && knobs.p2p_fast && knobs.p2p_fast_sync;
        let pair = |on: bool, [f32, bf16]: [&'static str; 2]| -> Result<Pair<D::Kernel>, Error> {
            match on && fast {
                true => Ok(Some([compile(f32)?, compile(bf16)?])),
                false => Ok(None),
            }
        };
        let splits = knobs.split_gather_rows > 0;
        let [send, wait] = SPLIT;
        Ok(Self {
            once: pair(knobs.gather_once_max > 0, ONCE)?,
            once_max: knobs.gather_once_max,
            split: pair(splits, send)?
                .zip(pair(splits, wait)?)
                .map(<[_; 2]>::from),
            split_rows: knobs.split_gather_rows,
            pending: None,
        })
    }

    /// Fails while a sent gather still needs its wait.
    pub(super) fn ensure_idle(&self) -> Result<(), Error> {
        match self.pending {
            Some(_) => Err(Error::Plan("a split gather awaits its wait".into())),
            None => Ok(()),
        }
    }

    /// Forgets a send whose capture or run was given up.
    pub(super) fn forget(&mut self) {
        self.pending = None;
    }
}

/// Whether one slot holds the widest share, up to `cap`.
pub(super) fn fits(cap: usize, max_part: usize, (total, rows): (usize, usize), bf16: bool) -> bool {
    let (word, max_cols) = [(4, MAX_FLOATS), (2, H16_MAX_FLOATS)][usize::from(bf16)];
    rows > 0
        && (1..=total).contains(&max_part)
        && max_part.is_multiple_of(rows)
        && total.is_multiple_of(rows)
        && total / rows <= max_cols
        && u32::try_from(total).is_ok()
        && max_part <= cap.min(MAX_BYTES) / word
}

/// Whether four ranks may use the fast one-shot flags now.
fn ready<D: Device>(p: &P2p<D>) -> bool {
    !p.broken && p.ranks == 4 && p.schedule == Schedule::Auto
}

/// The part of `rank` in `op`, and the widest share.
pub(super) fn part_of(op: GatherOp<'_>, (rank, ranks): (u32, u32)) -> Option<(SplitGather, usize)> {
    let mine = *op.widths.get(rank as usize)?;
    let cols: usize = op.widths.iter().sum();
    let fits = op.widths.len() == ranks as usize
        && !op.widths.contains(&0)
        && mine * op.rows == op.part
        && cols * op.rows == op.total;
    let part = SplitGather {
        from: op.from,
        to: op.to,
        part: op.part,
        total: op.total,
        rows: op.rows,
        my_off: op.widths[..rank as usize].iter().sum(),
        bf16: op.bf16,
    };
    fits.then_some((part, op.widths.iter().max()? * op.rows))
}

/// Whether the input of `op` lies clear of its output.
fn apart(op: &SplitGather) -> bool {
    let word = if op.bf16 { 2 } else { 4 };
    op.from + op.part as u64 * word <= op.to || op.to + op.total as u64 * word <= op.from
}

/// Whether a send and a later wait carry this gather.
pub(super) fn supports<D: Device>(p: &P2p<D>, op: &SplitGather, max_part: usize) -> bool {
    p.gathers.split.is_some()
        && ready(p)
        && apart(op)
        && op.rows <= p.gathers.split_rows
        && fits(p.one_shot_max, max_part, (op.total, op.rows), op.bf16)
}

/// Launches one kernel, with output and total for a wait.
fn launch<D>(
    p: &P2p<D>,
    kernel: &<D as Device>::Kernel,
    op: SplitGather,
    to: bool,
) -> Result<(), Error>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    let mut args = KernelArgs::new();
    args.device_ptr(p.areas.device_ptr())
        .device_ptr(p.fault.device_ptr())
        .device_ptr(p.seq.device_ptr())
        .u64(op.from);
    if to {
        args.u64(op.to);
    }
    args.u32(op.part as u32);
    if to {
        args.u32(op.total as u32);
    }
    args.u32(op.rows as u32).u32(op.my_off as u32);
    p.finish_launch(kernel, ONE_ROUND, 1, args)
}

/// Queues one phase of a split gather, or declines.
pub(super) fn phase<D>(p: &mut P2p<D>, op: SplitGather, wait: bool) -> Result<bool, Error>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    if wait && p.gathers.pending != Some(op) {
        return Err(Error::Plan("split gather wait without its send".into()));
    }
    if !supports(p, &op, op.part) || op.my_off > (op.total - op.part) / op.rows {
        return Ok(false);
    }
    if !wait {
        p.gathers.ensure_idle()?;
    }
    let Some(kernels) = &p.gathers.split else {
        return Ok(false);
    };
    let kernel = &kernels[usize::from(wait)][usize::from(op.bf16)];
    launch(p, kernel, op, wait)?;
    p.gathers.pending = (!wait).then_some(op);
    Ok(true)
}

/// Whether values cross as they lie in memory.
pub(super) fn raw(wire: DType, bf16: bool) -> bool {
    wire == [DType::F32, DType::Bf16][usize::from(bf16)]
}

/// Queues a gather. Every rank passes the same `max_part`.
pub(super) fn whole<D>(
    p: &mut P2p<D>,
    op: SplitGather,
    max_part: usize,
    wire: DType,
) -> Result<bool, Error>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    // Both programs copy words and round nothing.
    if !raw(wire, op.bf16) {
        return Ok(false);
    }
    let small = ready(p) && fits(p.gathers.once_max, max_part, (op.total, op.rows), op.bf16);
    let Some(kernels) = p.gathers.once.as_ref().filter(|_| small) else {
        // No share is wider, so all four are alike.
        let equal = max_part == op.part && op.total == 4 * op.part;
        let word = if op.bf16 { 2 } else { 4 };
        let columns = Even::columns(op.from, op.to, (op.part, op.rows), word);
        return Ok(equal && even(p, columns)?);
    };
    p.gathers.ensure_idle()?;
    launch(p, &kernels[usize::from(op.bf16)], op, true)?;
    if seen_once(&mut p.seen_paths, SEEN_ONE_ROUND) {
        eprintln!(
            "rank {}: all_gather p2p one_round (part {})",
            p.rank, op.part
        );
    }
    Ok(true)
}
