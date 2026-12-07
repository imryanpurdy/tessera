//! Direct GPU-to-GPU all-reduce over IPC and SM stores.

use std::time::{Duration, Instant};
use tessera_device::resident::{Error, Status, backend};
use tessera_device::{Options, flatten};
use tessera_engine_comm::{Error as CommError, Transport};
use tessera_gpukit::backend::{Backend as Gpu, OnGpu, dispatch};
use tessera_gpukit::device::{Device, DeviceBuffer, IpcHandle, cached_context};
use tessera_gpukit::launch::{KernelArgs, Launch};
use tessera_lower::Knobs;
use tessera_mem::DType;
use tessera_run::{AddNorm, HcPostSum, Sum};

const KERNEL: &str = include_str!("p2p/p2p.kernel");
const OPS: &str = include_str!("p2p/ops.kernel");
const OPS_U4: &str = include_str!("p2p/ops_u4.kernel");
const COLLECT: &str = include_str!("p2p/collect.kernel");
const INTEL: &str = include_str!("p2p/intel.kernel");
const ONESHOT: &str = include_str!("p2p/oneshot.kernel");
const NORM: &str = include_str!("p2p/norm.kernel");

/// Full P2P kernel source combining sum and collective kernels.
pub(crate) fn source() -> String {
    format!("{KERNEL}\n{OPS}\n{COLLECT}")
}

/// Full Intel OpenCL P2P kernel source.
pub(crate) fn intel_source() -> String {
    format!("{INTEL}\n{OPS_U4}\n{OPS}\n{ONESHOT}\n{COLLECT}\n{NORM}")
}
const ENTRY: &str = "tessera_p2p_sum";
const GATHER_ENTRY: &str = "tessera_p2p_gather";
const GATHER_ROWS_ENTRY: &str = "tessera_p2p_gather_rows";
const GATHER_ROWS_BF16_ENTRY: &str = "tessera_p2p_gather_rows_bf16";
const GATHER_ROWS_FP16_ENTRY: &str = "tessera_p2p_gather_rows_fp16";
const GATHER_ROWS_FP8_ENTRY: &str = "tessera_p2p_gather_rows_fp8";
const BF16_ENTRY: &str = "tessera_p2p_sum_bf16";
const FP16_ENTRY: &str = "tessera_p2p_sum_fp16";
const FP8_ENTRY: &str = "tessera_p2p_sum_fp8";
const RS_ENTRY: &str = "tessera_p2p_rs";
const RS_BF16_ENTRY: &str = "tessera_p2p_rs_bf16";
const RS_FP16_ENTRY: &str = "tessera_p2p_rs_fp16";
const RS_FP8_ENTRY: &str = "tessera_p2p_rs_fp8";
pub(crate) const SUM_NORM_ENTRY: &str = "tessera_p2p_sum_norm";
pub(crate) const SUM_NORM_BF16_ENTRY: &str = "tessera_p2p_sum_norm_bf16";
pub(crate) const HC_POST_ENTRY: &str = "tessera_p2p_hc_post";
pub(crate) const HC_POST_BF16_ENTRY: &str = "tessera_p2p_hc_post_bf16";

/// Maximum ranks in one P2P group.
const MAX_RANKS: usize = 8;
/// Floats per chunk. Larger sums loop over chunks.
const MAX_FLOATS: usize = 4 << 20;
const H16_MAX_FLOATS: usize = (8 << 20) - 16;
const FP8_MAX_FLOATS: usize = 14 << 20;
pub(crate) const MAX_BYTES: usize = MAX_FLOATS * 4;

fn wire_chunk(wire: DType) -> usize {
    match wire {
        DType::Fp8 => FP8_MAX_FLOATS,
        DType::Bf16 | DType::F16 => H16_MAX_FLOATS,
        _ => MAX_FLOATS,
    }
}

/// Wire bytes sent per rank for `elems` in `wire`.
pub(crate) const fn wire_bytes(elems: usize, wire: DType) -> usize {
    match wire {
        DType::Fp8 => elems + elems.div_ceil(16) * 2,
        DType::Bf16 | DType::F16 => elems * 2,
        _ => elems * 4,
    }
}
/// Slot stride: max payload plus a fixed tail page.
pub(crate) const SLOT_BYTES: usize = MAX_BYTES + 4096;
/// Byte threshold switching from fan-out to pairwise rounds.
pub(crate) const CROSSOVER: usize = 24 << 10;
/// Byte threshold switching four-rank sums to reduce-scatter and all-gather.
const SCATTER_CROSSOVER: usize = 256 << 10;
/// Payload bytes where Intel Auto picks a one-shot push sum.
pub(crate) const ONE_SHOT_MAX: usize = 16 << 10;
/// Widest row the fused-norm path serves.
pub(crate) const FUSED_MAX_WIDTH: usize = 3072;

/// Payload prefix made resident per peer slot at import time: twice the
/// one-shot cap, so every one-shot wire form (f32 wire over bf16 io) fits.
pub(crate) const fn resident_payload(one_shot_max: usize) -> usize {
    2 * one_shot_max
}

const BASE: u64 = 3;
const RING: usize = 4;
const CNT_STRIDE: usize = MAX_RANKS + 2;
const MAX_THREADS: u32 = 256;
/// Bit flag in `sched` selecting BF16 input and output buffers.
const SCHED_IO_BF16: u32 = 8;
/// Payload bytes where `Auto` leaves fan-out, then picks scatter.
pub(crate) const CROSS: [usize; 2] = [CROSSOVER, SCATTER_CROSSOVER];

tessera_registry::knob_table! {
    kernel "p2p_sum";
    threads = MAX_THREADS as usize, knob 32..=1024;
    grid, knob 1..=128, unset;
    collect_grid, knob 1..=128, unset;
    min_blocks, knob 1..=16, unset;
    crossover = CROSS[0], knob 0..=MAX_BYTES as u64;
    scatter_crossover = CROSS[1], knob 0..=MAX_BYTES as u64;
    intel_spins = INTEL_SPINS, knob 1..=usize::MAX as u64;
    one_shot_max_bytes = ONE_SHOT_MAX, knob 0..=MAX_BYTES as u64;
    resident = 1, knob 0..=1;
    sum_add_norm = 1, knob 0..=1;
    hc_post_sum = 1, knob 0..=1;
    fused_max_width = FUSED_MAX_WIDTH, knob 1..=MAX_BYTES as u64;
}

/// Rank-local launch knobs and group-wide schedule thresholds.
pub(crate) struct P2pKnobs {
    pub threads: u32,
    pub grid: Option<usize>,
    pub collect_grid: Option<usize>,
    pub min_blocks: Option<usize>,
    pub cross: [usize; 2],
    pub intel_spins: usize,
    pub one_shot_max: usize,
    pub resident: bool,
    pub sum_add_norm: bool,
    pub hc_post_sum: bool,
    pub fused_max_width: usize,
}

/// Resolves local launch knobs by `chip`, protocol thresholds group-wide.
pub(crate) fn resolve_knobs(knobs: &Knobs, arch: &str) -> P2pKnobs {
    let scoped = crate::chip_knobs(knobs, arch);
    let local = Tune::of(&scoped);
    let group = Tune::of(knobs);
    P2pKnobs {
        threads: local.threads() as u32,
        grid: local.grid(),
        collect_grid: local.collect_grid(),
        min_blocks: local.min_blocks(),
        cross: [group.crossover(), group.scatter_crossover()],
        intel_spins: local.intel_spins(),
        one_shot_max: group.one_shot_max_bytes(),
        resident: local.resident() != 0,
        // Fusion changes the wire protocol, so it stays group-wide.
        sum_add_norm: group.sum_add_norm() != 0,
        hc_post_sum: group.hc_post_sum() != 0,
        fused_max_width: group.fused_max_width(),
    }
}
pub(crate) fn resolved_grids(resolved: &P2pKnobs, units: u32) -> (u32, u32) {
    let units = units.max(1);
    let large_grid = resolved.grid.map_or(LARGE_GRID, |g| g as u32).min(units);
    let collect_grid = resolved
        .collect_grid
        .or(resolved.grid)
        .map_or((units / 2).clamp(LARGE_GRID, COLLECT_GRID_MAX), |g| {
            g as u32
        })
        .min(units);
    (large_grid, collect_grid)
}

pub(crate) const LARGE_GRID: u32 = 16;
const COLLECT_GRID_MAX: u32 = 64;
const COLLECT_GRID_BYTES: usize = 1 << 20;
/// Ranks may still load when the first sum starts.
const TIMEOUT: Duration = Duration::from_secs(120);
/// Default Intel spin budget per wait.
pub(crate) const INTEL_SPINS: usize = 5_000_000;

/// Kernel timeout units: Intel counts spins, others count timer ticks.
pub(crate) fn spin_limit(intel: bool, ticks: f64, spins: u64) -> u64 {
    if intel {
        spins
    } else {
        (TIMEOUT.as_secs_f64() * ticks) as u64
    }
}

/// Schedule choice for P2P transfers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Schedule {
    /// Fan-out, butterfly, or halving-doubling by payload size.
    #[default]
    Auto,
    /// Every rank writes all peers at once.
    Fanout,
    /// One peer per round: XOR for power-of-two ranks, shift otherwise.
    Rounds,
    /// Recursive doubling for power-of-two ranks, rounds otherwise.
    Butterfly,
    /// Reduce-scatter and all-gather for four ranks, butterfly otherwise.
    Scatter,
}

/// Bytes in one rank's IPC area.
pub(crate) const fn area_bytes(ranks: u32) -> usize {
    ack_offset(ranks) + 4096
}

/// Ack array offset in one rank's IPC area.
pub(crate) const fn ack_offset(ranks: u32) -> usize {
    2 * ranks as usize * SLOT_BYTES
}

/// Touched byte ranges inside one peer area, as `(offset, bytes)` pairs.
///
/// Both ring parities are covered for every slot, because each peer writes
/// into the slot its own rank indexes; the tail flag page follows each
/// payload and the ack block closes the area. Only these ranges are pinned:
/// the whole 128 MiB area per peer would be a needless land-grab.
pub(crate) fn touched_ranges(nr: u32, bytes: usize) -> Vec<(usize, usize)> {
    let payload = bytes.min(MAX_BYTES);
    let mut out = Vec::with_capacity(2 * nr as usize * 2 + 1);
    for par in 0..2usize {
        for src in 0..nr as usize {
            let base = (par * nr as usize + src) * SLOT_BYTES;
            out.push((base, payload));
            // Tail flag, size/ag words and the <=3 float remainder.
            out.push((base + MAX_BYTES, 4096));
        }
    }
    out.push((ack_offset(nr), 4096));
    out
}

/// `touched_ranges` widened outward to `page` multiples and coalesced.
///
/// `zeContextMakeMemoryResident` rejects a range whose start or size is not
/// page aligned (`zeVirtualMemQueryPageSize`, 64 KiB to 2 MiB on Xe2), so
/// each range grows to the pages it touches and ranges sharing a page merge.
pub(crate) fn resident_ranges(nr: u32, bytes: usize, page: usize) -> Vec<(usize, usize)> {
    let page = page.max(1);
    // The area is allocated padded to this page, so no range passes it.
    let limit = area_bytes(nr).next_multiple_of(page);
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for (off, len) in touched_ranges(nr, bytes) {
        // A zero one-shot cap pins no payload prefix.
        if len == 0 {
            continue;
        }
        let start = off - off % page;
        let end = (off + len).next_multiple_of(page).min(limit);
        match spans.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => spans.push((start, end)),
        }
    }
    spans
        .into_iter()
        .map(|(start, end)| (start, end - start))
        .collect()
}

/// Intel Auto picks one-shot for small sums, butterfly for large.
pub(crate) const fn intel_sched(
    auto: bool,
    sched: u32,
    grid: u32,
    ranks: u32,
    bytes: usize,
    cap: usize,
) -> u32 {
    if !auto || sched != 0 || ranks < 4 || !ranks.is_power_of_two() {
        return sched;
    }
    if ranks == 4 && grid == 1 && bytes <= cap && cap != 0 {
        4
    } else {
        2
    }
}

/// Human name for the sum schedule in `sched`.
fn path_name(sched: u32) -> &'static str {
    match sched & 7 {
        4 => "one_shot",
        3 => "scatter",
        2 => "butterfly",
        1 => "rounds",
        _ => "fanout",
    }
}

/// Wire name for the log line.
fn wire_name(wire: DType) -> &'static str {
    match wire {
        DType::Bf16 => "bf16",
        DType::F16 => "f16",
        DType::Fp8 => "fp8",
        _ => "f32",
    }
}

/// Picks `(sched_code, grid_blocks)` from payload and wire bytes.
pub(crate) const fn pick(
    bytes: usize,
    scatter_bytes: usize,
    ranks: u32,
    schedule: Schedule,
    cross: [usize; 2],
) -> (u32, u32) {
    let large = bytes >= cross[0];
    let huge = scatter_bytes >= cross[1];
    let pow2 = ranks.is_power_of_two();
    let sched = match schedule {
        Schedule::Fanout => 0,
        Schedule::Rounds => {
            if ranks > 2 {
                1
            } else {
                0
            }
        }
        Schedule::Butterfly => {
            if ranks >= 4 && pow2 {
                2
            } else if ranks > 2 {
                1
            } else {
                0
            }
        }
        Schedule::Scatter => {
            if ranks == 4 {
                3
            } else if ranks >= 4 && pow2 {
                2
            } else if ranks > 2 {
                1
            } else {
                0
            }
        }
        Schedule::Auto => {
            if huge && ranks == 4 {
                3
            } else if large && ranks >= 4 && pow2 {
                2
            } else if large && ranks > 2 {
                1
            } else {
                0
            }
        }
    };
    let grid = if large { LARGE_GRID } else { 1 };
    (sched, grid)
}

/// Peer IPC mappings, closed on drop.
struct Peers<D: Device> {
    ctx: D,
    opened: Vec<u64>,
    /// `(ptr, len)` ranges this rank made resident; evicted before closing.
    resident: Vec<(u64, usize)>,
}

impl<D: Device> Drop for Peers<D> {
    fn drop(&mut self) {
        for (ptr, len) in self.resident.drain(..) {
            self.ctx.evict(ptr, len);
        }
        for ptr in self.opened.drain(..) {
            self.ctx.ipc_close(ptr);
        }
    }
}

/// Direct P2P all-reduce over CUDA or HIP IPC.
pub struct P2p<D: Device> {
    ctx: D,
    kernel: D::Kernel,
    gather_kernel: D::Kernel,
    gather_rows_kernel: D::Kernel,
    gather_rows_bf16_kernel: D::Kernel,
    gather_rows_fp16_kernel: D::Kernel,
    gather_rows_fp8_kernel: D::Kernel,
    bf16_kernel: D::Kernel,
    fp16_kernel: D::Kernel,
    fp8_kernel: D::Kernel,
    rs_kernel: D::Kernel,
    rs_bf16_kernel: D::Kernel,
    rs_fp16_kernel: D::Kernel,
    rs_fp8_kernel: D::Kernel,
    /// Fused all-reduce consumers; `None` when the backend has no such kernel.
    sum_norm_kernel: Option<D::Kernel>,
    sum_norm_bf16_kernel: Option<D::Kernel>,
    hc_post_kernel: Option<D::Kernel>,
    hc_post_bf16_kernel: Option<D::Kernel>,
    _peers: Peers<D>,
    _area: DeviceBuffer<D>,
    areas: DeviceBuffer<D>,
    counters: DeviceBuffer<D>,
    fault: DeviceBuffer<D>,
    seq: DeviceBuffer<D>,
    rank: u32,
    ranks: u32,
    threads: u32,
    large_grid: u32,
    collect_grid: u32,
    cross: [usize; 2],
    one_shot_max: usize,
    /// Whether the fused norm / hc-post consumers are enabled.
    fused_norm: bool,
    fused_hc_post: bool,
    /// Widest row the fused norm caches in registers.
    fused_max_width: usize,
    timeout_ticks: u64,
    schedule: Schedule,
    has_pdl: bool,
    pdl: bool,
    timed: bool,
    last: [u64; 2],
    /// Distinct sum paths already reported for this rank.
    seen_paths: u64,
    broken: bool,
}

/// Fused consumer ids for `P2p::report_fused`.
const FUSED_ADD_NORM: u64 = 1;
const FUSED_HC_POST: u64 = 2;

/// The fused consumer kernel compiled for `wire`, if the backend has one.
///
/// The `*_bf16` entries bake `WIRE_BF16` in, so the wire form picks the
/// kernel and the io form rides the `SCHED_IO_BF16` sched bit instead.
pub(crate) fn fused_by_wire<'a, T>(
    f32_kernel: &'a Option<T>,
    bf16_kernel: &'a Option<T>,
    wire: DType,
) -> Option<&'a T> {
    match wire {
        DType::F32 => f32_kernel.as_ref(),
        DType::Bf16 => bf16_kernel.as_ref(),
        _ => None,
    }
}

/// Whether the fused `hc_post` consumer can execute `a`.
///
/// The one-shot push lays down whole vec4 columns and stores the remaining
/// `n - base` elements as plain `f32` in the slot tail, while `hc_post_body`
/// reads its peers scalar-wise (`norm_peer1`, one `ushort`/`float` per index)
/// whenever `hidden % 4 != 0`. The two layouts only agree on a whole number of
/// vec4 columns, so any other hidden width declines the fusion and the unfused
/// all-reduce plus separate post-mix run instead. `check_hc_post` in the
/// planner gates on the same condition.
pub(crate) fn hc_post_fusable(a: &HcPostSum) -> bool {
    let Some(len) = a.rows.checked_mul(a.hidden) else {
        return false;
    };
    let Some(hyper_len) = a
        .rows
        .checked_mul(a.hc)
        .and_then(|v| v.checked_mul(a.hidden))
    else {
        return false;
    };
    a.rows != 0
        && a.hc != 0
        && a.hidden != 0
        && a.hidden.is_multiple_of(4)
        && matches!(a.wire, DType::F32 | DType::Bf16)
        && len <= u32::MAX as usize
        && hyper_len <= u32::MAX as usize
}

/// How long drop waits for peers' final acks.
const DRAIN: Duration = Duration::from_secs(2);

impl<D: Device> Drop for P2p<D> {
    fn drop(&mut self) {
        let _ = self.ctx.finish();
        if self.broken {
            return;
        }
        let mut seq_raw = [0u8; 8];
        if self.seq.read_bytes(&mut seq_raw).is_err() {
            return;
        }
        let seq = u64::from_ne_bytes(seq_raw);
        if seq <= BASE {
            return;
        }
        let want = seq - 1;
        let stride = if D::BACKEND == Gpu::Intel { 8 } else { 1 };
        let ptr = self._area.device_ptr() + ack_offset(self.ranks) as u64;
        let mut raw = vec![0u8; self.ranks as usize * stride * 8];
        let start = Instant::now();
        while start.elapsed() < DRAIN {
            if self.ctx.download(ptr, &mut raw).is_err() {
                break;
            }
            let (chunks, _) = raw.as_chunks::<8>();
            let done = (0..self.ranks as usize)
                .all(|p| p == self.rank as usize || u64::from_ne_bytes(chunks[p * stride]) >= want);
            if done {
                break;
            }
            std::thread::sleep(Duration::from_micros(100));
        }
    }
}

fn bytes_of<T: Copy>(values: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
}

impl<D> P2p<D>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    /// Opens direct P2P on `ctx`, exchanging IPC handles over `boot`.
    pub fn on(ctx: &D, boot: &mut dyn Transport, knobs: &Knobs) -> Result<Self, Error> {
        let (rank, ranks) = (boot.rank(), boot.ranks());
        if ranks < 2 || ranks as usize > MAX_RANKS || rank >= ranks {
            let what = format!("p2p rank {rank} of {ranks} (supports 2..={MAX_RANKS})");
            return Err(Error::Comm(CommError::Fit(what)));
        }
        let resolved = resolve_knobs(knobs, &ctx.platform().arch);
        let limit = ctx.platform().limits.group_threads as u32;
        let threads = (limit.min(resolved.threads) & !31).max(32);
        let (large_grid, collect_grid) = resolved_grids(&resolved, ctx.platform().units as u32);
        let cross = resolved.cross;
        let (text, flags): (String, &[&str]) = if D::BACKEND == Gpu::Intel {
            (intel_source(), &["-cl-std=CL2.0"])
        } else {
            let options = Options::plain(backend::<D>()?);
            let min_blocks = resolved.min_blocks;
            let source = source();
            let flat = flatten("p2p.kernel", &source, &|_| None, &options)?.text;
            let text = match min_blocks {
                Some(mb) => {
                    format!("#define P2P_THREADS {threads}\n#define P2P_MIN_BLOCKS {mb}\n{flat}")
                }
                None => format!("#define P2P_THREADS {threads}\n{flat}"),
            };
            (text, &[])
        };
        let compile = |entry| {
            if flags.is_empty() {
                ctx.compile(&text, entry)
            } else {
                ctx.compile_with(&text, entry, flags)
            }
        };
        let kernel = compile(ENTRY)?;
        let gather_kernel = compile(GATHER_ENTRY)?;
        let gather_rows_kernel = compile(GATHER_ROWS_ENTRY)?;
        let gather_rows_bf16_kernel = compile(GATHER_ROWS_BF16_ENTRY)?;
        let gather_rows_fp16_kernel = compile(GATHER_ROWS_FP16_ENTRY)?;
        let gather_rows_fp8_kernel = compile(GATHER_ROWS_FP8_ENTRY)?;
        let bf16_kernel = compile(BF16_ENTRY)?;
        let fp16_kernel = compile(FP16_ENTRY)?;
        let fp8_kernel = compile(FP8_ENTRY)?;
        let rs_kernel = compile(RS_ENTRY)?;
        let rs_bf16_kernel = compile(RS_BF16_ENTRY)?;
        let rs_fp16_kernel = compile(RS_FP16_ENTRY)?;
        let rs_fp8_kernel = compile(RS_FP8_ENTRY)?;
        // Fused consumers are Intel-only and best effort: a compile failure
        // leaves the unfused path in place instead of failing the transport.
        let (sum_norm_kernel, sum_norm_bf16_kernel, hc_post_kernel, hc_post_bf16_kernel) =
            if D::BACKEND == Gpu::Intel {
                let best = |entry: &'static str| match compile(entry) {
                    Ok(kernel) => Some(kernel),
                    Err(e) => {
                        eprintln!("rank {rank}: p2p fused kernel {entry} unavailable: {e}");
                        None
                    }
                };
                (
                    best(SUM_NORM_ENTRY),
                    best(SUM_NORM_BF16_ENTRY),
                    best(HC_POST_ENTRY),
                    best(HC_POST_BF16_ENTRY),
                )
            } else {
                (None, None, None, None)
            };

        // Residency is Intel-only, like the fused consumers above.
        let resident = resolved.resident && D::BACKEND == Gpu::Intel;
        let page = ctx.resident_page(area_bytes(ranks));
        let payload = resident_payload(resolved.one_shot_max);
        // The area is padded to the page so every residency range it breeds
        // stays aligned and inside the peer mapping.
        let area = DeviceBuffer::alloc(ctx, area_bytes(ranks).next_multiple_of(page))?;
        area.zero()?;
        let ack_stride = if D::BACKEND == Gpu::Intel { 8 } else { 1 };
        let acks = vec![BASE - 1; ranks as usize * ack_stride];
        ctx.upload(
            area.device_ptr() + ack_offset(ranks) as u64,
            bytes_of(&acks),
        )?;
        ctx.finish()?;

        let exported = ctx.ipc_export(area.device_ptr());
        let mine: &[u8] = match &exported {
            Ok(h) => &h.0,
            Err(_) => &[],
        };
        let raw_handles = boot.exchange(mine)?;
        exported?;
        if raw_handles.len() != ranks as usize {
            return Err(Error::Comm(CommError::Fit("handle count mismatch".into())));
        }
        if let Some(p) = raw_handles.iter().position(|raw| raw.len() != 64) {
            return Err(Error::Comm(CommError::Fit(format!("rank {p} handle size"))));
        }
        let mut table = [0u64; MAX_RANKS];
        table[rank as usize] = area.device_ptr();
        let mut peers = Peers {
            ctx: ctx.clone(),
            opened: Vec::with_capacity(ranks as usize - 1),
            resident: Vec::new(),
        };
        let mut open_err: Option<Error> = None;
        let mut residency_err: Option<Error> = None;
        for (p, raw) in raw_handles.iter().enumerate() {
            if p == rank as usize {
                continue;
            }
            let bytes: [u8; 64] = raw.as_slice().try_into().expect("64-byte handle");
            match ctx.ipc_open(IpcHandle(bytes)) {
                Ok(ptr) => {
                    peers.opened.push(ptr);
                    table[p] = ptr;
                    // Best effort: residency must never fail the transport.
                    if resident && residency_err.is_none() {
                        for (off, len) in resident_ranges(ranks, payload, page) {
                            match ctx.make_resident(ptr + off as u64, len) {
                                Ok(()) => peers.resident.push((ptr + off as u64, len)),
                                Err(e) => {
                                    residency_err = Some(Error::Gpu(e));
                                    break;
                                }
                            }
                        }
                    }
                }
                Err(e) => {
                    open_err = Some(e.into());
                    break;
                }
            }
        }
        // Every rank reports open status so auto fallback stays synced.
        let verdicts = boot.exchange(&[u8::from(open_err.is_none())])?;
        if let Some(err) = open_err {
            return Err(err);
        }
        if verdicts.iter().any(|v| v.first().copied() != Some(1)) {
            return Err(Error::Comm(CommError::Fit("peer IPC open failed".into())));
        }
        if let Some(e) = residency_err {
            eprintln!("rank {rank}: peer residency unavailable, first-touch faults stay: {e}");
        }
        let areas = DeviceBuffer::alloc(ctx, size_of_val(&table))?;
        areas.write_bytes(bytes_of(&table))?;
        let counters_bytes =
            RING * CNT_STRIDE * size_of::<u32>() + RING * MAX_RANKS * size_of::<u64>();
        let counters = DeviceBuffer::alloc(ctx, counters_bytes)?;
        counters.zero()?;
        let fault = DeviceBuffer::alloc(ctx, size_of::<u32>())?;
        fault.zero()?;
        let seq = DeviceBuffer::alloc(ctx, size_of::<u64>() + crate::TIMING_BYTES)?;
        seq.zero()?;
        ctx.upload(seq.device_ptr(), &BASE.to_ne_bytes())?;
        let timeout_ticks = spin_limit(
            D::BACKEND == Gpu::Intel,
            ctx.ticks(),
            resolved.intel_spins as u64,
        );

        Ok(P2p {
            ctx: ctx.clone(),
            kernel,
            gather_kernel,
            gather_rows_kernel,
            gather_rows_bf16_kernel,
            gather_rows_fp16_kernel,
            gather_rows_fp8_kernel,
            bf16_kernel,
            fp16_kernel,
            fp8_kernel,
            rs_kernel,
            rs_bf16_kernel,
            rs_fp16_kernel,
            rs_fp8_kernel,
            sum_norm_kernel,
            sum_norm_bf16_kernel,
            hc_post_kernel,
            hc_post_bf16_kernel,
            _peers: peers,
            _area: area,
            areas,
            counters,
            fault,
            seq,
            rank,
            ranks,
            threads,
            large_grid,
            collect_grid,
            cross,
            one_shot_max: resolved.one_shot_max,
            fused_norm: resolved.sum_add_norm,
            fused_hc_post: resolved.hc_post_sum,
            fused_max_width: resolved.fused_max_width,
            timeout_ticks,
            schedule: Schedule::Auto,
            has_pdl: ctx.platform().limits.pdl,
            pdl: false,
            timed: false,
            last: [0; 2],
            seen_paths: 0,
            broken: false,
        })
    }

    /// Overrides the schedule for tests and benchmarks.
    #[cfg(any(feature = "cuda", feature = "rocm", feature = "intel"))]
    pub fn with_schedule(mut self, schedule: Schedule) -> Self {
        self.schedule = schedule;
        self
    }

    fn read_seq(&self) -> Result<u64, Error> {
        let mut raw = [0u8; 8];
        self.ctx.download(self.seq.device_ptr(), &mut raw)?;
        Ok(u64::from_ne_bytes(raw))
    }

    fn prepare(
        &self,
        bytes: usize,
        scatter_bytes: usize,
        from: u64,
        to: u64,
        large_grid: Option<u32>,
    ) -> Result<(u32, u32, KernelArgs), Error> {
        let (sched, grid) = self.plan_launch(bytes, scatter_bytes, large_grid)?;
        let mut args = KernelArgs::new();
        args.device_ptr(self.areas.device_ptr())
            .device_ptr(self.counters.device_ptr())
            .device_ptr(self.fault.device_ptr())
            .device_ptr(self.seq.device_ptr())
            .u64(from)
            .u64(to);
        Ok((sched, grid, args))
    }

    /// Picks `(sched, grid)` for one payload.
    fn plan_launch(
        &self,
        bytes: usize,
        scatter_bytes: usize,
        large_grid: Option<u32>,
    ) -> Result<(u32, u32), Error> {
        if self.broken {
            return Err(Error::Plan("an earlier p2p sum failed".into()));
        }
        let (mut sched, mut grid) =
            pick(bytes, scatter_bytes, self.ranks, self.schedule, self.cross);
        if D::BACKEND == Gpu::Intel {
            let auto = self.schedule == Schedule::Auto;
            sched = intel_sched(auto, sched, grid, self.ranks, bytes, self.one_shot_max);
        }
        if grid > 1 {
            grid = large_grid.unwrap_or(grid);
            if self.ctx.active_lane() != 0 {
                let cap = (self.ctx.platform().units as u32 / 6).clamp(4, 16);
                grid = grid.min(cap);
            }
        }
        Ok((sched, grid))
    }

    fn finish_launch(
        &self,
        kernel: &<D as Device>::Kernel,
        sched: u32,
        grid: u32,
        mut args: KernelArgs,
    ) -> Result<(), Error> {
        args.u32(self.ranks)
            .u32(self.rank)
            .u32(sched)
            .u64(self.timeout_ticks);
        self.ctx.programmatic(self.pdl);
        Ok(self
            .ctx
            .launch(kernel, (grid, 1, 1), (self.threads, 1, 1), 0, &mut args)?)
    }

    /// Reports each sum path once per rank.
    fn report_path(&mut self, sched: u32, bf16: bool, wire: DType, grid: u32, n: u32) {
        let wire_code = match wire {
            DType::Bf16 => 1u64,
            DType::F16 => 2,
            DType::Fp8 => 3,
            _ => 0,
        };
        let code = u64::from(sched & 7) | (u64::from(bf16) << 3) | (wire_code << 4);
        let bit = 1u64 << code;
        if self.seen_paths & bit != 0 {
            return;
        }
        self.seen_paths |= bit;
        let io = if bf16 { "bf16" } else { "f32" };
        eprintln!(
            "rank {}: all_reduce p2p_{} {} (wire {}, grid {}, elems {})",
            self.rank,
            io,
            path_name(sched),
            wire_name(wire),
            grid,
            n
        );
    }

    /// Reports each fused consumer path once per rank.
    fn report_fused(&mut self, fused: u64, io_bf16: bool, wire: DType, n: u32) {
        let wire_code = match wire {
            DType::Bf16 => 1u64,
            DType::F16 => 2,
            DType::Fp8 => 3,
            _ => 0,
        };
        let code = 4 | (u64::from(io_bf16) << 3) | (wire_code << 4) | (fused << 7);
        let bit = 1u64 << code;
        if self.seen_paths & bit != 0 {
            return;
        }
        self.seen_paths |= bit;
        let io = if io_bf16 { "bf16" } else { "f32" };
        let name = if fused == FUSED_HC_POST {
            "hc_post"
        } else {
            "sum_add_norm"
        };
        eprintln!(
            "rank {}: all_reduce p2p_{} one_shot+{name} (wire {}, grid 1, elems {n})",
            self.rank,
            io,
            wire_name(wire)
        );
    }

    fn launch_sum(
        &mut self,
        from: u64,
        to: u64,
        n: u32,
        wire: DType,
        bf16: bool,
    ) -> Result<(), Error> {
        let elems = n as usize;
        let elem_bytes = if bf16 { 2 } else { 4 };
        let (sched, grid, mut args) = self.prepare(
            elems * elem_bytes,
            wire_bytes(elems, wire),
            from,
            to,
            Some(self.large_grid),
        )?;
        let sched = if bf16 { sched | SCHED_IO_BF16 } else { sched };
        args.u32(n);
        self.report_path(sched, bf16, wire, grid, n);
        let kernel = match wire {
            DType::Bf16 => &self.bf16_kernel,
            DType::F16 => &self.fp16_kernel,
            DType::Fp8 => &self.fp8_kernel,
            _ => &self.kernel,
        };
        self.finish_launch(kernel, sched, grid, args)
    }

    /// Queues the fused all-reduce + residual add + RMS norm, or declines.
    fn launch_sum_add_norm(&mut self, a: AddNorm) -> Result<bool, Error> {
        if !self.fused_norm || self.broken {
            return Ok(false);
        }
        let Some(len) = a.rows.checked_mul(a.width) else {
            return Ok(false);
        };
        if a.rows == 0
            || a.width == 0
            || !matches!(a.wire, DType::F32 | DType::Bf16)
            || !a.width.is_multiple_of(4)
            || a.width > self.fused_max_width
        {
            return Ok(false);
        }
        let bytes = len * if a.io_bf16 { 2 } else { 4 };
        let wbytes = wire_bytes(len, a.wire);
        if wbytes > wire_chunk(a.wire) {
            return Ok(false);
        }
        let Some(kernel) =
            fused_by_wire(&self.sum_norm_kernel, &self.sum_norm_bf16_kernel, a.wire).cloned()
        else {
            return Ok(false);
        };
        let (sched, grid) = self.plan_launch(bytes, wbytes, Some(1))?;
        // The fused consumer is one CTA, so only the one-shot path qualifies.
        if sched & 7 != 4 || grid != 1 {
            return Ok(false);
        }
        let sched = if a.io_bf16 {
            sched | SCHED_IO_BF16
        } else {
            sched
        };
        let mut args = KernelArgs::new();
        args.device_ptr(self.areas.device_ptr())
            .device_ptr(self.counters.device_ptr())
            .device_ptr(self.fault.device_ptr())
            .device_ptr(self.seq.device_ptr())
            .u64(a.from)
            .u64(a.resid)
            .u64(a.weight)
            .u64(a.out)
            .u64(a.save.unwrap_or(0))
            .u32(a.rows as u32)
            .u32(a.width as u32)
            .u32(a.eps.to_bits())
            .u32(u32::from(a.w_bf16));
        self.report_fused(FUSED_ADD_NORM, a.io_bf16, a.wire, len as u32);
        self.finish_launch(&kernel, sched, 1, args)?;
        Ok(true)
    }

    /// Queues the fused all-reduce + hyper-connection post-mix, or declines.
    fn launch_hc_post(&mut self, a: HcPostSum) -> Result<bool, Error> {
        if !self.fused_hc_post || self.broken || !hc_post_fusable(&a) {
            return Ok(false);
        }
        let Some(len) = a.rows.checked_mul(a.hidden) else {
            return Ok(false);
        };
        let bytes = len * if a.io_bf16 { 2 } else { 4 };
        let wbytes = wire_bytes(len, a.wire);
        if wbytes > wire_chunk(a.wire) {
            return Ok(false);
        }
        let Some(kernel) =
            fused_by_wire(&self.hc_post_kernel, &self.hc_post_bf16_kernel, a.wire).cloned()
        else {
            return Ok(false);
        };
        let (sched, grid) = self.plan_launch(bytes, wbytes, Some(1))?;
        if sched & 7 != 4 || grid != 1 {
            return Ok(false);
        }
        let sched = if a.io_bf16 {
            sched | SCHED_IO_BF16
        } else {
            sched
        };
        let mut args = KernelArgs::new();
        args.device_ptr(self.areas.device_ptr())
            .device_ptr(self.counters.device_ptr())
            .device_ptr(self.fault.device_ptr())
            .device_ptr(self.seq.device_ptr())
            .u64(a.from)
            .u64(a.hyper)
            .u64(a.inj)
            .u64(a.out)
            .u32(a.rows as u32)
            .u32(a.hc as u32)
            .u32(a.hidden as u32)
            .u32(u32::from(a.flags));
        self.report_fused(FUSED_HC_POST, a.io_bf16, a.wire, len as u32);
        self.finish_launch(&kernel, sched, 1, args)?;
        Ok(true)
    }

    fn launch_gather(
        &mut self,
        from: u64,
        to: u64,
        part: u32,
        total: u32,
        rows: u32,
        bf16: bool,
    ) -> Result<(), Error> {
        let bytes = total as usize * if bf16 { 2 } else { 4 };
        let (sched, grid, mut args) = self.prepare(bytes, bytes, from, to, None)?;
        let sched = if bf16 { sched | SCHED_IO_BF16 } else { sched };
        args.u32(part).u32(total).u32(rows);
        self.finish_launch(&self.gather_kernel, sched, grid, args)
    }

    fn launch_rs(
        &mut self,
        from: u64,
        to: u64,
        slice: (u32, u32, u32),
        wire: DType,
        bf16: bool,
    ) -> Result<(), Error> {
        let (start, len, total) = slice;
        let even = len > 0
            && u64::from(start) == u64::from(self.rank) * u64::from(len)
            && u64::from(len) * u64::from(self.ranks) == u64::from(total);
        let elem_bytes = if bf16 { 2 } else { 4 };
        let bytes = if even { len as usize } else { total as usize } * elem_bytes;
        let grid_hint = if bytes >= COLLECT_GRID_BYTES {
            self.collect_grid
        } else {
            self.large_grid
        };
        let (sched, grid, mut args) = self.prepare(bytes, bytes, from, to, Some(grid_hint))?;
        let sched = if bf16 { sched | SCHED_IO_BF16 } else { sched };
        args.u32(start).u32(len).u32(total);
        let kernel = match wire {
            DType::Bf16 => &self.rs_bf16_kernel,
            DType::F16 => &self.rs_fp16_kernel,
            DType::Fp8 => &self.rs_fp8_kernel,
            _ => &self.rs_kernel,
        };
        self.finish_launch(kernel, sched, grid, args)
    }

    fn launch_gather_rows(
        &mut self,
        from: u64,
        to: u64,
        slice: (u32, u32, u32),
        bytes: usize,
        wire: DType,
        bf16: bool,
    ) -> Result<(), Error> {
        let (start, part, limit) = slice;
        let grid_hint = if bytes >= COLLECT_GRID_BYTES {
            self.collect_grid
        } else {
            self.large_grid
        };
        let (sched, grid, mut args) = self.prepare(bytes, bytes, from, to, Some(grid_hint))?;
        let sched = if bf16 { sched | SCHED_IO_BF16 } else { sched };
        args.u32(start).u32(part).u32(limit);
        let kernel = match wire {
            DType::Bf16 => &self.gather_rows_bf16_kernel,
            DType::F16 => &self.gather_rows_fp16_kernel,
            DType::Fp8 => &self.gather_rows_fp8_kernel,
            _ => &self.gather_rows_kernel,
        };
        self.finish_launch(kernel, sched, grid, args)
    }

    fn gather_typed(
        &mut self,
        from: u64,
        to: u64,
        part: usize,
        total: usize,
        rows: usize,
        bf16: bool,
    ) -> Result<bool, tessera_run::Error> {
        self.check_alive()?;
        let max_cols = if bf16 { H16_MAX_FLOATS } else { MAX_FLOATS };
        let fits = rows > 0
            && part > 0
            && total > 0
            && part.is_multiple_of(rows)
            && total.is_multiple_of(rows)
            && total / rows <= max_cols;
        if !fits {
            return Ok(false);
        }
        let (Ok(part), Ok(total), Ok(rows)) = (
            u32::try_from(part),
            u32::try_from(total),
            u32::try_from(rows),
        ) else {
            return Ok(false);
        };
        self.launch_gather(from, to, part, total, rows, bf16)
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))?;
        Ok(true)
    }

    fn check_alive(&self) -> Result<(), tessera_run::Error> {
        if self.broken {
            return Err(tessera_run::Error::Sums(Box::new(Error::Plan(
                "an earlier p2p sum failed".into(),
            ))));
        }
        Ok(())
    }

    fn check_wire(&self, wire: DType) -> Result<(), tessera_run::Error> {
        if !self.carries(wire) {
            return Err(tessera_run::Error::Wire(wire));
        }
        self.check_alive()
    }

    fn sum_typed(
        &mut self,
        from: u64,
        to: u64,
        len: usize,
        wire: DType,
        bf16: bool,
    ) -> Result<(), tessera_run::Error> {
        self.check_wire(wire)?;
        let n = u32::try_from(len).map_err(|_| tessera_run::Error::SumTooLong(len))?;
        if n == 0 {
            return Ok(());
        }
        self.launch_sum(from, to, n, wire, bf16)
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }

    fn status(&mut self) -> Result<(), Error> {
        self.ctx.finish()?;
        let mut raw = [0u8; 4];
        self.fault.read_bytes(&mut raw)?;
        let code = u32::from_ne_bytes(raw);
        if code != 0 {
            self.broken = true;
            return Err(Error::Fault {
                code: Status(code),
                pool: 0,
                ordinal: self.read_seq().unwrap_or(BASE),
            });
        }
        Ok(())
    }
}

impl<D> Sum for P2p<D>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    // Peer GPUs read each other over the host's PCIe.
    fn shares_bus(&self) -> bool {
        true
    }

    fn sum(
        &mut self,
        from: u64,
        to: u64,
        len: usize,
        wire: DType,
    ) -> Result<(), tessera_run::Error> {
        self.sum_typed(from, to, len, wire, false)
    }

    fn wire(&self) -> DType {
        DType::Bf16
    }

    fn sum_bf16(
        &mut self,
        from: u64,
        to: u64,
        len: usize,
        wire: DType,
    ) -> Result<bool, tessera_run::Error> {
        self.sum_typed(from, to, len, wire, true)?;
        Ok(true)
    }

    fn carries(&self, wire: DType) -> bool {
        matches!(wire, DType::F32 | DType::Bf16 | DType::F16 | DType::Fp8)
    }

    fn sum_add_norm(&mut self, args: AddNorm) -> Result<bool, tessera_run::Error> {
        if !self.carries(args.wire) {
            return Err(tessera_run::Error::Wire(args.wire));
        }
        self.launch_sum_add_norm(args)
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }

    fn sum_hc_post(&mut self, args: HcPostSum) -> Result<bool, tessera_run::Error> {
        if !self.carries(args.wire) {
            return Err(tessera_run::Error::Wire(args.wire));
        }
        self.launch_hc_post(args)
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }

    fn gather(
        &mut self,
        from: u64,
        to: u64,
        part: usize,
        total: usize,
        rows: usize,
    ) -> Result<bool, tessera_run::Error> {
        self.gather_typed(from, to, part, total, rows, false)
    }

    fn gather_parts(&mut self, op: tessera_run::GatherOp<'_>) -> Result<bool, tessera_run::Error> {
        self.gather_typed(op.from, op.to, op.part, op.total, op.rows, op.bf16)
    }

    fn gather_bf16(
        &mut self,
        from: u64,
        to: u64,
        part: usize,
        total: usize,
        rows: usize,
    ) -> Result<bool, tessera_run::Error> {
        self.gather_typed(from, to, part, total, rows, true)
    }

    fn reduce_scatter(&mut self, op: tessera_run::SliceOp) -> Result<bool, tessera_run::Error> {
        self.check_wire(op.wire)?;
        if op.total == 0 {
            return Ok(true);
        }
        if op.start > op.total || op.len > op.total - op.start {
            return Ok(false);
        }
        let (Ok(start), Ok(len), Ok(total)) = (
            u32::try_from(op.start),
            u32::try_from(op.len),
            u32::try_from(op.total),
        ) else {
            return Ok(false);
        };
        self.launch_rs(op.from, op.to, (start, len, total), op.wire, op.bf16)
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))?;
        Ok(true)
    }

    fn gather_rows(&mut self, op: tessera_run::SliceOp) -> Result<bool, tessera_run::Error> {
        self.check_wire(op.wire)?;
        let (from, to, start, part, total, wire) =
            (op.from, op.to, op.start, op.len, op.total, op.wire);
        if total == 0 {
            return Ok(false);
        }
        let ranks = self.ranks as usize;
        let even = part > 0 && start == self.rank as usize * part && part * ranks == total;
        if !even && (total > wire_chunk(wire) || (part == 0 && start == 0)) {
            return Ok(false);
        }
        let limit = if even { part } else { 1 };
        let (Ok(start_u), Ok(part_u), Ok(limit_u)) = (
            u32::try_from(start),
            u32::try_from(part),
            u32::try_from(limit),
        ) else {
            return Ok(false);
        };
        let bytes = total * if op.bf16 { 2 } else { 4 };
        self.launch_gather_rows(from, to, (start_u, part_u, limit_u), bytes, wire, op.bf16)
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))?;
        Ok(true)
    }

    fn capturable(&self) -> bool {
        true
    }

    fn set_pdl(&mut self, on: bool) {
        self.pdl = on && self.has_pdl;
    }

    fn check(&mut self) -> Result<(), tessera_run::Error> {
        self.status()
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }

    fn timing(&mut self, on: bool) {
        if self.timed != on {
            self.timed = on;
            crate::write_timed(&self.ctx, self.seq.device_ptr() + 8, on);
        }
    }

    fn spent(&mut self) -> Result<Option<[f64; 2]>, tessera_run::Error> {
        if !self.timed || D::BACKEND == Gpu::Intel {
            return Ok(None);
        }
        crate::read_ticks(&self.ctx, self.seq.device_ptr() + 16, &mut self.last)
            .map(Some)
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }
}

struct Start<'a>(&'a mut dyn Transport, &'a Knobs);

impl OnGpu for Start<'_> {
    type Out = Result<Box<dyn Sum>, Error>;

    fn on<D: Device + Launch<Kernel = <D as Device>::Kernel>>(self) -> Self::Out {
        Ok(Box::new(P2p::on(cached_context::<D>()?, self.0, self.1)?))
    }
}

/// Direct P2P sums on the GPU `gpu` names.
pub fn open(
    gpu: Option<Gpu>,
    boot: &mut dyn Transport,
    knobs: &Knobs,
) -> Result<Box<dyn Sum>, Error> {
    let gpu = gpu.filter(|b| b.persistent() || *b == Gpu::Intel);
    dispatch(gpu, Start(boot, knobs))
        .unwrap_or_else(|_| Err(Error::Plan("p2p needs a CUDA, ROCm or Intel GPU".into())))
}
