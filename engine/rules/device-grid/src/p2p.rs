//! Direct GPU-to-GPU all-reduce over IPC and SM stores.

use std::time::{Duration, Instant};
use tessera_device::resident::{Error, Status, backend};
use tessera_device::{Options, flatten};
use tessera_engine_comm::{Error as CommError, Transport};
use tessera_gpukit::backend::Backend as Gpu;
use tessera_gpukit::device::{Device, DeviceBuffer, IpcHandle};
use tessera_gpukit::launch::{KernelArgs, Launch};
use tessera_lower::Knobs;
use tessera_mem::{Backing, DType};
use tessera_run::{AddNorm, HcPostSum, Sum};

pub(crate) mod fused;
#[cfg(test)]
mod fused_test;
mod plan;
mod sum_impl;
pub(crate) mod topo;
pub(crate) mod v2;
#[cfg(test)]
mod xe2_test;

pub use plan::Schedule;
pub use sum_impl::open;

use self::topo::Topo;
use self::v2::V2Kernels;
#[cfg(test)]
pub(crate) use fused::ONE_SHOT_MAX;
use fused::Peers;
pub(crate) use fused::{
    HC_POST_BF16_ENTRY, HC_POST_ENTRY, SUM_NORM_BF16_ENTRY, SUM_NORM_ENTRY, ack_offset, area_bytes,
    intel_sched, intel_source, resident_payload, resident_ranges, source,
};
#[cfg(test)]
pub(crate) use plan::LARGE_GRID;
pub(crate) use plan::{
    COLLECT_GRID_BYTES, lane_clamp, pick, resolve_knobs, resolved_grids, spin_limit, sum_grid_hint,
};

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
/// Kernel helper and log name of the pair-tree schedule.
pub(crate) const PAIR_TREE_FN: &str = "pair_tree";
/// Intra-pair reduce helper the pair tree and fused consumers share.
#[cfg(test)]
pub(crate) const PAIR_EXCHANGE_FN: &str = "pair_exchange";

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
/// Byte threshold switching multi-rank sums to reduce-scatter and all-gather.
const SCATTER_CROSSOVER: usize = 256 << 10;

const BASE: u64 = 3;
const RING: usize = 4;
const CNT_STRIDE: usize = MAX_RANKS + 2;
const MAX_THREADS: u32 = 256;
/// Bit flag in `sched` selecting BF16 input and output buffers.
const SCHED_IO_BF16: u32 = 8;
/// Bit flag in `sched` for the pair-tree protocol.
pub(crate) const SCHED_PAIR: u32 = 16;
/// Bit flag in `sched` selecting the lean fence diet.
pub(crate) const SCHED_LEAN_FENCE: u32 = 32;
/// Environment kill switch restoring the pre-diet fences.
pub(crate) const DISABLE_LEAN_FENCE_ENV: &str = "TESSERA_DISABLE_P2P_LEAN_FENCE";
/// Payload bytes where `Auto` leaves fan-out, then picks scatter.
pub(crate) const CROSS: [usize; 2] = [CROSSOVER, SCATTER_CROSSOVER];

/// Reads `TESSERA_DISABLE_P2P_LEAN_FENCE` at context startup.
#[allow(
    clippy::disallowed_methods,
    reason = "runtime kill switch for the lean-fence paired A/B attribution"
)]
fn lean_fence_enabled() -> bool {
    match std::env::var(DISABLE_LEAN_FENCE_ENV) {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        Err(_) => true,
    }
}

/// Resolves the sum topology for one context open.
pub(crate) fn resolve_intel_topo(
    default_topo: Topo,
    override_topo: Option<Topo>,
    intel: bool,
    ranks: u32,
    pair_v2: bool,
) -> Topo {
    match override_topo {
        Some(t) => t,
        None if intel && ranks == topo::PAIR_RANKS && pair_v2 => Topo::Pair,
        None => default_topo,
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
    /// Fused all-reduce consumers, absent when the backend lacks one.
    sum_norm_kernel: Option<D::Kernel>,
    sum_norm_bf16_kernel: Option<D::Kernel>,
    hc_post_kernel: Option<D::Kernel>,
    hc_post_bf16_kernel: Option<D::Kernel>,
    /// Intel Xe2 V2 SIMD32 kernels (`TESSERA_DISABLE_INTEL_P2P_V2=1` disables).
    v2: V2Kernels<D>,
    v2_enabled: bool,
    /// Whether the pair-tree V2 path serves `SCHED_PAIR` sums.
    pair_v2: bool,
    /// Whether the lean fence and poll-cadence diet rides `SCHED_LEAN_FENCE`.
    lean_fence: bool,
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
    /// Peer-slot bytes the first large sum makes resident.
    resident_large_bytes: usize,
    /// Whether large-sum peer residency is available.
    resident_large: bool,
    /// The large-sum residency pass has run (it claims ranges once).
    large_resident: bool,
    /// Whether the fused norm / hc-post consumers are enabled.
    fused_norm: bool,
    fused_hc_post: bool,
    /// Widest row the fused norm caches in registers.
    fused_max_width: usize,
    /// Sum protocol the group's bridge topology asks for.
    topo: Topo,
    /// An operator-set `topo=1` bypasses the pair tree size gate.
    topo_forced: bool,
    timeout_ticks: u64,
    schedule: Schedule,
    has_pdl: bool,
    pdl: bool,
    timed: bool,
    last: [u64; 2],
    /// Distinct sum paths already reported for this rank.
    seen_paths: u64,
    /// Distinct Intel V2 paths already reported for this rank.
    seen_v2: u64,
    broken: bool,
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
        // Fused consumers are Intel-only and best effort.

        // A compile failure leaves the unfused path in place.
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
        let v2_enabled = D::BACKEND == Gpu::Intel && v2::intel_v2_enabled();
        let pair_v2 = v2_enabled && v2::pair_v2_enabled();
        let lean_fence = lean_fence_enabled();
        let topo = resolve_intel_topo(
            resolved.topo,
            resolved.topo_override,
            D::BACKEND == Gpu::Intel,
            ranks,
            pair_v2,
        );
        let topo_forced = resolved.topo_override == Some(Topo::Pair);
        let v2 = if v2_enabled {
            V2Kernels::compile(rank, compile)
        } else {
            V2Kernels::none()
        };

        // Residency is Intel-only, like the fused consumers above.
        let resident = resolved.resident && D::BACKEND == Gpu::Intel;
        let page = ctx.resident_page(area_bytes(ranks));
        let payload = resident_payload(resolved.one_shot_max);
        // Page padding keeps every residency range aligned in bounds.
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
        // Large sums extend residency only when imports worked.
        let resident_large = resident && residency_err.is_none();
        if let Some(e) = residency_err {
            eprintln!("rank {rank}: peer residency unavailable, first-touch faults stay: {e}");
        }
        let areas = DeviceBuffer::alloc(ctx, size_of_val(&table))?;
        areas.write_bytes(bytes_of(&table))?;
        let counters_bytes =
            RING * CNT_STRIDE * size_of::<u32>() + RING * 2 * MAX_RANKS * size_of::<u64>();
        let counters = DeviceBuffer::alloc(ctx, counters_bytes)?;
        counters.zero()?;
        // Pinned fault word reads as host memory once drained.
        let mut fault = DeviceBuffer::pinned(ctx, size_of::<u32>())
            .or_else(|_| DeviceBuffer::alloc(ctx, size_of::<u32>()))?;
        match fault.mapped_mut() {
            // Plain store, no queued fill to outlive the first `status`.
            Some(host) => host[..size_of::<u32>()].fill(0),
            None => fault.zero()?,
        }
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
            v2,
            v2_enabled,
            pair_v2,
            lean_fence,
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
            resident_large_bytes: resolved.resident_large_bytes,
            resident_large,
            large_resident: false,
            fused_norm: resolved.sum_add_norm,
            fused_hc_post: resolved.hc_post_sum,
            fused_max_width: resolved.fused_max_width,
            topo,
            topo_forced,
            timeout_ticks,
            schedule: Schedule::Auto,
            has_pdl: ctx.platform().limits.pdl,
            pdl: false,
            timed: false,
            last: [0; 2],
            seen_paths: 0,
            seen_v2: 0,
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
        sum: bool,
    ) -> Result<(u32, u32, KernelArgs), Error> {
        let (sched, grid) = self.plan_launch(bytes, scatter_bytes, large_grid, sum)?;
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
        sum: bool,
    ) -> Result<(u32, u32), Error> {
        if self.broken {
            return Err(Error::Plan("an earlier p2p sum failed".into()));
        }
        let (mut sched, mut grid) =
            pick(bytes, scatter_bytes, self.ranks, self.schedule, self.cross);
        if grid > 1 {
            grid = large_grid.unwrap_or(grid);
            if self.ctx.active_lane() != 0 {
                grid = lane_clamp(grid, self.ctx.platform().units as u32, bytes, self.cross[1]);
            }
        }
        if D::BACKEND == Gpu::Intel && sum {
            let auto = self.schedule == Schedule::Auto;
            (sched, grid) = intel_sched(auto, sched, grid, self.ranks, bytes, self.one_shot_max);
        }
        Ok((sched, grid))
    }

    /// Adds the pair-tree bit where the topology allows it.
    fn pair_sched(&self, wire: DType, wbytes: usize, sched: u32, grid: u32) -> u32 {
        topo::pair_sched(
            self.topo,
            self.ranks,
            wire,
            wbytes,
            sched,
            grid,
            self.topo_forced,
        )
    }

    /// Adds the lean-diet bit to a V2 launch's `sched` word.
    fn v2_sched(&self, sched: u32) -> u32 {
        if self.lean_fence {
            sched | SCHED_LEAN_FENCE
        } else {
            sched
        }
    }

    /// The V2 one-shot kernel for a sum, or `None`.
    fn oneshot_v2_kernel(
        &self,
        wire: DType,
        sched: u32,
        grid: u32,
        elems: usize,
    ) -> Option<(<D as Device>::Kernel, &'static str)> {
        let pair = sched & SCHED_PAIR != 0;
        let ok = if pair {
            v2::use_oneshot_v2_pair(self.pair_v2, self.ranks, wire, sched, grid, elems)
        } else {
            v2::use_oneshot_v2(self.v2_enabled, self.ranks, wire, sched, grid, elems)
        };
        if !ok {
            return None;
        }
        let kernel = if pair {
            self.v2.oneshot_pair_for(wire)
        } else {
            self.v2.oneshot_for(wire)
        };
        let path = if pair {
            "one_shot_pair_v2"
        } else {
            "one_shot_v2"
        };
        kernel.cloned().map(|k| (k, path))
    }

    /// Claims `resident_large_bytes` per slot once, best effort.
    fn ensure_large_resident(&mut self, wbytes: usize) {
        if self.large_resident
            || !self.resident_large
            || self.resident_large_bytes == 0
            || wbytes < self.cross[1]
        {
            return;
        }
        self.large_resident = true;
        let page = self.ctx.resident_page(area_bytes(self.ranks));
        let payload = self.resident_large_bytes.min(MAX_BYTES);
        let ranges = resident_ranges(self.ranks, payload, page);
        for &ptr in &self._peers.opened {
            for &(off, len) in &ranges {
                // Best effort: a failed claim leaves paging as it was.
                match self.ctx.make_resident(ptr + off as u64, len) {
                    Ok(()) => self._peers.resident.push((ptr + off as u64, len)),
                    Err(e) => {
                        eprintln!(
                            "rank {}: large peer residency unavailable, first-touch faults stay: {e}",
                            self.rank
                        );
                        return;
                    }
                }
            }
        }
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
        let wbytes = wire_bytes(elems, wire);
        let grid_hint = sum_grid_hint(self.ranks, wbytes, self.collect_grid, self.large_grid);
        self.ensure_large_resident(wbytes);
        let (sched, grid, mut args) =
            self.prepare(elems * elem_bytes, wbytes, from, to, Some(grid_hint), true)?;
        let sched = if bf16 { sched | SCHED_IO_BF16 } else { sched };
        let sched = self.pair_sched(wire, wbytes, sched, grid);
        args.u32(n);
        let v2_sched = self.v2_sched(sched);
        if let Some((kernel, path)) = self.oneshot_v2_kernel(wire, v2_sched, grid, elems) {
            fused::report_v2(
                &mut self.seen_v2,
                self.rank,
                0,
                "all_reduce",
                path,
                bf16,
                wire,
                grid,
                n,
            );
            return self.finish_launch(&kernel, v2_sched, grid, args);
        }
        fused::report_path(&mut self.seen_paths, self.rank, sched, bf16, wire, grid, n);
        let kernel = match wire {
            DType::Bf16 => &self.bf16_kernel,
            DType::F16 => &self.fp16_kernel,
            DType::Fp8 => &self.fp8_kernel,
            _ => &self.kernel,
        };
        self.finish_launch(kernel, sched, grid, args)
    }

    fn launch_gather(
        &mut self,
        from: u64,
        to: u64,
        shape: (u32, u32, u32, u32),
        bf16: bool,
    ) -> Result<(), Error> {
        let (part, total, rows, my_off) = shape;
        let elem_bytes = if bf16 { 2 } else { 4 };
        let part_bytes = part as usize * elem_bytes;
        let total_bytes = total as usize * elem_bytes;
        if self.v2_enabled {
            self.ensure_large_resident(part_bytes);
        }
        let grid_hint = if total_bytes >= COLLECT_GRID_BYTES {
            self.collect_grid
        } else {
            self.large_grid
        };
        let (sched, grid, mut args) =
            self.prepare(part_bytes, part_bytes, from, to, Some(grid_hint), false)?;
        let sched = if bf16 { sched | SCHED_IO_BF16 } else { sched };
        args.u32(part).u32(total).u32(rows).u32(my_off);
        self.finish_launch(&self.gather_kernel, sched, grid, args)
    }

    pub(super) fn launch_rs(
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
        let span_elems = if even { len as usize } else { total as usize };
        let bytes = span_elems * elem_bytes;
        if self.v2_enabled {
            self.ensure_large_resident(wire_bytes(span_elems, wire));
        }
        let grid_hint = if bytes >= COLLECT_GRID_BYTES {
            self.collect_grid
        } else {
            self.large_grid
        };
        let (sched, grid, mut args) =
            self.prepare(bytes, bytes, from, to, Some(grid_hint), false)?;
        let sched = if bf16 { sched | SCHED_IO_BF16 } else { sched };
        args.u32(start).u32(len).u32(total);
        if v2::use_rs_v2(
            self.v2_enabled,
            self.ranks,
            wire,
            even,
            (from, u64::from(total) * elem_bytes as u64),
            (to, u64::from(len) * elem_bytes as u64),
        ) && let Some(kernel) = self.v2.rs_for(wire).cloned()
        {
            fused::report_v2(
                &mut self.seen_v2,
                self.rank,
                1,
                "reduce_scatter",
                "rs_v2",
                bf16,
                wire,
                grid,
                len,
            );
            return self.finish_launch(&kernel, self.v2_sched(sched), grid, args);
        }
        let kernel = match wire {
            DType::Bf16 => &self.rs_bf16_kernel,
            DType::F16 => &self.rs_fp16_kernel,
            DType::Fp8 => &self.rs_fp8_kernel,
            _ => &self.rs_kernel,
        };
        self.finish_launch(kernel, sched, grid, args)
    }

    pub(super) fn launch_gather_rows(
        &mut self,
        from: u64,
        to: u64,
        slice: (u32, u32, u32),
        bytes: usize,
        wire: DType,
        bf16: bool,
    ) -> Result<(), Error> {
        let (start, part, limit) = slice;
        let elem_bytes = if bf16 { 2 } else { 4 };
        let part_elems = part as usize;
        let total_elems = bytes / elem_bytes;
        let even = part > 0
            && u64::from(start) == u64::from(self.rank) * u64::from(part)
            && limit == part
            && part_elems.checked_mul(self.ranks as usize) == Some(total_elems);
        if self.v2_enabled {
            self.ensure_large_resident(wire_bytes(part_elems, wire));
        }
        let grid_hint = if bytes >= COLLECT_GRID_BYTES {
            self.collect_grid
        } else {
            self.large_grid
        };
        let (sched, grid, mut args) =
            self.prepare(bytes, bytes, from, to, Some(grid_hint), false)?;
        let sched = if bf16 { sched | SCHED_IO_BF16 } else { sched };
        args.u32(start).u32(part).u32(limit);
        if v2::use_gr_v2(
            self.v2_enabled,
            self.ranks,
            wire,
            even,
            (from, (part_elems * elem_bytes) as u64),
            (to, bytes as u64),
        ) && let Some(kernel) = self.v2.gr_for(wire).cloned()
        {
            fused::report_v2(
                &mut self.seen_v2,
                self.rank,
                2,
                "gather_rows",
                "gr_v2",
                bf16,
                wire,
                grid,
                part,
            );
            return self.finish_launch(&kernel, self.v2_sched(sched), grid, args);
        }
        let kernel = match wire {
            DType::Bf16 => &self.gather_rows_bf16_kernel,
            DType::F16 => &self.gather_rows_fp16_kernel,
            DType::Fp8 => &self.gather_rows_fp8_kernel,
            _ => &self.gather_rows_kernel,
        };
        self.finish_launch(kernel, sched, grid, args)
    }

    pub(super) fn gather_typed(
        &mut self,
        from: u64,
        to: u64,
        shape: (usize, usize, usize, usize),
        bf16: bool,
    ) -> Result<bool, tessera_run::Error> {
        let (part, total, rows, my_off) = shape;
        self.check_alive()?;
        let max_cols = if bf16 { H16_MAX_FLOATS } else { MAX_FLOATS };
        let fits = rows > 0
            && part > 0
            && total > 0
            && part.is_multiple_of(rows)
            && total.is_multiple_of(rows)
            && total / rows <= max_cols
            && my_off <= total / rows - part / rows;
        if !fits {
            return Ok(false);
        }
        let (Ok(part), Ok(total), Ok(rows), Ok(my_off)) = (
            u32::try_from(part),
            u32::try_from(total),
            u32::try_from(rows),
            u32::try_from(my_off),
        ) else {
            return Ok(false);
        };
        self.launch_gather(from, to, (part, total, rows, my_off), bf16)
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

    pub(super) fn check_wire(&self, wire: DType) -> Result<(), tessera_run::Error> {
        if !self.carries(wire) {
            return Err(tessera_run::Error::Wire(wire));
        }
        self.check_alive()
    }

    pub(super) fn sum_typed(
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

    /// The fault word, read from pinned host memory where mapped.
    fn fault_code(&self) -> Result<u32, Error> {
        // Pinned words are coherent once the queue drained.
        if let Some(host) = self.fault.mapped() {
            let raw: [u8; 4] = host[..size_of::<u32>()].try_into().expect("4 bytes");
            return Ok(u32::from_ne_bytes(raw));
        }
        let mut raw = [0u8; 4];
        self.fault.read_bytes(&mut raw)?;
        Ok(u32::from_ne_bytes(raw))
    }

    pub(super) fn status(&mut self) -> Result<(), Error> {
        self.ctx.finish()?;
        let code = self.fault_code()?;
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
