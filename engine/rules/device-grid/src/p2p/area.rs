//! Peer memory setup and rank agreement.

use super::agree::{self, Setting};
use super::fused::{LAST_ACKS, Peers, intel_defines, last_acks_source};
#[cfg(target_os = "linux")]
use super::shm;
use super::{
    BASE, CommError, Device, DeviceBuffer, Error, Gpu, KernelArgs, Launch, MAX_RANKS, P2p,
    P2pKnobs, Transport, ack_offset, area_bytes, bytes_of, resident_payload, resident_ranges,
};
use std::time::{Duration, Instant};
use tessera_gpukit::device::IpcHandle;

pub(super) fn agree<T>(
    boot: &mut dyn Transport,
    local: Result<T, Error>,
    failure: &str,
    shared: &[Setting],
) -> Result<T, Error> {
    let verdicts = boot.exchange(&agree::verdict(local.is_ok(), shared))?;
    let value = local?;
    if verdicts.len() != boot.ranks() as usize || verdicts.iter().any(|v| v.first() != Some(&1)) {
        return Err(CommError::Fit(failure.into()).into());
    }
    agree::check(&verdicts, shared)?;
    Ok(value)
}

/// Tells all peers that this rank has read an exchange.
pub(super) type LastAcks = Box<dyn Fn(u64) -> Result<(), Error> + Send>;

pub(super) enum Area<D: Device> {
    Ipc {
        _peers: Peers<D>,
        buffer: DeviceBuffer<D>,
        /// Only where small programs leave acks to the next exchange.
        last_acks: Option<LastAcks>,
    },
    #[cfg(target_os = "linux")]
    Shm(shm::ShmArea<D>),
}

impl<D> Area<D>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    /// The program that acks an exchange which no other follows.
    fn last_acks(
        ctx: &D,
        rank: u32,
        resolved: &P2pKnobs,
        table: [u64; MAX_RANKS],
    ) -> Result<LastAcks, Error> {
        let text = intel_defines(resolved) + &last_acks_source();
        let kernel = ctx.compile_with(&text, LAST_ACKS, &["-cl-std=CL2.0"])?;
        let ctx = ctx.clone();
        Ok(Box::new(move |seq| {
            let mut args = KernelArgs::new();
            for area in &table[..4] {
                args.u64(*area);
            }
            args.u64(seq).u32(rank);
            ctx.launch(&kernel, (1, 1, 1), (16, 1, 1), 0, &mut args)?;
            ctx.finish()?;
            Ok(())
        }))
    }

    pub(super) fn open(
        ctx: &D,
        boot: &mut dyn Transport,
        resolved: &P2pKnobs,
        table: &mut [u64; MAX_RANKS],
    ) -> Result<Self, Error> {
        let (rank, ranks) = (boot.rank(), boot.ranks());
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
        let wanted = resolved.owes_acks() && D::BACKEND == Gpu::Intel && ranks == 4;
        let last_acks = (wanted && open_err.is_none())
            .then(|| Self::last_acks(ctx, rank, resolved, *table))
            .transpose()
            .unwrap_or_else(|e| {
                open_err = Some(e);
                None
            });
        // Every rank reports open status so auto fallback stays synced.
        let verdicts = boot.exchange(&[u8::from(open_err.is_none())])?;
        if open_err.is_some()
            || verdicts.len() != ranks as usize
            || verdicts.iter().any(|v| v.as_slice() != [1])
        {
            let err =
                open_err.unwrap_or_else(|| CommError::Fit("peer IPC open failed".into()).into());
            #[cfg(target_os = "linux")]
            if D::BACKEND == Gpu::Cuda {
                drop(peers);
                // Close every import before freeing exported memory.
                boot.exchange(&[])?;
                drop(area);
                return shm::register(ctx, boot, table, err).map(Self::Shm);
            }
            return Err(err);
        }
        if let Some(e) = residency_err {
            eprintln!("rank {rank}: peer residency unavailable, first-touch faults stay: {e}");
        }
        Ok(Self::Ipc {
            _peers: peers,
            buffer: area,
            last_acks,
        })
    }
}

/// How long drop waits for peers' final acks.
const DRAIN: Duration = Duration::from_secs(2);

/// Whether every peer of `me` has read exchange `want`.
pub(super) fn acked(raw: &[u8], stride: usize, me: u32, want: u64) -> bool {
    let (words, _) = raw.as_chunks::<8>();
    let mut acks = words.iter().step_by(stride).zip(0..);
    acks.all(|(ack, peer)| peer == me || u64::from_ne_bytes(*ack) >= want)
}

impl<D: Device> Drop for P2p<D> {
    fn drop(&mut self) {
        let ended = self.ctx.finish().is_ok();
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
        // These acks lack a next exchange. All reads have ended.
        if let Area::Ipc {
            last_acks: Some(ack),
            ..
        } = &self.area
            && ended
            && let Err(e) = ack(want)
        {
            eprintln!("rank {}: last p2p acks: {e}", self.rank);
        }
        let stride = if D::BACKEND == Gpu::Intel { 8 } else { 1 };
        let offset = ack_offset(self.ranks);
        let mut raw = vec![0u8; self.ranks as usize * stride * 8];
        let start = Instant::now();
        while start.elapsed() < DRAIN {
            match &self.area {
                Area::Ipc { buffer, .. } => {
                    let ptr = buffer.device_ptr() + offset as u64;
                    if self.ctx.download(ptr, &mut raw).is_err() {
                        break;
                    }
                }
                #[cfg(target_os = "linux")]
                Area::Shm(area) => area.read_acks(&mut raw),
            }
            if acked(&raw, stride, self.rank, want) {
                break;
            }
            std::thread::sleep(Duration::from_micros(100));
        }
    }
}
