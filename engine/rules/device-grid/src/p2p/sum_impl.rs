//! `tessera_run::Sum` trait implementation and entry point for `P2p`.

use tessera_device::resident::Error;
use tessera_engine_comm::Transport;
use tessera_gpukit::backend::{Backend as Gpu, OnGpu, dispatch};
use tessera_gpukit::device::{Device, cached_context};
use tessera_gpukit::launch::Launch;
use tessera_lower::Knobs;
use tessera_mem::DType;
use tessera_run::{AddNorm, HcPostSum, Sum};

use super::{P2p, fused, wire_chunk};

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
        fused::launch_sum_add_norm(self, args).map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }

    fn sum_hc_post(&mut self, args: HcPostSum) -> Result<bool, tessera_run::Error> {
        if !self.carries(args.wire) {
            return Err(tessera_run::Error::Wire(args.wire));
        }
        fused::launch_hc_post(self, args).map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }

    fn gather(
        &mut self,
        from: u64,
        to: u64,
        part: usize,
        total: usize,
        rows: usize,
    ) -> Result<bool, tessera_run::Error> {
        if rows == 0 || !part.is_multiple_of(rows) || part * self.ranks as usize != total {
            return Ok(false);
        }
        let my_off = self.rank as usize * (part / rows);
        self.gather_typed(from, to, (part, total, rows, my_off), false)
    }

    fn gather_parts(&mut self, op: tessera_run::GatherOp<'_>) -> Result<bool, tessera_run::Error> {
        let rank = self.rank as usize;
        if op.widths.len() != self.ranks as usize || op.widths[rank] * op.rows != op.part {
            return Ok(false);
        }
        let my_off: usize = op.widths[..rank].iter().sum();
        self.gather_typed(
            op.from,
            op.to,
            (op.part, op.total, op.rows, my_off),
            op.bf16,
        )
    }

    fn gather_bf16(
        &mut self,
        from: u64,
        to: u64,
        part: usize,
        total: usize,
        rows: usize,
    ) -> Result<bool, tessera_run::Error> {
        if rows == 0 || !part.is_multiple_of(rows) || part * self.ranks as usize != total {
            return Ok(false);
        }
        let my_off = self.rank as usize * (part / rows);
        self.gather_typed(from, to, (part, total, rows, my_off), true)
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
