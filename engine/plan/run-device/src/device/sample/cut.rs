//! Cuts logits rows to their best entries on Intel GPUs.

#[cfg(test)]
mod cut_test;

use super::super::Runner;
use tessera_gpukit::Error as GpuError;
use tessera_gpukit::backend::Backend;
use tessera_gpukit::device::{Device, DeviceBuffer, cached_source};
use tessera_gpukit::launch::{KernelArgs, Launch, launch_grid};
use tessera_lower::Slot;
use tessera_lower::form::F32_FORM;
use tessera_lower::module::Target;
use tessera_mem::Backing;
use tessera_run::{Best, CutRow, Error, RowCut};

const SOURCE: &str = include_str!("cut.kernel");
const ENTRY: &str = "intel_row_cut_f32";
/// Work items a row, as the kernel's `CUT_LANES`.
const LANES: u32 = 512;
/// Entries a row holds, as the kernel's `CUT_ROOM`.
const ROOM: usize = 4096;
/// Words of one row's answer: count, bar, then the entries.
const WORDS: usize = 2 + 2 * ROOM;
/// Bytes of one row's ask: row, `keep` and `drop`.
const ASK: usize = 12;

tessera_lower::knob_table! {
    kernel "sample" as CutKnobs;
    // Most logits a cut keeps, 0 reads rows whole.
    cut = 0, knob 0..=128;
    cut = 128, chip "0xe223";
    // Cut rows in batches with a grammar row.
    guided = 0, knob 0..=1;
    guided = 1, chip "0xe223";
    // Whole rows read through held pinned memory.
    stage = 0, knob 0..=1;
    stage = 1, chip "0xe223";
    // Queue a launch and its cut together, and wait once.
    behind = 0, knob 0..=1;
    behind = 1, chip "0xe223";
    // Bind the next check's plan while a draft head runs.
    early = 0, knob 0..=1;
    early = 1, chip "0xe223";
}

/// The cut kernel and its reusable buffers.
pub struct Cutter<D: Device> {
    kernel: D::Kernel,
    asks: Option<DeviceBuffer<D>>,
    out: Option<DeviceBuffer<D>>,
    /// Rows of the queued cut.
    queued: usize,
}

/// Host memory for `bytes`, kept when it is large enough.
fn roomy<'a, D: Device>(
    ctx: &D,
    held: &'a mut Option<DeviceBuffer<D>>,
    bytes: usize,
) -> Result<&'a mut DeviceBuffer<D>, GpuError> {
    if held.as_ref().is_none_or(|b| b.size() < bytes) {
        *held = Some(DeviceBuffer::pinned(ctx, bytes.next_power_of_two())?);
    }
    Ok(held.as_mut().expect("allocated above"))
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Cutter<D> {
    pub fn open() -> Result<Self, GpuError> {
        Ok(Self {
            kernel: cached_source::<D>(SOURCE, ENTRY)?,
            asks: None,
            out: None,
            queued: 0,
        })
    }

    /// Holds host memory for `rows` asks and answers.
    fn room(&mut self, ctx: &D, rows: usize) -> Result<(), GpuError> {
        let held = [(&mut self.asks, ASK), (&mut self.out, WORDS * 4)];
        for (held, bytes) in held {
            if roomy(ctx, held, rows * bytes)?.mapped().is_none() {
                return Err(GpuError::Gpu("the row cut needs host memory"));
            }
        }
        Ok(())
    }

    /// Cuts `rows` of the F32 logits at `ptr`, `vocab` wide.
    pub fn cut(
        &mut self,
        ctx: &D,
        at: (u64, usize),
        rows: &[CutRow],
    ) -> Result<Vec<Option<Best>>, GpuError> {
        self.start(ctx, at, rows)?;
        ctx.finish()?;
        Ok(self.rows())
    }

    /// Queues a cut of `rows`.
    fn start(
        &mut self,
        ctx: &D,
        (ptr, vocab): (u64, usize),
        rows: &[CutRow],
    ) -> Result<(), GpuError> {
        self.queued = 0;
        if rows.is_empty() {
            return Ok(());
        }
        let unmapped = || GpuError::Gpu("the row cut needs host memory");
        let asks = roomy(ctx, &mut self.asks, rows.len() * ASK)?;
        let into = asks.mapped_mut().ok_or_else(unmapped)?;
        for (to, r) in into.chunks_mut(ASK).zip(rows) {
            let words = [r.row, r.keep, r.drop.to_bits()].map(u32::to_le_bytes);
            to.copy_from_slice(words.as_flattened());
        }
        let bytes = rows.len() * WORDS * 4;
        let out = roomy(ctx, &mut self.out, bytes)?;
        let heads = out.mapped_mut().ok_or_else(unmapped)?;
        // A row without a group reads whole.
        let heads = heads[..bytes].chunks_mut(WORDS * 4);
        heads.for_each(|h| h[..4].fill(u8::MAX));
        let vocab = u32::try_from(vocab).expect("vocab fits in u32");
        let mut args = KernelArgs::new();
        args.device_ptr(ptr)
            .device_ptr(asks.device_ptr())
            .device_ptr(out.device_ptr())
            .bytes(&vocab.to_ne_bytes());
        launch_grid(ctx, &self.kernel, rows.len(), 1, LANES, 0, &mut args)?;
        self.queued = rows.len();
        Ok(())
    }

    /// The queued cut's rows, once it has ended.
    fn rows(&mut self) -> Vec<Option<Best>> {
        let bytes = std::mem::take(&mut self.queued) * WORDS * 4;
        let out = self.out.as_ref().and_then(|b| b.mapped());
        let rows = out.unwrap_or_default()[..bytes].chunks(WORDS * 4);
        rows.map(kept).collect()
    }
}

/// One row's answer, or `None` when it did not fit.
fn kept(row: &[u8]) -> Option<Best> {
    let (words, _) = row.as_chunks::<4>();
    let word = |i: usize| u32::from_le_bytes(words[i]);
    let n = usize::try_from(word(0)).ok().filter(|&n| n <= ROOM)?;
    let entry = |i: usize| (word(2 + 2 * i), f32::from_bits(word(3 + 2 * i)));
    Some(Best {
        bar: f32::from_bits(word(1)),
        logits: (0..n).map(entry).collect(),
    })
}

/// `rows` as runs of neighbours: first row and count.
fn runs(rows: &[u32]) -> Vec<(u32, u32)> {
    let mut out: Vec<(u32, u32)> = Vec::new();
    for &row in rows {
        match out.last_mut() {
            Some((first, n)) if *first + *n == row => *n += 1,
            _ => out.push((row, 1)),
        }
    }
    out
}

impl<D: Device> Runner<D> {
    /// Whether `rows` are F32 logits that can be read now.
    fn plain_rows(&self, slot: Slot, vocab: usize, rows: &[u32]) -> bool {
        let end = rows.iter().map(|&r| r as usize + 1).max().unwrap_or(0);
        let plain = slot.form.name() == F32_FORM.name() && end * vocab <= slot.len;
        plain && !self.ctx.capturing()
    }

    fn cut_knobs(&self) -> CutKnobs<'_> {
        let chip = &self.chip;
        CutKnobs::at(&self.knobs, Target { rows: 0, chip })
    }
}

/// Copies `rows` of the F32 logits at `ptr` into `to`.
pub fn stage_rows<D: Device>(
    ctx: &D,
    held: &mut Option<DeviceBuffer<D>>,
    (ptr, vocab): (u64, usize),
    rows: &[u32],
    to: &mut [&mut [f32]],
) -> Result<bool, GpuError> {
    assert_eq!(rows.len(), to.len(), "one buffer a row");
    let wide = vocab * 4;
    let Ok(stage) = roomy(ctx, held, rows.len() * wide) else {
        return Ok(false);
    };
    let mut at = stage.device_ptr();
    for (first, n) in runs(rows) {
        let bytes = n as usize * wide;
        ctx.copy_d2d(at, ptr + u64::from(first) * wide as u64, bytes)?;
        at += bytes as u64;
    }
    ctx.finish()?;
    let Some(all) = stage.mapped() else {
        return Ok(false);
    };
    for (row, to) in all.chunks(wide).zip(to) {
        assert_eq!(to.len(), vocab, "a whole row");
        for (to, w) in to.iter_mut().zip(row.as_chunks::<4>().0) {
            *to = f32::from_le_bytes(*w);
        }
    }
    Ok(true)
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    /// This runner's row reads, the same on every rank.
    pub(crate) fn row_reads(&mut self) -> Option<&mut dyn RowCut> {
        let on = D::BACKEND == Backend::Intel && self.most() > 0;
        on.then_some(self as &mut dyn RowCut)
    }

    fn stages(&self) -> bool {
        self.cut_knobs().stage() == 1
    }

    /// Whether paged weights settle in a launch's own wait.
    fn settles(&self) -> bool {
        self.pager.is_some() || self.shelf.is_some()
    }

    /// Queues the cut of `rows`. False where it cannot.
    fn start_cut(&mut self, slot: Slot, vocab: usize, rows: &[CutRow]) -> Result<bool, Error> {
        self.check_ready()?;
        let at: Vec<u32> = rows.iter().map(|r| r.row).collect();
        if self.most() == 0 || !self.plain_rows(slot, vocab, &at) {
            return Ok(false);
        }
        let (ctx, ptr) = (self.ctx, self.slot_ptr(slot));
        let missing = |e: &GpuError| eprintln!("tessera: sampled rows read whole: {e}");
        let opened = self.sampler.cut.get_or_insert_with(|| {
            let opened = Cutter::open();
            opened.inspect_err(missing).ok()
        });
        // A rank short of memory reads the same rows whole.
        opened.take_if(|c| c.room(ctx, rows.len()).inspect_err(missing).is_err());
        let Some(cutter) = opened else {
            return Ok(false);
        };
        match cutter.start(ctx, (ptr, vocab), rows) {
            Ok(()) => Ok(true),
            // The launch before it may still run.
            Err(e) => self.settle_run(true, Err(e.into())).map(|_| true),
        }
    }

    /// Waits for all queued work, as a waiting launch does.
    fn settle(&mut self) -> Result<(), Error> {
        let waited = self.finish_ctx().map(|()| None);
        self.settle_run(true, waited)?;
        self.io_stage.borrow_mut().note_synced();
        Ok(())
    }
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> RowCut for Runner<D> {
    fn most(&self) -> usize {
        self.cut_knobs().cut()
    }

    fn guided(&self) -> bool {
        self.most() > 0 && self.cut_knobs().guided() == 1
    }

    fn behind(&self) -> bool {
        self.most() > 0 && self.cut_knobs().behind() == 1 && !self.settles()
    }

    fn read_rows(
        &mut self,
        slot: Slot,
        vocab: usize,
        rows: &[u32],
        to: &mut [&mut [f32]],
    ) -> Result<bool, Error> {
        self.check_ready()?;
        if rows.is_empty() || !self.stages() || !self.plain_rows(slot, vocab, rows) {
            return Ok(false);
        }
        let ptr = self.slot_ptr(slot);
        let (ctx, held) = (self.ctx, &mut self.sampler.stage);
        Ok(stage_rows(ctx, held, (ptr, vocab), rows, to)?)
    }

    fn cut(
        &mut self,
        slot: Slot,
        vocab: usize,
        rows: &[CutRow],
    ) -> Result<Vec<Option<Best>>, Error> {
        let started = self.start_cut(slot, vocab, rows)?;
        self.settle()?;
        match &mut self.sampler.cut {
            Some(Some(cutter)) if started => Ok(cutter.rows()),
            _ => Ok(vec![None; rows.len()]),
        }
    }

    fn start(&mut self, slot: Slot, vocab: usize, rows: &[CutRow]) -> Result<bool, Error> {
        let early = self.cut_knobs().early() == 1 && !self.settles();
        Ok(early && self.start_cut(slot, vocab, rows)?)
    }

    fn take(&mut self) -> Result<Vec<Option<Best>>, Error> {
        self.settle()?;
        match &mut self.sampler.cut {
            Some(Some(cutter)) => Ok(cutter.rows()),
            _ => Err(Error::Inconsistent),
        }
    }
}
