//! Bits and times of down products over live inputs.

#![cfg(feature = "intel")]

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt::Write;
use std::rc::Rc;
use std::time::Instant;

use tessera_gpukit::Error;
use tessera_gpukit::device::Device;
use tessera_gpukit::intel::Context;
use tessera_gpukit::launch::{KernelArgs, Launch as _};
use tessera_gpukit::testing;
use tessera_intel_relu2::testutil::base::bf16_bytes;
use tessera_intel_relu2::testutil::flight::{TOP, same_bits};
use tessera_intel_relu2::testutil::live::{CUTS, ENTRY, Habits, Job, Live, lined};
use tessera_intel_relu2::testutil::order::{Case, DOWN, Launch, cases};
use tessera_rules as _;

type Kernel = <Context as Device>::Kernel;

/// Token rows, and the experts they choose from.
const LAUNCHES: [(usize, usize); 10] = [
    (1, 512),
    (2, 60),
    (4, 52),
    (8, 55),
    (16, 61),
    (17, 62),
    (24, 76),
    (32, 90),
    (51, 109),
    (MOST, 120),
];
const MOST: usize = 64;

/// Inputs that ever live and live now, in thousandths.
const ALIVE: [(u64, u64); 3] = [(220, 640), (300, 667), (60, 667)];

/// Bytes of other weights that a step reads in between.
const OTHER: usize = 60 << 20;
const PIECE: usize = 64 << 10;
const RUNS: usize = 15;

/// Seconds until launches stop starting.
const SECONDS: u64 = 240;

/// Reads one piece a thread.
const STREAM: &str = r#"
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 1, 1)))
kernel void stream(global const uint *w, global uint *out) {
    global const uint *from = w + (ulong)get_group_id(0) * 16384ul;
    uint8 all = (uint8)(0u);
    for (uint i = 0u; i < 128u; i++) {
        all ^= intel_sub_group_block_read8(from + i * 128u);
    }
    uint4 rest = all.lo ^ all.hi;
    if ((rest.x ^ rest.y ^ rest.z ^ rest.w) == 0x9e3779b9u) {
        out[0] = 1u;
    }
}
"#;

/// Straight code, longer than the instruction cache.
fn long_code() -> String {
    let mut body = String::new();
    for i in 0..4096u32 {
        let add = i.wrapping_mul(2_654_435_761) | 1;
        let _ = writeln!(body, "v = (v ^ (v >> 5u)) + {add}u;");
    }
    format!(
        "__attribute__((intel_reqd_sub_group_size(16)))\n\
         __attribute__((reqd_work_group_size(16, 1, 1)))\n\
         kernel void long_code(global const uint *w, global uint *out) {{\n\
         uint v = (uint)get_group_id(0) * 16u + get_sub_group_local_id();\n\
         {body}if (v == 77u) {{ out[0] = v; }}\n}}\n"
    )
}

struct Card {
    ctx: Context,
    kernels: RefCell<HashMap<String, Rc<Kernel>>>,
    live: Live,
    w: u64,
    x: u64,
    ids: u64,
    gates: u64,
    out: u64,
    other: u64,
}

impl Card {
    fn open(live: Live) -> Result<Self, Error> {
        let ctx = Context::open()?;
        let (p, picks) = (live.p, MOST * TOP);
        Ok(Self {
            w: ctx.alloc(p.count * p.n * p.k / 32 * 17)?,
            x: ctx.alloc(2 * picks * p.k)?,
            ids: ctx.alloc(4 * picks)?,
            gates: ctx.alloc(2 * picks)?,
            out: ctx.alloc(2 * MOST * p.n)?,
            other: ctx.alloc(OTHER)?,
            kernels: RefCell::default(),
            ctx,
            live,
        })
    }

    /// Compiles a text once.
    fn kernel(&self, text: &str, entry: &str) -> Result<Rc<Kernel>, Error> {
        if let Some(kernel) = self.kernels.borrow().get(text) {
            return Ok(kernel.clone());
        }
        let kernel = Rc::new(self.ctx.compile(text, entry)?);
        let mut all = self.kernels.borrow_mut();
        all.insert(text.into(), kernel.clone());
        Ok(kernel)
    }

    fn feed(&self, x: &[f32], ids: &[u32], gates: &[f32]) -> Result<(), Error> {
        let ids: Vec<_> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.ctx.upload(self.x, &bf16_bytes(x))?;
        self.ctx.upload(self.ids, &ids)?;
        self.ctx.upload(self.gates, &bf16_bytes(gates))
    }

    /// Work of other steps, by its bytes or its code.
    fn between(&self, kernel: &Kernel, groups: usize) -> Result<(), Error> {
        let mut args = KernelArgs::new();
        args.device_ptr(self.other).device_ptr(self.out);
        let grid = (groups as u32, 1, 1);
        self.ctx.launch(kernel, grid, (16, 1, 1), 0, &mut args)
    }

    fn launch(&self, kernel: &Kernel, job: &Job) -> Result<(), Error> {
        let mut args = KernelArgs::new();
        args.device_ptr(self.x).device_ptr(self.w);
        args.device_ptr(self.ids).device_ptr(self.gates);
        args.device_ptr(self.out);
        let grid = (job.grid.0, job.grid.1, 1);
        let threads = (job.threads, 1, 1);
        self.ctx.launch(kernel, grid, threads, 0, &mut args)
    }

    /// All outputs of `rows` rows.
    fn outputs(&self, job: &Job, rows: usize) -> Result<Vec<f32>, Error> {
        self.launch(&*self.kernel(job.text, ENTRY)?, job)?;
        self.ctx.finish()?;
        let mut raw = vec![0; 2 * rows * self.live.p.n];
        self.ctx.download(self.out, &mut raw)?;
        let vals = raw.as_chunks::<2>().0.iter();
        Ok(vals
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
            .collect())
    }

    /// Microseconds alone, after other weights, after other code too.
    fn times(&self, job: &Job) -> Result<String, Error> {
        let ours = self.kernel(job.text, ENTRY)?;
        let long = self.kernel(&long_code(), "long_code")?;
        let stream = self.kernel(STREAM, "stream")?;
        let other = || self.between(&stream, OTHER / PIECE);
        let mut line = String::new();
        for cold in 0..3 {
            // Work that keeps the card behind the host.
            (0..100).try_for_each(|_| other())?;
            for _ in 0..RUNS {
                if cold > 1 {
                    self.between(&long, 512)?;
                }
                if cold > 0 {
                    other()?;
                }
                self.ctx.stamp()?;
                self.launch(&ours, job)?;
                self.ctx.stamp()?;
            }
            let mut took: Vec<_> = self.ctx.stamps()?.into_iter().step_by(2).collect();
            took.sort_unstable_by(f64::total_cmp);
            let _ = write!(line, "{:9.1}", took[took.len() / 2] * 1e6);
        }
        Ok(line)
    }

    /// Values that differ from the reference, after all launches agree.
    fn bits(&self, case: &Case) -> Result<usize, Error> {
        let n = self.live.p.n;
        self.ctx
            .upload(self.w, &lined([self.live.p.n, self.live.p.k], &case.w))?;
        let run = |l: &Launch, live: Live| {
            self.feed(&l.fed.x, &l.fed.ids, &l.fed.gates)?;
            self.outputs(&live.job(l.rows.len()), l.rows.len())
        };
        let whole = case.launches.iter().find(|l| l.rows.len() == MOST);
        let all = run(whole.expect("all rows"), self.live)?;
        let mut off = 0;
        for cut in CUTS {
            let live = self.live.cut(cut);
            for l in &case.launches {
                let got = run(l, live)?;
                let same = l.rows.iter().flat_map(|r| &all[r * n..][..n]);
                let same: Vec<_> = same.copied().collect();
                same_bits(&got, &same, &format!("{cut:?}: {}", l.what));
                let both = got.iter().zip(&l.want);
                off += both.filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            }
        }
        Ok(off)
    }
}

/// Times for made-up inputs.
fn made_up(card: &Card, start: &Instant) -> Result<(), Error> {
    for (often, now) in ALIVE {
        for (rows, pool) in LAUNCHES {
            if start.elapsed().as_secs() > SECONDS {
                println!("time is up before {rows} rows");
                return Ok(());
            }
            let d = card.live.data(rows, Habits { pool, often, now }, 7);
            let share = (often * now) as f64 / 1e6;
            println!("{rows} rows from {pool} experts, {share:.3} alive");
            card.feed(&d.x, &d.ids, &d.gates)?;
            for cut in CUTS {
                println!("{}  {cut:?}", card.times(&card.live.cut(cut).job(rows))?);
            }
        }
    }
    Ok(())
}

#[test]
fn live_on_card() {
    if !testing::intel_requested() {
        return println!("skipped without a card");
    }
    let start = Instant::now();
    let card = Card::open(Live::four_cards(512, CUTS[0])).expect("a card");
    let off: Vec<_> = (cases(&card.live.p, DOWN).iter())
        .map(|case| card.bits(case).expect("bits"))
        .collect();
    println!("every row has the same bits in every launch and cut");
    println!("values that differ from the host's rule: {off:?}");
    println!("us a launch: alone, after 60 MB of other weights, after other code too");
    made_up(&card, &start).expect("times");
    assert_eq!(off, [0, 0], "the host's rule");
}
