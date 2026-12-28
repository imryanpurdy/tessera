//! Exchanges in one flag round on four Intel cards.

use super::{Buffer, RANKS, alike, bf16, download, float, four, noise, upload};
use std::sync::Mutex;
use tessera_device_grid::p2p::P2p;
use tessera_gpukit::device::{Device, DeviceBuffer};
use tessera_gpukit::intel::{Context, Graph, Kernel};
use tessera_gpukit::launch::{KernelArgs, Launch};
use tessera_mem::DType;
use tessera_run::{SliceOp, SplitGather, Sum};

/// Values each rank sends a peer. Odd parts are unaligned.
const PARTS: [usize; 7] = [1_572_864, 5_121, 393_219, 131_072, 10_240, 786_432, 48_960];
const MOST: usize = PARTS[0];
/// Values of the exchange that lines the ranks up.
const LINE: usize = 3072;
/// Each exchange starts this many values further in.
const STEP: usize = 8;
const BURSTS: usize = 8;
/// The programs `intel_bulk` picks, from 0 on.
const NAMES: [&str; 3] = ["three rounds", "small", "256 registers"];

/// Shares to time and sums to check, in values.
const SHARES: [usize; 9] = [
    5_120, 10_240, 46_080, 48_960, 65_536, 131_072, 393_216, 786_432, 1_572_864,
];
const SUMS: [usize; 7] = [768, 3_072, 3_840, 5_124, 15_360, 61_440, 195_840];
/// Launches in a graph, and how often it runs.
const TIMES: usize = 16;
const PASSES: usize = 3;
/// Warm, then without code, then without anything in the caches.
const STATES: usize = 3;
/// Bytes copied to empty the shared cache.
const FLUSH: usize = 64 << 20;

type Fault = Box<dyn std::error::Error>;
/// Microseconds of one launch in each state.
type Took = [f64; STATES];

#[derive(Clone, Copy, Debug)]
enum Kind {
    Scatter,
    Rows,
    Columns,
    /// Own rows, or all where that is new.
    Own,
    Sum,
}

/// Empties the caches of one card.
struct Flush {
    code: Kernel,
    /// One word a thread, then a copy's two ends.
    own: [Buffer; 3],
}

impl Flush {
    fn new(ctx: &Context) -> Self {
        // About 390 KB of code. Compilers cannot roll it up.
        let line = |i: u32| format!("a = a * {}u + b; b ^= a >> {}u;\n", 2 * i + 1, i % 13 + 3);
        let lines: String = (1..=8192).map(line).collect();
        let text = format!(
            "__attribute__((intel_reqd_sub_group_size(16))) __kernel void fill(__global uint* o) {{
            uint a = get_global_id(0), b = a + 7u;\n{lines}o[get_global_id(0)] = a ^ b;\n}}\n"
        );
        Self {
            code: ctx.compile(&text, "fill").unwrap(),
            own: [16_384, FLUSH, FLUSH].map(|n| DeviceBuffer::alloc(ctx, n).unwrap()),
        }
    }

    fn run(&self, ctx: &Context, state: usize) -> Result<(), Fault> {
        let [out, from, to] = self.own.each_ref().map(|b| b.device_ptr());
        if state > 1 {
            ctx.copy_d2d(to, from, FLUSH)?;
        }
        if state > 0 {
            let mut args = KernelArgs::new();
            args.device_ptr(out);
            ctx.launch(&self.code, (256, 1, 1), (16, 1, 1), 0, &mut args)?;
        }
        Ok(())
    }
}

/// One rank's source and all its outputs.
struct Card<'a> {
    rank: usize,
    parts: &'a [Vec<u16>],
    /// Whether the grid gathers own rows alone.
    own: bool,
    from: Buffer,
    /// By size: own sum, rows, columns, whole sum.
    outs: Vec<[Buffer; 4]>,
    ctx: Context,
    flush: Flush,
}

impl Card<'_> {
    /// Queues one launch of `n` values.
    fn queue(
        &self,
        p2p: &mut P2p<Context>,
        (kind, n): (Kind, usize),
        [from, to]: [u64; 2],
    ) -> Result<(), String> {
        let (start, total, wire) = (self.rank * n, RANKS * n, DType::Bf16);
        let op = SliceOp {
            from,
            to,
            start,
            len: n,
            total,
            wire,
            bf16: true,
        };
        let ran = match kind {
            Kind::Scatter => p2p.reduce_scatter(op),
            Kind::Rows => p2p.gather_rows(op),
            Kind::Columns => p2p.gather_bf16(from, to, n, total, rows_of(n)),
            Kind::Own if self.own => p2p.all_to_all(SplitGather {
                from,
                to,
                part: total,
                total,
                rows: rows_of(n),
                my_off: 0,
                bf16: true,
            }),
            Kind::Own => p2p.gather_bf16(from, to, total, RANKS * total, RANKS * rows_of(n)),
            Kind::Sum => p2p.sum_bf16(from, to, n, wire),
        };
        match ran {
            Ok(true) => Ok(()),
            Ok(false) => Err(format!("{kind:?} of {n} declined")),
            Err(e) => Err(e.to_string()),
        }
    }

    /// Queues every size back to back, then checks all.
    fn burst(&self, p2p: &mut P2p<Context>, turn: usize) -> Result<(), String> {
        // Parts of an earlier exchange would show as wrong.
        let at = |i: usize, k: usize| (4 * (turn * PARTS.len() + i) + k) * STEP;
        let from = |at: usize| self.from.device_ptr() + 2 * at as u64;
        for (i, ((&n, &sum), outs)) in PARTS.iter().zip(&SUMS).zip(&self.outs).enumerate() {
            let kinds = [
                (Kind::Scatter, n),
                (Kind::Rows, n),
                (Kind::Columns, n),
                (Kind::Sum, sum),
            ];
            for k in [0, 1, 3, 2] {
                self.queue(p2p, kinds[k], [from(at(i, k)), outs[k].device_ptr()])?;
            }
        }
        p2p.check().map_err(|e| e.to_string())?;
        if self.own {
            self.own_rows(p2p, turn)?;
        }
        for (i, ((&n, &sum), outs)) in PARTS.iter().zip(&SUMS).zip(&self.outs).enumerate() {
            let want = self.expect(|k| at(i, k), n, sum);
            for (k, (out, want)) in outs.iter().zip(&want).enumerate() {
                let got = download(out, want.len())?;
                if let Some(i) = (0..want.len()).find(|&i| got[i] != want[i]) {
                    let name = ["scatter", "rows", "columns", "sum"][k];
                    return Err(format!("burst {turn}, {n} values: {name} at {i}"));
                }
            }
        }
        Ok(())
    }

    /// Checks this rank's own rows in every size it can.
    fn own_rows(&self, p2p: &mut P2p<Context>, turn: usize) -> Result<(), String> {
        let to = &self.flush.own[1];
        for (i, n) in PARTS.into_iter().enumerate().filter(|(_, n)| n % 2 == 0) {
            let at = (turn * PARTS.len() + i) * STEP;
            let from = self.from.device_ptr() + 2 * at as u64;
            self.queue(p2p, (Kind::Own, n), [from, to.device_ptr()])?;
            p2p.check().map_err(|e| e.to_string())?;
            let (rows, width) = (rows_of(n), n / rows_of(n));
            let cut = |p: &Vec<u16>, i: usize| p[at + i * width..][..width].to_vec();
            let row = |i| self.parts.iter().flat_map(move |p| cut(p, i));
            let own = self.rank * rows..(self.rank + 1) * rows;
            if download(to, RANKS * n)? != own.flat_map(row).collect::<Vec<u16>>() {
                return Err(format!("own rows of {n} values differ"));
            }
        }
        Ok(())
    }

    /// The writes of three exchanges of `n` and one sum.
    fn expect(&self, at: impl Fn(usize) -> usize, n: usize, sum: usize) -> [Vec<u16>; 4] {
        let add = |i: usize| bf16(self.parts.iter().fold(0.0, |sum, p| sum + float(p[i])));
        let sums = |from: usize, len: usize| (from..from + len).map(add).collect();
        let (columns, own) = (at(2), |p: &Vec<u16>| p[at(1)..][..n].to_vec());
        let width = n / rows_of(n);
        let row = |i| {
            self.parts
                .iter()
                .map(move |p| &p[columns + i * width..][..width])
        };
        [
            sums(at(0) + self.rank * n, n),
            self.parts.iter().flat_map(own).collect(),
            (0..rows_of(n)).flat_map(row).flatten().copied().collect(),
            sums(at(3), sum),
        ]
    }

    /// Records `work` behind each emptying of the caches.
    fn record(
        &self,
        p2p: &mut P2p<Context>,
        state: usize,
        work: &[(Kind, usize)],
    ) -> Result<Graph, Fault> {
        let at = [self.from.device_ptr(), self.outs[0][1].device_ptr()];
        self.ctx.capture(|| {
            for _ in 0..TIMES {
                self.flush.run(&self.ctx, state)?;
                for &one in work {
                    self.queue(p2p, one, at)?;
                }
            }
            Ok(())
        })
    }

    /// Microseconds each of `cases` adds, in every state.
    fn time(&self, p2p: &mut P2p<Context>, cases: &[(Kind, usize)]) -> Result<Vec<Took>, Fault> {
        let mut graphs = Vec::new();
        for &case in cases {
            // Another program lines the ranks up first.
            let first = match case.0 {
                Kind::Rows => (Kind::Sum, LINE),
                _ => (Kind::Rows, LINE),
            };
            for state in 0..STATES {
                graphs.push(self.record(p2p, state, &[first])?);
                graphs.push(self.record(p2p, state, &[first, case])?);
            }
        }
        let mut least = vec![f64::MAX; graphs.len()];
        for _ in 0..PASSES {
            for graph in &graphs {
                self.ctx.stamp()?;
                self.ctx.replay(graph)?;
            }
            self.ctx.stamp()?;
            for (least, took) in least.iter_mut().zip(self.ctx.stamps()?) {
                *least = least.min(took * 1e6 / TIMES as f64);
            }
            p2p.check()?;
        }
        let (each, _) = least.as_chunks::<{ 2 * STATES }>();
        let added = |t: &[f64; 2 * STATES]| std::array::from_fn(|s| t[2 * s + 1] - t[2 * s]);
        Ok(each.iter().map(added).collect())
    }
}

/// Rows of a column gather with `n` values a rank.
fn rows_of(n: usize) -> usize {
    match n % 2 {
        0 => {
            let most = (n / 512).min(2048);
            (1..=most)
                .rev()
                .find(|rows| n.is_multiple_of(8 * rows))
                .unwrap()
        }
        _ => 3,
    }
}

/// Every kind of exchange in every size.
fn shares() -> Vec<(Kind, usize)> {
    let kinds = [Kind::Scatter, Kind::Rows, Kind::Columns].into_iter();
    kinds.flat_map(|kind| SHARES.map(|n| (kind, n))).collect()
}

/// Checks all bursts, then times `cases` on rank 0.
fn exchange(form: usize, cases: &[(Kind, usize)]) -> Vec<Took> {
    let most = RANKS * MOST + 4 * PARTS.len() * BURSTS * STEP;
    let parts: Vec<_> = (1..=RANKS as u64).map(|seed| noise(seed, most)).collect();
    let times = Mutex::default();
    let card = |rank: usize, ctx: &Context| {
        let out = |(n, sum)| {
            [n, RANKS * n, RANKS * n, sum].map(|n| DeviceBuffer::alloc(ctx, n * 2).unwrap())
        };
        Card {
            rank,
            parts: &parts,
            own: form > 0,
            from: upload(ctx, &parts[rank]),
            outs: PARTS.into_iter().zip(SUMS).map(out).collect(),
            ctx: ctx.clone(),
            flush: Flush::new(ctx),
        }
    };
    let turn = |card: &mut Card, p2p: &mut P2p<Context>, turn: usize| {
        if turn < BURSTS {
            return card.burst(p2p, turn);
        }
        let took = card.time(p2p, cases).map_err(|e| e.to_string())?;
        if card.rank == 0 {
            *times.lock().unwrap() = took;
        }
        Ok(())
    };
    let bulk = format!("intel_bulk={form}");
    alike(&four(&[&bulk], BURSTS + 1, card, turn, |_| ()));
    times.into_inner().unwrap()
}

/// Prints the times of all forms side by side.
fn table(cases: &[(Kind, usize)], forms: &[Vec<Took>]) {
    eprintln!("microseconds a launch, warm / no code / empty caches:");
    eprintln!("{}", NAMES[..forms.len()].join(" | "));
    let show = |t: &Took| t.map(|t| format!("{t:6.1}")).join(" ");
    for (i, (kind, n)) in cases.iter().enumerate() {
        let took = forms.iter().map(|f| f.get(i).map_or("-".into(), show));
        eprintln!("{kind:?} {n}: {}", took.collect::<Vec<_>>().join(" | "));
    }
}

/// Checks and times `cases` in the general and small programs.
fn compare(cases: &[(Kind, usize)]) {
    let mut forms = Vec::new();
    for form in 0..NAMES.len() {
        forms.push(exchange(form, cases));
        table(cases, &forms);
    }
}

/// Even exchanges by the general program, then the small one.
pub(crate) fn bulk() {
    compare(&shares());
}

/// All rows of a column gather against a rank's own.
pub(crate) fn own_rows() {
    let whole = |rows: usize| (Kind::Columns, rows * 384);
    let own = |rows: usize| (Kind::Own, rows / RANKS * 384);
    let cases = [2048, 512].map(|rows| [whole(rows), own(rows)]);
    compare(cases.as_flattened());
    unlike_rows();
}

/// Four ranks stop when one keeps another number of rows.
fn unlike_rows() {
    let total = 1 << 16;
    let card = |rank: usize, ctx: &Context| {
        let ends = [0; 2].map(|_| DeviceBuffer::alloc(ctx, 2 * total).unwrap());
        (if rank == 2 { 32 } else { 64 }, ends)
    };
    let turn = |(rows, [from, to]): &mut (usize, [Buffer; 2]), p2p: &mut P2p<Context>, _| {
        let op = SplitGather {
            from: from.device_ptr(),
            to: to.device_ptr(),
            part: total,
            total,
            rows: *rows,
            my_off: 0,
            bf16: true,
        };
        let sent = p2p.all_to_all(op).map_err(|e| e.to_string())?;
        match p2p.check().map_err(|e| e.to_string()) {
            Err(why) if sent && why.contains("protocol") => Ok(()),
            other => Err(format!("unlike rows gave {other:?}")),
        }
    };
    alike(&four(&[], 1, card, turn, |_| ()));
}
