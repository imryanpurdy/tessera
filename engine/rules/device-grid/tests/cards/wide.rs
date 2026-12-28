//! Joined sums on four Intel cards, against the host's bits.

use super::{Buffer, RANKS, alike, bf16, download, float, four, noise, upload};
use tessera_device_grid::p2p::P2p;
use tessera_gpukit::device::DeviceBuffer;
use tessera_gpukit::intel::Context;
use tessera_mem::DType;
use tessera_run::{SliceOp, Sum, WideSum};

const WIDTH: usize = 3072;
const STREAMS: usize = 3;
/// Rows of each launch in a burst.
const BURST: [usize; 8] = [1, 64, 2, 16, 3, 33, 4, 8];
const MOST: usize = 64;
/// Values a row that longer sums only add.
const MORE: usize = 768;
const BURSTS: usize = 100;
/// Values each rank sends in a large exchange.
const PIECE: usize = 196_608;
/// The burst in which one rank sends a wrong value.
const SPOILED: usize = 2;
/// Write scale, most forget and two norm floors.
const FLOATS: [f32; 4] = [2.0, 0.1, 1e-5, 2e-5];
/// Write, retain and read logits whose gates are exact.
const LOGITS: [[f32; STREAMS]; 4] = [
    [0.0, 200.0, 0.0],
    [0.0, 200.0, -200.0],
    [0.0, 0.0, 200.0],
    [200.0, 0.0, -200.0],
];

fn gate(logit: f32) -> f32 {
    1.0 / (1.0 + (-logit).exp())
}

/// The sum, then `MOST` rows of streams and both norms.
struct Host {
    outs: [Vec<u16>; 4],
}

impl Host {
    fn new(parts: &[Vec<u16>], streams: &[u16], gains: [&[u16]; 2]) -> Self {
        let mut outs = [0, STREAMS, 1, 1].map(|n| vec![0; MOST * n * WIDTH]);
        let add = |at: usize| bf16(parts.iter().fold(0.0, |sum, p| sum + float(p[at])));
        outs[0] = (0..parts[0].len()).map(add).collect();
        let [write, retain, read_a, read_b] = LOGITS;
        for row in 0..MOST {
            let mut mixed = [vec![0f32; WIDTH], vec![0f32; WIDTH]];
            for i in 0..WIDTH {
                let total = outs[0][row * WIDTH + i];
                for s in 0..STREAMS {
                    let at = (row * STREAMS + s) * WIDTH + i;
                    let keep = 1.0 - FLOATS[1] * gate(-retain[s]);
                    let add = float(total) * (gate(write[s]) * FLOATS[0]);
                    let v = bf16(float(streams[at]).mul_add(keep, add));
                    outs[1][at] = v;
                    for (mix, read) in mixed.iter_mut().zip([read_a, read_b]) {
                        mix[i] = float(v).mul_add(gate(read[s]), mix[i]);
                    }
                }
            }
            for (k, mix) in mixed.iter().enumerate() {
                let sum: f64 = mix.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                let inv = 1.0 / ((sum / WIDTH as f64) as f32 + FLOATS[2 + k]).sqrt();
                let out = &mut outs[2 + k][row * WIDTH..][..WIDTH];
                for ((out, v), gain) in out.iter_mut().zip(mix).zip(gains[k]) {
                    *out = bf16(v * inv * float(*gain));
                }
            }
        }
        Self { outs }
    }
}

/// How far `got` is from `want`, in bf16 steps.
fn steps_off(want: &[u16], got: &[u16]) -> i32 {
    let step = |b: u16| i32::from(b & 0x7fff) * if b >> 15 == 1 { -1 } else { 1 };
    let far = |(a, b): (&u16, &u16)| (step(*a) - step(*b)).abs();
    want.iter().zip(got).map(far).max().unwrap_or(0)
}

/// A number that every rank draws alike.
fn draw(turn: usize, k: usize) -> usize {
    let z = (turn * 97 + k + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (z ^ (z >> 31)).wrapping_mul(0x94d0_49bb_1331_11eb) >> 40
}

/// Both norms of every row, once it has run.
type Norms = [Vec<Option<u16>>; 2];

/// How the launches of a burst follow each other.
#[derive(Clone, Copy, PartialEq)]
enum Order {
    /// Rows as listed, a plain sum before each.
    Listed,
    /// Any order, at times with another exchange between.
    Drawn,
    /// The same, but one rank spoils its shortest sum.
    Spoiled,
}

/// One rank on its own card.
struct Card<'a> {
    host: &'a Host,
    parts: &'a [Vec<u16>],
    rank: usize,
    order: Order,
    /// The partial with one wrong value, then a gather's output.
    more: [Buffer; 2],
    /// Where the last plain sum of each size started.
    plain: [Option<usize>; BURST.len()],
    gathered: bool,
    /// The partial, the streams, then gates and gains.
    ins: [Buffer; 8],
    /// Per launch, as in `Host`, then what is only added.
    outs: Vec<[Buffer; 5]>,
    /// Both norms of each row as it first came.
    norms: Norms,
}

impl Card<'_> {
    /// Queues an exchange of a prompt piece.
    fn gather(&mut self, p2p: &mut P2p<Context>) -> Result<(), String> {
        let ran = p2p.gather_rows(SliceOp {
            from: self.ins[0].device_ptr(),
            to: self.more[1].device_ptr(),
            start: self.rank * PIECE,
            len: PIECE,
            total: RANKS * PIECE,
            wire: DType::Bf16,
            bf16: true,
        });
        match ran.map_err(|e| e.to_string())? {
            true => self.gathered = true,
            false => return Err("a gather declined".into()),
        }
        Ok(())
    }

    /// Whether the last gather brought every rank's part.
    fn gathered(&self) -> Result<bool, String> {
        let all = self.parts.iter().flat_map(|p| &p[..PIECE]);
        Ok(!self.gathered || all.eq(&download(&self.more[1], RANKS * PIECE)?))
    }

    /// Where a launch starts, so older parts show as wrong.
    fn first_row(&self, turn: usize, k: usize) -> usize {
        draw(turn, 2 * BURST.len() + k) % (MOST - BURST[k] + 1)
    }

    /// Queues a whole burst, then checks every output.
    fn burst(&mut self, p2p: &mut P2p<Context>, turn: usize) -> Result<(), String> {
        let ptr = |b: &Buffer| b.device_ptr();
        let two = |k: usize| (turn + k).is_multiple_of(2);
        let more = |k: usize| match (turn + k).is_multiple_of(3) {
            true => 0,
            false => MORE,
        };
        let mut order: Vec<_> = (0..BURST.len()).collect();
        let drawn = self.order != Order::Listed;
        if drawn {
            order.sort_by_key(|&k| draw(turn, k));
        }
        for k in order {
            let rows = BURST[k];
            let [total, streams, a, b, rest] = self.outs[k].each_ref().map(ptr);
            let spoiled = self.order == Order::Spoiled && turn == SPOILED;
            let bad = spoiled && rows == 1 && self.rank == 2;
            let at = (self.first_row(turn, k) * WIDTH * 2) as u64;
            let good = ptr(&self.ins[0]) + at;
            let mut reads = std::array::from_fn(|i| ptr(&self.ins[i + 1]));
            reads[0] += at * STREAMS as u64;
            let args = WideSum {
                from: if bad { ptr(&self.more[0]) + at } else { good },
                reads,
                outs: [if two(k) { a } else { 0 }, b, streams],
                rows,
                streams: STREAMS,
                width: WIDTH,
                more: more(k),
                more_out: if more(k) > 0 { rest } else { 0 },
                floats: FLOATS,
            };
            let next = draw(turn, BURST.len() + k) % 4;
            if drawn && next == 1 {
                self.gather(p2p)?;
            }
            // Without one, sums of both forms follow each other.
            if !drawn || next == 0 {
                let plain = p2p.sum_bf16(good, total, rows * WIDTH, DType::Bf16);
                plain.map_err(|e| e.to_string())?;
                self.plain[k] = Some(self.first_row(turn, k));
            }
            if !p2p.sum_wide(args).map_err(|e| e.to_string())? {
                return Err(format!("{rows} rows declined"));
            }
        }
        p2p.check().map_err(|e| e.to_string())?;
        if !self.gathered()? {
            return Err(format!("burst {turn}: a gather between sums differs"));
        }
        let mut wrong = Vec::new();
        for (k, &rows) in BURST.iter().enumerate() {
            let widths = [WIDTH, STREAMS * WIDTH, WIDTH, WIDTH, more(k)];
            for (i, out) in self.outs[k].iter().enumerate() {
                let len = rows * widths[i];
                let first = self.first_row(turn, k);
                // Without a plain sum its older output must still stand.
                let wrote = [self.plain[k], Some(first), two(k).then_some(first)];
                let Some(first) = wrote[[0, 1, 2, 1, 1][i]].filter(|_| len > 0) else {
                    continue;
                };
                let got = download(out, len)?;
                if let Err(e) = compare(self.host, &mut self.norms, (i, first, rows), &got) {
                    wrong.push(format!("{rows} rows: {e}"));
                }
            }
        }
        match wrong.is_empty() {
            true => Ok(()),
            false => Err(format!("burst {turn}, {}", wrong.join("; "))),
        }
    }
}

/// Exact sums and streams. Norms may be one step off.
fn compare(
    host: &Host,
    norms: &mut Norms,
    (i, first, rows): (usize, usize, usize),
    got: &[u16],
) -> Result<(), String> {
    let name = ["sum", "streams", "first norm", "second norm", "rest"][i];
    let want = match i {
        0 => &host.outs[0][first * WIDTH..],
        1 => &host.outs[1][first * STREAMS * WIDTH..],
        4 => &host.outs[0][(first + rows) * WIDTH..],
        _ => &host.outs[i][first * WIDTH..],
    };
    let off = steps_off(want, got);
    if off > i32::from(name.ends_with("norm")) {
        let width = [WIDTH, WIDTH, WIDTH, WIDTH, MORE][i];
        let wrong: Vec<_> = (0..got.len()).filter(|&at| got[at] != want[at]).collect();
        let at = wrong[0];
        let (line, quarter) = (at / width, at % width * RANKS / width);
        let many = wrong.len();
        return Err(format!(
            "{name} {off} steps off, {many} values from line {line}, quarter {quarter}"
        ));
    }
    let Some(before) = i.checked_sub(2).and_then(|k| norms.get_mut(k)) else {
        return Ok(());
    };
    // A row's norm never depends on the other rows.
    before.resize(MOST * WIDTH, None);
    let mut both = before[first * WIDTH..].iter_mut().zip(got);
    both.all(|(before, now)| before.get_or_insert(*now) == now)
        .then_some(())
        .ok_or(format!("{name} changed with the rows"))
}

/// Bursts of joined sums, each behind a plain one.
pub(crate) fn joined_sums() {
    let end = ["intel_next_acks=0", "intel_halves_rows=0"];
    alike(&joined(&end, Order::Listed, BURSTS));
}

/// The same where flags free the parts before them.
pub(crate) fn joined_next() {
    // Plain sums of the general program wait for those acks.
    alike(&joined(&["intel_halves_rows=0"], Order::Listed, BURSTS));
}

/// Short sums ack with later flags, longer ones at once.
pub(crate) fn joined_forms() {
    let few = ["intel_halves_rows=0", "intel_next_acks_rows=8"];
    for (more, bursts) in [("intel_bulk=2", BURSTS), ("intel_bulk=0", BURSTS / 4)] {
        alike(&joined(&[&few[..], &[more]].concat(), Order::Drawn, bursts));
    }
    // One wrong value on one rank shows on all four.
    let want = format!("burst {SPOILED}, 1 rows: ");
    for (r, rank) in joined(&few, Order::Spoiled, SPOILED + 1).iter().enumerate() {
        let said = rank.as_ref().err();
        let caught = said.is_some_and(|e| e.starts_with(&want));
        assert!(caught, "rank {r} missed a wrong value: {said:?}");
    }
}

/// Sums in halves, alone and among those of other forms.
pub(crate) fn joined_halves() {
    alike(&joined(&["intel_halves_rows=1"], Order::Listed, BURSTS));
    let long = "intel_halves_rows=16";
    let all = [long, "intel_next_acks_rows=8"];
    let alone = [long, "intel_next_acks=0", "intel_bulk=0"];
    // Without a switch, sums take the forms that serve.
    for (switches, bursts) in [(&all[..], BURSTS), (&alone, BURSTS / 4), (&[], BURSTS)] {
        alike(&joined(switches, Order::Drawn, bursts));
    }
}

fn joined(switches: &[&str], order: Order, bursts: usize) -> Vec<Result<Norms, String>> {
    let words = |seed: u64, rows: usize| noise(seed, rows * WIDTH);
    let part = |seed| noise(seed, MOST * (WIDTH + MORE));
    let parts: Vec<_> = (1..=RANKS as u64).map(part).collect();
    let streams = words(5, MOST * STREAMS);
    let gains = [words(6, 1), words(7, 1)];
    let host = Host::new(&parts, &streams, [&gains[0], &gains[1]]);
    let [write, retain, read_a, read_b] = LOGITS.map(|gate| gate.map(bf16));
    let card = |r: usize, ctx: &Context| {
        let reads: [&[u16]; 8] = [
            &parts[r], &streams, &write, &retain, &read_a, &gains[0], &read_b, &gains[1],
        ];
        let out = |rows: usize| {
            let widths = [WIDTH, STREAMS * WIDTH, WIDTH, WIDTH, MORE];
            widths.map(|n| DeviceBuffer::alloc(ctx, rows * n * 2).unwrap())
        };
        // One wrong value in every row, whichever is sent.
        let mut wrong = parts[r].clone();
        wrong.chunks_mut(WIDTH).for_each(|row| row[5] ^= 1 << 6);
        let gathered = DeviceBuffer::alloc(ctx, RANKS * PIECE * 2).unwrap();
        Card {
            host: &host,
            parts: &parts,
            rank: r,
            order,
            more: [upload(ctx, &wrong), gathered],
            plain: [None; BURST.len()],
            gathered: false,
            ins: reads.map(|words| upload(ctx, words)),
            outs: BURST.iter().map(|&rows| out(rows)).collect(),
            norms: Default::default(),
        }
    };
    four(switches, bursts, card, Card::burst, |card| card.norms)
}
