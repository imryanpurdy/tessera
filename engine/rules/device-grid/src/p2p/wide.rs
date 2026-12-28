//! One-shot sums that also run the wide-residual step after them.

use super::fused::{
    P2pKnobs, SCHED_FAST_OS, SCHED_LEAN_SUM, intel_defines, intel_source, once_source, seen_once,
};
use super::{Error, P2p, SCHED_IO_BF16, most_groups};
use tessera_gpukit::device::Device;
use tessera_gpukit::launch::{KernelArgs, Launch};
use tessera_run::WideSum;
#[cfg(test)]
mod wide_test;

/// The joined kernels, with one norm and with two.
pub(super) const ENTRIES: [&str; 2] = ["tessera_p2p_sum_wide_bf16", "tessera_p2p_sum_wide2_bf16"];
/// The width and stream count the kernels are written for.
const SHAPE: (usize, usize) = (3072, 3);
/// Lanes of one row's group.
const LANES: u32 = 256;
/// Added values a row that split into whole cache lines.
const HALVES_MORE: usize = 128;
/// Report codes of both entries, then of longer sums.
const SEEN: [u64; 3] = [60, 61, 62];

/// Most rows a sum takes with its step, or 0.
pub(super) fn most_rows(knobs: &P2pKnobs, cores: u32) -> u32 {
    // The copy engine serves these sums when it is on.
    if !knobs.fuse_wide || knobs.ce.0 {
        return 0;
    }
    most_groups(cores, LANES)
}

/// How a joined sum crosses, and when it acks.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Way {
    /// Whole, with acks at its own end.
    End,
    /// Whole, with acks in the next exchange's flags.
    Next,
    /// A quarter to each rank, then the totals back.
    Halves,
}

/// One kernel per entry, each row its own group.
struct Form<K> {
    kernels: [K; 2],
    /// Fewest and most rows of its sums.
    rows: [usize; 2],
    way: Way,
}

impl<K> Form<K> {
    fn serves(&self, a: &WideSum) -> bool {
        let whole = match self.way {
            Way::Halves => a.more.is_multiple_of(HALVES_MORE),
            // Bytes a lane sends at once.
            Way::Next => bytes_of(a).is_multiple_of(16),
            Way::End => bytes_of(a).is_multiple_of(8),
        };
        let [least, most] = self.rows;
        whole && (least..=most).contains(&a.rows)
    }
}

/// Any order of these forms is safe, on any rank.
pub(super) struct Wide<K> {
    /// The first form that serves a sum takes it.
    forms: Vec<Form<K>>,
    /// Bytes that still go in one round.
    cap: usize,
}

impl<K> Wide<K> {
    /// Compiles only when the knob is on.
    pub(super) fn open<E: std::fmt::Display>(
        rank: u32,
        knobs: &P2pKnobs,
        cores: u32,
        compile: impl Fn(&str, &'static str) -> Result<K, E>,
    ) -> Option<Self> {
        if knobs.fuse_wide && knobs.ce.0 {
            eprintln!("rank {rank}: wide steps stay apart: the copy engine moves sums");
        }
        let most = most_rows(knobs, cores) as usize;
        if most == 0 {
            return None;
        }
        let few = most.min(knobs.next_acks);
        let form = |(way, rows): (Way, [usize; 2])| {
            // Acks with the next flags need only the small text.
            let (define, sum) = match way {
                Way::Halves => ("#define P2P_HALVES 1\n", once_source(true)),
                Way::Next => ("", once_source(true)),
                Way::End => ("", intel_source()),
            };
            let text = define.to_owned() + &intel_defines(knobs) + &sum;
            let text = text + tessera_intel_grid::WIDE;
            let kernels = ENTRIES.map(|entry| compile(&text, entry));
            let [one, two] = kernels.map(|k| {
                k.inspect_err(|e| eprintln!("rank {rank}: wide steps stay apart: {e}"))
                    .ok()
            });
            Some(Form {
                kernels: [one?, two?],
                rows,
                way,
            })
        };
        let halves = knobs.halves;
        let served = [
            (halves > 0, Way::Halves, [halves, most]),
            (few > 0, Way::Next, [1, few]),
            (few < most, Way::End, [1, most]),
        ];
        let asked = served.into_iter();
        let asked = asked.filter_map(|(on, way, rows)| on.then_some((way, rows)));
        Some(Self {
            forms: asked.map(form).collect::<Option<_>>()?,
            cap: knobs.one_shot_max,
        })
    }

    /// The form serving `a`, with the kernel's place in `ENTRIES`.
    fn takes(&self, a: &WideSum) -> Option<(usize, &Form<K>)> {
        let two = usize::from(a.outs[0] != 0);
        let outs = a.outs.into_iter().chain([a.more_out]);
        let mut ptrs = [a.from].into_iter().chain(a.reads).chain(outs);
        // Behind the updates a lane adds at most four values.
        let more = a.more.is_multiple_of(4) && a.more <= 4 * LANES as usize;
        // Past one round the plain sum adds in another order.
        let fits = (a.width, a.streams) == SHAPE
            && more
            && (1..=self.cap).contains(&bytes_of(a))
            && ptrs.all(|p| p.is_multiple_of(8));
        let form = self.forms.iter().find(|f| f.serves(a)).filter(|_| fits)?;
        Some((two, form))
    }
}

/// Bytes of the sum in `a`.
fn bytes_of(a: &WideSum) -> usize {
    a.rows * (a.width + a.more) * 2
}

/// Queues the sum and the step after it, or declines.
pub(super) fn launch<D>(p: &mut P2p<D>, a: &WideSum) -> Result<bool, Error>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    let Some((two, form)) = p.wide.as_ref().and_then(|w| w.takes(a)) else {
        return Ok(false);
    };
    let (sched, grid) = p.plan_launch(bytes_of(a), bytes_of(a), Some(1))?;
    let served = 4 | SCHED_LEAN_SUM | SCHED_FAST_OS;
    if grid != 1 || sched & (7 | served) != served {
        return Ok(false);
    }
    let mut args = KernelArgs::new();
    args.device_ptr(p.areas.device_ptr())
        .device_ptr(p.counters.device_ptr())
        .device_ptr(p.fault.device_ptr())
        .device_ptr(p.seq.device_ptr())
        .u64(a.from);
    for ptr in a.reads.into_iter().chain(a.outs).chain([a.more_out]) {
        args.u64(ptr);
    }
    for count in [a.rows, a.width, a.more] {
        args.u32(count as u32);
    }
    for float in a.floats {
        args.u32(float.to_bits());
    }
    args.u32(p.ranks)
        .u32(p.rank)
        .u32(sched | SCHED_IO_BF16)
        .u64(p.timeout_ticks);
    p.ctx.programmatic(p.pdl);
    let groups = (a.rows as u32, 1, 1);
    let kernel = &form.kernels[two];
    p.ctx.launch(kernel, groups, (LANES, 1, 1), 0, &mut args)?;
    let (longer, code) = match a.more {
        0 => ("", SEEN[two]),
        _ => ("+more", SEEN[2]),
    };
    if seen_once(&mut p.seen_paths, code) {
        let (rank, norms, elems) = (p.rank, two + 1, bytes_of(a) / 2);
        eprintln!(
            "rank {rank}: all_reduce p2p_bf16 one_shot+wide{norms}{longer} (wire bf16, grid {}, elems {elems})",
            a.rows
        );
    }
    Ok(true)
}
