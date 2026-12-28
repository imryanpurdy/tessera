//! Four ranks start together, one with other settings.

use super::{settings, verdict};
use crate::p2p::{area, resolve_knobs};
use std::time::Duration;
use tessera_engine_comm::{Blocking, Memory, Transport, exchange_regions};
use tessera_lower::Knobs;

fn knobs(shape: &str) -> Knobs {
    let mut knobs = Knobs::default();
    for spec in shape.split_whitespace() {
        let own = if spec.contains(':') { "" } else { "p2p_sum:" };
        knobs.parse(&format!("{own}{spec}")).unwrap();
    }
    knobs
}

/// The results of `each` on ranks that start together.
pub(in crate::p2p) fn together<A: Send, T: Send, const N: usize>(
    args: [A; N],
    each: fn(&mut dyn Transport, A) -> T,
) -> Vec<T> {
    let links = Memory::ranks(N as u32, &exchange_regions(N as u32, 256));
    std::thread::scope(|scope| {
        let open = |(link, arg)| {
            scope.spawn(move || each(&mut Blocking::new(link, 256, Duration::from_secs(20)), arg))
        };
        let ranks: Vec<_> = links.into_iter().zip(args).map(open).collect();
        ranks.into_iter().map(|r| r.join().unwrap()).collect()
    })
}

/// Shared settings of `cores` cores that join wide steps.
fn joining(cores: u32) -> Vec<(&'static str, u64)> {
    settings(&resolve_knobs(&Knobs::default(), "0xe223"), cores)
}

/// Each rank's message when rank 2 starts with `two`.
fn odd(all: &str, two: &str) -> Vec<Result<(), String>> {
    together([all, all, two, all].map(knobs), |boot, own| {
        let shared = settings(&resolve_knobs(&own, "0xe223"), 32);
        area::agree(boot, Ok(()), "peer setup", &shared).map_err(|e| e.to_string())
    })
}

/// Shared settings with the kill switch `switch` set.
fn without(switch: &str) -> Vec<(&'static str, u64)> {
    let knobs = resolve_knobs(&Knobs::default(), "0xe223");
    settings(&knobs.without(|name| name == switch), 32)
}

const UNLIKE: [(&str, &str); 14] = [
    ("crossover=8192", "p2p crossover is 8192 on rank 2, 24576"),
    ("one_shot_max_bytes=16384", "p2p sum one-shot cap is 16384"),
    ("intel_p2p_fast_sync=0", "p2p fast sync is 0 on rank 2, 1"),
    ("intel_gather_once_bytes=0", "gather cap is 0 on rank 2,"),
    ("intel_split_gather_rows=8", "gather rows is 8 on rank 2,"),
    ("intel_host_stop=0", "host stop in ms is 0 on rank 2, 500"),
    ("intel_bulk=0", "even exchanges is 0 on rank 2, 2"),
    ("intel_next_acks=0", "next flags is 0 on rank 2, 64"),
    ("intel_next_acks_rows=8", "next flags is 8 on rank 2, 64"),
    ("intel_halves_rows=24", "in halves is 24 on rank 2, 28"),
    ("intel_fuse_wide=0", "wide-residual rows is 0 on rank 2, 64"),
    ("join_sums:on=0", "joined sum cap is 0 on rank 2, 491520"),
    ("all_to_all:max_bytes=64", "rows cap is 64 on rank 2,"),
    ("intel_rank_check=0", "rank 2 sent other p2p settings"),
];

/// Ranks agree on these acks even where nothing is checked.
const NEXT: &str = "intel_rank_check=0";
/// The same, but all launches collect their acks.
const NONE: &str = "intel_rank_check=0 intel_next_acks=0 intel_halves_rows=0";

#[test]
fn unlike_ranks_refused() {
    // Local settings may differ.
    let fine = |shape: &&str| odd("", shape).iter().all(Result::is_ok);
    assert!(["", "threads=128 grid=8 intel_spins=9"].iter().all(fine));
    for (shape, why) in UNLIKE {
        let refused = |said: Result<_, String>| said.unwrap_err().contains(why);
        assert!(odd("", shape).into_iter().all(refused), "{shape}");
    }
    assert_ne!(without("TESSERA_DISABLE_P2P_FAST"), without(""));
    assert_eq!(without("TESSERA_DISABLE_P2P_RANK_CHECK").len(), 2);
    // Other chips send the byte they always sent.
    for chip in ["0xe20b", "sm_121", "gfx942"] {
        let shared = settings(&resolve_knobs(&Knobs::default(), chip), 32);
        assert_eq!(verdict(true, &shared), [1]);
    }
    let fit = |(all, two)| odd(all, two).iter().flatten().count();
    let pairs = [(NEXT, NEXT), (NEXT, NONE), (NONE, NONE)];
    assert_eq!(pairs.map(fit), [4, 0, 4]);
    // Every sum the plan joins still takes one round.
    let served = resolve_knobs(&Knobs::default(), "0xe223");
    assert_eq!(served.joined_max, served.one_shot_max);
    // Unlike cards may take unlike row counts.
    assert_ne!(joining(20), joining(32));
}
