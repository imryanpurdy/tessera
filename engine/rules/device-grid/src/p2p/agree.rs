//! Refuses ranks whose settings would pick different paths.

use super::fused::P2pKnobs;
use super::wide::most_rows;
use tessera_engine_comm::Error;

#[cfg(test)]
pub(super) mod agree_test;

/// A name, and a value every rank must share.
pub(super) type Setting = (&'static str, u64);

/// Settings that pick paths on `cores`, empty when unchecked.
pub(super) fn settings(knobs: &P2pKnobs, cores: u32) -> Vec<Setting> {
    let next = ("rows with acks in the next flags", knobs.next_acks as u64);
    let halves = ("rows from which sums cross in halves", knobs.halves as u64);
    if !knobs.rank_check {
        // Ranks with unlike acks would wait for each other.
        let on = knobs.owes_acks();
        return on.then_some([next, halves]).into_iter().flatten().collect();
    }
    let [small, scatter] = knobs.cross;
    let stop_ms = knobs.host_stop.then_some(knobs.stop_ms as u64);
    vec![
        ("crossover", small as u64),
        ("scatter crossover", scatter as u64),
        ("sum one-shot cap", knobs.one_shot_max as u64),
        ("lean sum", knobs.lean_sum.into()),
        ("fast sum", knobs.p2p_fast.into()),
        ("fast sync", knobs.p2p_fast_sync.into()),
        ("one-round gather cap", knobs.gather_once_max as u64),
        ("split gather rows", knobs.split_gather_rows as u64),
        ("host stop in ms", stop_ms.unwrap_or(0)),
        ("small even exchanges", knobs.bulk as u64),
        next,
        halves,
        ("fused add and norm", knobs.sum_add_norm.into()),
        ("fused post-mix", knobs.hc_post_sum.into()),
        ("fused width", knobs.fused_max_width as u64),
        ("fused wide-residual rows", most_rows(knobs, cores).into()),
        ("joined sum cap", knobs.joined_max as u64),
        ("own rows cap", knobs.own_max as u64),
    ]
}

/// The verdict byte, then this rank's settings.
pub(super) fn verdict(ok: bool, mine: &[Setting]) -> Vec<u8> {
    let words = mine.iter().flat_map(|(_, value)| value.to_le_bytes());
    std::iter::once(u8::from(ok)).chain(words).collect()
}

/// Fails alike on every rank when settings differ.
pub(super) fn check(said: &[Vec<u8>], mine: &[Setting]) -> Result<(), Error> {
    let Some(first) = said.first() else {
        return Ok(());
    };
    let Some(rank) = said.iter().position(|other| other != first) else {
        return Ok(());
    };
    let words = |v: &[u8]| -> Vec<u64> {
        let (words, _) = v.get(1..).unwrap_or_default().as_chunks::<8>();
        words.iter().map(|w| u64::from_le_bytes(*w)).collect()
    };
    let (a, b) = (words(first), words(&said[rank]));
    let named = a.len() == mine.len() && b.len() == mine.len();
    let mut pairs = mine.iter().zip(a.iter().zip(&b));
    let what = match pairs.find(|(_, (a, b))| a != b) {
        Some(((name, _), (a, b))) if named => {
            format!("p2p {name} is {b} on rank {rank}, {a} on rank 0")
        }
        _ => format!("rank {rank} sent other p2p settings than rank 0"),
    };
    Err(Error::Fit(format!("{what}: start every rank alike")))
}
