//! Launch sizes, times and host pages of the card tests.

use tessera_graph::DimName;
use tessera_interp::Tensor;
use tessera_kv::Move;
use tessera_lower::{Launch, Plan, Slot};
use tessera_run::host_layout::host_layout;
use tessera_run::{Backed, HostPool};
use tessera_run_device::Run;

/// Rows of a launch: decode, drafts, users and prompt chunks.
pub(super) const ROWS: [usize; 9] = [1, 4, 16, 64, 65, 96, 128, 512, 2048];
/// Live keys, and the width a plan gives them.
pub(super) const KEYS: [[usize; 2]; 3] = [[4096, 4096], [32_768, 32_768], [100_000, 131_072]];
/// Longest step the card may see, in microseconds.
const MOST_US: f64 = 3e5;

/// Sets the live key count, as each served step does.
pub(super) fn hold(run: &mut dyn Run, live: usize) {
    run.bind(DimName::Context, live as u32);
}

/// Checks that `hold` sets every size `plan` reads at launch.
pub(super) fn sizes_held(plan: &Plan, live: usize) {
    let held = |name: DimName| (name == DimName::Context).then_some(live as u32);
    for step in &plan.steps {
        let set = |l: Launch| l.bound(&held).is_some();
        let name = step.kernel.name();
        assert!(step.launches().into_iter().all(set), "{name} lacks a size");
    }
}

/// Users behind `rows`: one per decode row up to sixteen.
pub(super) const fn users(rows: usize) -> usize {
    match rows {
        16 | 64 => 16,
        _ => 1,
    }
}

/// Slot and position of each row, the newest key last.
pub(super) fn places(rows: usize, live: usize) -> [Vec<u32>; 2] {
    let (seqs, each) = (users(rows), rows / users(rows));
    let at = |r: usize| (live - each + r / seqs) as u32;
    let slots = (0..rows).map(|r| (r % seqs) as u32);
    [slots.collect(), (0..rows).map(at).collect()]
}

/// Median card microseconds of the kernels named `names`, per step.
pub(super) fn micros(run: &mut dyn Run, inputs: &[Tensor], names: &[&str]) -> f64 {
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    run.run(&views).expect("a first run");
    run.profiling(true);
    let mut seen: Vec<f64> = (0..5)
        .map(|_| {
            run.run(&views).expect("a timed run");
            spent(run, names)
        })
        .collect();
    run.profiling(false);
    median(&mut seen)
}

/// Card microseconds of the kernels named `names` since last asked.
fn spent(run: &mut dyn Run, names: &[&str]) -> f64 {
    let spent = run.take_profile().expect("a profile").spent;
    let ours = spent
        .iter()
        .filter(|(key, _)| names.iter().any(|n| key.starts_with(n)));
    let us = ours.map(|(_, t)| 1e6 * t.seconds).sum::<f64>();
    assert!(us > 0.0, "no times of {names:?} in {:?}", spent.keys());
    assert!(us < MOST_US, "{names:?} took {us:.0} us");
    us
}

fn median(seen: &mut [f64]) -> f64 {
    seen.sort_by(f64::total_cmp);
    seen[seen.len() / 2]
}

/// As `micros` for each of `arms`, in turns.
pub(super) fn turns(arms: &mut [Box<dyn Run>], inputs: &[Tensor], names: &[&str]) -> Vec<f64> {
    const TURNS: usize = 11;
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    for run in &mut *arms {
        run.run(&views).expect("a first run");
        run.profiling(true);
    }
    let mut seen = vec![Vec::new(); arms.len()];
    for turn in 0..TURNS {
        for i in 0..arms.len() {
            let at = (turn + i) % arms.len();
            let run = &mut *arms[at];
            // An untimed run wakes the card for the timed one.
            run.run(&views).expect("a run");
            run.take_profile();
            run.run(&views).expect("a timed run");
            seen[at].push(spent(run, names));
        }
    }
    seen.iter_mut().map(|us| median(us)).collect()
}

/// One line of a table, by rows.
pub(super) fn line(what: &str, us: &[f64]) {
    let cells: String = us.iter().map(|t| format!(" {t:>9.1}")).collect();
    println!("{what:<34}{cells}");
}

pub(super) fn head(what: &str, rows: &[usize]) {
    let cells: String = rows.iter().map(|r| format!(" {r:>9}")).collect();
    println!("{what:<34}{cells}  rows, us per layer");
}

/// Marks an entry whose page lies in the host pool.
const HOST: u32 = 1 << 30;

/// Whether pages of `slot` may lie in the host pool.
pub(super) fn may_leave(plan: &Plan, slot: Slot, page: usize) -> bool {
    let Some((spans, ..)) = host_layout(plan, 1, page) else {
        return false;
    };
    let at = |s: &Slot| (s.buffer, s.offset);
    let mut kept = plan.kept.iter();
    kept.any(|(index, s)| at(s) == at(&slot) && spans.contains_key(index))
}

/// Moves every third page, then spoils the card's copy.
pub(super) fn demote(run: &mut dyn Run, slots: &[Slot], table: &[u8], page: usize) {
    let leave = slots.iter().all(|s| may_leave(run.plan(), *s, page));
    assert!(leave, "a cache that stays on the card");
    let pages = table
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b));
    let away = |p: &u32| p % 3 == 1;
    let pairs: Vec<(u32, u32)> = pages.clone().filter(away).map(|p| (p, p)).collect();
    let pool = run.open_host_kv(pages.len(), page, Backed::Own);
    assert_ne!(pool.expect("a host pool"), HostPool::None);
    let moved = run.move_kv_pages(Move::Demote, &pairs);
    assert!(moved.expect("a copy") && !pairs.is_empty());
    for slot in slots {
        let spoiled = vec![0x7F; slot.bytes() / pages.len()];
        for (at, _) in &pairs {
            let from = *at as usize * spoiled.len();
            run.held_mut().upload_at(*slot, from, &spoiled).unwrap();
        }
    }
    let place = |p: u32| if away(&p) { p | HOST } else { p };
    let entries: Vec<u8> = pages.flat_map(|p| place(p).to_le_bytes()).collect();
    let tables = [run.plan().table, run.plan().index_table];
    for t in tables.into_iter().flatten() {
        run.held_mut().upload(t, &entries).unwrap();
    }
}
