//! Picks on a card, at every launch size.

use super::parity::{Data, best, row_keys};
use super::{DIM, FORMS, GIVEN, HEADS, Spec, pick_step};
use crate::testutil::timed::{demote, hold, may_leave, sizes_held};
use tessera_interp::Tensor;
use tessera_lower::{Plan, Settings, Slot, Step, kept};
use tessera_run_device::{Run, open};

/// Launch sizes that must agree with 64 rows.
const LAUNCHES: [usize; 7] = [1, 2, 4, 5, 8, 16, 33];

/// The cases to run, by form.
fn cases() -> [Spec; 3] {
    let paged = kept::named("paged").expect("a paged layout");
    FORMS.map(|(key, float)| Spec {
        seqs: 3,
        rows: 64,
        width: 8192,
        keep: 2048,
        layout: paged,
        key,
        float,
    })
}

/// Whether the picks are still there after the last step.
fn picks_survive(plan: &Plan) -> bool {
    let picks = pick_step(plan).expect("a fused pick").write;
    let end = |s: &Slot| s.offset + s.bytes();
    let after = plan.steps.iter().skip_while(|s| s.write != picks).skip(1);
    let mut writes = after.flat_map(|s| s.also.iter().chain([&s.write]));
    writes.all(|w| w.buffer != picks.buffer || end(w) <= picks.offset || end(&picks) <= w.offset)
}

/// Checks that each card case runs and keeps its picks.
pub(super) fn cases_readable() {
    let sizes = LAUNCHES.into_iter().chain([64]);
    let parts = sizes.flat_map(|rows| cases().map(|s| Spec { rows, ..s }));
    for s in parts.chain(super::times::specs()) {
        let plan = s.plan("");
        assert!(picks_survive(&plan), "{} rows, {} keys", s.rows, s.width);
        sizes_held(&plan, s.width);
        // Launches fail while the key count is unset.
        let picks = pick_step(&plan).expect("a fused pick").launches();
        assert!(picks.into_iter().all(|l| l.bound(&|_| None).is_none()));
    }
    // Served index keys stay on the card. These may leave.
    for s in cases() {
        let page = s.layout.page().expect("pages");
        let leaves = |plan: &Plan| may_leave(plan, index_keys(&s, plan), page);
        assert!(!leaves(&s.plan("")) && leaves(&s.hosted()));
        sizes_held(&s.hosted(), s.width);
    }
}

/// The slot that keeps the index keys.
fn index_keys(s: &Spec, plan: &Plan) -> Slot {
    let kept = |r: &&Slot| r.len == s.seqs * s.width * DIM;
    let mut reads = plan.steps.iter().flat_map(|t| &t.reads);
    *reads.find(kept).expect("kept keys")
}

/// Runs `s` on the card and reads its picks back.
pub(super) fn picks_on(s: &Spec, d: &Data, settings: &Settings) -> Vec<Vec<u32>> {
    let (mut run, inputs) = ready(s, d, s.plan(""), settings);
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    run.run(&views).unwrap();
    picks_of(&*run, s)
}

/// A runner whose pools hold `d`, and its inputs.
pub(super) fn ready(
    s: &Spec,
    d: &Data,
    plan: Plan,
    settings: &Settings,
) -> (Box<dyn Run>, [Tensor; 5]) {
    let keys = index_keys(s, &plan);
    let tables = [plan.table, plan.index_table];
    let mut run = open(plan, settings).unwrap();
    hold(&mut *run, d.live);
    let [_, store, _, _, _, table, _] = d.buffers(s, false);
    run.held_mut().upload(keys, &store).unwrap();
    for t in tables.into_iter().flatten() {
        run.held_mut().upload(t, &table).unwrap();
    }
    let ids = |v: &[u32]| Tensor::u32(vec![s.rows], v.to_vec());
    let float = |shape, v: &[f32]| Tensor::f32(shape, v.iter().map(|v| v * GIVEN).collect());
    let inputs = [
        float(vec![s.rows, HEADS, DIM], &d.queries),
        Tensor::f32(vec![s.rows, DIM], d.own_keys(s.width)),
        float(vec![s.rows, 1, HEADS], &d.weights),
        ids(&d.slots),
        ids(&d.positions),
    ];
    (run, inputs)
}

/// The step that writes the picks.
pub(super) fn picking(plan: &Plan) -> usize {
    let picks = |t: &Step| t.write.form.name() == "u32";
    plan.steps.iter().position(picks).expect("picks")
}

/// The picks of the last step, by row.
pub(super) fn picks_of(run: &dyn Run, s: &Spec) -> Vec<Vec<u32>> {
    let picks = run.plan().steps[picking(run.plan())].write;
    let mut bytes = vec![0u8; picks.bytes()];
    run.held().download(picks, 0, &mut bytes).unwrap();
    let words: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    words.chunks(s.keep).map(<[u32]>::to_vec).collect()
}

/// Rows whose picks differ from the reference on exact scores.
fn wrong(s: &Spec, d: &Data, got: &[Vec<u32>]) -> Vec<usize> {
    let want = |r: usize| best(&row_keys(d, s.width, r), s.keep, s.width);
    (0..s.rows).filter(|r| got[*r] != want(*r)).collect()
}

/// Prints and collects the outcome of one case.
fn note(faults: &mut Vec<String>, s: &Spec, what: &str, wrong: &[usize]) {
    let name = format!("{} keys, {} queries, {what}", s.key.name(), s.float.name());
    println!(
        "{name}: {} of {} rows differ {wrong:?}",
        wrong.len(),
        s.rows
    );
    if !wrong.is_empty() {
        faults.push(name);
    }
}

/// Picks from index keys that partly lie on the host.
pub fn card_pages(settings: &Settings) {
    let mut faults = Vec::new();
    for s in cases() {
        let d = Data::new(&s, 8001, 25, true);
        let (mut run, inputs) = ready(&s, &d, s.hosted(), settings);
        let keys = index_keys(&s, run.plan());
        let [_, _, _, _, _, table, _] = d.buffers(&s, false);
        demote(&mut *run, &[keys], &table, s.layout.page().expect("pages"));
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        run.feed(&views).unwrap();
        let last = picking(run.plan());
        run.submit(0..last + 1).unwrap();
        let odd = wrong(&s, &d, &picks_of(&*run, &s));
        note(&mut faults, &s, "host pages", &odd);
    }
    assert!(faults.is_empty(), "{faults:#?}");
}

/// Exact scores, then rows at every launch size.
pub fn card_parity(settings: &Settings) {
    let mut faults = Vec::new();
    for s in cases() {
        let cases = [
            ("full lists", Data::new(&s, 8001, 21, true)),
            ("short lists", Data::new(&s, 8001, 23, true).early()),
        ];
        for (what, d) in cases {
            for rows in [64, 8] {
                let (s, d) = (Spec { rows, ..s }, d.rows(0, rows));
                note(
                    &mut faults,
                    &s,
                    what,
                    &wrong(&s, &d, &picks_on(&s, &d, settings)),
                );
            }
        }
        // Equal sums in another order, so rounding decides each pick.
        let d = Data::shuffled(&s, 8001, 22);
        let whole = picks_on(&s, &d, settings);
        let odd = wrong(&s, &d, &whole).len();
        println!("  {odd} of 64 rows round otherwise than the reference");
        for rows in LAUNCHES {
            let few = Spec { rows, ..s };
            let part = picks_on(&few, &d.rows(0, rows), settings);
            let odd: Vec<usize> = (0..rows).filter(|r| part[*r] != whole[*r]).collect();
            note(&mut faults, &few, "beside a launch of 64", &odd);
        }
    }
    assert!(faults.is_empty(), "{faults:#?}");
}
