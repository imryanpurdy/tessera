//! Card times of the pick, checked against the CPU.

use super::card::{picking, picks_of, picks_on, ready};
use super::parity::{Data, best, rounded, row_keys};
use super::{DIM, HEADS, Spec, pick_step};
use crate::testutil::timed::{KEYS, ROWS, head, line, micros, places, users};
use std::thread::scope;
use tessera_interp::Tensor;
use tessera_lower::Settings;
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM};
use tessera_lower::kept;
use tessera_run_device::Run;
use tessera_testkit::Noise;

/// Keys of the longest context served.
const LONGEST: usize = 262_144;
/// Picks that rounding may change in one row.
const SLACK: usize = 2;
/// Last-place units between scores that rounding may swap.
const NEAR: u32 = 256;
/// The default, then smaller tables and either group size.
const ARMS: [&str; 4] = ["", "table_mb=16", "wide_rows=0", "wide_rows=64"];

/// `rows` rows of a served layer.
pub(super) fn spec(rows: usize, width: usize) -> Spec {
    Spec {
        seqs: users(rows),
        rows,
        width,
        keep: 2048,
        layout: kept::named("paged").expect("a paged layout"),
        key: FP8_FORM,
        float: BF16_FORM,
    }
}

/// Keys like a normed layer's, sizes from 1/4 to 2.
fn codes(noise: &mut Noise, count: usize) -> Vec<u8> {
    let one = |w: u32| (w & 0x87 | (5 + (w >> 3 & 15) % 3) << 3) as u8;
    let words = (0..count.div_ceil(4)).map(|_| noise.word());
    let bytes = words.flat_map(|w| w.to_le_bytes().map(|b| one(u32::from(b))));
    bytes.take(count).collect()
}

/// Every user holds the same keys from another start.
fn data(s: &Spec, live: usize) -> Data {
    let mut noise = Noise(live as u64);
    let one = codes(&mut noise, s.width * DIM);
    let mut keys = Vec::with_capacity(s.seqs * one.len());
    for u in 0..s.seqs {
        let from = u * 977 % s.width * DIM;
        keys.extend_from_slice(&one[from..]);
        keys.extend_from_slice(&one[..from]);
    }
    let mut floats = |n: usize| -> Vec<f32> { (0..n).map(|_| rounded(noise.draw())).collect() };
    let queries = floats(s.rows * HEADS * DIM);
    let weights = floats(s.rows * HEADS);
    let [slots, positions] = places(s.rows, live);
    Data {
        queries,
        weights,
        keys,
        slots,
        positions,
        live,
    }
}

/// Launch sizes at `width` keys. The longest runs prompts alone.
fn sizes(width: usize) -> impl Iterator<Item = usize> {
    ROWS.into_iter()
        .filter(move |rows| width < LONGEST || *rows > 64)
}

/// Every launch that `card_times` reads picks from.
pub(super) fn specs() -> impl Iterator<Item = Spec> {
    let widths = KEYS.map(|[_, width]| width).into_iter().chain([LONGEST]);
    widths.flat_map(|width| sizes(width).map(move |rows| spec(rows, width)))
}

/// Picks unlike the reference's. All must score like its lowest.
fn strays(keys: &[u32], whole: usize, got: &[u32]) -> Result<usize, String> {
    let want = best(keys, got.len(), whole);
    let whole = whole as u32;
    // A key picked twice hides one that is lost.
    if !got.windows(2).all(|w| w[0] < w[1] || *w == [whole; 2]) {
        return Err("picks repeat or leave their order".into());
    }
    let held = |picks: &[u32]| picks.partition_point(|p| *p < whole);
    if held(got) != held(&want) {
        return Err(format!("{} picks, not {}", held(got), held(&want)));
    }
    let score = |p: &u32| keys.get(*p as usize).copied().unwrap_or(0);
    let cut = want[..held(&want)].iter().map(score).min().unwrap_or(0);
    let mut most = 0;
    for (picks, others) in [(&want[..], got), (got, &want[..])] {
        let odd = picks.iter().filter(|p| others.binary_search(p).is_err());
        let odd: Vec<&u32> = odd.collect();
        if let Some(p) = odd.iter().find(|p| score(p).abs_diff(cut) > NEAR) {
            return Err(format!("key {p} does not score like the last pick"));
        }
        most = most.max(odd.len());
    }
    Ok(most)
}

/// Most strays in the first, middle and last row.
pub(super) fn checked(s: &Spec, d: &Data, got: &[Vec<u32>]) -> Result<usize, String> {
    let check = |r: usize| match strays(&row_keys(d, s.width, r), s.width, &got[r]) {
        Ok(n) if n > SLACK => Err(format!("row {r}: {n} strays")),
        Ok(n) => Ok(n),
        Err(e) => Err(format!("row {r}: {e}")),
    };
    let odd = scope(|t| {
        let rows = [0, s.rows / 2, s.rows - 1].map(|r| t.spawn(move || check(r)));
        rows.map(|h| h.join().expect("a reference"))
    });
    odd.into_iter().try_fold(0usize, |most, n| Ok(most.max(n?)))
}

/// The check refuses wrong lists and accepts close ones.
pub fn faults_show() {
    let whole = 4096;
    // Scores far apart, in no order.
    let mut keys: Vec<u32> = (0..4000)
        .map(|k| (1 << 31) + k * 1031 % 4000 * 9999)
        .collect();
    let want = best(&keys, 2048, whole);
    let (low, high) = {
        let mut order: Vec<usize> = (0..keys.len()).collect();
        order.sort_by_key(|k| std::cmp::Reverse(keys[*k]));
        (order[2047], order[2048])
    };
    let changed = |at: usize, to: u32| {
        let mut got = want.clone();
        got[at] = to;
        got.sort_unstable();
        got
    };
    let last = want.iter().position(|p| *p as usize == low).expect("a cut");
    let faults = [
        ("a key twice, another lost", changed(7, want[8])),
        ("a key lost", changed(7, whole as u32)),
        ("a lower key instead", changed(last, high as u32)),
        ("another order", want.iter().rev().copied().collect()),
    ];
    for (name, got) in &faults {
        let seen = strays(&keys, whole, got);
        println!("{name}: {}", seen.expect_err(name));
    }
    assert_eq!(strays(&keys, whole, &want), Ok(0));
    // Rounding may swap keys whose scores all but tie.
    keys[high] = keys[low] - 9;
    let swapped = changed(last, high as u32);
    assert_eq!(strays(&keys, whole, &swapped), Ok(1));
}

/// MiB of the score table of `run`.
fn table_mib(run: &dyn Run) -> f64 {
    let step = pick_step(run.plan()).expect("a fused pick");
    step.also.first().map_or(0.0, |t| t.bytes() as f64) / f64::from(1 << 20)
}

/// Rows pick the same keys alone as among 64.
fn rows_agree(settings: &Settings) {
    let [live, width] = KEYS[1];
    let s = spec(64, width);
    let d = data(&s, live);
    let want = picks_on(&s, &d, settings);
    for (from, rows) in [(0, 1), (5, 4), (20, 16)] {
        let got = picks_on(&Spec { rows, ..s }, &d.rows(from, rows), settings);
        assert!(got == want[from..from + rows], "{rows} rows from {from}");
    }
}

/// The same data gives the reference's picks on the host.
pub fn host_picks() {
    for rows in [4, 16] {
        let s = Spec {
            float: F32_FORM,
            ..spec(rows, 4096)
        };
        let d = data(&s, 4000);
        let (mut run, inputs) = ready(&s, &d, s.plan_on(&s.host()), &Settings::default());
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let last = picking(run.plan());
        run.feed(&views).unwrap();
        run.submit(0..last + 1).unwrap();
        // The generic kernel lists the best first.
        let mut got = picks_of(&*run, &s);
        got.iter_mut().for_each(|row| row.sort_unstable());
        checked(&s, &d, &got).expect("the reference's picks");
    }
}

/// Whether an arm changes the launches of `rows` rows.
fn differs(arm: &str, rows: usize, width: usize) -> bool {
    match arm {
        "" => sizes(width).any(|r| r == rows),
        "table_mb=16" => rows >= 512,
        // Slices of 32 MiB hold 64 rows from here on.
        "wide_rows=0" => rows >= 512 && width >= 131_072,
        _ => (65..=96).contains(&rows) && width < 131_072,
    }
}

/// Times each launch size. Arms must pick the same keys.
pub fn card_times(settings: &Settings) {
    head("dsa_pick", &ROWS);
    let (mut worst, mut faults) = (0, Vec::new());
    for [live, width] in KEYS.into_iter().chain([[LONGEST; 2]]) {
        let mut first: [Vec<Vec<u32>>; ROWS.len()] = Default::default();
        for arm in ARMS {
            let [mut us, mut mib] = [[f64::NAN; ROWS.len()]; 2];
            for (at, rows) in ROWS.into_iter().enumerate() {
                if !differs(arm, rows, width) {
                    continue;
                }
                let s = spec(rows, width);
                let d = data(&s, live);
                let (mut run, inputs) = ready(&s, &d, s.plan(arm), settings);
                us[at] = micros(&mut *run, &inputs, &["dsa_pick"]);
                mib[at] = table_mib(&*run);
                let got = picks_of(&*run, &s);
                let what = format!("{rows} rows, {live} keys {arm}");
                if !arm.is_empty() {
                    if got != first[at] {
                        faults.push(format!("{what}: other picks than by default"));
                    }
                    continue;
                }
                match checked(&s, &d, &got) {
                    Ok(n) => worst = worst.max(n),
                    Err(e) => faults.push(format!("{what}: {e}")),
                }
                first[at] = got;
            }
            if us.iter().any(|t| t.is_finite()) {
                line(&format!("{live} keys {arm}"), &us);
                line("  score table, MiB", &mib);
            }
        }
    }
    println!("at most {worst} of 2048 picks of a row differ from the CPU");
    assert!(faults.is_empty(), "{faults:#?}");
    rows_agree(settings);
}
