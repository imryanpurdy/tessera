//! Card times with a sample and without, arms in turn.

use super::card::{picks_of, ready};
use super::parity::{Data, fp8_value};
use super::times::{checked, spec};
use super::{DIM, HEADS, Spec};
use crate::testutil::timed::{head, line, places, turns, users};
use std::time::{Duration, Instant};
use tessera_interp::Tensor;
use tessera_lower::Settings;
use tessera_run_device::Run;
use tessera_testkit::Noise;

/// Live keys and planned width.
pub type Keys = [usize; 2];
/// Prompts that end within seconds.
pub const SHORT: [Keys; 2] = [[4155, 8192], [30_480, 32_768]];
/// Prompts whose picks take longest.
pub const LONG: [Keys; 2] = [[101_580, 131_072], [200_000, 262_144]];
const ROWS: [usize; 5] = [1, 4, 16, 64, 512];
/// The plain pick runs twice, so chance shows.
const ARMS: [&str; 3] = ["probe=0", "", "probe=0"];
/// Picks that rounding may change in one row.
const SLACK: usize = 2;
/// FP8 numbers that add up to one score.
const DIGITS: usize = 4;
/// Most rows of scores for one set of keys.
const HELD: usize = DIM / DIGITS;
/// Brings scores up to 27 into the range of FP8.
const SCALE: f32 = 16.0;
/// Latest start of a launch. Killing one resets its card.
const LIMIT: Duration = Duration::from_secs(200);

/// Score rows of one kind.
struct Kind {
    name: String,
    rows: Vec<Vec<f32>>,
}

/// Rows like text: neighbours score alike, `above` moves zero.
fn drawn(live: usize, (name, above): (&str, f32)) -> Kind {
    let mut noise = Noise(live as u64);
    let mut row = || {
        let mut run = 0.0;
        let one = |k: usize| {
            // Four uniform draws are close to a normal one.
            let mut normal = || (0..4).map(|_| noise.draw()).sum::<f32>() * 0.866;
            if k.is_multiple_of(48) {
                run = normal();
            }
            0.6 * run + 0.8 * normal() + above
        };
        (0..live).map(one).collect()
    };
    let rows = (0..8).map(|_| row()).collect();
    Kind {
        name: name.into(),
        rows,
    }
}

/// Rows of real texts: files `LIVE-NAME.f32` in `DSA_SCORES`.
#[allow(clippy::disallowed_methods, reason = "real rows stay outside")]
fn real(live: usize) -> Vec<Kind> {
    let Some(dir) = std::env::var_os("DSA_SCORES") else {
        return Vec::new();
    };
    let files = std::fs::read_dir(dir).expect("a folder of scores");
    let mut files: Vec<_> = files.map(|f| f.expect("a file").path()).collect();
    files.sort();
    let kind = |path: &std::path::PathBuf| {
        let name = path.file_stem()?.to_str()?;
        let name = name.strip_prefix(&format!("{live}-"))?.to_string();
        let bytes = std::fs::read(path).expect("scores");
        let words = bytes.as_chunks::<4>().0.iter();
        let scores: Vec<f32> = words.map(|b| f32::from_le_bytes(*b)).collect();
        let rows = scores.chunks_exact(live).map(<[f32]>::to_vec).collect();
        Some(Kind { name, rows })
    };
    files.iter().filter_map(kind).collect()
}

/// Keys and queries whose scores are `rows`, one after the other.
fn scored(s: &Spec, live: usize, rows: &[Vec<f32>]) -> Data {
    let sizes: Vec<f32> = (0..0x7F).map(fp8_value).collect();
    let nearest = |v: f32| -> u8 {
        let at = sizes.partition_point(|x| *x < v.abs()).clamp(1, 0x7E);
        let up = sizes[at] - v.abs() < v.abs() - sizes[at - 1];
        let code = (at - usize::from(!up)) as u8;
        code | if v < 0.0 { 0x80 } else { 0 }
    };
    let held = rows.len().min(HELD);
    let mut keys = vec![0u8; s.width * DIM];
    for (r, scores) in rows[..held].iter().enumerate() {
        for (key, score) in keys.as_chunks_mut::<DIM>().0.iter_mut().zip(scores) {
            let mut left = score * SCALE;
            for digit in &mut key[r * DIGITS..][..DIGITS] {
                *digit = nearest(left);
                left -= fp8_value(*digit);
            }
        }
    }
    // One head adds what is above zero, one the rest.
    let mut queries = vec![0.0; s.rows * HEADS * DIM];
    let of_rows = queries.as_chunks_mut::<{ HEADS * DIM }>().0.iter_mut();
    for (r, q) in of_rows.enumerate() {
        let at = r % held * DIGITS;
        q[at..at + DIGITS].fill(1.0);
        q[DIM + at..DIM + at + DIGITS].fill(-1.0);
    }
    let weights = [1.0 / SCALE, -1.0 / SCALE, 0.0, 0.0].repeat(s.rows);
    let [slots, positions] = places(s.rows, live);
    Data {
        queries,
        weights,
        keys: keys.repeat(s.seqs),
        slots,
        positions,
        live,
    }
}

/// Rows with about 30 of 100 scores above zero.
pub(super) fn some(s: &Spec, live: usize) -> Data {
    scored(s, live, &drawn(live, ("some", -0.52)).rows)
}

/// Share of scores above zero, in one row and all.
fn shares(rows: &[Vec<f32>]) -> [f32; 2] {
    let share = |rows: &[Vec<f32>]| {
        let all = rows.iter().map(Vec::len).sum::<usize>();
        let above = rows.iter().flatten().filter(|v| **v > 0.0).count();
        100.0 * above as f32 / all as f32
    };
    [share(&rows[..1]), share(rows)]
}

/// Picks of every arm, and their times.
fn compared(
    s: &Spec,
    d: &Data,
    settings: &Settings,
    faults: &mut Vec<String>,
) -> [f64; ARMS.len()] {
    let mut inputs: Vec<Tensor> = Vec::new();
    let mut arms: Vec<Box<dyn Run>> = Vec::new();
    for knobs in ARMS {
        let (run, given) = ready(s, d, s.plan(knobs), settings);
        arms.push(run);
        inputs = given.into();
    }
    let us = turns(&mut arms, &inputs, &["dsa_pick"]);
    let picks: Vec<_> = arms.iter().map(|run| picks_of(&**run, s)).collect();
    match checked(s, d, &picks[0]) {
        Ok(strays) if strays <= SLACK => {}
        other => faults.push(format!("{} rows, {} keys: {other:?}", s.rows, d.live)),
    }
    for (knobs, picks) in ARMS.iter().zip(&picks).filter(|(_, p)| **p != picks[0]) {
        let rows = picks.len();
        faults.push(format!(
            "{} keys, {rows} rows, {knobs}: other picks",
            d.live
        ));
    }
    std::array::from_fn(|i| us[i])
}

/// Times and picks with and without a sample, on cards.
pub fn card_bounds(settings: &Settings, all: &[Keys]) {
    let (clock, mut faults) = (Instant::now(), Vec::new());
    head("dsa_pick", &ROWS);
    let late = |keys: &Keys| bounds_at(settings, keys, clock, &mut faults);
    let late = all.iter().map(late).sum::<usize>();
    println!("{late} launches left out, {:?}", clock.elapsed());
    assert!(faults.is_empty(), "{faults:#?}");
    assert_eq!(late, 0, "no time for some launches");
}

/// The launches at `live` keys. Returns how many it left out.
fn bounds_at(
    settings: &Settings,
    &[live, width]: &Keys,
    clock: Instant,
    faults: &mut Vec<String>,
) -> usize {
    let mut late = 0;
    // About 2, 30 and 60 of 100 keys score above zero.
    let drawn = [("few", -2.05), ("some", -0.52), ("most", 0.25)].map(|kind| drawn(live, kind));
    for kind in real(live).iter().chain(&drawn) {
        let before = faults.len();
        let mut us = [[f64::NAN; ROWS.len()]; ARMS.len()];
        for (at, rows) in ROWS.into_iter().enumerate() {
            if users(rows) > 1 && width > 131_072 {
                continue;
            }
            if clock.elapsed() > LIMIT {
                late += 1;
                continue;
            }
            let s = spec(rows, width);
            let d = scored(&s, live, &kind.rows);
            let seen = compared(&s, &d, settings, faults);
            us.iter_mut().zip(seen).for_each(|(us, seen)| us[at] = seen);
        }
        let [first, all] = shares(&kind.rows);
        println!(
            "{live} keys, {}: {first:.0} % above zero in the first row, {all:.0} in all",
            kind.name
        );
        for (knobs, us) in ARMS.into_iter().zip(&us) {
            line(&format!("  {knobs}"), us);
        }
        match &faults[before..] {
            [] => println!("  the same picks in every launch timed"),
            new => println!("  OTHER PICKS: {new:?}"),
        }
        println!("  after {:.0} s", clock.elapsed().as_secs_f64());
    }
    late
}

/// Made keys score as asked, or this times other rows.
pub fn scores_arrive() -> f32 {
    let live = 4155;
    let kind = drawn(live, ("some", -0.52));
    let s = spec(9, 8192);
    let d = scored(&s, live, &kind.rows);
    let mut worst = 0f32;
    for r in 0..s.rows {
        let seen = d.positions[r] as usize + 1;
        for k in 0..seen {
            let key = &d.keys[k * DIM..][..DIM];
            let head = |h: usize| {
                let q = &d.queries[(r * HEADS + h) * DIM..][..DIM];
                let dot: f32 = q.iter().zip(key).map(|(q, k)| q * fp8_value(*k)).sum();
                dot.max(0.0) * d.weights[r * HEADS + h]
            };
            let score: f32 = (0..HEADS).map(head).sum();
            worst = worst.max((score - kind.rows[r % kind.rows.len()][k]).abs());
        }
    }
    worst
}
