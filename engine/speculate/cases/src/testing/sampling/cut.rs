//! Draws from cut rows equal draws from whole ones.

use std::ops::RangeInclusive;
use tessera_engine_hooks::sample::plan::WalkPlan;
use tessera_engine_hooks::sample::{Ask, AskFrom, RowRead, RowReads, Sampler, Sampling};
use tessera_engine_hooks::{Allowed, Edit, Request, ThinkLimit, ThinkPhase, TokenSeq};
use tessera_run::{Best, CutRow, join_bars, join_cuts, pack_bars, pack_cuts};

/// A served vocabulary.
const VOCAB: usize = 262_144;
/// Lanes, block and room of the device kernel.
const LANES: usize = 512;
const BLOCK: usize = 128;
const ROOM: usize = 4096;

/// The kernel's key: `total_cmp` order, not finite lowest.
fn key(v: f32) -> i32 {
    let u = v.to_bits() as i32;
    match v.is_finite() {
        true => u ^ (((u >> 31) as u32) >> 1) as i32,
        false => i32::MIN,
    }
}

/// The lane that reads logit `i` of `vocab`.
fn lane(i: usize, vocab: usize) -> usize {
    let whole = vocab / BLOCK * BLOCK;
    match i < whole {
        true => i / BLOCK % (LANES / 16) * 16 + i % 16,
        false => i - whole,
    }
}

/// The logit of a finite key.
fn logit(key: i32) -> f32 {
    f32::from_bits(key as u32 ^ (((key >> 31) as u32) >> 1))
}

/// The kernel's steps on the host.
pub(in super::super) fn device_cut(row: &[f32], ask: CutRow) -> Option<Best> {
    let mut tops = [i32::MIN; LANES];
    for (i, &v) in row.iter().enumerate() {
        let top = &mut tops[lane(i, row.len())];
        *top = (*top).max(key(v));
    }
    tops.sort_unstable_by(|a, b| b.cmp(a));
    let kept = match ask.keep as usize {
        0 => i32::MIN,
        n => tops[n - 1],
    };
    let under = key(logit(tops[0]) - ask.drop);
    let bar = kept.max(under);
    let ids = (0u32..).zip(row.iter().copied());
    let logits: Vec<(u32, f32)> = ids.filter(|c| key(c.1) >= bar).collect();
    let bar = (bar > i32::MIN).then(|| logit(bar))?;
    (logits.len() <= ROOM).then_some(Best { bar, logits })
}

fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// A model card's sampling.
fn card(seed: u64) -> Sampling {
    Sampling {
        temperature: 1.0,
        top_p: 0.95,
        top_k: 20,
        seed: Some(seed),
        ..Sampling::default()
    }
}

/// A model card without a top k.
fn nano(seed: u64) -> Sampling {
    Sampling {
        temperature: 1.0,
        min_p: 0.005,
        seed: Some(seed),
        ..Sampling::default()
    }
}

/// How a test row is filled.
#[derive(Clone, Copy, Debug)]
enum Fill {
    /// Bell-shaped, as a model's rows.
    Bell,
    /// Few distinct values, so the top k ends in ties.
    Coarse,
    /// The best ids sit side by side.
    Packed,
    /// NaN, infinities and both zeros among the best.
    Odd,
    /// Neighbouring floats at the bar.
    Close,
    /// All equal.
    Flat,
    /// Fewer finite logits than any top k.
    Bare,
    /// Zeros of both signs on top.
    Zeros,
}

const FILLS: [Fill; 8] = [
    Fill::Bell,
    Fill::Odd,
    Fill::Coarse,
    Fill::Packed,
    Fill::Close,
    Fill::Flat,
    Fill::Bare,
    Fill::Zeros,
];

/// Served rows are wide, so few fill them.
fn fills(vocab: usize) -> &'static [Fill] {
    match vocab {
        VOCAB => &FILLS[..2],
        _ => &FILLS,
    }
}

fn row(fill: Fill, vocab: usize, seed: u64) -> Vec<f32> {
    let at = |i: usize| mix(seed ^ (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let unit = |i: usize| (at(i) >> 40) as f32 / (1u64 << 24) as f32;
    let bell = |i: usize| (0..4).map(|j| unit(i * 4 + j)).sum::<f32>() * 6.0 - 9.0;
    let rare = vocab as u64 / 60;
    let start = at(vocab) as usize % (vocab - 90);
    let one = |i: usize| match fill {
        Fill::Bell => bell(i),
        Fill::Coarse => (bell(i) * 2.0).round() / 2.0 + 0.25,
        Fill::Packed if (start..start + 90).contains(&i) => 14.0 + unit(i),
        Fill::Packed => bell(i),
        Fill::Odd => match at(i) % rare {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => -f32::NAN,
            _ => bell(i) - 14.0,
        },
        Fill::Close if at(i).is_multiple_of(rare) => {
            f32::from_bits(9.0f32.to_bits() + (at(i) >> 20) as u32 % 3)
        }
        Fill::Close => bell(i) - 10.0,
        Fill::Flat => 1.5,
        Fill::Bare if i % (vocab / 7) == 3 => bell(i),
        Fill::Bare => f32::NEG_INFINITY,
        Fill::Zeros => match at(i) % rare {
            0 => 0.0,
            1 => -0.0,
            _ => bell(i) - 20.0,
        },
    };
    (0..vocab).map(one).collect()
}

/// One way to draw.
struct Case {
    name: &'static str,
    sampling: Sampling,
    think: Option<ThinkLimit>,
    /// Ids already in the answer.
    seen: &'static [u32],
}

/// Ids 5 and 6 bound a block of `budget` tokens.
fn limit(budget: u32, inside: bool) -> Option<ThinkLimit> {
    Some(ThinkLimit {
        open: TokenSeq::one(5),
        close: TokenSeq::one(6),
        budget,
        inside,
    })
}

fn cases(seed: u64) -> Vec<Case> {
    let base = card(seed);
    let case = |name, sampling| Case {
        name,
        sampling,
        think: None,
        seen: &[],
    };
    // Seeded, as an unseeded sampler starts anywhere.
    let greedy = Sampling {
        seed: Some(seed),
        ..Sampling::default()
    };
    let warm_think = Sampling {
        think_temperature: Some(1.7),
        ..base
    };
    vec![
        case("card", base),
        case(
            "min_p",
            Sampling {
                temperature: 0.7,
                top_p: 0.9,
                min_p: 0.05,
                top_k: 40,
                ..base
            },
        ),
        case("one", Sampling { top_k: 1, ..base }),
        case("nano", nano(seed)),
        case(
            "nano nucleus",
            Sampling {
                top_p: 0.9,
                ..nano(seed)
            },
        ),
        case(
            "wide top k",
            Sampling {
                top_k: 200,
                temperature: 1.6,
                ..nano(seed)
            },
        ),
        case(
            "most",
            Sampling {
                top_k: 128,
                top_p: 1.0,
                temperature: 3.0,
                ..base
            },
        ),
        case(
            "cold",
            Sampling {
                temperature: 1e-3,
                ..base
            },
        ),
        Case {
            think: limit(1000, true),
            ..case("open think", warm_think)
        },
        // Out of budget: the block must close.
        Case {
            think: limit(2, true),
            seen: &[9, 9],
            ..case("closing", warm_think)
        },
        // Closed over budget: no new block, then no stop.
        Case {
            think: limit(2, true),
            seen: &[9, 9, 6],
            ..case("closed", base)
        },
        Case {
            think: limit(2, true),
            seen: &[9, 9, 6, 9],
            ..case("greedy closed", greedy)
        },
        Case {
            think: limit(1000, true),
            ..case("greedy think", greedy)
        },
    ]
}

impl Case {
    fn request(&self) -> Request {
        Request {
            sampling: self.sampling,
            think: self.think,
            think_phase: self.think.map(|l| ThinkPhase {
                open: l.open,
                close: l.close,
                inside: l.inside,
            }),
            stop: vec![3, 4],
            ..Request::default()
        }
    }

    fn sampler(&self, residual: bool) -> Sampler {
        let mut s = Sampler::of(&self.request()).with_residual(residual);
        s.saw(self.seen);
        s
    }
}

/// Verify outcomes, and rows read cut or whole.
#[derive(Default)]
struct Tally {
    runs: usize,
    cut: usize,
    whole: usize,
    held: usize,
}

/// Reads `row` as an engine does for `ask`.
fn read_as(ask: &AskFrom<'_>, row: &[f32]) -> RowRead {
    let best = ask.cut(0).map(|cut| device_cut(row, cut));
    match best.flatten().filter(|b| ask.fits(b, row.len())) {
        Some(best) => RowRead::Best(best),
        None => RowRead::Full(row.to_vec().into()),
    }
}

/// Reads `row` as four ranks that each hold a quarter.
fn read_parts(ask: &AskFrom<'_>, row: &[f32]) -> RowRead {
    let cut: Vec<CutRow> = ask.part_cut(0, 128).into_iter().collect();
    let width = row.len().div_ceil(4);
    let own = |part: &[f32]| -> Vec<_> { cut.iter().map(|c| device_cut(part, *c)).collect() };
    let cuts: Vec<_> = row.chunks(width).map(own).collect();
    let bars: Vec<_> = cuts.iter().map(|c| pack_bars(c)).collect();
    let bars = join_bars(&bars, cut.len()).expect("every rank's bars");
    let own = (0u32..).step_by(width).zip(&cuts);
    let parts = own.map(|(first, cuts)| pack_cuts(cuts, &bars, first));
    let best = join_cuts(&parts.collect::<Vec<_>>(), &bars).expect("every rank's logits");
    match best.into_iter().flatten().next() {
        Some(best) if ask.fits(&best, row.len()) => RowRead::Best(best),
        _ => RowRead::Full(row.to_vec().into()),
    }
}

/// Compares one verify of `logits` read whole and cut.
fn compare(case: &Case, residual: bool, (logits, vocab): (&[f32], usize), tally: &mut Tally) {
    let request = case.request();
    let rows = logits.len() / vocab;
    // Drafts the target itself takes, then a wrong one.
    let mut taken = Vec::new();
    let mut ahead = case.sampler(false);
    for r in 0..rows - 1 {
        let mut row = logits[r * vocab..(r + 1) * vocab].to_vec();
        let id = ahead.draw_row(&mut row, None, &[]);
        ahead.saw(&[id]);
        taken.push(id);
    }
    let mut wrong = taken.clone();
    if let Some(last) = wrong.last_mut() {
        *last = (*last + 1) % vocab as u32;
    }
    for drafts in [taken, wrong] {
        let (mut whole, mut cut) = (case.sampler(residual), case.sampler(residual));
        let asks = cut.cuts(&request, &drafts, 128);
        let asked = asks.iter().zip(logits.chunks(vocab));
        let mut reads: Vec<RowRead> = asked.map(|(a, row)| read_as(a, row)).collect();
        let short = reads.iter().filter(|r| matches!(r, RowRead::Best(_)));
        let short = short.count();
        (tally.cut, tally.whole) = (tally.cut + short, tally.whole + reads.len() - short);
        let want = whole.verify(&drafts, &mut logits.to_vec(), vocab, &[], 0);
        let got = cut.verify_kept(&drafts, &mut reads, vocab);
        assert_eq!(got, want, "{} residual {residual}", case.name);
        assert_eq!(cut.cursor(), whole.cursor(), "{}", case.name);
        (tally.runs, tally.held) = (tally.runs + 1, tally.held + got.0);
    }
}

/// Cut rows draw what whole rows draw, for every setting.
pub fn cut_verifies_alike() {
    let mut most = Tally::default();
    for (vocab, seeds) in [(VOCAB, 1..=1u64), (2_345, 2..=7)] {
        for seed in seeds {
            for &fill in fills(vocab) {
                let rows = (0..3u64).flat_map(|r| row(fill, vocab, seed * 97 + r));
                let logits: Vec<f32> = rows.collect();
                for case in cases(seed) {
                    for span in [1, 3] {
                        if vocab == VOCAB && span == 1 {
                            continue;
                        }
                        let at = (&logits[..span * vocab], vocab);
                        compare(&case, seed % 2 == 0, at, &mut most);
                    }
                }
            }
        }
    }
    eprintln!(
        "cut: {} verifies equal, {} rows cut, {} whole, {} drafts held",
        most.runs, most.cut, most.whole, most.held
    );
    assert!(most.cut > most.runs / 2 && most.whole > 100 && most.held > 100);
    cut_keeps_best();
    short_cuts_differ();
    uncut_settings();
}

/// Lone picks draw alike from a cut, or read whole.
pub fn cut_picks_alike() {
    picks_alike((2_345, 2..=9), read_as);
}

/// The same from the joined cuts of a row's quarters.
pub fn cut_parts_alike() {
    // A quarter must fill the kernel's lanes.
    picks_alike((12_345, 2..=4), read_parts);
}

fn picks_alike(
    small: (usize, RangeInclusive<u64>),
    read: impl Fn(&AskFrom<'_>, &[f32]) -> RowRead,
) {
    let mut tally = Tally::default();
    let mut read = |ask: &AskFrom<'_>, row: &[f32]| {
        let read = read(ask, row);
        match read {
            RowRead::Best(_) => tally.cut += 1,
            RowRead::Full(_) => tally.whole += 1,
        }
        RowReads::Each(vec![read])
    };
    for (vocab, seeds) in [(VOCAB, 1..=1), small] {
        for (seed, &fill) in seeds.flat_map(|s| fills(vocab).iter().map(move |f| (s, f))) {
            let row = row(fill, vocab, seed * 83);
            let sets = sets(vocab, seed, &row);
            for (c, case) in cases(seed).iter().enumerate() {
                let at = format!("{} {fill:?} {vocab}", case.name);
                for set in sets.iter().skip(c % 4).step_by(4) {
                    let s = case.sampler(false);
                    let ask = s.next_ask(Some(set), 128);
                    let want = s.weights(&mut row.clone(), Some(set), &[]);
                    let rules = (Some(set), &[][..]);
                    let got = read(&ask, &row).weigh((0, vocab), &s, rules, (0.0, None)).0;
                    for unit in [0.0, 0.31, 0.77, 0.999_999] {
                        assert_eq!(got.drawn(7, unit), want.drawn(7, unit), "{at} {set:?}");
                    }
                }
            }
        }
    }
    eprintln!("lone: {} rows cut, {} whole", tally.cut, tally.whole);
    assert!(tally.cut > tally.whole / 2 && tally.whole > 100);
}

/// Allowed sets of a grammar, narrow to wide.
fn sets(vocab: usize, seed: u64, row: &[f32]) -> Vec<Allowed> {
    let words = vocab.div_ceil(32);
    let word = |every: u64| {
        move |w: usize| {
            (0..32).fold(0u32, |bits, b| {
                let on = mix(seed ^ (w * 32 + b) as u64).is_multiple_of(every);
                bits | u32::from(on) << b
            })
        }
    };
    let bits = |every| Allowed::Bits((0..words).map(word(every)).collect());
    let mut ids: Vec<u32> = (0..vocab as u32).collect();
    ids.sort_by(|a, b| row[*b as usize].total_cmp(&row[*a as usize]));
    vec![
        Allowed::Any,
        Allowed::One(9),
        Allowed::Except(vec![ids[0], ids[2], 7]),
        // Some of the best, twice, and all past the cut.
        Allowed::Few(vec![ids[1], ids[3], ids[1]]),
        Allowed::Few(vec![ids[1], ids[3], ids[4]]),
        Allowed::Few(vec![ids[vocab / 2], ids[vocab / 2 + 1]]),
        bits(2),
        bits(40),
        bits(997),
        // A mask that ends early allows every id past it.
        Allowed::Bits(vec![u32::MAX; words / 2]),
        Allowed::Bits(vec![0; words]),
    ]
}

/// One plan verified against rows read whole and cut.
fn compare_plan(
    case: &Case,
    (plan, fixed): (&WalkPlan, usize),
    left: usize,
    (logits, vocab): (&[f32], usize),
    lps: Option<usize>,
    tally: &mut Tally,
) {
    let hold = (&[3u32, 4][..], left);
    let (mut whole, mut cut) = (case.sampler(false), case.sampler(false));
    let asks = cut.asks(plan, fixed, hold, (vocab, 128), lps.is_some());
    let picked = logits.chunks(vocab).take(asks.len());
    let asked = asks.iter().zip(picked);
    let mut reads: Vec<RowRead> = asked.map(|(a, row)| read_as(a, row)).collect();
    let short = reads.iter().filter(|r| matches!(r, RowRead::Best(_)));
    let short = short.count();
    (tally.cut, tally.whole) = (tally.cut + short, tally.whole + reads.len() - short);
    let mut all = logits[..reads.len() * vocab].to_vec();
    let want = whole.verify_plan_lps(plan, fixed, hold, &mut all, vocab, lps);
    let got = cut.verify_plan_kept(plan, fixed, hold, &mut reads, vocab, lps);
    let at = format!("{} left {left} {:?}", case.name, plan.forced);
    assert_eq!((got.0, got.1), (want.0, want.1), "{at}");
    assert_eq!(format!("{:?}", got.2), format!("{:?}", want.2), "{at}");
    assert_eq!(cut.cursor(), whole.cursor(), "{at}");
    (tally.runs, tally.held) = (tally.runs + 1, tally.held + got.0);
}

/// Grammar rows draw alike from a cut, or read whole.
pub fn cut_plans_alike() {
    let (mut most, mut masked) = (Tally::default(), Tally::default());
    for (vocab, seeds) in [(VOCAB, 1..=1u64), (2_345, 2..=5)] {
        for (seed, &fill) in seeds.flat_map(|s| fills(vocab).iter().map(move |f| (s, f))) {
            let rows = (0..3u64).flat_map(|r| row(fill, vocab, seed * 89 + r));
            let logits: Vec<f32> = rows.collect();
            let sets = sets(vocab, seed, &logits[..vocab]);
            for (c, case) in cases(seed).iter().enumerate() {
                for (i, set) in sets.iter().enumerate() {
                    if vocab == VOCAB && (c + i) % 7 != 0 {
                        continue;
                    }
                    let at = (&logits[..], vocab);
                    let next = &sets[(i + c) % sets.len()];
                    let rule = |a: &Allowed| (a.clone(), Vec::new());
                    // The draft the first row takes, then a forced id.
                    let mut first = logits[..vocab].to_vec();
                    let lone = WalkPlan::empty(rule(set));
                    let hold = (&[3u32, 4][..], 0);
                    let mut taker = case.sampler(false);
                    let id = taker
                        .verify_plan_lps(&lone, 0, hold, &mut first, vocab, None)
                        .1;
                    let walk = WalkPlan {
                        tokens: vec![id, 8, 11],
                        forced: vec![false, true, false],
                        rules: vec![rule(set), rule(&Allowed::Any), rule(next), rule(set)],
                    };
                    let queue = WalkPlan::fixed(vec![8, 9], rule(set));
                    let tally = match set {
                        Allowed::Bits(_) | Allowed::Few(_) => &mut masked,
                        _ => &mut most,
                    };
                    compare_plan(case, (&walk, 0), i % 3, at, None, tally);
                    compare_plan(case, (&queue, 2), 1, at, None, tally);
                    if i == c {
                        compare_plan(case, (&walk, 0), 0, at, Some(2), tally);
                    }
                }
            }
        }
    }
    for (name, t) in [("open", &most), ("masked", &masked)] {
        eprintln!(
            "{name}: {} verifies equal, {} rows cut, {} whole, {} drafts held",
            t.runs, t.cut, t.whole, t.held
        );
        assert!(t.cut > 300 && t.whole > 100 && t.held > 100, "{name}");
    }
    misfit_cuts_differ();
    edits_read_whole();
}

/// Control: cuts that do not fit draw something else.
fn misfit_cuts_differ() {
    let row = row(Fill::Bell, 12_345, 5);
    let differ = (0..64u64).filter(|&seed| {
        let mask =
            (0..386).map(|w| (mix(w ^ (seed << 20)) as u32) & (mix((w + 1) ^ (seed << 20)) as u32));
        let sampling = Sampling {
            temperature: 8.0,
            top_p: 1.0,
            top_k: 60,
            ..card(seed)
        };
        let plan = WalkPlan::empty((Allowed::Bits(mask.collect()), Vec::new()));
        let (mut whole, mut cut) = (Sampler::new(sampling), Sampler::new(sampling));
        let hold = (&[][..], 0);
        let ask = &cut.asks(&plan, 0, hold, (row.len(), 128), false)[0];
        let best = device_cut(&row, ask.cut(0).expect("a cut")).expect("a bell row cuts");
        assert!(!ask.fits(&best, row.len()), "too few allowed logits fit");
        let mut read = [RowRead::Best(best)];
        let got = cut.verify_plan_kept(&plan, 0, hold, &mut read, row.len(), None);
        got.1
            != whole
                .verify_plan_lps(&plan, 0, hold, &mut row.clone(), row.len(), None)
                .1
    });
    let differ = differ.count();
    assert!(differ > 16, "misfit cuts changed {differ} of 64 draws");
}

/// Edits move logits, so their rows ask for all.
fn edits_read_whole() {
    let edit = Edit {
        id: 3,
        add: -2.0,
        rep: 1.0,
    };
    let mut plan = WalkPlan::unguided(vec![7]);
    plan.rules[1].1.push(edit);
    let asks = Sampler::new(card(1)).asks(&plan, 0, (&[], 0), (2_345, 128), false);
    assert_eq!(
        asks.iter().map(Ask::whole).collect::<Vec<_>>(),
        [false, true]
    );
}

/// The kernel's steps keep every one of the `keep` best.
fn cut_keeps_best() {
    for fill in FILLS {
        for (vocab, keep) in [(VOCAB, 20), (VOCAB, 128), (12_345, 20), (700, 5)] {
            let row = row(fill, vocab, 41);
            let ask = CutRow {
                row: 0,
                keep: keep as u32,
                drop: f32::INFINITY,
            };
            let Some(got) = device_cut(&row, ask) else {
                continue;
            };
            let mut all: Vec<f32> = row.into_iter().filter(|v| v.is_finite()).collect();
            all.sort_by(|a, b| b.total_cmp(a));
            assert!(got.bar.total_cmp(&all[keep - 1]).is_le(), "{fill:?}");
            assert!(got.logits.len() >= keep, "{fill:?}");
        }
    }
}

/// Control: a cut with a raised bar changes some draws.
fn short_cuts_differ() {
    let row = row(Fill::Bell, 12_345, 5);
    for (name, wide) in [("top k", card(0)), ("min-p", nano(0))] {
        let differ = (0..64u64).filter(|&seed| {
            let sampling = Sampling {
                top_p: 1.0,
                seed: Some(seed),
                ..wide
            };
            let (mut whole, mut cut) = (Sampler::new(sampling), Sampler::new(sampling));
            let want = whole.verify(&[], &mut row.clone(), row.len(), &[], 0);
            let ask = &cut.cuts(&Request::default(), &[], 128)[0];
            let mut best = device_cut(&row, ask.cut(0).expect("a cut")).expect("it cuts");
            assert!(ask.fits(&best, row.len()), "{name}");
            best.logits.sort_by(|a, b| b.1.total_cmp(&a.1));
            best.logits.truncate(3);
            best.bar = best.logits[2].1;
            assert!(!ask.fits(&best, row.len()), "three logits fit {name}");
            cut.verify_kept(&[], &mut [RowRead::Best(best)], row.len()) != want
        });
        let differ = differ.count();
        assert!(
            differ > 4,
            "a short cut changed {differ} of 64 {name} draws"
        );
    }
}

/// Settings that need every logit ask for no cut.
fn uncut_settings() {
    let asks = |sampling: Sampling, logprobs: Option<usize>| {
        let request = Request {
            sampling,
            logprobs,
            ..Request::default()
        };
        Sampler::of(&request).cuts(&request, &[7], 128)
    };
    let base = card(1);
    let cuts = |sampling| {
        let rows = asks(sampling, None);
        assert_eq!(rows.len(), 2);
        rows[1].cut(7).expect("a cut")
    };
    assert_eq!((cuts(base).row, cuts(base).keep), (7, 20));
    // Min-p of 0.005 reaches 5.3 below the best.
    let far = cuts(nano(1));
    assert!(far.keep == 0 && (5.298..5.33).contains(&far.drop));
    assert_eq!(asks(base, Some(0)), [Ask::WHOLE, Ask::WHOLE]);
    for (temperature, top_k) in [(1.0, 0), (1.0, 129), (f32::INFINITY, 20), (f32::NAN, 20)] {
        let odd = Sampling {
            temperature,
            top_k,
            ..base
        };
        assert!(
            asks(odd, None).iter().all(Ask::whole),
            "{temperature} {top_k}"
        );
    }
}
