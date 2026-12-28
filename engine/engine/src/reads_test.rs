//! Rows read as asked pick what whole rows pick.

use crate::sample::{Ask, RowRead, Sampler, Sampling};
use crate::testing::{
    answer, collect_ids, host_settings, loopback_links, open_on, open_target, row, wrap_runner,
};
use crate::{Batch, Engine, Fair, Head, Hooks, Recipe, Request, Row};
use std::fmt::Debug;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use tessera_engine_hooks::{Pick, VerifyOut, top1_lp};
use tessera_graph::{Graph, PathSeg, Role};
use tessera_lower::{Plan, Slot, Wants};
use tessera_models::decoder::{Config, stepper};
use tessera_models::mistral5;
use tessera_models::shared::Swiglu;
use tessera_run::{Base, Best, CutRow, Error, RowCut, Run, SliceOut};
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

/// Most logits the test cut keeps.
const MOST: usize = 16;
/// Most logits in one of its answers.
const ROOM: usize = 48;
/// Of the weights that two ranks share.
const SEED: u64 = 19;

/// Rows cut, read whole, waited launches, and plans bound early.
type Counts = Arc<[AtomicUsize; 4]>;

/// How a rank of a test cuts rows.
#[derive(Clone, Copy, Debug, PartialEq)]
enum How {
    /// Reads every row whole.
    Off,
    Cut,
    /// Names each logit's neighbour.
    Wrong,
    /// Finds this row full of one logit.
    Flat(u32, f32),
    /// Fails to bind a plan behind a queued cut.
    Stuck,
}

/// A runner that cuts rows on the host.
struct CutRun {
    inner: Box<dyn Run>,
    counts: Counts,
    how: How,
    /// Steps that run at the next wait.
    queued: Option<Range<usize>>,
    /// Rows of the queued cut.
    started: Option<Vec<Option<Best>>>,
}

impl CutRun {
    fn wait(&mut self) -> Result<(), Error> {
        let queued = self.queued.take();
        queued.map_or(Ok(()), |s| self.inner.submit(s))
    }

    fn row(&self, slot: Slot, vocab: usize, row: u32) -> Result<Vec<f32>, Error> {
        let all = self.inner.read(slot)?;
        let at = row as usize * vocab;
        Ok(match self.how {
            How::Flat(flat, logit) if flat == row => vec![logit; vocab],
            _ => all.floats()?[at..at + vocab].to_vec(),
        })
    }
}

impl RowCut for CutRun {
    fn most(&self) -> usize {
        MOST
    }
    fn guided(&self) -> bool {
        true
    }
    fn behind(&self) -> bool {
        true
    }
    fn cut(
        &mut self,
        slot: Slot,
        vocab: usize,
        rows: &[CutRow],
    ) -> Result<Vec<Option<Best>>, Error> {
        self.counts[0].fetch_add(rows.len(), Relaxed);
        self.counts[2].fetch_add(usize::from(self.queued.is_some()), Relaxed);
        self.wait()?;
        let cut = |ask: &CutRow| {
            let row = self.row(slot, vocab, ask.row)?;
            let mut logits: Vec<_> = (0u32..).zip(row).collect();
            logits.retain(|c| c.1.is_finite());
            logits.sort_by(|a, b| b.1.total_cmp(&a.1));
            // As on a card, a row without any reads whole.
            let Some(best) = logits.first() else {
                return Ok(None);
            };
            let near = best.1 - ask.drop;
            let kept = logits.len().min(ask.keep as usize).checked_sub(1);
            let bar = kept.map_or(near, |n| logits[n].1.max(near));
            logits.retain(|c| c.1 >= bar);
            if self.how == How::Wrong {
                logits.iter_mut().for_each(|c| c.0 ^= 1);
            }
            Ok((logits.len() <= ROOM).then_some(Best { bar, logits }))
        };
        rows.iter().map(cut).collect()
    }
    fn start(&mut self, slot: Slot, vocab: usize, rows: &[CutRow]) -> Result<bool, Error> {
        self.started = Some(self.cut(slot, vocab, rows)?);
        Ok(true)
    }
    fn take(&mut self) -> Result<Vec<Option<Best>>, Error> {
        Ok(self.started.take().expect("a queued cut"))
    }
    fn read_rows(
        &mut self,
        slot: Slot,
        vocab: usize,
        rows: &[u32],
        to: &mut [&mut [f32]],
    ) -> Result<bool, Error> {
        self.counts[1].fetch_add(rows.len(), Relaxed);
        self.wait()?;
        for (&row, to) in rows.iter().zip(to) {
            to.copy_from_slice(&self.row(slot, vocab, row)?);
        }
        Ok(true)
    }
}

impl Run for CutRun {
    fn base(&self) -> &Base {
        self.inner.base()
    }
    fn base_mut(&mut self) -> &mut Base {
        self.inner.base_mut()
    }
    fn replan(&mut self, p: &Plan) -> Result<(), Error> {
        let early = self.started.is_some();
        self.counts[3].fetch_add(usize::from(early), Relaxed);
        self.inner.replan(p)?;
        match early && self.how == How::Stuck {
            true => Err(Error::Inconsistent),
            false => Ok(()),
        }
    }
    fn submit(&mut self, s: Range<usize>) -> Result<(), Error> {
        self.wait()?;
        self.inner.submit(s)
    }
    fn queue(&mut self, s: Range<usize>) -> Result<(), Error> {
        self.wait()?;
        self.queued = Some(s);
        Ok(())
    }
    fn check_sums(&mut self) -> Result<(), Error> {
        assert!(self.queued.is_none(), "checked before the wait");
        self.inner.check_sums()
    }
    fn repeat(&mut self, s: usize, n: usize) -> Result<f64, Error> {
        self.inner.repeat(s, n)
    }
    fn device(&self) -> String {
        self.inner.device()
    }
    fn platform(&self) -> tessera_gpukit::Platform {
        self.inner.platform()
    }
    fn precision(&self) -> tessera_lower::Precision {
        self.inner.precision()
    }
    fn agree_range(&mut self, v: u64) -> Result<(u64, u64), Error> {
        self.inner.agree_range(v)
    }
    fn stash_spans(&mut self, spans: &[(u32, usize, usize)]) -> Result<Option<u64>, Error> {
        self.inner.stash_spans(spans)
    }
    fn row_cut(&mut self) -> Option<&mut dyn RowCut> {
        let on = self.how != How::Off;
        on.then_some(self as &mut dyn RowCut)
    }
}

/// Gives `e` a runner that cuts rows as told.
fn cut(e: &mut Engine, how: How) -> Counts {
    let counts = Counts::default();
    let kept = counts.clone();
    let wrap = |inner| {
        Box::new(CutRun {
            inner,
            counts,
            how,
            queued: None,
            started: None,
        }) as Box<dyn Run>
    };
    wrap_runner(e, wrap);
    kept
}

/// A toy target, its rows cut as told.
fn open(how: How) -> (Engine, Counts) {
    let mut cfg = Config::toy(3, 64);
    cfg.stack.taps = vec![1];
    let g = stepper::<Norm, Swiglu>(&cfg);
    let mut e = open_target(&g, &weights(&g, &mut Noise(41)), 64, &host_settings());
    let counts = cut(&mut e, how);
    (e, counts)
}

fn sampling(seed: u64, top_k: usize) -> Sampling {
    Sampling {
        temperature: 1.3,
        top_k,
        top_p: 0.95,
        seed: Some(seed),
        ..Sampling::default()
    }
}

/// Without a top k, near the best logit alone.
fn near(seed: u64) -> Sampling {
    Sampling {
        min_p: 0.2,
        ..sampling(seed, 0)
    }
}

/// Plain answers, one with log-probs and one uncut.
fn answers(how: How) -> (Vec<String>, [usize; 3]) {
    let (mut e, counts) = open(how);
    let mut out = Vec::new();
    let asks = [
        (sampling(3, 4), None),
        (near(4), None),
        (sampling(5, 4), Some(2)),
        (sampling(6, 0), None),
    ];
    for (i, (sampling, logprobs)) in (6u32..).zip(asks) {
        let request = Request {
            tokens: vec![1, 2, i],
            max_tokens: 12,
            sampling,
            logprobs,
            ..Request::default()
        };
        let events = answer(&mut Batch::new(&mut e, Box::new(Fair)), request);
        assert_eq!(collect_ids(&events).len(), 12);
        out.push(format!("{events:?}"));
    }
    (out, [0, 1, 2].map(|c| counts[c].load(Relaxed)))
}

/// Batches answer alike with rows cut or read whole.
#[test]
fn cut_answers_alike() {
    let (want, none) = answers(How::Off);
    let (got, counts) = answers(How::Cut);
    assert_eq!((got, none), (want.clone(), [0; 3]));
    // Two answers of twelve cut. Two read whole.
    assert_eq!(counts, [24; 3]);
    // Control: cuts that name wrong ids answer differently.
    let (wrong, _) = answers(How::Wrong);
    let same = [0, 1, 2, 3].map(|i| wrong[i] == want[i]);
    assert_eq!(same, [false, false, true, true]);
}

fn prompt() -> Vec<Row> {
    let ids = [3u32, 9, 4, 7, 1, 5];
    (0u32..).zip(ids).map(|(i, id)| row(0, id, i)).collect()
}

/// Sampled anchors draw alike from the prompt's last row.
#[test]
fn cut_anchor_alike() {
    let rows = prompt();
    let anchors = |how| {
        let (mut e, counts) = open(how);
        let pick = |seed| {
            let mut s = Sampler::new(sampling(seed, 4));
            let (id, _) = e.prefill_pick(&rows, &mut s).unwrap();
            (id, s.cursor())
        };
        let ids: Vec<_> = (0..24).map(pick).collect();
        (ids, counts[0].load(Relaxed))
    };
    let (want, _) = anchors(How::Off);
    assert_eq!(anchors(How::Cut), (want.clone(), 24));
    assert_ne!(anchors(How::Wrong).0, want);
}

/// Launches in slices get their rows cut afterwards.
#[test]
fn slices_cut_later() {
    let (mut e, counts) = open(How::Cut);
    let row = CutRow {
        row: 0,
        keep: 4,
        drop: 0.0,
    };
    let vocab = e.agreed_vocab().unwrap();
    let wants = Wants::role(&e.graph, e.full, Role::Logits);
    for slices in [1, 3] {
        let run = |e: &mut Engine| {
            let (rows, head) = (prompt(), Head::Full(None));
            e.run_sliced(&rows, &[5], head, wants, (false, false), slices, None)
        };
        let ran = e.cutting((vec![row], vocab), run).unwrap();
        // The first launch cut its row, the paused one none.
        assert_eq!(counts[0].load(Relaxed), 1, "{slices} slices");
        assert_eq!(matches!(ran, SliceOut::Pending(_)), slices > 1);
    }
}

/// Verify rows read cut, whole or not at all.
#[test]
fn verify_reads_asked() {
    let rows = prompt();
    let all: Vec<u32> = (0..6).collect();
    let (mut whole, _) = open(How::Off);
    let (logits, vocab, _) = whole.logits_local(&rows, &all, false, false).unwrap();
    // The last row asks by nearness, not by count.
    let of = |r: usize, seed| {
        if r == 5 {
            near(seed)
        } else {
            sampling(seed, 4)
        }
    };
    let ask = |r| {
        let sampler = Sampler::new(of(r, 1));
        sampler.cuts(&Request::default(), &[], MOST).remove(0)
    };
    let (mut e, counts) = open(How::Cut);
    let picks = [
        Pick::Top,
        Pick::Cut(ask(1)),
        Pick::Host,
        Pick::Cut(Ask::WHOLE),
        Pick::Top,
        Pick::Cut(ask(5)),
    ];
    let (mut out, _) = e.step_verify_rows(&rows, &picks).unwrap();
    assert_eq!([0, 1, 2].map(|c| counts[c].load(Relaxed)), [2, 2, 1]);
    let VerifyOut::Mixed { ids, .. } = &out else {
        panic!("mixed rows");
    };
    let top = |r: usize| tessera_testkit::argmax(&logits[r * vocab..(r + 1) * vocab]) as u32;
    assert_eq!([ids[0], ids[4]], [top(0), top(4)]);
    assert!(out.take_reads(0, 1).is_none() && out.take_reads(4, 1).is_none());
    for r in [1, 2, 3, 5] {
        let mut row = logits[r * vocab..(r + 1) * vocab].to_vec();
        let (mut read, width) = out.take_reads(r, 1).unwrap();
        assert_eq!(width, vocab);
        assert_eq!(matches!(read[0], RowRead::Best(_)), r == 1 || r == 5);
        for seed in 0..16 {
            let [mut a, mut b] = [0; 2].map(|_| Sampler::new(of(r, seed)));
            let want = a.verify(&[], &mut row, vocab, &[], 0);
            assert_eq!(b.verify_kept(&[], &mut read, vocab), want, "row {r}");
        }
    }
    // A follower asks for nothing, and reads nothing.
    let none = e.logits_asked(&rows, &all, &[], (true, false)).unwrap();
    assert!(none.0.is_empty() && none.2.is_some());
    assert_eq!([0, 1].map(|c| counts[c].load(Relaxed)), [2, 2]);
    let asks = [ask(1), Ask::WHOLE];
    let (reads, ..) = e
        .logits_asked(&rows, &[5, 0], &asks, (false, false))
        .unwrap();
    assert!(matches!(reads[..], [RowRead::Best(_), RowRead::Full(_)]));
}

/// A small target that MTP drafts share, with its config.
fn drafting(draft_rows: Option<u64>) -> (Graph, mistral5::Config) {
    let mut cfg = mistral5::Config::mistral5_small();
    cfg.stack.taps = vec![mistral5::mtp_tap_layer(&cfg)];
    cfg.draft_rows = draft_rows;
    (mistral5::stepper::<mistral5::Moe>(&cfg), cfg)
}

/// All ranks' answers to `ask`, and rank 0's counts.
fn on_ranks<const N: usize, T: Debug + PartialEq + Send>(
    g: &Graph,
    (knob, hows): (&str, [How; N]),
    ask: impl Fn(&mut Engine) -> T + Sync,
) -> (T, [usize; 4]) {
    let mut recipe = Recipe::default();
    for knob in ["min_gather_elems=1", "whole_prefix=1", knob] {
        recipe.shape.parse(&format!("shard:{knob}")).unwrap();
    }
    let run = |links, how| {
        let at = (16, &recipe, &host_settings());
        let mut e = open_on(g.clone(), Some(links), at, (SEED, true));
        let counts = cut(&mut e, how);
        (ask(&mut e), counts.each_ref().map(|c| c.load(Relaxed)))
    };
    let [sums, control] = loopback_links::<N>();
    std::thread::scope(|s| {
        let run = &run;
        let start = |((sum, ctrl), how)| s.spawn(move || run([sum, ctrl], how));
        let links = sums.into_iter().zip(control).zip(hows);
        let ranks: Vec<_> = links.map(start).collect();
        let mut all = ranks.into_iter().map(|r| r.join().unwrap());
        let first = all.next().expect("rank 0");
        all.for_each(|other| assert_eq!(other.0, first.0));
        first
    })
}

/// Drafts of `hidden` on two ranks. Only the first cuts.
fn drafts(own: &str, how: How, hidden: &[Vec<f32>]) -> (Vec<String>, usize) {
    let (g, cfg) = drafting(None);
    let ask = |e: &mut Engine| {
        let pick = |rows: &Vec<f32>| {
            let n = rows.len() / cfg.stack.hidden as usize;
            [false, true].map(|lp| {
                let (ids, lps) = e.pick_hidden_ext(None, Some(rows), n, None, lp).unwrap();
                let lps = lps.map(|v| v.iter().map(|p| p.to_bits()).collect::<Vec<_>>());
                assert_eq!((ids.len(), lps.is_some()), (n, lp));
                format!("{ids:?} {lps:?}")
            })
        };
        hidden.iter().flat_map(pick).collect()
    };
    let (out, counts) = on_ranks(&g, (own, [how, How::Off]), ask);
    (out, counts[0])
}

/// Heads may bind the next check's plan while they run.
#[test]
fn early_plans_alike() {
    use How::{Cut, Flat, Off};
    let (g, cfg) = drafting(None);
    let wide = cfg.stack.hidden as usize;
    let (rows, mut noise) = (prompt(), Noise(43));
    let hidden: Vec<f32> = (0..2 * wide).map(|_| noise.draw()).collect();
    // Checks of these rows, two heads behind each.
    let rounds = |e: &mut Engine, expect: bool| {
        [3, 3, 2, 3, 6].map(|n| {
            let check = e.step_verify_rows(&rows[..n], &vec![Pick::Host; n]);
            let Ok((VerifyOut::Logits(all, _), _)) = check else {
                panic!("whole rows");
            };
            let heads = [2, 1].map(|m| {
                if expect {
                    e.expect_check(n);
                }
                let hidden = Some(&hidden[..m * wide]);
                e.pick_hidden_ext(None, hidden, m, None, false).unwrap().0
            });
            let bits: Vec<u32> = all.iter().map(|v| v.to_bits()).collect();
            (bits, heads)
        })
    };
    for hows in [
        [Cut, Cut],
        // One rank reads a row whole under the head's plan.
        [Cut, Flat(1, f32::NAN)],
        [Flat(0, 9.0), Cut],
        [Cut, Off],
    ] {
        let at = ("own_drafts=1", hows);
        let (want, late) = on_ranks(&g, at, |e| rounds(e, false));
        let (got, early) = on_ranks(&g, at, |e| rounds(e, true));
        assert!(got == want, "{hows:?}");
        assert_eq!([late[3], early[3]], [0, 10], "{hows:?}");
        // Ranks that vote on each plan switch alike.
        let (got, voted) = on_ranks(&g, at, |e| {
            e.runner.base_mut().votes_replans = true;
            rounds(e, true)
        });
        assert!(got == want && voted[3] == 0, "{hows:?}");
    }
}

/// A rank whose early switch fails keeps the head's plan.
#[test]
fn failed_switch_returns() {
    let (g, cfg) = drafting(None);
    let (rows, hidden) = (prompt(), vec![0.5; cfg.stack.hidden as usize]);
    let check = |e: &mut Engine| {
        let check = e.step_verify_rows(&rows[..3], &vec![Pick::Host; 3]);
        let Ok((VerifyOut::Logits(all, _), _)) = check else {
            panic!("whole rows");
        };
        all.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    };
    let ask = |e: &mut Engine| {
        let want = check(e);
        e.expect_check(3);
        let head = e.pick_hidden_ext(None, Some(&hidden), 1, None, false);
        assert!(head.is_err(), "the vote fails every rank");
        // Plans differ here. The next launch binds its own.
        assert_eq!(e.runner.plan().kept.is_empty(), e.device.rank == 1);
        assert_eq!(check(e), want);
        want
    };
    on_ranks(&g, ("own_drafts=1", [How::Cut, How::Stuck]), ask);
}

/// Drafts come from the head's copy, whole or shorter.
#[test]
fn copied_heads_draft() {
    let odd: Arc<[u32]> = (0..32).map(|i| 2 * i + 1).collect();
    for ids in [None, Some(odd)] {
        let all: Arc<[u32]> = (0..64).collect();
        let (g, cfg) = drafting(Some(ids.as_ref().unwrap_or(&all).len() as u64));
        let (wide, vocab) = (cfg.stack.hidden as usize, cfg.stack.vocab as usize);
        let path = |w: &tessera_graph::Weight| PathSeg::dotted(&w.path) == "draft_head";
        let at = g.weights.iter().position(path).unwrap();
        let head = weights(&g, &mut Noise(SEED)).swap_remove(at);
        let head = head.into_f32().unwrap();
        let mut noise = Noise(43);
        let hidden: Vec<f32> = (0..3 * wide).map(|_| noise.draw()).collect();
        let best = |row: &[f32]| {
            let score = |r: &[f32]| r.iter().zip(row).map(|(a, b)| a * b).sum::<f32>();
            let named = ids.as_ref().unwrap_or(&all).iter().copied();
            let mut all: Vec<_> = head.chunks(wide).map(score).zip(named).collect();
            all.sort_by(|a, b| b.0.total_cmp(&a.0));
            (
                all[0].1,
                top1_lp(Some(all[0].0), all[..16].iter().map(|s| s.0)),
            )
        };
        let (want, near): (Vec<u32>, Vec<f32>) = hidden.chunks(wide).map(best).unzip();
        let ask = |e: &mut Engine| {
            let pick = |e: &mut Engine, rows, lp| {
                let got = e.pick_hidden_ext(None, Some(&hidden), 3, rows, lp);
                got.unwrap()
            };
            let rows = ids.as_ref().map(|ids| ids.len());
            if let Some(ids) = &ids {
                let whole = pick(e, None, true);
                e.set_draft_ids(ids.clone()).unwrap();
                // An answer that needs every row gets them.
                assert_eq!(pick(e, Some(vocab), true), whole);
            }
            assert_eq!(pick(e, rows, false), (want.clone(), None));
            pick(e, rows, true)
        };
        let (got, lps) = on_ranks(&g, ("own_drafts=1", [How::Cut, How::Off]), ask).0;
        let close = |(a, b): (&f32, &f32)| (a - b).abs() < 1e-4;
        assert!(got == want && lps.unwrap().iter().zip(&near).all(close));
    }
}

/// Ranks must hold their own columns, and agree on ids.
#[test]
fn draft_ids_refused() {
    let (g, _) = drafting(Some(32));
    let set = |e: &mut Engine, ids: Vec<u32>| e.set_draft_ids(ids.into()).is_ok();
    let odd = || (0..32).map(|i| 2 * i + 1).collect::<Vec<_>>();
    let both = [How::Cut; 2];
    assert!(!on_ranks(&g, ("own_drafts=0", both), |e| set(e, odd())).0);
    let asks = |e: &mut Engine| {
        let mut other = odd();
        other[0] = e.device.rank;
        [set(e, other), set(e, vec![1; 31]), set(e, odd())]
    };
    let got = on_ranks(&g, ("own_drafts=1", both), asks).0;
    assert_eq!(got, [false, false, true]);
}

/// Ranks draft alike from their own logits or from all.
#[test]
fn own_drafts_alike() {
    let mut noise = Noise(43);
    let mut rows = |n: usize| (0..n * 128).map(|_| noise.draw()).collect::<Vec<f32>>();
    let hidden = [1, 1, 3, 4].map(&mut rows);
    let (want, none) = drafts("own_drafts=0", How::Cut, &hidden);
    // Nine rows, picked with and without log-probs.
    let own = |how| drafts("own_drafts=1", how, &hidden);
    assert_eq!((own(How::Cut), none), ((want.clone(), 18), 0));
    // Control: cuts that name wrong ids draft otherwise.
    assert_ne!(own(How::Wrong).0, want);
}

/// Four ranks read a row whole that one cannot cut.
#[test]
fn uncut_rows_whole() {
    use How::{Cut, Flat, Off};
    let mut cfg = mistral5::Config::mistral5_small();
    cfg.stack.vocab = 256;
    cfg.stack.taps = vec![mistral5::mtp_tap_layer(&cfg)];
    let (g, rows) = (mistral5::stepper::<mistral5::Moe>(&cfg), prompt());
    // Greedy, by count, and by nearness.
    let of = |r: usize, seed| match r % 3 {
        0 => Sampling::default(),
        1 => sampling(seed, 4),
        _ => near(seed),
    };
    let pick = |r| {
        let mut asks = Sampler::new(of(r, 1)).cuts(&Request::default(), &[], MOST);
        match r % 3 {
            0 => Pick::Top,
            _ => Pick::Cut(asks.remove(0)),
        }
    };
    let picks: Vec<Pick> = (0..6).map(pick).collect();
    let all = |e: &mut Engine| match e.step_verify_rows(&rows, &vec![Pick::Host; 6]) {
        Ok((VerifyOut::Logits(all, _), _)) => all,
        _ => panic!("whole rows"),
    };
    let (whole, _) = on_ranks(&g, ("own_checks=0", [Cut; 4]), all);
    let every: &[usize] = &[0, 1, 2, 3, 4, 5];
    let (low, tied) = (Flat(5, f32::NEG_INFINITY), Flat(3, 9.0));
    for (hows, left) in [
        ([Cut; 4], &[][..]),
        // Without a finite logit, or with too many ties.
        ([Cut, Cut, Flat(1, f32::NAN), Cut], &[1]),
        ([low, Cut, Cut, tied], &[3, 5]),
        // One rank or no rank cuts.
        ([Cut, Off, Cut, Cut], every),
        ([Off; 4], every),
    ] {
        let mut want = whole.clone();
        for (rank, how) in hows.iter().enumerate() {
            if let Flat(row, logit) = *how {
                want[256 * row as usize + 64 * rank..][..64].fill(logit);
            }
        }
        let drawn = |(r, row): (usize, &mut [f32])| {
            let draw = |seed| Sampler::new(of(r, seed)).verify(&[], row, 256, &[], 0);
            (left.contains(&r), (0..16).map(draw).collect::<Vec<_>>())
        };
        let want: Vec<_> = want.chunks_mut(256).enumerate().map(drawn).collect();
        let ask = |e: &mut Engine| {
            let (mut out, _) = e.step_verify_rows(&rows, &picks).unwrap();
            let read = |r: usize| {
                let (mut row, _) = out.take_reads(r, 1).unwrap();
                let draw = |seed| Sampler::new(of(r, seed)).verify_kept(&[], &mut row, 256);
                let drawn: Vec<_> = (0..16).map(draw).collect();
                (matches!(row[0], RowRead::Full(_)), drawn)
            };
            (0..6).map(read).collect::<Vec<_>>()
        };
        assert_eq!(on_ranks(&g, ("own_checks=1", hows), ask).0, want);
    }
}
