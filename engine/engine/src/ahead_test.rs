use crate::ranks_test::{fwd_run, token_table};
use crate::testing::{
    float_weights, host_settings, loopback_links, open_on, open_ranked_target, open_target, row,
    two_place,
};
use crate::{Engine, Head, Hooks, PleStore, Row};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use tessera_engine_comm::{Error, Sockets, Transport};
use tessera_graph::Graph;
use tessera_lower::{Knobs, Recipe};
use tessera_models::decoder::{Config, stepper};
use tessera_models::mistral5::{self, Moe};
use tessera_models::shared::Swiglu;
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

const CONTEXT: usize = 320;

fn graph(layers: u64) -> Graph {
    let mut toy = Config::toy(3, CONTEXT as u64);
    toy.stack.layers = layers;
    stepper::<Norm, Swiglu>(&toy)
}

fn set_parts(engine: &mut Engine, parts: u32) {
    let mut set = Knobs::default();
    set.parse(&format!("batch:ahead={parts}")).unwrap();
    engine.set_knobs(&set);
}

fn open(parts: u32, layers: u64) -> Engine {
    let g = graph(layers);
    let held = weights(&g, &mut Noise(41));
    let mut engine = open_target(&g, &held, CONTEXT, &host_settings());
    set_parts(&mut engine, parts);
    engine
}

fn rows(at: std::ops::Range<u32>) -> Vec<Row> {
    at.map(|i| row(0, (i * 7 + 3) % 61, i)).collect()
}

/// Unread pieces run on, with the same rows.
#[test]
fn pieces_run_ahead() {
    let answer = |parts, first: u32| {
        let mut e = open(parts, 2);
        e.fill_local(&rows(0..first)).unwrap();
        let ran = e.runs_ahead();
        let next = rows(first..first + 40);
        let (logits, ..) = e.logits_local(&next, &[39], false, false).unwrap();
        assert!(!e.runs_ahead(), "a pick waits for all");
        (ran, logits.iter().map(|l| l.to_bits()).collect::<Vec<_>>())
    };
    let ((none, want), (ahead, got)) = (answer(0, 256), answer(8, 256));
    assert_eq!((none, ahead), (false, true));
    assert_eq!(got, want);
    // Short launches end before the host goes on.
    assert!(!answer(8, 255).0);
}

#[test]
fn picked_pieces_wait() {
    let mut e = open(8, 2);
    e.logits_local(&rows(0..256), &[255], false, false).unwrap();
    assert!(!e.runs_ahead());
}

/// One layer has no border to stop at.
#[test]
fn uncut_pieces_wait() {
    let mut e = open(8, 1);
    e.fill_local(&rows(0..256)).unwrap();
    assert!(!e.runs_ahead());
}

/// Uploads of a failed launch get free behind a mark.
#[test]
fn failed_launches_mark() {
    let mut e = open(8, 2);
    let mark = |e: &mut Engine| e.runner.ahead().expect("a runner").mark().unwrap();
    e.fill_local(&rows(0..256)).unwrap();
    let before = mark(&mut e);
    let (one, wants) = (rows(256..257), e.wants_full());
    let unknown = e.run_local_discard(&one, &[1], Head::Full(None), wants, false);
    assert!(unknown.is_err(), "a pick past the rows");
    assert!(!e.runs_ahead());
    assert_eq!(mark(&mut e), before + 2);
}

/// Counts the sums over a link and breaks one.
struct Faulty(Sockets, Arc<[AtomicUsize; 2]>);

impl Transport for Faulty {
    fn rank(&self) -> u32 {
        self.0.rank()
    }
    fn ranks(&self) -> u32 {
        self.0.ranks()
    }
    fn exchange(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, Error> {
        let got = self.0.exchange(mine)?;
        // Votes are short. The peer has its sum already.
        let [seen, broken] = &*self.1;
        if mine.len() < 4096 || 1 + seen.fetch_add(1, Relaxed) != broken.load(Relaxed) {
            return Ok(got);
        }
        Err(Error::Link("planted".into()))
    }
}

/// One of two ranks with a small model.
fn ranked(sums: Box<dyn Transport>, ctrl: Sockets, knobs: &[&str]) -> Engine {
    // Its layers do not all end in a sum.
    let mut small = mistral5::Config::mistral5_small();
    (small.stack.max_seqs, small.stack.max_context) = (3, 768);
    let g = mistral5::stepper::<Moe>(&small);
    let held = float_weights(&g, 41);
    let place = two_place(false);
    let mut e = open_ranked_target(g, 768, &host_settings(), place, (sums, ctrl), &held);
    let mut set = Knobs::default();
    for knob in knobs {
        set.parse(knob).unwrap();
    }
    e.set_knobs(&set);
    e
}

/// A launch that fails on one rank leaves both alike.
#[test]
fn failed_ranks_agree() {
    let rank = |fails: bool, [sums, ctrl]: [Sockets; 2]| {
        let counts = Arc::<[AtomicUsize; 2]>::default();
        let sums = Box::new(Faulty(sums, counts.clone())) as Box<dyn Transport>;
        let mut e = ranked(sums, ctrl, &["batch:ahead=8"]);
        e.fill_local(&rows(0..256)).unwrap();
        let ran = e.runs_ahead();
        // The last one, so the peer ends its launch.
        let both = 2 * counts[0].load(Relaxed);
        counts[1].store(if fails { both } else { 0 }, Relaxed);
        let failed = e.fill_local(&rows(256..512)).is_err();
        assert_eq!(counts[0].load(Relaxed), both, "sums of two pieces");
        [ran, failed, e.runs_ahead()]
    };
    let [[s0, s1], [c0, c1]] = loopback_links();
    let peer = std::thread::spawn(move || rank(true, [s1, c1]));
    let lead = rank(false, [s0, c0]);
    assert_eq!([lead, peer.join().unwrap()], [[true, true, false]; 2]);
}

struct PrepSpy(Box<dyn tessera_run::Run>, Arc<AtomicUsize>, Arc<AtomicBool>);

impl tessera_run::Run for PrepSpy {
    fwd_run! {
        ref base() -> &tessera_run::Base; ref device() -> String;
        ref platform() -> tessera_gpukit::Platform; ref precision() -> tessera_lower::Precision;
        ref read(s: tessera_lower::Slot) -> Result<tessera_interp::Tensor, tessera_run::Error>;
        ref ids(s: tessera_lower::Slot) -> Result<Vec<u32>, tessera_run::Error>;
        mut base_mut() -> &mut tessera_run::Base;
        mut replan(p: &tessera_lower::Plan) -> Result<(), tessera_run::Error>;
        mut submit(s: std::ops::Range<usize>) -> Result<(), tessera_run::Error>;
        mut repeat(s: usize, n: usize) -> Result<f64, tessera_run::Error>;
        mut agree_range(v: u64) -> Result<(u64, u64), tessera_run::Error>;
        mut agree_bytes(b: &[u8]) -> Result<bool, tessera_run::Error>;
        mut abort_replan() -> Result<(), tessera_run::Error>;
        mut write(s: tessera_lower::Slot, v: tessera_mem::View) -> Result<(), tessera_run::Error>;
    }
    fn replan_shared(&mut self, p: Arc<tessera_lower::Plan>) -> Result<(), tessera_run::Error> {
        if self.2.swap(false, Relaxed) {
            return Err(tessera_run::Error::Sizing);
        }
        self.0.replan_shared(p)
    }
    fn agree_prep(&mut self, r: Result<(), tessera_run::Error>) -> Result<(), tessera_run::Error> {
        self.1.fetch_add(1, Relaxed);
        self.0.agree_prep(r)
    }
}

/// One barrier covers a plain table's rows, too.
#[test]
fn one_prep_feed() {
    use crate::testing::{open_ready, set_test_arch, wrap_runner};
    use tessera_models::mla;
    let mut cfg = mla::Config::glm53_small();
    (cfg.stack.max_context, cfg.stack.ffn) = (64, 512);
    let g = mla::stepper_host_embed::<mla::RotatedMoe>(&cfg);
    let ple = token_table("one-prep-feed.f32");
    let mut on = Recipe::default();
    for knob in ["ranks:own_rows=0", "ranks:split_rows=0"] {
        on.shape.parse(knob).unwrap();
    }
    let mut off = on.clone();
    off.shape.parse("rank_rounds:one_prep=0").unwrap();
    let rank = |links: [Sockets; 2]| {
        let mut e = open_ready(g.clone(), links, (64, &off, &host_settings()), (23, true));
        set_test_arch(&mut e, "0xe223");
        e.set_ple(PleStore::open(ple.clone()).unwrap());
        let n = Arc::new(AtomicUsize::new(0));
        let n2 = n.clone();
        wrap_runner(&mut e, |r| Box::new(PrepSpy(r, n2, Arc::default())));
        let step = |e: &mut Engine| {
            let rows = [row(0, 1, 0), row(0, 2, 1)];
            let all = e.logits_with(&rows, &[1], false, false, None).unwrap().0;
            let bits: Vec<u32> = all.iter().map(|x| x.to_bits()).collect();
            (n.swap(0, Relaxed), bits)
        };
        let (apart, want) = step(&mut e);
        assert!(!e.one_prep_active() && e.retune(&on).unwrap() && e.one_prep_active());
        n.store(0, Relaxed);
        assert_eq!(step(&mut e), (apart - 1, want.clone()));
        want
    };
    let [sums, ctls] = loopback_links::<2>();
    std::thread::scope(|sc| {
        let rank = &rank;
        let links = sums.into_iter().zip(ctls);
        let ranks: Vec<_> = links.map(|(s, c)| sc.spawn(move || rank([s, c]))).collect();
        let mut wants = ranks.into_iter().map(|r| r.join().unwrap());
        assert_eq!(wants.next(), wants.next());
    });
}

#[test]
fn one_prep_ranks() {
    use crate::testing::{open_ready, ple_table, set_test_arch, wrap_runner};
    use crate::{Error, Place};
    use tessera_kv::PageCopy;
    use tessera_run::Error as RunError;

    let mut cfg = mistral5::Config::mistral5_small();
    (cfg.index.dim, cfg.index.keep, cfg.stack.max_context) = (128, 16, 64);
    let g = mistral5::stepper::<mistral5::Moe>(&cfg);
    let mut off = Recipe::default();
    for k in [
        "ranks:own_rows=0",
        "ranks:split_rows=0",
        "rank_rounds:one_prep=0",
    ] {
        off.shape.parse(k).unwrap();
    }
    let mut on = off.clone();
    on.shape.parse("rank_rounds:one_prep=1").unwrap();
    let mut bad = on.clone();
    (bad.favor, bad.require_favored) = (Some("no_such".into()), true);
    let step = |e: &mut Engine, rs: &[Row]| -> Vec<u32> {
        let p = [(rs.len() - 1) as u32];
        let v = e.logits_with(rs, &p, false, false, None).unwrap().0;
        v.iter().map(|x| x.to_bits()).collect()
    };
    let good: [&[Row]; 3] = [
        &[row(0, 1, 0), row(0, 2, 1)],
        &[row(0, 3, 2)],
        &[row(0, 4, 3)],
    ];
    let mut alone = open_on(g.clone(), None, (64, &off, &host_settings()), (31, false));
    set_test_arch(&mut alone, "0xe223");
    alone.set_knobs(&on.shape);
    assert!(alone.one_prep_active());
    alone.set_ple(PleStore::open(ple_table().1).unwrap());
    assert!(!alone.one_prep_active());
    let [sums, ctls] = loopback_links::<4>();
    let all_want = std::sync::Mutex::new(Vec::new());
    let cp = PageCopy {
        from: 0,
        to: 0,
        rows: 1,
    };
    std::thread::scope(|sc| {
        for (rk, (s, c)) in sums.into_iter().zip(ctls).enumerate() {
            let (g, off, on, bad, good, aw) = (&g, &off, &on, &bad, &good, &all_want);
            sc.spawn(move || {
                let pl = Place::mesh(4, vec![], false).with_moe_tp(true);
                let set = host_settings();
                let mut e =
                    Engine::open_ranked(g.clone(), 64, (off, &set), pl, s, Box::new(c)).unwrap();
                e.ready().unwrap();
                e.load(&float_weights(g, 31)).unwrap();
                set_test_arch(&mut e, "0xe223");
                let (n, fail): (Arc<AtomicUsize>, Arc<AtomicBool>) = Default::default();
                let (n2, f2) = (n.clone(), fail.clone());
                wrap_runner(&mut e, |r| Box::new(PrepSpy(r, n2, f2)));
                let want: Vec<_> = good.iter().map(|&rs| step(&mut e, rs)).collect();
                let n_off = n.swap(0, Relaxed) / good.len();
                let run3 = |e: &mut Engine| {
                    good.iter()
                        .zip(&want)
                        .for_each(|(&rs, w)| assert_eq!(step(e, rs), *w));
                };
                if rk == 1 {
                    e.set_knobs(&on.shape);
                    assert!(!e.one_prep_knob());
                }
                assert!(e.retune(on).unwrap() && e.one_prep_knob());
                let fast = step(&mut e, good[0]);
                assert_eq!((fast, n.swap(0, Relaxed)), (want[0].clone(), n_off));
                if rk == 1 {
                    e.set_knobs(&off.shape);
                    assert!(e.one_prep_knob());
                }
                run3(&mut e);
                e.runner.base_mut().votes_replans = true;
                assert!(!e.one_prep_active());
                n.swap(0, Relaxed);
                let _ = step(&mut e, good[0]);
                assert_eq!(n.swap(0, Relaxed), n_off);
                e.runner.base_mut().votes_replans = false;
                let w = e.fill_wants();
                let go = |e: &mut Engine, r: &[Row], p: &[u32], h: Head| {
                    e.run_sliced(r, p, h, w, (false, false), 1, None)
                };
                // Fail rank 1 at each stage, checking recovery.
                for site in 0..4 {
                    if rk == 0 && site == 3 {
                        e.pending_copies.push((0, cp, None));
                    }
                    let err = match (rk, site) {
                        (1, 0) => go(&mut e, &[row(99, 1, 0)], &[], Head::Full(None)),
                        (1, 1) => {
                            e.words = Some(1);
                            let r = go(&mut e, good[0], &[0], Head::Full(Some(vec![1])));
                            e.words = None;
                            r
                        }
                        (1, 2) => {
                            let next = e.device.clone().with(bad);
                            let prev = std::mem::replace(&mut e.device, next);
                            e.plans.clear();
                            let r = go(&mut e, good[0], &[], Head::Full(None));
                            e.device = prev;
                            r
                        }
                        (1, 3) => {
                            fail.store(true, Relaxed);
                            go(&mut e, good[0], &[], Head::Full(None))
                        }
                        _ => go(&mut e, good[0], &[], Head::Full(None)),
                    };
                    let ok = match (rk, site) {
                        (1, 0) => matches!(err, Err(Error::RowPlace)),
                        (1, 1) => matches!(err, Err(Error::Mask)),
                        (1, 2) => matches!(err, Err(Error::Lower(_))),
                        (1, 3) => matches!(err, Err(Error::Run(RunError::Sizing))),
                        _ => matches!(err, Err(Error::Run(RunError::RankOrder))),
                    };
                    assert!(ok && (rk != 0 || site != 3 || !e.pending_copies.is_empty()));
                    run3(&mut e);
                    assert!(e.pending_copies.is_empty());
                }
                assert!(e.retune(off).unwrap() && !e.one_prep_knob());
                run3(&mut e);
                aw.lock().unwrap().push(want);
            });
        }
    });
    let all = all_want.into_inner().unwrap();
    assert!(all.windows(2).all(|w| w[0] == w[1]));

    // Mismatched `one_prep` refuses `ready`, and `taken()` syncs errors.
    let ([[s0, s1], [c0, c1]], set) = (loopback_links(), host_settings());
    let (g1, on1, off1) = (g.clone(), on.clone(), off.clone());
    let want_err = "rank_rounds:one_prep is 1 on rank 0 and 0 on rank 1";
    let ft = std::thread::spawn(move || {
        let mut e = open_ready(g1, [s1, c1], (64, &off1, &host_settings()), (31, true));
        set_test_arch(&mut e, "0xe223");
        assert!(e.ready().unwrap_err().to_string().contains(want_err));
        e.set_knobs(&on1.shape);
        assert!(!e.one_prep_knob() && e.ready().is_err() && e.retune(&on1).unwrap());
        e.ready().unwrap();
        e.slots = 0;
        e.heed()
    });
    let mut lead = open_ready(g, [s0, c0], (64, &on, &set), (31, true));
    set_test_arch(&mut lead, "0xe223");
    assert!(lead.ready().unwrap_err().to_string().contains(want_err));
    assert!(lead.ready().is_err() && lead.retune(&on).unwrap());
    lead.ready().unwrap();
    let lerr = lead.last(&[row(0, 1, 0)]);
    assert!(matches!(lerr, Err(Error::Run(RunError::RankOrder))));
    assert!(matches!(ft.join().unwrap(), Err(Error::RowPlace)));
}
