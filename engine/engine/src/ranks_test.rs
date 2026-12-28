use crate::anchor_test::{gated, gated_recipe, plan};
use crate::ranks::shares_rounds;
use crate::testing::{float_weights, host_settings, loopback_links, open_on, row, two_place};
use crate::{Engine, PleConfig, PleRowFormat, PleStore, mistral5};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Duration;
use tessera_engine_comm::Sockets;
use tessera_engine_forward::probe::{Launch, Picked};
use tessera_engine_hooks::own_whole;
use tessera_graph::Graph;
use tessera_graph_passes::{Shared, Unshard};
use tessera_lower::{Knobs, Recipe};
use tessera_models::hy4::{Config, PlainLatent, stepper};
use tessera_run::Run;

fn open_vis(g: tessera_graph::Graph, links: Option<[Sockets; 2]>, periodic: Option<u64>) -> Engine {
    let mut settings = host_settings();
    settings.profile = periodic;
    open_on(g, links, (16, &Recipe::default(), &settings), (13, false))
}

/// Shared rounds are the default of one chip alone.
#[test]
fn shared_rounds_follow_the_chip() {
    let mut knobs = Knobs::default();
    let spins = |k: &Knobs| ["0xe223", "0xe20b", "gb202", "x86_64"].map(|c| shares_rounds(k, c));
    let ms = |n| Some(Duration::from_millis(n));
    assert_eq!(spins(&knobs), [ms(2), None, None, None]);
    knobs.parse("rank_rounds:shared=0").unwrap();
    assert_eq!(spins(&knobs), [None; 4]);
    for knob in ["shared=1", "spin_us=5000"] {
        knobs.parse(&format!("rank_rounds:{knob}")).unwrap();
    }
    assert_eq!(spins(&knobs), [ms(5); 4]);
}

/// The weights a B70 keeps whole, with one `shard` setting.
fn whole(setting: &str) -> Option<Unshard> {
    let mut knobs = Knobs::default();
    knobs.parse(&format!("shard:{setting}")).expect("knob");
    Some(own_whole(&knobs, "0xe223"))
}

/// Each default of a B70 spares its ranks some traffic.
#[test]
fn defaults_send_less() {
    // Values one of four ranks receives in a 512-row piece.
    let received = |setting: &str| -> usize {
        let served = (gated(true), gated_recipe());
        let end = plan(served, (true, 1), 512, whole(setting));
        let from_peers = |s: &tessera_lower::Step| {
            let (name, len) = (s.kernel.name(), s.write.len);
            match name.split(' ').next().unwrap_or_default() {
                "all_gather" | "gather_rows" => 3 * len / 4,
                "reduce_scatter" => 3 * len,
                "all_reduce" => 3 * len / 2,
                _ => 0,
            }
        };
        end.steps.iter().map(from_peers).sum()
    };
    let on = received("own_shared=3");
    let levels = ["own_shared=0", "own_shared=1", "own_shared=2"];
    for off in levels.into_iter().chain(["own_narrow=0", "own_turn=0"]) {
        let without = received(off);
        assert!(on < without, "{off}: {without}, with every default {on}");
    }
}

/// The most memory that stages `less` but not `all`.
fn tight(e: &mut Engine) -> u64 {
    let ladder = e.owned_sync.as_ref().expect("forms to agree on");
    let plans = [&ladder.pending, &ladder.lower[0].pending];
    let [all, less] = plans.map(|p| p.clone().expect("a plan"));
    let base = e.runner.base_mut();
    let mut fits = |plan: &tessera_lower::Plan, bytes| {
        base.budget = Some(bytes);
        base.validate_stage(plan).is_ok()
    };
    let (mut low, mut high) = (0, 1 << 40);
    while high - low > 1 {
        let mid = u64::midpoint(low, high);
        if fits(&all, mid) {
            high = mid;
        } else {
            low = mid;
        }
    }
    assert!(fits(&less, low) && !fits(&all, low));
    low
}

/// Room lost while loading takes all ranks down one form.
#[test]
fn ranks_step_down() {
    let mut c = mistral5::Config::mistral5_small();
    (c.stack.ffn, c.routed_hidden) = (512, 64);
    (c.shared_ffn, c.dense_ffn) = (1024, 1024);
    let g = mistral5::stepper::<mistral5::Moe>(&c);
    let mut r = Recipe::default();
    for knob in [
        "ranks:own_rows=4",
        "batch:rows=4",
        "shard:own_shared=2",
        "shard:own_narrow=1",
        "shard:own_turn=1",
    ] {
        r.shape.parse(knob).unwrap();
    }
    let (g1, r1) = (g.clone(), r.clone());
    let [[s0, s1], [c0, c1]] = loopback_links();
    let open = |g: Graph, r: &Recipe, s: Sockets, c: Sockets, short: bool| {
        let (rules, place) = ((r, &host_settings()), two_place(true));
        let stored = float_weights(&g, 5);
        let mut e = Engine::open_ranked(g, 16, rules, place, s, Box::new(c)).unwrap();
        if short {
            let bytes = tight(&mut e);
            e.runner.base_mut().budget = Some(bytes);
        }
        e.ready().unwrap();
        e.runner.base_mut().budget = None;
        let kept = e.whole.expect("whole attention weights");
        assert!(kept.narrow && !kept.turn && kept.shared == Shared::Off);
        e.load(&stored).unwrap();
        e
    };
    let peer = std::thread::spawn(move || open(g1, &r1, s1, c1, true).follow().unwrap());
    let mut lead = open(g.clone(), &r, s0, c0, false);
    let mut alone = open_on(g, None, (16, &r, &host_settings()), (5, false));
    let rows: Vec<_> = (0..8).map(|i| row(0, i + 1, i)).collect();
    assert_eq!(lead.step(&rows).unwrap(), alone.step(&rows).unwrap());
    lead.dismiss().unwrap();
    peer.join().unwrap();
}

#[test]
fn ranks_sync_visual() {
    let mut cfg = Config::hy4_small();
    (cfg.mrope_section, cfg.multimodal) = ([1, 1, 0], true);
    let hidden = cfg.stack.hidden as usize;
    let g = stepper::<PlainLatent>(&cfg);
    let [[s0, s1], [c0, c1]] = loopback_links();
    let g1 = g.clone();
    let follower = std::thread::spawn(move || open_vis(g1, Some([s1, c1]), None).follow().unwrap());
    let mut lead = open_vis(g.clone(), Some([s0, c0]), None);
    let mut alone = open_vis(g, None, None);
    let pixels = (0..2 * hidden).map(|i| if i % 2 == 0 { 2.5 } else { -1.5 });
    let vis = crate::testing::image(1, [1, 2], pixels.collect());
    let rows = vec![row(0, 2, 0), row(0, 9, 1), row(0, 9, 2), row(0, 4, 3)];
    lead.set_slot_visual(0, Some(vis.clone()));
    alone.set_slot_visual(0, Some(vis));
    let (got_vis, want_vis) = (lead.step(&rows).unwrap(), alone.step(&rows).unwrap());
    assert_eq!(got_vis, want_vis);
    lead.set_slot_visual(0, None);
    alone.set_slot_visual(0, None);
    let (got_txt, want_txt) = (lead.step(&rows).unwrap(), alone.step(&rows).unwrap());
    assert_eq!(got_txt, want_txt);
    assert_ne!(got_vis, got_txt);
    lead.dismiss().unwrap();
    follower.join().unwrap();
}

#[test]
fn multimodal_mla_ranks() {
    use tessera_models::mla;
    let mut c = mla::Config::glm53_small();
    (c.stack.ffn, c.stack.max_context, c.multimodal) = (512, 64, true);
    let hidden = c.stack.hidden as usize;
    let g = mla::stepper::<mla::RotatedMoe>(&c);
    let open = |g: tessera_graph::Graph, links: Option<[Sockets; 2]>, on| {
        let mut recipe = Recipe::default();
        if on {
            recipe.shape.parse("ranks:own_rows=4").unwrap();
            recipe.shape.parse("ranks:split_rows=8").unwrap();
        }
        open_on(g, links, (64, &recipe, &host_settings()), (3, true))
    };
    let [[s0, s1], [c0, c1]] = loopback_links();
    let g1 = g.clone();
    let follower = std::thread::spawn(move || open(g1, Some([s1, c1]), true).follow().unwrap());
    let (mut lead, mut alone) = (open(g.clone(), Some([s0, c0]), true), open(g, None, false));
    let emb = (0..12 * hidden).map(|i| (((i * 37 + 11) % 29) as f32 - 14.0) * 0.25);
    let mut vis = crate::testing::image(3, [3, 4], emb.collect());
    // Three columns in a row stride of four.
    vis.spans[0].grid_w = 3;
    lead.set_slot_visual(0, Some(vis.clone()));
    alone.set_slot_visual(0, Some(vis));
    let rows: Vec<_> = (0..28u32).map(|p| row(0, (p * 5 + 3) % 32, p)).collect();
    let (got, want) = (
        lead.last_logits(&rows).unwrap().0,
        alone.last_logits(&rows).unwrap().0,
    );
    let norm = want.iter().map(|x| x * x).sum::<f32>().sqrt();
    let diff = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f32>()
        .sqrt();
    assert!(diff / norm < 1e-4, "rel diff {}", diff / norm);
    assert_eq!(
        lead.last(&[row(0, 7, 28)]).unwrap(),
        alone.last(&[row(0, 7, 28)]).unwrap()
    );
    // Sixteen rows split in halves of eight, each owned.
    let probe = lead.probe();
    let lowered = probe.explain(&Recipe::default(), Launch::Prefill(16));
    let lowered = lowered.unwrap();
    assert_eq!(lowered.picked, Picked::SplitOwned);
    let graph = probe.graph_of(&lowered);
    assert!(!std::ptr::eq(graph, probe.graph()));
    let covered = lowered.plan.steps.iter().flat_map(|s| &s.covers);
    assert!(covered.clone().all(|c| (c.0 as usize) < graph.nodes.len()));
    lead.dismiss().unwrap();
    follower.join().unwrap();
}

#[test]
fn ranks_park_profile_carries() {
    let g = stepper::<PlainLatent>(&Config::hy4_small());
    let [[s0, s1], [c0, c1]] = loopback_links();
    let g1 = g.clone();
    let follower =
        std::thread::spawn(move || open_vis(g1, Some([s1, c1]), Some(2)).follow().unwrap());
    let mut lead = open_vis(g.clone(), Some([s0, c0]), Some(2));
    // Pure periodic=2 keeps cadence across park and reports 2.
    let p = lead.park_profile().unwrap().unwrap();
    assert!(lead.ranks().is_none());
    lead.resume_profile(p);
    lead.step(&[row(0, 2, 0)]).unwrap();
    let p = lead.park_profile().unwrap().unwrap();
    assert!(lead.ranks().is_none());
    lead.resume_profile(p);
    lead.step(&[row(0, 3, 1)]).unwrap();
    lead.step(&[row(0, 4, 2)]).unwrap();
    let p = lead.park_profile().unwrap().unwrap();
    let ok2 = |r: &tessera_run::Ranks, n| {
        r.launches == n && r.profiles.len() == 2 && r.profiles.iter().all(Option::is_some)
    };
    assert!(lead.ranks().is_some_and(|r| ok2(r, 2)));
    lead.resume_profile(p);
    lead.step(&[row(0, 5, 3)]).unwrap();
    let (asks, (tx, rx)) = (crate::Asks::default(), std::sync::mpsc::channel());
    // Attach after periodic carry discards stale periodic state.
    lead.profile_into(asks.clone(), Box::new(move |r| _ = tx.send(r)));
    let ticket = asks.hold();
    let p = lead.park_profile().unwrap().unwrap();
    assert!(rx.try_recv().is_err());
    lead.resume_profile(p);
    lead.settle().unwrap();
    lead.step(&[row(0, 2, 4)]).unwrap();
    let _ = (drop(ticket), lead.settle().unwrap());
    let got = rx.try_recv().unwrap();
    assert!(ok2(&got, 1) && rx.try_recv().is_err());
    // Mid-window park carries ranked profiles until ticket release.
    let ticket = asks.hold();
    lead.settle().unwrap();
    lead.step(&[row(0, 3, 5)]).unwrap();
    let parked = lead.park_profile().unwrap().unwrap();
    assert!(rx.try_recv().is_err());
    lead.resume_profile(parked);
    lead.settle().unwrap();
    lead.step(&[row(0, 4, 6)]).unwrap();
    drop(ticket);
    lead.settle().unwrap();
    let got = rx.try_recv().expect("merged ranked profile");
    assert!(ok2(&got, 2) && rx.try_recv().is_err());
    // Pre-launch and raced park never emit early.
    for i in 0..8u32 {
        let bar = std::sync::Arc::new(std::sync::Barrier::new(2));
        let (b2, a2) = (bar.clone(), asks.clone());
        let h = (i > 0).then(|| std::thread::spawn(move || (b2.wait(), a2.hold()).1));
        let pre = h.is_none().then(|| asks.hold());
        let _ = h.is_some().then(|| bar.wait());
        let parked = lead.park_profile().unwrap().unwrap();
        let ticket = pre.unwrap_or_else(|| h.unwrap().join().unwrap());
        assert!(rx.try_recv().is_err(), "early emit on iter {i}");
        lead.resume_profile(parked);
        lead.settle().unwrap();
        lead.step(&[row(0, 2 + (i % 4), 2 + (i % 4))]).unwrap();
        let _ = (drop(ticket), lead.settle().unwrap());
        let got = rx.try_recv().unwrap();
        assert!(ok2(&got, 1) && rx.try_recv().is_err());
    }
    assert!(lead.dismiss().is_ok() && follower.join().is_ok());
    // Periodic `u64::MAX` never collides with dynamic mode.
    let mut max_eng = open_vis(g, None, Some(u64::MAX));
    let parked = max_eng.park_profile().unwrap().unwrap();
    assert!(parked.carried.is_none() && matches!(parked.periodic, Some((u64::MAX, None))));
    drop(parked);
}

/// A plain table of 64 token rows.
pub(crate) fn token_table(name: &str) -> PleConfig {
    let raw: Vec<u8> = (0..64 * 128)
        .flat_map(|i| (((i as f32) * 0.013).sin() * 0.25).to_le_bytes())
        .collect();
    let path = tessera_testkit::stage(name, &raw);
    PleConfig::direct(path, 0, PleRowFormat::F32, 64, 128, 16)
}

type PosLog = std::sync::Arc<std::sync::Mutex<Vec<Vec<u32>>>>;
type ReadCount = std::sync::Arc<std::sync::atomic::AtomicUsize>;

struct ReadSpy(Box<dyn Run>, ReadCount, usize, PosLog, ReadCount);

macro_rules! fwd_run {
    ($(ref $f:ident($($a:ident: $t:ty),*) -> $r:ty;)* $(mut $mf:ident($($ma:ident: $mt:ty),*) -> $mr:ty;)*) => {
        $(fn $f(&self, $($a: $t),*) -> $r { self.0.$f($($a),*) })*
        $(fn $mf(&mut self, $($ma: $mt),*) -> $mr { self.0.$mf($($ma),*) })*
    };
}
pub(crate) use fwd_run;

impl Run for ReadSpy {
    fwd_run! {
        ref base() -> &tessera_run::Base; ref device() -> String;
        ref platform() -> tessera_gpukit::Platform; ref precision() -> tessera_lower::Precision;
        mut base_mut() -> &mut tessera_run::Base; mut replan(p: &tessera_lower::Plan) -> Result<(), tessera_run::Error>;
        mut replan_shared(p: std::sync::Arc<tessera_lower::Plan>) -> Result<(), tessera_run::Error>;
        mut submit(s: std::ops::Range<usize>) -> Result<(), tessera_run::Error>;
        mut repeat(s: usize, n: usize) -> Result<f64, tessera_run::Error>;
        mut agree_range(v: u64) -> Result<(u64, u64), tessera_run::Error>;
        mut agree_bytes(b: &[u8]) -> Result<bool, tessera_run::Error>;
        mut abort_replan() -> Result<(), tessera_run::Error>;
    }
    fn agree_prep(&mut self, r: Result<(), tessera_run::Error>) -> Result<(), tessera_run::Error> {
        self.4.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.0.agree_prep(r)
    }
    fn write(
        &mut self,
        s: tessera_lower::Slot,
        v: tessera_mem::View,
    ) -> Result<(), tessera_run::Error> {
        if self.0.plan().inputs.get(self.2) == Some(&s) {
            let p = v.packed().unwrap();
            let (chunks, tail) = p.as_chunks::<4>();
            assert!(tail.is_empty());
            let pos = chunks.iter().copied().map(u32::from_le_bytes).collect();
            self.3.lock().unwrap().push(pos);
        }
        self.0.write(s, v)
    }
    fn read(&self, s: tessera_lower::Slot) -> Result<tessera_interp::Tensor, tessera_run::Error> {
        self.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.0.read(s)
    }
    fn ids(&self, s: tessera_lower::Slot) -> Result<Vec<u32>, tessera_run::Error> {
        self.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.0.ids(s)
    }
}

#[test]
fn fill_local_zigzag() {
    use crate::testing::{open_ready, wrap_runner};
    use crate::{Head, Hooks, Row};
    use tessera_graph::Role;
    use tessera_models::{mla, mtp};
    let mut cfg = mla::Config::glm53_small();
    (cfg.stack.max_context, cfg.stack.ffn) = (64, 512);
    cfg.stack.taps = vec![mtp::tap_layer(&cfg)];
    let g = mla::stepper_host_embed::<mla::RotatedMoe>(&cfg);
    let ple = token_table("fill-local-zz.f32");
    let sp = |lo: u32, n: u32| -> Vec<Row> {
        (0..n)
            .map(|i| row(0, ((lo + i) * 3 + 1) % 32, lo + i))
            .collect()
    };
    let ch = [sp(0, 4), sp(4, 4), sp(8, 4), sp(12, 8), sp(20, 4)];
    let run = |e: &mut Engine, ch: &[Vec<Row>; 5], spy: Option<&AtomicUsize>| {
        let (hl, wh, w) = (e.fill_wants(), e.wants_full(), e.taps.unwrap());
        Hooks::hint_next_ple_local(e, ch[1].clone());
        e.fill_local(&ch[0]).unwrap();
        assert!(e.ple.as_ref().unwrap().is_busy());
        let p0 = e.plans.len();
        Hooks::hint_next_ple_local(e, ch[2].clone());
        e.fill_local(&ch[1]).unwrap();
        assert!(e.ple.as_ref().unwrap().is_busy());
        let t2 = e.step_taps_only(&ch[2]).unwrap();
        assert!(!e.ple.as_ref().unwrap().is_busy());
        let t2 = t2.into_host(e.runner.as_ref(), w).unwrap();
        assert_eq!(e.plans.len(), p0);
        let k = e.head_pref_key(&ch[3], &[7], hl, wh);
        e.head_pref.insert(k, true);
        if let Some(s) = spy {
            s.store(0, Relaxed);
        }
        e.fill_local(&ch[3]).unwrap();
        if let Some(s) = spy {
            assert_eq!(s.load(Relaxed), 0);
        }
        let (id, tb) = e.step_taps_last(&ch[4]).unwrap();
        if let Some(s) = spy {
            assert!(s.load(Relaxed) > 0);
        }
        (t2, id, tb.into_host(e.runner.as_ref(), w).unwrap())
    };
    let ([[s0, s1], [c0, c1]], set, rec) = (loopback_links(), host_settings(), Recipe::default());
    let (g1, p1, ch1) = (g.clone(), ple.clone(), ch.clone());
    let t = std::thread::spawn(move || {
        let (rec1, set1) = (Recipe::default(), host_settings());
        let mut e = open_ready(g1, [s1, c1], (64, &rec1, &set1), (23, true));
        e.set_own_rows(4);
        e.set_split_rows(8);
        e.set_ple(PleStore::open(p1).unwrap());
        run(&mut e, &ch1, None)
    });
    let mut e0 = open_ready(g.clone(), [s0, c0], (64, &rec, &set), (23, true));
    e0.set_own_rows(4);
    e0.set_split_rows(8);
    e0.set_ple(PleStore::open(ple.clone()).unwrap());
    let (reads, pos_log) = (Arc::new(AtomicUsize::new(0)), PosLog::default());
    let ins = &e0.graph.entries[e0.full].inputs;
    let pos_port = ins.iter().position(|p| p.role == Role::Positions).unwrap();
    let (spy, pl) = (reads.clone(), pos_log.clone());
    wrap_runner(&mut e0, |r| {
        Box::new(ReadSpy(r, spy, pos_port, pl, ReadCount::default()))
    });
    for (rows, last, kind) in [(&ch[0], &[3u32][..], 1), (&ch[3], &[7u32][..], 3)] {
        for (picks, wants) in [(&[][..], e0.fill_wants()), (last, e0.wants_full())] {
            let feed = |d| {
                e0.build_sliced_feeds(rows, picks, Head::Full(None), wants, (false, d))
                    .unwrap()
                    .0
            };
            let (no, yes) = (feed(false), feed(true));
            assert!(no.order.is_none() && yes.order.is_some());
            assert_eq!((yes.graph.0, yes.graph.1), (false, kind));
        }
    }
    let got = run(&mut e0, &ch, Some(&reads));
    let want_pos: [&[u32]; 5] = [
        &[0, 3, 1, 2],
        &[4, 7, 5, 6],
        &[8, 9, 10, 11],
        &[12, 15, 13, 14, 16, 19, 17, 18],
        &[20, 21, 22, 23],
    ];
    assert_eq!(*pos_log.lock().unwrap(), want_pos);
    assert_eq!(got, t.join().unwrap());
    let mut r = open_on(g, None, (64, &rec, &set), (23, false));
    r.set_ple(PleStore::open(ple).unwrap());
    let want = run(&mut r, &ch, None);
    assert_eq!(got.1, want.1);
    for (a, b) in [(&got.0, &want.0), (&got.2, &want.2)] {
        assert!(a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5));
    }
}

fn run_one(e: &mut Engine, tok: u32, pos: u32) -> Result<(), crate::Error> {
    let w = e.wants_full();
    e.run_local(&[row(0, tok, pos)], &[0], crate::Head::Full(None), w, false)
        .map(drop)
}

#[test]
fn run_sliced_barriers() {
    use crate::Error;
    use crate::testing::{open_ready, wrap_runner};
    use tessera_run::Error as RunError;
    let mut cfg = Config::hy4_small();
    cfg.stack.max_seqs = 4;
    let g = stepper::<PlainLatent>(&cfg);
    let ([[s0, s1], [c0, c1]], set, rec) = (loopback_links(), host_settings(), Recipe::default());
    let g1 = g.clone();
    let f = std::thread::spawn(move || {
        let (r, s) = (Recipe::default(), host_settings());
        let mut e = open_ready(g1, [s1, c1], (32, &r, &s), (19, true));
        run_one(&mut e, 1, 0).unwrap();
        let bad = run_one(&mut e, 1, 999);
        run_one(&mut e, 2, 1).unwrap();
        e.runner.base_mut().votes_replans = true;
        e.context = 1;
        (bad, e.follow())
    });
    let mut e0 = open_ready(g, [s0, c0], (32, &rec, &set), (19, true));
    let agrees = ReadCount::default();
    let ag = agrees.clone();
    wrap_runner(&mut e0, |r| {
        let (rc, pl) = (ReadCount::default(), PosLog::default());
        Box::new(ReadSpy(r, rc, usize::MAX, pl, ag))
    });
    run_one(&mut e0, 1, 0).unwrap();
    assert_eq!(agrees.load(Relaxed), 2);
    let e0_bad = run_one(&mut e0, 1, 1);
    assert_eq!(agrees.load(Relaxed), 3);
    run_one(&mut e0, 2, 1).unwrap();
    assert_eq!(agrees.load(Relaxed), 5);
    e0.runner.base_mut().votes_replans = true;
    let h0_err = e0.step(&[row(0, 1, 2)]).map(drop);
    let (f_bad, f_heed) = f.join().unwrap();
    let ro = |r: &Result<_, Error>| matches!(r, Err(Error::Run(RunError::RankOrder)));
    assert!(ro(&e0_bad) && matches!(f_bad, Err(Error::RowPlace)));
    assert!(ro(&h0_err) && matches!(f_heed, Err(Error::RowPlace)));
}

/// Full Nano keeps all 28 joined sums and fusions.
#[test]
fn nano_joins_sums() {
    use crate::Place;
    use tessera_graph::DimName::{Context, Picks, Rows, Segments, Seqs};
    use tessera_graph::{DType, Parts, Role, trim};
    use tessera_graph_passes::coalesce_moe_sums;
    use tessera_lower::form::{BF16_FORM, FP8_FORM};
    use tessera_lower::{Cache, Cluster, Compute, Device, Pins, Platform, Wants, ZoneKind};

    let mut recipe = Recipe {
        pins: Pins::all(BF16_FORM).activations(BF16_FORM).kept(FP8_FORM),
        compute: Compute::Bf16,
        kept: Engine::paged_layout(),
        ..Recipe::default()
    };
    recipe.settle();
    let chip = Platform::preset("intel", "0xe223").expect("0xe223 preset");
    let mut dev = Device::default().on(chip).with(&recipe);
    let place = Place::new(Cluster::mesh(4, ZoneKind::Gpu), Parts::even(4))
        .with_moe_tp(true)
        .with_wire(Some(DType::Bf16));
    let cfg = mistral5::Config::nano(16, 131_072);
    let raw = trim(&mistral5::stepper::<mistral5::Moe>(&cfg), 0).unwrap();
    let split = place.split(&raw, (&recipe.pins, &recipe.sums, &dev));
    let base = coalesce_moe_sums(&split.unwrap(), 4);
    dev.knobs.parse("p2p_sum:intel_fuse_wide=1").unwrap();
    let dev = place.device(dev);
    let sizes = vec![
        (Seqs, 1),
        (Rows, 32),
        (Context, 131_072),
        (Segments, 1),
        (Picks, 1),
    ];
    let wants = Wants::roles(&base, 0, &[Role::Logits]);
    let mut cache = Cache::default();
    let (plan, _) = cache
        .wanting(&base, 0, wants, &sizes, &[Context], &dev)
        .unwrap();
    let wide = (cfg.stack.hidden as usize + cfg.routed_hidden as usize) * 32;
    let narrow = cfg.stack.hidden as usize * 32;
    let joined = plan.steps.windows(2).filter(|w| {
        let (sum, next) = (&w[0], &w[1]);
        sum.kernel.name() == "all_reduce"
            && sum.write.len == wide
            && next.kernel.name().starts_with("intel_wide_write_read_norm")
            && next.reads[1].buffer == sum.write.buffer
            && next.reads[1].offset == sum.write.offset
            && next.reads[1].len == narrow
    });
    assert_eq!(joined.count(), 28);
}
