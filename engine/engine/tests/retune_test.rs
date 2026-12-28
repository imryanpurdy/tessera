//! Recipe retuning, rank checks and live prefix coalescing tests.

use tessera_engine::kv::KvConfig;
use tessera_engine::testing::{
    collect_ids, float_weights, gen_ids, host_settings, kept_k, loopback_links, open_engine,
    open_on, open_ready, req, row, run_reuse, toy_decoder, two_place,
};
use tessera_engine::{Batch, Engine, Event, Fair, Knobs, Memory, Row, sizer};
use tessera_graph::Graph;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Compute, Device, Dtype, Launching, Pins, Recipe, Settings, Wires, kept};
use tessera_models::{mistral5, mla};
use tessera_run_device::testing::runs;

#[test]
fn retune_rejects_incompatible() {
    let (graph, w) = toy_decoder(1, 16, 67);
    let base = Recipe {
        pins: Pins::all(F32_FORM),
        ..Recipe::default()
    };
    let bad_weights = Recipe {
        pins: Pins {
            weights: BF16_FORM,
            ..Pins::all(F32_FORM)
        },
        ..base.clone()
    };
    let bad_kept = Recipe {
        dtype: vec![Dtype::parse("@kept=bf16").unwrap()],
        ..base.clone()
    };
    let bad_layout = Recipe {
        kept: Engine::paged_layout(),
        ..base.clone()
    };
    let mut bad_mixed = base.clone();
    std::sync::Arc::make_mut(&mut bad_mixed.pins.mixed).insert("w0".into(), vec![2, 4]);
    for settings in runs() {
        let mut engine = open_engine(&graph, &w, 16, &base, &settings);
        let want = gen_ids(&mut engine, req(&[3, 9, 4], 5));
        for bad in [&bad_weights, &bad_kept, &bad_layout, &bad_mixed] {
            assert!(!engine.retune(bad).unwrap());
        }
        assert_eq!(gen_ids(&mut engine, req(&[3, 9, 4], 5)), want);
    }
    check_ranked_retune();
}

#[test]
fn retune_matches_fresh() {
    let mut next = Recipe {
        barred: vec!["lanes".into()],
        launch: Launching {
            graphs: false,
            pdl: false,
        },
        ..Recipe::default()
    };
    next.shape.parse("tiled:band=4").unwrap();
    let (graph, w) = toy_decoder(2, 16, 41);
    for settings in runs() {
        let mut engine = open_engine(&graph, &w, 16, &Recipe::default(), &settings);
        let _ = gen_ids(&mut engine, req(&[3, 9, 4, 2], 4));
        assert!(engine.retune(&next).unwrap());
        assert!(!engine.kernels().contains_key("lanes"));
        for prompt in [&[1, 5, 2][..], &[7, 3, 8, 4, 6]] {
            let mut fresh = open_engine(&graph, &w, 16, &next, &settings);
            assert_eq!(
                gen_ids(&mut engine, req(prompt, 5)),
                gen_ids(&mut fresh, req(prompt, 5))
            );
        }
    }
}

fn check_ranked_retune() {
    let mut cfg = mla::Config::glm53_small();
    cfg.stack.layers = 2;
    cfg.stack.max_context = 4096;
    let graph = mla::stepper::<mla::RotatedMoe>(&cfg);
    let settings = host_settings();
    let mut base = Recipe {
        pins: Pins::default().default_native(),
        ..Recipe::default()
    };
    base.shape.parse("ranks:own_rows=4").unwrap();
    let knob = |k: &str| {
        let mut r = base.clone();
        r.shape.parse(k).unwrap();
        r
    };
    let fast = knob("tiled:band=4");
    let mut bad_sum = base.clone();
    bad_sum.dtype.push(Dtype::parse("@sum=bf16").unwrap());
    let mut cases = vec![
        (fast.clone(), fast.clone(), true),
        (fast.clone(), fast.clone(), true),
    ];
    for r in [
        knob("arx_sum:max_grid=12"),
        knob("arx_sum:multi_lane_bytes=98304"),
        knob("arx_sum:two_rank_bytes=16384"),
        knob("grid_sum:threads=256"),
        knob("p2p_sum:threads=128"),
        knob("shard:min_gather_elems=4000000"),
        knob("shard:own_unshard_elems=16000000"),
        knob("ranks:own_rows=0"),
        knob("ranks:own_rows=2"),
        knob("ranks:own_router_rows=0"),
        knob("ranks:split_rows=0"),
        knob("batch:rows=8"),
        bad_sum,
    ] {
        cases.push((r.clone(), r, false));
    }
    cases.push((fast.clone(), knob("arx_sum:max_grid=12"), false));
    let [[s0, s1], [c0, c1]] = loopback_links();
    let prefill = [row(0, 5, 0), row(0, 7, 1), row(0, 9, 2), row(0, 2, 3)];
    let decode = [row(0, 4, 4)];
    let open = |s, c| open_ready(graph.clone(), [s, c], (16, &base, &settings), (3, false));
    std::thread::scope(|sc| {
        let follower = sc.spawn(|| {
            let mut e = open(s1, c1);
            let mut idx = 0;
            while e.heed().unwrap().is_some() {
                let (_, ref r, want) = cases[idx];
                assert_eq!(e.retune(r).unwrap(), want);
                idx += 1;
            }
            assert_eq!(idx, cases.len());
        });
        let match_fresh = |lead: &mut Engine| {
            let mut alone = open_on(graph.clone(), None, (16, &fast, &settings), (3, false));
            for rows in [&prefill[..], &decode] {
                assert_eq!(lead.step(rows).unwrap(), alone.step(rows).unwrap());
            }
        };
        let mut lead = open(s0, c0);
        for (idx, (r, _, want)) in cases.iter().enumerate() {
            lead.tune_ranks(&[idx as u8]).unwrap();
            assert_eq!(lead.retune(r).unwrap(), *want);
            if idx == 0 {
                match_fresh(&mut lead);
            }
        }
        // Ranks remain usable after fallback and mismatch rounds.
        match_fresh(&mut lead);
        lead.dismiss().unwrap();
        follower.join().unwrap();
    });
}

fn step_both(engine: &mut Engine) -> Vec<f32> {
    let seq0: Vec<Row> = (0..4).map(|i| row(0, i + 1, i)).collect();
    let seq1: Vec<Row> = (0..4).map(|i| row(1, 9 - i, i)).collect();
    let _ = engine.step(&seq0).unwrap();
    let _ = engine.step(&seq1).unwrap();
    engine.last_logits(&[row(0, 5, 4), row(1, 5, 4)]).unwrap().0
}

fn alias_slots(engine: &mut Engine, prefix: &[u32]) {
    let mut batch = Batch::new(engine, Box::new(Fair));
    batch.reuse();
    let submit = |batch: &mut Batch<'_>, tokens: Vec<u32>| {
        batch.submit(req(&tokens, 2), Box::new(|_| true));
    };
    submit(&mut batch, [prefix, &[1, 2]].concat());
    while batch.step().unwrap() {}
    submit(&mut batch, [prefix, &[3, 4]].concat());
    submit(&mut batch, [prefix, &[5, 6]].concat());
    while batch.step().unwrap() {}
}

#[test]
fn retune_resets_prefix() {
    let (g, w) = toy_decoder(2, 64, 67);
    let base = Recipe {
        kept: &kept::PAGED16,
        ..Recipe::default()
    };
    let bf16 = Recipe {
        compute: Compute::Bf16,
        ..base.clone()
    };
    let prompt: Vec<u32> = (0..35).map(|i| 1 + i % 7).collect();
    let prefix: Vec<u32> = (0..16).map(|i| 1 + i % 7).collect();
    for settings in runs() {
        let mut engine = open_engine(&g, &w, 64, &base, &settings);
        // Alias physical page 0 across slots 0 and 1.
        alias_slots(&mut engine, &prefix);
        let mut clean_base = open_engine(&g, &w, 64, &base, &settings);
        assert_ne!(step_both(&mut engine), step_both(&mut clean_base));
        assert!(engine.retune(&bf16).unwrap());
        // Direct step proves retune unaliased lanes without Batch::new.
        let mut clean = open_engine(&g, &w, 64, &bf16, &settings);
        assert_eq!(step_both(&mut engine), step_both(&mut clean));
        let exact_toks = run_reuse(&mut open_engine(&g, &w, 64, &base, &settings), &prompt, 3);
        assert!(engine.retune(&base).unwrap());
        assert_eq!(run_reuse(&mut engine, &prompt, 3), exact_toks);
        // Attached disk KV falls back to full reload.
        engine
            .set_kv_store(&KvConfig::parse("ram:,size=16M;ram:,size=16M").unwrap())
            .unwrap();
        assert!(!engine.retune(&bf16).unwrap());
        assert_eq!(run_reuse(&mut engine, &prompt, 3), exact_toks);
    }
}

#[test]
fn inflight_batch_coalesce() {
    let (g, w) = toy_decoder(4, 128, 41);
    let make = |rows: usize, extra: Option<&str>| {
        let mut shape = Knobs::default();
        shape.parse("batch:prefill_rows=32").unwrap();
        shape.parse("coalesce:min_prefix=32").unwrap();
        if let Some(f) = extra {
            shape.parse(f).unwrap();
        }
        Recipe {
            kept: &kept::PAGED16,
            kept_rows: Some(rows),
            shape,
            ..Recipe::default()
        }
    };
    let (recipe, s) = (make(256, None), Settings::default());
    let shared: Vec<u32> = (0..52).map(|i| (i % 15) as u32 + 1).collect();
    let p0 = [shared.as_slice(), &[3u32; 12]].concat();
    let p1 = [shared.as_slice(), &[9u32; 12]].concat();
    let short = vec![2u32, 4, 6, 8];
    let cold: Vec<Vec<u32>> = [&p0, &p1, &short]
        .iter()
        .map(|p| gen_ids(&mut open_engine(&g, &w, 128, &recipe, &s), req(p, 3)))
        .collect();
    let record = |b: &mut Batch<'_>, tok: &[u32], max: usize| {
        let (tx, rx) = std::sync::mpsc::channel();
        b.submit(req(tok, max), Box::new(move |e| tx.send(e).is_ok()));
        rx
    };
    let done = |v: &[Event]| v.iter().any(|e| matches!(e, Event::Done(_)));
    // Simultaneous cold burst with unrelated short request behind follower.
    let mut eng = open_engine(&g, &w, 128, &recipe, &s);
    let mut batch = Batch::new(&mut eng, Box::new(Fair));
    batch.reuse();
    let rxs: Vec<_> = [&p0, &p1, &short]
        .iter()
        .map(|p| record(&mut batch, p, 3))
        .collect();
    // Step 1 admits leader and short, holding follower.
    assert!(batch.step().unwrap());
    let mut evs: Vec<Vec<Event>> = rxs.iter().map(|r| r.try_iter().collect()).collect();
    assert!(!collect_ids(&evs[2]).is_empty() && kept_k(&evs[1]).is_none());
    while batch.step().unwrap() {}
    for (ev, rx) in evs.iter_mut().zip(&rxs) {
        ev.extend(rx.try_iter());
    }
    assert_eq!(kept_k(&evs[1]), Some(48));
    assert_eq!(evs.iter().map(|e| collect_ids(e)).collect::<Vec<_>>(), cold);
    // Pre-cut leader preemption unblocks held follower cleanly.
    let mut eng = open_engine(&g, &w, 128, &make(128, Some("batch:rows=80")), &s);
    let mut batch = Batch::new(&mut eng, Box::new(Fair));
    batch.reuse();
    let dec = record(&mut batch, &[7u32; 64], 2);
    batch.submit(req(&p0, 3), Box::new(|_| true));
    let fol = record(&mut batch, &p1, 3);
    // Step 2 preempts p0 before the cut.
    assert!(batch.step().unwrap() && batch.step().unwrap());
    let mut fol_evs: Vec<Event> = fol.try_iter().collect();
    assert!(done(&dec.try_iter().collect::<Vec<_>>()));
    assert_eq!(
        (
            batch.running(),
            batch.totals().unwrap().pool.live_runs,
            kept_k(&fol_evs)
        ),
        (1, 0, None)
    );
    while batch.step().unwrap() {}
    fol_evs.extend(fol.try_iter());
    assert_eq!(collect_ids(&fol_evs), cold[1]);
    // Context retirement re-admits a queued follower.
    let mut eng = open_engine(&g, &w, 128, &make(128, Some("batch:rows=32")), &s);
    let mut batch = Batch::new(&mut eng, Box::new(Fair));
    batch.reuse();
    let full0: Vec<u32> = (0..128).map(|i| (i % 15) as u32 + 1).collect();
    let mut full1 = full0.clone();
    full1[100] = 16;
    batch.submit(req(&full0, 2), Box::new(|_| true));
    let ctx_rx = record(&mut batch, &full1, 2);
    while batch.step().unwrap() {}
    assert!(done(&ctx_rx.try_iter().collect::<Vec<_>>()));
    // Leader abort unblocks held follower cleanly.
    let mut eng = open_engine(&g, &w, 128, &recipe, &s);
    let mut batch = Batch::new(&mut eng, Box::new(Fair));
    batch.reuse();
    batch.submit(req(&p0, 4), Box::new(|e| !matches!(e, Event::Token(_))));
    let abort_rx = record(&mut batch, &p1, 3);
    while batch.step().unwrap() {}
    assert_eq!(
        collect_ids(&abort_rx.try_iter().collect::<Vec<_>>()),
        cold[1]
    );
}

#[test]
fn place_split_threshold() {
    use tessera_graph::{Op, PathSeg, Placement, Row as GraphRow, Stage};
    let mut cfg = mla::Config::glm53(4, 16);
    cfg.stack.layers = 1;
    cfg.dense_layers = 1;
    let g = mla::stepper::<mla::RotatedMoe>(&cfg);
    let (place, pins, wires) = (two_place(false), Pins::all(F32_FORM), Wires::default());
    let ag = Op::Row(GraphRow(vec![Stage::AllGather]));
    let is_kv_a = |p: &[PathSeg]| matches!(p.last(), Some(PathSeg::Field(s)) if s == "kv_a");
    let mut device = Device::default();
    let def = place.split(&g, (&pins, &wires, &device)).unwrap();
    let knob = "shard:min_gather_elems=4000000";
    device.knobs.parse(knob).unwrap();
    let rep = place.split(&g, (&pins, &wires, &device)).unwrap();
    let def_w = def.weights.iter().find(|w| is_kv_a(&w.path)).unwrap();
    let rep_w = rep.weights.iter().find(|w| is_kv_a(&w.path)).unwrap();
    assert!(matches!(
        def_w.ty.placement,
        Placement::Split { axis: 0, .. }
    ));
    assert_eq!(rep_w.ty.placement, Placement::Replicated);
    assert_eq!(
        def.nodes.iter().filter(|n| n.op == ag).count(),
        rep.nodes.iter().filter(|n| n.op == ag).count() + 1
    );
}

fn mem_cfg(memory: Memory) -> Settings {
    Settings {
        memory,
        ..host_settings()
    }
}

/// One of two ranks: its weights and most need.
fn sized(
    (g, r): (&Graph, &Recipe),
    (context, memory): (usize, Memory),
    moe_tp: bool,
) -> (u64, u64) {
    let guard = sizer::sizing();
    let [[s0, s1], [c0, c1]] = loopback_links();
    let cfg = mem_cfg(memory);
    let mk = |s, c| {
        let place = two_place(moe_tp);
        Engine::open_ranked(g.clone(), context, (r, &cfg), place, s, Box::new(c)).unwrap()
    };
    let (_e0, _e1) = (mk(s0, c0), mk(s1, c1));
    let s = guard.sized();
    let weights = s.weights / 2;
    (weights, weights + s.kept / 2 + s.scratch / 2 + s.largest)
}

/// Memory that `fits`, and at most `step` less, too little.
fn edge(mut hi: u64, step: u64, fits: impl Fn(u64) -> bool) -> (u64, u64) {
    let mut lo = 0;
    assert!(fits(hi));
    while hi - lo > step {
        let mid = lo + (hi - lo) / 2;
        if fits(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    (hi, lo)
}

#[test]
fn stage_owned_budget() {
    let mut cfg = mla::Config::glm53_small();
    cfg.stack.layers = 2;
    cfg.stack.max_context = 4096;
    let g = mla::stepper::<mla::RotatedMoe>(&cfg);
    let mut r = Recipe::default();
    r.shape.set("ranks:own_rows", 4).unwrap();
    r.shape.set("batch:rows", 4).unwrap();
    let open = |context, memory| sized((&g, &r), (context, memory), false);
    let (staged, need_16) = open(16, Memory::Off);
    let (skipped, _) = open(16, Memory::Bytes(1));
    assert!(staged > skipped);
    let holds = |bytes| open(16, Memory::Bytes(bytes)).0 == staged;
    let (hi, tight) = edge(need_16 + 64 * 1024 * 1024, 32 * 1024, holds);
    assert_eq!(open(16, Memory::Bytes(hi)).0, staged);
    assert_eq!(open(4096, Memory::Bytes(hi)).0, skipped);
    assert_eq!(open(16, Memory::Bytes(tight)).0, skipped);
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (g1, r1) = (g.clone(), r.clone());
    let peer = std::thread::spawn(move || {
        open_ready(
            g1,
            [s1, c1],
            (16, &r1, &mem_cfg(Memory::Bytes(tight))),
            (5, false),
        )
        .follow()
        .unwrap();
    });
    let mut e0 = open_ready(
        g.clone(),
        [s0, c0],
        (16, &r, &mem_cfg(Memory::Off)),
        (5, false),
    );
    let rows: Vec<_> = (0..4u32).map(|p| row(0, p + 1, p)).collect();
    assert!(!e0.last_logits(&rows).unwrap().0.is_empty());
    e0.dismiss().unwrap();
    peer.join().unwrap();
}

/// One card short of room leaves all ranks whole attention.
#[test]
fn stage_owned_short() {
    let mut c = mistral5::Config::mistral5_small();
    (c.stack.ffn, c.routed_hidden) = (512, 64);
    (c.shared_ffn, c.dense_ffn) = (1024, 1024);
    let g = mistral5::stepper::<mistral5::Moe>(&c);
    let recipe = |shared, turn| {
        let mut r = Recipe::default();
        for (knob, value) in [
            ("ranks:own_rows", 4),
            ("batch:rows", 4),
            ("shard:own_narrow", 1),
            ("shard:own_shared", shared),
            ("shard:own_turn", turn),
        ] {
            r.shape.set(knob, value).unwrap();
        }
        r
    };
    let (all, attention) = (recipe(2, 1), recipe(0, 0));
    let open = |r: &Recipe, memory| sized((&g, r), (16, memory), true);
    let (most, need) = open(&all, Memory::Off);
    let (some, _) = open(&attention, Memory::Off);
    let (none, _) = open(&all, Memory::Bytes(1));
    assert!(most > some && some > none, "{most} {some} {none}");
    let holds = |bytes| open(&all, Memory::Bytes(bytes)).0 == most;
    // Attention alone needs less by `most - some`.
    let (_, tight) = edge(need + 64 * 1024 * 1024, (most - some) / 2, holds);
    assert_eq!(open(&all, Memory::Bytes(tight)).0, some);
    // Rank 1 is short. Both must run the same steps.
    let run = |r: &Recipe, memory: [Memory; 2]| {
        let [[s0, s1], [c0, c1]] = loopback_links();
        let (g1, r1, m1) = (g.clone(), r.clone(), mem_cfg(memory[1]));
        let peer = std::thread::spawn(move || {
            let mut e = open_ready(g1, [s1, c1], (16, &r1, &m1), (5, true));
            e.follow().unwrap();
            e.bytes()
        });
        let m0 = mem_cfg(memory[0]);
        let mut e = open_ready(g.clone(), [s0, c0], (16, r, &m0), (5, true));
        let rows: Vec<_> = (0..8u32).map(|p| row(0, p + 1, p)).collect();
        let logits = e.last_logits(&rows).unwrap().0;
        e.dismiss().unwrap();
        (logits, e.bytes(), peer.join().unwrap())
    };
    let short = run(&all, [Memory::Off, Memory::Bytes(tight)]);
    assert_eq!(short, run(&attention, [Memory::Off; 2]));
}

/// Errors of two ranks that refuse each other.
fn refusals([a, b]: [(Graph, Recipe); 2]) -> [String; 2] {
    let [[s0, s1], [c0, c1]] = loopback_links();
    let refuse = |(g, r): (Graph, Recipe), s, c| {
        let rules = (&r, &host_settings());
        let mut e = Engine::open_ranked(g, 16, rules, two_place(false), s, Box::new(c)).unwrap();
        e.ready().unwrap_err().to_string()
    };
    let peer = std::thread::spawn(move || refuse(b, s1, c1));
    [refuse(a, s0, c0), peer.join().unwrap()]
}

#[test]
fn ready_rejects_guard_mismatch() {
    use tessera_engine::ds41::{Config, Moe, NonBosGuard, stepper};
    use tessera_graph::Parts;
    use tessera_graph_passes::{MoeShard, shard_with};

    let base = Config::ds41_small();
    let guarded = |expert| Config {
        non_bos_guard: Some(NonBosGuard {
            bos_token: 0,
            layers: vec![(1, vec![expert])],
        }),
        ..base.clone()
    };
    let (g_e0, g_e7) = (guarded(0), guarded(7));
    let parts = Parts::even(2);
    let any = |_: u32, _: &[usize], _: usize, _: usize| true;
    let shard =
        |c: &Config| shard_with(&stepper::<Moe>(c), &parts, &any, MoeShard::Tp, 200_000_000);
    for pair in [[&base, &g_e0], [&g_e0, &g_e7]] {
        let ranks = pair.map(|c| (shard(c).unwrap().graph, Recipe::default()));
        for err in refusals(ranks) {
            assert!(err.contains("router guard configuration differs"), "{err}");
        }
    }
}

/// Ranks that would exchange differently stop and name the setting.
#[test]
fn ready_names_setting() {
    let g = mla::stepper::<mla::RotatedMoe>(&mla::Config::glm53_small());
    let with = |knob: &str, value| {
        let mut r = Recipe::default();
        r.shape.set(knob, value).unwrap();
        (g.clone(), r)
    };
    for (knob, values) in [
        ("shard:own_turn", [1, 0]),
        ("shard:own_shared", [2, 3]),
        ("shard:whole_prefix", [0, 1]),
        ("scratch:pause_rows", [128, 0]),
        ("spec:last_rows", [16, 64]),
        ("spec:prefill_slices", [1, 7]),
        ("spec:slice_ms", [0, 30]),
    ] {
        for err in refusals(values.map(|v| with(knob, v))) {
            let want = format!(
                "{knob} is {} on rank 0 and {} on rank 1",
                values[0], values[1]
            );
            assert!(err.contains(&want), "{err}");
        }
    }
}

#[test]
fn retune_host_idle() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
    use tessera_engine::testing::set_test_arch;
    use tessera_engine::{Batch, Event, Fair, PleConfig, PleRowFormat, PleStore, Request};
    use tessera_testkit::Scratch;

    let dir = Scratch::new("retune-host-idle");
    let mut cfg = mla::Config::glm53_small();
    (cfg.stack.max_context, cfg.stack.ffn) = (64, 512);
    let g = mla::stepper_host_embed::<mla::RotatedMoe>(&cfg);
    let w = float_weights(&g, 83);
    let (vocab, dim) = (64usize, 128usize);
    let raw: Vec<u8> = (0..vocab * dim)
        .flat_map(|i| {
            let v = (((i * 17 + 3) % 191) as f32 - 95.0) * 0.015625;
            tessera_graph::Bf16::from(v).0.to_le_bytes()
        })
        .collect();
    let path = dir.join("embed.bf16");
    std::fs::write(&path, &raw).unwrap();
    let ple_cfg = PleConfig::direct(path, 0, PleRowFormat::Bf16, vocab, dim, 64);

    let [off, on] = [0, 1].map(|value| {
        let mut r = Recipe::default();
        r.shape.set("rank_rounds:one_prep", value).unwrap();
        r.shape.set("answers:defer", value).unwrap();
        r
    });

    let mut eng = Engine::open(g.clone(), 64, &off, &host_settings()).unwrap();
    eng.load(&w).unwrap();
    set_test_arch(&mut eng, "0xe223");
    eng.set_ple(PleStore::open(ple_cfg.clone()).unwrap());
    let (flushes, deferred) = (
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicBool::new(false)),
    );
    let (f_cb, d_cb) = (flushes.clone(), deferred.clone());
    eng.attach_answers(
        Arc::new(move || {
            f_cb.fetch_add(1, Relaxed);
        }),
        Arc::new(move |v| d_cb.store(v, Relaxed)),
    );
    assert!(!eng.one_prep_knob() && !eng.defers_answers());
    assert!(!deferred.load(Relaxed));

    let rows: Vec<Row> = (0..8)
        .map(|i| row(0, ((i * 5 + 2) % vocab) as u32, i as u32))
        .collect();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let want = bits(&eng.last_logits(&rows).unwrap().0);

    // Live retune and set_knobs toggle both knobs on 0xe223.
    assert!(eng.retune(&on).unwrap());
    assert!(eng.one_prep_knob() && eng.defers_answers());
    assert!(deferred.load(Relaxed));
    assert_eq!(bits(&eng.last_logits(&rows).unwrap().0), want);
    assert!(eng.retune(&off).unwrap());
    assert!(!eng.one_prep_knob() && !eng.defers_answers());
    assert!(!deferred.load(Relaxed));
    assert_eq!(bits(&eng.last_logits(&rows).unwrap().0), want);

    eng.set_knobs(&on.shape);
    assert!(eng.one_prep_knob() && eng.defers_answers());
    assert!(deferred.load(Relaxed));
    let before = flushes.load(Relaxed);
    {
        let mut batch = Batch::new(&mut eng, Box::new(Fair));
        let req = Request {
            tokens: vec![1, 2, 3],
            max_tokens: 2,
            ..Request::default()
        };
        let got = Arc::new(AtomicUsize::new(0));
        let g2 = got.clone();
        batch.submit(
            req,
            Box::new(move |e| {
                if matches!(e, Event::Token(_)) {
                    g2.fetch_add(1, Relaxed);
                }
                true
            }),
        );
        while batch.step().unwrap() {}
        assert_eq!(got.load(Relaxed), 2);
    }
    assert!(flushes.load(Relaxed) > before);
    let f_off = flushes.load(Relaxed);
    eng.set_knobs(&off.shape);
    assert!(!eng.one_prep_knob() && !eng.defers_answers());
    assert!(!deferred.load(Relaxed) && flushes.load(Relaxed) > f_off);
    // Both are on by default there.
    eng.set_knobs(&Recipe::default().shape);
    assert!(eng.one_prep_knob() && eng.defers_answers());

    // Non-0xe223 keeps both knobs inactive.
    let mut non_xe = Engine::open(g, 64, &off, &host_settings()).unwrap();
    non_xe.load(&w).unwrap();
    set_test_arch(&mut non_xe, "sm_90");
    non_xe.set_ple(PleStore::open(ple_cfg).unwrap());
    assert!(non_xe.retune(&on).unwrap());
    assert!(!non_xe.one_prep_knob() && !non_xe.defers_answers());
    non_xe.set_knobs(&on.shape);
    assert!(!non_xe.one_prep_knob() && !non_xe.defers_answers());
}
