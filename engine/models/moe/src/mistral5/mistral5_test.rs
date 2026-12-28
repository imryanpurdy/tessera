use super::{
    BiasSpace, Config, FLASH_PATTERN, FfnKind, MixerKind, Moe, NANO_PATTERN, RotatedMoe,
    parse_pattern, program, stepper, stepper_host_embed,
};
use tessera_graph::{
    Composite, DType, EntryKind, Op, Parts, PathSeg, Placement, Role, Row, Stage, verify,
};
use tessera_graph_passes::{
    MoeShard, coalesce_moe_sums, own_columns, shard_mode, shard_with, whole_prefixes,
};
use tessera_interp::{Store, Tensor as T, run, run_kept, run_parts};
use tessera_testkit::{Noise, weights};

#[test]
fn parses_layer_patterns() {
    let nano = parse_pattern(NANO_PATTERN, None).unwrap();
    assert_eq!(nano.len(), 40);
    assert_eq!(
        nano.iter().filter(|b| b.mixer == MixerKind::Gdp).count(),
        32
    );
    assert_eq!(
        nano.iter()
            .filter(|b| b.mixer == MixerKind::SparseMqa)
            .count(),
        8
    );
    let dense: Vec<usize> = nano
        .iter()
        .filter(|b| b.ffn == FfnKind::Dense)
        .map(|b| b.ffn_sub.unwrap())
        .collect();
    assert_eq!(dense, [1, 3, 69, 71]);
    assert_eq!(nano.iter().filter(|b| b.ffn == FfnKind::Moe).count(), 28);

    let flash = parse_pattern(FLASH_PATTERN, None).unwrap();
    assert_eq!(flash.len(), 52);
    assert_eq!(
        flash.iter().filter(|b| b.mixer == MixerKind::Gdp).count(),
        40
    );
    assert_eq!(
        flash
            .iter()
            .filter(|b| b.mixer == MixerKind::SparseMqa)
            .count(),
        12
    );
    assert_eq!(flash.iter().filter(|b| b.ffn == FfnKind::Dense).count(), 4);
    assert_eq!(flash.iter().filter(|b| b.ffn == FfnKind::Moe).count(), 36);
}

fn check_forward_step_parity<R: super::Routed>(c: &Config) {
    let fwd = program::<R>(c);
    let stp = stepper::<R>(c);
    verify(&fwd).unwrap();
    verify(&stp).unwrap();
    let ws = weights(&fwd, &mut Noise(7));
    let seqs = c.stack.max_seqs as usize;
    let ctx = 6usize;
    let mut tok_vals = vec![0u32; seqs * ctx];
    let mut pos_vals = vec![0u32; seqs * ctx];
    for s in 0..seqs {
        for t in 0..ctx {
            tok_vals[s * ctx + t] = ((s * 7 + t * 5 + 3) % c.stack.vocab as usize) as u32;
            pos_vals[s * ctx + t] = t as u32;
        }
    }
    let f_out = run(
        &fwd,
        &ws,
        0,
        &[
            T::u32(vec![seqs, ctx], tok_vals.clone()),
            T::u32(vec![seqs, ctx], pos_vals),
        ],
    )
    .unwrap();
    let f_logits = f_out[0].floats().unwrap();
    let vocab = c.stack.vocab as usize;

    let mut store = Store::default();
    let pre = 4usize;
    let mut max_diff = 0.0f32;
    let step_at = |store: &mut Store, range: std::ops::Range<usize>| {
        let len = range.len();
        let mut ts = Vec::with_capacity(seqs * len);
        let mut ps = Vec::with_capacity(seqs * len);
        let mut sl = Vec::with_capacity(seqs * len);
        for s in 0..seqs {
            for t in range.clone() {
                ts.push(tok_vals[s * ctx + t]);
                ps.push(t as u32);
                sl.push(s as u32);
            }
        }
        let n = ts.len();
        run_kept(
            &stp,
            &ws,
            store,
            0,
            &[
                T::u32(vec![n], ts),
                T::u32(vec![n], ps),
                T::u32(vec![n], sl),
            ],
        )
        .unwrap()
    };
    for range in [0..pre, pre..pre + 1, pre + 1..ctx] {
        let len = range.len();
        let outs = step_at(&mut store, range.clone());
        let s_logits = outs[1].floats().unwrap();
        for s in 0..seqs {
            for (k, t) in range.clone().enumerate() {
                let f_row = &f_logits[(s * ctx + t) * vocab..][..vocab];
                let s_row = &s_logits[(s * len + k) * vocab..][..vocab];
                for (&a, &b) in f_row.iter().zip(s_row) {
                    max_diff = max_diff.max((a - b).abs());
                }
            }
        }
    }
    assert!(max_diff < 1e-4, "forward vs step max_diff={max_diff:.3e}");
}

#[test]
fn forward_step_parity() {
    let nano = Config::mistral5_small();
    check_forward_step_parity::<Moe>(&nano);
    check_forward_step_parity::<RotatedMoe>(&nano);

    let mut flash = Config::mistral5_small();
    flash.bias_space = BiasSpace::Logit;
    flash.gdp.decay_lower = Some(-20.0);
    check_forward_step_parity::<Moe>(&flash);
}

#[test]
fn host_embed_parity() {
    let mut c = Config::mistral5_small();
    c.stack.taps = vec![1, 4, 5];
    let u = |v: &[u32]| T::u32(vec![v.len()], v.to_vec());
    for [d, g] in [
        [stepper::<Moe>(&c), stepper_host_embed::<Moe>(&c)],
        [
            stepper::<RotatedMoe>(&c),
            stepper_host_embed::<RotatedMoe>(&c),
        ],
    ] {
        assert!(verify(&g).is_ok() && g.weights.len() + 1 == d.weights.len());
        let ws = weights(&d, &mut Noise(11));
        let (mut st, e): ([Store; 2], _) = (Default::default(), ws[0].floats().unwrap());
        let hid = c.stack.hidden as usize;
        for (tok, pos) in [(&[3u32, 17, 5][..], &[0u32, 1, 2][..]), (&[42], &[3])] {
            let (t, p, s) = (u(tok), u(pos), u(&vec![0; tok.len()]));
            let r = tok.iter().flat_map(|&i| &e[i as usize * hid..][..hid]);
            let ple = T::f32(vec![tok.len(), hid], r.copied().collect());
            let od = run_kept(&d, &ws, &mut st[0], 0, &[t.clone(), p.clone(), s.clone()]).unwrap();
            let oh = run_kept(&g, &ws[1..], &mut st[1], 0, &[t, p, s, ple]).unwrap();
            assert!(oh.len() == 3 && oh.iter().zip(&od).all(|(a, b)| a.bytes() == b.bytes()));
        }
    }
}

#[test]
fn shards_tp2_tp4() {
    let mut c = Config::mistral5_small();
    c.stack.ffn = 512;
    let g = program::<Moe>(&c);
    let ws = weights(&g, &mut Noise(19));
    let toks = T::u32(vec![1, 4], vec![1, 4, 2, 7]);
    let pos = T::u32(vec![1, 4], vec![0, 1, 2, 3]);
    let want = run(&g, &ws, 0, &[toks.clone(), pos.clone()]).unwrap();
    let place = |sg: &tessera_graph::Graph, path: &str| {
        sg.weights
            .iter()
            .find(|w| PathSeg::dotted(&w.path) == path)
            .unwrap()
            .ty
            .placement
    };
    for ranks in [2usize, 4] {
        let parts = Parts::even(ranks);
        for mode in [MoeShard::Ep, MoeShard::Tp] {
            let sh = shard_mode(&g, &parts, &|_, _, _, _| true, mode).unwrap();
            verify(&sh.graph).unwrap();
            assert_eq!(place(&sh.graph, "layers.0.gdp.wq"), Placement::split(0));
            assert_eq!(place(&sh.graph, "layers.0.gdp.wo"), Placement::split(1));
            assert_eq!(place(&sh.graph, "layers.0.gdp.o_norm"), Placement::split(0));
            assert_eq!(place(&sh.graph, "layers.2.mqa.wq"), Placement::split(0));
            assert_eq!(place(&sh.graph, "layers.2.mqa.wk"), Placement::Replicated);
            assert_eq!(place(&sh.graph, "layers.2.mqa.wo"), Placement::split(1));
            assert_eq!(place(&sh.graph, "layers.0.dense.w1"), Placement::split(0));
            let got = run_parts(&sh.graph, &ws, 0, &[toks.clone(), pos.clone()], &parts).unwrap();
            let diff = got[0]
                .floats()
                .unwrap()
                .iter()
                .zip(want[0].floats().unwrap())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diff < 1e-4, "ranks={ranks} mode={mode:?} diff={diff:.3e}");
        }
    }
}

#[test]
fn flash_tp4_coalesce() {
    let g = stepper::<Moe>(&Config::flash(1, 4096));
    let is_live = |gr: &tessera_graph::Graph, id: u32| {
        let nid = tessera_graph::NodeId(id);
        gr.nodes.iter().any(|n| n.args.contains(&nid))
            || gr
                .entries
                .iter()
                .flat_map(|e| &e.outputs)
                .any(|o| o.node == nid)
            || gr
                .regions
                .iter()
                .flat_map(|r| &r.outputs)
                .any(|&o| o == nid)
    };
    let live_moe_ars = |gr: &tessera_graph::Graph| -> Vec<usize> {
        let is_ar = |id: u32| {
            gr.nodes[id as usize].op == Op::Row(Row(vec![Stage::AllReduce])) && is_live(gr, id)
        };
        gr.regions
            .iter()
            .filter(|r| r.kind == Composite::Moe)
            .map(|r| (r.start.0..r.end.0).filter(|&i| is_ar(i)).count())
            .collect()
    };
    for mode in [MoeShard::Tp, MoeShard::Ep] {
        let sh = shard_mode(&g, &Parts::even(4), &|_, _, _, _| true, mode)
            .unwrap()
            .graph
            .wired(DType::F32);
        verify(&sh).unwrap();
        let up = sh
            .weights
            .iter()
            .find(|w| PathSeg::dotted(&w.path).ends_with(".moe.up_proj"))
            .unwrap();
        assert_eq!(up.ty.placement, Placement::split(1), "mode={mode:?}");
        // Merged up_proj + shared leaves only ar_latent live in Moe.
        assert_eq!(live_moe_ars(&sh), vec![1; 36], "mode={mode:?}");
        let coal = coalesce_moe_sums(&sh, 4);
        verify(&coal).unwrap();
        assert_eq!(live_moe_ars(&coal), vec![1; 36], "mode={mode:?}");
    }
}

#[test]
fn tree_verify_graphs() {
    use tessera_graph::{EntryKind, Role, trim};
    let at = |g: &tessera_graph::Graph, role: Role| {
        g.entries
            .iter()
            .position(|e| e.kind == EntryKind::Step && e.inputs.iter().any(|p| p.role == role))
            .unwrap()
    };
    let parts = Parts::even(2);
    for (taps, host) in [(vec![], false), (vec![1, 4], false), (vec![1, 4], true)] {
        let mut c = Config::mistral5_small();
        (c.stack.taps, c.tree_verify) = (taps, true);
        let build = |g: tessera_graph::Graph| {
            verify(&g).unwrap();
            let (tree_at, comp_at) = (at(&g, Role::TreeMeta), at(&g, Role::CompactSrc));
            assert_eq!(at(&g, Role::TreeParents), tree_at);
            assert!(tree_at > 0 && comp_at > tree_at);
            let tr = trim(&trim(&g, 0).unwrap(), tree_at).unwrap();
            for mode in [MoeShard::Tp, MoeShard::Ep] {
                let sh = shard_mode(&tr, &parts, &|_, _, _, _| true, mode).unwrap();
                verify(&sh.graph).unwrap();
            }
        };
        if host {
            build(stepper_host_embed::<Moe>(&c));
            build(stepper_host_embed::<RotatedMoe>(&c));
        } else {
            build(stepper::<Moe>(&c));
            build(stepper::<RotatedMoe>(&c));
        }
    }
}

/// Nano's head splits by rows once drafts read it whole.
#[test]
fn whole_prefix_rows() {
    let mut c = Config::nano(16, 4096);
    c.stack.taps = vec![super::mtp_tap_layer(&c)];
    let g = stepper::<Moe>(&c);
    let whole = whole_prefixes(&g).unwrap();
    assert_eq!(whole_prefixes(&whole).unwrap(), whole);
    let sums = |g: &tessera_graph::Graph| {
        let sh = shard_mode(g, &Parts::even(4), &|_, _, _, _| true, MoeShard::Tp).unwrap();
        let head = |w: &tessera_graph::Weight| PathSeg::dotted(&w.path) == "head";
        let at = sh.graph.weights.iter().position(head).unwrap();
        let by_head = |n: &tessera_graph::Node| {
            n.op == Op::Matmul && sh.graph.node(n.args[1]).op == Op::Weight(at as u32)
        };
        let sum = |n: &&tessera_graph::Node| n.op == Op::Row(Row(vec![Stage::AllReduce]));
        let mut all = sh.graph.nodes.iter().filter(sum);
        let summed = all.any(|n| by_head(sh.graph.node(n.args[0])));
        (sh.graph.weights[at].ty.placement, summed)
    };
    assert_eq!(sums(&g), (Placement::split(1), true));
    assert_eq!(sums(&whole), (Placement::split(0), false));
}

/// Draft heads split by rows return each rank's logits too.
#[test]
fn own_draft_columns() {
    let mut c = Config::nano(16, 4096);
    c.stack.taps = vec![super::mtp_tap_layer(&c)];
    let g = stepper::<Moe>(&c);
    let own = |g: &tessera_graph::Graph| {
        let sh = shard_mode(g, &Parts::even(4), &|_, _, _, _| true, MoeShard::Tp).unwrap();
        let owned = own_columns(&sh.graph, EntryKind::Forward).unwrap();
        let mut outputs = owned.entries.iter().flat_map(|e| &e.outputs);
        let own = outputs.find(|o| o.role == Role::OwnLogits);
        let head = owned.entries[1].outputs.last();
        assert!(own.is_none() || own == head);
        own.map(|o| {
            (
                owned.node(o.node).op.clone(),
                owned.node(o.node).ty.placement,
            )
        })
    };
    // A head split over its inputs has no such part.
    assert_eq!(own(&g), None);
    let whole = whole_prefixes(&g).unwrap();
    assert_eq!(own(&whole), Some((Op::Matmul, Placement::split(1))));
}

/// Drafts read the head's copy, steps the head itself.
#[test]
fn drafts_read_copy() {
    let mut c = Config::nano(16, 4096);
    c.stack.taps = vec![super::mtp_tap_layer(&c)];
    // The head behind each entry's own columns, and its rows.
    let read = |c: &Config| {
        let g = whole_prefixes(&stepper::<Moe>(c)).unwrap();
        let sh = shard_mode(&g, &Parts::even(4), &|_, _, _, _| true, MoeShard::Tp).unwrap();
        let g = own_columns(&sh.graph, EntryKind::Step).unwrap();
        let g = own_columns(&g, EntryKind::Forward).unwrap();
        let outputs = g.entries.iter().flat_map(|e| &e.outputs);
        let own = outputs.filter(|o| o.role == Role::OwnLogits);
        let head = |o: &tessera_graph::Output| {
            let head = g.node(g.node(o.node).args[1]);
            let Op::Weight(at) = head.op else {
                panic!("logits without a head");
            };
            let rows = head.ty.shape.0[0].value(&g.dims, &|_| None).unwrap();
            (PathSeg::dotted(&g.weights[at as usize].path), rows)
        };
        own.map(head).collect::<Vec<_>>()
    };
    let (all, half) = (c.stack.vocab, c.stack.vocab / 2);
    let head = |name: &str, rows| (name.to_string(), rows);
    let whole = head("head", all);
    assert_eq!(read(&c), [whole.clone(), whole.clone()]);
    c.draft_rows = Some(all);
    assert_eq!(read(&c), [whole.clone(), head("draft_head", all)]);
    // A shorter copy leaves both entries on the head.
    c.draft_rows = Some(half);
    let short = head("draft_head", half);
    assert_eq!(read(&c), [whole.clone(), whole, short]);
    // Without taps nothing drafts from this graph.
    c.stack.taps.clear();
    let copy = |w: &tessera_graph::Weight| PathSeg::dotted(&w.path) == "draft_head";
    assert!(!stepper::<Moe>(&c).weights.iter().any(copy));
}

/// Drafts name the lowest of equal ids on either head.
#[test]
fn whole_prefix_ids() {
    let mut c = Config::mistral5_small();
    c.stack.taps = vec![super::mtp_tap_layer(&c)];
    let g = stepper::<Moe>(&c);
    let whole = whole_prefixes(&g).unwrap();
    // Small integers sum exactly. Each part holds equal head rows.
    let mut noise = Noise(23);
    let mut ints = || -> Vec<f32> {
        let draws = (0..16 * 128).map(|_| (noise.draw() * 2.0).round());
        draws.collect()
    };
    let mut ws = weights(&g, &mut Noise(29));
    let head = |w: &tessera_graph::Weight| PathSeg::dotted(&w.path) == "head";
    let at = g.weights.iter().position(head).unwrap();
    ws[at] = T::f32(vec![64, 128], ints().repeat(4));
    let hidden = [T::f32(vec![16, 128], ints())];
    let want = run(&whole, &ws, 1, &hidden).unwrap();
    let ids = want[0].view().to_u32().unwrap();
    assert!(ids.iter().all(|&id| id < 16), "{ids:?}");
    for ranks in [2usize, 4] {
        let parts = Parts::even(ranks);
        for g in [&g, &whole] {
            let sh = shard_with(g, &parts, &|_, _, _, _| true, MoeShard::Tp, 1).unwrap();
            let got = run_parts(&sh.graph, &ws, 1, &hidden, &parts).unwrap();
            assert_eq!(got, want, "{ranks} ranks");
        }
    }
}
