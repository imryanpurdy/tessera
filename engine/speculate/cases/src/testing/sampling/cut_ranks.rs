//! Drafted batches answer as plain, however rows are read.

use super::super::drive::Many;
use super::super::guided::SpanGuide;
use super::super::helpers::{open_mtp_pair, ranks, tight_paged};
use super::super::tp_host_kv::cuts::{EARLY, HostCut, behind_bit, cut_runner, width_bit};
use super::super::{ids_of, mla_cfg, run_all, run_each};
use super::seeded::card;
use std::sync::atomic::Ordering;
use tessera_engine::graph::Weight;
use tessera_engine::testing::{gen_events, host_settings, open_target, req};
use tessera_engine::{Allowed, Event, Graph, PathSeg, Recipe, Request, Sampling, Steps};
use tessera_engine_hooks::{Hooks, ThinkLimit, ThinkPhase, TokenSeq};
use tessera_models::{mistral5, mla, mtp};
use tessera_speculate::BatchMtp;
use tessera_testkit::{Noise, weights};

pub(super) const SEEDS: (u64, u64) = (31, 37);
/// Requests that need whole rows: nucleus alone, and log-probs.
const WHOLE: usize = 2;
/// Wide enough for a cut's lanes, with a tail.
const VOCAB: usize = 320;
/// Rows of a shorter head for drafts.
const SHORT: usize = 128;

/// A target and its MTP drafter.
pub(super) fn pair(slots: u64, ctx: usize) -> (Graph, Graph) {
    let mut t = mla_cfg(true, 16);
    (t.stack.steps, t.stack.vocab) = (Steps::Masked, VOCAB as u64);
    (t.stack.max_seqs, t.stack.max_context) = (slots, ctx as u64);
    let m = mtp::config(&t, true);
    (mla::stepper::<mla::Moe>(&t), mtp::stepper::<mla::Moe>(&m))
}

/// A pair whose drafts read a prefix of the head.
pub(super) fn prefixed(slots: u64, ctx: usize) -> (Graph, Graph) {
    shortened(slots, ctx, None)
}

/// The same, with a head of `rows` rows for drafts.
fn shortened(slots: u64, ctx: usize, rows: Option<u64>) -> (Graph, Graph) {
    use mistral5::{Config, Moe, mtp_config, mtp_stepper, mtp_tap_layer, stepper};
    let mut t = Config::mistral5_small();
    t.draft_rows = rows;
    (t.stack.ffn, t.stack.vocab) = (512, VOCAB as u64);
    (t.stack.max_seqs, t.stack.max_context) = (slots, ctx as u64);
    t.stack.taps = vec![mtp_tap_layer(&t)];
    (stepper::<Moe>(&t), mtp_stepper::<Moe>(&mtp_config(&t)))
}

/// Lets the model think for `budget` tokens.
fn think(mut r: Request, budget: u32) -> Request {
    let (open, close) = (TokenSeq::one(5), TokenSeq::one(6));
    r.think = Some(ThinkLimit {
        open,
        close,
        budget,
        inside: true,
    });
    r.think_phase = Some(ThinkPhase {
        open,
        close,
        inside: true,
    });
    r
}

/// Masks each pick, with a forced span on the way.
fn guided(mut r: Request) -> Request {
    let masks = [0x5555_5555u32, 0xffff_fff3];
    let picks = (0..24).map(|i| Allowed::Bits(vec![masks[i % 2]; VOCAB / 32]));
    r.guide = Some(Box::new(SpanGuide {
        stage: 0,
        span: vec![2, 4],
        picks: picks.collect(),
        forkable: true,
    }));
    r
}

/// One request of each kind. The last `WHOLE` need whole rows.
fn asks(grammar: bool) -> Vec<Request> {
    let nano = |seed| Sampling {
        temperature: 1.0,
        min_p: 0.005,
        seed: Some(seed),
        ..Sampling::default()
    };
    let nucleus = |s: Sampling| Sampling { top_p: 0.9, ..s };
    let ask = |i: u32, sampling| Request {
        sampling,
        ..req(&[1 + i, 3, 5 + i, 2, 7], 14)
    };
    let mut all = vec![
        ask(0, card(1)),
        ask(1, nano(2)),
        ask(2, nucleus(nano(3))),
        think(ask(3, nano(4)), 3),
        think(ask(4, Sampling::default()), 3),
    ];
    if grammar {
        all[2] = guided(ask(2, nano(3)));
        all.push(guided(ask(5, card(5))));
    }
    let nucleus_alone = Sampling {
        min_p: 0.0,
        ..nucleus(nano(7))
    };
    all.push(ask(6, Sampling::default()));
    all.push(ask(7, nucleus_alone));
    all.push(Request {
        logprobs: Some(2),
        ..ask(8, nano(8))
    });
    all
}

/// The tokens and log-probs of each answer.
fn told(answers: &[Vec<Event>]) -> Vec<Vec<String>> {
    let kept = |e: &&Event| matches!(e, Event::Token(_) | Event::Logprob(_));
    let one = |a: &Vec<Event>| a.iter().filter(kept).map(|e| format!("{e:?}")).collect();
    answers.iter().map(one).collect()
}

/// Two ranks' answers. Rank 0 counts cut and whole rows.
fn run(grammar: bool, cuts: [HostCut; 2]) -> (Vec<Vec<Event>>, [usize; 3]) {
    let (paged, _, ctx) = tight_paged(64, 4);
    let (out, counts, _) = answers(&pair(9, ctx), (&paged, ctx), asks(grammar), cuts);
    (out, counts)
}

/// Plays requests one by one or all together.
type Play = fn(&mut dyn Many, Vec<Request>) -> Vec<Vec<Event>>;

/// A batch's answers, rank 0's counts and its draft prefix.
type Served = (Vec<Vec<Event>>, [usize; 3], Option<usize>);

/// All `asks` together over two ranks.
fn answers(
    graphs: &(Graph, Graph),
    at: (&Recipe, usize),
    asks: Vec<Request>,
    cuts: [HostCut; 2],
) -> Served {
    served(graphs, at, cuts, |b| run_all(b, asks))
}

/// Plays on rank 0, which rank 1 follows.
fn served(
    graphs: &(Graph, Graph),
    (recipe, ctx): (&Recipe, usize),
    cuts: [HostCut; 2],
    play: impl FnOnce(&mut dyn Many) -> Vec<Vec<Event>>,
) -> Served {
    let settings = host_settings();
    let short = |w: &Weight| PathSeg::dotted(&w.path) == "draft_head";
    let knob = |k: &str, n: &str| match (k, n) {
        ("spec", "exact_sampled") => Some(1),
        ("spec", _) => recipe.shape.get(k, n),
        _ => None,
    };
    let open = |rank: u32, sums, control| {
        let (tg, mg) = graphs.clone();
        let links = (Box::new(sums) as _, Box::new(control) as _);
        let (mut te, dr) = open_mtp_pair((tg, mg, ctx), (recipe, &settings), SEEDS, None, links);
        if graphs.0.weights.iter().any(short) {
            // All prompts, then every second token.
            let ids = (0..VOCAB as u32).filter(|i| *i < 16 || i % 2 == 1);
            te.set_draft_ids(ids.take(SHORT).collect()).unwrap();
        }
        let counts = cut_runner(&mut te, cuts[rank as usize]);
        (te, dr, counts)
    };
    let scored = matches!(knob("spec", "draft_mode"), Some(3 | 4));
    let (out, ()) = ranks(
        open,
        |(te, dr, counts)| {
            let batch = BatchMtp::new(te, dr, 3).unwrap();
            let mut batch = batch.with_knobs(knob).with_admit_headroom(0);
            assert_eq!(batch.cfg.spec_len.is_adaptive(), scored);
            let answers = play(&mut batch);
            drop(batch);
            te.dismiss().unwrap();
            let read = [0, 1, 2].map(|i| counts[i].load(Ordering::Relaxed));
            (answers, read, te.draft_vocab_cap())
        },
        |(te, dr, _)| {
            let batch = BatchMtp::new(te, dr, 3).unwrap();
            let mut batch = batch.with_knobs(knob).with_admit_headroom(0);
            batch.follow().unwrap();
        },
    );
    out
}

/// Ranks may cut or read whole. Tokens stay plain's.
pub fn cut_batches_alike() {
    ranks_alike(false);
}

/// The same, with grammar rows in the batch.
pub fn cut_grammars_alike() {
    ranks_alike(true);
}

/// Drafts answer as plain on a head split either way.
pub fn split_heads_alike() {
    let (paged, _, ctx) = tight_paged(64, 4);
    let graphs = prefixed(9, ctx);
    let float = weights(&graphs.0, &mut Noise(SEEDS.0));
    let mut plain = open_target(&graphs.0, &float, ctx, &host_settings());
    let alone = asks(false).into_iter();
    let alone: Vec<_> = alone.map(|r| gen_events(&mut plain, r)).collect();
    for (whole, cut, prefix) in [(0, HostCut::Off, Some(VOCAB)), (1, HostCut::On, None)] {
        let mut recipe = paged.clone();
        // Heads split by rows also draft from each rank's own.
        let own = format!("shard:own_drafts={whole}");
        let whole = format!("shard:whole_prefix={whole}");
        // Sums of a head split by inputs are BF16 otherwise.
        for knob in ["pick:exact=1", "shard:min_gather_elems=1", &whole, &own] {
            recipe.shape.parse(knob).unwrap();
        }
        let (got, [cuts, ..], cap) = answers(&graphs, (&recipe, ctx), asks(false), [cut, cut]);
        assert_eq!(ids_of(&got), ids_of(&alone), "{whole}");
        assert_eq!((cuts > 0, cap), (cut == HostCut::On, prefix));
    }
}

/// Drafts answer as plain where each rank picks for itself.
pub fn own_checks_alike() {
    use HostCut::{Fails, On, Wrong};
    let (mut recipe, _, ctx) = tight_paged(64, 4);
    for knob in ["min_gather_elems=1", "whole_prefix=1", "own_checks=1"] {
        recipe.shape.parse(&format!("shard:{knob}")).unwrap();
    }
    let graphs = prefixed(9, ctx);
    let float = weights(&graphs.0, &mut Noise(SEEDS.0));
    let mut plain = open_target(&graphs.0, &float, ctx, &host_settings());
    let asked = |greedy: bool| {
        let mut all = asks(false);
        all.truncate(all.len() - WHOLE + 1);
        // One answer needs whole rows for a while.
        all.last_mut().expect("a request").max_tokens = 4;
        all.retain(|r| !greedy || r.fast_greedy());
        all
    };
    for (greedy, cuts) in [
        (true, [On, On]),
        (false, [On, On]),
        (false, [On, Fails]),
        (false, [Wrong, Wrong]),
    ] {
        let alone = asked(greedy).into_iter();
        let alone: Vec<_> = alone.map(|r| gen_events(&mut plain, r)).collect();
        let (got, [cut, whole, widths], _) = answers(&graphs, (&recipe, ctx), asked(greedy), cuts);
        eprintln!("{cuts:?}: {cut} rows cut, {whole} whole");
        assert_eq!(ids_of(&got) == ids_of(&alone), cuts[0] == On, "{cuts:?}");
        assert!(cut > 0 && widths & width_bit(VOCAB / 2) > 0);
        // The cut waits for the check, not the host.
        assert!(widths & behind_bit(VOCAB / 2) > 0, "{cuts:?}: {widths:#b}");
    }
}

/// Drafts from a shorter head answer as plain.
pub fn short_heads_alike() {
    let (mut recipe, _, ctx) = tight_paged(64, 4);
    for knob in ["min_gather_elems=1", "whole_prefix=1", "own_drafts=1"] {
        recipe.shape.parse(&format!("shard:{knob}")).unwrap();
    }
    let graphs = shortened(9, ctx, Some(SHORT as u64));
    let float = weights(&graphs.0, &mut Noise(SEEDS.0));
    let mut plain = open_target(&graphs.0, &float, ctx, &host_settings());
    let alone = asks(false).into_iter();
    let alone: Vec<_> = alone.map(|r| gen_events(&mut plain, r)).collect();
    let cuts = [HostCut::On, HostCut::On];
    // Checks gather whole rows, or each rank picks for itself.
    for checks in [0, 1] {
        let (mut recipe, knob) = (recipe.clone(), format!("shard:own_checks={checks}"));
        recipe.shape.parse(&knob).unwrap();
        let (got, [.., widths], _) = answers(&graphs, (&recipe, ctx), asks(false), cuts);
        assert_eq!(ids_of(&got), ids_of(&alone), "{knob}");
        // Answers begin on the short head and leave it.
        let used = |rows: usize| widths & width_bit(rows / 2) > 0;
        assert!(used(SHORT) && used(VOCAB), "{widths:#b}");
        assert!(widths & EARLY > 0, "{knob}: no plan bound early");
    }
}

/// Answers whose drafts stop by scores, alone and together.
pub fn scored_drafts_alike() {
    let (mut recipe, _, ctx) = tight_paged(64, 4);
    for knob in [
        "shard:min_gather_elems=1",
        "shard:whole_prefix=1",
        "shard:own_drafts=1",
        "shard:own_checks=1",
        "spec:cal_prior=8000",
        "spec:lp_scale=800",
    ] {
        recipe.shape.parse(knob).unwrap();
    }
    let graphs = shortened(9, ctx, Some(SHORT as u64));
    let float = weights(&graphs.0, &mut Noise(SEEDS.0));
    let mut plain = open_target(&graphs.0, &float, ctx, &host_settings());
    // One sampled request, one with a grammar, one that thinks.
    let asked = || {
        let mut all = asks(true);
        all.truncate(5);
        all.remove(3);
        all.remove(1);
        all
    };
    let alone = asked().into_iter();
    let alone: Vec<_> = alone.map(|r| gen_events(&mut plain, r)).collect();
    let cuts = [HostCut::On, HostCut::On];
    let made = |e: &Event| match e {
        Event::Spec { drafted, .. } => *drafted,
        _ => 0,
    };
    for (mode, play) in [
        (3, run_each as Play),
        (4, run_each),
        (3, run_all),
        (4, run_all),
    ] {
        let (mut recipe, knob) = (recipe.clone(), format!("spec:draft_mode={mode}"));
        recipe.shape.parse(&knob).unwrap();
        let (got, ..) = served(&graphs, (&recipe, ctx), cuts, |b| play(b, asked()));
        assert_eq!(ids_of(&got), ids_of(&alone), "{knob}");
        let drafts: Vec<usize> = got.iter().map(|a| a.iter().map(made).sum()).collect();
        eprintln!("{knob}: {drafts:?} drafts");
        assert!(drafts.iter().any(|&d| d > 0), "{knob}");
    }
}

fn ranks_alike(grammar: bool) {
    use HostCut::{Fails, Off, On, Wrong};
    let (_, _, ctx) = tight_paged(64, 4);
    let (graph, _) = pair(9, ctx);
    let float = weights(&graph, &mut Noise(SEEDS.0));
    let mut plain = open_target(&graph, &float, ctx, &host_settings());
    let alone = asks(grammar).into_iter();
    let alone: Vec<_> = alone.map(|r| gen_events(&mut plain, r)).collect();
    let (whole, none) = run(grammar, [Off, Off]);
    assert_eq!((ids_of(&whole), none), (ids_of(&alone), [0; 3]));
    let want = told(&whole);
    for cuts in [[On, On], [On, Fails], [Fails, On], [On, Off]] {
        let (got, [cut, whole, _]) = run(grammar, cuts);
        eprintln!("{cuts:?}: {cut} rows cut, {whole} whole");
        assert_eq!(told(&got), want, "{cuts:?}");
        assert!(if cuts[0] == On { cut > whole } else { cut == 0 });
    }
    // Control: cuts that name wrong ids change each cut answer.
    let wrong = told(&run(grammar, [Wrong, Wrong]).0);
    let last = want.len() - WHOLE;
    assert!((0..last).all(|i| wrong[i] != want[i]), "wrong ids held");
    assert_eq!(wrong[last..], want[last..]);
}
