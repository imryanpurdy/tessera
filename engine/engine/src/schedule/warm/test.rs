//! Plans a start prepares for launches at every depth.

use crate::sample::{Sampler, Sampling};
use crate::testing::{host_settings, loopback_links, open_on, row, toy_decoder};
use crate::{Engine, Hooks, Recipe, Row};
use tessera_engine_hooks::Pick;
use tessera_models::mistral5;

/// Most rows of a round and of a prompt's end.
const MOST: u32 = 4;
const CONTEXT: usize = 8192;

/// Plans left to drafted checks and sampled prompt ends.
fn cold(e: &mut Engine) -> [usize; 2] {
    let prompts = [16, 4].map(|n| (n, true, n));
    let rounds = [1, 2, 3, 4, 8].map(|n| (n, false, 1));
    e.prebuild(prompts.into_iter().chain(rounds)).unwrap();
    let start = e.plans.len();
    let drawn = Sampling {
        temperature: 1.0,
        seed: Some(5),
        ..Sampling::default()
    };
    // Lone drafts, two streams of which one drafts, and three.
    for (streams, n) in [(1, 2), (1, 4), (2, 3), (3, 4)] {
        let rows: Vec<Row> = (0..n)
            .map(|i| row(i % streams, 1 + i, 3000 + i / streams))
            .collect();
        for pick in [Pick::Top, Pick::Host] {
            e.step_verify_rows(&rows, &vec![pick; rows.len()]).unwrap();
        }
    }
    let rounds = e.plans.len() - start;
    for end in [2000, 3000] {
        let rows: Vec<Row> = (end - MOST..end).map(|p| row(0, 1, p)).collect();
        let mut sampler = Sampler::new(drawn);
        e.prefill_pick(&rows, &mut sampler).unwrap();
    }
    [rounds, e.plans.len() - start - rounds]
}

/// `cold` on two ranks under `level`, picking from `own` logits.
fn on_ranks(level: usize, own: usize) -> [usize; 2] {
    let mut cfg = mistral5::Config::mistral5_small();
    cfg.stack.max_context = CONTEXT as u64;
    cfg.stack.taps = vec![mistral5::mtp_tap_layer(&cfg)];
    let g = mistral5::stepper::<mistral5::Moe>(&cfg);
    let mut recipe = Recipe::default();
    for shape in [
        format!("warm:deep={level}"),
        format!("shard:own_checks={own}"),
        "shard:min_gather_elems=1".into(),
        "shard:whole_prefix=1".into(),
        format!("spec:round_rows={MOST}"),
        format!("spec:last_rows={MOST}"),
    ] {
        recipe.shape.parse(&shape).unwrap();
    }
    let run = |links| {
        let at = (CONTEXT, &recipe, &host_settings());
        cold(&mut open_on(g.clone(), Some(links), at, (3, true)))
    };
    let [sums, control] = loopback_links::<2>();
    std::thread::scope(|s| {
        let run = &run;
        let links = sums.into_iter().zip(control);
        let ranks: Vec<_> = links.map(|(a, b)| s.spawn(move || run([a, b]))).collect();
        let counts = ranks.into_iter().map(|r| r.join().unwrap());
        counts.reduce(|a, b| {
            assert_eq!(a, b, "ranks agree");
            a
        })
    })
    .expect("two ranks")
}

#[test]
fn deep_rounds_find_plans() {
    for own in [0, 1] {
        let [rounds, ends] = on_ranks(1, own);
        assert!(rounds > 0 && ends == 2, "{own}: {rounds} {ends}");
        assert_eq!(on_ranks(2, own), [0, 0], "own_checks={own}");
    }
}

/// Deep starts leave out rounds that `round_rows` rules out.
#[test]
fn deep_rounds_bounded() {
    let (g, _) = toy_decoder(4, CONTEXT as u64, 0);
    let widest = |most: usize| {
        let mut r = Recipe::default();
        let shape = format!("warm:deep=2 spec:round_rows={most}");
        for knob in shape.split(' ') {
            r.shape.parse(knob).unwrap();
        }
        let e = Engine::open(g.clone(), CONTEXT, &r, &host_settings()).unwrap();
        let deep = e.deep_launches(&[4, 8, 16].map(|n| (n, false, 1)));
        let rounds = deep.iter().filter(|w| !w.1).map(|w| w.0);
        rounds.max().expect("deep rounds")
    };
    assert_eq!([0, 2, 8].map(widest), [16, 4, 8]);
}
