use crate::mtp_draft::MtpDrafter;
use crate::speculate::TapJob;
use crate::speculate_test::{loaded, spec};
use tessera_engine::testing::{float_weights, host_settings, open_target};
use tessera_engine::{Recipe, Settings};
use tessera_engine_hooks::TapsIn;
use tessera_lower::Wants;
use tessera_models::{dflash, mla, mtp};
use tessera_speculate_cases::testing::mla_cfg;
use tessera_testkit::{Noise, weights};

#[test]
fn warm_drafter_deep_sampled() {
    let sp = spec(16, 16, 2, true);
    let g = dflash::stepper::<()>(&dflash::Config::toy(&sp, 4, 0, 2, 32768));
    let mut dr = loaded(&g, 32768, 4, 43, &Settings::default());
    let initial = dr.cached_plans();
    dr.warm_buckets(1024, &[4]).unwrap();
    let partial = dr.cached_plans();
    dr.warm(1024).unwrap();
    let warmed = dr.cached_plans();
    assert!(initial < partial && partial < warmed);
    let w = dr.tap_width();
    let (w_gumbel, w_mixed) = (
        dr.draft_wants_for(true, false),
        dr.draft_wants_for(true, true),
    );
    let (taps4, taps12) = (vec![0.1f32; 4 * w], vec![0.1f32; 12 * w]);

    // Solo sampled draft across shallow and deep contexts.
    dr.run_taps(0, 1, 4, 0, TapsIn::Host(&taps4), w_gumbel)
        .unwrap();
    dr.run_taps(0, 1, 7004, 7000, TapsIn::Host(&taps4), w_gumbel)
        .unwrap();
    dr.run_taps(0, 1, 20004, 20000, TapsIn::Host(&taps4), w_gumbel)
        .unwrap();

    // Mixed batch with suffix-bypass flush at deep context.
    let job = |slot, anchor, start, ctx_pos| TapJob {
        slot,
        anchor,
        start,
        ctx_pos,
        taps: TapsIn::Host(&taps12),
        gumbel: None,
    };
    dr.run_taps_batch(&[job(0, 1, 20012, 20000), job(1, 2, 7012, 7000)], w_mixed)
        .unwrap();
    assert_eq!(dr.cached_plans(), warmed);
}

/// Plans that prompts and drafts lack behind the start.
fn cold_when_deep(level: usize) -> [usize; 2] {
    let (ctx, settings) = (8192, host_settings());
    let mut cfg = mla_cfg(true, 64);
    (cfg.stack.vocab, cfg.stack.max_context) = (128, ctx as u64);
    let tg = mla::stepper::<mla::Moe>(&cfg);
    let mg = mtp::stepper::<mla::Moe>(&mtp::config(&cfg, true));
    let mut target = open_target(&tg, &weights(&tg, &mut Noise(41)), ctx, &settings);
    let mut recipe = Recipe::default();
    for set in [format!("warm:deep={level}"), "batch:rows=64".into()] {
        recipe.shape.parse(&set).unwrap();
    }
    let floats = float_weights(&mg, 43);
    let mut drafter = MtpDrafter::open(mg, ctx, &recipe, &settings).unwrap();
    drafter.load(&floats).unwrap();
    drafter.warm(4).unwrap();
    let drafts = drafter.wants();
    [(Wants::NONE, [5, 40, 64]), (drafts, [1, 3, 16])].map(|(wants, rows)| {
        let warm = drafter.core.plans.len();
        for end in [64, 3000, ctx] {
            for n in rows {
                let (at, taps) = ((0, (end - n) as u32), vec![0.1; n * drafter.hidden()]);
                let taps = TapsIn::Host(&taps);
                (drafter.run_taps(&mut target, at, &vec![1; n], taps, wants, true)).unwrap();
            }
        }
        drafter.core.plans.len() - warm
    })
}

#[test]
fn warm_mtp_deep_launches() {
    let [without, with] = [0, 1].map(cold_when_deep);
    assert!(without.iter().all(|&n| n > 0), "{without:?}");
    assert_eq!(with, [0, 0]);
}
