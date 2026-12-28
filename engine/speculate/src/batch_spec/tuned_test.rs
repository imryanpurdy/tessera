use super::BatchCore;
use super::admit::Ask;
use super::depth::kind_of;
use super::mode::{Flight, Mode};
use super::tuned::lone;
use crate::dual::DualSelector;
use crate::spec_len::SpecLen;
use tessera_engine::testing::open_engine;
use tessera_engine_hooks::{Pick, Request, sample::Sampler};
use tessera_lower::{Reader, Writer};
use tessera_lower::{Recipe, Settings};
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
use tessera_speculate_core::adaptive::ModeTokens;
use tessera_speculate_core::round_cfg::RoundCfg;
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

const ASK: Ask = Ask {
    busy: true,
    free: 300,
    prompt: 100,
};
const ONE: Flight = Flight {
    active: 1,
    prefilling: 0,
};

fn with_core(check: impl FnOnce(&mut BatchCore)) {
    let g = stepper::<Norm, Swiglu>(&Config::toy(2, 32));
    let (recipe, settings) = (Recipe::default(), Settings::default());
    let mut engine = open_engine(&g, &weights(&g, &mut Noise(3)), 32, &recipe, &settings);
    check(&mut BatchCore::new(&mut engine, 2, 32, false));
}

fn probe(core: &mut BatchCore) -> (usize, [usize; 2], bool) {
    (core.prefill_chunk, core.pool, core.admit.admit(ASK))
}

#[test]
fn knobs_set_policies() {
    with_core(|core| {
        assert_eq!(
            (probe(core), core.grown(8)),
            ((2048, [200, 200], false), 16)
        );
        let set = |_: &str, name: &str| (name != "keep_percent").then_some(150);
        core.tune(&set);
        assert_eq!(probe(core), (150, [150, 200], true));
        assert_eq!(core.draft_temp_cap_milli, 150);
        assert_eq!(core.draft_temp_cap(), Some(0.15));
        assert_eq!(core.prefill_cap(false), 150);
        assert_eq!(core.prefill_cap(true), 150);
        let cap = |k: &str, name: &str| (k == "batch" && name == "prefill_rows").then_some(64);
        core.tune(&cap);
        assert_eq!((core.prefill_cap(false), core.prefill_cap(true)), (150, 64));
        core.tune(&|_, _| None);
        assert_eq!(
            (core.prefill_cap(false), core.prefill_cap(true)),
            (150, 150)
        );
        assert_eq!(core.draft_temp_cap_milli, 0);
        assert_eq!(core.draft_temp_cap(), None);
        assert_eq!(probe(core), (150, [200, 200], false));
        let mode = lone(&set);
        assert_eq!((mode.promote(ONE, 149), mode.tail(150)), (false, true));
    });
    let big = (1usize << 32) + 1;
    let mut mtoks = ModeTokens::default();
    mtoks.backticks.insert(9, "```".to_owned());
    (mtoks.tool_open, mtoks.tool_close) = (vec![3, 4], vec![5]);
    let sel = DualSelector::new(SpecLen::fixed(1), SpecLen::fixed(2))
        .with_dwell(big + 1)
        .with_probe(big + 4)
        .with_mode_tokens(mtoks.clone());
    let mut sw = Writer(Vec::new());
    sel.encode(&mut sw);
    let sdec = DualSelector::decode(&mut Reader(&sw.0)).unwrap();
    assert_eq!((sdec.dwell, sdec.probe_every), (big + 1, big + 4));
    assert_eq!(sdec.mode_tokens(), mtoks);
}

/// Rows for log-probabilities read whole, cut or not.
#[test]
fn whole_rows_kind() {
    let kind = |logprobs, most| {
        let mut ask = Request::default();
        (ask.sampling.temperature, ask.sampling.min_p, ask.logprobs) = (1.0, 0.1, logprobs);
        let cuts = Sampler::of(&ask).cuts(&ask, &[7], most);
        kind_of(&cuts.into_iter().map(Pick::Cut).collect::<Vec<_>>())
    };
    assert_eq!([kind(None, 128), kind(Some(5), 128)], [0, 1]);
}

/// Rounds of more than `spec:draft_users` streams draft nothing.
#[test]
fn drafts_by_users() {
    let caps = |set: &[(&str, usize)]| {
        let knob = |_: &str, name: &str| set.iter().find(|s| s.0 == name).map(|s| s.1);
        let round = RoundCfg::read(&knob);
        [1, 2, 3, 4, 5, 8, 9, 40].map(|streams| round.drafts(streams))
    };
    const ANY: usize = usize::MAX;
    assert_eq!(caps(&[]), [ANY; 8]);
    assert_eq!(caps(&[("draft_users", 1)]), [ANY, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(
        caps(&[("draft_users", 8)]),
        [ANY, ANY, ANY, ANY, ANY, ANY, 0, 0]
    );
}

/// Served `spec` knobs: recipe, then the chip table.
#[test]
fn served_spec_knobs() {
    fn at(k: &tessera_lower::Knobs, chip: &str, kernel: &str, name: &str) -> Option<usize> {
        let target = tessera_lower::module::Target { rows: 0, chip };
        super::tuned::served_knob(k, kernel, name, &target)
    }
    let none = tessera_lower::Knobs::default();
    assert_eq!(at(&none, "0xe223", "spec", "exact_sampled"), Some(1));
    assert_eq!(at(&none, "0x1234", "spec", "exact_sampled"), None);
    let prices = [
        ("check_us", 6_200),
        ("row_us", 450),
        ("draft_us", 610),
        ("redraft_us", 580),
        ("price_check", 4_800),
        ("price_row", 550),
        ("price_draft", 1_200),
        ("price_redraft", 480),
        ("price_wide", 50),
    ];
    for (name, us) in prices {
        assert_eq!(at(&none, "0xe223", "spec", name), Some(us), "{name}");
    }
    assert_eq!(at(&none, "0x1234", "spec", "check_us"), None);
    assert_eq!(at(&none, "0xe223", "spec", "lone_rows"), Some(16));
    assert_eq!(at(&none, "0x1234", "spec", "lone_rows"), None);
    assert_eq!(at(&none, "0xe223", "spec", "slice_ms"), Some(20));
    assert_eq!(at(&none, "0x1234", "spec", "slice_ms"), None);
    assert_eq!(at(&none, "0xe223", "spec", "prompt_order"), Some(2));
    assert_eq!(at(&none, "0x1234", "spec", "prompt_order"), None);
    assert_eq!(at(&none, "0xe223", "spec", "depth_fresh"), Some(1));
    assert_eq!(at(&none, "0x1234", "spec", "depth_fresh"), None);
    assert_eq!(at(&none, "0xe223", "spec", "cal_pos_decay"), Some(990));
    assert_eq!(at(&none, "0x1234", "spec", "cal_pos_decay"), None);
    assert_eq!(at(&none, "0xe223", "spec", "plain_tails"), Some(1));
    assert_eq!(at(&none, "0x1234", "spec", "plain_tails"), None);
    for name in ["late_rows", "join_rows", "step_rows"] {
        assert_eq!(at(&none, "0xe223", "spec", name), Some(64), "{name}");
        assert_eq!(at(&none, "0x1234", "spec", name), None, "{name}");
    }
    assert_eq!(at(&none, "0xe223", "spec", "slot_rows"), Some(16));
    assert_eq!(at(&none, "0x1234", "spec", "slot_rows"), None);
    assert_eq!(at(&none, "0xe223", "spec", "late_pages"), Some(1));
    assert_eq!(at(&none, "0x1234", "spec", "late_pages"), None);
    // Servers choose these themselves.
    for name in ["draft_users", "round_rows"] {
        assert_eq!(at(&none, "0xe223", "spec", name), None, "{name}");
    }
    for (spec, want) in [("spec:exact_sampled=0", 0), ("spec:exact_sampled=1", 1)] {
        let mut set = tessera_lower::Knobs::default();
        set.parse(spec).unwrap();
        assert_eq!(at(&set, "0xe223", "spec", "exact_sampled"), Some(want));
        assert_eq!(at(&set, "0x1234", "spec", "exact_sampled"), Some(want));
    }
    let mut set = tessera_lower::Knobs::default();
    set.parse("batch:rows=7").unwrap();
    assert_eq!(at(&set, "0xe223", "batch", "rows"), Some(7));
    assert_eq!(at(&none, "0xe223", "batch", "decode_steps"), None);
    with_core(|core| {
        assert!(core.residual_verify);
        core.tune(&|k, n| at(&none, "0xe223", k, n));
        assert!(!core.residual_verify);
        core.tune(&|k, n| at(&none, "0x1234", k, n));
        assert!(core.residual_verify);
    });
}
