//! Runtime knobs a speculative batch reads as it opens.

use super::admit::Headroom;
use super::mode::Lone;
use super::{BatchCore, BatchMtp, Mtp};
use crate::batch_dual::round::{Round, SlotDraft};
use crate::suffix::{DEFAULT_WIDE_CONF, SuffixCfg};
use tessera_engine_hooks::{EXACT_TAIL_SPLIT, Hooks, Request, Slicing};
use tessera_speculate_core::dflash_beam::{
    DEFAULT_CHAIN_CONF as BEAM_CHAIN_CONF, DEFAULT_FORK_GAP as BEAM_FORK_GAP,
    DEFAULT_PASSES as BEAM_PASSES, DEFAULT_WIDTH as BEAM_WIDTH,
};
use tessera_speculate_core::dflash_ttt::DEFAULT_EVERY as TTT_EVERY;
use tessera_speculate_core::round_cfg::RoundCfg;
use tessera_speculate_core::spec_len::LoadDepth;
pub use tessera_speculate_core::spec_len::is_live_spec;

// Admit headroom, solo mode, then rounds between MTP depth probes.
tessera_lower::knob_table! {
    kernel "spec" as SpecKnobs;
    headroom_rows = Headroom::DEFAULT_ROWS, knob 0..=1_048_576;
    solo_least = Lone::DEFAULT_LEAST, knob 1..=65_536;
    tail_answers = Lone::DEFAULT_NEAR, knob 0..=4_096;
    // At four streams: 0 normal, 1 off, 2 single.
    batch_depth = 0, knob 0..=2;
    depth_probe = LoadDepth::DEFAULT_PROBE, knob 0..=u64::MAX;
    // 1 drops old times. One stream may stop drafting.
    depth_fresh = 0, knob 0..=1;
    depth_fresh = 1, chip "0xe223";
    suffix_min = SuffixCfg::DEFAULT_MIN, knob 0..=64;
    suffix_max = SuffixCfg::DEFAULT_MAX, knob 0..=u64::MAX;
    suffix_bypass = SuffixCfg::DEFAULT_BYPASS, knob 0..=64;
    prefill_slices = Slicing::COUNT, knob 1..=64;
    // Milliseconds of a slice of a timed piece (0 = count).
    slice_ms = 0, knob 0..=10_000;
    slice_ms = 20, chip "0xe223";
    // Rows a long prompt launches behind its last checkpoint.
    last_rows = EXACT_TAIL_SPLIT, knob 1..=64;
    // Decode kernels take up to 16 rows.
    last_rows = 16, chip "0xe223";
    gumbel_coupled = 0, knob 0..=1;
    // 1 draws sampled verify rows and prompt picks as plain.
    exact_sampled = 0, knob 0..=1;
    exact_sampled = 1, chip "0xe223";
    // Then one stream's verify feeds at most these (0 = any).
    lone_rows = 0, knob 0..=65_536;
    // Intel decode kernels take 16 rows.
    lone_rows = 16, chip "0xe223";
    // Same bound for a whole round (0 = any).
    round_rows = 0, knob 0..=65_536;
    // MTP rounds of more streams draft nothing (0 = any).
    draft_users = 0, knob 0..=65_536;
    // 1 stores state in checks of one row a stream.
    store_plain = 0, knob 0..=1;
    store_plain = 1, chip "0xe223";
    // 1 keeps the rows of finished answers as plain does.
    plain_tails = 0, knob 0..=1;
    plain_tails = 1, chip "0xe223";
    // Rows left for a later drafter launch (0 = none).
    late_rows = 0, knob 0..=4_096;
    late_rows = 64, chip "0xe223";
    // Most rows of one answer step (0 = any).
    step_rows = 0, knob 0..=65_536;
    // Rows keep their bits in steps of 1 to 64.
    step_rows = 64, chip "0xe223";
    // Most of one answer in it (0 = any).
    slot_rows = 0, knob 0..=65_536;
    slot_rows = 16, chip "0xe223";
    // 1 grows pages after the vote where that cannot fail.
    late_pages = 0, knob 0..=1;
    late_pages = 1, chip "0xe223";
    // Prompt ends join checks of at most these (0 = apart).
    join_rows = 0, knob 0..=65_536;
    join_rows = 64, chip "0xe223";
    // Which waiting prompt runs next. 0 takes the oldest.
    prompt_order = 0, knob 0..=2;
    // 1 counts rows left and waited, 2 a shared clock.
    prompt_order = 2, chip "0xe223";
    // Gumbel draft temp cap in millitemps (0 = off).
    draft_temp_cap = 0, knob 0..=10_000;
    dflash_overlap = 1, knob 0..=1;
    ttt_lr = 0, knob 0..=10_000;
    ttt_every = TTT_EVERY, knob 1..=256;
    beam_passes = BEAM_PASSES, knob 1..=2;
    beam_width = BEAM_WIDTH, knob 1..=4;
    beam_chain_conf = BEAM_CHAIN_CONF, knob 0..=100;
    beam_fork_gap = BEAM_FORK_GAP, knob 0..=1000;
    pack_prefill = 1, knob 0..=1;
    tree_budget = 0, knob 0..=64;
    tree_width = 4, knob 1..=16;
    tree_depth = 7, knob 1..=63;
    tree_temp = 1000, knob 50..=5000;
    tree_gumbel_tau = 550, knob 50..=5000;
    tree_gumbel_mix = 0, knob 0..=1000;
    tree_min_prob = 0, knob 0..=1000;
    tree_cost_prune = 0, knob 0..=1;
    // Auto, off, fixed, adaptive, or 4 at fixed prices.
    draft_mode = 0, knob 0..=4;
    draft_chain = 1, knob 1..=3;
    chain_conf = 50, knob 0..=100;
    chain_refill = 0, knob 0..=1;
    wide_block = 0, knob 0..=15;
    wide_conf = DEFAULT_WIDE_CONF, knob 0..=100;
    max_k = 0, knob 0..=15;
    // Microseconds of a one-row check (0 = the policy's costs).
    check_us = 0, knob 0..=1_000_000;
    check_us = 6_200, chip "0xe223";
    // Of each further row, the first and a later draft.
    row_us = 0, knob 0..=1_000_000;
    row_us = 450, chip "0xe223";
    draft_us = 0, knob 0..=1_000_000;
    draft_us = 610, chip "0xe223";
    redraft_us = 0, knob 0..=1_000_000;
    redraft_us = 580, chip "0xe223";
    // Mode 4 takes these instead, and measures nothing.
    price_check = 0, knob 0..=1_000_000;
    price_check = 4_800, chip "0xe223";
    price_row = 0, knob 0..=1_000_000;
    price_row = 550, chip "0xe223";
    price_draft = 0, knob 0..=1_000_000;
    price_draft = 1_200, chip "0xe223";
    price_redraft = 0, knob 0..=1_000_000;
    price_redraft = 480, chip "0xe223";
    // Each further stream in a drafter launch.
    price_wide = 0, knob 0..=1_000_000;
    price_wide = 50, chip "0xe223";
    lp_scale = 1000, knob 250..=4000;
    cal_prior = 4000, knob 100..=64_000;
    cal_pos_decay = 900, knob 500..=1000;
    // Some hundred rounds of an answer count.
    cal_pos_decay = 990, chip "0xe223";
    skip_min = 4, knob 1..=64;
    skip_max = 16, knob 1..=256;
    zero_streak = 5, knob 1..=64;
    dual_dwell = 8, knob 1..=256;
    dual_margin = 80, knob 0..=1000;
}

/// Served `kernel:name` at `target`, with chip entries for `spec`.
pub fn served_knob(
    knobs: &tessera_lower::Knobs,
    kernel: &str,
    name: &str,
    target: &tessera_lower::module::Target,
) -> Option<usize> {
    let entries = if kernel == SpecKnobs::KERNEL {
        SpecKnobs::ENTRIES
    } else {
        &[]
    };
    knobs.read_opt(kernel, name, Some(target), entries)
}

/// Rows `target` launches behind a long prompt's last checkpoint.
pub(crate) fn last_rows(target: &dyn Hooks) -> usize {
    tessera_engine_hooks::last_rows(|kernel, name| target.knob(kernel, name))
}

/// Reads `kernel:name` from the recipe of the target.
pub(crate) type Knob<'k> = &'k dyn Fn(&str, &str) -> Option<usize>;

/// Converts `spec:draft_temp_cap` millitemps (`0` = disabled, `500` = `0.5`) to `Option<f32>`.
pub(crate) fn draft_temp_cap_of(milli: usize) -> Option<f32> {
    (milli > 0).then_some(milli as f32 / 1000.0)
}

struct Tuned {
    chunk: Option<usize>,
    prefill_rows: Option<usize>,
    slicing: Slicing,
    pack: bool,
    pool: [usize; 2],
    headroom: usize,
    suffix: SuffixCfg,
    gumbel: bool,
    residual: bool,
    check_rows: [usize; 2],
    late_pages: bool,
    round: RoundCfg,
    draft_temp_cap_milli: usize,
    draft_off: bool,
}

impl Tuned {
    fn read(knob: Knob) -> Self {
        let percent = |name| knob("kv", name).unwrap_or(200);
        Self {
            chunk: knob("batch", "rows").map(|r| r.max(1)),
            prefill_rows: knob("batch", "prefill_rows").map(|r| r.max(1)),
            slicing: Slicing::read(knob),
            pack: knob("spec", "pack_prefill").unwrap_or(1) > 0,
            pool: [percent("grow_percent"), percent("keep_percent")],
            headroom: knob("spec", "headroom_rows").unwrap_or(Headroom::DEFAULT_ROWS),
            suffix: SuffixCfg::from_knob(knob),
            gumbel: knob("spec", "gumbel_coupled").unwrap_or(0) != 0,
            residual: knob("spec", "exact_sampled").unwrap_or(0) == 0,
            check_rows: ["lone_rows", "round_rows"].map(|n| knob("spec", n).unwrap_or(0)),
            late_pages: knob("spec", "late_pages") == Some(1),
            round: RoundCfg::read(knob),
            draft_temp_cap_milli: knob("spec", "draft_temp_cap").unwrap_or(0),
            draft_off: knob("spec", "draft_mode").unwrap_or(0) == 1,
        }
    }
}

impl BatchCore<'_> {
    /// Takes the prefill chunk, KV pool and admit knobs.
    pub(crate) fn tune(&mut self, knob: Knob) {
        self.apply_tuned(Tuned::read(knob));
    }

    /// Swaps live knobs on `target` and refreshes runtime policy.
    pub(crate) fn apply_knobs(&mut self, knobs: &tessera_lower::Knobs, chunk: Option<usize>) {
        self.target.set_knobs(knobs);
        let tuned = Tuned::read(&|k, n| self.target.knob(k, n));
        self.apply_tuned(tuned);
        if let Some(rows) = chunk {
            self.prefill_chunk = rows.max(1);
        }
    }

    /// Takes settings that all ranks share.
    pub(crate) fn set_round(&mut self, round: RoundCfg) {
        self.round = round;
        if let Some(kept) = &mut self.kept {
            kept.set_loose(round.plain_tails);
            kept.set_tool_worth(round.tool_worth);
        }
    }

    /// Notes which answer `slot` gives, for its worth later.
    pub(crate) fn asked(&mut self, slot: u32, request: &Request) {
        if let Some(kept) = &mut self.kept {
            kept.asked(slot, request);
        }
    }

    pub(crate) fn set_headroom(&mut self, rows: usize) {
        self.headroom = rows;
        self.admit = Box::new(Headroom { rows });
    }

    fn apply_tuned(&mut self, t: Tuned) {
        if let Some(rows) = t.chunk {
            self.prefill_chunk = rows;
        }
        self.prefill_rows = t.prefill_rows;
        (self.slicing, self.pack, self.pool) = (t.slicing, t.pack, t.pool);
        self.set_headroom(t.headroom);
        self.suffix = t.suffix;
        self.gumbel_coupled = t.gumbel;
        (self.residual_verify, self.check_rows) = (t.residual, t.check_rows);
        self.late_pages = t.late_pages;
        self.set_round(t.round);
        self.draft_temp_cap_milli = t.draft_temp_cap_milli;
        self.draft_off = t.draft_off;
    }

    /// `pages` grown by `kv:grow_percent`, doubled by default.
    pub(crate) fn grown(&self, pages: usize) -> usize {
        pages * self.pool[0] / 100
    }
}

/// `Lone` with `spec:solo_least` and `spec:tail_answers`.
pub(crate) fn lone(knob: Knob) -> Lone {
    let unset = Lone::default();
    Lone {
        least: knob("spec", "solo_least").unwrap_or(unset.least),
        near: knob("spec", "tail_answers").unwrap_or(unset.near),
    }
}

impl BatchMtp<'_> {
    /// Takes runtime knobs. `--max-batch-rows` goes after.
    pub fn with_knobs(mut self, knob: impl Fn(&str, &str) -> Option<usize>) -> Self {
        self.core.tune(&knob);
        if self.draft.dual.is_none() {
            self.cfg.tune_spec_len(&knob);
            self.draft.batch_depth = knob("spec", "batch_depth").unwrap_or(0);
            if self.draft.batch_depth != 0 {
                self.draft.load = None;
            }
        }
        self.draft.coalesce_cuts.tune(&knob);
        self.draft.tune_depth(&knob);
        self
    }
}

impl Mtp<'_> {
    /// Takes the solo mode and the depth rule from `knob`.
    fn tune_depth(&mut self, knob: Knob) {
        self.mode = lone(knob);
        if let Some(load) = &mut self.load {
            load.set_probe(knob("spec", "depth_probe").unwrap_or(LoadDepth::DEFAULT_PROBE));
            load.set_fresh(knob("spec", "depth_fresh").unwrap_or(0) != 0);
            load.set_rest_free(knob("spec", "late_rows").unwrap_or(0) > 0);
        }
    }
}

pub(crate) use tessera_speculate_core::pool::Policy;

/// The knobs `host` runs with on this rank.
pub(crate) fn policy_of<'a, D: SlotDraft<'a>>(r: &mut Round<'a, D>) -> Policy {
    let lone = r.draft.lone().map_or_else(Lone::default, |l| *l);
    let (probe, fresh) = r
        .draft
        .load()
        .map_or((0, false), |l| (l.probe(), l.fresh()));
    let chain_cfg = r.draft.chain().map_or([1, 50, 0], |c| *c);
    let wide_conf = r.draft.wide_conf().map_or(DEFAULT_WIDE_CONF, |w| *w);
    let core = &r.core;
    Policy {
        chunk: core.prefill_chunk,
        prefill_rows: core.prefill_rows.unwrap_or(0),
        pool: core.pool,
        lone,
        probe,
        fresh,
        suffix: core.suffix,
        gumbel: core.gumbel_coupled,
        residual: core.residual_verify,
        draft_temp_cap_milli: core.draft_temp_cap_milli,
        draft_off: core.draft_off,
        headroom: core.headroom,
        chain_cfg,
        wide_conf,
        check_rows: core.check_rows,
        slicing: core.slicing,
        round: core.round,
    }
}

/// Runs `host` with these knobs.
pub(crate) fn policy_set<'a, D: SlotDraft<'a>>(policy: Policy, r: &mut Round<'a, D>) {
    if let Some(lone) = r.draft.lone() {
        *lone = policy.lone;
    }
    if let Some(load) = r.draft.load() {
        load.set_probe(policy.probe);
        load.set_fresh(policy.fresh);
        load.set_rest_free(policy.round.late_rows > 0);
    }
    if let Some(chain) = r.draft.chain() {
        *chain = policy.chain_cfg;
    }
    if let Some(wide_conf) = r.draft.wide_conf() {
        *wide_conf = policy.wide_conf;
    }
    let core = &mut r.core;
    core.prefill_chunk = policy.chunk;
    core.prefill_rows = (policy.prefill_rows > 0).then_some(policy.prefill_rows);
    core.pool = policy.pool;
    core.suffix = policy.suffix;
    core.gumbel_coupled = policy.gumbel;
    core.residual_verify = policy.residual;
    core.draft_temp_cap_milli = policy.draft_temp_cap_milli;
    core.draft_off = policy.draft_off;
    core.check_rows = policy.check_rows;
    core.slicing = policy.slicing;
    core.set_round(policy.round);
    if core.headroom != policy.headroom {
        core.set_headroom(policy.headroom);
    }
}
