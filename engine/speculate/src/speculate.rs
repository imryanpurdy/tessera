//! DFlash speculative decoding over a target and drafter.

use crate::batch_spec::tuned::draft_temp_cap_of;
use crate::spec_len::{CostModel, SpecLen};
use crate::spec_loop::{run_dflash_req, spec_entry};
use crate::suffix::{MtpPolicy, SuffixCfg};
use tessera_engine_hooks::{Error, Hooks};
use tessera_speculate_draft::Drafter;
use tessera_speculate_tree::TreeConfig;

/// DFlash speculative decoding over a target and drafter pair.
pub struct Speculate<'a> {
    target: &'a mut dyn Hooks,
    drafter: &'a mut Drafter,
    policy: MtpPolicy,
    prefill_chunk: Option<usize>,
    gumbel_coupled: bool,
    draft_temp_cap: Option<f32>,
    dflash_overlap: bool,
    tree: Option<TreeConfig>,
}

impl<'a> Speculate<'a> {
    /// Pairs a tapped target engine with its DFlash drafter.
    pub fn new(target: &'a mut dyn Hooks, drafter: &'a mut Drafter) -> Result<Self, Error> {
        if target.tap_width().ok_or(Error::Taps)? != drafter.tap_width() {
            return Err(Error::Rows);
        }
        let spec = SpecLen::fixed(drafter.max_draft_k(false))
            .with_cost(CostModel::dflash())
            .with_block_draft();
        Ok(Self {
            target,
            drafter,
            policy: MtpPolicy {
                spec,
                suffix: SuffixCfg::default(),
            },
            prefill_chunk: None,
            gumbel_coupled: false,
            draft_temp_cap: None,
            dflash_overlap: true,
            tree: None,
        })
    }

    /// Configures adaptive or truncated draft length selection.
    pub fn with_spec_len(mut self, spec_len: SpecLen) -> Self {
        self.policy.spec = spec_len;
        self
    }

    /// Takes runtime speculation knobs.
    pub fn with_knobs(mut self, knob: impl Fn(&str, &str) -> Option<usize>) -> Self {
        self.policy.suffix = SuffixCfg::from_knob(&knob);
        self.gumbel_coupled = knob("spec", "gumbel_coupled").unwrap_or(0) != 0;
        self.draft_temp_cap = draft_temp_cap_of(knob("spec", "draft_temp_cap").unwrap_or(0));
        self.dflash_overlap = knob("spec", "dflash_overlap").unwrap_or(1) != 0;
        self.tree = TreeConfig::from_knobs(&knob).filter(|c| c.budget > 1);
        self
    }
}

spec_entry!(
    Speculate<'a>,
    MtpPolicy,
    policy,
    gumbel = gumbel_coupled,
    draft_temp_cap = draft_temp_cap,
    tree = tree,
    |s, t, req, pol, emit| {
        let (sp, ov) = (&mut s.policy.spec, s.dflash_overlap);
        run_dflash_req(t, s.drafter, sp, req, (pol, ov), emit)
    }
);
