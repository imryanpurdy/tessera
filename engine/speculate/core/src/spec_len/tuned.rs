//! Runtime knob overrides applied to a boot `SpecLen` policy.

use super::SpecLen;
use super::length::{ADAPTIVE, FIXED, LENGTHS, SKIP_MAX, SKIP_MIN, ZERO_STREAK_SKIP};
use super::worth::Worth;

/// Tunable cooldown thresholds for `k = 0` skip-drafting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SkipCfg {
    pub min: usize,
    pub max: usize,
    pub zero_streak: u8,
}

impl Default for SkipCfg {
    fn default() -> Self {
        Self {
            min: SKIP_MIN,
            max: SKIP_MAX,
            zero_streak: ZERO_STREAK_SKIP,
        }
    }
}

impl SpecLen {
    /// Derives a live `SpecLen` from this boot policy and `knob`.
    pub fn tuned(&self, knob: &dyn Fn(&str, &str) -> Option<usize>) -> Self {
        let mut out = self.clone();
        if let Some(k) = knob("spec", "max_k").filter(|&k| k > 0) {
            out.max_k = k.min(self.max_k);
        }
        match knob("spec", "draft_mode").unwrap_or(0) {
            2 => {
                out.length = FIXED;
                out.allow_zero = false;
                out.conf_prior = false;
                out.levels = LENGTHS[FIXED].levels(out.max_k);
            }
            // Both choose by confidence, 4 by fixed prices.
            3 | 4 => {
                out.length = ADAPTIVE;
                out.conf_prior = true;
                out.allow_zero = true;
                out = out.with_fine_levels();
            }
            _ => {
                if out.max_k != self.max_k {
                    let filtered: Vec<usize> = self
                        .levels
                        .iter()
                        .copied()
                        .filter(|&k| k >= 1 && k <= out.max_k)
                        .collect();
                    out.levels = if filtered.is_empty() {
                        vec![out.max_k]
                    } else {
                        filtered
                    };
                }
            }
        }
        let ms = |name| {
            let us = knob("spec", name).filter(|&us| us > 0)?;
            Some(us as f64 / 1e3)
        };
        // Fixed prices have names of their own.
        let fixed = knob("spec", "draft_mode") == Some(4);
        let names = match fixed && ms("price_check").is_some() {
            true => ["price_check", "price_row", "price_draft", "price_redraft"],
            false => ["check_us", "row_us", "draft_us", "redraft_us"],
        };
        if let Some(base_ms) = ms(names[0]) {
            // Parts without a time of their own keep their share.
            let mut cost = self.seed_cost;
            let share = base_ms / cost.base_ms;
            let steps = cost.draft_each_ms > 0.0;
            let draft = |name, now: f64| ms(name).filter(|_| steps).unwrap_or(now * share);
            cost.draft_round_ms = draft(names[2], cost.draft_round_ms);
            cost.draft_each_ms = draft(names[3], cost.draft_each_ms);
            cost.per_row_ms = ms(names[1]).unwrap_or(cost.per_row_ms * share);
            cost.base_ms = base_ms;
            out.seed_cost = cost;
        }
        let wide = ms("price_wide").unwrap_or(0.0);
        out.worth = fixed.then(|| Worth::new(out.seed_cost, wide));
        out.refresh_timing();
        out.lp_scale_milli = knob("spec", "lp_scale")
            .unwrap_or(self.lp_scale_milli as usize)
            .clamp(250, 4000) as u32;
        if let Some(prior) = knob("spec", "cal_prior") {
            out.prior = prior as f64 / 1000.0;
        }
        if let Some(decay) = knob("spec", "cal_pos_decay") {
            out.pos_decay = decay as f64 / 1000.0;
        }
        let smin = knob("spec", "skip_min")
            .unwrap_or(self.skip.min)
            .clamp(1, 64);
        let smax = knob("spec", "skip_max")
            .unwrap_or(self.skip.max)
            .clamp(smin, 256);
        let streak = knob("spec", "zero_streak")
            .unwrap_or(usize::from(self.skip.zero_streak))
            .clamp(1, 64) as u8;
        out.skip = SkipCfg {
            min: smin,
            max: smax,
            zero_streak: streak,
        };
        out
    }
}

/// Speculation knobs safe to swap without relowering or reopen.
// Not `exact_sampled`: engines cut graphs for it.
const LIVE_SPEC: &[&str] = &[
    "headroom_rows",
    "solo_least",
    "tail_answers",
    "depth_probe",
    "depth_fresh",
    "suffix_min",
    "suffix_max",
    "suffix_bypass",
    "prefill_slices",
    "slice_ms",
    "gumbel_coupled",
    "lone_rows",
    "round_rows",
    "step_rows",
    "slot_rows",
    "draft_temp_cap",
    "pack_prefill",
    "late_pages",
    "draft_mode",
    "draft_chain",
    "chain_conf",
    "chain_refill",
    "wide_conf",
    "max_k",
    "check_us",
    "row_us",
    "draft_us",
    "redraft_us",
    "price_check",
    "price_row",
    "price_draft",
    "price_redraft",
    "price_wide",
    "lp_scale",
    "cal_prior",
    "cal_pos_decay",
    "skip_min",
    "skip_max",
    "zero_streak",
];

/// Whether `spec:<name>` applies live without relowering.
pub fn is_live_spec(name: &str) -> bool {
    LIVE_SPEC.contains(&name)
}

/// Caps draft depth by active streams without timing probes.
pub fn batch_cap(policy: usize, streams: usize) -> usize {
    match (policy, streams) {
        (0, _) | (_, 0..=1) => usize::MAX,
        (_, 2) => 2,
        (_, 3) => 1,
        _ => policy - 1,
    }
}
