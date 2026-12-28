//! Owned attention graphs and their staged weights.

use crate::{Engine, Error};
use tessera_engine_forward::owned::Ladder;
use tessera_engine_hooks::rank_wire::{encode_owned_vote, exchange_or_abort, merge_owned_votes};
use tessera_graph::DimName::{Context, Segments};
use tessera_lower::{Knobs, Wants, WeightShare};
use tessera_run::sizer;

/// Parses hardware-independent live `spec:*` defaults for a drafter bundle.
pub fn parse_spec_defaults(raw: &[String]) -> Result<Knobs, String> {
    let mut out = Knobs::default();
    for entry in raw {
        if entry.contains(',') {
            return Err(format!(
                "dflash_config.knobs cannot scope chip or rows: {entry}"
            ));
        }
        let (kernel, name, _) = Knobs::split_flag(entry)?;
        if kernel != "spec" || !crate::is_live_spec(name) {
            return Err(format!(
                "dflash_config.knobs only accepts live spec:* knobs: {entry}"
            ));
        }
        out.parse(entry)?;
    }
    Ok(out)
}

impl Engine {
    /// This rank's slice of `at`, if split.
    pub fn share(&self, at: u32) -> Option<WeightShare> {
        let extra = self.runner.base().has_extra_weight(at)
            || self
                .owned_sync
                .as_ref()
                .and_then(|s| s.pending.as_ref())
                .is_some_and(|p| {
                    p.weights
                        .iter()
                        .any(|l| l.weight == at && l.share.is_none())
                });
        (!extra).then(|| self.runner.plan().share(at)).flatten()
    }

    /// Drops staged extra weights back to the base plan.
    fn drop_staged_weights(&mut self) -> Result<(), Error> {
        let (sizes, _) = self.sized(&crate::FIRST, &[0]);
        let (base, _) = self.plans.wanting(
            &self.graph,
            self.full,
            Wants::ALL,
            &sizes,
            &[Context, Segments],
            &self.device,
        )?;
        let mut base = base.clone();
        let at = (&self.graph, &self.device);
        self.unembed.hold_weights(&mut base, at, &mut self.plans)?;
        Ok(self.runner.drop_extra_weights(&base)?)
    }

    /// Declines deferred staging if weights load before `ready()`.
    pub(crate) fn cancel_pending_stage(&mut self) {
        let waits = |l: &&mut Ladder| l.pending.is_some();
        let Some(ladder) = self.owned_sync.as_mut().filter(waits) else {
            return;
        };
        let last = ladder.lower.drain(..).next_back();
        (ladder.pending, ladder.host_need, ladder.ways) = (None, 0, 0);
        (self.whole, self.owned, self.split_owned) =
            last.map_or((None, None, None), |r| (r.whole, r.owned, r.split_owned));
        self.plans.clear();
    }

    /// Falls to the form with `level` forms below it.
    fn fall(&mut self, ladder: &mut Ladder, level: usize) -> Result<(), Error> {
        let steps = ladder.lower.len().saturating_sub(level);
        let Some(rung) = ladder.lower.drain(..steps).next_back() else {
            return Ok(());
        };
        ladder.pending = rung.pending;
        (self.whole, self.owned, self.split_owned) = (rung.whole, rung.owned, rung.split_owned);
        self.plans.clear();
        match self.runner.base().extra_weights.is_empty() {
            true => Ok(()),
            false => self.drop_staged_weights(),
        }
    }

    /// Stages the whole weights of `ladder`. Gives each rank's success.
    fn stage_together(&mut self, ladder: &mut Ladder) -> Result<Vec<bool>, Error> {
        let mut fatal = None;
        let staged = ladder.pending.take().map(|p| self.runner.stage_weights(&p));
        let status = match staged {
            None | Some(Ok(())) => 1u8,
            Some(Err(tessera_run::Error::OverBudget { .. } | tessera_run::Error::Gpu(_))) => 0,
            Some(Err(e)) => {
                fatal = Some(e.into());
                2
            }
        };
        let said = self.exchange(&[status])?;
        if let Some(err) = fatal {
            return Err(err);
        }
        let said: Vec<_> = said.iter().map(|v| v.first().copied()).collect();
        match said.contains(&Some(2)) {
            true => Err(torn("peer failed staging")),
            false => Ok(said.iter().map(|v| *v == Some(1)).collect()),
        }
    }

    /// Agrees across ranks on owned-attention variant and row threshold.
    pub(crate) fn sync_owned_attn(&mut self) -> Result<(), Error> {
        self.sync_owned_attn_inner()
            .inspect_err(|_| self.control_broken = true)
    }

    fn sync_owned_attn_inner(&mut self) -> Result<(), Error> {
        let Some(mut ladder) = self.owned_sync.take() else {
            return Ok(());
        };
        self.check_control()?;
        let Some(control) = self.control.as_mut() else {
            return Ok(());
        };
        let (min, lead) = (
            self.owned.as_ref().map_or(0, |v| v.min),
            control.rank() == 0,
        );
        let host = sizer::host_id();
        let msg = encode_owned_vote(ladder.lower.len(), min, host, ladder.host_need);
        let votes = exchange_or_abort(&mut **control, &msg)?;
        let (mut level, agreed_min, any_shared, fit) = merge_owned_votes(&votes, host);
        let least = |v: &Vec<u8>| v.first().is_none_or(|&l| usize::from(l) == level);
        let mut short = votes.iter().position(least);
        if level > 0 && any_shared && !self.all_ok(fit)? {
            level = 0;
        }
        self.fall(&mut ladder, level)?;
        while level > 0 {
            let held = self.stage_together(&mut ladder)?;
            let Some(rank) = held.iter().position(|ok| !ok) else {
                break;
            };
            (short, level) = (Some(rank), level - 1);
            let fell = self.fall(&mut ladder, level);
            if held.contains(&true) {
                let ok = self.all_ok(fell.is_ok())?;
                fell?;
                if !ok {
                    return Err(torn("peer failed cleanup"));
                }
            } else {
                fell?;
            }
        }
        if lead && agreed_min > 0 && ladder.ways > level.max(1) {
            let rank = short.unwrap_or(0);
            let kept = ["no", "only the attention's"][level.min(1)];
            eprintln!(
                "tessera: rank {rank} has no room for every weight that long prompts want whole. \
                 All ranks keep {kept} weights whole, so prompts run slower"
            );
        }
        if let Some(v) = &mut self.owned
            && v.min != agreed_min
        {
            v.min = agreed_min;
            self.plans.clear();
        }
        Ok(())
    }
}

fn torn(why: &str) -> Error {
    tessera_run::Error::fatal(why, tessera_run::Error::Inconsistent).into()
}
