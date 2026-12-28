//! Sampled picks drawn on the host.

use super::{Batch, Picked};
use crate::{Allowed, Edit, Error, Row};
use tessera_engine_hooks::sample::AskFrom;

impl Batch<'_> {
    /// Draws each owner's pick. `exact` spends none on dropped ones.
    pub(super) fn drawn(
        &mut self,
        rows: &[Row],
        owners: &[(usize, bool)],
        allowed: Option<&[Allowed]>,
        exact: bool,
    ) -> Result<Picked, Error> {
        let mask = |k: usize| allowed.map(|a| &a[k]);
        let active = &self.active;
        let ask = |k: usize, most| {
            let (at, keep) = owners[k];
            let seq = &active[at];
            // Log-probs and edits need every logit.
            match keep && (seq.request.logprobs.is_some() || !seq.edits.is_empty()) {
                true => AskFrom::WHOLE,
                false => seq.sampler.next_ask(mask(k), most),
            }
        };
        let (mut reads, vocab) = self.engine.last_reads(rows, ask)?;
        let (mut weights, mut units, mut lps) = (Vec::new(), Vec::new(), Vec::new());
        for (k, &(at, keep)) in owners.iter().enumerate() {
            let seq = &mut self.active[at];
            let edits: &[Edit] = if keep { &seq.edits } else { &[] };
            let unit = match keep || !exact {
                true => seq.sampler.unit(),
                false => seq.sampler.unit_at(0),
            };
            let draw = (unit, seq.request.logprobs.filter(|_| keep));
            let (w, lp) = reads.weigh((k, vocab), &seq.sampler, (mask(k), edits), draw);
            weights.push(w);
            units.push(unit);
            lps.push(lp);
        }
        Ok(Picked::Drawn(weights, units, lps))
    }
}
