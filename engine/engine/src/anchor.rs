//! Prompt ends whose picked row lowers as without taps.

use crate::ranks::{Variant, Variants, resolve_variant};
use crate::{Engine, Error, Place};
use tessera_engine_forward::owned::{Choice, vary};
use tessera_graph::{Graph, Role, trim_taps_apart};
use tessera_graph_passes::coalesce_moe_sums;
use tessera_lower::module::Target;
use tessera_lower::{Device, Recipe, Wants};

/// Graphs whose taps read copies of the last layer.
pub(crate) struct Apart {
    /// The rank's graph, before its sums coalesce.
    source: Graph,
    base: Graph,
    /// Owned, split and split-owned forms, once ranks agree.
    forms: Option<([Variant; 3], Choice)>,
}

impl Apart {
    /// Cuts `entries` when exact sampling and taps meet.
    pub fn cut(
        graph: &Graph,
        entries: &[usize],
        device: &Device,
        (place, recipe): (Option<&Place>, &Recipe),
    ) -> Result<Option<Self>, Error> {
        let target = Target {
            rows: 0,
            chip: &device.platform.arch,
        };
        let exact = tessera_speculate::served_knob(&device.knobs, "spec", "exact_sampled", &target);
        let mut outputs = graph.entries[entries[0]].outputs.iter();
        if exact.unwrap_or(0) == 0 || !outputs.any(|o| o.role == Role::Taps) {
            return Ok(None);
        }
        let mut cut = graph.clone();
        for &at in entries {
            let Ok(next) = trim_taps_apart(&cut, at) else {
                return Ok(None);
            };
            cut = next;
        }
        let (source, base) = match place {
            Some(p) => {
                let split = p.split(&cut, (&recipe.pins, &recipe.sums, device))?;
                let base = coalesce_moe_sums(&split, p.parts.ranks());
                (split, base)
            }
            None => (cut.clone(), cut),
        };
        Ok(Some(Self {
            source,
            base,
            forms: None,
        }))
    }

    /// Builds the forms ranks run, unless `choice` built them.
    pub fn vary(&mut self, full: usize, choice: Choice) {
        if self.forms.as_ref().is_none_or(|(_, was)| *was != choice) {
            self.forms = Some((vary(&self.source, full, choice), choice));
        }
    }

    pub fn graphs(&self) -> Option<Variants<'_>> {
        let ([owned, split, split_owned], _) = self.forms.as_ref()?;
        Some((&self.base, owned, split, split_owned))
    }
}

/// The apart graphs for a `part` launch, or `joined`.
pub(crate) fn graphs<'a>(
    joined: Variants<'a>,
    apart: &'a Option<Apart>,
    part: bool,
) -> Variants<'a> {
    let apart = apart.as_ref().filter(|_| part);
    apart.and_then(Apart::graphs).unwrap_or(joined)
}

/// The graph a launch's tag names.
pub(crate) fn graph_of<'a>(
    joined: Variants<'a>,
    apart: &'a Option<Apart>,
    (part, kind, rep_router): (bool, u8, bool),
) -> &'a Graph {
    resolve_variant(graphs(joined, apart, part), kind, rep_router)
}

impl Engine {
    /// Whether a launch picks fewer rows than it taps.
    pub(crate) fn picks_apart(&self, (rows, picks): (usize, usize), wants: Wants) -> bool {
        let outputs = &self.graph.entries[self.full].outputs;
        let wanted = |tap: bool| {
            let mut all = outputs.iter().enumerate();
            all.any(|(i, o)| wants.has(i) && (o.role == Role::Taps) == tap)
        };
        self.apart.is_some()
            && (1..rows).contains(&picks)
            && wanted(true)
            && wanted(false)
            && self.exact_sampled()
    }

    /// Builds the apart graphs as the ranks agreed.
    pub(crate) fn vary_apart(&mut self) {
        // Ranks that still vote could choose otherwise.
        let Some(apart) = self.apart.as_mut().filter(|_| self.owned_sync.is_none()) else {
            return;
        };
        let least = |v: &Variant| v.as_ref().map(|v| v.min);
        let choice = (least(&self.owned), least(&self.split), self.whole);
        apart.vary(self.full, choice);
    }
}
