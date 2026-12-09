//! Three-pass listed attention for backends without the fused kernel.

use super::*;

/// Each listed key's score, for whole sequences or ragged rows.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "listed_scores",
    sizes = [self.0.len, self.0.keys.most(), self.0.picks],
    work = self.0.scores() * self.0.width,
    accepts = scores_accepts,
    source = scores_source,
    launches = scores_launches,
)]
pub(crate) struct ListedScores(pub Sizes);

fn scores_accepts(k: &ListedScores, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.0.q_form.name(),
        1 => form.name() == k.0.k_form.name(),
        2 if !k.0.from_list => true,
        3 | 4 if !k.0.ragged => true,
        5 if k.0.rel_win == 0 => true,
        _ => !form.narrow(),
    }
}

fn scores_source(k: &ListedScores) -> Source {
    let (s, tiered) = (&k.0, k.0.kept.page().is_some());
    let mut raw = listed_scores_ir(tiered, s.q_form, s.k_form);
    if !tiered {
        raw.params.retain(|p| p.name() != "k_host");
    }
    let suf = Sizes::form_suffix(&[s.q_form, s.k_form]);
    let name = format!("plan_listed_scores_{}{suf}", s.kept.name());
    Source::named(kept::attach(raw, s.kept), name)
}

fn scores_launches(k: &ListedScores, step: &Step) -> Vec<Launch> {
    k.0.launch(step, k.0.scores(), Some(k.0.scale), &[1])
}

/// Each row and head's peak score, total, and kept picks.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    listed_stats,
    name = "listed_stats",
    sizes = [self.0.len, self.0.picks],
    work = self.0.scores(),
    accepts = stats_accepts,
    launches = stats_launches,
)]
pub(crate) struct ListedStats(pub Sizes);

fn stats_accepts(k: &ListedStats, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 if k.0.sink_mode == 0 => true,
        _ => !form.narrow(),
    }
}

fn stats_launches(k: &ListedStats, step: &Step) -> Vec<Launch> {
    let len = k.0.lists();
    vec![Launch::plain(
        step,
        &[len, k.0.picks, k.0.heads, k.0.sink_mode],
        Shape::Line(len),
    )]
}

/// The softmax of the scores over the listed values.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "listed_mix",
    sizes = [self.0.len, self.0.keys.most(), self.0.picks],
    work = self.0.len * self.0.picks,
    accepts = mix_accepts,
    emits = mix_emits,
    source = mix_source,
    launches = mix_launches,
)]
pub(crate) struct ListedMix(pub Sizes);

fn mix_accepts(k: &ListedMix, input: usize, form: &dyn Stored) -> bool {
    match input {
        2 => form.name() == k.0.v_form.name(),
        3 if !k.0.from_list => true,
        4 if !k.0.ragged => true,
        _ => !form.narrow(),
    }
}

fn mix_emits(k: &ListedMix, form: &dyn Stored) -> bool {
    form.name() == k.0.out_form.name()
}

fn mix_source(k: &ListedMix) -> Source {
    let (s, tiered) = (&k.0, k.0.kept.page().is_some());
    let mut raw = listed_mix_ir(tiered, s.v_form, s.out_form);
    if !tiered {
        raw.params.retain(|p| p.name() != "v_host");
    }
    let suf = Sizes::form_suffix(&[s.v_form, s.out_form]);
    let name = format!("plan_listed_mix_{}{suf}", s.kept.name());
    Source::named(kept::attach(raw, s.kept), name)
}

fn mix_launches(k: &ListedMix, step: &Step) -> Vec<Launch> {
    k.0.launch(step, k.0.len, None, &[2])
}
