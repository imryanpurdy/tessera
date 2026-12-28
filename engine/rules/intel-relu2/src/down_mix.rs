//! Picked MXFP4 down product of few rows with its mix.

use tessera_device::form_bf16;
use tessera_linear::match_mix;
use tessera_lower::{Compute, Draft, Read, T, Tree};

use crate::INTEL_LACKS;
use crate::common::{check_site, mx4_on, mx4_tune, token_rows, use_prefill};
use crate::flight::{Forms, IntelMxfp4Lanes};

fn propose_dmix(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let mix = match_mix(tree, at)?;
    let mid_bf16 = form_bf16(tree.node(mix.down_at).form)?;
    let site = check_site(tree, mix.down_at)?;
    let picks = mix.rows.checked_mul(mix.k_top)?;
    if site.rows != picks || site.n != mix.out_dim || !mx4_on(tree, mix.rows) {
        return None;
    }
    let tune = mx4_tune(tree, mix.rows);
    if use_prefill(site.rows, &tune) && tree.compute_at(mix.down_at) == Compute::Bf16 {
        return None;
    }
    let forms = Forms {
        x_bf16: site.x_bf16,
        y_bf16: mix.out_bf16,
        g_bf16: mix.w_bf16,
        relu2: false,
        mid_bf16,
        clamp_bits: 0,
    };
    let toks = token_rows(tree, mix.rows);
    let kernel = IntelMxfp4Lanes::fit(site, toks, Some(mix.k_top), forms, &tune)?;
    let reads = [site.x, site.w, site.ids, mix.w_t].map(Read::Node);
    Some(vec![Draft::new(kernel, reads, mix.rows * site.n)])
}

tessera_device::device_rule!(INTEL_LACKS, "intel_mxfp4_dmix", propose_dmix);
