//! Picked MXFP4 matmul of few rows, with optional clamped ReLU^2.

use tessera_device::form_bf16;
use tessera_lower::form::writable;
use tessera_lower::{Compute, Draft, Read, T, Tree};

use crate::INTEL_LACKS;
use crate::common::{check_site, match_relu2, mx4_on, mx4_tune, token_rows, use_prefill};
use crate::flight::{Forms, IntelMxfp4Lanes};

fn propose_dec(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let y_bf16 = form_bf16(writable(tree.node(at).form))?;
    let (mat, relu2, mid_bf16, clamp_bits) = match match_relu2(tree, at) {
        Some((m, mid, cb)) => (m, true, mid, cb),
        None => (at, false, false, 0),
    };
    let site = check_site(tree, mat)?;
    if tree.elements(at) != site.rows.checked_mul(site.n)? || !mx4_on(tree, site.x_rows) {
        return None;
    }
    let tune = mx4_tune(tree, site.x_rows);
    if use_prefill(site.rows, &tune) && tree.compute_at(mat) == Compute::Bf16 {
        return None;
    }
    let forms = Forms {
        x_bf16: site.x_bf16,
        y_bf16,
        g_bf16: false,
        relu2,
        mid_bf16,
        clamp_bits,
    };
    let toks = token_rows(tree, site.x_rows);
    let kernel = IntelMxfp4Lanes::fit(site, toks, None, forms, &tune)?;
    let reads = [site.x, site.w, site.ids].map(Read::Node);
    Some(vec![Draft::new(kernel, reads, site.rows * site.n)])
}

tessera_device::device_rule!(INTEL_LACKS, "intel_mxfp4_dec", propose_dec);
