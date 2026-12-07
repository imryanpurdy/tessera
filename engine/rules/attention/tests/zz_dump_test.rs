//! TEMPORARY: dump emitted Intel kernel text for shim design. Delete before commit.

use tessera_attention as _;
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{Dim, Qsa};
use tessera_kernels as _;
use tessera_lower::form::{BF16_FORM, FP8_FORM, INT4_FORM};
use tessera_lower::{Dialect, Pins, Source, lower};
use tessera_testkit::{graphs, scratch};
use tessera_trace::Mask;

mod common;
use common::{conv_graph, dev, ragged_kept};

fn dump(tag: &str, device: &tessera_lower::Device, g: &tessera_graph::Graph, sizes: &[(tessera_graph::DimName, u64)]) {
    let dir = scratch("dump");
    std::fs::create_dir_all(&dir).unwrap();
    match lower(g, 0, sizes, device) {
        Ok(plan) => {
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            eprintln!("DUMP {tag}: {names:?}");
            for step in &plan.steps {
                if let Source::Made(body) = step.kernel.source() {
                    let t = body.text();
                    let text = t.render(Dialect::OpenCl);
                    std::fs::write(
                        dir.join(format!("{tag}__{}.cl", step.kernel.name())),
                        &text,
                    )
                    .unwrap();
                    eprintln!("  wrote {} ({} bytes) params={:?} scalars={:?} lanes={}",
                        step.kernel.name(), text.len(),
                        t.buffers.iter().map(|(n, ty, _)| format!("{ty} {n}")).collect::<Vec<_>>(),
                        t.scalars.iter().map(|(n, ty)| format!("{ty} {n}")).collect::<Vec<_>>(),
                        t.lanes);
                } else {
                    eprintln!("  FIXED {}", step.kernel.name());
                }
            }
        }
        Err(e) => eprintln!("DUMP {tag}: LOWER FAILED {e:?}"),
    }
}

#[test]
fn dump_intel_text() {
    let dir = scratch("dump");
    let _ = std::fs::remove_dir_all(&dir);
    let b70 = dev("intel", "0xe223", 0, 0.0);
    // Listed family over ragged kept rows, f32 KV.
    let g = ragged_kept([2, 32, 64], Mask::Causal, [4, 2, 64], true);
    let sizes = [(Seqs, 2u64), (Rows, 8u64), (Context, 64u64)];
    for rule in ["listed", "listed_fused", "attend", "flash"] {
        let d = b70.clone().favoring(rule);
        dump(&format!("listed64_{rule}"), &d, &g, &sizes);
    }
    // bf16 / fp8 / int4 kept KV through listed.
    for (name, form) in [("bf16", BF16_FORM), ("fp8", FP8_FORM), ("int4", INT4_FORM)] {
        let d = b70
            .clone()
            .favoring("listed")
            .pinned(Pins::default().kept(form));
        dump(&format!("listed64_{name}"), &d, &g, &sizes);
    }
    // Head dims 128 / 256, fused listed.
    for w in [128u64, 256] {
        let gg = ragged_kept([2, 32, 64], Mask::Causal, [4, 2, w], true);
        let d = b70.clone().favoring("listed_fused");
        dump(&format!("fused{w}"), &d, &gg, &sizes);
    }
    // Conv, delta, indexer, qsa.
    let cg = conv_graph(64, 32, 4, 2, true, 2, false);
    dump("conv", &b70.clone().favoring("conv"), &cg, &[(Seqs, 2u64), (Rows, 32u64)]);
    let dr = graphs::delta_rule(&graphs::DeltaRule {
        seqs: 2,
        context: 64,
        max_rows: Some(32),
        heads: 4,
        kv_heads: 4,
        dk: 64,
        dv: 64,
        decay: graphs::Decay::Scalar,
        taps: 0,
    });
    dump("delta", &b70.clone().favoring("delta"), &dr, &[(Seqs, 2u64), (Rows, 32u64)]);
    let qcfg = Qsa {
        compress: 4,
        budget: 8,
        rotary: 8,
        theta: 1e4,
        eps: 1e-6,
        ragged: false,
        mrope: None,
        block_cache: None,
    };
    let qi = graphs::qsa_index(&graphs::QsaIndex {
        seqs: 2,
        context: 64,
        max_rows: None,
        row_scale: 1,
        heads: 2,
        dim: 16,
        compress: qcfg.compress,
        budget: qcfg.budget,
        rotary: qcfg.rotary,
        theta: qcfg.theta,
        eps: qcfg.eps,
        mrope: None,
        block_cache: false,
    });
    dump("qsa_index", &b70.clone().favoring("indexer"), &qi, &[(Seqs, 2u64), (Context, 64u64)]);
    let qa = graphs::qsa_attend(&graphs::QsaAttend {
        seqs: 2,
        context: 64,
        max_rows: None,
        compress: qcfg.compress,
        budget: qcfg.budget,
        mrope: None,
        block_cache: false,
    });
    dump("qsa_attend", &b70.clone().favoring("qsa"), &qa, &[(Seqs, 2u64), (Context, 64u64)]);
    // Paged tables through listed.
    let mut d = b70.clone().favoring("listed");
    d.kept = &tessera_lower::kept::PAGED16;
    dump("listed64_paged", &d, &g, &sizes);
    // join_rope: try on the qsa attend graph (rotary fusion).
    let d = b70.clone().favoring("join_rope");
    dump("join_rope_qa", &d, &qa, &[(Seqs, 2u64), (Context, 64u64)]);
    eprintln!("DIR {}", dir.display());
}
