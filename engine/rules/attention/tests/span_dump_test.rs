//! Scratch: dump the generated conv_span source per dialect. (temporary)

#[allow(dead_code)]
mod common;

use common::{conv_graph, dev};
use tessera_attention as _;
use tessera_kernels as _;
use tessera_graph::DimName::{Rows, Seqs};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Pins, Source, lower};

#[test]
fn dump_span_sources() {
    for (width, taps, dilation) in [(64u64, 4u64, 3u32), (2048, 4, 3)] {
        let g = conv_graph(width, 512, taps, dilation, false, 0, true);
        let base = dev("intel", "bmg", 0, 0.0);
        let d = base.pinned(Pins::all(BF16_FORM)).favoring("conv_span");
        let plan = lower(&g, 0, &[(Seqs, 1), (Rows, 32)], &d).unwrap();
        println!(
            "names: {:?}",
            plan.steps.iter().map(|s| s.kernel.name()).collect::<Vec<_>>()
        );
        let step = plan
            .steps
            .iter()
            .find(|s| s.kernel.name().starts_with("conv_span"))
            .expect("conv_span step");
        let Source::Made(body) = step.kernel.source() else {
            panic!("expected made body");
        };
        let text = body.text();
        let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
        let cl = text.bounded(tessera_codegen::Dialect::OpenCl, Some(256));
        let cu = text.render(tessera_codegen::Dialect::Cuda);
        std::fs::write(dir.join(format!("span_w{width}_d{dilation}.cl")), &cl).unwrap();
        std::fs::write(dir.join(format!("span_w{width}_d{dilation}.cu")), &cu).unwrap();
        println!(
            "w={width} d={dilation} entry={} cl={}B cu={}B",
            body.entry,
            cl.len(),
            cu.len()
        );
        println!("launches={}", step.kernel.launches(step).len());
    }
}
