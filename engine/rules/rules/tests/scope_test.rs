//! Plan-row knob scoping for `bf16_multi` SwiGLU and `gdn_ab`.

use tessera_rule_cases::testing::cuda::cuda_host;
use tessera_rule_cases::testing::scope;
use tessera_rules as _;

use tessera_gpukit::backend::Backend;
use tessera_graph::Dim;
use tessera_graph::DimName::Rows;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Pins, Shape, Source, lower};
use tessera_testkit::graphs::{GdnAb, Swiglu, gdn_ab, linear, swiglu};

#[test]
fn rules_knob_scope() {
    let devs = |arch| {
        let b = Device::default().on(cuda_host(arch, "NVIDIA GB10", 99 * 1024, true, None));
        let p = Pins::all(BF16_FORM).outputs(F32_FORM);
        (
            b.clone().pinned(p.clone()),
            b.pinned(p.activations(BF16_FORM)),
        )
    };
    let ((m, g), (m1, g1)) = (devs("sm_121a"), devs("sm_121"));
    let s = Swiglu {
        k: 2048,
        n: 512,
        max_rows: 16,
        flip: false,
    };
    scope::gt(swiglu(&s), &m, "cuda_bf16_multi:warps=1", [32, 64]);
    let gab = GdnAb {
        k: 2048,
        n: 32,
        max_rows: 16,
    };
    scope::gt(gdn_ab(&gab), &g, "cuda_gdn_ab:warps=8", [256, 128]);
    let pg = lower(&gdn_ab(&gab), 0, &[(Rows, 1)], &g1).unwrap();
    let kg = &pg
        .steps
        .iter()
        .find(|x| x.kernel.name() == "cuda_gdn_ab")
        .unwrap()
        .kernel;
    assert_eq!(kg.shape(), Some(Shape::grid((64, 1), 256)));
    let chk = |gr: &tessera_graph::Graph, r, d: &Device| {
        let p = lower(gr, 0, &[(Rows, r)], &d.clone().favoring("cuda_bf16_multi")).unwrap();
        let k = &p
            .steps
            .iter()
            .find(|x| x.rule == "cuda_bf16_multi")
            .unwrap()
            .kernel;
        let Shape::Grid { threads, .. } = k.shape().unwrap() else {
            unreachable!()
        };
        let Source::Fixed { text, .. } = k.source() else {
            unreachable!()
        };
        (threads, text[Backend::Cuda].contains("BM_UNROLL2 1"))
    };
    let (l2, l6) = (
        linear(&[Dim::bounded(Rows, 16)], 2048, 512),
        linear(&[Dim::bounded(Rows, 16)], 6144, 512),
    );
    assert_eq!(
        (chk(&l2, 4, &m1), chk(&l6, 4, &m1), chk(&l6, 8, &m1)),
        ((128, false), (256, true), (128, false))
    );
    let sw = swiglu(&Swiglu { k: 6144, ..s });
    assert_eq!((chk(&sw, 8, &m1).0, chk(&sw, 8, &g1).0), (128, 256));
}
