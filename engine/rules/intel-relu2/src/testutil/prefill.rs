//! Test harness for Intel Xe2 grouped XMX MXFP4 prefill.

use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, DimExpr, Graph, Op, Parts, PathSeg, Placement, Port, Role, Row, Select, Stage,
    TensorType, Weight,
};
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Compute, Device, Pins, Plan, Site, Slot, T, Tree, Wants, lower};
use tessera_testkit::graphs::{push_node, push_picked_entry};

use crate::common::MXFP4_KILL;
use crate::group::{max_tiles, meta_len};
use crate::prefill::{PF_BM, PF_BN, PF_SLM, PF_THREADS, PfKey, match_prefill, pf_load};
use crate::testutil::group::assert_ze_slm;
use crate::testutil::pf_mix::mix_graph;
use crate::testutil::{
    ALONE, CL_SHIM, HOST_RT, RefSpec, b70_platform, bf2f, check_ze_spec, e2m1_decode, e8m0_decode,
    f2bf, other_platform, pack_mx4_block, pack_mx4_edge, ref_mx4_picked, run_host_cl, with_knobs,
};

const CAP16_BITS: u32 = 16.0f32.to_bits();

/// Builds a synthetic grouped metadata buffer matching `#420`.
pub(crate) fn build_meta(ids: &[u32], count: usize, first: usize, bm: usize) -> (Vec<u32>, usize) {
    let rows = ids.len();
    let mt = max_tiles(rows, count, bm).expect("max_tiles");
    let ml = meta_len(rows, count, bm).expect("meta_len");
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); count + 1];
    for (r, &raw) in ids.iter().enumerate() {
        let b = if (raw as usize) >= first && (raw as usize) - first < count {
            (raw as usize) - first
        } else {
            count
        };
        buckets[b].push(r as u32);
    }
    let mut meta = vec![0u32; ml];
    let order_base = 1 + 3 * mt;
    let mut n_tiles = 0usize;
    let mut ord_off = 0usize;
    for (b, list) in buckets.iter().enumerate() {
        for chunk in list.chunks(bm) {
            meta[1 + 3 * n_tiles] = b as u32;
            meta[2 + 3 * n_tiles] = ord_off as u32;
            meta[3 + 3 * n_tiles] = chunk.len() as u32;
            for (i, &row) in chunk.iter().enumerate() {
                meta[order_base + ord_off + i] = row;
            }
            ord_off += chunk.len();
            n_tiles += 1;
        }
    }
    meta[0] = n_tiles as u32;
    (meta, mt)
}

/// Builds a picked MXFP4 graph with optional clamped ReLU^2.
pub fn picked_graph(
    count: u64,
    n: u64,
    k: u64,
    top_k: u64,
    ep: bool,
    x_bf16: bool,
    cap: Option<f32>,
) -> Graph {
    let dt = if x_bf16 { DType::Bf16 } else { DType::F32 };
    let mut g = Graph::new(vec![Dim::bounded(Rows, 2048)]);
    let row_d = DimExpr::from(Rows);
    let tk_d = DimExpr::Const(top_k);
    let n_d = DimExpr::Const(n);
    let k_d = DimExpr::Const(k);
    let ex_d = DimExpr::Const(count);
    let x_shape = if top_k > 1 {
        vec![row_d.clone(), k_d.clone()]
    } else {
        vec![row_d.clone(), tk_d.clone(), k_d.clone()]
    };
    let x_ty = TensorType::new(x_shape, dt);
    let ids_ty = TensorType::new(vec![row_d.clone(), tk_d.clone()], DType::U32);
    let x = push_node(
        &mut g,
        Op::Input { entry: 0, port: 0 },
        vec![],
        x_ty.clone(),
    );
    let ids = push_node(
        &mut g,
        Op::Input { entry: 0, port: 1 },
        vec![],
        ids_ty.clone(),
    );
    let mut w_ty = TensorType::new(vec![ex_d, n_d.clone(), k_d.clone()], dt);
    if ep {
        w_ty.placement = Placement::Split { axis: 0, groups: 0 };
    }
    g.weights.push(Weight {
        path: vec![PathSeg::Field("w".into())],
        ty: w_ty.clone(),
    });
    let w = push_node(&mut g, Op::Weight(0), vec![], w_ty);
    let pick_ty = TensorType::new(vec![row_d.clone(), tk_d.clone(), n_d.clone(), k_d], dt);
    let picked = push_node(&mut g, Op::Select(Select::Gather), vec![w, ids], pick_ty);
    let mat_ty = TensorType::new(vec![row_d, tk_d, n_d], dt);
    let mut out = push_node(&mut g, Op::Matmul, vec![x, picked], mat_ty.clone());
    if let Some(c) = cap {
        let mut stage = |st: Stage, args: Vec<_>| {
            push_node(&mut g, Op::Row(Row(vec![st])), args, mat_ty.clone())
        };
        let s1 = stage(Stage::Scale(c.recip()), vec![out]);
        let th = stage(Stage::Act(Act::Tanh), vec![s1]);
        let s2 = stage(Stage::Scale(c), vec![th]);
        let rl = stage(Stage::Act(Act::Relu), vec![s2]);
        out = stage(Stage::Mul, vec![rl, rl]);
    }
    push_picked_entry(
        &mut g,
        Port {
            role: Role::Logits,
            ty: x_ty,
        },
        Port {
            role: Role::Tokens,
            ty: ids_ty,
        },
        out,
    );
    g
}

/// Checks unscaled E2M1 BF16 LUT and FP32 E8M0 scales.
pub fn pf_scale_fold() {
    let e2m1_bf = |n: u8| -> u16 {
        let sgn = u16::from(n & 8) << 12;
        let mag = u16::from(n & 7);
        let body = match mag {
            0 => 0,
            1 => 0x3f00,
            _ => (mag + 252) << 6,
        };
        sgn | body
    };
    for byte in 0u8..=255 {
        let lo = e2m1_bf(byte & 15);
        let hi = e2m1_bf(byte >> 4);
        assert_eq!(bf2f(lo).to_bits(), e2m1_decode(byte & 15).to_bits());
        assert_eq!(bf2f(hi).to_bits(), e2m1_decode(byte >> 4).to_bits());
    }
    for eb in 0u8..=254 {
        let sc = e8m0_decode(eb);
        assert!(sc.is_finite(), "eb={eb} scale must be finite");
        assert_eq!(eb == 0, sc == 0.0, "eb={eb}: unexpected zero scale");
    }
}

/// Checks `ocloc -device 0xe223` zero-spill and DPAS across variants.
pub fn pf_ocloc_gate() {
    let cases = [
        ("ff_bare", false, false, false, false, 0),
        ("bf_bare", true, false, false, false, 0),
        ("fb_bare", false, true, false, false, 0),
        ("bb_bare", true, true, false, false, 0),
        ("ff_r2", false, false, true, false, 0),
        ("bb_cr2", true, true, true, false, CAP16_BITS),
        ("bb_mcr2", true, true, true, true, CAP16_BITS),
    ];
    for (tag, x_bf16, y_bf16, relu2, mid_bf16, clamp_bits) in cases {
        let key = PfKey {
            x_bf16,
            y_bf16,
            relu2,
            mid_bf16,
            clamp_bits,
        };
        let (src, _) = key.source();
        check_ze_spec(src, &format!("pf_{tag}"), PF_SLM, true);
    }
    // Verify .ze_info reports exact PF_SLM for primary BF16 entry.
    let (src, entry) = PfKey {
        x_bf16: true,
        y_bf16: true,
        relu2: true,
        mid_bf16: true,
        clamp_bits: CAP16_BITS,
    }
    .source();
    assert_ze_slm(src, "pf", entry, PF_SLM);
}

/// Panic-safe guard setting and clearing the runtime kill switch.
pub(crate) struct KillGuard;

#[allow(
    clippy::disallowed_methods,
    reason = "tests verify the runtime kill switch env var"
)]
impl KillGuard {
    pub(crate) fn set() -> Self {
        unsafe { std::env::set_var(MXFP4_KILL, "1") };
        Self
    }
}

#[allow(
    clippy::disallowed_methods,
    reason = "tests verify the runtime kill switch env var"
)]
impl Drop for KillGuard {
    fn drop(&mut self) {
        unsafe { std::env::remove_var(MXFP4_KILL) };
    }
}

/// Builds a lowering tree configured for one device and rank.
pub(crate) fn build_tree<'a>(
    g: &'a Graph,
    rows: u64,
    dev: &Device,
    ranks: usize,
    rank: u32,
) -> (Tree<'a>, T) {
    let parts = Parts::even(ranks);
    let mut tree = Tree::upto(
        g,
        0,
        Wants::ALL,
        &[(Rows, rows)],
        &[],
        &dev.pins,
        dev.kept,
        &parts,
        rank,
    )
    .expect("build tree");
    tree.chip = dev.platform.arch.clone();
    tree.knobs = dev.knobs.clone();
    tree.compute = dev.compute;
    let root = tree.of(g.entries[0].outputs[0].node).expect("root node");
    (tree, root)
}

/// Checks lowering gates for B70, Exact, knob, and kill switch.
pub fn pf_lowering_gate() {
    let mx4 = named("mxfp4").expect("mxfp4");
    let bf16 = named("bf16").expect("bf16");
    let pins = Pins::all(mx4).activations(bf16).outputs(bf16);
    let g_tp1 = picked_graph(512, 4096, 768, 10, false, true, Some(16.0));
    let g_tp4 = picked_graph(512, 1024, 768, 10, false, true, Some(16.0));
    let g_ep4 = picked_graph(512, 4096, 768, 10, true, true, Some(16.0));
    let g_dn = picked_graph(512, 768, 1024, 1, false, true, None);
    let dev_b70 = Device::default()
        .on(b70_platform())
        .pinned(pins.clone())
        .with_compute(Compute::Bf16);
    let dev_b70 = with_knobs(dev_b70, ALONE);
    // Direct match_prefill checks across TP1, TP4, EP4, and down.
    let (t_tp1, r_tp1) = build_tree(&g_tp1, 20, &dev_b70, 1, 0);
    let (s1, k1) = match_prefill(&t_tp1, r_tp1).expect("b70 tp1 up must match");
    assert_eq!((s1.count, s1.repeat, k1.n, k1.k), (512, 10, 4096, 768));
    assert!(k1.relu2 && k1.mid_bf16 && k1.clamp_bits == CAP16_BITS && k1.x_bf16 && k1.y_bf16);
    assert_eq!(k1.max_tiles, max_tiles(200, 512, PF_BM).expect("mt"));

    let dev_f32_mm = Device::default()
        .on(b70_platform())
        .pinned(pins.clone().site(Site::Matmul, F32_FORM))
        .with_compute(Compute::Bf16);
    let dev_f32_mm = with_knobs(dev_f32_mm, ALONE);
    let (t_mm, r_mm) = build_tree(&g_tp4, 20, &dev_f32_mm, 1, 0);
    let (_, k_mm) = match_prefill(&t_mm, r_mm).expect("f32 matmul must match");
    assert!(k_mm.relu2 && !k_mm.mid_bf16 && k_mm.y_bf16);

    // Reject Y grid above u16::MAX while accepting the boundary.
    let mut g_huge = picked_graph(512, 64, 64, 1, false, true, None);
    g_huge.dims[0] = Dim::bounded(Rows, 4_200_000);
    let (t_ok, r_ok) = build_tree(&g_huge, 4_160_000, &dev_b70, 1, 0);
    assert!(match_prefill(&t_ok, r_ok).is_some(), "mt<=65535 must match");
    let (t_hi, r_hi) = build_tree(&g_huge, 4_200_000, &dev_b70, 1, 0);
    assert!(match_prefill(&t_hi, r_hi).is_none(), "mt>65535 must reject");

    let (t_tp4, r_tp4) = build_tree(&g_tp4, 20, &dev_b70, 1, 0);
    let (_, k4) = match_prefill(&t_tp4, r_tp4).expect("b70 tp4 up must match");
    assert_eq!(
        (k4.n, k4.k, k4.relu2, k4.clamp_bits),
        (1024, 768, true, CAP16_BITS)
    );

    let (t_dn, r_dn) = build_tree(&g_dn, 170, &dev_b70, 1, 0);
    let (_, kdn) = match_prefill(&t_dn, r_dn).expect("b70 tp4 down must match");
    assert_eq!(
        (kdn.n, kdn.k, kdn.relu2, kdn.clamp_bits),
        (768, 1024, false, 0)
    );

    let (t_ep4, r_ep4) = build_tree(&g_ep4, 20, &dev_b70, 4, 1);
    let (sep, kep) = match_prefill(&t_ep4, r_ep4).expect("b70 ep4 rank 1 must match");
    assert_eq!(
        (sep.count, sep.first, kep.count, kep.n),
        (128, 128, 128, 4096)
    );
    assert!(kep.relu2 && kep.clamp_bits == CAP16_BITS);

    // Live end-to-end lowering emits intel_mxfp4_group + intel_mxfp4_pf.
    for (tag, g, rows) in [
        ("tp1_up", &g_tp1, 20u64),
        ("tp4_up", &g_tp4, 20u64),
        ("tp4_dn", &g_dn, 170u64),
    ] {
        let plan = lower(g, 0, &[(Rows, rows)], &dev_b70).expect("lower b70");
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert_eq!(
            names,
            ["intel_mxfp4_group", "intel_mxfp4_pf"],
            "{tag}: expected group + prefill, got {names:?}"
        );
    }

    // Negative checks: Exact, non-B70, on=0, decode, and kill switch.
    let dev_exact = dev_b70.clone().with_compute(Compute::Exact);
    let (t_ex, r_ex) = build_tree(&g_tp4, 20, &dev_exact, 1, 0);
    assert!(match_prefill(&t_ex, r_ex).is_none(), "Exact must reject");

    let dev_other = Device::default()
        .on(other_platform())
        .pinned(pins.clone())
        .with_compute(Compute::Bf16);
    let (t_ot, r_ot) = build_tree(&g_tp4, 20, &dev_other, 1, 0);
    assert!(match_prefill(&t_ot, r_ot).is_none(), "non-B70 must reject");

    let mut dev_off = dev_b70.clone();
    dev_off
        .knobs
        .parse("intel_picked_mxfp4:on=0")
        .expect("knob");
    let (t_off, r_off) = build_tree(&g_tp4, 20, &dev_off, 1, 0);
    assert!(match_prefill(&t_off, r_off).is_none(), "on=0 must reject");

    let (t_dec, r_dec) = build_tree(&g_tp4, 4, &dev_b70, 1, 0);
    assert!(match_prefill(&t_dec, r_dec).is_none(), "M=40 stays decode");

    for (tag, dev, rows) in [
        ("exact", &dev_exact, 20u64),
        ("other", &dev_other, 20u64),
        ("off", &dev_off, 20u64),
        ("decode", &dev_b70, 4u64),
    ] {
        let p = lower(&g_tp4, 0, &[(Rows, rows)], dev).expect("lower neg");
        assert!(
            p.steps.iter().all(|s| s.kernel.name() != "intel_mxfp4_pf"),
            "{tag}: must not pick intel_mxfp4_pf"
        );
    }
    {
        let _guard = KillGuard::set();
        let (t_kill, r_kill) = build_tree(&g_tp4, 20, &dev_b70, 1, 0);
        assert!(match_prefill(&t_kill, r_kill).is_none(), "kill must reject");
        let p_kill = lower(&g_tp4, 0, &[(Rows, 20)], &dev_b70).expect("lower kill");
        assert!(
            p_kill
                .steps
                .iter()
                .all(|s| s.kernel.name() != "intel_mxfp4_pf"),
            "kill switch must disable prefill"
        );
    }
    // Verify pf_load scales weight reads by super-tile count.
    let g_hot = picked_graph(4, 128, 64, 10, false, true, None);
    let (t_hot, r_hot) = build_tree(&g_hot, 40, &dev_b70, 1, 0);
    let (_, k_hot) = match_prefill(&t_hot, r_hot).expect("hot super-tile match");
    let ld = pf_load(&k_hot, 0).expect("pf_load");
    let want_tiles = 400usize.div_ceil(PF_BM);
    let want_w = (want_tiles * 128 * (64 / 32) * 17) as f64;
    assert_eq!(ld.reads[1], want_w, "pf_load weight bytes must match tiles");
    assert_eq!(PF_BM, 64);
    assert_eq!(PF_SLM, 18_432);

    // Odd and even prefill rows lower to identical prefill entries.
    let mut want_entry = String::new();
    for rows in [17u64, 18, 24, 32, 33, 64, 256] {
        let plan = lower(&g_tp4, 0, &[(Rows, rows)], &dev_b70).expect("lower odd/even");
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert_eq!(names, ["intel_mxfp4_group", "intel_mxfp4_pf"]);
        let entry = plan.steps[1].kernel.entry().to_string();
        if want_entry.is_empty() {
            want_entry = entry;
        } else {
            assert_eq!(entry, want_entry, "rows={rows} changed prefill entry");
        }
    }
}

/// Formats a byte slice as a C array initializer.
fn fmt_u8(vals: &[u8]) -> String {
    vals.iter()
        .map(|v| format!("{v}u"))
        .collect::<Vec<_>>()
        .join(",")
}

/// Formats a u32 slice as a C array initializer.
fn fmt_u32(vals: &[u32]) -> String {
    vals.iter()
        .map(|v| format!("{v}u"))
        .collect::<Vec<_>>()
        .join(",")
}

/// Formats a f32 slice as a C array initializer.
fn fmt_f32(vals: &[f32]) -> String {
    vals.iter()
        .map(|v| format!("{v:.8e}f"))
        .collect::<Vec<_>>()
        .join(",")
}

/// Formats a u16 slice as a C array initializer.
fn fmt_u16(vals: &[u16]) -> String {
    vals.iter()
        .map(|v| format!("{v}u"))
        .collect::<Vec<_>>()
        .join(",")
}

/// Runs one host-C CPU parity case against Rust reference.
#[allow(clippy::too_many_arguments)]
fn check_host_case(
    tag: &str,
    spec: RefSpec,
    x: &[f32],
    w: &[u8],
    ids: &[u32],
    corrupt_byte: Option<(usize, u8)>,
    expect_fail: bool,
) {
    let key = PfKey {
        x_bf16: spec.x_bf16,
        y_bf16: spec.y_bf16,
        relu2: spec.relu2,
        mid_bf16: spec.mid_bf16,
        clamp_bits: spec.clamp_bits,
    };
    let (ksrc, entry) = key.source();
    let unit = format!("{CL_SHIM}\n{ksrc}");
    let mut w_run = w.to_vec();
    if let Some((pos, mask)) = corrupt_byte {
        w_run[pos] ^= mask;
    }
    let want = ref_mx4_picked(x, w, ids, spec);
    let (meta, mt) = build_meta(ids, spec.count, spec.first, PF_BM);
    let x_decl = if spec.x_bf16 {
        let xb: Vec<u16> = x.iter().map(|&v| f2bf(v)).collect();
        format!("static const ushort g_x[] = {{{}}};", fmt_u16(&xb))
    } else {
        format!("static const float g_x[] = {{{}}};", fmt_f32(x))
    };
    let x_ty = if spec.x_bf16 {
        "const ushort*"
    } else {
        "const float*"
    };
    let y_ty = if spec.y_bf16 { "ushort*" } else { "float*" };
    let y_decl = if spec.y_bf16 {
        format!("static ushort g_y[{}];", spec.rows * spec.n)
    } else {
        format!("static float g_y[{}];", spec.rows * spec.n)
    };
    let get_y = if spec.y_bf16 {
        "bf2f_h(g_y[i])"
    } else {
        "g_y[i]"
    };
    let gx = spec.n.div_ceil(PF_BN);
    let driver = format!(
        "{HOST_RT}
extern void {entry}({x_ty}, const uchar*, const uint*, {y_ty}, uint, uint, uint, uint, uint, uint, uint);
{x_decl}
static const uchar g_w[] = {{{w_init}}};
static const uint g_meta[] = {{{m_init}}};
static const float g_want[] = {{{want_init}}};
{y_decl}
static void invoke(void) {{
    {entry}(g_x, g_w, g_meta, g_y, {n}u, {k}u, {cnt}u, {strd}u, {off}u, {rep}u, {mt}u);
}}
int main(void) {{
    run_grid({gx}u, {mt}u, {PF_THREADS}, invoke);
    double dot = 0.0, na = 0.0, nb = 0.0, max_d = 0.0;
    size_t total = {total};
    for (size_t i = 0; i < total; i++) {{
        float got = {get_y};
        float ref = g_want[i];
        double d = fabs((double)got - (double)ref);
        if (d > max_d) max_d = d;
        dot += (double)got * (double)ref;
        na += (double)got * (double)got;
        nb += (double)ref * (double)ref;
    }}
    double cos_v = (na == 0.0 && nb == 0.0) ? 1.0 : dot / (sqrt(na) * sqrt(nb) + 1e-30);
    int bad = (cos_v < 0.9995) || (na == 0.0 && nb > 0.0) || (na > 0.0 && nb == 0.0);
    if ({exp_fail}) {{
        if (!bad) {{
            fprintf(stderr, \"negative control did not trip bad: cos=%f max=%e\\n\", cos_v, max_d);
            return 1;
        }}
        return 0;
    }}
    if (bad) {{
        fprintf(stderr, \"{tag}: cos=%f max_d=%e na=%e nb=%e\\n\", cos_v, max_d, na, nb);
        return 1;
    }}
    return 0;
}}
",
        w_init = fmt_u8(&w_run),
        m_init = fmt_u32(&meta),
        want_init = fmt_f32(&want),
        n = spec.n,
        k = spec.k,
        cnt = spec.count,
        strd = spec.stride,
        off = spec.offset,
        rep = spec.repeat,
        total = spec.rows * spec.n,
        exp_fail = usize::from(expect_fail),
    );
    run_host_cl(tag, &[(tag, unit)], &driver);
}

/// Generates deterministic activations with sign and saturation spread.
pub(crate) fn make_x(rows: usize, k: usize, scale: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * k);
    let mut st: u64 = 0x55aa_1337_beef_cafe;
    for _ in 0..rows * k {
        st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let u = ((st >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

/// Runs comprehensive host-C CPU parity tests plus negative control.
pub fn pf_cpu_parity() {
    // Case 1: clamped_relu2 saturation, odd N=67, K=96, repeat=2, BF16 I/O.
    let spec1 = RefSpec {
        rows: 36,
        n: 67,
        k: 96,
        count: 4,
        stride: 72,
        offset: 3,
        repeat: 2,
        first: 0,
        x_bf16: true,
        y_bf16: true,
        relu2: true,
        mid_bf16: true,
        clamp_bits: CAP16_BITS,
    };
    let x1 = make_x(spec1.rows / spec1.repeat, spec1.k, 12.0);
    let w1 = pack_mx4_edge(spec1.count, spec1.stride, spec1.k, 11);
    let ids1: Vec<u32> = (0..spec1.rows).map(|r| (r % 4) as u32).collect();
    check_host_case("pf_sat_bb", spec1, &x1, &w1, &ids1, None, false);

    // Case 2: EP4 mixed OOB, hot expert, bare F32.
    let spec2 = RefSpec {
        rows: 40,
        n: 131,
        k: 64,
        count: 6,
        stride: 131,
        offset: 0,
        repeat: 4,
        first: 4,
        x_bf16: false,
        y_bf16: false,
        relu2: false,
        mid_bf16: false,
        clamp_bits: 0,
    };
    let x2 = make_x(spec2.rows / spec2.repeat, spec2.k, 1.5);
    let w2 = pack_mx4_edge(spec2.count, spec2.stride, spec2.k, 29);
    let ids2: Vec<u32> = (0..spec2.rows)
        .map(|r| match r % 5 {
            0 => 2,  // below first (OOB)
            1 => 4,  // hot expert (>16 rows)
            2 => 4,  // hot expert (>16 rows)
            3 => 9,  // upper owned boundary
            _ => 12, // above first+count (OOB)
        })
        .collect();
    check_host_case("pf_ep_oob", spec2, &x2, &w2, &ids2, None, false);

    // Case 3: all-OOB rows must emit exact zeros.
    let ids_oob = vec![99u32; spec2.rows];
    check_host_case("pf_all_oob", spec2, &x2, &w2, &ids_oob, None, false);

    // Case 4: unclamped relu2, K=768, N=65, BF16->F32.
    let spec4 = RefSpec {
        rows: 20,
        n: 65,
        k: 768,
        count: 3,
        stride: 65,
        offset: 0,
        repeat: 10,
        first: 0,
        x_bf16: true,
        y_bf16: false,
        relu2: true,
        mid_bf16: false,
        clamp_bits: 0,
    };
    let x4 = make_x(spec4.rows / spec4.repeat, spec4.k, 0.5);
    let w4 = pack_mx4_edge(spec4.count, spec4.stride, spec4.k, 43);
    let ids4: Vec<u32> = (0..spec4.rows).map(|r| (r % 3) as u32).collect();
    check_host_case("pf_k768_bf", spec4, &x4, &w4, &ids4, None, false);

    // Case 5: K=32 minimum depth, N=1 minimum width, F32->BF16.
    let spec5 = RefSpec {
        rows: 18,
        n: 1,
        k: 32,
        count: 2,
        stride: 4,
        offset: 2,
        repeat: 1,
        first: 0,
        x_bf16: false,
        y_bf16: true,
        relu2: true,
        mid_bf16: false,
        clamp_bits: CAP16_BITS,
    };
    let x5 = make_x(spec5.rows, spec5.k, 3.0);
    let w5 = pack_mx4_edge(spec5.count, spec5.stride, spec5.k, 61);
    let ids5: Vec<u32> = (0..spec5.rows).map(|r| (r & 1) as u32).collect();
    check_host_case("pf_min_fb", spec5, &x5, &w5, &ids5, None, false);

    // Case 6: multi-row-tile weight reuse (40, 18 rows + OOB).
    let mut ids6 = Vec::with_capacity(64);
    ids6.extend(std::iter::repeat_n(0u32, 40));
    ids6.extend(std::iter::repeat_n(2u32, 18));
    ids6.extend(std::iter::repeat_n(99u32, 6));
    let spec6 = RefSpec {
        rows: ids6.len(),
        n: 67,
        k: 96,
        count: 4,
        stride: 72,
        offset: 3,
        repeat: 2,
        first: 0,
        x_bf16: true,
        y_bf16: true,
        relu2: true,
        mid_bf16: false,
        clamp_bits: CAP16_BITS,
    };
    let x6 = make_x(spec6.rows / spec6.repeat, spec6.k, 1.8);
    let w6 = pack_mx4_edge(spec6.count, spec6.stride, spec6.k, 73);
    check_host_case("pf_super_r40_bb", spec6, &x6, &w6, &ids6, None, false);

    // Case 7: 70-row hot expert across 64+6 super-tiles.
    let mut ids7 = Vec::with_capacity(88);
    ids7.extend(std::iter::repeat_n(1u32, 70));
    ids7.extend(std::iter::repeat_n(0u32, 16));
    ids7.extend(std::iter::repeat_n(2u32, 2));
    let spec7 = RefSpec {
        rows: ids7.len(),
        n: 131,
        k: 64,
        count: 3,
        stride: 131,
        offset: 0,
        repeat: 1,
        first: 0,
        x_bf16: false,
        y_bf16: false,
        relu2: true,
        mid_bf16: false,
        clamp_bits: 0,
    };
    let x7 = make_x(spec7.rows, spec7.k, 0.7);
    let w7 = pack_mx4_edge(spec7.count, spec7.stride, spec7.k, 89);
    check_host_case("pf_super_r70_ff", spec7, &x7, &w7, &ids7, None, false);

    // Case 8: exact 64, 32, 16, and 1 sub-tile counts.
    let mut ids8 = Vec::with_capacity(113);
    ids8.extend(std::iter::repeat_n(0u32, 64));
    ids8.extend(std::iter::repeat_n(1u32, 32));
    ids8.extend(std::iter::repeat_n(2u32, 16));
    ids8.push(3u32);
    let spec8 = RefSpec {
        rows: ids8.len(),
        n: 65,
        k: 64,
        count: 4,
        stride: 68,
        offset: 1,
        repeat: 1,
        first: 0,
        x_bf16: true,
        y_bf16: false,
        relu2: false,
        mid_bf16: false,
        clamp_bits: 0,
    };
    let x8 = make_x(spec8.rows, spec8.k, 1.1);
    let w8 = pack_mx4_edge(spec8.count, spec8.stride, spec8.k, 101);
    check_host_case("pf_super_exact", spec8, &x8, &w8, &ids8, None, false);

    // Negative control: corrupt one scale byte on multi-tile expert.
    let row_bytes7 = (spec7.k / 32) * 17;
    let sc7 = spec7.stride * row_bytes7;
    let sc7_mask = w7[sc7] ^ w7[sc7].saturating_add(10);
    check_host_case(
        "pf_super_neg",
        spec7,
        &x7,
        &w7,
        &ids7,
        Some((sc7, sc7_mask)),
        true,
    );

    // Negative control: corrupt one scale byte, bad predicate trips.
    let row_bytes5 = (spec5.k / 32) * 17;
    let scale_byte = spec5.offset * row_bytes5;
    check_host_case(
        "pf_neg_sc",
        spec5,
        &x5,
        &w5,
        &ids5,
        Some((scale_byte, 0x04)),
        true,
    );
    // Negative control: corrupt one nibble byte, bad predicate trips.
    check_host_case(
        "pf_neg_nib",
        spec5,
        &x5,
        &w5,
        &ids5,
        Some((scale_byte + 1, 0x77)),
        true,
    );

    // Case 9: post-DPAS FP32 scaling across extreme eb={0,1,253,254}.
    let spec9 = RefSpec {
        rows: 8,
        n: 64,
        k: 64,
        count: 4,
        stride: 64,
        offset: 0,
        repeat: 1,
        first: 0,
        x_bf16: true,
        y_bf16: false,
        relu2: false,
        mid_bf16: false,
        clamp_bits: 0,
    };
    let ebs = [254u8, 1, 0, 253];
    let x_scales = [
        f32::from_bits(7u32 << 23),
        f32::from_bits(247u32 << 23),
        1.0f32,
        f32::from_bits(8u32 << 23),
    ];
    let mut w9 = Vec::with_capacity(4 * 64 * 2 * 17);
    for (e, &eb) in ebs.iter().enumerate() {
        for c in 0..64usize {
            for b in 0..2usize {
                let mut nibs = [0u8; 32];
                for (j, slot) in nibs.iter_mut().enumerate() {
                    *slot = ((e * 7 + c * 3 + b * 5 + j) & 15) as u8;
                }
                w9.extend_from_slice(&pack_mx4_block(eb, &nibs));
            }
        }
    }
    let mut x9 = Vec::with_capacity(8 * 64);
    for r in 0..8usize {
        let sc = x_scales[r % 4];
        for j in 0..64usize {
            let sign = if (r + j) & 1 == 0 { 1.0 } else { -0.5 };
            x9.push(sign * sc);
        }
    }
    let ids9: Vec<u32> = (0..8).map(|r| (r % 4) as u32).collect();
    check_host_case("pf_extreme_eb", spec9, &x9, &w9, &ids9, None, false);
}

/// One Mistral 5 Nano prefill card parity and timing case.
#[derive(Clone, Copy, Debug)]
pub struct PfCardCase {
    pub name: &'static str,
    pub rows: usize,
    pub experts: usize,
    pub k_top: usize,
    pub n: usize,
    pub k: usize,
    pub cap: Option<f32>,
    pub with_mix: bool,
}

/// Returns TP4 Mistral 5 Nano prefill card cases (`rows=256, 2048`).
pub fn pf_card_cases() -> Vec<PfCardCase> {
    [
        ("up_cr2_r256", 256, 1024, 768, Some(16.0), false),
        ("down_mix_r256", 256, 768, 1024, None, true),
        ("up_cr2_r2048", 2048, 1024, 768, Some(16.0), false),
        ("down_mix_r2048", 2048, 768, 1024, None, true),
    ]
    .into_iter()
    .map(|(name, rows, n, k, cap, with_mix)| PfCardCase {
        name,
        rows,
        experts: 512,
        k_top: 10,
        n,
        k,
        cap,
        with_mix,
    })
    .collect()
}

/// Builds one BF16 `up+clamped_relu2` or `down+mix` graph.
pub fn pf_card_graph(c: &PfCardCase) -> Graph {
    pf_case_graph(c, true)
}

/// Builds one graph for `c` using F32 or BF16 dtypes.
pub fn pf_case_graph(c: &PfCardCase, bf16: bool) -> Graph {
    if c.with_mix {
        mix_graph(
            c.experts as u64,
            c.k_top as u64,
            c.n as u64,
            c.k as u64,
            bf16,
            false,
        )
    } else {
        picked_graph(
            c.experts as u64,
            c.n as u64,
            c.k as u64,
            c.k_top as u64,
            false,
            bf16,
            c.cap,
        )
    }
}

/// Lowers `g` on B70 BF16 with MXFP4 on or off.
pub fn pf_card_plan(g: &Graph, rows: usize, on: bool) -> Plan {
    let mx4 = named("mxfp4").expect("mxfp4");
    let pins = Pins::all(mx4).activations(BF16_FORM).outputs(BF16_FORM);
    let dev = Device::default()
        .on(b70_platform())
        .pinned(pins)
        .with_compute(Compute::Bf16);
    let knobs = if on { ALONE } else { "intel_picked_mxfp4:on=0" };
    let dev = with_knobs(dev, knobs);
    lower(g, 0, &[(Rows, rows as u64)], &dev).expect("lower card plan")
}

/// Returns true when two plan slots do not overlap.
fn slot_disjoint(a: &Slot, b: &Slot) -> bool {
    a.buffer != b.buffer || a.offset + a.bytes() <= b.offset || b.offset + b.bytes() <= a.offset
}

/// Checks whether the final step's output survives untouched.
fn output_survives(plan: &Plan) -> bool {
    let Some(last) = plan.steps.last() else {
        return false;
    };
    let out = last.write;
    plan.outputs.first().map(|o| o.slot) == Some(out)
        && last.also.iter().all(|w| slot_disjoint(&out, w))
}

/// CPU gate checking card plans lower cleanly and survive.
pub fn pf_cases_readable() {
    for c in pf_card_cases() {
        let g = pf_card_graph(&c);
        let fast = pf_card_plan(&g, c.rows, true);
        let names: Vec<&str> = fast.steps.iter().map(|s| s.kernel.name()).collect();
        let want: &[&str] = if c.with_mix {
            &["intel_mxfp4_group", "intel_mxfp4_pf", "intel_mxfp4_pf_mix"]
        } else {
            &["intel_mxfp4_group", "intel_mxfp4_pf"]
        };
        assert_eq!(names, want, "{}: unexpected plan {names:?}", c.name);
        assert_eq!(fast.inputs[0].form.name(), "bf16", "{}: x form", c.name);
        assert_eq!(
            fast.outputs[0].slot.form.name(),
            "bf16",
            "{}: out form",
            c.name
        );
        assert!(
            fast.steps[1]
                .kernel
                .entry()
                .starts_with("intel_mxfp4_pf_bb"),
            "{}: expected bf16 pf entry, got {}",
            c.name,
            fast.steps[1].kernel.entry()
        );
        if c.with_mix {
            assert_eq!(
                fast.steps[2].kernel.entry().as_ref(),
                "intel_mxfp4_pf_mix_bbb",
                "{}: expected bf16 pf_mix entry",
                c.name
            );
            let dn = fast.steps[1].write;
            let mx = &fast.steps[2];
            assert!(
                slot_disjoint(&dn, &mx.write),
                "{}: mix clobbers down",
                c.name
            );
            assert!(
                mx.also.iter().all(|w| slot_disjoint(&dn, w)),
                "{}: mix also clobbers down",
                c.name
            );
        }
        assert!(output_survives(&fast), "{}: output slot clobbered", c.name);
        let generic = pf_card_plan(&g, c.rows, false);
        assert!(
            generic
                .steps
                .iter()
                .all(|s| !s.kernel.name().starts_with("intel_mxfp4_")),
            "{}: on=0 must avoid intel_mxfp4 kernels",
            c.name
        );
    }
}

/// Generates deterministic packed weights, inputs, picks, and gates.
pub fn pf_card_inputs(c: &PfCardCase, seed: u64) -> (Vec<u8>, Vec<f32>, Vec<u32>, Vec<f32>) {
    let blks = c.k / 32;
    let row_bytes = blks * 17;
    // Build a 1024-block deterministic table and tile with salt.
    let pool_blks = 1024usize;
    let mut pool = Vec::with_capacity(pool_blks * 17);
    let mut st = seed ^ 0x9e37_79b9_7f4a_7c15;
    for _ in 0..pool_blks {
        st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let eb = 121u8 + ((st >> 56) as u8 % 6);
        let mut nibs = [0u8; 32];
        for slot in &mut nibs {
            st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            *slot = ((st >> 60) & 15) as u8;
        }
        pool.extend_from_slice(&pack_mx4_block(eb, &nibs));
    }
    let total_rows = c.experts * c.n;
    let mut w = vec![0u8; total_rows * row_bytes];
    for r in 0..total_rows {
        let base = ((r * 37) % (pool_blks - blks)) * 17;
        w[r * row_bytes..(r + 1) * row_bytes].copy_from_slice(&pool[base..base + row_bytes]);
    }
    let x_rows = if c.with_mix { c.rows * c.k_top } else { c.rows };
    let x = make_x(x_rows, c.k, 0.35);
    let mut ids = Vec::with_capacity(c.rows * c.k_top);
    let mut gates = Vec::with_capacity(c.rows * c.k_top);
    for t in 0..c.rows {
        let mut sum = 0.0f32;
        let g_start = gates.len();
        for s in 0..c.k_top {
            let ex = if s < 4 {
                (t * 7 + s * 3) % c.experts.min(32)
            } else {
                (t * 13 + s * 29 + 17) % c.experts
            };
            ids.push(ex as u32);
            let gv = 0.05 + (((t * 11 + s * 5) % 17) as f32) * 0.01;
            gates.push(gv);
            sum += gv;
        }
        for gv in &mut gates[g_start..] {
            *gv /= sum;
        }
    }
    (w, x, ids, gates)
}
