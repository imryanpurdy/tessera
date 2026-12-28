//! Gates for Intel Xe2 coalesced `intel_mxfp4_pf_mix` kernel.

use std::fmt::Write as _;
use std::path::Path;

use tessera_graph::DimName::Rows;
use tessera_graph::{
    DType, Dim, DimExpr, Entry, EntryKind, Graph, Op, Output, PathSeg, Placement, Port, Role,
    Select, TensorType,
};
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Compute, Device, Pins, Site, lower};
use tessera_testkit::graphs::push_node;

use crate::group::{GROUP_KERNEL, GROUP_THREADS, group_groups, max_tiles, meta_len};
use crate::pf_mix::{PF_MIX_MAX_GX, PF_MIX_THREADS, PfMixKey, pf_mix_grid, propose_pf_mix};
use crate::prefill::{PF_BM, PF_BN, PF_THREADS, PfKey};
use crate::testutil::group::{GROUP_SHIM, group_rt};
use crate::testutil::prefill::{KillGuard, PfCardCase, build_tree, make_x};
use crate::testutil::{
    ALONE, CL_SHIM, HOST_RT, RefSpec, b70_platform, bf2f, bf16_bytes, check_ze_spec, e2m1_decode,
    e8m0_decode, f2bf, other_platform, pack_mx4_block, ref_mx4_picked, ref_relu2, round_bf16,
    run_host_cl, with_knobs,
};

/// Builds one picked MXFP4 down-projection followed by `Op::Mix(1)`.
pub(crate) fn mix_graph(experts: u64, k_top: u64, n: u64, k: u64, bf16: bool, ep: bool) -> Graph {
    let dt = if bf16 { DType::Bf16 } else { DType::F32 };
    let mut g = Graph::new(vec![Dim::bounded(Rows, 2048)]);
    let [r, tk, nd, kd, exd] = [
        DimExpr::from(Rows),
        DimExpr::Const(k_top),
        DimExpr::Const(n),
        DimExpr::Const(k),
        DimExpr::Const(experts),
    ];
    let mk = |shape, d| TensorType::new(shape, d);
    let x_ty = mk(vec![r.clone(), tk.clone(), kd.clone()], dt);
    let id_ty = mk(vec![r.clone(), tk.clone()], DType::U32);
    let g_ty = mk(vec![r.clone(), tk.clone()], dt);
    let mut w_ty = mk(vec![exd, nd.clone(), kd.clone()], dt);
    if ep {
        w_ty.placement = Placement::Split { axis: 0, groups: 0 };
    }
    g.weights.push(tessera_graph::Weight {
        path: vec![PathSeg::Field("w".into())],
        ty: w_ty.clone(),
    });
    let mut add = |op, args, ty| push_node(&mut g, op, args, ty);
    let x = add(Op::Input { entry: 0, port: 0 }, vec![], x_ty.clone());
    let ids = add(Op::Input { entry: 0, port: 1 }, vec![], id_ty.clone());
    let gw = add(Op::Input { entry: 0, port: 2 }, vec![], g_ty.clone());
    let w = add(Op::Weight(0), vec![], w_ty);
    let wp = add(
        Op::Select(Select::Gather),
        vec![w, ids],
        mk(vec![r.clone(), tk.clone(), nd.clone(), kd], dt),
    );
    let down = add(
        Op::Matmul,
        vec![x, wp],
        mk(vec![r.clone(), tk, nd.clone()], dt),
    );
    let out = add(Op::Mix(1), vec![down, gw], mk(vec![r, nd], dt));
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![
            Port {
                role: Role::Logits,
                ty: x_ty,
            },
            Port {
                role: Role::Tokens,
                ty: id_ty,
            },
            Port {
                role: Role::Logits,
                ty: g_ty,
            },
        ],
        outputs: vec![Output {
            role: Role::Logits,
            node: out,
        }],
    });
    g
}

/// Checks `ocloc -device 0xe223` zero-spill and zero-SLM variants.
pub fn pf_mix_ocloc_gate() {
    for mid_bf16 in [false, true] {
        for g_bf16 in [false, true] {
            for y_bf16 in [false, true] {
                let key = PfMixKey {
                    mid_bf16,
                    g_bf16,
                    y_bf16,
                };
                let (src, entry) = key.source();
                check_ze_spec(src, entry, 0, false);
            }
        }
    }
}

/// Checks `intel_mxfp4_pf_mix` lowering, odd/even invariance, and fallbacks.
pub fn pf_mix_lowering_gate() {
    let mx4 = named("mxfp4").expect("mxfp4");
    let g_bf = mix_graph(512, 10, 768, 1024, true, false);
    let g_f32 = mix_graph(512, 10, 768, 4096, false, false);
    let g_ep = mix_graph(512, 10, 768, 1024, true, true);

    let pins_bf = Pins::all(mx4).activations(BF16_FORM).outputs(BF16_FORM);
    let pins_f32 = Pins::all(mx4).activations(F32_FORM).outputs(F32_FORM);
    let pins_f32_mm = Pins::all(mx4)
        .activations(BF16_FORM)
        .outputs(BF16_FORM)
        .site(Site::Matmul, F32_FORM);

    let dev_on = |chip, pins| {
        let dev = Device::default().on(chip).pinned(pins);
        with_knobs(dev.with_compute(Compute::Bf16), ALONE)
    };
    let dev_bf = dev_on(b70_platform(), pins_bf.clone());
    let mut b70_hw = b70_platform();
    b70_hw.name = "Intel(R) Arc(TM) Pro B70 Graphics".into();
    let dev_hw = dev_on(b70_hw, pins_bf.clone());
    let dev_f32 = dev_on(b70_platform(), pins_f32);
    let dev_f32_mm = dev_on(b70_platform(), pins_f32_mm);
    let dev_ep = dev_bf.clone().ranked(vec![0; 4]).as_rank(2);

    // Odd and even prefill rows lower identically without generic mean.
    for (tag, g, dev, want_entry) in [
        ("tp4_bf16", &g_bf, &dev_bf, "intel_mxfp4_pf_mix_bbb"),
        ("hw_b70", &g_bf, &dev_hw, "intel_mxfp4_pf_mix_bbb"),
        ("tp1_f32", &g_f32, &dev_f32, "intel_mxfp4_pf_mix_fff"),
        ("mm_f32", &g_bf, &dev_f32_mm, "intel_mxfp4_pf_mix_fbb"),
        ("ep4_bf16", &g_ep, &dev_ep, "intel_mxfp4_pf_mix_bbb"),
    ] {
        for rows in [17u64, 18, 24, 32, 33, 64, 256, 2048] {
            let plan = lower(g, 0, &[(Rows, rows)], dev).expect("lower pf_mix");
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert_eq!(
                names,
                ["intel_mxfp4_group", "intel_mxfp4_pf", "intel_mxfp4_pf_mix"],
                "{tag} rows={rows}: unexpected steps {names:?}"
            );
            assert_eq!(
                plan.steps[2].kernel.entry().as_ref(),
                want_entry,
                "{tag} rows={rows}: entry mismatch"
            );
        }
    }

    // Decode rows stay on fused `intel_mxfp4_dmix` without overlap.
    for rows in [1u64, 4, 16] {
        let plan = lower(&g_bf, 0, &[(Rows, rows)], &dev_bf).expect("lower decode");
        assert!(
            plan.steps
                .iter()
                .all(|s| s.kernel.name() != "intel_mxfp4_pf_mix"),
            "rows={rows} must stay decode"
        );
        assert!(
            plan.steps.iter().any(|s| s.rule == "intel_mxfp4_dmix"),
            "rows={rows} expected dmix"
        );
    }

    // Negative gates: Exact, non-B70, on=0, and kill switch.
    let dev_exact = dev_bf.clone().with_compute(Compute::Exact);
    let dev_other = Device::default()
        .on(other_platform())
        .pinned(pins_bf)
        .with_compute(Compute::Bf16);
    let mut dev_off = dev_bf.clone();
    dev_off
        .knobs
        .parse("intel_picked_mxfp4:on=0")
        .expect("knob");
    for (tag, dev) in [
        ("exact", &dev_exact),
        ("other", &dev_other),
        ("off", &dev_off),
    ] {
        let plan = lower(&g_bf, 0, &[(Rows, 24)], dev).expect("lower neg");
        assert!(
            plan.steps
                .iter()
                .all(|s| s.kernel.name() != "intel_mxfp4_pf_mix"),
            "{tag}: must not pick intel_mxfp4_pf_mix"
        );
    }
    {
        let _guard = KillGuard::set();
        let plan = lower(&g_bf, 0, &[(Rows, 24)], &dev_bf).expect("lower kill");
        assert!(
            plan.steps
                .iter()
                .all(|s| s.kernel.name() != "intel_mxfp4_pf_mix"),
            "kill switch must disable pf_mix"
        );
    }

    // 2D grid stays bounded and rejects gy > u16::MAX.
    let (gx, gy, ct) = pf_mix_grid(70_000, 768);
    assert_eq!(ct, 3);
    assert!(gx <= PF_MIX_MAX_GX && gx * gy >= 210_000);
    let mut g_big = mix_graph(2, 2, 549_888, 32, true, false);
    g_big.dims[0] = Dim::bounded(Rows, 2_000_000);
    let (t_ok, r_ok) = build_tree(&g_big, 1_999_000, &dev_bf, 1, 0);
    assert!(
        propose_pf_mix(&t_ok, r_ok).is_some(),
        "gy<=65535 must match"
    );
    let (t_hi, r_hi) = build_tree(&g_big, 1_999_500, &dev_bf, 1, 0);
    assert!(
        propose_pf_mix(&t_hi, r_hi).is_none(),
        "gy>65535 must reject"
    );
}

/// Exact Rust FP32 reference for fixed-order weighted top-k mix.
fn ref_pf_mix(
    down: &[f32],
    gates: &[f32],
    rows: usize,
    k_top: usize,
    out_dim: usize,
    key: PfMixKey,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * out_dim];
    for t in 0..rows {
        for c in 0..out_dim {
            let mut acc = 0.0f32;
            for s in 0..k_top {
                let mut v = down[(t * k_top + s) * out_dim + c];
                let mut g = gates[t * k_top + s];
                if key.mid_bf16 {
                    v = round_bf16(v);
                }
                if key.g_bf16 {
                    g = round_bf16(g);
                }
                acc = g.mul_add(v, acc);
            }
            out[t * out_dim + c] = if key.y_bf16 { round_bf16(acc) } else { acc };
        }
    }
    out
}

/// Encodes an f32 slice as BF16 or F32 C data.
fn c_buf(name: &str, vals: &[f32], bf16: bool) -> String {
    let mut out = String::new();
    if bf16 {
        let _ = write!(out, "static const ushort {name}[] = {{");
        for (i, &v) in vals.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{}u", f2bf(v));
        }
    } else {
        let _ = write!(out, "static const float {name}[] = {{");
        for (i, &v) in vals.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{v:.8e}f");
        }
    }
    out.push_str("};");
    out
}

/// Parameters for one host-C `pf_mix` parity run.
struct MixCase<'a> {
    tag: &'a str,
    rows: usize,
    k_top: usize,
    out_dim: usize,
    key: PfMixKey,
    down: &'a [f32],
    gates: &'a [f32],
    force_gx: Option<usize>,
    expect_fail: bool,
}

/// Compiles and executes one `pf_mix` kernel case on host CPU.
fn run_mix_case(c: &MixCase<'_>, want: &[f32]) {
    let (ksrc, entry) = c.key.source();
    let unit = format!("{CL_SHIM}\n{ksrc}");
    let (_, _, ct) = pf_mix_grid(c.rows, c.out_dim);
    let total = (c.rows * ct).max(1);
    let (gx, gy) = match c.force_gx {
        Some(g) => (g, total.div_ceil(g)),
        None => (total, 1),
    };
    let d_ty = if c.key.mid_bf16 {
        "const ushort*"
    } else {
        "const float*"
    };
    let g_ty = if c.key.g_bf16 {
        "const ushort*"
    } else {
        "const float*"
    };
    let y_ty = if c.key.y_bf16 { "ushort*" } else { "float*" };
    let y_decl = if c.key.y_bf16 {
        format!("static ushort g_y[{}];", c.rows * c.out_dim)
    } else {
        format!("static float g_y[{}];", c.rows * c.out_dim)
    };
    let cmp = if c.key.y_bf16 {
        "uint gb = (uint)g_y[i]; uint wb = g_want_bits[i];"
    } else {
        "uint gb; memcpy(&gb, &g_y[i], 4); uint wb = g_want_bits[i];"
    };
    let mut wb_init = String::new();
    for (i, &v) in want.iter().enumerate() {
        if i > 0 {
            wb_init.push(',');
        }
        let bits = if c.key.y_bf16 {
            u32::from(f2bf(v))
        } else {
            v.to_bits()
        };
        let _ = write!(wb_init, "{bits}u");
    }
    let driver = format!(
        "{HOST_RT}
extern void {entry}({d_ty}, {g_ty}, {y_ty}, uint, uint, uint, uint, uint);
{d_buf}
{g_buf}
static const uint g_want_bits[] = {{{wb_init}}};
{y_decl}
static void invoke(void) {{
    {entry}(g_d, g_g, g_y, {rows}u, {kt}u, {od}u, {ct}u, {gx}u);
}}
int main(void) {{
    run_grid({gx}u, {gy}u, {PF_MIX_THREADS}, invoke);
    size_t bad = 0;
    for (size_t i = 0; i < {n_el}; i++) {{
        {cmp}
        if (gb != wb) bad++;
    }}
    if ({exp_fail}) {{
        if (bad == 0) {{
            fprintf(stderr, \"{tag}: negative control missed corruption\\n\");
            return 1;
        }}
        return 0;
    }}
    if (bad != 0) {{
        fprintf(stderr, \"{tag}: %zu bit mismatches out of {n_el}\\n\", bad);
        return 1;
    }}
    return 0;
}}
",
        d_buf = c_buf("g_d", c.down, c.key.mid_bf16),
        g_buf = c_buf("g_g", c.gates, c.key.g_bf16),
        rows = c.rows,
        kt = c.k_top,
        od = c.out_dim,
        n_el = c.rows * c.out_dim,
        exp_fail = usize::from(c.expect_fail),
        tag = c.tag,
    );
    run_host_cl(c.tag, &[(c.tag, unit)], &driver);
}

/// Runs bit-exact host-C parity across precisions, shapes, and rows.
pub fn pf_mix_cpu_parity() {
    // All 8 precision triples at mixed fast and tail width.
    let rows = 5;
    let k_top = 10;
    let out_dim = 131;
    let down = make_x(rows * k_top, out_dim, 2.5);
    let gates = make_x(rows, k_top, 1.2);
    for mid_bf16 in [false, true] {
        for g_bf16 in [false, true] {
            for y_bf16 in [false, true] {
                let key = PfMixKey {
                    mid_bf16,
                    g_bf16,
                    y_bf16,
                };
                let want = ref_pf_mix(&down, &gates, rows, k_top, out_dim, key);
                let tag = format!(
                    "pmx_{}{}{}",
                    u8::from(mid_bf16),
                    u8::from(g_bf16),
                    u8::from(y_bf16)
                );
                run_mix_case(
                    &MixCase {
                        tag: &tag,
                        rows,
                        k_top,
                        out_dim,
                        key,
                        down: &down,
                        gates: &gates,
                        force_gx: None,
                        expect_fail: false,
                    },
                    &want,
                );
            }
        }
    }

    // Width 768 (3 tiles), tail widths, and 2D grid wrap.
    let key_bb = PfMixKey {
        mid_bf16: true,
        g_bf16: true,
        y_bf16: true,
    };
    for (tag, r, kt, od, fgx) in [
        ("pmx_768_2d", 4usize, 10usize, 768usize, Some(3usize)),
        ("pmx_tail7", 3, 2, 7, None),
        ("pmx_min1", 2, 16, 1, None),
    ] {
        let d = make_x(r * kt, od, 1.5);
        let g = make_x(r, kt, 0.8);
        let want = ref_pf_mix(&d, &g, r, kt, od, key_bb);
        run_mix_case(
            &MixCase {
                tag,
                rows: r,
                k_top: kt,
                out_dim: od,
                key: key_bb,
                down: &d,
                gates: &g,
                force_gx: fgx,
                expect_fail: false,
            },
            &want,
        );
    }

    // Bit-exact row invariance across odd and even launch counts.
    let full_rows = 17;
    let d_inv = make_x(full_rows * 10, 256, 1.8);
    let g_inv = make_x(full_rows, 10, 0.9);
    let want_full = ref_pf_mix(&d_inv, &g_inv, full_rows, 10, 256, key_bb);
    for r in [1usize, 2, 3, 5, 8, 17] {
        let tag = format!("pmx_inv_{r}");
        run_mix_case(
            &MixCase {
                tag: &tag,
                rows: r,
                k_top: 10,
                out_dim: 256,
                key: key_bb,
                down: &d_inv[..r * 10 * 256],
                gates: &g_inv[..r * 10],
                force_gx: None,
                expect_fail: false,
            },
            &want_full[..r * 256],
        );
    }

    // Negative controls: corrupt one down or one gate value.
    let mut bad_d = down.clone();
    bad_d[7] += 1.0;
    let want_bb = ref_pf_mix(&down, &gates, rows, k_top, out_dim, key_bb);
    run_mix_case(
        &MixCase {
            tag: "pmx_neg_d",
            rows,
            k_top,
            out_dim,
            key: key_bb,
            down: &bad_d,
            gates: &gates,
            force_gx: None,
            expect_fail: true,
        },
        &want_bb,
    );
    let mut bad_g = gates.clone();
    bad_g[3] += 0.5;
    run_mix_case(
        &MixCase {
            tag: "pmx_neg_g",
            rows,
            k_top,
            out_dim,
            key: key_bb,
            down: &down,
            gates: &bad_g,
            force_gx: None,
            expect_fail: true,
        },
        &want_bb,
    );
    // Sanity check BF16 round helper is non-trivial.
    assert_ne!(bf2f(f2bf(1.234_567)), 1.234_567);
}

/// Formats an unsigned slice as comma-separated C integer literals.
fn c_uint_list<T: std::fmt::Display>(vals: &[T]) -> String {
    let mut s = String::new();
    for (i, v) in vals.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "{v}u");
    }
    s
}

/// Checks `group -> pf` matches `want_bits` bit-for-bit.
fn check_group_pf(
    tag: &str,
    mid_bf16: bool,
    ids: &[u32],
    x: &[f32],
    w: &[u8],
    want_bits: &[u16],
    expect_fail: bool,
) {
    let (rows, n, k, count) = (ids.len(), 67usize, 64usize, 4usize);
    let mt = max_tiles(rows, count, PF_BM).expect("mt");
    let ml = meta_len(rows, count, PF_BM).expect("ml");
    let gx = n.div_ceil(PF_BN);
    let cap_bits = 16.0f32.to_bits();
    let key = PfKey {
        x_bf16: true,
        y_bf16: true,
        relu2: true,
        mid_bf16,
        clamp_bits: cap_bits,
    };
    let (pf_src, pf_entry) = key.source();
    let grp_unit = format!("{CL_SHIM}\n{GROUP_SHIM}\n{GROUP_KERNEL}");
    let pf_unit = format!("{CL_SHIM}\n{pf_src}");
    let wb: Vec<u32> = want_bits.iter().map(|&h| u32::from(h)).collect();
    let driver = format!(
        "{grp_rt}
extern void {pf_entry}(const ushort*, const uchar*, const uint*, ushort*, uint, uint, uint, uint, uint, uint, uint);
{x_buf}
static const uchar g_w[] = {{{w_buf}}};
static const uint g_ids[] = {{{id_buf}}};
static const uint g_want[] = {{{want_buf}}};
static uint g_meta[{ml}];
static ushort g_pf[{total}];
static void run_grp(void) {{
    intel_mxfp4_group(g_ids, g_meta, {rows}u, {count}u, 0u, {PF_BM}u, {mt}u);
}}
static void run_pf(void) {{
    {pf_entry}(g_x, g_w, g_meta, g_pf, {n}u, {k}u, {count}u, {n}u, 0u, 1u, {mt}u);
}}
int main(void) {{
    run_grid({groups}u, 1u, {GROUP_THREADS}, run_grp);
    run_grid({gx}u, {mt}u, {PF_THREADS}, run_pf);
    size_t bad = 0;
    for (size_t i = 0; i < {total}; i++) {{
        if ((uint)g_pf[i] != g_want[i]) bad++;
    }}
    if ({ef}) {{
        return bad == 0 ? 1 : 0;
    }}
    if (bad != 0) {{
        fprintf(stderr, \"{tag}: bad=%zu pf0=0x%04x want0=0x%04x\\n\",
            bad, (uint)g_pf[0], g_want[0]);
        return 1;
    }}
    return 0;
}}
",
        x_buf = c_buf("g_x", x, true),
        w_buf = c_uint_list(w),
        id_buf = c_uint_list(ids),
        want_buf = c_uint_list(&wb),
        total = rows * n,
        ef = usize::from(expect_fail),
        grp_rt = group_rt(),
        groups = group_groups(count),
    );
    run_host_cl(tag, &[("grp", grp_unit), ("pf", pf_unit)], &driver);
}

/// Chains `group -> pf` and `group -> pf -> pf_mix`.
pub fn pf_chain_parity() {
    // Regression: `pf` rounds 0x3f7f and F32-mat as the host does.
    let (rows, n, k, count) = (70usize, 67usize, 64usize, 4usize);
    let mut ids = Vec::with_capacity(rows);
    ids.extend(std::iter::repeat_n(0u32, 65));
    ids.extend([1u32, 2, 3, 99, 1]);
    let mut w = Vec::with_capacity(count * n * 2 * 17);
    for e in 0..count {
        for c in 0..n {
            for b in 0..2usize {
                let mut nibs = [0u8; 32];
                let eb = if e == 0 && c == 0 {
                    nibs[0] = 2;
                    if b == 0 { 127 } else { 119 }
                } else {
                    if b == 0 {
                        nibs[(e + c) & 31] = (((e * 5 + c * 3) % 15) + 1) as u8;
                    }
                    127
                };
                w.extend_from_slice(&pack_mx4_block(eb, &nibs));
            }
        }
    }
    let mut x = vec![0.0f32; rows * k];
    for r in 0..rows {
        let v = if r <= 1 { 1.0 } else { ((r % 7) as f32) - 2.0 };
        for j in 0..32 {
            x[r * k + j] = v;
        }
        if r == 1 {
            x[r * k + 32] = 1.0;
        }
    }
    let dot_at = |r: usize, c: usize| -> f32 {
        let e = ids[r] as usize;
        if e >= count {
            return 0.0;
        }
        let mut total = 0.0f32;
        for b in 0..2usize {
            let off = ((e * n + c) * 2 + b) * 17;
            let sc = e8m0_decode(w[off]);
            let mut s = 0.0f32;
            for j in 0..32 {
                let nib = (w[off + 1 + (j >> 1)] >> ((j & 1) << 2)) & 15;
                s += e2m1_decode(nib) * x[r * k + b * 32 + j];
            }
            total = s.mul_add(sc, total);
        }
        total
    };
    let cap_bits = 16.0f32.to_bits();
    let mk_want = |mid_bf16: bool| -> Vec<u16> {
        let mut out = Vec::with_capacity(rows * n);
        for (r, &id) in ids.iter().enumerate() {
            let oob = (id as usize) >= count;
            for c in 0..n {
                out.push(if oob {
                    0
                } else {
                    f2bf(ref_relu2(dot_at(r, c), true, mid_bf16, cap_bits))
                });
            }
        }
        out
    };
    let (want_mid, want_f32) = (mk_want(true), mk_want(false));
    // Row 0 checks 0x3f7f and row 1 checks 0x3f81.
    assert_eq!(want_mid[0], 0x3f7f);
    assert_eq!(want_f32[0], 0x3f7f);
    assert_eq!(want_mid[n], 0x3f7f);
    assert_eq!(want_f32[n], 0x3f81);
    check_group_pf("ch_pf_mid", true, &ids, &x, &w, &want_mid, false);
    check_group_pf("ch_pf_f32", false, &ids, &x, &w, &want_f32, false);
    let mut bad_ids = ids.clone();
    bad_ids[0] = 99;
    check_group_pf("ch_pf_neg", true, &bad_ids, &x, &w, &want_mid, true);

    // Full 3-kernel chain: `group -> pf (down) -> pf_mix` bit-exact check.
    let (toks, kt, dn_n, dn_k, cnt) = (10usize, 4usize, 131usize, 64usize, 4usize);
    let dn_rows = toks * kt;
    let dn_mt = max_tiles(dn_rows, cnt, PF_BM).expect("dn mt");
    let dn_ml = meta_len(dn_rows, cnt, PF_BM).expect("dn ml");
    let dn_gx = dn_n.div_ceil(PF_BN);
    let (mx_gx, mx_gy, mx_ct) = pf_mix_grid(toks, dn_n);
    let dn_ids: Vec<u32> = (0..dn_rows)
        .map(|i| if i == 5 { 99 } else { (i % cnt) as u32 })
        .collect();
    let mut dn_w = Vec::with_capacity(cnt * dn_n * 2 * 17);
    for e in 0..cnt {
        for c in 0..dn_n {
            for b in 0..2usize {
                let mut nibs = [0u8; 32];
                if b == 0 {
                    nibs[(e * 3 + c) & 31] = (((e + c * 2) % 7) + 1) as u8;
                }
                dn_w.extend_from_slice(&pack_mx4_block(126, &nibs));
            }
        }
    }
    let mut dn_x = vec![0.0f32; dn_rows * dn_k];
    for r in 0..dn_rows {
        let v = ((r % 5) as f32) - 1.5;
        for j in 0..32 {
            dn_x[r * dn_k + j] = v;
        }
    }
    let dn_g: Vec<f32> = (0..dn_rows).map(|i| 0.125 * ((i % 4 + 1) as f32)).collect();
    let spec = RefSpec {
        rows: dn_rows,
        n: dn_n,
        k: dn_k,
        count: cnt,
        stride: dn_n,
        offset: 0,
        repeat: 1,
        first: 0,
        x_bf16: true,
        y_bf16: true,
        relu2: false,
        mid_bf16: false,
        clamp_bits: 0,
    };
    let dn_mid = ref_mx4_picked(&dn_x, &dn_w, &dn_ids, spec);
    let mx_key = PfMixKey {
        mid_bf16: true,
        g_bf16: true,
        y_bf16: true,
    };
    let want_mix = ref_pf_mix(&dn_mid, &dn_g, toks, kt, dn_n, mx_key);
    let want_u32: Vec<u32> = want_mix.iter().map(|&v| u32::from(f2bf(v))).collect();
    let (pf_src, pf_entry) = PfKey {
        x_bf16: true,
        y_bf16: true,
        relu2: false,
        mid_bf16: false,
        clamp_bits: 0,
    }
    .source();
    let (mx_src, mx_entry) = mx_key.source();
    let grp_unit = format!("{CL_SHIM}\n{GROUP_SHIM}\n{GROUP_KERNEL}");
    let pf_unit = format!("{CL_SHIM}\n{pf_src}");
    let mx_unit = format!("{CL_SHIM}\n{mx_src}");
    let driver = format!(
        "{grp_rt}
extern void {pf_entry}(const ushort*, const uchar*, const uint*, ushort*, uint, uint, uint, uint, uint, uint, uint);
extern void {mx_entry}(const ushort*, const ushort*, ushort*, uint, uint, uint, uint, uint);
{x_buf}
{g_buf}
static const uchar g_w[] = {{{w_buf}}};
static const uint g_ids[] = {{{id_buf}}};
static const uint g_want[] = {{{want_buf}}};
static uint g_meta[{dn_ml}];
static ushort g_mid[{mid_el}];
static ushort g_out[{out_el}];
static void run_grp(void) {{
    intel_mxfp4_group(g_ids, g_meta, {dn_rows}u, {cnt}u, 0u, {PF_BM}u, {dn_mt}u);
}}
static void run_pf(void) {{
    {pf_entry}(g_x, g_w, g_meta, g_mid, {dn_n}u, {dn_k}u, {cnt}u, {dn_n}u, 0u, 1u, {dn_mt}u);
}}
static void run_mix(void) {{
    {mx_entry}(g_mid, g_g, g_out, {toks}u, {kt}u, {dn_n}u, {mx_ct}u, {mx_gx}u);
}}
int main(void) {{
    run_grid({groups}u, 1u, {GROUP_THREADS}, run_grp);
    run_grid({dn_gx}u, {dn_mt}u, {PF_THREADS}, run_pf);
    run_grid({mx_gx}u, {mx_gy}u, {PF_MIX_THREADS}, run_mix);
    size_t bad = 0;
    for (size_t i = 0; i < {out_el}; i++) {{
        if ((uint)g_out[i] != g_want[i]) bad++;
    }}
    if (bad != 0) {{
        fprintf(stderr, \"ch_dn_mix: %zu bit mismatches\\n\", bad);
        return 1;
    }}
    return 0;
}}
",
        x_buf = c_buf("g_x", &dn_x, true),
        g_buf = c_buf("g_g", &dn_g, true),
        w_buf = c_uint_list(&dn_w),
        id_buf = c_uint_list(&dn_ids),
        want_buf = c_uint_list(&want_u32),
        mid_el = dn_rows * dn_n,
        out_el = toks * dn_n,
        grp_rt = group_rt(),
        groups = group_groups(cnt),
    );
    run_host_cl(
        "ch_dn_mix",
        &[("grp", grp_unit), ("pf", pf_unit), ("mx", mx_unit)],
        &driver,
    );
}

/// Ordered sign-magnitude ULP distance between two BF16 bit patterns.
pub fn bf16_ulp(a: u16, b: u16) -> u32 {
    let ord = |h: u16| -> i32 {
        if h & 0x8000 != 0 {
            0x8000 - i32::from(h & 0x7fff)
        } else {
            0x8000 + i32::from(h)
        }
    };
    ord(a).abs_diff(ord(b))
}

/// Recomputes `pf_mix` in exact FP32 FMA from BF16 down bytes.
pub fn pf_mix_host(
    down_raw: &[u8],
    gates: &[f32],
    rows: usize,
    k_top: usize,
    out_dim: usize,
) -> Vec<u8> {
    assert_eq!(down_raw.len(), rows * k_top * out_dim * 2);
    let mut out = Vec::with_capacity(rows * out_dim * 2);
    for t in 0..rows {
        for c in 0..out_dim {
            let mut acc = 0.0f32;
            for s in 0..k_top {
                let idx = (t * k_top + s) * out_dim + c;
                let h = u16::from_le_bytes([down_raw[idx * 2], down_raw[idx * 2 + 1]]);
                let g = round_bf16(gates[t * k_top + s]);
                acc = g.mul_add(bf2f(h), acc);
            }
            out.extend_from_slice(&f2bf(acc).to_le_bytes());
        }
    }
    out
}

/// Runs compiled host-C `group -> pf` (and `pf_mix`) returning BF16 bits.
pub fn pf_host_bf16(c: &PfCardCase, x: &[f32], w: &[u8], ids: &[u32], gates: &[f32]) -> Vec<u16> {
    let rows = c.rows * c.k_top;
    let repeat = if c.with_mix { 1 } else { c.k_top };
    let mt = max_tiles(rows, c.experts, PF_BM).expect("mt");
    let ml = meta_len(rows, c.experts, PF_BM).expect("ml");
    let gx = c.n.div_ceil(PF_BN);
    let (mx_gx, mx_gy, mx_ct) = pf_mix_grid(c.rows, c.n);
    let dir = Path::new("/tmp").join(format!("tessera-pfio-{}-{}", c.name, std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("pfio dir");
    let (px, pw, pi, pg, po) = (
        dir.join("x.bin"),
        dir.join("w.bin"),
        dir.join("i.bin"),
        dir.join("g.bin"),
        dir.join("o.bin"),
    );
    std::fs::write(&px, bf16_bytes(x)).expect("write x");
    std::fs::write(&pw, w).expect("write w");
    let id_bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&pi, &id_bytes).expect("write ids");
    std::fs::write(&pg, bf16_bytes(gates)).expect("write gates");
    let pf_key = PfKey {
        x_bf16: true,
        y_bf16: true,
        relu2: c.cap.is_some(),
        mid_bf16: c.cap.is_some(),
        clamp_bits: c.cap.map_or(0, f32::to_bits),
    };
    let (pf_src, pf_entry) = pf_key.source();
    let mx_key = PfMixKey {
        mid_bf16: true,
        g_bf16: true,
        y_bf16: true,
    };
    let (mx_src, mx_entry) = mx_key.source();
    let mid_el = rows * c.n;
    let out_el = if c.with_mix { c.rows * c.n } else { mid_el };
    let mut units = vec![
        ("grp", format!("{CL_SHIM}\n{GROUP_SHIM}\n{GROUP_KERNEL}")),
        ("pf", format!("{CL_SHIM}\n{pf_src}")),
    ];
    let (mx_decl, mx_fn, mx_call, write_sym) = if c.with_mix {
        units.push(("mx", format!("{CL_SHIM}\n{mx_src}")));
        (
            format!(
                "extern void {mx_entry}(const ushort*, const ushort*, ushort*, uint, uint, uint, uint, uint);"
            ),
            format!(
                "static void run_mx(void) {{ {mx_entry}(g_mid, g_g, g_out, {}u, {}u, {}u, {mx_ct}u, {mx_gx}u); }}",
                c.rows, c.k_top, c.n
            ),
            format!("run_grid({mx_gx}u, {mx_gy}u, {PF_MIX_THREADS}, run_mx);"),
            "g_out",
        )
    } else {
        (String::new(), String::new(), String::new(), "g_mid")
    };
    let driver = format!(
        "{grp_rt}
extern void {pf_entry}(const ushort*, const uchar*, const uint*, ushort*, uint, uint, uint, uint, uint, uint, uint);
{mx_decl}
static ushort *g_x, *g_g, *g_mid, *g_out;
static uchar *g_w;
static uint *g_ids, *g_meta;
static void *slurp(const char *p, size_t n) {{
    void *b = malloc(n ? n : 1);
    FILE *f = fopen(p, \"rb\");
    if (!b || !f || (n && fread(b, 1, n, f) != n)) exit(3);
    fclose(f);
    return b;
}}
static void run_grp(void) {{
    intel_mxfp4_group(g_ids, g_meta, {rows}u, {ex}u, 0u, {PF_BM}u, {mt}u);
}}
static void run_pf(void) {{
    {pf_entry}(g_x, g_w, g_meta, g_mid, {n}u, {k}u, {ex}u, {n}u, 0u, {repeat}u, {mt}u);
}}
{mx_fn}
int main(void) {{
    g_x = slurp(\"{px}\", {xb});
    g_w = slurp(\"{pw}\", {wb});
    g_ids = slurp(\"{pi}\", {ib});
    g_g = slurp(\"{pg}\", {gb});
    g_meta = calloc({ml}, 4);
    g_mid = calloc({mid_el}, 2);
    g_out = calloc({out_el}, 2);
    run_grid({groups}u, 1u, {GROUP_THREADS}, run_grp);
    run_grid({gx}u, {mt}u, {PF_THREADS}, run_pf);
    {mx_call}
    FILE *f = fopen(\"{po}\", \"wb\");
    if (!f || fwrite({write_sym}, 2, {out_el}, f) != {out_el}) return 4;
    fclose(f);
    return 0;
}}
",
        ex = c.experts,
        n = c.n,
        k = c.k,
        px = px.display(),
        pw = pw.display(),
        pi = pi.display(),
        pg = pg.display(),
        po = po.display(),
        xb = x.len() * 2,
        wb = w.len(),
        ib = id_bytes.len(),
        gb = gates.len() * 2,
        grp_rt = group_rt(),
        groups = group_groups(c.experts),
    );
    run_host_cl(c.name, &units, &driver);
    let raw = std::fs::read(&po).expect("read out");
    let _ = std::fs::remove_dir_all(&dir);
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|&b| u16::from_le_bytes(b))
        .collect()
}
