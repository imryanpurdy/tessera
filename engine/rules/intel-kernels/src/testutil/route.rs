//! Lowering, ocloc, and host-CPU parity gates for `intel_route`.

use std::fmt::Write;
use std::process::Command;

use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, DimExpr, Entry, EntryKind, Graph, Node, NodeId, Op, Output, PathSeg, Port,
    Role, Row, Select, Stage, TensorType, Weight,
};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Backend, Compute, Device, Pins, Plan, Source, lower};

use crate::common::KERNELS_KILL;
use crate::route::{ENTRY_512, RouteSpec, pack_flags, route_text};
use crate::route_row::ENTRY_ROW;
use crate::testutil::{
    CL_SHIM, HOST_RT, RouteRefSpec, b70_platform, check_ze_limits, f2bf, other_platform, ref_route,
    run_host_cl,
};

/// Nano router scale factor.
const NANO_SCALE: f32 = 3.16;

/// Graph specification for one router lowering test.
#[derive(Clone, Copy)]
struct RtGraphCfg {
    /// Inputs of the router's matmul, or zero without one.
    hidden: u64,
    width: u64,
    k: u32,
    bias_on_scores: bool,
    with_bias: bool,
    with_sigmoid: bool,
    post_softmax: bool,
    scale: f32,
    export_ids: bool,
    in_bf16: bool,
}

/// Mistral 5 Nano's router over given BF16 logits.
const NANO: RtGraphCfg = RtGraphCfg {
    hidden: 0,
    width: 512,
    k: 10,
    bias_on_scores: true,
    with_bias: true,
    with_sigmoid: true,
    post_softmax: false,
    scale: NANO_SCALE,
    export_ids: true,
    in_bf16: true,
};

fn add_node(g: &mut Graph, op: Op, args: Vec<NodeId>, shape: Vec<DimExpr>, dt: DType) -> NodeId {
    let idx = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        op,
        args,
        ty: TensorType::new(shape, dt),
        numerics: None,
    });
    idx
}

/// Builds the router graph that `cfg` describes.
fn build_rt_graph(cfg: RtGraphCfg) -> Graph {
    let r = DimExpr::from(Rows);
    let w = DimExpr::Const(cfg.width);
    let k = DimExpr::Const(u64::from(cfg.k));
    let in_dt = if cfg.in_bf16 { DType::Bf16 } else { DType::F32 };
    let mut g = Graph::new(vec![Dim::bounded(Rows, 256)]);
    let x_w = match cfg.hidden {
        0 => w.clone(),
        n => DimExpr::Const(n),
    };
    let x = add_node(
        &mut g,
        Op::Input { entry: 0, port: 0 },
        vec![],
        vec![r.clone(), x_w.clone()],
        in_dt,
    );
    let logits = if cfg.hidden == 0 {
        x
    } else {
        let shape = vec![w.clone(), x_w.clone()];
        let at = g.weights.len() as u32;
        g.weights.push(Weight {
            path: vec![PathSeg::Field("router".into())],
            ty: TensorType::new(shape.clone(), DType::F32),
        });
        let m = add_node(&mut g, Op::Weight(at), vec![], shape, DType::F32);
        let out = vec![r.clone(), w.clone()];
        add_node(&mut g, Op::Matmul, vec![x, m], out, DType::F32)
    };
    let scores = if cfg.with_sigmoid {
        add_node(
            &mut g,
            Op::Row(Row(vec![Stage::Act(Act::Sigmoid)])),
            vec![logits],
            vec![r.clone(), w.clone()],
            DType::F32,
        )
    } else {
        logits
    };
    let key_base = if cfg.bias_on_scores { scores } else { logits };
    let keys = if cfg.with_bias {
        let w_ty = TensorType::new(vec![w.clone()], DType::F32);
        let wi = g.weights.len() as u32;
        g.weights.push(Weight {
            path: vec![PathSeg::Field("router_bias".into())],
            ty: w_ty,
        });
        let bias = add_node(&mut g, Op::Weight(wi), vec![], vec![w.clone()], DType::F32);
        add_node(
            &mut g,
            Op::Row(Row(vec![Stage::Add])),
            vec![key_base, bias],
            vec![r.clone(), w.clone()],
            DType::F32,
        )
    } else {
        key_base
    };
    let ids = add_node(
        &mut g,
        Op::Select(Select::TopK { k: k.clone() }),
        vec![keys],
        vec![r.clone(), k.clone()],
        DType::U32,
    );
    let taken = add_node(
        &mut g,
        Op::Select(Select::Take),
        vec![scores, ids],
        vec![r.clone(), k.clone()],
        DType::F32,
    );
    let norm_stage = if cfg.post_softmax {
        Stage::Softmax
    } else {
        Stage::UnitSum
    };
    let normed = add_node(
        &mut g,
        Op::Row(Row(vec![norm_stage])),
        vec![taken],
        vec![r.clone(), k.clone()],
        DType::F32,
    );
    let gates = if (cfg.scale - 1.0).abs() > 1e-7 {
        add_node(
            &mut g,
            Op::Row(Row(vec![Stage::Scale(cfg.scale)])),
            vec![normed],
            vec![r.clone(), k.clone()],
            DType::F32,
        )
    } else {
        normed
    };
    let mut outputs = vec![Output {
        role: Role::Logits,
        node: gates,
    }];
    if cfg.export_ids {
        outputs.push(Output {
            role: Role::Picks,
            node: ids,
        });
    }
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![Port {
            role: Role::Logits,
            ty: TensorType::new(vec![r, x_w], in_dt),
        }],
        outputs,
    });
    g
}

fn lower_rt(
    plat: &Platform,
    cfg: RtGraphCfg,
    rows: u64,
    out_bf16: bool,
    knob: Option<&str>,
) -> Plan {
    let g = build_rt_graph(cfg);
    let x_form = if cfg.in_bf16 { BF16_FORM } else { F32_FORM };
    let y_form = if out_bf16 { BF16_FORM } else { F32_FORM };
    let w_form = if cfg.hidden > 0 { BF16_FORM } else { F32_FORM };
    let pins = Pins::all(w_form).activations(x_form).outputs(y_form);
    let mut dev = Device::default()
        .on(plat.clone())
        .pinned(pins)
        .with_compute(Compute::Bf16);
    // These graphs pick experts, not tokens from a head.
    dev.knobs.parse("pick:exact=0").expect("pick knob");
    if let Some(spec) = knob {
        dev.knobs
            .parse(spec)
            .unwrap_or_else(|e| panic!("knob {spec}: {e}"));
    }
    lower(&g, 0, &[(Rows, rows)], &dev).expect("lower route plan")
}

fn rt_entry(plan: &Plan) -> Option<String> {
    plan.steps
        .iter()
        .find(|s| s.rule == "intel_route")
        .map(|s| s.kernel.entry().to_string())
}

/// The B70 takes the served forms and leaves all others.
pub fn lower_gate() {
    let b70 = b70_platform();
    let entry = |cfg, out_bf16, knob| rt_entry(&lower_rt(&b70, cfg, 4, out_bf16, knob));
    for rows in [1u64, 4, 16] {
        let p = lower_rt(&b70, NANO, rows, true, None);
        let rules: Vec<&str> = p.steps.iter().map(|s| s.rule).collect();
        assert_eq!(
            rt_entry(&p).as_deref(),
            Some(ENTRY_ROW),
            "rows={rows} got {rules:?}"
        );
        let step = p.steps.iter().find(|s| s.rule == "intel_route").unwrap();
        assert!(!step.also.is_empty(), "exported ids must populate .also");
    }
    let shared = entry(NANO, true, Some("intel_route:one_thread=0"));
    assert_eq!(shared.as_deref(), Some(ENTRY_512), "switched off");
    let f32s = RtGraphCfg {
        in_bf16: false,
        ..NANO
    };
    assert_eq!(entry(f32s, false, None).as_deref(), Some(ENTRY_512), "F32");

    let logit = RtGraphCfg {
        bias_on_scores: false,
        ..NANO
    };
    let wide = RtGraphCfg {
        width: 1024,
        ..NANO
    };
    let unbiased = RtGraphCfg {
        with_bias: false,
        ..NANO
    };
    let raw = RtGraphCfg {
        with_sigmoid: false,
        ..NANO
    };
    let softmax = RtGraphCfg {
        post_softmax: true,
        ..NANO
    };
    let kept = RtGraphCfg {
        export_ids: false,
        ..NANO
    };
    for (tag, cfg) in [
        ("bias on logits", logit),
        ("1024 experts", wide),
        ("no bias", unbiased),
        ("no sigmoid", raw),
        ("softmax of the picks", softmax),
        ("ids unread", kept),
    ] {
        assert_eq!(entry(cfg, true, None), None, "{tag}");
    }

    let p_other = lower_rt(&other_platform(), NANO, 1, true, None);
    assert_eq!(rt_entry(&p_other), None, "non-B70 must skip intel_route");
    let off = entry(NANO, true, Some("intel_route:on=0"));
    assert_eq!(off, None, "on=0 must skip intel_route");
}

/// Entry and text of the router's only launch.
fn rt_form(plan: &Plan) -> (String, String) {
    let step = plan.steps.iter().find(|s| s.rule == "intel_route");
    let step = step.expect("a router step");
    let Source::Fixed { text, .. } = step.kernel.source() else {
        panic!("router text");
    };
    let text = text.0[Backend::Intel as usize].to_string();
    (step.kernel.entry().to_string(), text)
}

/// Every row count takes the sigmoid in the router's launch.
pub fn rows_gate() {
    let cfg = RtGraphCfg {
        hidden: 3072,
        ..NANO
    };
    let g = build_rt_graph(cfg);
    let sigmoid = Op::Row(Row(vec![Stage::Act(Act::Sigmoid)]));
    let at = g.nodes.iter().position(|n| n.op == sigmoid);
    let at = NodeId(at.expect("a sigmoid") as u32);
    let b70 = b70_platform();
    let first = rt_form(&lower_rt(&b70, cfg, 1, true, None));
    for rows in [1u64, 2, 3, 4, 8, 16, 33, 41, 64] {
        let p = lower_rt(&b70, cfg, rows, true, None);
        assert!(rt_form(&p) == first, "another router at {rows} rows");
        for s in p.steps.iter().filter(|s| s.covers.contains(&at)) {
            assert_eq!(s.rule, "intel_route", "sigmoid at {rows} rows");
        }
    }
}

/// Spawns child probe confirming `TESSERA_DISABLE_INTEL_KERNELS=1` fallback.
pub fn kill_gate() {
    let p = lower_rt(&b70_platform(), NANO, 1, true, None);
    assert_eq!(rt_entry(&p).as_deref(), Some(ENTRY_ROW));
    let mut cmd = Command::new(std::env::current_exe().expect("test exe"));
    cmd.args(["--exact", "rt_kill_probe", "--nocapture"]);
    cmd.env(KERNELS_KILL, "1");
    let out = cmd.output().expect("spawn kill probe");
    if !out.status.success() {
        let so = String::from_utf8_lossy(&out.stdout);
        let se = String::from_utf8_lossy(&out.stderr);
        panic!("route kill probe failed:\n{so}{se}");
    }
}

/// Child probe asserting `intel_route` follows `TESSERA_DISABLE_INTEL_KERNELS`.
#[allow(
    clippy::disallowed_methods,
    reason = "reads kill switch verified by kill_gate"
)]
pub fn kill_probe() {
    let killed = std::env::var_os(KERNELS_KILL).as_deref() == Some(std::ffi::OsStr::new("1"));
    let p = lower_rt(&b70_platform(), NANO, 1, true, None);
    if killed {
        assert_eq!(rt_entry(&p), None, "kill switch must disable intel_route");
    } else {
        assert_eq!(rt_entry(&p).as_deref(), Some(ENTRY_ROW));
    }
}

/// Offline `ocloc -device 0xe223` zero-spill gate across forms.
pub fn ocloc_gate() {
    for bits in 0..8u32 {
        let [in_bf16, bias_bf16, out_bf16] = [0, 1, 2].map(|bit| bits >> bit & 1 == 1);
        let text = route_text(in_bf16, bias_bf16, out_bf16);
        check_ze_limits(text, &format!("rt_512_{bits:03b}"));
    }
}

fn make_vec(len: usize, scale: f32, seed: u64) -> Vec<f32> {
    let mut st = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let u = ((st >> 40) as f32) * (1.0 / 16_777_216.0);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn emit_arr<T: std::fmt::Display>(dst: &mut String, ty: &str, name: &str, vals: &[T]) {
    let _ = writeln!(dst, "static const {ty} {name}[{}] = {{", vals.len());
    for (i, v) in vals.iter().enumerate() {
        let sep = if i + 1 == vals.len() { "" } else { "," };
        let _ = write!(dst, "{v}u{sep}");
        if i % 16 == 15 {
            dst.push('\n');
        }
    }
    dst.push_str("\n};\n");
}

/// The launch of `spec` over an F32 bias.
fn shared_spec(spec: RouteRefSpec) -> RouteSpec {
    RouteSpec {
        rows: spec.rows,
        width: spec.width,
        k: spec.k,
        first: 0,
        in_bf16: spec.in_bf16,
        bias_bf16: false,
        out_bf16: spec.out_bf16,
        mid_bf16: false,
        unit_bf16: false,
        route_scale: spec.route_scale,
        one_thread: false,
    }
}

/// Runs one host-C parity check against `ref_route`.
fn run_rt_case(
    tag: &str,
    spec: RouteRefSpec,
    logits: &[f32],
    bias: &[f32],
    ref_override: Option<(&[u32], &[f32])>,
) {
    let own = ref_route(logits, bias, spec);
    let expect_fail = ref_override.is_some();
    let (ref_ids, ref_gates) = ref_override.unwrap_or((&own.ids, &own.gates));
    let flags = pack_flags(&shared_spec(spec));
    let text = route_text(spec.in_bf16, false, spec.out_bf16);
    let unit = format!("{CL_SHIM}\n{text}");

    let mut drv = String::from(HOST_RT);
    let in_cty = if spec.in_bf16 {
        "const ushort *"
    } else {
        "const float *"
    };
    let out_cty = if spec.out_bf16 { "ushort *" } else { "float *" };
    let _ = writeln!(
        drv,
        "extern void {ENTRY_512}({in_cty}, const float *, {out_cty}, uint *, \
         float, uint, uint, uint, uint, uint);"
    );
    if spec.in_bf16 {
        let lb: Vec<u16> = logits.iter().map(|&v| f2bf(v)).collect();
        emit_arr(&mut drv, "ushort", "g_in", &lb);
    } else {
        let lu: Vec<u32> = logits.iter().map(|&v| v.to_bits()).collect();
        emit_arr(&mut drv, "uint", "g_inu", &lu);
    }
    let bias_vals: Vec<u32> = bias.iter().map(|&v| v.to_bits()).collect();
    emit_arr(&mut drv, "uint", "g_bu", &bias_vals);
    emit_arr(&mut drv, "uint", "g_ref_ids", ref_ids);
    let rg_u: Vec<u32> = ref_gates.iter().map(|&v| v.to_bits()).collect();
    emit_arr(&mut drv, "uint", "g_ref_gu", &rg_u);

    let out_len = spec.rows * spec.k;
    let out_decl = if spec.out_bf16 {
        format!("static ushort g_gates[{out_len}];")
    } else {
        format!("static float g_gates[{out_len}];")
    };
    let in_pass = if spec.in_bf16 {
        "g_in"
    } else {
        "(const float *)g_inu"
    };
    let read_g = if spec.out_bf16 {
        "ik_bf2f_h(g_gates[i])"
    } else {
        "g_gates[i]"
    };
    let tol = if spec.out_bf16 { "1e-2f" } else { "1e-5f" };
    let scale_bits = spec.route_scale.to_bits();
    let _ = writeln!(
        drv,
        r#"static float ik_bf2f_h(ushort h) {{
    uint u = (uint)h << 16u;
    float f;
    memcpy(&f, &u, 4);
    return f;
}}
{out_decl}
static uint g_ids[{out_len}];
static float g_scale;
static void run_one(void) {{
    {ENTRY_512}({in_pass}, (const float *)g_bu, g_gates, g_ids, g_scale, {rows}u, {w}u, {k}u, 0u, {flags}u);
}}
int main(void) {{
    uint sb = {scale_bits}u;
    memcpy(&g_scale, &sb, 4);
    memset(g_gates, 0xA5, sizeof(g_gates));
    memset(g_ids, 0xA5, sizeof(g_ids));
    run_grid({rows}u, 1u, 64, run_one);
    const float *ref_g = (const float *)g_ref_gu;
    int id_bad = 0, g_bad = 0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < {out_len}; i++) {{
        if (g_ids[i] != g_ref_ids[i]) id_bad++;
        float gv = {read_g};
        float rv = ref_g[i];
        float d = fabsf(gv - rv);
        if (d > max_abs) max_abs = d;
        if (isnan(gv) || d > {tol}) g_bad++;
    }}
    int ok = (id_bad == 0) && (g_bad == 0);
    if ({want_fail}) {{
        if (ok) {{
            fprintf(stderr, "negative control unexpectedly passed: id_bad=%d g_bad=%d max_abs=%g\n",
                    id_bad, g_bad, max_abs);
            return 1;
        }}
        return 0;
    }}
    if (!ok) {{
        fprintf(stderr, "route parity fail: id_bad=%d g_bad=%d max_abs=%g\n", id_bad, g_bad, max_abs);
        return 1;
    }}
    return 0;
}}
"#,
        rows = spec.rows,
        w = spec.width,
        k = spec.k,
        want_fail = i32::from(expect_fail),
    );
    run_host_cl(tag, &[("rt", unit)], &drv);
}

/// Host-CPU parity across widths and forms.
pub fn parity_main() {
    for (width, k) in [(8usize, 2usize), (64, 2), (100, 4), (512, 10)] {
        let rows = 3;
        let logits = make_vec(rows * width, 2.5, 100 + width as u64);
        let bias = make_vec(width, 0.3, 200 + width as u64);
        for bf16 in [false, true] {
            let spec = ref_spec([rows, width, k], bf16);
            let tag = format!("rt_{width}k{k}_{}", u8::from(bf16));
            run_rt_case(&tag, spec, &logits, &bias, None);
        }
    }
}

/// Nano's scale over `[rows, width, picks]`, inputs and gates alike.
fn ref_spec([rows, width, k]: [usize; 3], bf16: bool) -> RouteRefSpec {
    RouteRefSpec {
        rows,
        width,
        k,
        route_scale: NANO_SCALE,
        in_bf16: bf16,
        out_bf16: bf16,
    }
}

/// Exact ascending-index ties, zero-sum guard, and negative controls.
pub fn parity_edge() {
    let (width, k) = (512usize, 10usize);
    let spec = ref_spec([2, width, k], false);
    let flat = vec![0.0f32; width];
    let mut logits = vec![-2.0f32; 2 * width];
    // Row 0: 20-way exact tie across different threads and SGs.
    for c in (3..width).step_by(width / 20) {
        logits[c] = 1.25;
    }
    // Row 1: identical values pick ascending indices.
    logits[width..].fill(0.5);
    run_rt_case("rt_ties", spec, &logits, &flat, None);

    // Scores that are all zero yield zero gates.
    let zero = vec![-200.0f32; 2 * width];
    run_rt_case("rt_zero_sum", spec, &zero, &flat, None);

    // Negative controls: perturbing one logit or bias fails parity.
    let logits = make_vec(2 * width, 2.0, 555);
    let bias = make_vec(width, 0.25, 666);
    let good = ref_route(&logits, &bias, spec);
    let want = Some((&good.ids[..], &good.gates[..]));
    let mut bad_l = logits.clone();
    bad_l[good.ids[0] as usize] -= 5.0;
    run_rt_case("rt_neg_logit", spec, &bad_l, &bias, want);
    let mut bad_b = bias;
    bad_b[good.ids[0] as usize] -= 5.0;
    run_rt_case("rt_neg_bias", spec, &logits, &bad_b, want);
}

/// Bit-exact row invariance across m=1,2,4,5,8,16 plus negative control.
pub fn parity_invar() {
    let (width, k) = (512usize, 10usize);
    for (ctag, bf16) in [("f32", false), ("bf16", true)] {
        let flags = pack_flags(&shared_spec(ref_spec([16, width, k], bf16)));
        let text = route_text(bf16, false, bf16);
        let unit = format!("{CL_SHIM}\n{text}");
        let tracked = make_vec(width, 2.2, 777 + width as u64);
        let distractor = make_vec(16 * width, 2.2, 888 + width as u64);
        let bias = make_vec(width, 0.3, 999 + width as u64);

        let mut drv = String::from(HOST_RT);
        let in_cty = if bf16 {
            "const ushort *"
        } else {
            "const float *"
        };
        let out_cty = if bf16 { "ushort *" } else { "float *" };
        let _ = writeln!(
            drv,
            "extern void {ENTRY_512}({in_cty}, const float *, {out_cty}, uint *, \
             float, uint, uint, uint, uint, uint);"
        );
        if bf16 {
            let tb: Vec<u16> = tracked.iter().map(|&v| f2bf(v)).collect();
            let db: Vec<u16> = distractor.iter().map(|&v| f2bf(v)).collect();
            emit_arr(&mut drv, "ushort", "g_trk", &tb);
            emit_arr(&mut drv, "ushort", "g_dist", &db);
        } else {
            let tu: Vec<u32> = tracked.iter().map(|&v| v.to_bits()).collect();
            let du: Vec<u32> = distractor.iter().map(|&v| v.to_bits()).collect();
            emit_arr(&mut drv, "uint", "g_trk", &tu);
            emit_arr(&mut drv, "uint", "g_dist", &du);
        }
        let bu: Vec<u32> = bias.iter().map(|&v| v.to_bits()).collect();
        emit_arr(&mut drv, "uint", "g_bu", &bu);
        let elem_ty = if bf16 { "ushort" } else { "uint" };
        let in_cast = if bf16 { "g_in" } else { "(const float *)g_in" };
        let out_cast = if bf16 { "g_gates" } else { "(float *)g_gates" };
        let scale_bits = NANO_SCALE.to_bits();
        let max_in = 16 * width;
        let max_out = 16 * k;
        let _ = writeln!(
            drv,
            r#"static {elem_ty} g_in[{max_in}];
static {elem_ty} g_gates[{max_out}];
static uint g_ids[{max_out}];
static {elem_ty} g_base_g[{k}];
static uint g_base_i[{k}];
static uint g_cur_m;
static float g_scale;
static void run_one(void) {{
    {ENTRY_512}({in_cast}, (const float *)g_bu, {out_cast}, g_ids, g_scale, g_cur_m, {width}u, {k}u, 0u, {flags}u);
}}
static void launch_m(uint m, uint slot, int perturb) {{
    memcpy(g_in, g_dist, (size_t)m * {width}u * sizeof({elem_ty}));
    memcpy(g_in + (size_t)slot * {width}u, g_trk, {width}u * sizeof({elem_ty}));
    if (perturb) {{
        uint top_c = g_base_i[0];
        g_in[(size_t)slot * {width}u + top_c] ^= (sizeof({elem_ty}) == 2 ? 0x8000u : 0x80000000u);
    }}
    g_cur_m = m;
    run_grid(m, 1u, 64, run_one);
}}
int main(void) {{
    uint sb = {scale_bits}u;
    memcpy(&g_scale, &sb, 4);
    launch_m(1u, 0u, 0);
    memcpy(g_base_g, g_gates, {k}u * sizeof({elem_ty}));
    memcpy(g_base_i, g_ids, {k}u * sizeof(uint));
    const uint ms[5] = {{2u, 4u, 5u, 8u, 16u}};
    const uint slots[5] = {{1u, 2u, 3u, 5u, 11u}};
    for (int idx = 0; idx < 5; idx++) {{
        uint m = ms[idx], sl = slots[idx];
        launch_m(m, sl, 0);
        if (memcmp(g_base_i, g_ids + (size_t)sl * {k}u, {k}u * sizeof(uint)) != 0 ||
            memcmp(g_base_g, g_gates + (size_t)sl * {k}u, {k}u * sizeof({elem_ty})) != 0) {{
            fprintf(stderr, "row invariance drift at m=%u slot=%u\n", m, sl);
            return 1;
        }}
    }}
    launch_m(5u, 3u, 1);
    if (memcmp(g_base_i, g_ids + 3u * {k}u, {k}u * sizeof(uint)) == 0 &&
        memcmp(g_base_g, g_gates + 3u * {k}u, {k}u * sizeof({elem_ty})) == 0) {{
        fprintf(stderr, "invariance negative control missed 1-element perturbation\n");
        return 1;
    }}
    return 0;
}}
"#
        );
        run_host_cl(&format!("rt_invar_{ctag}"), &[("rt", unit)], &drv);
    }
}
