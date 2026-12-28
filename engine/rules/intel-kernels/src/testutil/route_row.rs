//! Bit checks of the one-thread router against the shared one.

use std::fmt::Write as _;

use tessera_graph::DimName::Rows;
use tessera_graph::Graph;
use tessera_lower::{Plan, lower};

use crate::route::{ENTRY_512, RouteSpec, pack_flags, route_text};
use crate::route_row::{ENTRY_ROW, ROW_LANES, fits, row_text};
use crate::testutil::audit::b70_dev;
use crate::testutil::audit_ops::rt_graph_f32;
use crate::testutil::{CL_SHIM, HOST_RT, check_ze_limits, run_host_cl};

/// Knob that shares every row among 64 threads.
pub const OLD_ROUTER: &str = "intel_route:one_thread=0";

/// Row counts whose bits must agree.
const ROWS: [usize; 10] = [1, 2, 3, 4, 5, 8, 16, 17, 64, 512];

/// Mistral 5 Nano's router: 10 of 512 experts, scale 3.16.
fn nano() -> RouteSpec {
    RouteSpec {
        rows: 1,
        width: 512,
        k: 10,
        first: 0,
        in_bf16: true,
        bias_bf16: false,
        out_bf16: true,
        mid_bf16: true,
        unit_bf16: true,
        route_scale: 3.16,
        one_thread: true,
    }
}

/// Graph of the router alone, over given BF16 logits.
pub fn lone_router() -> Graph {
    rt_graph_f32(0, 512, 10, true)
}

/// The lone router's plan for the card, new or old.
pub fn lone_plan(g: &Graph, rows: u64, old: bool) -> Plan {
    let dev = b70_dev(true, true, old.then_some(OLD_ROUTER));
    let plan = lower(g, 0, &[(Rows, rows)], &dev).expect("lower the router");
    let entry = if old { ENTRY_512 } else { ENTRY_ROW };
    let runs = |p: &Plan| p.steps.iter().any(|s| &*s.kernel.entry() == entry);
    assert!(runs(&plan), "{entry} missing at {rows} rows");
    plan
}

/// Forms beside Nano's that one thread also routes.
fn others() -> Vec<(&'static str, RouteSpec)> {
    let f32s = RouteSpec {
        in_bf16: false,
        out_bf16: false,
        unit_bf16: false,
        bias_bf16: true,
        ..nano()
    };
    let small = RouteSpec {
        width: 128,
        k: 32,
        first: 7,
        ..nano()
    };
    let mid = RouteSpec {
        width: 384,
        k: 1,
        bias_bf16: true,
        ..nano()
    };
    vec![("f32", f32s), ("small", small), ("mid", mid)]
}

/// Both kernels agree bit for bit at every row count.
pub fn bits_hold() {
    compare("rr_nano", &nano(), row_text(&nano()), false);
    for (tag, spec) in others() {
        assert!(fits(&spec), "{tag}");
        compare(&format!("rr_{tag}"), &spec, row_text(&spec), false);
    }
}

/// Faults put into the text must change bits.
pub fn faults_show() {
    let text = row_text(&nano());
    for (at, (from, to)) in [
        // The higher of two equal experts wins.
        ("(b.key > a.key)", "(b.key >= a.key)"),
        // An expert is picked twice.
        ("? RR_USED :", "? all[g][i].key :"),
        // One set reads its neighbour's bias.
        (
            "RR_BIAS4(bias + g * 128u)",
            "RR_BIAS4(bias + (g & 2u) * 128u)",
        ),
        // Keys come from unrounded scores.
        ("rr_order(ik_bf2f(sc) +", "rr_order(ik_sigmoid(raw[g][i]) +"),
        // Negative keys sort backwards.
        ("return i ^ (int)((uint)(i >> 31) >> 1u);", "return i;"),
        // The largest tag wins a tie between lanes.
        (
            "(m.key == top) ? m.tag : UINT_MAX",
            "(m.key == top) ? m.tag ^ (3u << 16u) : UINT_MAX",
        ),
        // The unit sum keeps its full precision.
        (
            "RR_ROUND(ik_bf2f((ushort)pick) * inv)",
            "(ik_bf2f((ushort)pick) * inv)",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(text.matches(from).count(), 1, "fault {at} has no place");
        compare(
            &format!("rr_fault{at}"),
            &nano(),
            &text.replace(from, to),
            true,
        );
    }
}

/// The card's compiler keeps every form in registers.
pub fn texts_compile() {
    check_ze_limits(row_text(&nano()), "rr_nano");
    for (tag, spec) in others() {
        check_ze_limits(row_text(&spec), &format!("rr_{tag}"));
    }
}

/// Runs the shared router and `text` on the same rows.
fn compare(tag: &str, spec: &RouteSpec, text: &str, faulty: bool) {
    let old = route_text(spec.in_bf16, spec.bias_bf16, spec.out_bf16);
    let units = [
        ("old", format!("{CL_SHIM}\n{old}")),
        ("new", format!("{CL_SHIM}\n{text}")),
    ];
    let most = ROWS[ROWS.len() - 1];
    let mut drv = format!(
        "{HOST_RT}\n#define W {}\n#define K {}\n#define MOST {most}\n",
        spec.width, spec.k
    );
    for (name, bf16) in [
        ("IN", spec.in_bf16),
        ("BIAS", spec.bias_bf16),
        ("OUT", spec.out_bf16),
    ] {
        let c = if bf16 { "ushort" } else { "float" };
        let _ = writeln!(
            drv,
            "typedef {c} T_{name};\n#define {name}_BF16 {}",
            u8::from(bf16)
        );
    }
    let _ = writeln!(
        drv,
        "extern void {ENTRY_512}(const T_IN *, const T_BIAS *, T_OUT *, uint *, float, uint, uint, uint, uint, uint);
extern void {ENTRY_ROW}(const T_IN *, const T_BIAS *, T_OUT *, uint *);
#define SCALE {}u
#define FIRST {}u
#define FLAGS {}u
#define LANES {ROW_LANES}u
#define FAULTY {}
static const uint counts[] = {{{}}};",
        spec.route_scale.to_bits(),
        spec.first,
        pack_flags(spec),
        u8::from(faulty),
        ROWS.map(|r| format!("{r}u")).join(", "),
    );
    drv.push_str(DRIVER);
    run_host_cl(tag, &units, &drv);
}

/// Fills rows of eight kinds, runs both, compares bytes.
const DRIVER: &str = r#"
static T_IN in[MOST * W];
static T_BIAS bias[W];
static T_OUT out[2][MOST * K];
static uint ids[2][MOST * K], rows;
static uint64_t seed = 0x9e3779b97f4a7c15ull;
static float scale;
static float draw(float wide) {
    seed = seed * 6364136223846793005ull + 1u;
    return ((float)(seed >> 40) / 8388608.0f - 1.0f) * wide;
}
static ushort round_bf(float x) {
    uint b;
    memcpy(&b, &x, 4);
    return (ushort)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}
#define PUT_0(x) (x)
#define PUT_1(x) round_bf(x)
#define PUT_(b, x) PUT_##b(x)
#define PUT(b, x) PUT_(b, x)
static float value(uint kind, uint c) {
    switch (kind) {
    case 0: return draw(4.0f);                             // like the model
    case 1: return (float)(int)draw(3.0f);                 // many equal scores
    case 2: return -200.0f - (float)(c & 7u);              // every score is zero
    case 3: return draw(30.0f);                            // scores near 0 and 1
    case 4: return 0.75f;                                  // all alike
    case 5: return c % 37u == 5u ? 2.0f + draw(0.01f) : -3.0f;
    case 6: return draw(0.02f);                            // near ties
    default: return (float)c * (c & 1u ? 0.01f : -0.01f);  // sorted
    }
}
static void set_bias(uint kind) {
    for (uint c = 0; c < W; c++) {
        float b = draw(0.3f);
        if (kind == 1u) b = 0.0f;
        if (kind == 2u) b = -2.0f + (float)(c % 3u);
        if (kind == 3u && c % (W / 4u) > 0u) b = -INFINITY;
        bias[c] = PUT(BIAS_BF16, b);
    }
}
static void run_old(void) {
    intel_route_512(in, bias, out[0], ids[0], scale, rows, W, K, FIRST, FLAGS);
}
static void run_new(void) { intel_route_row(in, bias, out[1], ids[1]); }
int main(void) {
    uint bits = SCALE, wrong = 0;
    memcpy(&scale, &bits, 4);
    for (uint kind = 0; kind < 4; kind++) {
        set_bias(kind);
        for (uint n = 0; n < sizeof(counts) / sizeof(counts[0]); n++) {
            rows = counts[n];
            if (rows > 64u && kind > 0u) continue;
            for (uint i = 0; i < rows * W; i++) in[i] = PUT(IN_BF16, value((i / W + n) & 7u, i % W));
            memset(out, 0xA5, sizeof(out));
            memset(ids, 0xA5, sizeof(ids));
            ik_lanes = 16;
            run_grid(rows, 1, 64, run_old);
            ik_lanes = LANES;
            run_grid(rows, 1, LANES, run_new);
            // The untouched rest must stay untouched too.
            if (memcmp(out[0], out[1], sizeof(out[0])) || memcmp(ids[0], ids[1], sizeof(ids[0]))) {
                wrong++;
                if (!FAULTY) fprintf(stderr, "bias %u, %u rows differ\n", kind, rows);
            }
        }
    }
    if (FAULTY) {
        if (!wrong) fprintf(stderr, "the fault stayed hidden\n");
        return wrong ? 0 : 1;
    }
    return wrong ? 1 : 0;
}
"#;
