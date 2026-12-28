//! The write-and-norm program against a plain reference.

use std::fmt::Write as _;

use tessera_graph::DimName::Rows;
use tessera_graph::Graph;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Arg, Pins, Plan, Step, lower};

use crate::testutil::audit::{WR_EPS_A, WR_EPS_B, WR_FORGET, WR_SCALE, b70_dev, wr_graph};
use crate::testutil::{CL_SHIM, HOST_RT, check_ze_limits, run_host_cl};
use crate::wide_row::{ENTRY_ROW, Forms, fits, row_text};

/// The rule that lowers the step.
pub const RULE: &str = "intel_wide_residual";

/// Row counts whose bits must agree.
const ROWS: [usize; 10] = [1, 2, 3, 4, 5, 8, 16, 17, 64, 512];

/// Graph of one step with one or two norms.
pub fn lone_step(two: bool, emit: bool) -> Graph {
    wr_graph(3072, two, emit, false)
}

/// BF16 rows and weights, outputs in BF16 or F32.
fn plan_of(g: &Graph, rows: u64, bf16: bool) -> Plan {
    let out = if bf16 { BF16_FORM } else { F32_FORM };
    let pins = Pins::all(BF16_FORM).activations(BF16_FORM).outputs(out);
    let dev = b70_dev(true, true, None).pinned(pins);
    lower(g, 0, &[(Rows, rows)], &dev).expect("lower the step")
}

/// The lone step's plan for the card.
pub fn lone_plan(g: &Graph, rows: u64, bf16: bool) -> Plan {
    let plan = plan_of(g, rows, bf16);
    let step = step_of(&plan);
    let forms: Vec<_> = step.reads.iter().map(|s| s.form).collect();
    assert_eq!(&*step.kernel.entry(), ENTRY_ROW, "{rows} rows: {forms:?}");
    plan
}

fn step_of(plan: &Plan) -> &Step {
    let found = plan.steps.iter().find(|s| s.rule == RULE);
    found.expect("a wide-residual step")
}

/// A launch passes the slots and numbers its text names.
pub fn arguments_match() {
    let forms = FORMS.into_iter().filter(|&[_, emit, bf16]| bf16 || !emit);
    for [two, emit, bf16] in forms {
        let plan = lone_plan(&lone_step(two, emit), 4, bf16);
        let step = step_of(&plan);
        let args = step.kernel.launches(step).remove(0).args;
        // Streams that two norms read are stored in any case.
        let emit = emit || two;
        // One norm alone names its readout, gain and output twice.
        let (reads, norms) = if two {
            ([2, 3, 4, 6, 0, 1, 5, 7], [1, 0])
        } else {
            ([2, 3, 4, 4, 0, 1, 5, 5], [0, 0])
        };
        let stored = if emit { norms[0] + 1 } else { 0 };
        let mut want: Vec<Arg> = reads.map(|i| step.read(i)).into();
        want.extend([norms[0], norms[1], stored].map(|i| step.out_at(i)));
        want.extend([4, 3, 3072].map(Arg::count));
        let floor = if two { WR_EPS_B } else { WR_EPS_A };
        want.extend([WR_SCALE, WR_FORGET, WR_EPS_A, floor].map(|v| Arg::value(&v)));
        let form = usize::from(bf16) | usize::from(two) << 1;
        want.extend([usize::from(emit), form].map(Arg::count));
        assert!(args == want, "two={two} emit={emit}: {args:?}");
    }
    // Streams stored in F32 are written by themselves.
    let plan = plan_of(&lone_step(true, true), 4, false);
    let taken = plan.steps.iter().any(|s| &*s.kernel.entry() == ENTRY_ROW);
    assert!(!taken, "F32 streams");
}

/// Only shapes and forms of the text take it.
pub fn others_stay() {
    let all = |stored| Forms {
        reads: true,
        norms: [true; 2],
        stored,
    };
    for (streams, dim) in [(3, 3072), (4, 3072), (4, 2048), (2, 1024)] {
        assert!(fits(streams, dim, &all(Some(true))), "{streams} x {dim}");
    }
    for (streams, dim) in [(5, 3072), (3, 4096), (3, 3200), (3, 128)] {
        assert!(!fits(streams, dim, &all(Some(true))), "{streams} x {dim}");
    }
    assert!(!fits(3, 3072, &all(Some(false))));
    let reads = Forms {
        reads: false,
        ..all(None)
    };
    let mixed = Forms {
        norms: [true, false],
        ..all(None)
    };
    assert!(!fits(3, 3072, &reads) && !fits(3, 3072, &mixed));
}

/// The reference agrees at every row count, and rows alone.
pub fn bits_hold() {
    let text = row_text(3, 3072);
    for (at, form) in FORMS.into_iter().enumerate() {
        compare(&format!("wn_{at}"), (3, 3072), &[form], text, false);
    }
    compare("wn_small", (4, 1024), &FORMS, row_text(4, 1024), false);
    compare("wn_mid", (2, 2048), &FORMS, row_text(2, 2048), false);
}

/// Faults put into the text must change bits.
pub fn faults_show() {
    let text = row_text(3, 3072);
    for (at, (from, to, places)) in [
        // The norm reads the stream before it is rounded.
        (
            "float4 v = wn_wide(h);",
            "float4 v = wn_fma(wn_wide(st[s]), hold[s], u * put[s]);",
            1,
        ),
        // The turns add up in the other order.
        ("k * 256u", "(WN_TURNS - 1u - k) * 256u", 6),
        // The second readout takes the first one's gates.
        ("(gate, 12u + s)", "(gate, 8u + s)", 1),
        // Both norms take one floor.
        ("+ eps_b)", "+ eps_a)", 1),
        // Rows lie as if there were one stream.
        ("row * streams * quads", "row * quads", 1),
        // Both norms take one gain.
        ("wn_get(gain_b,", "wn_get(gain_a,", 1),
        // Streams are stored without being asked for.
        ("if (emit != 0u)", "if (rows != 0u)", 1),
        // A second norm is stored without being asked for.
        ("(form & WN_SECOND) != 0u", "rows != 0u", 1),
        // The retention gate loses its sign.
        ("(kind == 1u) ? -x : x", "x", 1),
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(text.matches(from).count(), places, "fault {at} moved");
        let bad = text.replace(from, to);
        compare(&format!("wn_fault{at}"), (3, 3072), &FORMS, &bad, true);
    }
}

/// The card's compiler keeps every shape in registers.
pub fn texts_compile() {
    for dim in [1024, 2048, 3072] {
        for streams in 2..=4 {
            check_ze_limits(row_text(streams, dim), &format!("wn_{streams}x{dim}"));
        }
    }
}

/// Two norms, stored streams, BF16 norms: each on or off.
const FORMS: [[bool; 3]; 8] = [
    [true, true, true],
    [false, true, true],
    [true, false, true],
    [false, false, true],
    [true, true, false],
    [false, true, false],
    [true, false, false],
    [false, false, false],
];

/// Runs the reference and `text` on the same rows.
fn compare(
    tag: &str,
    (streams, dim): (usize, usize),
    forms: &[[bool; 3]],
    text: &str,
    faulty: bool,
) {
    let units = [("row", format!("{CL_SHIM}\n{text}"))];
    let floats = [WR_SCALE, WR_FORGET, WR_EPS_A, WR_EPS_B].map(|v| format!("{v:.9e}f"));
    let forms = forms.iter().map(|f| {
        let [two, emit, bf16] = f.map(u8::from);
        format!("{{{two}, {emit}, {bf16}}}")
    });
    let mut drv = String::from(HOST_RT);
    let _ = writeln!(
        drv,
        "#define S {streams}
#define D {dim}
#define MOST {most}
#define FAULTY {faulty}
#define FLOATS {floats}
static const uint counts[] = {{{counts}}};
static const uint forms[][3] = {{{forms}}};
#define P const ushort *
extern void {ENTRY_ROW}(P, P, P, P, P, P, P, P, void *, void *, ushort *, uint, uint, uint, float, float, float, float, uint, uint);",
        most = ROWS[ROWS.len() - 1],
        faulty = u8::from(faulty),
        floats = floats.join(", "),
        counts = ROWS.map(|r| format!("{r}u")).join(", "),
        forms = forms.collect::<Vec<_>>().join(", "),
    );
    drv.push_str(DRIVER);
    run_host_cl(tag, &units, &drv);
}

/// Fills rows of eight kinds, runs both, compares bytes.
const DRIVER: &str = r#"
static ushort in[MOST * S * D], upd[MOST * D], gate[4][S], gain[2][D];
static ushort keep[2][MOST * S * D];
static float norm[2][2][MOST * D];
static uint rows, two, emit, bf16, row;
static uint64_t seed = 0x9e3779b97f4a7c15ull;
static const float fl[4] = {FLOATS};
static float draw(float wide) {
    seed = seed * 6364136223846793005ull + 1u;
    return ((float)(seed >> 40) / 8388608.0f - 1.0f) * wide;
}
static ushort round_bf(float x) {
    uint b;
    memcpy(&b, &x, 4);
    return (ushort)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}
static float value(uint kind, uint c) {
    switch (kind) {
    case 0: return draw(1.5f);                         // like the model
    case 1: return draw(1.0f) < 0.0f ? -0.0f : 0.0f;   // zeros of both signs
    case 2: return draw(0.004f);                       // the floors count
    case 3: return draw(900.0f);
    case 4: return 0.0078125f * (float)(int)draw(400.0f); // ties in rounding
    case 5: return c == 77u ? 700.0f : draw(0.01f);    // one large value
    case 6: return (c & 1u) ? 1.0f : -1.0f;            // streams cancel
    default: return (float)c * 0.001f;
    }
}
static void set_weights(uint kind) {
    for (uint g = 0; g < 4u; g++) {
        for (uint s = 0; s < S; s++) {
            gate[g][s] = round_bf(kind == 2u ? 0.0f : draw(kind == 1u ? 90.0f : 4.0f));
        }
    }
    for (uint c = 0; c < 2u * D; c++) gain[c / D][c % D] = round_bf(1.0f + draw(0.7f));
}
static float wide(ushort h) {
    uint b = (uint)h << 16;
    float x;
    memcpy(&x, &b, 4);
    return x;
}
static float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
// Value by value, with the program's order of additions.
static void run_plain(void) {
    static float mix[2][D];
    float put[S], hold[S], read[2][S];
    for (uint s = 0; s < S; s++) {
        put[s] = sigmoid(wide(gate[0][s])) * fl[0];
        hold[s] = 1.0f - fl[1] * sigmoid(-wide(gate[1][s]));
        for (uint n = 0; n < 2u; n++) read[n][s] = sigmoid(wide(gate[2u + n][s]));
    }
    for (uint r = 0; r < rows; r++) {
        memset(mix, 0, sizeof(mix));
        for (uint i = 0; i < S * D; i++) {
            uint s = i / D, c = i % D, at = r * S * D + i;
            ushort h = round_bf(fmaf(wide(in[at]), hold[s], wide(upd[r * D + c]) * put[s]));
            if (emit) keep[0][at] = h;
            for (uint n = 0; n <= two; n++) mix[n][c] = fmaf(wide(h), read[n][s], mix[n][c]);
        }
        for (uint n = 0; n <= two; n++) {
            float part[256] = {0}, total = 0.0f;
            for (uint c = 0; c < D; c += 4u) {
                const float *m = mix[n] + c;
                part[c / 4u % 256u] +=
                    fmaf(m[0], m[0], fmaf(m[1], m[1], fmaf(m[2], m[2], m[3] * m[3])));
            }
            for (uint t = 0; t < 256u; t += 16u) {
                float sum = 0.0f;
                for (uint l = 0; l < 16u; l++) sum += part[t + l];
                total += sum;
            }
            float inv = 1.0f / sqrtf(total / (float)D + fl[2u + n]);
            for (uint c = 0; c < D; c++) {
                float v = mix[n][c] * inv * wide(gain[n][c]);
                if (bf16) ((ushort *)norm[0][n])[r * D + c] = round_bf(v);
                else norm[0][n][r * D + c] = v;
            }
        }
    }
}
static void run_row(void) {
    uint b = two ? 1u : 0u;
    iwr_row_norm(gate[0], gate[1], gate[2], gate[2 + b], in, upd, gain[0], gain[b], norm[1][0],
                 norm[1][1], keep[1], rows, S, D, fl[0], fl[1], fl[2], fl[2 + b], emit,
                 bf16 | (two << 1));
}
// One row alone, its streams stored the other way round.
static void run_alone(void) {
    uint b = two ? 1u : 0u, at = row * D * (bf16 ? 2u : 4u);
    iwr_row_norm(gate[0], gate[1], gate[2], gate[2 + b], in + row * S * D, upd + row * D, gain[0],
                 gain[b], (char *)norm[0][0] + at, (char *)norm[0][1] + at, keep[0] + row * S * D,
                 1u, S, D, fl[0], fl[1], fl[2], fl[2 + b], 1u - emit, bf16 | (two << 1));
}
int main(void) {
    uint wrong = 0;
    for (uint f = 0; f < sizeof(forms) / sizeof(forms[0]); f++) {
        two = forms[f][0], emit = forms[f][1], bf16 = forms[f][2];
        for (uint n = 0; n < sizeof(counts) / sizeof(counts[0]); n++) {
            rows = counts[n];
            // The largest launches run in the first form only.
            if (rows > 17u && (FAULTY || f > 0u || !two)) continue;
            set_weights((n + f) % 3u);
            for (uint i = 0; i < rows * S * D; i++) {
                uint r = i / (S * D), s = (i / D) % S, kind = (r + n + f) & 7u;
                float v = value(kind, i % D);
                in[i] = round_bf(kind == 6u && s == 1u ? -v : v);
            }
            for (uint i = 0; i < rows * D; i++) upd[i] = round_bf(value((i / D + n + f) & 7u, i % D));
            memset(keep, 0xA5, sizeof(keep));
            memset(norm, 0xA5, sizeof(norm));
            run_plain();
            run_grid(rows, 1, 256, run_row);
            // Memory outside a launch's outputs stays untouched too.
            if (memcmp(keep[0], keep[1], sizeof(keep[0])) || memcmp(norm[0], norm[1], sizeof(norm[0]))) {
                wrong++;
                if (!FAULTY) fprintf(stderr, "form %u, %u rows differ\n", f, rows);
            }
            memset(norm[0], 0xA5, sizeof(norm[0]));
            for (row = 0; row < rows; row++) run_grid(1, 1, 256, run_alone);
            if (memcmp(norm[0], norm[1], sizeof(norm[0]))) {
                wrong++;
                if (!FAULTY) fprintf(stderr, "form %u, a row of %u differs alone\n", f, rows);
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
