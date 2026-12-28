//! Texts with known numbers against open ones, bit for bit.

use tessera_device::Backend;
use tessera_lower::{Plan, Source};

use super::{CL_SHIM, HOST_RT, check_ze_extra, check_ze_limits, gdp_gates, norm_gate, run_host_cl};
use crate::gdp_gates::{gdp_fixed, gdp_text};
use crate::norm_gate::{NG_ENTRY_W1, NG_ENTRY_W4, ng_source_text};

/// One kernel and the launches it serves on four cards.
struct Known {
    entries: &'static [&'static str],
    text: fn(&str) -> &'static str,
    /// The lines a plan puts before the text.
    right: String,
    /// The same with one number changed.
    wrong: String,
    /// The driver's constants, as C.
    driver: &'static str,
}

/// A card's part of the model, in the launches' terms.
const NORM: &str = "#define NG_FIXED groups = 6u; width = 64u; head_dim = 64u; flags = 211u;\n";
const GATES: [usize; 3] = [6, 18, 3072];
const GATE_FLAGS: u32 = 1023;

const NORM_DRIVER: &str = r#"
#define TYPES const void *, const void *, const void *, const void *, const void *, void *, \
    float, uint, uint, uint, uint, uint
#define ARGS scan, scan, weight, gate, weight, out, 1e-5f, rows, 6u, 64u, 64u, 211u
#define BYTES (16u * 384u * 2u)
#define FORMS 3u
#define GRID entry ? (rows * 6u + 3u) / 4u : rows * 6u, 1u, entry ? 64u : 16u
static ushort scan[16 * 384], gate[16 * 384], weight[384];
static void setup(uint form) {
    // Plain values, squares that overflow, squares that vanish.
    static const float most[] = {2.0f, 1e25f, 1e-25f};
    fill(scan, 16 * 384, most[form]);
    fill(gate, 16 * 384, 2.5f);
    fill(weight, 384, 1.5f);
}
"#;

const GATES_DRIVER: &str = r#"
#define TYPES const ushort *, const ushort *, const void *, const void *, const ushort *, \
    void *, void *, uint, uint, uint, uint, float, uint
#define ARGS x, w_decay, bias, a_log, w_beta, out, out + 192, rows, 6u, 18u, 3072u, 0.0f, 1023u
#define BYTES 768u
#define FORMS 2u
#define GRID 24u, (rows + 3u) / 4u, 128u
static ushort x[16 * 3072], w_decay[6 * 3072], w_beta[18 * 3072], bias[6], a_log[6];
static void setup(uint form) {
    // Small logits, then some at both ends of a sigmoid.
    fill(x, 16 * 3072, form ? 8.0f : 0.08f);
    fill(w_decay, 6 * 3072, 0.12f);
    fill(w_beta, 18 * 3072, 0.12f);
    fill(bias, 6, 1.5f);
    fill(a_log, 6, 0.4f);
}
"#;

const PRELUDE: &str = r#"
static uint seed = 7u, rows, form, entry;
static float draw(float most) {
    seed = seed * 1664525u + 1013904223u;
    return most * ((float)(seed >> 8) / 8388608.0f - 1.0f);
}
static ushort half(float v) {
    uint bits;
    memcpy(&bits, &v, 4);
    return (ushort)(bits >> 16u);
}
static void fill(ushort *p, size_t n, float most) {
    for (size_t i = 0; i < n; i++) p[i] = half(draw(most));
}
static uchar first[1 << 20], out[1 << 20], kept[3][1 << 20];
"#;

const MAIN: &str = r#"
static entry_fn now;
static void call(void) { now(ARGS); }
int main(void) {
    static const uint counts[] = {1u, 2u, 3u, 4u, 5u, 8u, 16u};
    memset(first, 0xa5, sizeof(first));
    for (entry = 0u; entry < sizeof(texts) / sizeof(texts[0]); entry++) {
        size_t stored = 0, moved = 0, seen = 0;
        for (uint i = 0u; i < 7u * FORMS; i++) {
            rows = counts[i / FORMS];
            form = i % FORMS;
            setup(form);
            for (uint t = 0u; t < 3u; t++) {
                memcpy(out, first, BYTES);
                now = texts[entry][t];
                run_grid(GRID, call);
                memcpy(kept[t], out, BYTES);
            }
            for (size_t b = 0; b < BYTES; b++) {
                stored += kept[0][b] != first[b];
                moved += kept[0][b] != kept[1][b];
                seen += kept[0][b] != kept[2][b];
            }
        }
        if (stored < 1000 || moved || !seen) {
            fprintf(stderr, "entry %u: %zu bytes stored, %zu moved, %zu by the control\n",
                entry, stored, moved, seen);
            return 1;
        }
    }
    return 0;
}
"#;

fn gates_text(fixed: &str) -> &'static str {
    gdp_text(true, fixed)
}

/// Every kernel with the numbers of the measured model.
fn known() -> [Known; 2] {
    [
        Known {
            entries: &[NG_ENTRY_W1, NG_ENTRY_W4],
            text: ng_source_text,
            right: NORM.into(),
            wrong: NORM.replace("211u", "210u"),
            driver: NORM_DRIVER,
        },
        Known {
            entries: &[crate::gdp_gates::ENTRY_BF16],
            text: gates_text,
            right: gdp_fixed(GATES, GATE_FLAGS),
            // One rounding less.
            wrong: gdp_fixed(GATES, GATE_FLAGS & !32),
            driver: GATES_DRIVER,
        },
    ]
}

/// Known numbers keep every bit at 1 to 16 rows.
pub fn fixed_keeps_bits() {
    for kernel in known() {
        let texts = [
            ("open", ""),
            ("known", &kernel.right),
            ("wrong", &kernel.wrong),
        ];
        let unit = |(tag, fixed): (&'static str, &str)| {
            let own = kernel
                .entries
                .iter()
                .map(|e| format!("#define {e} {tag}_{e}\n"));
            let text = (kernel.text)(fixed);
            (tag, format!("{}{CL_SHIM}\n{text}", own.collect::<String>()))
        };
        let units = texts.map(unit);
        let named = |e: &&str| texts.map(|(tag, _)| format!("{tag}_{e}"));
        let named: Vec<_> = kernel.entries.iter().map(named).collect();
        let all = named.iter().flatten();
        let extern_lines: String = all.map(|n| format!("extern void {n}(TYPES);\n")).collect();
        let table: Vec<_> = named
            .iter()
            .map(|n| format!("{{{}}}", n.join(", ")))
            .collect();
        let driver = format!(
            "{HOST_RT}{PRELUDE}{}typedef void (*entry_fn)(TYPES);\n{extern_lines}\
             static const entry_fn texts[][3] = {{{}}};\n{MAIN}",
            kernel.driver,
            table.join(", ")
        );
        run_host_cl(&format!("fixed-{}", kernel.entries[0]), &units, &driver);
    }
}

/// The text of `rule`'s launch in `plan`.
fn text_of(plan: &Plan, rule: &str) -> &'static str {
    let step = plan.steps.iter().find(|s| s.rule == rule);
    let Source::Fixed { text, .. } = step.expect("the rule's launch").kernel.source() else {
        panic!("{rule} has no written text");
    };
    text[Backend::Intel]
}

/// Plans carry the numbers that the bit test ran with.
pub fn fixed_in_plans() {
    let [norm, gates] = known();
    let graph = norm_gate::ng_card_graph(true);
    for rows in [1, 4, 16, 64] {
        let plan = norm_gate::ng_card_plan(&graph, rows, true, false);
        assert_eq!(text_of(&plan, "intel_norm_gate"), (norm.text)(&norm.right));
    }
    let plat = super::b70_platform();
    for (knob, want) in [
        (None, (gates.text)(&gates.right)),
        (Some("intel_gdp_decay_beta:fixed=0"), (gates.text)("")),
    ] {
        let plan = gdp_gates::gdp_plan_on(&plat, 4, true, knob);
        assert_eq!(text_of(&plan, "intel_gdp_decay_beta"), want, "{knob:?}");
    }
}

/// Every text with known numbers fits 128 registers.
pub fn fixed_compiles() {
    let [norm, gates] = known();
    check_ze_extra((norm.text)(&norm.right), "fixed", true, norm.entries);
    // The compiler lists 32 lanes for this one as well.
    check_ze_limits((gates.text)(&gates.right), "fixed-gates");
}
