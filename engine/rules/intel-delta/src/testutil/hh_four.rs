//! Lowering and compile tests for `intel_delta_hh_fours_run`.

use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Delta, DimName, Graph, Op, Output};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load, Pins};
use tessera_lower::{Backend, Compute, Device, Knobs, PEEK, Plan, Recipe, Shape, Source, lower};
use tessera_testkit::graphs::push_node;

use super::hh_decode::{base_spec, hh_card_graph, hh_slots_graph, lower_hh};
use super::hh_exact::fours_text;
use super::{
    CL_SHIM, DeltaRefSpec, HOST_RT, b70_platform, check_ze_extra, other_platform, run_host_cl,
};
use crate::common::FADE_KERNEL;
use crate::hh_four::{FOURS, GATHER, RunText, SCAN};

const DECODE: &str = "intel_delta_hh_decode";
const PLAIN: &str = "delta_rows";

/// Decode's kernel for every row count.
const OFF: &str = "intel_delta_hh:run=0";
const ON: &str = "intel_delta_hh:run=1";

fn names(plan: &Plan) -> Vec<String> {
    plan.steps.iter().map(|s| s.kernel.name().into()).collect()
}

/// Which recurrence a plan uses.
fn picked(plan: &Plan) -> &'static str {
    let names = names(plan);
    let has = |want: &str| names.iter().any(|n| n == want);
    let found: Vec<&'static str> = [FOURS, DECODE, PLAIN]
        .into_iter()
        .filter(|&n| has(n))
        .collect();
    assert_eq!(found.len(), 1, "one recurrence, got {names:?}");
    for part in [SCAN, GATHER] {
        assert_eq!(has(part), found[0] == FOURS, "{names:?}");
    }
    found[0]
}

/// Chip, sizes, knob, and the plan's recurrence.
type Pick<'a> = (&'a Platform, Vec<(DimName, u64)>, Option<&'a str>, &'a str);

/// Checks which row counts, modes and chips add by four.
pub fn lower_gate() {
    let (card, other) = (card_platform(), other_platform());
    let g = hh_card_graph(true, true);
    let plain = |r: u64| vec![(Rows, r)];
    let cases: Vec<Pick<'_>> = vec![
        (&card, plain(1), None, DECODE),
        (&card, plain(63), None, DECODE),
        (&card, plain(64), None, FOURS),
        (&card, plain(512), None, FOURS),
        (&card, plain(4096), None, FOURS),
        (&card, plain(64), Some(OFF), DECODE),
        (&card, plain(4096), Some(OFF), DECODE),
        (
            &card,
            plain(512),
            Some("intel_delta_hh:run_min_rows=513"),
            DECODE,
        ),
        (&card, plain(512), Some("intel_delta_hh:on=0"), PLAIN),
        (&card, vec![(Rows, 96), (PEEK, 1)], None, DECODE),
        (&other, plain(512), None, PLAIN),
        (&other, plain(512), Some(ON), PLAIN),
    ];
    for (plat, dims, knob, want) in cases {
        let plan = lower_hh(plat, &g, &dims, true, Compute::Bf16, knob);
        assert_eq!(picked(&plan), want, "{dims:?} {knob:?}");
    }
    let floats = hh_card_graph(false, false);
    let plan = lower_hh(&card, &floats, &plain(512), false, Compute::Exact, None);
    assert_eq!(picked(&plan), DECODE, "exact plans need decode's bits");
    let plan = lower_hh(&card, &g, &plain(512), true, Compute::Bf16, None);
    for (name, args) in [(SCAN, 4), (GATHER, 7), (FOURS, 6)] {
        let step = plan.steps.iter().find(|s| s.kernel.name() == name);
        let launch = step.expect("its step").launches()[0].clone();
        assert_eq!(launch.args.len(), args, "{name}");
        // Two walks of 256 lanes fill a core.
        let walk = Shape::grid((32, 1), 512);
        assert!(name != FOURS || launch.shape == walk, "{name}");
    }
    fours_bounds(&card);
    decode_shapes(&card);
}

/// Decode's groups: a slot, a head and sixteen columns each.
fn decode_shapes(card: &Platform) {
    let plain = Some(OFF);
    // Each of the four texts at least once.
    for (seqs, rows) in [(1, 1), (16, 1), (4, 4), (16, 64), (4, 65), (16, 300)] {
        let (g, dims) = (hh_slots_graph(seqs, true, true), [(Rows, rows)]);
        let plan = lower_hh(card, &g, &dims, true, Compute::Bf16, plain);
        let step = plan.steps.iter().find(|s| s.kernel.name() == DECODE);
        let shape = step.expect("decode").launches()[0].shape;
        // Six heads of 64 columns.
        let groups = seqs as usize * 6 * 4;
        let want = Shape::grid((groups, 1), 64);
        assert_eq!(shape, want, "{seqs} slots, {rows} rows");
    }
    // A commit takes the peek's inputs as stored.
    let dims = [(Rows, 4), (PEEK, 1)];
    let plan = lower_hh(
        card,
        &hh_card_graph(true, true),
        &dims,
        true,
        Compute::Bf16,
        None,
    );
    let names = names(&plan);
    let recurrences = names.iter().filter(|n| *n == DECODE).count();
    let widened = names.iter().filter(|n| *n == "widen").count();
    assert_eq!([recurrences, widened], [2, 0], "{names:?}");
}

/// Past the sizes of four rows, decode's kernel stays.
fn fours_bounds(card: &Platform) {
    // The last count is a grid of 65,536 chunks.
    for (seqs, rows, fits) in [
        (4_096, 64, true),
        (4_097, 64, false),
        (4, 262_108, true),
        (4, 262_112, false),
    ] {
        let (g, dims) = (hh_slots_graph(seqs, true, true), [(Rows, rows)]);
        let plan = lower_hh(card, &g, &dims, true, Compute::Bf16, None);
        assert_eq!(picked(&plan) == FOURS, fits, "{seqs} slots, {rows} rows");
    }
}

/// Compiles each tested text for the B70 without spills.
pub fn ocloc_gate() {
    let shapes = [(16, 6, 6, 64, 3), (16, 6, 3, 64, 3), (4, 4, 4, 40, 2)];
    for (seqs, heads, kv_heads, width, steps) in shapes {
        for io in [0x3f, 0] {
            let sp = DeltaRefSpec {
                heads,
                kv_heads,
                ..base_spec(128, width, steps, io, true)
            };
            let src = fours_text(&sp, seqs).source();
            let tag = format!("hh_fours{kv_heads}x{width}x{steps}_{io}");
            check_ze_extra(src, &tag, false, &[GATHER, FOURS]);
        }
    }
    for seqs in [1, 16, 4_096] {
        let src = RunText::scan(seqs, 64).source();
        check_ze_extra(src, &format!("hh_fours_scan{seqs}"), false, &[SCAN]);
    }
}

/// Long and mixed runs, repeated positions, and restarts.
pub fn ragged(rows: usize) -> (Vec<u32>, Vec<u32>) {
    let (mut next, mut last) = ([7u32, 0, 3], [None; 3]);
    let row = |r: usize| {
        let s = match r {
            0..20 | 90..108 => 0,
            20..70 => 2,
            70..90 => r % 3,
            _ => 1,
        };
        let pos = match (r, last[s]) {
            (50 | 120, _) => 0,
            (_, Some(p)) if r % 13 == 5 => p,
            _ => next[s],
        };
        (last[s], next[s]) = (Some(pos), pos + 1);
        (s as u32, pos)
    };
    (0..rows).map(row).unzip()
}

/// The fade that both kernels share, alone.
const FADE_PROBES: &str = "
float probe_fade(float g) { return idl_fade(g); }
float probe_faded(float s, float fade) { return idl_faded(s, fade); }
";

/// Every BF16 decay: its fade, and what one row rounds.
const FADE_DRIVER: &str = r#"
extern float probe_fade(float g);
extern float probe_faded(float s, float fade);
// Distance in units of the last place.
static double units(float got, double want) {
    int e;
    frexp(want, &e);
    return fabs((double)got - want) / ldexp(1.0, e - 24);
}
int main(void) {
    int bad = 0, slow = 0;
    double loss = 0.0, once = 0.0, twice = 0.0;
    for (uint b = 0x8000u; b <= 0xff80u; b++) {
        float g = idl_bf2f_h((ushort)b), fade = probe_fade(g);
        if (g < -0.6875f) {
            bad |= signbit(fade) || fade != expf(g);
            continue;
        }
        slow++;
        bad |= !signbit(fade);
        if (g < 0.0f) loss = fmax(loss, units(fade, expm1(g)));
        for (float s = 1.0f; g >= -0.0625f && s < 2.0f; s += 0x1.2345p-6f) {
            double want = s * exp(g);
            once = fmax(once, units(probe_faded(s, fade), want));
            twice = fmax(twice, units(s * expf(g), want));
        }
    }
    // A rounded factor would cost a second rounding.
    bad |= slow < 16000 || !(loss <= 1.1) || !(once <= 0.6) || !(twice > 0.9);
    fprintf(stderr, "%d slow decays: loss %.3f units, a row's fade %.3f, by a factor %.3f\n", slow, loss, once, twice);
    return bad;
}
"#;

/// Slow fades cost a state entry one rounding, not two.
pub fn fade_gate() {
    let unit = format!("{CL_SHIM}\n{FADE_KERNEL}\n{FADE_PROBES}");
    run_host_cl(
        "hh_fade",
        &[("fade", unit)],
        &format!("{HOST_RT}{FADE_DRIVER}"),
    );
}

/// The card under its driver's name, so its measured prices.
pub fn card_platform() -> Platform {
    Platform {
        name: "Intel(R) Arc(TM) Pro B70 Graphics".into(),
        ..b70_platform()
    }
}

/// Lowers `g` for the card with answers of one form.
fn card_lowered(g: &Graph, rows: usize, knobs: &str, answers: &'static dyn Load) -> Plan {
    let mut shape = Knobs::default();
    for knob in knobs.split_whitespace() {
        shape.parse(knob).expect("a knob");
    }
    let recipe = Recipe {
        pins: Pins::default().activations(BF16_FORM).outputs(answers),
        shape,
        ..Recipe::default()
    };
    let dev = Device::default()
        .on(card_platform())
        .with(&recipe)
        .with_compute(Compute::Bf16);
    lower(g, 0, &[(Rows, rows as u64)], &dev).expect("a plan")
}

/// A card plan of `rows` under one arm's knobs.
pub fn card_plan(rows: usize, knobs: &str) -> Plan {
    card_lowered(&hh_card_graph(true, true), rows, knobs, BF16_FORM)
}

/// The same plan with the answers before their rounding.
pub fn card_plan_f32(rows: usize, knobs: &str) -> Plan {
    let mut g = hh_card_graph(true, true);
    let out = g.entries[0].outputs[0].node;
    g.nodes[out.0 as usize].ty.dtype = DType::F32;
    card_lowered(&g, rows, knobs, F32_FORM)
}

/// The same with several recurrences in a row.
pub fn card_layers(rows: usize, knobs: &str, layers: u32) -> Plan {
    card_slots(4, rows, knobs, layers)
}

/// The same with `seqs` slots.
pub fn card_slots(seqs: u64, rows: usize, knobs: &str, layers: u32) -> Plan {
    let mut g = hh_slots_graph(seqs, true, true);
    let first = g.entries[0].outputs[0].clone();
    let last = g.nodes[first.node.0 as usize].clone();
    let Op::Delta(delta) = last.op else {
        panic!("the graph's answers are a recurrence's");
    };
    for state in 1..layers {
        let op = Op::Delta(Delta {
            state: Some(state),
            ..delta
        });
        g.kept.push(g.kept[0].clone());
        let node = push_node(&mut g, op, last.args.clone(), last.ty.clone());
        let role = first.role;
        g.entries[0].outputs.push(Output { role, node });
    }
    card_lowered(&g, rows, knobs, BF16_FORM)
}

/// Splits a text's flags of BF16 inputs and answers off.
fn flags_of(text: &str) -> (u8, [&str; 2]) {
    const HEAD: &str = "#define HHR_IO ";
    let (before, rest) = text.split_once(HEAD).expect("its flags");
    let (flags, after) = rest.split_once("u\n").expect("a number");
    (flags.parse().expect("eight bits"), [before, after])
}

/// The walk `name` of a plan, with its answers' form.
fn walk_text(plan: &Plan, name: &str) -> (String, &'static str) {
    let step = plan.steps.iter().find(|s| s.kernel.name() == name);
    let step = step.expect("its kernel");
    let out = plan.outputs[0].slot;
    assert!(
        step.write == out || step.also.contains(&out),
        "{name} answers"
    );
    let Source::Fixed { text, .. } = step.kernel.source() else {
        panic!("{name} has a fixed text");
    };
    (text[Backend::Intel].into(), out.form.name())
}

/// Both plans hold one walk: only the answers' form differs.
pub fn answers_gate(rows: usize, knobs: &str, name: &str) {
    // The flag of BF16 answers.
    const HALF: u8 = 1 << 5;
    let (served, half) = walk_text(&card_plan(rows, knobs), name);
    let (full, whole) = walk_text(&card_plan_f32(rows, knobs), name);
    assert_eq!([half, whole], ["bf16", "f32"], "{knobs}, {rows} rows");
    let [(served, text), (full, same)] = [flags_of(&served), flags_of(&full)];
    assert_eq!((served, full & HALF), (full | HALF, 0), "{name}: flags");
    assert!(text == same, "{name}: one text, {rows} rows");
}
