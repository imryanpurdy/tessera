//! Lowering, compile and bit tests for the wide gates.

use std::fmt::Write as _;

use super::gdp_gates::{build_flags, emit_fbuf, gate_spec, gdp_drv_hdr, gdp_plan_on, gdp_units};
use super::hh_four::card_platform;
use super::{CL_SHIM, GdpGateSpec, check_ze_limits, gen_vec, run_host_cl};
use crate::gdp_gates::{ENTRY_BF16, ENTRY_F32, WIDE_ROWS, WIDE_THREADS, WideText};

/// Row counts whose bits must equal the small kernel's.
const ROWS: [usize; 9] = [1, 2, 5, 15, 16, 17, 64, 65, 100];

/// Every row count from 65 takes the wide text.
pub fn wide_lower_gate() {
    let card = card_platform();
    let cases = [
        (1u64, false),
        (64, false),
        (65, true),
        (512, true),
        (2048, true),
        (4096, true),
    ];
    for bf16 in [true, false] {
        for (rows, wide) in cases {
            let plan = gdp_plan_on(&card, rows, bf16, None);
            let step = plan.steps.iter().find(|s| s.rule == "intel_gdp_decay_beta");
            let step = step.unwrap_or_else(|| {
                let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                panic!("bf16 {bf16}: {rows} rows took {names:?}")
            });
            assert_eq!(step.kernel.entry().contains("_wide_"), wide, "rows={rows}");
            let args = if wide { 9 } else { 13 };
            assert_eq!(step.launches()[0].args.len(), args, "rows={rows}");
        }
    }
}

/// Specs and intermediate rounding, as the parity cases use.
fn cases() -> [(GdpGateSpec, u32); 3] {
    let rows = ROWS[ROWS.len() - 1];
    [
        (gate_spec([rows, 3072, 6, 18], None, true, false), 0),
        (
            gate_spec([rows, 1024, 6, 18], Some(-20.0), true, true),
            0x3be0,
        ),
        (gate_spec([rows, 2048, 4, 9], Some(-20.0), false, false), 0),
    ]
}

fn text_of(sp: &GdpGateSpec, extra: u32) -> WideText {
    WideText {
        k: sp.k,
        n_decay: sp.n_decay,
        n_beta: sp.n_beta,
        flags: build_flags(*sp, extra),
        lower: sp.decay_lower.unwrap_or(0.0).to_bits(),
    }
}

/// Compiles each tested text for the B70 without spills.
pub fn wide_ocloc_gate() {
    for (i, (sp, extra)) in cases().iter().enumerate() {
        check_ze_limits(text_of(sp, *extra).source(), &format!("gdp_wide{i}"));
    }
}

/// One case: all row counts, then a changed input.
fn emit_case(drv: &mut String, i: usize, sp: &GdpGateSpec, extra: u32) {
    let (p, text) = (format!("w{i}"), text_of(sp, extra));
    let (k, nd, nb) = (sp.k, sp.n_decay, sp.n_beta);
    let seed = 1200 + 10 * i as u64;
    emit_fbuf(
        drv,
        &format!("{p}_x"),
        &gen_vec(sp.rows * k, 0.08, seed),
        sp.x_bf16,
    );
    emit_fbuf(
        drv,
        &format!("{p}_wd"),
        &gen_vec(nd * k, 0.12, seed + 1),
        true,
    );
    emit_fbuf(
        drv,
        &format!("{p}_wb"),
        &gen_vec(nb * k, 0.12, seed + 2),
        true,
    );
    emit_fbuf(
        drv,
        &format!("{p}_db"),
        &gen_vec(nd, 1.5, seed + 3),
        sp.bias_bf16,
    );
    emit_fbuf(
        drv,
        &format!("{p}_al"),
        &gen_vec(nd, 0.4, seed + 4),
        sp.a_bf16,
    );
    let small = if sp.x_bf16 { ENTRY_BF16 } else { ENTRY_F32 };
    let out = |bf16: bool| if bf16 { 2 } else { 4 };
    let list = ROWS.map(|m| format!("{m}u")).join(", ");
    let (cpt, _) = text.cols();
    let _ = writeln!(
        drv,
        "extern void {p}_wide(const void*,const void*,const void*,uint,uint,
    const void*,const void*,void*,void*);
static uchar {p}_xv[sizeof({p}_x)];
static void {p}_small_fn(void) {{
    {small}((const void*){p}_xv, {p}_wd, {p}_db, {p}_al, {p}_wb, g_yd, g_yb,
        g_m, {nd}u, {nb}u, {k}u, g_lb, {flags}u);
}}
static void {p}_wide_fn(void) {{
    {p}_wide({p}_xv, {p}_wd, {p}_wb, g_m, 0u, {p}_db, {p}_al, g_yd, g_yb);
}}
static int run_{p}(void) {{
    const uint ms[{n}] = {{{list}}};
    const size_t db = {db}ULL, bb = {bb}ULL;
    uint lb = {lower}u; memcpy(&g_lb, &lb, 4);
    for (int t = 0; t <= {n}; t++) {{
        uint m = ms[t < {n} ? t : {n} - 1];
        uchar *sd = filled(m * db + 64), *sb = filled(m * bb + 64);
        uchar *wd = filled(m * db + 64), *wb = filled(m * bb + 64);
        g_m = m; memcpy({p}_xv, {p}_x, sizeof({p}_x));
        g_yd = sd; g_yb = sb; run_grid({cols}u, (m + 3u) / 4u, 128, {p}_small_fn);
        if (t == {n}) {p}_xv[{high}] ^= 0x40u;
        g_yd = wd; g_yb = wb;
        run_grid({across}u, (m + {WIDE_ROWS}u - 1u) / {WIDE_ROWS}u, {WIDE_THREADS}, {p}_wide_fn);
        int same = memcmp(sd, wd, m * db + 64) == 0 && memcmp(sb, wb, m * bb + 64) == 0;
        free(sd); free(sb); free(wd); free(wb);
        if (same != (t < {n})) {{
            fprintf(stderr, \"{p} m=%u t=%d: same %d\\n\", m, t, same);
            return 1;
        }}
    }}
    return 0;
}}",
        flags = text.flags,
        lower = text.lower,
        n = ROWS.len(),
        db = nd * out(sp.decay_bf16),
        bb = nb * out(sp.beta_bf16),
        cols = nd + nb,
        high = if sp.x_bf16 { 1 } else { 3 },
        across = (nd + nb).div_ceil(cpt),
    );
}

/// The wide text's bits equal the small one's.
pub fn wide_bits_gate() {
    let mut drv = format!("#define IDL_CARD_SUM 1\n{}", gdp_drv_hdr());
    drv.push_str(
        "static uint g_m; static float g_lb; static void *g_yd, *g_yb;
static uchar *filled(size_t n) { uchar *p = (uchar *)malloc(n); memset(p, 0xa5, n); return p; }
",
    );
    let mut units = gdp_units();
    let stems = ["wide0", "wide1", "wide2"];
    for (i, (sp, extra)) in cases().iter().enumerate() {
        emit_case(&mut drv, i, sp, *extra);
        let text = text_of(sp, *extra);
        let name = format!("#define {} w{i}_wide\n", text.entry());
        units.push((stems[i], format!("{CL_SHIM}\n{name}{}", text.source())));
    }
    drv.push_str("int main(void) { return run_w0() || run_w1() || run_w2(); }\n");
    run_host_cl("gdp_wide_bits", &units, &drv);
}
