//! Bit tests: rows sharing a launch against one row each.

use std::fmt::Write as _;

use tessera_lower::Keeping;

use super::conv_tri::{self, emit_fbuf};
use super::hh_decode::{Units, add_text, base_spec, driver_globals, key_from_spec, run_units};
use super::{DeltaRefSpec, gen_vec, run_host_cl};
use crate::conv_tri::conv_tri_flags;

const SEQS: usize = 4;
const ROWS: usize = 16;

/// Flags of a plain step, a check, and its commit.
const FORMS: [Keeping; 3] = [Keeping::Stores, Keeping::Peeks, Keeping::Commits];

fn c_table(name: &str, rows: &[Vec<u32>]) -> String {
    let row = |v: &Vec<u32>| {
        let cells: Vec<_> = v.iter().map(|x| format!("{x}u")).collect();
        format!("{{{}}}", cells.join(", "))
    };
    let lines: Vec<_> = rows.iter().map(row).collect();
    format!(
        "static const uint {name}[{}][{ROWS}] = {{\n{}\n}};\n",
        rows.len(),
        lines.join(",\n")
    )
}

/// One stream, four streams, and mixed streams with a start.
fn emit_rounds(drv: &mut String) {
    let n = ROWS as u32;
    let mut next = [9u32, 0, 0, 4];
    let mixed = [1usize, 0, 1, 1, 0, 3, 3, 1, 0, 3, 1, 0, 3, 1, 0, 3];
    let places = mixed.map(|s| {
        next[s] += 1;
        next[s] - 1
    });
    let slots = [
        vec![2; ROWS],
        (0..n).map(|r| r / 4).collect(),
        mixed.map(|s| s as u32).to_vec(),
    ];
    let positions = [
        (7..7 + n).collect(),
        (0..n).map(|r| 5 * (r / 4) + 3 + r % 4).collect(),
        places.to_vec(),
    ];
    drv.push_str(&c_table("rd_sl", &slots));
    drv.push_str(&c_table("rd_po", &positions));
}

/// Compares shared launches with single rows, then drops a row.
const ONE_SLOT: &str = r#"
typedef void (*launch_fn)(uint first, uint rows, const uint *sl, const uint *po, uint form, uchar *out, uchar *st);
static int one_slot(const char *tag, launch_fn go, const uchar *s0, size_t sb, size_t ob) {
    int bad = 0;
    uchar *ref = malloc(16u * ob), *out = malloc(16u * ob);
    uchar *st = malloc(sb), *after = malloc(17u * sb);
    for (uint c = 0u; c < 3u; c++) {
        const uint *sl = rd_sl[c], *po = rd_po[c];
        memcpy(st, s0, sb);
        memcpy(after, s0, sb);
        for (uint r = 0u; r < 16u; r++) {
            go(r, 1u, sl + r, po + r, 0u, ref + r * ob, st);
            memcpy(after + (r + 1u) * sb, st, sb);
        }
        for (uint m = 2u; m <= 16u; m = m < 4u ? m + 1u : 2u * m) {
            memcpy(st, s0, sb);
            memset(out, 0, 16u * ob);
            go(0u, m, sl, po, 0u, out, st);
            if (memcmp(out, ref, m * ob) || memcmp(st, after + m * sb, sb)) bad |= 1;
            memcpy(st, s0, sb);
            memset(out, 0, 16u * ob);
            go(0u, m, sl, po, 1u, out, st);
            if (memcmp(out, ref, m * ob) || memcmp(st, s0, sb)) bad |= 2;
            for (uint k = 0u; k <= m; k += m > 4u ? 3u : 1u) {
                uint kept[16];
                for (uint r = 0u; r < m; r++) kept[r] = r < k ? sl[r] : 0xffffffffu;
                memcpy(st, s0, sb);
                go(0u, m, kept, po, 2u, out, st);
                if (memcmp(st, after + k * sb, sb)) bad |= 4;
            }
        }
        uint n = 1u;
        while (sl[n] != sl[0]) n++;
        memcpy(st, s0, sb);
        go(n, 1u, sl + n, po + n, 0u, out, st);
        if (!memcmp(out, ref + n * ob, ob)) bad |= 8;
        if (bad) fprintf(stderr, "%s round %u: stores %d, check %d, commit %d, blind %d\n", tag, c, bad & 1, bad & 2, bad & 4, bad & 8);
    }
    free(ref); free(out); free(st); free(after);
    return bad;
}
"#;

/// The driver's end, which runs `names`.
fn close(drv: &mut String, names: &[String]) {
    drv.push_str("int main(void) {\n    int bad = 0;\n");
    for name in names {
        let _ = writeln!(drv, "    bad |= {name}();");
    }
    drv.push_str("    return bad != 0;\n}\n");
}

fn emit_hh(drv: &mut String, units: &mut Units, id: usize, sp: &DeltaRefSpec, seed: u64) -> String {
    let bf = |bit: u8| (sp.io_flags >> bit) & 1 != 0;
    let gates = |mid: f32, half: f32, n: usize, seed| -> Vec<f32> {
        gen_vec(n, half, seed).iter().map(|x| mid + x).collect()
    };
    let (dk, dv, hh) = (sp.key_width, sp.width, sp.householder);
    let (q, k) = (sp.kv_heads * dk, sp.kv_heads * hh * dk);
    let (v, d, r) = (sp.heads * hh * dv, sp.heads, sp.heads * hh);
    let state = SEQS * sp.heads * dk * dv;
    let bufs = [
        ("q", gen_vec(ROWS * q, 0.8, seed), bf(0)),
        ("k", gen_vec(ROWS * k, 0.35, seed + 1), bf(1)),
        ("v", gen_vec(ROWS * v, 0.7, seed + 2), bf(2)),
        ("d", gates(-0.235, 0.2, ROWS * d, seed + 3), bf(3)),
        ("r", gates(0.265, 0.18, ROWS * r, seed + 4), bf(4)),
        ("st", gen_vec(state, 0.5, seed + 5), false),
    ];
    let p = format!("hh{id}");
    for (name, vals, half) in &bufs {
        emit_fbuf(drv, &format!("{p}_{name}"), vals, *half);
    }
    let size = |bit: u8, n: usize| n * if bf(bit) { 2 } else { 4 };
    // One row, one batch, several batches.
    for (form, keeping) in FORMS.into_iter().enumerate() {
        for tier in 0..3 {
            let sp = DeltaRefSpec {
                keep_write: keeping != Keeping::Peeks,
                ..*sp
            };
            let commit = keeping == Keeping::Commits;
            let key = key_from_spec(sp, tier.max(u8::from(commit)), commit, [bf(0); 4]);
            add_text(drv, units, key, &format!("{p}_{form}{tier}"));
        }
    }
    let row = |form| {
        [0, 1, 2]
            .map(|tier| format!("th_{p}_{form}{tier}"))
            .join(", ")
    };
    let _ = writeln!(
        drv,
        "static void {p}_go(uint first, uint rows, const uint *sl, const uint *po, uint form, uchar *out, uchar *st) {{
    static void (*const text[3][3])(void) = {{{{{f0}}}, {{{f1}}}, {{{f2}}}}};
    g_q = (const uchar *){p}_q + (size_t)first * {q}u; g_k = (const uchar *){p}_k + (size_t)first * {k}u;
    g_v = (const uchar *){p}_v + (size_t)first * {v}u; g_d = (const uchar *){p}_d + (size_t)first * {d}u;
    g_r = (const uchar *){p}_r + (size_t)first * {r}u;
    g_sl = sl; g_po = po; g_st = (float *)st; g_out = out; g_rows = rows;
    run_grid({groups}u, 1u, 64, text[form][rows == 1u ? 0 : rows <= 4u ? 1 : 2]);
}}
static int {p}_run(void) {{ return one_slot(\"{p}\", {p}_go, (const uchar *){p}_st, {sb}ULL, {ob}ULL); }}",
        f0 = row(0),
        f1 = row(1),
        f2 = row(2),
        q = size(0, q),
        k = size(1, k),
        v = size(2, v),
        d = size(3, d),
        r = size(4, r),
        groups = SEQS * sp.heads * dv.div_ceil(16),
        sb = 4 * state,
        ob = size(5, sp.heads * dv),
    );
    format!("{p}_run")
}

/// Checks the recurrence in Nano's form, and in F32.
pub fn hh_one_slot() {
    let (mut drv, mut units) = (driver_globals(), Units::new());
    emit_rounds(&mut drv);
    drv.push_str(ONE_SLOT);
    let nano = DeltaRefSpec {
        seqs: SEQS,
        kv_heads: 6,
        ..base_spec(128, 64, 3, 0x27, true)
    };
    let wide = DeltaRefSpec {
        seqs: SEQS,
        heads: 4,
        kv_heads: 2,
        ..base_spec(64, 40, 4, 0, false)
    };
    let names = [
        emit_hh(&mut drv, &mut units, 0, &nano, 41),
        emit_hh(&mut drv, &mut units, 1, &wide, 67),
    ];
    close(&mut drv, &names);
    run_units("hh_one_slot", &units, &drv);
}

fn emit_conv(drv: &mut String, id: usize, io: u16, seed: u64) -> String {
    let (p, w) = (format!("ct{id}"), [64usize, 132, 84]);
    let bf = |pos: usize| (io >> pos) & 1 != 0;
    let size = |pos: usize, n: usize| n * if bf(pos) { 2 } else { 4 };
    let mut state = Vec::new();
    for (i, &n) in w.iter().enumerate() {
        let at = seed + 3 * i as u64;
        emit_fbuf(
            drv,
            &format!("{p}_x{i}"),
            &gen_vec(ROWS * n, 1.2, at),
            bf(i),
        );
        emit_fbuf(
            drv,
            &format!("{p}_w{i}"),
            &gen_vec(4 * n, 0.6, at + 1),
            bf(3 + i),
        );
        state.extend(gen_vec(SEQS * 3 * n, 1.0, at + 2));
    }
    emit_fbuf(drv, &format!("{p}_st"), &state, false);
    let flags = FORMS.map(|f| conv_tri_flags(io, f));
    let (xb, ob) = (
        [0, 1, 2].map(|i| size(i, w[i])),
        [0, 1, 2].map(|i| size(6 + i, w[i])),
    );
    let _ = writeln!(
        drv,
        "static void {p}_go(uint first, uint rows, const uint *sl, const uint *po, uint form, uchar *out, uchar *st) {{
    static const uint flags[3] = {{{f0}u, {f1}u, {f2}u}}, wn[3] = {{{w0}u, {w1}u, {w2}u}};
    static const size_t xb[3] = {{{x0}u, {x1}u, {x2}u}}, ob[3] = {{{o0}u, {o1}u, {o2}u}};
    const void *x[3] = {{{p}_x0, {p}_x1, {p}_x2}}, *w[3] = {{{p}_w0, {p}_w1, {p}_w2}};
    const float *s[3]; float *k[3]; void *o[3]; size_t at = 0;
    for (int a = 0; a < 3; a++) {{
        x[a] = (const uchar *)x[a] + first * xb[a]; s[a] = k[a] = (float *)st + at;
        at += {SEQS}u * 3u * wn[a]; o[a] = calloc(16u, ob[a]);
    }}
    launch_ct(x, w, sl, po, s, o, k, {SEQS}u, wn, rows, flags[form]);
    at = 0;
    for (int a = 0; a < 3; a++) {{
        if (form != 2u) for (uint r = 0u; r < rows; r++) memcpy(out + r * (ob[0] + ob[1] + ob[2]) + at, (uchar *)o[a] + r * ob[a], ob[a]);
        at += ob[a]; free(o[a]);
    }}
}}
static int {p}_run(void) {{ return one_slot(\"{p}\", {p}_go, (const uchar *){p}_st, {sb}ULL, {row}ULL); }}",
        f0 = flags[0],
        f1 = flags[1],
        f2 = flags[2],
        w0 = w[0],
        w1 = w[1],
        w2 = w[2],
        x0 = xb[0],
        x1 = xb[1],
        x2 = xb[2],
        o0 = ob[0],
        o1 = ob[1],
        o2 = ob[2],
        sb = 4 * state.len(),
        row = ob.iter().sum::<usize>(),
    );
    format!("{p}_run")
}

/// Checks the three joined convolutions in F32, BF16, and mixed.
pub fn conv_one_slot() {
    let mut drv = conv_tri::driver_header();
    emit_rounds(&mut drv);
    drv.push_str(ONE_SLOT);
    let forms = [(0u16, 5u64), (0x0fff, 23), (0x01c7, 59)];
    let names: Vec<_> = (0..)
        .zip(forms)
        .map(|(id, (io, seed))| emit_conv(&mut drv, id, io, seed))
        .collect();
    close(&mut drv, &names);
    run_host_cl("conv_one_slot", &conv_tri::cl_units(), &drv);
}
