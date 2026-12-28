//! The kernel text as a host program, against exact products.

use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

use tessera_intel_linear::testutil::FIBER_SHIM;
use tessera_lower::Shape;
use tessera_lower::form::named;
use tessera_testkit::Scratch;

use crate::tile::{Entry, Mat, Tile};

/// Block messages, byte shuffles and DPAS, one lane each.
const EXTRA: &str = r#"
#include <math.h>
#include <sys/mman.h>
#undef __attribute__
#define OV __attribute__((overloadable))
typedef signed char schar;
typedef uchar uchar2 __attribute__((ext_vector_type(2)));
typedef uchar uchar4 __attribute__((ext_vector_type(4)));
typedef uchar uchar16 __attribute__((ext_vector_type(16)));
typedef int int2 __attribute__((ext_vector_type(2)));
typedef int int8 __attribute__((ext_vector_type(8)));
typedef short short8 __attribute__((ext_vector_type(8)));
typedef float float16 __attribute__((ext_vector_type(16)));
#define exp expf
#define tanh tanhf
#define erf erff
#define fmax fmaxf
#define vload8 vload8_u
#define vload16 vload16_f
#define convert_float(x) ((float)(x))
#define as_char(x) ((schar)(x))
#define as_short(x) ((short)(x))
static inline int as_int(ushort2 v) { int u; memcpy(&u, &v, 4); return u; }
static inline int8 as_int8(uint8 v) { int8 r; memcpy(&r, &v, sizeof r); return r; }
static const uchar *g_lo[8], *g_hi[8];
static uint g_mats;
static void aligned(const void *p, size_t to) {
    if ((uintptr_t)p % to) { fprintf(stderr, "misaligned block\n"); exit(7); }
}
static inline uint8 vload8_u(size_t o, const uint *p) {
    uint8 r; for (int i = 0; i < 8; i++) r[i] = p[o * 8 + i]; return r;
}
static inline float16 vload16_f(size_t o, const float *p) {
    float16 r; for (int i = 0; i < 16; i++) r[i] = p[o * 16 + i]; return r;
}
static inline ushort intel_convert_bfloat16_as_ushort(float x) {
    uint b = as_uint(x);
    return (ushort)((b + 0x7fffu + ((b >> 16u) & 1u)) >> 16u);
}
static inline ushort2 intel_convert_bfloat162_as_ushort2(float2 x) {
    return (ushort2){intel_convert_bfloat16_as_ushort(x.x), intel_convert_bfloat16_as_ushort(x.y)};
}
#define LANE (g_cur & 15u)
#define get_num_groups(d) ACROSS
/* Lanes past the end read `next` of the lanes they wrap to. */
static inline uint shuffle_down(uint cur, uint next, uint delta) {
    static uint both[MAX_SG][32]; uint sg = g_cur >> 4u;
    both[sg][LANE] = cur; both[sg][16u + LANE] = next; sg_sync();
    uint got = both[sg][LANE + delta]; sg_sync();
    return got;
}
#define intel_sub_group_shuffle_down shuffle_down
static inline uchar2 intel_sub_group_block_read_uc2(const uchar *p) {
    aligned(p, 4u); return (uchar2){p[LANE], p[16u + LANE]};
}
static inline uchar4 intel_sub_group_block_read_uc4(const uchar *p) {
    aligned(p, 4u);
    return (uchar4){p[LANE], p[16u + LANE], p[32u + LANE], p[48u + LANE]};
}
static inline ushort4 intel_sub_group_block_read_us4(const ushort *p) {
    aligned(p, 4u);
    return (ushort4){p[LANE], p[16u + LANE], p[32u + LANE], p[48u + LANE]};
}
/* The device reads 256 bytes from any word on. */
static inline uchar16 intel_sub_group_block_read_uc16(const uchar *p) {
    uchar16 r; aligned(p, 4u);
    for (uint i = 0u; i < 16u; i++) r[i] = p[i * 16u + LANE];
    return r;
}
#define EMULATED 1
static inline uint intel_sub_group_block_read(const uint *p) { aligned(p, 16u); return p[LANE]; }
static inline void intel_sub_group_block_write(uint *p, uint v) { aligned(p, 16u); p[LANE] = v; }
static inline void vstore4_u(uint4 v, size_t o, uint *p) {
    aligned(p, 4u); for (int i = 0; i < 4; i++) p[o * 4 + i] = v[i];
}
static inline void vstore8_f(float8 v, size_t o, float *p) {
    for (int i = 0; i < 8; i++) p[o * 8 + i] = v[i];
}
#undef vstore4
#define vstore4(v, o, p) \
    _Generic((p), ushort *: vstore4_us, float *: vstore4_f, uint *: vstore4_u)((v), (o), (p))
#define vstore8 vstore8_f
static short g_a[MAX_SG][16][8];
/* Rounds after every product, so any change of order shows. */
static float dpas_row(uint sg, uint r, const int *b, float acc) {
    for (uint p = 0u; p < 8u; p++) {
        uint pair = (uint)b[p];
        acc += as_float((uint)(ushort)g_a[sg][2u * p][r] << 16u) * as_float(pair << 16u);
        acc += as_float((uint)(ushort)g_a[sg][2u * p + 1u][r] << 16u) * as_float(pair & 0xFFFF0000u);
    }
    return acc;
}
#define DPAS(REPS, SHORTS, FLOATS) \
static FLOATS OV intel_sub_group_bf16_bf16_matrix_mad_k16(SHORTS a, int8 b, FLOATS c) { \
    uint sg = g_cur >> 4u; int pairs[8]; \
    for (uint p = 0u; p < 8u; p++) pairs[p] = b[p]; \
    for (uint r = 0u; r < REPS; r++) g_a[sg][LANE][r] = a[r]; \
    sg_sync(); \
    for (uint r = 0u; r < REPS; r++) c[r] = dpas_row(sg, r, pairs, c[r]); \
    sg_sync(); \
    return c; \
}
DPAS(8u, short8, float8)
DPAS(4u, short4, float4)
#define __attribute__(x)
"#;

/// The group loop, guarded buffers and element types.
const DRIVER: &str = r#"
static void lane_main(void);
static void run_group(uint gid) {
    const uint lanes = GROUP_THREADS * 16u;
    g_wg_gid = gid % ACROSS;
    g_wg_pair = gid / ACROSS;
    for (uint t = 0u; t < lanes; t++) { fiber_make(t, lane_main); g_st[t] = ST_RUN; }
    for (;;) {
        uint done = 0u, freed = 0u;
        for (uint t = 0u; t < lanes; t++) if (g_st[t] == ST_RUN) fiber_enter(t);
        for (uint s = 0u; s < GROUP_THREADS; s++) {
            uint same = 0u;
            for (uint l = 0u; l < 16u; l++) same += g_st[s * 16u + l] == ST_SG;
            if (same == 0u) continue;
            if (same != 16u) { fprintf(stderr, "lanes diverge\n"); exit(5); }
            for (uint l = 0u; l < 16u; l++) g_st[s * 16u + l] = ST_RUN;
            freed = 1u;
        }
        if (freed) continue;
        for (uint t = 0u; t < lanes; t++) done += g_st[t] == ST_DONE;
        if (done == lanes) return;
        if (done != 0u) { fprintf(stderr, "a barrier lost lanes\n"); exit(6); }
        for (uint t = 0u; t < lanes; t++) g_st[t] = ST_RUN;
    }
}
/* Unreadable pages follow the last byte, or precede the first. */
static uchar *guarded(size_t bytes, int front) {
    size_t page = 4096u, body = (bytes + page - 1u) / page * page;
    uchar *p = mmap(0, body + 2u * page, PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED || mprotect(p, page, PROT_NONE) || mprotect(p + page + body, page, PROT_NONE))
        exit(3);
    return front ? p + page : p + page + (body - bytes);
}
#ifdef X_BF16
#define X_ELEM ushort
#define X_OF(v) f2bf(v)
#define X_BITS(e) (e)
#else
#define X_ELEM float
#define X_OF(v) (v)
#define X_BITS(e) f2bf(e)
#endif
#ifdef Y_BF16
#define Y_ELEM ushort
#define Y_VAL(e) bf2f(e)
#define Y_OF(v) f2bf(v)
#define Y_ROUND 0x1p-8
#else
#define Y_ELEM float
#define Y_VAL(e) (e)
#define Y_OF(v) (v)
#define Y_ROUND 0x1p-24
#endif
static void given(const char *path, void *to, size_t bytes) {
    FILE *f = fopen(path, "rb");
    if (!f || fread(to, 1, bytes, f) != bytes) { fprintf(stderr, "short input %s\n", path); exit(9); }
    fclose(f);
}
static const uint g_rows[] = {16u, 1u, 3u, 8u, 2u, 4u, 5u, 7u, 13u, 15u};
"#;

/// One matrix against its exact product.
const SINGLE: &str = r#"
static A_PTR a_x; static const uchar *a_w; static OC_PTR a_other; static const uchar *a_bias;
static O_PTR a_out; static uint a_m;
static void lane_main(void) {
    XROWS_ENTRY(a_x, a_w, a_other, a_bias, a_out, a_m, N, K, MODE HOST_CAP);
    g_st[g_cur] = ST_DONE; fiber_yield();
}
static uint g_rng = 0x14A7BEEFu;
static uint next_u32(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 17; g_rng ^= g_rng << 5; return g_rng;
}
static float wide(uint low, uint span) {
    return as_float((next_u32() & 0x807FFFFFu) | ((low + next_u32() % span) << 23u));
}
/* Exact E4M3, half and nibble weights in double. */
static double weight_at(const uchar *row, uint c) {
#if KIND_A <= MXFP8_ODD
    const uchar *blk = row + (size_t)(c >> 5) * 33u;
    uchar v = blk[1u + (c & 31u)];
    uint e = (v >> 3) & 15u, f = v & 7u;
    double mag = e ? ldexp(8.0 + f, (int)e - 10) : ldexp(f, -9);
    return (v & 0x80u ? -mag : mag) * (blk[0] ? ldexp(1.0, (int)blk[0] - 127) : 0.0);
#elif KIND_A == INT4
    const uchar *blk = row + (size_t)(c >> 5) * 18u;
    ushort s; memcpy(&s, blk, 2);
    uint q = (blk[2u + ((c & 31u) >> 1)] >> ((c & 1u) * 4u)) & 15u;
    return ((int)q - 8) * (double)(float)as_half(s);
#else
    ushort b; memcpy(&b, row + 2u * c, 2);
    return bf2f(b);
#endif
}
static void fill_row(uchar *row) {
#if KIND_A <= MXFP8_ODD
    for (uint j = 0u; j < K / 32u; j++) {
        /* Random codes, every subnormal and both extremes. */
        row[33u * j] = SCALE_AT(j);
        for (uint i = 0u; i < 32u; i++) {
            uint r = next_u32() >> 8; uchar v = (uchar)r;
            if ((r >> 8) % 9u == 0u) v &= 0x87u;
            if ((r >> 8) % 9u == 1u) v = (v & 0x80u) | 0x7Eu;
            if ((v & 0x7Fu) == 0x7Fu) v ^= 1u;
            row[33u * j + 1u + i] = v;
        }
    }
#elif KIND_A == INT4
    for (uint j = 0u; j < K / 32u; j++) {
        half s = (half)wide(110u, 12u); memcpy(row + 18u * j, &s, 2);
        for (uint i = 0u; i < 16u; i++) row[18u * j + 2u + i] = (uchar)(next_u32() >> 9);
    }
#else
    for (uint c = 0u; c < K; c++) { ushort b = f2bf(wide(110u, 14u)); memcpy(row + 2u * c, &b, 2); }
#endif
}
static bool tested(uint gid, uint groups) { return groups <= 12u || gid < 3u || gid + 3u >= groups; }
/* Arguments: weights, `x` and `other` to read, cells to write. */
int main(int argc, char **argv) {
    const size_t stride = (size_t)(K / 64u) * STEP_BYTES(KIND_A);
    const uint groups = (N + TILE - 1u) / TILE;
    /* The last weight byte ends where unreadable memory starts. */
    const size_t bytes = stride * N;
    aligned((const void *)bytes, 4u);
    uchar *w = guarded(bytes, FRONT);
    g_lo[0] = w; g_hi[0] = w + bytes; g_mats = 1u; a_w = w;
    for (uint r = 0u; r < N; r++) if (tested(r / TILE, groups)) fill_row(w + r * stride);
    X_ELEM *x = (X_ELEM *)guarded((size_t)16u * K * sizeof(X_ELEM), FRONT);
    for (size_t i = 0; i < (size_t)16u * K; i++) x[i] = X_OF(wide(112u, 18u));
    if (argc > 4) {
        given(argv[1], w, stride * N);
        given(argv[2], x, (size_t)16u * K * sizeof(X_ELEM));
    }
    FILE *cells = argc > 4 ? fopen(argv[4], "wb") : NULL;
    a_x = x;
    Y_ELEM *other = (Y_ELEM *)guarded((size_t)16u * N * sizeof(Y_ELEM), 0);
    float *bias = (float *)guarded((size_t)N * 4u, 0);
    for (size_t i = 0; i < (size_t)16u * N; i++) other[i] = Y_OF(wide(120u, 6u));
    if (argc > 4 && argv[3][0]) given(argv[3], other, (size_t)16u * N * sizeof(Y_ELEM));
    for (uint c = 0u; c < N; c++) bias[c] = wide(120u, 6u);
    const uint code = MODE & EPI_CODE_MASK;
    /* A bias sits in slot two, beside `other` in slot three. */
    a_other = code == EPI_BIAS ? (OC_PTR)bias : other; a_bias = (const uchar *)bias;
    Y_ELEM *full = NULL; double worst = 0.0; size_t moved = 0u, kept = 0u;
    /* Given operands are for a comparison of 16 rows. */
    const uint sizes = cells ? 1u : sizeof g_rows / sizeof *g_rows;
    for (uint v = 0u; v < sizes; v++) {
        a_m = g_rows[v];
        /* One row ends where unreadable memory starts. */
        Y_ELEM *out = (Y_ELEM *)guarded((size_t)a_m * N * sizeof(Y_ELEM), 0);
        a_out = out;
        for (size_t i = 0; i < (size_t)a_m * N; i++) if (tested(i % N / TILE, groups)) out[i] = Y_OF(-7.5f);
        for (uint g = 0u; g < groups; g++) if (tested(g, groups)) run_group(g);
        if (!full) full = out;
        for (uint r = 0u; r < a_m; r++) for (uint c = 0u; c < N; c++) {
            if (!tested(c / TILE, groups)) continue;
            size_t i = (size_t)r * N + c;
            moved += memcmp(&out[i], &full[i], sizeof(Y_ELEM)) != 0; kept++;
        }
    }
    for (uint c = 0u; c < N; c++) {
        if (!tested(c / TILE, groups)) continue;
        for (uint r = 0u; r < 16u; r++) {
            double sum = 0.0, mass = 0.0;
            for (uint i = 0u; i < K; i++) {
                double t = weight_at(w + c * stride, i) * bf2f(X_BITS(x[(size_t)r * K + i]));
                sum += t; mass += fabs(t);
            }
            size_t i = (size_t)r * N + c;
            double add = 0.0;
            if (code == EPI_ADD || code == EPI_BIAS_ADD) add += Y_VAL(other[i]);
            if (code == EPI_BIAS || code == EPI_BIAS_ADD) add += bias[c];
            /* K products, `SPLIT` partials, a fold and an epilogue. */
            double unit = (double)(K / SPLIT + SPLIT + 4u) * 0x1p-24;
            double bound = unit * (mass + fabs(add)) + (fabs(sum + add) * Y_ROUND);
            double off = fabs(Y_VAL(full[i]) - (sum + add)) / bound;
            double cell[3] = {Y_VAL(full[i]), sum + add, bound};
            if (cells) fwrite(cell, sizeof cell, 1, cells);
            if (!(off <= worst)) worst = off;
        }
    }
    if (cells) fclose(cells);
    printf("%zu %zu %.17g\n", kept, moved, worst);
    return 0;
}
"#;

/// Several matrices, their outputs written for 16 rows.
const JOINED: &str = r#"
static X_ELEM *x[8]; static uchar *w[8]; static Y_ELEM *o[8]; static uint a_m;
static void lane_main(void) { HOST_CALL; g_st[g_cur] = ST_DONE; fiber_yield(); }
/* Arguments: every weight, every `x`, then the outputs to write. */
int main(int argc, char **argv) {
    const uint ns[] = {HOST_N}, ks[] = {HOST_K}, bytes[] = {HOST_BYTES};
    const uint mats = sizeof ns / sizeof *ns;
    for (uint i = 0u; i < mats; i++) {
        size_t held = (size_t)16u * ks[i] * sizeof(X_ELEM);
        w[i] = guarded(bytes[i], 0); g_lo[i] = w[i]; g_hi[i] = w[i] + bytes[i];
        x[i] = (X_ELEM *)guarded(held, 0);
        given(argv[1u + i], w[i], bytes[i]);
        given(argv[1u + mats + i], x[i], held);
    }
    g_mats = mats;
    FILE *cells = fopen(argv[1u + 2u * mats], "wb");
    Y_ELEM *full[8] = {0}; size_t moved = 0u, kept = 0u;
    for (uint v = 0u; v < 4u; v++) {
        a_m = g_rows[v];
        for (uint i = 0u; i < HOST_OUTS; i++) {
            o[i] = (Y_ELEM *)guarded((size_t)a_m * ns[i] * sizeof(Y_ELEM), 0);
            for (size_t c = 0; c < (size_t)a_m * ns[i]; c++) o[i][c] = Y_OF(-7.5f);
        }
        for (uint g = 0u; g < HOST_GROUPS; g++) run_group(g);
        for (uint i = 0u; i < HOST_OUTS; i++) {
            if (!full[i]) full[i] = o[i];
            for (size_t c = 0; c < (size_t)a_m * ns[i]; c++, kept++)
                moved += memcmp(&o[i][c], &full[i][c], sizeof(Y_ELEM)) != 0;
        }
    }
    for (uint i = 0u; i < HOST_OUTS; i++) for (size_t c = 0; c < (size_t)16u * ns[i]; c++) {
        double v = Y_VAL(full[i][c]); fwrite(&v, sizeof v, 1, cells);
    }
    fclose(cells);
    printf("%zu %zu 0\n", kept, moved);
    return 0;
}
"#;

/// Several matrices over `HOST_ROWS`, each guarded to the byte.
const WIDE_JOINED: &str = r#"
static X_ELEM *x[8]; static uchar *w[8]; static Y_ELEM *o[8]; static uint a_m;
static void lane_main(void) { HOST_CALL; g_st[g_cur] = ST_DONE; fiber_yield(); }
int main(int argc, char **argv) {
    const uint ns[] = {HOST_N}, ks[] = {HOST_K}, bytes[] = {HOST_BYTES};
    const uint rows[] = {HOST_ROWS};
    const uint mats = sizeof ns / sizeof *ns;
    const uint n_rows = sizeof rows / sizeof *rows;
    X_ELEM *x_all[8];
    for (uint i = 0u; i < mats; i++) {
        size_t held = (size_t)HOST_MAX_M * ks[i] * sizeof(X_ELEM);
        w[i] = guarded(bytes[i], 0); g_lo[i] = w[i]; g_hi[i] = w[i] + bytes[i];
        x_all[i] = (X_ELEM *)guarded(held, 0);
        given(argv[1u + i], w[i], bytes[i]);
        given(argv[1u + mats + i], x_all[i], held);
    }
    g_mats = mats;
    FILE *cells = fopen(argv[1u + 2u * mats], "wb");
    for (uint v = 0u; v < n_rows; v++) {
        a_m = rows[v];
        for (uint i = 0u; i < mats; i++) {
            size_t held = (size_t)a_m * ks[i] * sizeof(X_ELEM);
            x[i] = (X_ELEM *)guarded(held, 0);
            memcpy(x[i], x_all[i], held);
        }
        for (uint i = 0u; i < HOST_OUTS; i++) {
            o[i] = (Y_ELEM *)guarded((size_t)a_m * ns[i] * sizeof(Y_ELEM), 0);
            for (size_t c = 0; c < (size_t)a_m * ns[i]; c++) o[i][c] = Y_OF(-7.5f);
        }
        for (uint g = 0u; g < HOST_GROUPS; g++) run_group(g);
        for (uint i = 0u; i < HOST_OUTS; i++) for (size_t c = 0; c < (size_t)a_m * ns[i]; c++) {
            double val = Y_VAL(o[i][c]); fwrite(&val, sizeof val, 1, cells);
        }
    }
    fclose(cells);
    printf("%zu 0 0\n", (size_t)n_rows);
    return 0;
}
"#;

/// One program: a tile, its matrix and the epilogue code.
#[derive(Clone, Copy, Debug)]
pub(super) struct Case {
    pub(super) tile: Tile,
    pub(super) n: usize,
    pub(super) k: usize,
    pub(super) mode: u32,
    /// C expression for the scale byte of block `j`.
    pub(super) scale: &'static str,
    /// Whether unreadable memory precedes the weights.
    pub(super) front: bool,
}

/// The findings of a program.
#[derive(Clone, Copy, Debug)]
pub(super) struct Found {
    pub(super) outputs: u64,
    /// Outputs whose bits changed with the row count.
    pub(super) moved: u64,
    /// The largest error over its bound.
    pub(super) worst: f64,
}

/// The program's output, the exact one, its bound.
pub(super) type Cell = [f64; 3];

/// Compiles and runs `case`, with `edits` made to the kernel.
pub(super) fn run(case: &Case, edits: &[(&str, &str)]) -> Result<Found, String> {
    single(case, edits, &[]).map(|(found, _)| found)
}

/// The program's cells for given weights, 16 rows, and `other`.
pub(super) fn cells(case: &Case, given: &[&[u8]]) -> Result<Vec<Cell>, String> {
    let (_, raw) = single(case, &[], given)?;
    Ok(raw.as_chunks().0.to_vec())
}

/// Groups in a row of the launch's grid.
fn across(tile: &Tile, mats: &[Mat]) -> usize {
    let groups = tile.groups(mats);
    match tile.shape(mats) {
        Shape::Grid { across, down, .. } if across * down == groups => across,
        shape => panic!("{shape:?} loses some of {groups} groups"),
    }
}

fn single(
    case: &Case,
    edits: &[(&str, &str)],
    given: &[&[u8]],
) -> Result<(Found, Vec<f64>), String> {
    let cap = match case.tile.entry {
        Entry::Single { clamp: Some(_) } => ", 0x41800000u",
        _ => "",
    };
    let mat = Mat {
        n: case.n,
        k: case.k,
        form: named("mxfp8").expect("a form"),
    };
    let defines = format!(
        "#define ACROSS {}u\n#define N {}u\n#define K {}u\n#define MODE {}u\n\
         #define HOST_CAP {cap}\n#define SCALE_AT(j) (uchar)({})\n#define FRONT {}\n",
        across(&case.tile, &[mat]),
        case.n,
        case.k,
        case.mode,
        case.scale,
        u8::from(case.front),
    );
    let mut given = given.to_vec();
    if !given.is_empty() {
        given.resize(3, &[]);
    }
    program(&case.tile, edits, (&defines, SINGLE), &given)
}

/// The shared text's call, by the launch's own arguments.
fn one_call(tile: &Tile, mats: &[Mat]) -> String {
    let clamped = matches!(tile.entry, Entry::Single { clamp: Some(_) });
    let at = tile.layout(mats, clamped.then_some(0x4180_0000));
    let four = |[a, b, c, d]: [u32; 4]| format!("(uint4){{{a}u, {b}u, {c}u, {d}u}}");
    let more = usize::from(matches!(tile.entry, Entry::Sum { .. }));
    let mut call = format!(
        "XROWS_ENTRY(a_m, {}, x[0], {}, x[{more}], w[{more}], {}, {}u, {}u, {}u",
        four(at.crew),
        four(at.cut),
        four(at.cut_more),
        at.stored,
        at.cap_bits,
        at.round
    );
    let outs = tile.tiles(mats).len();
    for (i, [n, first]) in at.parts.into_iter().enumerate() {
        let from = if i < outs { i } else { 0 };
        call.push_str(&format!(", w[{from}], o[{from}], {n}u"));
        if i > 0 {
            call.push_str(&format!(", {first}u"));
        }
    }
    call + ")"
}

/// Common `#define` lines for a multi-matrix host driver.
fn mats_defines(tile: &Tile, mats: &[Mat], extra: &str) -> String {
    let tiles = tile.tiles(mats);
    let list = |of: &dyn Fn(&Mat) -> usize| {
        let all: Vec<_> = mats.iter().map(|m| format!("{}u", of(m))).collect();
        all.join(", ")
    };
    let mut first = 0;
    let mut parts = String::new();
    for (i, (mat, tiles)) in mats.iter().zip(&tiles).enumerate() {
        parts.push_str(&format!(", x[{i}], w[{i}], o[{i}], {}u", mat.n));
        if i > 0 {
            parts.push_str(&format!(", {first}u"));
        }
        first += tiles;
    }
    let call = match tile.entry {
        _ if tile.one => one_call(tile, mats),
        Entry::Single { clamp } => {
            let cap = if clamp.is_some() { ", 0x41800000u" } else { "" };
            format!(
                "XROWS_ENTRY(x[0], w[0], (OC_PTR)o[0], (const uchar *)w[0], o[0], a_m, {}u, {}u, 0u{cap})",
                mats[0].n, mats[0].k
            )
        }
        Entry::Sum { .. } => format!(
            "XROWS_ENTRY(x[0], w[0], {}u, x[1], w[1], {}u, o[0], a_m, {}u)",
            mats[0].k, mats[1].k, mats[0].n
        ),
        Entry::Parts { .. } => format!("XROWS_ENTRY(a_m, {}u{parts})", mats[0].k),
    };
    format!(
        "#define ACROSS {}u\n{extra}#define HOST_N {}\n#define HOST_K {}\n#define HOST_BYTES {}\n\
         #define HOST_OUTS {}u\n#define HOST_GROUPS {}u\n#define HOST_CALL {call}\n",
        across(tile, mats),
        list(&|m| m.n),
        list(&|m| m.k),
        list(&|m| m.form.bytes(m.n * m.k)),
        tiles.len(),
        tile.groups(mats),
    )
}

/// A joined launch's outputs, 16 rows of each matrix.
pub(super) fn joined(
    tile: &Tile,
    mats: &[Mat],
    given: &[&[u8]],
    edits: &[(&str, &str)],
) -> Result<(Found, Vec<f64>), String> {
    let defines = mats_defines(tile, mats, "");
    program(tile, edits, (&defines, JOINED), given)
}

/// A launch's outputs over `rows`, one compile per tile.
pub(super) fn run_rows(
    tile: &Tile,
    mats: &[Mat],
    rows: &[usize],
    given: &[&[u8]],
    edits: &[(&str, &str)],
) -> Result<Vec<f64>, String> {
    let max_m = rows.iter().copied().max().unwrap_or(1);
    let rows_list: Vec<_> = rows.iter().map(|r| format!("{r}u")).collect();
    let extra = format!(
        "#define HOST_MAX_M {max_m}u\n#define HOST_ROWS {}\n",
        rows_list.join(", ")
    );
    let defines = mats_defines(tile, mats, &extra);
    program(tile, edits, (&defines, WIDE_JOINED), given).map(|(_, out)| out)
}

/// Builds `tile`'s text with a driver and runs it.
fn program(
    tile: &Tile,
    edits: &[(&str, &str)],
    (defines, main): (&str, &str),
    given: &[&[u8]],
) -> Result<(Found, Vec<f64>), String> {
    let (text, _) = tile.text();
    // A group's threads share one array, as local memory is.
    let mut body = text.to_string();
    for name in ["part", "all"] {
        body = body.replace(
            &format!("    local float {name}["),
            &format!("    static float {name}["),
        );
    }
    for (from, to) in edits {
        assert!(body.contains(from), "the control edits nothing: {from}");
        body = body.replace(from, to);
    }
    let threads = tile.threads() / 16;
    let src = format!(
        "{FIBER_SHIM}{EXTRA}{defines}#define GROUP_THREADS {threads}u\n{body}{DRIVER}{main}"
    );
    // Threads may run one text at once.
    static NEXT: AtomicU32 = AtomicU32::new(0);
    let dir = Scratch::new(&format!("xrows-{}", NEXT.fetch_add(1, Ordering::Relaxed)));
    let (file, bin) = (dir.join("host.c"), dir.join("host"));
    std::fs::write(&file, src).expect("write host c");
    let mut cc = Command::new("clang");
    cc.args(["-O2", "-ffp-contract=off", "-w"]);
    // A misaligned word load faults on the card.
    cc.args(["-fsanitize=alignment,bounds", "-fno-sanitize-recover=all"]);
    // Other targets round each half step already.
    if cfg!(target_arch = "x86_64") {
        cc.arg("-fexcess-precision=16");
    }
    let built = cc.arg(&file).args(["-lm", "-o"]).arg(&bin).output();
    let built = built.expect("clang");
    let log = String::from_utf8_lossy(&built.stderr).into_owned();
    assert!(built.status.success(), "clang: {log}");
    let mut go = Command::new(&bin);
    let out = dir.join("cells");
    for (i, bytes) in given.iter().enumerate() {
        let path = dir.join(format!("given{i}"));
        std::fs::write(&path, bytes).expect("write input");
        // An empty name leaves the program's own operand.
        go.arg(if bytes.is_empty() { "".into() } else { path });
    }
    if !given.is_empty() {
        go.arg(&out);
    }
    let ran = go.output().expect("host run");
    let raw = std::fs::read(&out).unwrap_or_default();
    if !ran.status.success() {
        let log = String::from_utf8_lossy(&ran.stderr);
        return Err(format!("{}: {log}", ran.status));
    }
    let said = String::from_utf8_lossy(&ran.stdout).into_owned();
    let mut words = said.split_whitespace();
    let mut word = || words.next().expect("three numbers");
    let found = Found {
        outputs: word().parse().expect("outputs"),
        moved: word().parse().expect("moved"),
        worst: word().parse().expect("worst"),
    };
    let real = |at: &[u8; 8]| f64::from_le_bytes(*at);
    Ok((found, raw.as_chunks().0.iter().map(real).collect()))
}
