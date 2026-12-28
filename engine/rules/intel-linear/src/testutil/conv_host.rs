//! Host fiber runs of the bf16 conv kernels.

use super::host_pair::{Pair, run_host};
use crate::conv::bf16_text;

const CONV_SHIM: &str = r##"
#undef exp
static inline float4 exp4(float4 v) {
    return (float4){expf(v.x), expf(v.y), expf(v.z), expf(v.w)};
}
#define exp(x) _Generic((x), float4: exp4, default: expf)(x)
#define max(a, b) ((a) > (b) ? (a) : (b))
static uint get_local_size(uint d) { (void)d; return g_wg_threads; }
static inline int sub_group_reduce_max(int v) {
    uint sg = g_cur >> 4u;
    g_sg_u32[sg][g_cur & 15u] = (uint)v;
    sg_sync();
    int r = (int)g_sg_u32[sg][0];
    for (uint i = 1u; i < 16u; i++) r = max(r, (int)g_sg_u32[sg][i]);
    sg_sync();
    return r;
}
"##;

const ENTRIES: &str = r##"
#define SEQS 16
#define W 128
#define MAX_R 64
#define HMAX 9
#define STATE (SEQS * HMAX * W)
#define ROW_W W
static ushort x[MAX_R * W], res[MAX_R * W], taps[W * 4];
static float xf[MAX_R * W], resf[MAX_R * W];
static uint g_first, g_rows, g_wide, g_mode, g_post, g_dil;
static const uint *g_slots, *g_pos;
static float *g_keep;
static void *g_out;

static void fiber_entry(void) {
    size_t at = g_first, xw = at * W;
#define ARGS(x, r, T) x + xw, (const uchar *)taps, g_slots + at, g_pos + at, \
    g_keep, r + xw, (T *)g_out + xw, g_keep, SEQS, W, 4u, g_dil, g_rows, \
    g_mode, 1u, g_post, 0.7071f, 1u
    if (g_wide && g_dil == 1u) wide_conv_t4_d1(ARGS(xf, resf, float));
    if (g_wide && g_dil == 3u) wide_conv_t4_d3(ARGS(xf, resf, float));
    if (!g_wide && g_dil == 1u) intel_conv_t4_d1(ARGS(x, res, ushort));
    if (!g_wide && g_dil == 3u) intel_conv_t4_d3(ARGS(x, res, ushort));
    g_st[g_cur] = ST_DONE;
    _longjmp(g_sched_jb, 1);
}
"##;

const MAIN: &str = r##"
static void grid(uint mode, uint down, uint threads) {
    g_mode = mode;
    for (uint y = 0u; y < down; y++) {
        g_wg_pair = y;
        run_grid(1u, threads);
    }
}

static void launch(uint wide, uint first, uint rows, float *keep, void *out) {
    g_wide = wide;
    g_first = first;
    g_rows = rows;
    g_keep = keep;
    g_out = out;
    // The bf16 grid ends at the rows.
    uint groups = (wide || rows > SEQS) ? SEQS : rows;
    if (rows <= 16u) {
        grid(2u, groups, 64u);
    } else {
        grid(0u, (rows + 15u) / 16u, 256u);
        grid(1u, groups, 256u);
    }
}

// The portable conv in order, unfused, then its SiLU step.
#define STEP(NAME, T, EXP, ROUND) \
static void NAME(uint rows, float *st, double *out) { \
    uint hist = 3u * g_dil; \
    for (uint r = 0u; r < rows; r++) { \
        float *H = st + (size_t)g_slots[r] * hist * W; \
        if (g_pos[r] == 0u) memset(H, 0, hist * W * sizeof(float)); \
        for (uint c = 0u; c < W; c++) { \
            T sum = 0; \
            for (uint j = 0u; j < 3u; j++) \
                sum += (T)H[j * g_dil * W + c] * (T)bf2f(taps[c * 4u + j]); \
            sum = ROUND(sum + (T)xf[r * W + c] * (T)bf2f(taps[c * 4u + 3u])); \
            if (g_post == 3u) sum = sum / ((T)1 + EXP(-sum)); \
            out[r * W + c] = (double)ROUND(sum); \
        } \
        memmove(H, H + W, (hist - 1u) * W * sizeof(float)); \
        memcpy(H + (hist - 1u) * W, xf + r * W, W * sizeof(float)); \
    } \
}
#define SAME(v) (v)
#define TO_BF(v) bf2f(f2bf(v))
STEP(step_bf16, float, expf, TO_BF)
STEP(step_f64, double, (exp), SAME)

static double err_b[4], err_g[4], count[4], off[4];

static int portable(uint rows) {
    static double out_g[MAX_R * W], out_d[MAX_R * W];
    static float st_g[STATE];
    memcpy(st_g, st0, sizeof st0);
    step_f64(rows, st_g, out_d);
    memcpy(st_g, st0, sizeof st0);
    step_bf16(rows, st_g, out_g);
    if (memcmp(st_g, st_b, sizeof st_g) != 0) {
        return fails("PORTABLE_STATE", rows, 5);
    }
    for (size_t i = 0u; i < (size_t)rows * W; i++) {
        double b = bf2f(out_b[i]) - out_d[i], g = out_g[i] - out_d[i];
        err_b[g_post] += b * b;
        err_g[g_post] += g * g;
        count[g_post] += 1.0;
        off[g_post] += (double)bf2f(out_b[i]) != out_g[i];
    }
    return 0;
}

static int reference(uint rows) {
    // Modes 1 and 2 have no portable step here.
    return (g_post % 3u == 0u) ? portable(rows) : 0;
}

int main(void) {
    for (size_t i = 0u; i < MAX_R * W; i++) {
        xf[i] = bf2f(x[i] = f2bf(draw(-2.0f, 2.0f)));
        resf[i] = bf2f(res[i] = f2bf(draw(-1.0f, 1.0f)));
    }
    for (size_t i = 0u; i < W * 4; i++) taps[i] = f2bf(draw(-0.5f, 0.5f));
    for (size_t i = 0u; i < STATE; i++) st0[i] = draw(-2.0f, 2.0f);
    static const uint sizes[7] = {1u, 2u, 4u, 8u, 16u, 17u, MAX_R};
    for (g_dil = 1u; g_dil <= 3u; g_dil += 2u) for (g_post = 0u; g_post < 4u; g_post++) {
        int rc = batches(sizes, 7u);
        if (rc) return rc;
    }
    for (uint p = 0u; p < 4u && !CONTROL; p += 3u) {
        double b = sqrt(err_b[p] / count[p]), g = sqrt(err_g[p] / count[p]);
        printf("post %u rms %.3e portable %.3e off portable %.3f%%\n",
               p, b, g, 100.0 * off[p] / count[p]);
        if (b > g * 1.01) return 5;
    }
    printf("caught %u of %u\n", g_caught, g_all);
    return 0;
}
"##;

/// The host program, with one text edit for the controls.
fn source(edit: Option<(&str, &str)>) -> String {
    // The depthwise kernel after the conv ones stays out.
    let convs = |s: &'static str| s.split("static inline float dw_read").next().unwrap();
    let text = convs(bf16_text()).replace("local IcvHistMeta *", "IcvHistMeta *");
    let wide = convs(include_str!("../conv.kernel"))
        .replace("local IcvHistMeta *", "WcvHistMeta *")
        .replace("icv_", "wcv_")
        .replace("ICV_", "WCV_")
        .replace("Icv", "Wcv")
        .replace("DEFINE_CONV_KERNEL", "DEFINE_WIDE_KERNEL")
        .replace("intel_conv_", "wide_conv_");
    Pair {
        head: ["", CONV_SHIM],
        wide,
        narrow: &text,
        edit,
        tail: [ENTRIES, MAIN],
    }
    .source()
}

/// bf16 entries match the f32 entries on finite widened inputs.
pub fn check_conv_bf16_host() {
    run_host("conv-bf16", &source(None), "caught 0 of 224\n");
    // Groups by slot id differ only below 16 rows.
    for (i, (from, to, caught)) in [
        ("tw[3] = (float4)(r0.w,", "tw[3] = (float4)(r0.z,", 224),
        (
            "keep + sbase + (ulong)k * (ulong)width",
            "keep + sbase + (ulong)((k + 1u) % (HLEN)) * (ulong)width",
            224,
        ),
        ("if (rows > seqs) {", "if (rows > 0u) {", 128),
    ]
    .into_iter()
    .enumerate()
    {
        let want = format!("caught {caught} of 224\n");
        run_host(
            &format!("conv-bf16-control-{i}"),
            &source(Some((from, to))),
            &want,
        );
    }
}
