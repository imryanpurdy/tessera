//! Tiles of 256 registers: plans, compiler budgets, CPU parity.

use std::process::Command;

use super::gemv_harness::{CL_SHIM, HOST_RT, cpu_parity};
use super::mm_harness::{MM_CL_SHIM, MM_DPAS_RT, check_ze_grf};
use super::mm_splitk_harness::{lower_form, lower_mm, steps, text_of};
use crate::mm_tall::{CORE_THREADS, Feed, TILES, source};
use tessera_gpukit::backend::Backend;
use tessera_lower::{Arg, Source};

/// Outputs and inputs of the prompt's dense matmuls.
pub const SHAPES: [(usize, usize); 13] = [
    (2304, 3072),
    (768, 3072),
    (3072, 192),
    (1024, 3072),
    (1152, 3072),
    (3072, 1024),
    (384, 3072),
    (3072, 3072),
    (3072, 384),
    (4096, 3072),
    (3072, 4096),
    (3072, 1536),
    (3072, 768),
];

/// Knobs beside 64-row threads in groups by their count.
fn counted<'a>(knobs: &[&'a str]) -> Vec<&'a str> {
    let fixed = [
        "mxfp8_direct_tile=0",
        "mxfp8_direct_timed=0",
        "mxfp8_direct_lead=0",
        "mxfp8_direct_moves=0",
        "bf16_direct_tile=0",
        "bf16_direct_timed=0",
    ];
    [&fixed[..], knobs].concat()
}

/// Every shape and row count takes one tall launch.
pub fn tall_grids() {
    for (n, k) in SHAPES {
        for m in [65u64, 100, 512, 1000, 1024, 2048, 4096] {
            let plan = lower_mm(m, n, k, "mxfp8", &counted(&[]));
            let got = steps(&plan);
            assert_eq!(got.len(), 1, "{m}x{n}x{k}: {got:?}");
            assert_eq!(plan.steps[0].kernel.name(), "intel_mm_mxfp8_tall");
            assert_eq!(plan.steps[0].kernel.needs().group_bytes, 0);
            let tiles = (m as usize).div_ceil(64) * n.div_ceil(16);
            assert!(got[0].threads <= 16 * CORE_THREADS, "{m}x{n}x{k}: {got:?}");
            assert!(got[0].across * got[0].threads >= 16 * tiles, "{got:?}");
        }
        let low = lower_mm(17, n, k, "mxfp8", &counted(&["mxfp8_direct_min_m=17"]));
        assert!(steps(&low)[0].entry.contains("_tall"), "17x{n}x{k}");
        let old = lower_mm(512, n, k, "mxfp8", &counted(&["mxfp8_direct_min_m=0"]));
        assert!(!steps(&old)[0].entry.contains("_tall"), "{n}x{k}");
    }
    // BF16 weights have a knob of their own.
    let router = |m, knobs: &[&str]| {
        let plan = lower_form([m, 512, 3072], "bf16", true, &counted(knobs));
        plan.steps[0].kernel.name()
    };
    assert_eq!(router(65, &[]), "intel_mm_bf16_tall");
    assert_eq!(router(64, &[]), "intel_mm_bf16");
    assert_eq!(router(512, &["bf16_direct_min_m=0"]), "intel_mm_bf16");
    // The MXFP8 knobs leave them alone.
    let other = router(512, &["mxfp8_direct_min_m=0"]);
    assert_eq!(other, "intel_mm_bf16_tall");
    // Each form's own knobs reach its text and its groups.
    for (form, [m, n, k]) in [("bf16", [512, 512, 3072]), ("mxfp8", [2048, 768, 3072])] {
        let step = |knobs: &[&str]| {
            let mut plan = lower_form([m, n, k], form, true, &counted(knobs));
            plan.steps.remove(0)
        };
        for other in ["bf16", "mxfp8"] {
            let ahead = format!("{other}_direct_ahead=0");
            let group = format!("{other}_direct_group=4");
            let texts = [step(&[]), step(&[&ahead])].map(|s| s.kernel.source().hash());
            assert_eq!(texts[0] != texts[1], form == other, "{form}: {ahead}");
            let groups = [step(&[]), step(&[&group])].map(|s| s.kernel.needs().group_threads);
            assert_eq!(groups[0] != groups[1], form == other, "{form}: {group}");
        }
        let fed: [&[&str]; 2] = [&[], &["mxfp8_direct_lead=2"]];
        let [whole, led] = fed.map(|knobs| step(knobs).kernel.source().hash());
        assert_eq!(whole != led, form == "mxfp8", "{form}");
    }
    // Low tiles ask if told to, half steps never.
    for (n, k, tile, low, same) in [
        (768, 3072, 1, 1, false),
        (768, 3072, 1, 0, true),
        (768, 3072, 2, 0, true),
        (2304, 3072, 0, 0, false),
        (3072, 192, 0, 1, true),
    ] {
        let tile = format!("mxfp8_direct_tile={tile}");
        let low = format!("mxfp8_direct_lead_low={low}");
        let [usual, led] = ["mxfp8_direct_lead=0", "mxfp8_direct_lead=2"].map(|lead| {
            let plan = lower_form([2048, n, k], "mxfp8", true, &[&tile, &low, lead]);
            plan.steps[0].kernel.source().hash()
        });
        assert_eq!(usual == led, same, "{n}x{k} {tile} {low}");
    }
    // One core runs 36 threads, its largest load.
    let got = &steps(&lower_mm(512, 2304, 3072, "mxfp8", &counted(&[])))[0];
    assert_eq!((got.across, got.threads), (96, 192), "{got:?}");
}

/// A knob names a thread's rows, or takes the fastest.
pub fn tile_grids() {
    let entry = |m, n, k, form: &str, knob: usize| {
        let knob = format!("{form}_direct_tile={knob}");
        let from = format!("{form}_direct_min_m=17");
        let plan = lower_form([m, n, k], form, true, &[&knob, &from]);
        let step = &steps(&plan)[0];
        assert_eq!(plan.steps.len(), 1, "{m}x{n}x{k} {knob}");
        assert!(step.threads <= 16 * CORE_THREADS, "{m}x{n}x{k}: {step:?}");
        (step.entry.clone(), step.across * step.threads / 16)
    };
    for (place, rows) in TILES.into_iter().enumerate().skip(1) {
        for ((n, k), form) in SHAPES
            .iter()
            .flat_map(|s| ["mxfp8", "bf16"].map(|f| (*s, f)))
        {
            let (name, threads) = entry(2048, n, k, form, place);
            assert!(name.contains(&format!("_tall{rows}_")), "{n}x{k}: {name}");
            let tiles = 2048_usize.div_ceil(rows) * n.div_ceil(16);
            assert!(threads >= tiles, "{n}x{k} {form}: {threads}");
        }
    }
    // Many threads want full tiles, few want low ones.
    let fastest = |m, n| entry(m, n, 3072, "mxfp8", TILES.len()).0;
    assert!(fastest(2048, 2304).contains("_tall_"));
    for (m, n) in [(17, 768), (64, 1152), (128, 768)] {
        let name = fastest(m, n);
        assert!(!name.contains("_tall_"), "{m}x{n}: {name}");
    }
    // Early blocks of `x` let full tiles win more often.
    let early = |m, n| {
        let knobs = [
            "mxfp8_direct_tile=3",
            "mxfp8_direct_min_m=17",
            "mxfp8_direct_moves=1",
            "mxfp8_direct_lead=2",
        ];
        let plan = lower_form([m, n, 3072], "mxfp8", true, &knobs);
        steps(&plan)[0].entry.clone()
    };
    for (m, n, tile) in [
        (2048, 1152, "_tall_"),
        (512, 768, "_tall32_"),
        (128, 768, "_tall16_"),
    ] {
        let name = early(m, n);
        assert!(name.contains(tile), "{m}x{n}: {name}");
    }
    // Full tiles have room for moves beside block loads only.
    for (k, moves) in [(3072, true), (768, false), (192, false)] {
        let knobs = ["mxfp8_direct_moves=1", "mxfp8_direct_tile=0"];
        let plan = lower_form([2048, 3072, k], "mxfp8", true, &knobs);
        let entry = &steps(&plan)[0].entry;
        assert_eq!(entry.contains("_tall_moves_"), moves, "{entry}");
    }
}

/// Groups by the card's round times, or as before.
pub fn timed_groups() {
    let sides = |m, n, k, knobs: &[&str]| {
        let plan = lower_form([m, n, k], "mxfp8", true, knobs);
        let launch = &plan.steps[0].launches()[0];
        let mut pairs = (1..=32).flat_map(|gm| (1..=32).map(move |gn| [gm, gn]));
        // The last two arguments are the group's sides.
        let own = |sides: &[usize; 2]| launch.args.ends_with(&sides.map(Arg::count));
        pairs.find(own).expect("the group's sides")
    };
    let timed = [
        "mxfp8_direct_tile=0",
        "mxfp8_direct_timed=1",
        "mxfp8_direct_lead=0",
    ];
    for (m, n, k, before, after) in [
        (2048, 2304, 3072, [2, 12], [2, 16]),
        (2048, 1152, 3072, [2, 12], [2, 9]),
        (2048, 3072, 3072, [2, 16], [2, 16]),
        (512, 2304, 3072, [1, 12], [2, 9]),
        (512, 768, 3072, [2, 8], [1, 12]),
        (512, 3072, 1536, [2, 12], [2, 12]),
    ] {
        assert_eq!(sides(m, n, k, &counted(&[])), before, "{m}x{n}x{k}");
        let new = sides(m, n, k, &timed);
        assert_eq!(new, after, "{m}x{n}x{k}");
    }
    // Blocks of `x` have round times of their own.
    let led = [timed[0], timed[1], "mxfp8_direct_lead=2"];
    for (m, n, k, want) in [
        (2048, 2304, 3072, [2, 16]),
        (2048, 1152, 3072, [2, 12]),
        (2048, 768, 3072, [2, 12]),
        (512, 2304, 3072, [2, 9]),
        (512, 3072, 4096, [2, 12]),
    ] {
        assert_eq!(sides(m, n, k, &led), want, "{m}x{n}x{k}");
    }
    // Small groups stay possible where a knob asks for them.
    let small = [timed[0], timed[1], "mxfp8_direct_group=4"];
    let [gm, gn] = sides(512, 768, 3072, &small);
    assert!(gm * gn <= 4, "{gm}x{gn}");
}

/// MXFP8 weights, prefetched one step ahead.
pub(super) const PACKED: Feed = Feed {
    bf16: false,
    ahead: 1,
    lead: 0,
    rows: 64,
    moves: false,
};
/// The same, decoded by register moves.
pub(super) const MOVED: Feed = Feed {
    moves: true,
    ..PACKED
};
/// The same, with `x` asked for two blocks early.
pub(super) const LED: Feed = Feed { lead: 2, ..MOVED };
/// BF16 weights.
const WIDE: Feed = Feed {
    bf16: true,
    ..PACKED
};

fn text(k: usize, y_bf16: bool, mode: u32, feed: Feed) -> String {
    match source(k, y_bf16, mode, feed) {
        Source::Fixed { text, .. } => text[Backend::Intel].to_string(),
        Source::Made(_) => panic!("tall tiles ship fixed text"),
    }
}

/// Each variant keeps a tile in 256 registers without spills.
pub fn tall_compile_gate() {
    let ahead = |ahead: usize, feed: Feed| Feed { ahead, ..feed };
    for (k, y_bf16, mode, feed) in [
        (3072, true, 0, PACKED),
        (3072, false, 0, ahead(0, PACKED)),
        (3072, true, 24, ahead(2, PACKED)),
        (384, true, 1, PACKED),
        (192, true, 0, PACKED),
        (3072, true, 0, MOVED),
        (3072, false, 24, MOVED),
        (3072, true, 0, LED),
        (3072, false, 24, LED),
        (384, true, 1, Feed { lead: 2, ..PACKED }),
        (3072, true, 0, WIDE),
    ] {
        let tag = format!("tall_{k}_{y_bf16}_{mode}_{feed:?}");
        let tag = tag.replace(|c: char| !c.is_ascii_alphanumeric(), "_");
        check_ze_grf(&text(k, y_bf16, mode, feed), &tag, 256);
    }
}

/// So do the low tiles, at every row pitch.
pub fn low_compile_gate() {
    for rows in TILES.into_iter().skip(1) {
        for (k, y_bf16, mode, feed) in [
            (3072, true, 0, MOVED),
            (3072, false, 1, MOVED),
            (384, true, 0, MOVED),
            (192, true, 24, MOVED),
            (3072, false, 1, LED),
            (384, true, 0, LED),
            (3072, true, 0, WIDE),
        ] {
            let what = if feed.bf16 { 16 } else { feed.lead };
            let tag = format!("low{rows}_{k}_{y_bf16}_{mode}_{what}");
            check_ze_grf(&text(k, y_bf16, mode, Feed { rows, ..feed }), &tag, 256);
        }
    }
}

// Reads past a surface give zero, writes do nothing.
const SHIM: &str = r#"
#undef __attribute__
#define EMULATED 1
extern uint host_get(const void *b, int w, int h, int p, int x, int y, int size);
extern void host_put(void *b, int w, int h, int p, int x, int y, int size, uint v);
static inline uint max(uint a, uint b) { return a > b ? a : b; }
static inline int sub_group_any(int v) { return sub_group_reduce_add(v ? 1.0f : 0.0f) > 0.0f; }
static inline OV int8 vload8(size_t o, const int *p) { p += o * 8; return (int8)(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]); }
static inline OV uint8 vload8(size_t o, const uint *p) { p += o * 8; return (uint8)(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]); }
#define LANE ((int)get_sub_group_local_id())
static inline void intel_sub_group_2d_block_read_16b_16r16x2c(
    const void *b, int w, int h, int p, int2 c, ushort *d) {
    for (int i = 0; i < 32; i++)
        d[i] = (ushort)host_get(b, w, h, p, 2 * (c.x + (i & 16) + LANE), c.y + (i & 15), 2);
}
static inline void intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
    const void *b, int w, int h, int p, int2 c, uint *d) {
    for (int i = 0; i < 8; i++) d[i] = host_get(b, w, h, p, 4 * (c.x + i), c.y + LANE, 4);
}
#define COLUMN(BITS, TYPE) \
static inline void intel_sub_group_2d_block_read_##BITS##b_8r16x1c( \
    const void *b, int w, int h, int p, int2 c, TYPE *d) { \
    for (int r = 0; r < 8; r++) \
        d[r] = (TYPE)host_get(b, w, h, p, BITS / 8 * (c.x + LANE), c.y + r, BITS / 8); \
} \
static inline void intel_sub_group_2d_block_write_##BITS##b_8r16x1c( \
    void *b, int w, int h, int p, int2 c, const TYPE *d) { \
    for (int r = 0; r < 8; r++) \
        host_put(b, w, h, p, BITS / 8 * (c.x + LANE), c.y + r, BITS / 8, d[r]); \
}
COLUMN(16, ushort)
COLUMN(32, uint)
#define intel_sub_group_2d_block_prefetch_16b_32r16x2c(b, w, h, p, c) (void)host_get(b, w, h, p, 2 * (c).x, (c).y, 2)
#define intel_sub_group_2d_block_prefetch_16b_16r16x2c intel_sub_group_2d_block_prefetch_16b_32r16x2c
#define intel_sub_group_2d_block_prefetch_32b_16r16x1c(b, w, h, p, c) (void)host_get(b, w, h, p, 4 * (c).x, (c).y, 4)
#define __attribute__(x)
"#;

const DRIVER: &str = r#"
#define ARGS const ushort*, const uchar*, const Y_U*, const uchar*, Y_U*, uint, uint, uint, uint, uint, uint
typedef void Tall(ARGS);
extern Tall t3072_e0, t3072_e1, t3072_e3, t384_e0, t384_e24, t192_e0, t192_e1, b3072_e0, b3072_e1;
// Rows of a thread.
static uint tile = 64u;
static struct { Tall *f; const ushort *x; const Y_U *o; const uchar *w; Y_U *y; uint m, n, k, gm, gn; } g;
static ushort bias[4096];
// Whether the weights are bf16 instead of MXFP8.
static int raw;
#ifndef LOW
// The staged tile of 64 rows and 128 outputs, as one chain.
extern void old_e0(ARGS, uint);
static void call_old(void) {
    old_e0(g.x, g.w, g.o, (const uchar *)bias, g.y, g.m, g.n, g.k, 0u, 8u, 1u, g.k);
}
#endif
static void call(void) { g.f(g.x, g.w, g.o, (const uchar *)bias, g.y, g.m, g.n, g.k, 0u, g.gm, g.gn); }
static void legal(const void *b, int w, int h, int p, int x, int y, int size) {
    if (((uintptr_t)b & 63u) || w < 64 || (w & 3) || h < 1 || p < w || (p & 15) || (x & (size - 1)) || x < 0 || y < 0) {
        fprintf(stderr, "illegal surface w=%d h=%d p=%d x=%d y=%d\n", w, h, p, x, y); exit(5);
    }
}
uint host_get(const void *b, int w, int h, int p, int x, int y, int size) {
    uint v = 0;
    legal(b, w, h, p, x, y, size);
    if (x < w && y < h) memcpy(&v, (const char *)b + (size_t)y * p + x, (size_t)size);
    return v;
}
void host_put(void *b, int w, int h, int p, int x, int y, int size, uint v) {
    legal(b, w, h, p, x, y, size);
    if (x < w && y < h) memcpy((char *)b + (size_t)y * p + x, &v, (size_t)size);
}
static float weight(uchar q, uchar scale) {
    uint e = (q >> 3) & 15u, m = q & 7u, s = (uint)scale << 23u;
    float v = e ? ldexpf(1.0f + m / 8.0f, (int)e - 7) : ldexpf(m / 8.0f, -6), sc;
    memcpy(&sc, &s, 4);
    return bf2f_d(f2bf_d((q & 128u ? -v : v) * sc));
}
static float of(Y_U y) { uint u = (uint)y << (16u - Y_SH); float f; memcpy(&f, &u, 4); return f; }
static Y_U store(float v) { uint u; memcpy(&u, &v, 4); return Y_SH ? (Y_U)u : (Y_U)f2bf_d(v); }
static float epilogue(float v, uint mode, float o, float b) {
    switch (mode & 15u) {
    case 1u: return v + o;
    case 3u: return (v / (1.0f + expf(-v))) * o;
    case 8u: return v + (b + o);
    default: return v;
    }
}
// A plain loop: 8 pairs a step, inputs ascending.
static float plain(const ushort *x, const float *w, uint k) {
    float acc = 0.0f;
    for (uint i = 0u; i < k; i += 2u) acc += bf2f_d(x[i]) * w[i] + bf2f_d(x[i + 1u]) * w[i + 1u];
    return acc;
}
static int is_nan(uint v) { return (v & ((0x8000u << Y_SH) - 1u)) > (0x7f80u << Y_SH); }
enum { USUAL, LARGE, ZERO, EDGE };
static void weigh_raw(ushort *w, size_t count, int kind) {
    static const ushort codes[6] = {0u, 0x8000u, 0x0080u, 0x3f81u, 0xdf00u, 0x5f7fu};
    for (size_t i = 0; i < count; i++) {
        ushort v = kind == EDGE ? codes[(next_u() >> 8) % 6u] : rnd_bf();
        w[i] = kind == ZERO ? 0u : kind == LARGE ? f2bf_d(ldexpf(bf2f_d(v), 90)) : v;
    }
}
// `EDGE` holds the largest codes at the last fast scale.
static void weigh(uchar *w, uint n, uint k, int kind) {
    static const uchar codes[6] = {0u, 1u, 126u, 128u, 129u, 254u};
    size_t row = k / 32u * 33u;
    for (size_t i = 0; i < n * row; i++) {
        uint u = next_u() >> 8;
        w[i] = (uchar)(kind == ZERO ? 0u : kind == EDGE ? codes[u % 6u] : u);
    }
    for (size_t c = 0; c < n && kind != ZERO; c++) {
        uint base = 3u + next_u() % 125u;
        for (size_t i = 0; i < row; i += 33u) {
            uint pick = next_u() & 63u;
            w[c * row + i] = (uchar)(kind == EDGE ? (pick & 1u ? 134u : 3u) : pick == 9u ? 0u : base + (pick & 7u));
        }
        if (kind == LARGE && c % 5u == 2u) w[c * row + 33u * (next_u() % (k / 32u))] = (uchar)(135u + next_u() % 121u);
    }
}
// Differing outputs of a launch. `odd` shifts both operands.
static long check(Tall *f, uint mode, uint m, uint n, uint k, uint gm, uint gn, int kind, uint odd) {
    size_t row = raw ? 2u * k : k / 32u * 33u, yb = (size_t)m * n * sizeof(Y_U);
    GuardBuf x = guard_alloc((size_t)m * k * 2u + odd * 2u), w = guard_alloc(n * row + odd);
    GuardBuf o = guard_alloc(yb), y = guard_alloc(yb);
    ushort *xp = (ushort *)x.ptr; uchar *wp = (uchar *)w.ptr;
    for (size_t i = 0; i < (size_t)m * k; i++) xp[i] = rnd_bf();
    for (size_t i = 0; i < (size_t)m * n; i++) ((Y_U *)o.ptr)[i] = (Y_U)((uint)rnd_bf() << Y_SH);
    for (size_t i = 0; i < 4096u; i++) bias[i] = rnd_bf();
    if (raw) weigh_raw((ushort *)wp, (size_t)n * k, kind); else weigh(wp, n, k, kind);
    memset(y.ptr, 0x5a, yb);
    memset(g_dpas_tog, 0, sizeof(g_dpas_tog));
    g.f = f; g.x = xp; g.w = wp; g.o = (const Y_U *)o.ptr; g.y = (Y_U *)y.ptr; g.m = m; g.n = n; g.k = k; g.gm = gm; g.gn = gn;
    uint groups = ((m + tile * gm - 1u) / (tile * gm)) * ((n + 16u * gn - 1u) / (16u * gn));
#ifndef LOW
    if (!f) run_grid(((m + 63u) / 64u) * ((n + 127u) / 128u), 1u, 256, call_old);
    else
#endif
    run_grid(groups, 1u, (int)(gm * gn * 16u), call);
    float *one = (float *)malloc(k * sizeof(float));
    long off = 0;
    for (uint c = 0u; c < n; c++) {
        for (uint i = 0u; i < k; i++)
            one[i] = raw ? bf2f_d(((const ushort *)(wp + c * row))[i])
                         : weight(wp[c * row + i / 32u * 33u + 1u + (i & 31u)], wp[c * row + i / 32u * 33u]);
        for (uint r = 0u; r < m; r++) {
            float v = epilogue(plain(xp + (size_t)r * k, one, k), mode, of(((Y_U *)o.ptr)[(size_t)r * n + c]), bf2f_d(bias[c]));
            uint a = store(v), b = ((Y_U *)y.ptr)[(size_t)r * n + c];
            if (a != b && !(is_nan(a) && is_nan(b))) {
                if (off++ < 2) printf("%ux%ux%u mode=%u kind=%d row=%u col=%u %08x %08x\n", m, n, k, mode, kind, r, c, a, b);
            }
        }
    }
    free(one); guard_free(x); guard_free(w); guard_free(o); guard_free(y);
    return off;
}
#ifdef PLANTED
extern Tall bad_byte, bad_order;
// Both planted errors must show.
static int blind(void) {
    long found = check(bad_byte, 0u, 33u, 48u, 512u, 1u, 3u, USUAL, 0u);
    long moved = check(bad_order, 0u, 33u, 48u, 512u, 1u, 3u, USUAL, 0u);
    printf("planted: %ld wrong weights, %ld other orders\n", found, moved);
    return !found || !moved;
}
#else
static int blind(void) { return 0; }
#endif
#ifdef LOW
extern Tall m3072_e0, m3072_e1, l32_e0, l16_e0, l32_e24, l16_e1, w32_e0, w16_e0;
extern Tall l32_384, l32_192, l16_384, l16_192;
// Any row count and group shape, then all weight kinds.
static long any_rows(Tall *f, uint rows, uint k) {
    static const uint some[8] = {17u, 33u, 40u, 48u, 65u, 97u, 130u, 256u};
    long off = 0;
    tile = rows;
    for (uint i = 0; i < 8u; i++) {
        uint gm = 1u << (i & 3u), gn = 1u + i % (16u / gm);
        off += check(f, 0u, some[i], 48u, k, gm, gn, USUAL, 0u);
    }
    for (int kind = LARGE; kind <= EDGE; kind++) off += check(f, 0u, 70u, 48u, 2u * k, 2u, 2u, kind, 0u);
    // Odd addresses take the slow path.
    return off + check(f, 0u, 33u, 48u, k, 1u, 3u, USUAL, 4u);
}
int main(void) {
    if (blind()) return 9;
    // Full tiles by register moves.
    long off = any_rows(m3072_e0, 64u, 512u) + check(m3072_e1, 1u, 100u, 48u, 1024u, 2u, 3u, USUAL, 0u);
    off += check(m3072_e0, 0u, 17u, 1152u, 3072u, 1u, 12u, USUAL, 0u);
    if (off) return 1;
    off += any_rows(l32_e0, 32u, 512u) + check(l32_e24, 24u, 100u, 96u, 1024u, 2u, 2u, USUAL, 0u);
    off += check(l32_e0, 0u, 33u, 768u, 3072u, 2u, 6u, USUAL, 0u) + check(l32_e24, 24u, 65u, 64u, 512u, 1u, 2u, LARGE, 0u);
    if (off) return 2;
    off += any_rows(l16_e0, 16u, 512u) + check(l16_e1, 1u, 100u, 64u, 1024u, 8u, 2u, USUAL, 0u);
    off += check(l16_e0, 0u, 17u, 1152u, 3072u, 2u, 8u, USUAL, 0u) + check(l16_e1, 1u, 65u, 64u, 512u, 1u, 2u, LARGE, 4u);
    if (off) return 3;
    // Rows out of reach for block loads.
    static Tall *const shallow[4] = {l32_384, l32_192, l16_384, l16_192};
    for (uint i = 0; i < 4u; i++) {
        uint rows = i < 2u ? 32u : 16u, k = i & 1u ? 192u : 384u;
        tile = rows;
        for (uint m = 17u; m < 200u; m += 48u) off += check(shallow[i], 0u, m, 48u, k, 1u + (m & 1u), 3u, USUAL, 0u);
        for (int kind = LARGE; kind <= EDGE; kind++) off += check(shallow[i], 0u, 70u, 48u, k, 2u, 2u, kind, 0u);
    }
    if (off) return 4;
    raw = 1;
    off += any_rows(w32_e0, 32u, 512u) + any_rows(w16_e0, 16u, 512u);
    return off ? 5 : 0;
}
#else
int main(void) {
    long off = 0;
    if (blind()) return 9;
    // The prompt's shapes: all outputs at 17 rows.
    static const uint wide[6] = {2304u, 768u, 1024u, 1152u, 384u, 3072u};
    for (int i = 0; i < 6; i++) off += check(t3072_e0, 0u, 17u, wide[i], 3072u, 1u, 12u, USUAL, 0u);
    off += check(t3072_e0, 0u, 17u, 3072u, 1024u, 1u, 16u, USUAL, 0u);
    off += check(t384_e0, 0u, 17u, 3072u, 384u, 2u, 8u, USUAL, 0u);
    off += check(t192_e0, 0u, 17u, 3072u, 192u, 4u, 4u, USUAL, 0u);
    if (off) return 1;
    // Any row count, with every group shape.
    static const uint rows[10] = {17u, 24u, 63u, 64u, 65u, 129u, 512u, 777u, 1000u, 2048u};
    for (int i = 0; i < 10; i++) {
        uint m = rows[i], gm = 1u << (i & 3), gn = 1u + (uint)i % (16u / gm);
        off += check(t3072_e0, 0u, m, 48u, 512u, gm, gn, USUAL, 0u);
        off += check(t384_e0, 0u, m, 48u, 384u, gm, gn, USUAL, 0u);
        off += check(t192_e0, 0u, m, 48u, 192u, gm, gn, USUAL, 0u);
    }
    if (off) return 2;
    off += check(t3072_e1, 1u, 100u, 48u, 1024u, 2u, 3u, USUAL, 0u) + check(t3072_e3, 3u, 70u, 80u, 512u, 1u, 5u, USUAL, 0u);
    off += check(t384_e24, 24u, 33u, 64u, 768u, 1u, 2u, USUAL, 0u) + check(t192_e1, 1u, 90u, 48u, 192u, 2u, 2u, USUAL, 0u);
    if (off) return 3;
    for (int kind = LARGE; kind <= EDGE; kind++) {
        off += check(t3072_e0, 0u, 33u, 48u, 1024u, 1u, 3u, kind, 0u) + check(t384_e0, 0u, 70u, 48u, 384u, 2u, 2u, kind, 0u);
        off += check(t192_e0, 0u, 100u, 48u, 192u, 2u, 2u, kind, 0u) + check(t3072_e1, 1u, 65u, 32u, 512u, 1u, 2u, kind, 0u);
    }
    if (off) return 4;
    raw = 1;
    off += check(b3072_e0, 0u, 17u, 512u, 3072u, 1u, 16u, USUAL, 0u);
    for (int i = 0; i < 10; i++) off += check(b3072_e0, 0u, rows[i], 48u, 192u, 1u << (i & 3), 2u, USUAL, 0u);
    for (int kind = LARGE; kind <= EDGE; kind++) off += check(b3072_e0, 0u, 70u, 32u, 512u, 2u, 1u, kind, 0u);
    off += check(b3072_e1, 1u, 100u, 48u, 1024u, 2u, 3u, USUAL, 0u) + check(b3072_e0, 0u, 33u, 32u, 512u, 1u, 2u, USUAL, 4u);
    // The staged tile gives equal bits, so both kernels agree.
    off += check(0, 0u, 100u, 256u, 1024u, 1u, 1u, USUAL, 0u) + check(0, 0u, 65u, 128u, 3072u, 1u, 1u, LARGE, 0u);
    raw = 0;
    if (off) return 6;
    // Odd addresses take the slow path.
    off += check(t3072_e0, 0u, 33u, 32u, 512u, 1u, 2u, USUAL, 4u) + check(t3072_e1, 1u, 65u, 32u, 512u, 1u, 2u, USUAL, 4u);
    // So do large scales. A bias counts there too.
    off += check(t384_e24, 24u, 33u, 32u, 768u, 1u, 2u, USUAL, 4u) + check(t384_e24, 24u, 65u, 32u, 384u, 1u, 2u, LARGE, 0u);
    return off ? 5 : 0;
}
#endif
"#;

fn unit(text: &str, name: &str) -> (String, String) {
    let at = text.find("#define INTEL_MM_ENTRY ").expect("an entry");
    let end = at + text[at..].find('\n').expect("a line");
    let head = format!("{}#define INTEL_MM_ENTRY {name}", &text[..at]);
    let shims = format!("#define INT4_BF16 INT4_BF16_{name}\n{CL_SHIM}{MM_CL_SHIM}{SHIM}");
    (name.into(), format!("{head}\n{shims}{}", &text[end + 1..]))
}

/// `text` with one weight read twice, then with halves swapped.
fn planted(text: &str, weight: &str, twice: &str) -> [(String, String); 2] {
    let swap = |from: &str, to: &str| {
        assert_eq!(text.matches(from).count(), 1, "{from}");
        text.replace(from, to)
    };
    let byte = swap(weight, twice);
    let [lo, hi] = [("", "lo"), ("16u + ", "hi")];
    let half = |(at, w): (&str, &str)| format!("{at}8u * (q & 1u), {w}, acc[q]");
    let mark = "@";
    assert!(!text.contains(mark), "the mark is part of the kernel");
    let order = swap(&half(lo), mark).replace(&half(hi), &half(lo));
    let order = order.replace(mark, &half(hi));
    [unit(&byte, "bad_byte"), unit(&order, "bad_order")]
}

/// Output forms of the parity runs. The first plants errors.
const OUTPUTS: [(bool, &str); 2] = [
    (
        false,
        "#define PLANTED 1\n#define Y_U uint\n#define Y_SH 16\n",
    ),
    (true, "#define Y_U ushort\n#define Y_SH 0\n"),
];

/// Runs the driver with `head` over units on the CPU.
fn run_driver(tag: &str, head: &str, units: &[(String, String)]) {
    let units: Vec<_> = units.iter().map(|(n, t)| (n.as_str(), t.clone())).collect();
    let driver = format!("{HOST_RT}{head}{MM_DPAS_RT}{DRIVER}");
    cpu_parity(tag, &units, &driver);
}

/// Register moves in full tiles, then the low tiles.
pub fn low_matches_plain() {
    if Command::new("clang").arg("--version").output().is_err() {
        return;
    }
    for (y_bf16, y) in OUTPUTS {
        let one = |name: &str, k, mode, feed| unit(&text(k, y_bf16, mode, feed), name);
        let mut units = vec![
            one("m3072_e0", 3072, 0, MOVED),
            one("m3072_e1", 3072, 1, LED),
        ];
        for (rows, mode) in [(32, 24), (16, 1)] {
            let [low, led, wide] = [MOVED, LED, WIDE].map(|feed| Feed { rows, ..feed });
            units.push(one(&format!("l{rows}_e0"), 3072, 0, low));
            units.push(one(&format!("l{rows}_e{mode}"), 3072, mode, led));
            units.push(one(&format!("w{rows}_e0"), 3072, 0, wide));
            units.extend([384, 192].map(|k| one(&format!("l{rows}_{k}"), k, 0, led)));
        }
        if !y_bf16 {
            let whole = text(3072, false, 0, MOVED);
            let [weight, twice] = [2, 1].map(|q| format!("F(7, E, {q}) LAST_PAIRS"));
            units.extend(planted(&whole, &weight, &twice));
        }
        let head = format!("#define LOW 1\n{y}");
        run_driver(&format!("low-{y_bf16}"), &head, &units);
    }
}

// Rounding to bf16 can hide a changed summation order.

/// Tall tiles equal a plain loop in f32 and bf16.
pub fn tall_matches_plain() {
    if Command::new("clang").arg("--version").output().is_err() {
        return;
    }
    for (y_bf16, y) in OUTPUTS {
        let packed = [
            (3072, 0),
            (3072, 1),
            (3072, 3),
            (384, 0),
            (384, 24),
            (192, 0),
            (192, 1),
        ]
        .map(|(k, mode)| (format!("t{k}_e{mode}"), text(k, y_bf16, mode, PACKED)));
        let wide = [0, 1].map(|mode| (format!("b3072_e{mode}"), text(3072, y_bf16, mode, WIDE)));
        let plan = lower_form([512, 512, 3072], "bf16", true, &["bf16_direct_min_m=0"]);
        assert!(steps(&plan)[0].entry.ends_with("_r64x128"));
        let mut old = text_of(&plan.steps[0]);
        if y_bf16 {
            old.insert_str(0, "#define Y_BF16 1\n");
        }
        let staged = [("old_e0".to_string(), old)];
        let texts = packed.iter().chain(&wide).chain(&staged);
        let mut units: Vec<_> = texts.map(|(name, text)| unit(text, name)).collect();
        if !y_bf16 {
            let whole = text(3072, false, 0, PACKED);
            let [weight, twice] = [1, 0].map(|i| format!("tall_pair(m2.s5, {i}u, c)"));
            units.extend(planted(&whole, &weight, &twice));
        }
        run_driver(&format!("mxfp8-tall-{y_bf16}"), y, &units);
    }
}
