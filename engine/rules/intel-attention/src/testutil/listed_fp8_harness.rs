//! Runs the FP8 listed attention kernels as host C.

use std::process::Command;
use tessera_graph::{Bf16, E4M3};
use tessera_testkit::{FIBER_C_HEAD, Noise, Scratch, brace_vectors};

use crate::LISTED_WIDTH as WIDTH;

/// One launch to draw inputs for.
#[derive(Clone, Debug)]
pub struct Case {
    pub slots: Vec<u32>,
    pub positions: Vec<u32>,
    pub keys: usize,
    pub heads: usize,
    pub kv_heads: usize,
    /// Listed keys of a row. None attends every seen key.
    pub picks: Option<usize>,
    /// Keys per page. Zero keeps rows dense.
    pub page: usize,
    /// Draws every FP8 code, not only values below one.
    pub extreme: bool,
    pub q_bf16: bool,
    pub seed: u64,
}

/// Every launch input.
#[derive(Clone, Debug)]
pub struct Inputs {
    pub rows: usize,
    pub queries: usize,
    pub seqs: usize,
    /// Keys a slot keeps, and the first ones attended.
    pub context: usize,
    pub keys: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub picks: usize,
    pub ragged: bool,
    pub from_list: bool,
    pub ranked: bool,
    /// Keys attended before and after a row's own.
    pub window: [u32; 2],
    pub page: usize,
    pub scale: f32,
    pub q_bf16: bool,
    pub q: Vec<f32>,
    /// Device and host pools of FP8 rows.
    pub k: [Vec<u8>; 2],
    pub v: [Vec<u8>; 2],
    pub ids: Vec<u32>,
    pub slots: Vec<u32>,
    pub positions: Vec<u32>,
    pub table: Vec<u32>,
}

/// A row's list: sorted, shuffled or short.
fn list(r: &mut Noise, row: usize, position: u32, picks: usize, keys: usize) -> Vec<u32> {
    let seen = position + 1;
    let mut ids: Vec<u32> = match row % 4 {
        // Sorted, every key when the list can hold them.
        0 => {
            let step = (seen as usize).div_ceil(picks) as u32;
            (0..seen).step_by(step as usize).take(picks).collect()
        }
        // Any order, repeats and unseen keys.
        1 | 2 => (0..picks).map(|_| r.word() % (seen + 9)).collect(),
        // Short.
        _ => (0..3).map(|_| r.word() % seen).collect(),
    };
    // Spare entries hold the whole width.
    ids.resize(picks, keys as u32);
    ids
}

/// The two pools' bytes, and a page's place in them.
fn pools(r: &mut Noise, c: &Case, seqs: usize) -> ([[Vec<u8>; 2]; 2], Vec<u32>) {
    let page = if c.page == 0 { c.keys } else { c.page };
    let pages = seqs * c.keys / page;
    // Page zero of a paged pool is never mapped.
    let mut next = [u32::from(c.page > 0); 2];
    let mut table: Vec<u32> = (0..pages as u32).collect();
    if c.page > 0 {
        for at in (1..pages).rev() {
            table.swap(at, r.word() as usize % (at + 1));
        }
        for t in &mut table {
            let tier = u32::from(*t % 4 == 1);
            *t = (tier << 30) | next[tier as usize];
            next[tier as usize] += 1;
        }
    } else {
        next[0] = pages as u32;
    }
    let spare = usize::from(c.page > 0) * page * c.kv_heads * WIDTH;
    let kv = [(); 2].map(|()| {
        next.map(|n| {
            // Unmapped rows hold codes that are not numbers.
            let mut bytes = vec![0x7f; n as usize * page * c.kv_heads * WIDTH];
            bytes[spare..].fill_with(|| code(r, c.extreme));
            bytes
        })
    });
    (kv, table)
}

/// A finite FP8 code.
fn code(r: &mut Noise, extreme: bool) -> u8 {
    if !extreme {
        return E4M3::from(r.draw()).0;
    }
    let b = r.word() as u8;
    // Codes 0x7f and 0xff are not numbers.
    if b & 0x7f == 0x7f { b ^ 1 } else { b }
}

impl Case {
    pub fn inputs(&self) -> Inputs {
        let mut r = Noise(self.seed);
        let rows = self.positions.len();
        let seqs = self.slots.iter().max().map_or(1, |s| *s as usize + 1);
        let picks = self.picks.unwrap_or(self.keys);
        let ids = match self.picks {
            Some(n) => (0..rows)
                .flat_map(|row| list(&mut r, row, self.positions[row], n, self.keys))
                .collect(),
            None => Vec::new(),
        };
        let ([k, v], table) = pools(&mut r, self, seqs);
        let gain = if self.extreme { 1.0 } else { 8.0 };
        let q = (0..rows * self.heads * WIDTH)
            .map(|_| r.draw() * gain)
            .map(|x| {
                if self.q_bf16 {
                    f32::from(Bf16::from(x))
                } else {
                    x
                }
            })
            .collect();
        Inputs {
            rows,
            queries: 1,
            seqs,
            context: self.keys,
            keys: self.keys,
            heads: self.heads,
            kv_heads: self.kv_heads,
            picks,
            ragged: true,
            from_list: self.picks.is_some(),
            ranked: false,
            window: [u32::MAX, 0],
            page: self.page,
            scale: if self.extreme { 0.002 } else { 0.0625 },
            q_bf16: self.q_bf16,
            q,
            k,
            v,
            ids,
            slots: self.slots.clone(),
            positions: self.positions.clone(),
            table,
        }
    }
}

impl Inputs {
    /// A pool pair decoded to `[seqs, keys, kv_heads, width]`.
    pub fn stored(&self, pools: &[Vec<u8>; 2]) -> Vec<f32> {
        let bytes = self.dense(pools);
        bytes.iter().map(|b| f32::from(E4M3(*b))).collect()
    }

    /// The pool pair's rows in slot and key order.
    pub fn dense(&self, pools: &[Vec<u8>; 2]) -> Vec<u8> {
        let run = self.kv_heads * WIDTH;
        let mut out = Vec::with_capacity(self.seqs * self.context * run);
        for at in 0..self.seqs * self.context {
            let (tier, row) = at.checked_div(self.page).map_or((0, at), |p| {
                let ent = self.table[p] as usize;
                (ent >> 30, (ent & 0x3fff_ffff) * self.page + at % self.page)
            });
            out.extend(&pools[tier][row * run..][..run]);
        }
        out
    }

    /// The launch of some of these rows, in that order.
    pub fn rows(&self, rows: &[usize]) -> Self {
        fn take<X: Copy>(x: &[X], rows: &[usize], of: usize) -> Vec<X> {
            let n = x.len() / of;
            rows.iter()
                .flat_map(|r| &x[r * n..][..n])
                .copied()
                .collect()
        }
        Self {
            rows: rows.len(),
            q: take(&self.q, rows, self.rows),
            ids: take(&self.ids, rows, self.rows),
            slots: take(&self.slots, rows, self.rows),
            positions: take(&self.positions, rows, self.rows),
            ..self.clone()
        }
    }

    /// The launch of `heads` heads from `first` on.
    pub fn heads(&self, first: usize, heads: usize) -> Self {
        let run = self.heads * WIDTH;
        let part = |r: &[f32]| r[first * WIDTH..][..heads * WIDTH].to_vec();
        Self {
            heads,
            q: self.q.chunks(run).flat_map(part).collect(),
            ..self.clone()
        }
    }
}

/// The kernels of one binary.
#[derive(Clone, Copy, Debug)]
pub struct Build {
    pub share: usize,
    pub splits: usize,
    /// Prompt blocks per thread. Zero builds split and merge.
    pub blocks: usize,
    /// Blocks per round of the DPAS prompt form, or zero.
    pub near: usize,
    pub paged: bool,
    pub q_bf16: bool,
    pub out_bf16: bool,
    /// Split threads take keys in list order.
    pub order: bool,
    /// Rounds of 128 keys per split.
    pub rounds: usize,
}

const SHIM_C: &str = r#"
typedef uint8_t uchar;
typedef uint16_t ushort;
typedef uint32_t uint;
typedef uint64_t ulong;
typedef int8_t char4 __attribute__((ext_vector_type(4)));
typedef ushort ushort4 __attribute__((ext_vector_type(4)));
typedef uint uint4 __attribute__((ext_vector_type(4)));
typedef uint uint8 __attribute__((ext_vector_type(8)));
typedef float float4 __attribute__((ext_vector_type(4)));
typedef int int2 __attribute__((ext_vector_type(2)));
typedef uint uint2 __attribute__((ext_vector_type(2)));
typedef int int8 __attribute__((ext_vector_type(8)));
typedef short short8 __attribute__((ext_vector_type(8)));
typedef ushort ushort8 __attribute__((ext_vector_type(8)));
typedef float float8 __attribute__((ext_vector_type(8)));

#define AS(R, T) static inline R as_##R(T v) { R r; memcpy(&r, &v, sizeof(r)); return r; }
AS(int8, uint8) AS(short8, ushort8) AS(uint8, float8) AS(uint2, ulong) AS(ulong, uint2)
static inline uint as_uint(float f) { uint u; memcpy(&u, &f, 4); return u; }
static inline float as_float(uint u) { float f; memcpy(&f, &u, 4); return f; }
static inline char4 as_char4(uint u) { char4 r; memcpy(&r, &u, 4); return r; }
static inline uint4 as_uint4(float4 x) { uint4 r; memcpy(&r, &x, 16); return r; }
static inline float4 as_float4(uint4 x) { float4 r; memcpy(&r, &x, 16); return r; }
#define convert_int(x) ((int)(x))
#define fma(a, b, c) fmaf((a), (b), (c))
#define fmax(a, b) fmaxf((a), (b))
#define exp(x) expf(x)
#define prefetch(p, n) ((void)(p))
#define global
#define local
#define kernel
#define reqd_work_group_size(x, y, z)
#define intel_reqd_sub_group_size(n)
#define CLK_LOCAL_MEM_FENCE 0

static inline uint8 vload8_u(size_t at, const uint *p) {
    uint8 r; memcpy(&r, p + at * 8u, sizeof(r)); return r;
}
static inline ushort8 vload8_us(size_t at, const ushort *p) {
    ushort8 r; memcpy(&r, p + at * 8u, sizeof(r)); return r;
}
#define vload8(at, p) _Generic((p), \
    const ushort *: vload8_us, ushort *: vload8_us, default: vload8_u)((at), (p))
static inline void vstore8(uint8 x, size_t at, uint *p) { memcpy(p + at * 8u, &x, sizeof(x)); }
static inline float4 vload4(size_t at, const float *p) {
    float4 r; memcpy(&r, p + at * 4u, sizeof(r)); return r;
}
static inline void vstore4_f(float4 x, size_t at, float *p) { memcpy(p + at * 4u, &x, sizeof(x)); }
static inline void vstore4_us(ushort4 x, size_t at, ushort *p) { memcpy(p + at * 4u, &x, sizeof(x)); }
#define vstore4(x, at, p) _Generic((p), float *: vstore4_f, ushort *: vstore4_us)((x), (at), (p))

#define MAX_T 256
#define STACK (256 * 1024)
static ucontext_t g_ctx[MAX_T];
static jmp_buf g_jb[MAX_T], g_main;
static char g_stack[MAX_T][STACK];
static bool g_started[MAX_T];
static uint g_tid, g_size, g_group, g_op[MAX_T];
static void (*g_fn)(void);
static union { uint u; float f; ulong l; } g_slot[2][MAX_T];

static inline uint get_local_id(uint d) { return d == 0u ? g_tid : 0u; }
static inline uint get_group_id(uint d) { return d == 0u ? g_group : 0u; }
static inline uint get_sub_group_id(void) { return g_tid >> 4u; }
static inline uint get_sub_group_local_id(void) { return g_tid & 15u; }

static void enter(uint t) {
    g_tid = t;
    if (g_started[t]) _longjmp(g_jb[t], 1);
    g_started[t] = true;
    setcontext(&g_ctx[t]);
}
// Lanes take turns, so all have arrived once one resumes.
static void hand_to(uint next) {
    uint self = g_tid;
    if (_setjmp(g_jb[self]) == 0) enter(next);
    g_tid = self;
}
static void lanes_meet(void) { hand_to((g_tid & ~15u) | ((g_tid + 1u) & 15u)); }
static void barrier(int flags) { (void)flags; hand_to((g_tid + 1u) % g_size); }
static void fiber(void) {
    g_fn();
    if (g_tid + 1u == g_size) _longjmp(g_main, 1);
    enter(g_tid + 1u);
}
static void run_groups(void (*fn)(void), uint size, uint groups) {
    g_fn = fn;
    g_size = size;
    for (volatile uint g = 0u; g < groups; g++) {
        g_group = g;
        for (uint t = 0u; t < size; t++) {
            getcontext(&g_ctx[t]);
            g_ctx[t].uc_stack.ss_sp = g_stack[t];
            g_ctx[t].uc_stack.ss_size = STACK;
            g_ctx[t].uc_link = NULL;
            makecontext(&g_ctx[t], fiber, 0);
            g_started[t] = false;
            g_op[t] = 0u;
        }
        if (_setjmp(g_main) == 0) enter(0u);
    }
}

#define MEET(field, x) \
    uint bank = g_op[g_tid]++ & 1u; \
    uint first = g_tid & ~15u; \
    g_slot[bank][g_tid].field = (x); \
    lanes_meet();
static uint cast_u(uint x, uint from) { MEET(u, x) return g_slot[bank][first + from].u; }
static float cast_f(float x, uint from) { MEET(f, x) return g_slot[bank][first + from].f; }
static ulong cast_l(ulong x, uint from) { MEET(l, x) return g_slot[bank][first + from].l; }
static uint add_u(uint x) {
    MEET(u, x)
    uint s = 0u;
    for (uint i = 0u; i < 16u; i++) s += g_slot[bank][first + i].u;
    return s;
}
static float add_f(float x) {
    MEET(f, x)
    float s[16];
    for (uint i = 0u; i < 16u; i++) s[i] = g_slot[bank][first + i].f;
    for (uint n = 8u; n > 0u; n >>= 1u) for (uint i = 0u; i < n; i++) s[i] += s[i + n];
    return s[0];
}
static float sub_group_reduce_max(float x) {
    MEET(f, x)
    float m = -INFINITY;
    for (uint i = 0u; i < 16u; i++) m = fmaxf(m, g_slot[bank][first + i].f);
    return m;
}
static bool sub_group_any(bool x) { return add_u(x ? 1u : 0u) != 0u; }
#define sub_group_broadcast(x, from) _Generic((x), float: cast_f, ulong: cast_l, default: cast_u)((x), (from))
#define sub_group_reduce_add(x) _Generic((x), float: add_f, default: add_u)(x)

static uint8 intel_sub_group_block_read8(const uint *p) {
    uint8 r; for (uint i = 0u; i < 8u; i++) r[i] = p[i * 16u + (g_tid & 15u)]; return r;
}
static uint4 intel_sub_group_block_read4(const uint *p) {
    uint4 r; for (uint i = 0u; i < 4u; i++) r[i] = p[i * 16u + (g_tid & 15u)]; return r;
}
static uint2 intel_sub_group_block_read2(const uint *p) {
    uint2 r; for (uint i = 0u; i < 2u; i++) r[i] = p[i * 16u + (g_tid & 15u)]; return r;
}
static uint intel_sub_group_block_read(const uint *p) { return p[g_tid & 15u]; }
static void intel_sub_group_block_write(uint *p, uint x) { p[g_tid & 15u] = x; }
static void intel_sub_group_block_write2(uint *p, uint2 x) {
    for (uint i = 0u; i < 2u; i++) p[i * 16u + (g_tid & 15u)] = x[i];
}
static void intel_sub_group_block_write8(uint *p, uint8 x) {
    for (uint i = 0u; i < 8u; i++) p[i * 16u + (g_tid & 15u)] = x[i];
}
static void intel_sub_group_block_write4(uint *p, uint4 x) {
    for (uint i = 0u; i < 4u; i++) p[i * 16u + (g_tid & 15u)] = x[i];
}
static void intel_sub_group_block_write_us4(ushort *p, ushort4 x) {
    for (uint i = 0u; i < 4u; i++) p[i * 16u + (g_tid & 15u)] = x[i];
}
#define sub_group_barrier(flags) lanes_meet()

// The rules of the 2D block extension, plus no overhang.
static void intel_sub_group_2d_block_read_16b_16r16x2c(
    void *b, int w, int h, int p, int2 c, ushort *d) {
    if (((uintptr_t)b & 63u) || w < 64 || (w & 3) || p < w || (p & 15) || c.x < 0 || c.y < 0
        || c.x * 2 + 64 > w || c.y + 16 > h) exit(4);
    const ushort *from = (const ushort *)((const char *)b + (size_t)c.y * (size_t)p) + c.x;
    for (int r = 0; r < 32; r++) d[r] = from[(r % 16) * (p / 2) + (r / 16) * 16 + (int)(g_tid & 15u)];
}
static short8 g_a[2][MAX_T];
static float8 intel_sub_group_bf16_bf16_matrix_mad_k16(short8 a, int8 b, float8 acc) {
    uint bank = g_op[g_tid]++ & 1u;
    uint first = g_tid & ~15u;
    g_a[bank][g_tid] = a;
    lanes_meet();
    for (uint m = 0u; m < 8u; m++) {
        float s = acc[m];
        for (uint i = 0u; i < 16u; i++) {
            uint pair = (uint)b[i / 2u];
            float x = as_float((uint)(ushort)g_a[bank][first + i][m] << 16u);
            s += x * as_float((i % 2u) != 0u ? pair & 0xffff0000u : pair << 16u);
        }
        acc[m] = s;
    }
    return acc;
}
"#;

const DRIVER_C: &str = r#"
enum { UNITS, QUERIES, KEYS, HEADS, KV_HEADS, PICKS, RAGGED, LISTS, BEFORE, AFTER, KEPT, SHIFT, MASK, SCALE, OUT, SIZES };
static uint g_n[SIZES];
static uint *g_in[10];
static uint *g_out;
static float *g_parts;

#if LF_PAGED
#define PAGES g_in[2], g_in[4], g_in[8],
#else
#define PAGES
#endif
#define CALL(entry, out) entry(g_in[0], g_in[1], g_in[3], g_in[5], g_in[6], g_in[7], PAGES out, \
    as_float(g_n[SCALE]), g_n[UNITS], g_n[QUERIES], g_n[KEYS], g_n[HEADS], g_n[KV_HEADS], \
    g_n[PICKS], g_n[RAGGED], g_n[LISTS], g_n[BEFORE], g_n[AFTER], g_n[KEPT], g_n[SHIFT], g_n[MASK])
#ifdef HOST_FILL
static void fill(void) { CALL(lf_fill, (uchar *)g_out); }
#else
static void split(void) { CALL(lf_split, g_parts); }
static void merge(void) { lf_merge((const uint *)g_parts, (uchar *)g_out, g_n[UNITS]); }
#endif

int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "rb");
    if (argc != 3 || f == NULL || fread(g_n, 4, SIZES, f) != SIZES) return 2;
    for (uint i = 0u; i < 9u; i++) {
        uint words = 0u;
        if (fread(&words, 4, 1, f) != 1) return 2;
        g_in[i] = aligned_alloc(64, (words * 4u + 127u) & ~63u);
        if (fread(g_in[i], 4, words, f) != words) return 2;
    }
    fclose(f);
    // Guard words catch writes past the end.
    g_out = malloc(g_n[OUT] * 4u + 64u);
    memset(g_out, 0xa5, g_n[OUT] * 4u + 64u);
#ifdef HOST_FILL
    run_groups(fill, 128u, g_n[UNITS]);
#else
    size_t parts = (size_t)g_n[UNITS] * LF_SHARE * (32u + LF_SPLITS * 256u);
    g_parts = aligned_alloc(64, parts * 4u);
    memset(g_parts, 0xff, parts * 4u);
    run_groups(split, 128u, g_n[UNITS] * LF_SPLITS);
    run_groups(merge, LF_SHARE * 64u, g_n[UNITS]);
#endif
    for (uint i = 0u; i < 16u; i++) if (g_out[g_n[OUT] + i] != 0xa5a5a5a5u) return 3;
    f = fopen(argv[2], "wb");
    return f == NULL || fwrite(g_out, 4, g_n[OUT], f) != g_n[OUT] || fclose(f) != 0;
}
"#;

/// Host C keeps local arrays in static memory.
fn adapt(kernel: &str) -> String {
    let lines: Vec<String> = kernel
        .lines()
        .map(|l| match l.trim_start() {
            t if t.starts_with("local ") && !t.split('[').next().unwrap_or(t).contains('*') => {
                l.replacen("local ", "static ", 1)
            }
            _ => l.to_string(),
        })
        .collect();
    let vectors = ["float4", "uint4", "ushort4", "float8", "int2"];
    brace_vectors(&lines.join("\n"), &vectors)
}

/// One compiled host binary, in its own directory.
pub struct Host {
    dir: Scratch,
    build: Build,
}

impl Host {
    /// Compiles `kernel` for `build`. None without clang.
    pub fn new(build: Build, kernel: &str, tag: &str) -> Option<Self> {
        Command::new("clang").arg("--version").output().ok()?;
        let dir = Scratch::new(&format!("listed-fp8-{tag}"));
        let common = format!(
            "#define LF_SHARE {}u\n#define LF_SPLITS {}u\n#define LF_BLOCKS {}u\n\
             #define LF_PAGED {}\n#define LF_QBF {}\n#define LF_QWORDS {}u\n#define LF_OBF {}\n\
             #define LT_NEAR {}u\n#define LF_ORDER {}\n#define LF_ROUNDS {}u\n",
            build.share,
            build.splits,
            build.blocks,
            u8::from(build.paged),
            u8::from(build.q_bf16),
            if build.q_bf16 { 128 } else { 256 },
            u8::from(build.out_bf16),
            build.near,
            u8::from(build.order),
            build.rounds.max(1),
        );
        let entries = if build.near > 0 {
            "#define HOST_FILL 1\n#define LF_BUILD_TILES 1\n#define LF_ENTRY lf_fill\n#include \"k.cl\"\n"
        } else if build.blocks > 0 {
            "#define HOST_FILL 1\n#define LF_BUILD_FILL 1\n#define LF_ENTRY lf_fill\n#include \"k.cl\"\n"
        } else {
            "#define LF_BUILD_SPLIT 1\n#define LF_BUILD_MERGE 1\n#include \"k.cl\"\n"
        };
        let mut text = adapt(kernel);
        if build.blocks == 0 && build.near == 0 {
            // Both entries share one file here.
            text = text.replacen(
                "kernel void LF_ENTRY(LF_READS",
                "kernel void lf_split(LF_READS",
                1,
            );
            text = text.replacen(
                "kernel void LF_ENTRY(global",
                "kernel void lf_merge(global",
                1,
            );
        }
        std::fs::write(dir.join("k.cl"), text).unwrap();
        let c = format!("#define _GNU_SOURCE\n{FIBER_C_HEAD}{SHIM_C}{common}{entries}{DRIVER_C}");
        std::fs::write(dir.join("host.c"), c).unwrap();
        let out = Command::new("clang")
            .args([
                "-O2",
                "-march=native",
                "-ffp-contract=off",
                "-Werror=unused-value",
            ])
            .args(["-Wno-unknown-pragmas", "-Wno-unknown-attributes", "-I"])
            .arg(&*dir)
            .arg(dir.join("host.c"))
            .args(["-lm", "-o"])
            .arg(dir.join("host"))
            .output()
            .unwrap();
        let log = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "clang failed:\n{log}");
        Some(Self { dir, build })
    }

    /// Runs one launch and returns its output bytes.
    pub fn run(&self, i: &Inputs) -> Vec<u8> {
        let b = &self.build;
        let elem = if b.out_bf16 { 2 } else { 4 };
        let page = i.page.max(1);
        let sizes = [
            i.rows * i.heads / b.share,
            i.queries,
            i.keys,
            i.heads,
            i.kv_heads,
            i.picks,
            usize::from(i.ragged),
            usize::from(i.from_list) + usize::from(i.ranked),
            i.window[0] as usize,
            i.window[1] as usize,
            i.context / page,
            page.trailing_zeros() as usize,
            page - 1,
            i.scale.to_bits() as usize,
            i.rows * i.heads * WIDTH * elem / 4,
        ];
        let words = |w: &[u32]| -> Vec<u8> { w.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let q: Vec<u8> = if b.q_bf16 {
            i.q.iter()
                .flat_map(|x| Bf16::from(*x).0.to_le_bytes())
                .collect()
        } else {
            i.q.iter().flat_map(|x| x.to_le_bytes()).collect()
        };
        let parts = [
            &q,
            &i.k[0],
            &i.k[1],
            &i.v[0],
            &i.v[1],
            &words(&i.ids),
            &words(&i.slots),
            &words(&i.positions),
            &words(&i.table),
        ];
        let mut blob: Vec<u8> = sizes
            .iter()
            .flat_map(|w| (*w as u32).to_le_bytes())
            .collect();
        for p in parts {
            blob.extend((p.len() as u32 / 4).to_le_bytes());
            blob.extend(p);
        }
        let (input, output) = (self.dir.join("in"), self.dir.join("out"));
        std::fs::write(&input, blob).unwrap();
        let ran = Command::new(self.dir.join("host"))
            .arg(&input)
            .arg(&output)
            .output()
            .unwrap();
        assert!(ran.status.success(), "host run failed: {:?}", ran.status);
        std::fs::read(&output).unwrap()
    }
}
