//! OpenCL builtins and fibers in host C.

/// Runs the launches of one kernel text.
pub(super) const HOST_C: &str = r#"
#include <sys/mman.h>
#include <unistd.h>

typedef uint8_t uchar;
typedef uint16_t ushort;
typedef uint32_t uint;
typedef uint64_t ulong;
#define VEC(T, N) typedef T T##N __attribute__((ext_vector_type(N)));
VEC(char, 4) VEC(short, 4) VEC(short, 8) VEC(ushort, 8) VEC(int, 2) VEC(int, 8)
VEC(uint, 2) VEC(uint, 4) VEC(uint, 8) VEC(uint, 16) VEC(float, 4)

#define AS(R, T) static inline R as_##R(T v) { R r; memcpy(&r, &v, sizeof(r)); return r; }
AS(char4, uint) AS(short8, ushort8) AS(ushort8, short8) AS(int8, uint8)
#define as_uint(v) ((union { float f; uint u; }){ .f = (v) }).u
#define as_float(v) ((union { uint u; float f; }){ .u = (v) }).f
#define VLOAD(N)                                         \
    static inline uint##N vload##N(size_t at, const uint *p) { \
        uint##N r;                                       \
        memcpy(&r, p + N * at, sizeof(r));               \
        return r;                                        \
    }
VLOAD(8)
VLOAD(16)
static inline void vstore8(uint8 v, size_t at, uint *p) { memcpy(p + 8 * at, &v, sizeof(v)); }

#define global
#define local
#define private
#define kernel
#define intel_reqd_sub_group_size(n)
#define CLK_LOCAL_MEM_FENCE 0
#define min(a, b) ((a) < (b) ? (a) : (b))
#define fmax(a, b) fmaxf((a), (b))
#define fma(a, b, c) fmaf((a), (b), (c))
#define atomic_inc(p) ((void)(*(p) += 1u))
#define atomic_add(p, v) ((void)(*(p) += (v)))
#define mul_hi(a, b) ((uint)(((ulong)(a) * (ulong)(b)) >> 32u))
#define sub_sat(a, b) ((a) > (b) ? (a) - (b) : 0u)
#define clz(v) ((v) != 0u ? (uint)__builtin_clz(v) : 32u)

static void fail(const char *why) {
    fprintf(stderr, "%s\n", why);
    exit(3);
}

#define LANES 16u
#define MAX_T 1024
#define STACK (48 * 1024)
enum { RUNS, LANE_WAIT, GROUP_WAIT, DONE };
static ucontext_t g_ctx[MAX_T];
// Switches use `_setjmp`, as `swapcontext` makes a syscall each.
static jmp_buf g_main_jb, g_jb[MAX_T];
static int g_fresh[MAX_T], g_made[MAX_T], g_state[MAX_T];
static char g_stacks[MAX_T][STACK];
static uint g_wg, g_gid, g_tid;
static void (*g_fn)(void);
static uint g_u[MAX_T];
static short4 g_a[MAX_T];
static int8 g_b[MAX_T];

#define get_local_id(d) ((ulong)g_tid)
#define get_local_size(d) ((ulong)g_wg)
#define get_group_id(d) ((ulong)g_gid)
#define get_sub_group_id() (g_tid / LANES)
#define get_num_sub_groups() (g_wg / LANES)
#define get_sub_group_local_id() (g_tid % LANES)

static void fiber_yield(int state) {
    g_state[g_tid] = state;
    if (!_setjmp(g_jb[g_tid])) _longjmp(g_main_jb, 1);
}
#define barrier(flags) fiber_yield(GROUP_WAIT)

#define SG_OP(NAME, STEP)                                          \
    static uint NAME(uint v) {                                     \
        uint l = g_tid % LANES, r = 0u;                            \
        const uint *all = g_u + (g_tid - l);                       \
        g_u[g_tid] = v;                                            \
        fiber_yield(LANE_WAIT);                                    \
        for (uint i = 0u; i < LANES; i++) { uint x = all[i]; STEP } \
        fiber_yield(LANE_WAIT);                                    \
        return r;                                                  \
    }
SG_OP(sub_group_reduce_add, r += x; (void)l;)
SG_OP(sub_group_reduce_max, r = x > r ? x : r; (void)l;)
SG_OP(sub_group_scan_exclusive_add, r += i < l ? x : 0u;)

static void aligned(const void *p, uintptr_t by) {
    if (((uintptr_t)p % by) != 0u) fail("misaligned block access");
}
#define BLOCK_IO(SUF, T, V, N)                                                      \
    static V intel_sub_group_block_read##SUF(const T *p) {                          \
        aligned(p, 4u);                                                             \
        V r;                                                                        \
        for (uint i = 0u; i < N; i++) ((T *)&r)[i] = p[i * LANES + g_tid % LANES];  \
        return r;                                                                   \
    }                                                                               \
    static void intel_sub_group_block_write##SUF(T *p, V v) {                       \
        aligned(p, 16u);                                                            \
        for (uint i = 0u; i < N; i++) p[i * LANES + g_tid % LANES] = ((T *)&v)[i];  \
    }
BLOCK_IO(, uint, uint, 1u)
BLOCK_IO(2, uint, uint2, 2u)
BLOCK_IO(4, uint, uint4, 4u)
BLOCK_IO(8, uint, uint8, 8u)
BLOCK_IO(_us8, ushort, ushort8, 8u)

// Elements outside the surface read zero, as on the card.
static void intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
    void *base, int width, int height, int pitch, int2 at, uint *out) {
    aligned(base, 64u);
    if (width < 64 || pitch < width || pitch % 8 != 0 || height < 1) fail("bad 2D surface");
    int y = at.y + (int)(g_tid % LANES);
    for (int c = 0; c < 8; c++) {
        int x = 4 * (at.x + c);
        const char *from = (const char *)base + (size_t)y * (size_t)pitch + x;
        out[c] = (y < height && x < width) ? *(const uint *)from : 0u;
    }
}
static inline float bf(uint h) { return as_float(h << 16u); }
static float4 intel_sub_group_bf16_bf16_matrix_mad_k16(short4 a, int8 b, float4 acc) {
    const short4 *all = g_a + (g_tid - g_tid % LANES);
    g_a[g_tid] = a;
    fiber_yield(LANE_WAIT);
    for (uint m = 0u; m < 4u; m++) {
        float s = acc[m];
        for (uint p = 0u; p < 16u; p++) {
            uint pair = (uint)b[p / 2u];
            s += bf((ushort)all[p][m]) * bf((p % 2u) != 0u ? pair >> 16u : pair & 0xFFFFu);
        }
        acc[m] = s;
    }
    fiber_yield(LANE_WAIT);
    return acc;
}

static void fiber_entry(void) {
    g_fn();
    g_state[g_tid] = DONE;
    _longjmp(g_main_jb, 1);
}
static void fiber_enter(uint t) {
    g_tid = t;
    if (_setjmp(g_main_jb)) return;
    if (g_fresh[t]) {
        g_fresh[t] = 0;
        setcontext(&g_ctx[t]);
    }
    _longjmp(g_jb[t], 1);
}
static void fiber_make(uint t) {
    g_state[t] = RUNS;
    if (!g_made[t]) {
        getcontext(&g_ctx[t]);
        g_made[t] = 1;
    }
    g_ctx[t].uc_stack.ss_sp = g_stacks[t];
    g_ctx[t].uc_stack.ss_size = STACK;
    g_ctx[t].uc_link = NULL;
    makecontext(&g_ctx[t], fiber_entry, 0);
    g_fresh[t] = 1;
}
static uint count_in(uint from, uint to, int state) {
    uint n = 0u;
    for (uint t = from; t < to; t++) n += g_state[t] == state;
    return n;
}
// A subgroup runs to its next barrier, so races show.
static void run_subgroup(uint from) {
    uint waits = LANES;
    while (waits == LANES) {
        for (uint t = from; t < from + LANES; t++) {
            if (g_state[t] == RUNS) fiber_enter(t);
        }
        waits = count_in(from, from + LANES, LANE_WAIT);
        if (waits != 0u && waits != LANES) fail("lanes diverge at a subgroup call");
        for (uint t = from; waits != 0u && t < from + LANES; t++) g_state[t] = RUNS;
    }
}
static void run_group(void (*fn)(void), uint wg, uint gid) {
    g_fn = fn;
    g_wg = wg;
    g_gid = gid;
    for (uint t = 0u; t < wg; t++) fiber_make(t);
    while (count_in(0u, wg, DONE) != wg) {
        for (uint t = 0u; t < wg; t += LANES) run_subgroup(t);
        uint held = count_in(0u, wg, GROUP_WAIT);
        if (held != 0u && held != wg) fail("a barrier not all threads reach");
        for (uint t = 0u; held != 0u && t < wg; t++) g_state[t] = RUNS;
    }
}

// Rows that looked below their bound, if counted.
#define MAX_G 4096
static uint g_looks[MAX_G];

#include "dsa.kernel"

#define BUFFERS 9
#define INPUTS 7
#define TABLE 8
#define NUMBERS 14
static void *g_buf[BUFFERS];
static uint g_num[NUMBERS];
static void call_pick(void) {
    dsa_pick(g_buf[0], g_buf[1], g_buf[2], g_buf[3], g_buf[4], g_buf[5], g_buf[6], g_buf[7],
             g_buf[8], g_num[0], g_num[1], g_num[2], g_num[3], g_num[4], g_num[5], g_num[6], g_num[7],
             g_num[8], g_num[9], g_num[10], g_num[11], g_num[12], g_num[13]);
}
// Each buffer ends at a page that faults.
static char *guarded(size_t bytes) {
    size_t page = (size_t)sysconf(_SC_PAGESIZE), room = (bytes + page - 1u) / page * page;
    char *at = mmap(NULL, room + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (at == MAP_FAILED || mprotect(at + room, page, PROT_NONE) != 0) fail("mmap");
    // Stale contents rank above every score.
    memset(at, 0xFF, room);
    return at + (room - bytes);
}
static uint next(FILE *run) {
    uint v = 0u;
    if (fscanf(run, "%u", &v) != 1) fail("short run file");
    return v;
}
static FILE *open_buffer(int id, const char *mode) {
    char name[32];
    snprintf(name, sizeof(name), "b%d.bin", id);
    return fopen(name, mode);
}
static FILE *given(int id) {
    // A test may bring its own table.
    if (id == TABLE) return fopen("table.bin", "rb");
    return id < INPUTS ? open_buffer(id, "rb") : NULL;
}
// Every size, then groups, threads and numbers per launch.
int main(void) {
    FILE *run = fopen("run.txt", "r");
    if (!run) fail("no run file");
    size_t bytes[BUFFERS];
    for (int i = 0; i < BUFFERS; i++) {
        bytes[i] = next(run);
        g_buf[i] = guarded(bytes[i]);
        FILE *f = given(i);
        if (f && fread(g_buf[i], 1u, bytes[i], f) != bytes[i]) fail("short buffer file");
        if (f) fclose(f);
    }
    uint groups = 0u;
    while (fscanf(run, "%u", &groups) == 1) {
        uint wg = next(run);
        for (int i = 0; i < NUMBERS; i++) g_num[i] = next(run);
        for (uint g = groups; g-- > 0u;) run_group(call_pick, wg, g);
    }
    for (int i = INPUTS; i < BUFFERS; i++) {
        FILE *f = open_buffer(i, "wb");
        if (!f || fwrite(g_buf[i], 1u, bytes[i], f) != bytes[i]) fail("no result file");
        fclose(f);
    }
    fwrite(g_looks, sizeof(uint), MAX_G, stdout);
    return 0;
}
"#;
