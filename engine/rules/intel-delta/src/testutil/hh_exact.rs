//! Error and row-set tests for additions of four rows.

use tessera_lower::{Keeping, Plan, Slot};
use tessera_testkit::x_pair_of;

use super::hh_decode::{Units, add_text, base_spec, driver_globals, key_from_spec, run_units};
use super::{CL_SHIM, DeltaRefSpec, slot_readable};
use crate::hh_four::{FOURS, GATHER, RunText, SCAN, chunk_floats};

/// Fewest rows of a slot with carries in the text.
const MANY: usize = 64;

/// Slots of every launch here.
const SLOTS: usize = 3;

/// Two heads of 16 columns. `io` tells what is BF16.
fn spec(steps: usize, io: u8) -> DeltaRefSpec {
    DeltaRefSpec {
        heads: 2,
        kv_heads: 2,
        ..base_spec(128, 16, steps, io, true)
    }
}

/// The text that adds a slot's rows by four.
pub(super) fn fours_text(sp: &DeltaRefSpec, seqs: usize) -> RunText {
    RunText {
        scan: false,
        seqs,
        steps: sp.householder,
        heads: sp.heads,
        kv_heads: sp.kv_heads,
        width: sp.width,
        io_flags: sp.io_flags,
        norms: [sp.q_norm, sp.k_norm],
        rounds: [[true; 2]; 2],
        bits: [sp.scale, sp.q_eps, sp.q_scale, sp.k_eps, sp.k_scale].map(f32::to_bits),
        carry: MANY,
    }
}

/// Every row's vectors after the gathering's norms, in order.
const VECTORS: &str = "
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 1, 1)))
kernel void probe_vectors(global const void *q, global const void *k, global float *to) {
    uint kh = get_group_id(0), row = get_group_id(1);
    float8 w[HHR_VECS];
    hhf_vectors(q, k, row, kh, w);
    for (uint m = 0u; m < HHR_VECS; m++) {
        ulong at = ((ulong)(row * HHR_KV + kh) * HHR_VECS + m) * HHR_DK;
        intel_sub_group_block_write8((global uint *)(to + at), as_uint8(w[m]));
    }
}
";

/// Functions of the host for walks from a counter.
const COUNTER: &str = "
extern uint idl_host_groups(void);
extern uint idl_host_take(volatile global uint *at);
static inline uint get_num_groups(uint d) { (void)d; return idl_host_groups(); }
static inline uint atomic_inc(volatile global uint *at) { return idl_host_take(at); }
static inline uint atomic_xchg(volatile global uint *at, uint v) { return __atomic_exchange_n(at, v, __ATOMIC_RELAXED); }
extern void idl_host_fetch(const uint *at);
#define intel_sub_group_block_prefetch_ui(at) idl_host_fetch(at)
";

/// Random inputs, every form's launches, and the F64 recurrence.
const DRIVER: &str = r#"
enum { KEY = 128, HEADS = 2, WIDE = 16, SEQS = 3, MOST = 2048 };
#define CELLS (SEQS * HEADS * KEY * WIDE)
#define OUTS (HEADS * WIDE)
static ushort q[MOST * HEADS * KEY], k[MOST * HEADS * 3 * KEY], v[MOST * HEADS * 3 * WIDE];
static ushort d[MOST * HEADS], beta[MOST * HEADS * 3];
static uint slots[MOST], places[MOST];
static uint64_t g_seed = 1;
static double unit(void) {
    uint64_t z = (g_seed += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return (double)((z ^ (z >> 31)) >> 11) * 0x1p-53;
}
static double normal(void) { return sqrt(-2.0 * log(1.0 - unit())) * cos(6.283185307179586 * unit()); }
static ushort bf(double x) {
    float f = (float)x;
    uint b;
    memcpy(&b, &f, 4);
    return (ushort)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}
static float wide(ushort h) { return idl_bf2f_h(h); }

// Every row's inputs: decays by `fade`, gates around `at`.
static void fill(uint64_t seed, double (*fade)(int row, int head), double at) {
    g_seed = seed;
    for (int i = 0; i < MOST * HEADS * KEY; i++) q[i] = bf(normal());
    for (int i = 0; i < MOST * HEADS * 3 * KEY; i++) k[i] = bf(normal());
    for (int i = 0; i < MOST * HEADS * 3 * WIDE; i++) v[i] = bf(normal());
    for (int i = 0; i < MOST * HEADS * 3; i++) beta[i] = bf(1.0 / (1.0 + exp(-(at + normal()))));
    for (int r = 0; r < MOST; r++) for (int h = 0; h < HEADS; h++) d[r * HEADS + h] = bf(fade(r, h));
}

// Every branch: near the cut, gone at once, none, growth.
static double mixed(int r, int h) {
    static const double g[] = {-1e-3, -0.6875, -0.69, -0.02, -0.5, -2.0, -1e-6, 0.0, -0.3, -100.0, -9038.0, 1e-3};
    return g[(r * 5 + h * 3 + r / 12) % 12];
}

// Each group but the last takes one turn, or none.
static uint g_groups = 2u, g_greedy, g_left;
uint idl_host_groups(void) { return g_groups; }
uint idl_host_take(volatile uint *at) {
    static uint group = ~0u, turns;
    turns = group == idl_gx ? turns + 1u : 0u;
    group = idl_gx;
    return turns && !g_greedy && group + 1u < g_groups ? 0x7fffffffu : (*at)++;
}
// How often each thread fetches the longest slot's last chunk.
static const float *g_watch;
static uint g_fetches;
void idl_host_fetch(const uint *at) {
    if ((const float *)at == g_watch) __atomic_fetch_add(&g_fetches, 1u, __ATOMIC_RELAXED);
}
static void watch(void) {
    const uint *head = g_table + g_table[4] * 8u;
    size_t chunk = head[0] + head[1] - 1u, values = HEADS * 32 * KEY + 256;
    g_watch = g_in + chunk * CHUNK + values;
    g_fetches = 0u;
}
// Four rows at once. Unwritten floats are no numbers.
static void four_rows(void) {
    uint most = g_rows / 4u + 2u * SEQS, words = SEQS * 8u + most * 16u + g_rows;
    size_t bytes = (size_t)most * CHUNK * 4;
    g_table = memset(malloc(words * 4u), 0xab, words * 4u);
    g_in = memset(malloc(bytes), 0xff, bytes);
    run_grid(1u, 1u, SEQS * 16, scan);
    run_grid(HEADS, most, 64, gather);
    watch();
    run_grid(g_groups, 1u, 512, walk);
    g_left = ((const uint *)g_in)[HEADS * 32 * KEY + 255];
    free(g_table);
    free(g_in);
}
// Launches `n` rows from `from`: by four, or a decode form.
static void go(int form, int from, int n, const uint *sl, const uint *po, float *state, void *out) {
    g_rows = (uint)n; g_sl = sl; g_po = po; g_st = state; g_out = out;
    g_q = q + (size_t)from * HEADS * KEY;
    g_k = k + (size_t)from * HEADS * g_steps * KEY;
    g_v = v + (size_t)from * HEADS * g_steps * WIDE;
    g_d = d + from * HEADS;
    g_r = beta + from * HEADS * g_steps;
    if (form == FOURS) four_rows();
    else run_grid(SEQS * HEADS, 1u, 64, form_decode[form - 1]);
}

// One head's row in F64, on the gathered vectors.
#define VEC(e) (double)w[m * KEY + ((e) & 7) * 16 + ((e) >> 3)]
static void exact_row(double *S, const float *w, int at, int restart, double *o) {
    double keep = restart ? 0.0 : exp((double)wide(d[at]));
    for (int i = 0; i < KEY * WIDE; i++) S[i] = restart ? 0.0 : S[i] * keep;
    for (int m = 0; m <= g_steps; m++) {
        double seen[WIDE] = {0};
        for (int e = 0; e < KEY; e++) for (int c = 0; c < WIDE; c++) seen[c] += S[e * WIDE + c] * VEC(e);
        if (m == g_steps) {
            for (int c = 0; c < WIDE; c++) o[c] = seen[c] * SCALE;
            return;
        }
        double b = wide(beta[at * g_steps + m]);
        for (int c = 0; c < WIDE; c++) seen[c] = (wide(v[(at * g_steps + m) * WIDE + c]) - seen[c]) * b;
        for (int e = 0; e < KEY; e++) for (int c = 0; c < WIDE; c++) S[e * WIDE + c] += VEC(e) * seen[c];
    }
}
static void exact(int from, int n, const uint *sl, const uint *po, const float *in, double *state, double *out) {
    int last[SEQS] = {-1, -1, -1};
    for (int r = 0; r < n; r++) {
        int s = (int)sl[r], again = last[s] >= 0 && po[last[s]] == po[r];
        double *o = out + (size_t)r * OUTS;
        if (again) memcpy(o, out + (size_t)last[s] * OUTS, OUTS * sizeof(double));
        for (int h = 0; h < HEADS && !again; h++)
            exact_row(state + (size_t)(s * HEADS + h) * KEY * WIDE,
                in + (size_t)(r * HEADS + h) * (g_steps + 1) * KEY, (from + r) * HEADS + h, po[r] == 0, o + h * WIDE);
        last[s] = r;
    }
}

typedef struct { double state, out; } report;
// The larger error, where a NaN is larger than any.
static double larger(double most, double e) { return e <= most || most != most ? most : e; }

// The worst head's error over `n` rows of columns.
static double worst(const float *got, const double *want, int heads, int n, int across) {
    double most = 0.0;
    for (int h = 0; h < heads; h++) {
        double off = 0.0, all = 0.0;
        for (int i = 0; i < n * WIDE; i++) {
            size_t at = (size_t)(i / WIDE * across + h) * WIDE + i % WIDE;
            off += (got[at] - want[at]) * (got[at] - want[at]);
            all += want[at] * want[at];
        }
        most = larger(most, all > 0.0 ? sqrt(off / all) : off);
    }
    return most;
}
// The worst head's relative error: its state, its answers.
static report measure(int rows, int piece) {
    float *state = calloc(CELLS, 4), *in = malloc((size_t)piece * (HEADS * (g_steps + 1) * KEY) * 4);
    double *S = calloc(CELLS, 8), *o = malloc((size_t)rows * OUTS * 8);
    float *out = malloc((size_t)rows * OUTS * 4);
    for (int from = 0; from < rows; from += piece) {
        const uint *sl = slots + from, *po = places + from;
        go(FOURS, from, piece, sl, po, state, out + (size_t)from * OUTS);
        // F64 takes the same rounded vectors.
        g_in = in;
        run_grid(HEADS, (uint)piece, 16, vectors);
        exact(from, piece, sl, po, in, S, o + (size_t)from * OUTS);
    }
    report rep = {0.0, worst(out, o, HEADS, rows, HEADS)};
    for (int i = 0; i < SEQS * HEADS; i++) {
        size_t at = (size_t)i * KEY * WIDE;
        rep.state = larger(rep.state, worst(state + at, S + at, 1, KEY, 1));
    }
    free(state); free(in); free(S); free(o); free(out);
    return rep;
}
"#;

/// Decays, cases with their bounds, and the slots' independence.
const CASES: &str = r#"
// Standing decays: layer 0 head 7, layer 20 head 14.
static double standing(int r, int h) { (void)r; return h ? -4.41e-4 : -6.68e-7; }
// Decays that change from row to row, slow and middling.
static double varied(int r, int h) { (void)r; return -(h ? 0.469 : 0.0115) * log1p(exp(-4.0 + 2.0 * normal())); }

// CUDA's errors on these rows, its sums exact, by steps.
typedef struct { const char *name; double (*fade)(int, int); double at; int rows, piece; double cuda[2][2]; } trial;
// Neither error may exceed CUDA's. Mixed fades tell theirs.
static int check(const trial *t, uint64_t seed) {
    fill(seed, t->fade, t->at);
    report now = measure(t->rows, t->piece);
    const double *cuda = t->cuda[g_steps - 2];
    int more = !(now.state <= cuda[0]) || !(now.out <= cuda[1]), bad = more;
    if (t->fade == mixed) bad = !(now.state <= 1e-7) || !(now.out <= 1e-6);
    fprintf(stderr, "%s, %d steps, %d rows by %d: state %.3g, %.2f of CUDA's; answers %.3g, %.2f%s%s\n",
        t->name, g_steps, t->rows, t->piece, now.state, now.state / cuda[0], now.out, now.out / cuda[1],
        more ? ": MORE THAN CUDA'S" : "", bad ? " BAD" : "");
    return bad;
}

// Slot 1: a row too few, then its last repeated.
static void mix(int rows) {
    uint next[SEQS] = {0, 0, 0};
    for (int r = 0; r < rows; r++) {
        uint s = r % 8 == 3 ? 1u : (r % 3 ? 0u : 2u);
        slots[r] = s;
        places[r] = s == 1u && next[1] == SHORT ? SHORT - 1u : next[s]++;
    }
}

// Moves slot `s`'s rows of all inputs together.
static int pull(int s, int rows, int *from, uint *sl, uint *po) {
    int n = 0;
    for (int r = 0; r < rows; r++) if (slots[r] == (uint)s) {
        #define PULL(x, w) memmove(x + (size_t)n * (w), x + (size_t)r * (w), (size_t)(w) * 2)
        PULL(q, HEADS * KEY); PULL(k, HEADS * g_steps * KEY); PULL(v, HEADS * g_steps * WIDE);
        PULL(d, HEADS); PULL(beta, HEADS * g_steps);
        from[n] = r; sl[n] = (uint)s; po[n++] = places[r];
    }
    return n;
}

// A slot computes the same alone and beside others.
static int alone(void) {
    enum { ROWS = 1024 };
    static int from[ROWS];
    static uint sl[ROWS], po[ROWS];
    float *state[3], *out[3];
    for (int i = 0; i < 3; i++) { state[i] = calloc(CELLS, 4); out[i] = calloc(ROWS * OUTS, 4); }
    fill(77, varied, -3.0);
    mix(ROWS);
    go(FOURS, 0, ROWS, slots, places, state[0], out[0]);
    go(1, 0, ROWS, slots, places, state[1], out[1]);
    int bad = 0;
    for (int s = 0; s < SEQS; s++) {
        fill(77, varied, -3.0);
        int n = pull(s, ROWS, from, sl, po);
        memset(state[2], 0, CELLS * 4);
        go(FOURS, 0, n, sl, po, state[2], out[2]);
        size_t at = (size_t)s * HEADS * KEY * WIDE, bytes = HEADS * KEY * WIDE * 4;
        int same = !memcmp(state[0] + at, state[2] + at, bytes);
        int plain = !memcmp(state[0] + at, state[1] + at, bytes);
        for (int i = 0; i < n; i++) {
            const float *got = out[0] + (size_t)from[i] * OUTS;
            same &= !memcmp(got, out[2] + (size_t)i * OUTS, OUTS * 4);
            plain &= s != 1 || !memcmp(got, out[1] + (size_t)from[i] * OUTS, OUTS * 4);
        }
        fprintf(stderr, "slot %d, %d rows: same alone %d, as decode %d\n", s, n, same, plain);
        bad |= !same || plain != (s == 1);
    }
    for (int i = 0; i < 3; i++) { free(state[i]); free(out[i]); }
    return bad;
}

static int all(void) {
    static const trial trials[] = {
        {"standing", standing, -4.0, 2048, 2048, {{0.0, 0.0}, {3.96e-7, 3.97e-7}}},
        {"standing, small gates", standing, -8.0, 2048, 2048, {{0.0, 0.0}, {6.42e-7, 5.40e-7}}},
        {"standing, pieces", standing, -4.0, 2048, 512, {{1.01e-6, 7.50e-7}, {4.14e-7, 3.81e-7}}},
        {"varied", varied, -4.0, 2048, 2048, {{2.73e-7, 2.81e-7}, {3.05e-7, 3.13e-7}}},
        {"mixed", mixed, -2.0, 512, 512, {{5.99e-8, 1.05e-7}, {6.44e-8, 1.11e-7}}},
        {"restart", varied, -4.0, 1024, 1024, {{2.48e-7, 2.37e-7}, {2.81e-7, 2.65e-7}}},
        {"restarts", varied, -4.0, 1024, 1024, {{2.04e-7, 2.10e-7}, {2.49e-7, 2.36e-7}}},
    };
    int bad = 0;
    for (int i = g_steps == 3 ? 0 : 2; i < 7; i++) {
        // The last two repeat a position and restart.
        for (int r = 0; r < MOST; r++) {
            slots[r] = 1u;
            places[r] = i < 5 || r < 301 ? r : (i < 6 || r < 700 ? r - 301 - (r > 400) : r - 700);
        }
        bad |= check(&trials[i], 11u + (uint)i);
    }
    return bad | alone();
}
int main(void) { return all(); }
"#;

/// Short slots, padding and order, against decode's bits.
const AGREE: &str = r#"
enum { MANY = 230, BANK = 1024, TURNS = 64, PAD = 3 };
static uint who[MANY], turns[MANY];
// Row `to` gets the inputs of row `from`.
static void take(int to, int from) {
    #define TAKE(x, w) memcpy(x + (size_t)to * (w), x + (size_t)from * (w), (size_t)(w) * 2)
    TAKE(q, HEADS * KEY); TAKE(k, HEADS * g_steps * KEY); TAKE(v, HEADS * g_steps * WIDE);
    TAKE(d, HEADS); TAKE(beta, HEADS * g_steps);
}
// A new slot, one that repeats rows, one that restarts.
static uint place(uint s, uint turn) {
    if (s == 1u) return 7u + turn - (turn > 4u) - (turn > 11u);
    return s == 2u ? (turn < 6u ? 3u + turn : turn - 6u) : turn;
}
// Slots mixed, sorted, or reversed. A fourth is padding.
static void lay(int rows, int order) {
    int count[4] = {0}, used[4] = {0}, r = 0;
    for (int i = 0; i < rows; i++) count[who[i] = (uint)(i * 3 + i / 4) % 4u]++;
    for (int j = 0; order && j < 4; j++) {
        int s = order == 1 ? j : 3 - j;
        for (int i = 0; i < count[s]; i++) who[r++] = (uint)s;
    }
    for (int i = 0; i < rows; i++) {
        turns[i] = (uint)used[who[i]]++;
        take(i, BANK + (int)(who[i] * TURNS + turns[i]));
        slots[i] = who[i] == PAD ? ~0u : who[i];
        places[i] = place(who[i], turns[i]);
    }
}
// Random slots that repeat and restart, a fourth is padding.
static void scatter(int rows) {
    uint next[4];
    int used[4] = {0};
    for (int s = 0; s < 4; s++) next[s] = (uint)(9.0 * unit());
    for (int i = 0; i < rows; i++) {
        int s = (int)(4.0 * unit());
        double luck = unit();
        who[i] = (uint)s;
        turns[i] = (uint)used[s]++;
        if (luck < 0.15 && turns[i]) next[s]--;
        else if (luck < 0.3) next[s] = 0;
        take(i, BANK + s * TURNS + (int)turns[i]);
        slots[i] = s == PAD ? ~0u : (uint)s;
        places[i] = next[s]++;
    }
}
// Rows each form takes: fours, decode, checks, commits.
static const int most[] = {MANY, 1, 4, 64, MANY, 1, 4, 64, 4, 64};
enum { CHECK = 5, COMMIT = 8, ODD = 10 };
static ushort want[4][TURNS][OUTS], out[MANY * OUTS];
static uchar known[4][TURNS];
static float start[CELLS], state[CELLS], kept[CELLS];
static int runs;
// Whether rows' answers differ, or the wrong ones are written.
static int answers(int rows, int commit, int *loud) {
    int off = 0;
    for (int r = 0; r < rows; r++) {
        ushort *mine = out + r * OUTS, *first = want[who[r]][turns[r]];
        for (int c = 0; c < OUTS; c++) *loud |= (mine[c] != 0xa5a5u) == (commit || who[r] == PAD);
        if (commit) continue;
        if (!known[who[r]][turns[r]]) memcpy(first, mine, OUTS * 2);
        known[who[r]][turns[r]] = 1;
        off |= memcmp(first, mine, OUTS * 2) != 0;
    }
    return off;
}
// Every form on the given rows: `fresh` ones set states.
static int forms(const char *name, int rows, int fresh) {
    int bad = 0;
    // The last form has one changed value and must differ.
    for (int form = 0; form <= ODD; form++) {
        int check = form >= CHECK && form < COMMIT, commit = form >= COMMIT && form < ODD, loud = 0;
        if (form < ODD && rows > most[form]) continue;
        memcpy(state, start, sizeof(state));
        memset(out, 0xa5, sizeof(out));
        if (form == ODD) v[0] ^= 0x40u;
        go(form == ODD ? FOURS : form, 0, rows, slots, places, state, out);
        if (fresh && !form) memcpy(kept, state, sizeof(state));
        int off = answers(rows, commit, &loud) | (memcmp(check ? start : kept, state, sizeof(state)) != 0);
        runs++;
        if (off == (form == ODD && who[0] != PAD) && !loud) continue;
        fprintf(stderr, "%d rows, %s, form %d: other bits %d, padding %d\n", rows, name, form, off, loud);
        bad = 1;
    }
    return bad;
}
// One answer a slot row in every form and order.
static int agree(void) {
    static const char *const orders[] = {"mixed", "sorted", "reversed"};
    int bad = 0;
    fill(5, mixed, -2.0);
    for (int i = 0; i < CELLS; i++) start[i] = (float)(0.1 * normal());
    for (int rows = 1; rows <= MANY; rows += rows < 64 ? 1 : 83) {
        for (int order = 0; order < (rows % 16 && rows < 64 ? 1 : 3); order++) {
            lay(rows, order);
            bad |= forms(orders[order], rows, !order);
        }
    }
    for (int n = 0; n < 64; n++) {
        int rows = n < 8 ? n / 2 + 1 : 1 + (int)(64.0 * unit());
        scatter(rows);
        memset(known, 0, sizeof(known));
        bad |= forms("random", rows, 1);
    }
    fprintf(stderr, "%d runs\n", runs);
    return bad;
}
int main(void) { return agree(); }
"#;

/// Walks shared among cores against one core's, bit for bit.
const COUNTS: &str = r#"
static float now[2][MOST * OUTS], state[2][CELLS], start[CELLS];
// Slots of `longs` long prompts and `few` rows, mixed.
static int lay(int n, int longs, double few) {
    int left[SEQS], rows = 0;
    uint next[SEQS];
    for (int s = 0; s < SEQS; s++) {
        int at = (s + n) % SEQS;
        left[at] = s < longs ? 270 + (int)(60.0 * unit()) : (int)(few * unit());
        rows += left[at];
        next[at] = 7u * (uint)(2.0 * unit());
    }
    for (int r = 0; r < rows; r++) {
        int s = 0, at = (int)(unit() * (rows - r));
        while (at >= left[s]) at -= left[s++];
        left[s]--;
        slots[r] = (uint)s;
        places[r] = unit() < 0.02 && next[s] ? next[s] - 1u : next[s]++;
    }
    return rows;
}
int main(void) {
    int bad = 0;
    fill(9, mixed, -2.0);
    for (int i = 0; i < CELLS; i++) start[i] = (float)(0.1 * normal());
    // Two to four cores for none to three long prompts.
    for (int n = 0; n < 12; n++) {
        // Below 32 rows a slot, no walk is counted.
        int longs = n % 4, rows = lay(n, longs, n & 4 ? 90.0 : 30.0);
        for (int to = 0; to < 2; to++) {
            g_groups = to ? 2u + (uint)n % 3u : 1u;
            g_greedy = to ? (uint)n / 3u % 2u : 0u;
            memcpy(state[to], start, sizeof(start));
            memset(now[to], 0xa5, sizeof(now[to]));
            go(FOURS, 0, rows, slots, places, state[to], now[to]);
        }
        // Without the gathering in front, it would walk again.
        if (g_greedy && g_left) {
            fprintf(stderr, "%d long slots, %u groups: %u walks left counted\n", longs, g_groups, g_left);
            bad = 1;
        }
        // It is fetched from each of the chunks before it.
        uint ahead = g_fetches / 16u - 1u, want = longs == 1 || longs == 2 ? 6u : 3u;
        if (longs && ahead != want) {
            fprintf(stderr, "%d long slots: %u chunks ahead\n", longs, ahead);
            bad = 1;
        }
        if (!memcmp(now[0], now[1], sizeof(now[0])) && !memcmp(state[0], state[1], sizeof(start))) continue;
        fprintf(stderr, "%d rows, %d long slots, %u groups: other bits\n", rows, longs, g_groups);
        bad = 1;
    }
    return bad;
}
"#;

/// Random rows and their plain list.
const LISTS: &str = r#"
enum { SEQS = 3, MOST = 1200, KINDS = 600 };
#define CHUNKS(rows) ((rows) / 4 + 2 * SEQS)
#define WORDS(rows) (SEQS * HEAD + CHUNKS(rows) * 16 + (rows))
static uint slots[MOST], places[MOST], want[WORDS(MOST) + 1], got[WORDS(MOST) + 1];
static uint pick(uint n) {
    static uint64_t x = 88172645463325252ull;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return (uint)((x >> 20) % n);
}
// Runs of rows: positions go on, repeat or restart.
static void scatter(int rows, uint longest, uint odd) {
    uint next[SEQS] = {pick(2) * 70u, pick(2) * 70u, pick(2) * 70u};
    for (int r = 0; r < rows;) {
        uint s = pick(4), lot;
        for (uint n = 1u + pick(longest); n && r < rows; n--, r++) {
            slots[r] = s < SEQS ? s : ~0u - pick(2);
            places[r] = 5u;
            if (s == SEQS) continue;
            lot = pick(odd);
            if (lot == 1u) next[s] = 0u;
            places[r] = lot > 1u && lot < 5u && next[s] ? next[s] - 1u : next[s]++;
        }
    }
}
// The longest slot left comes next. Then both counts.
static void ordered(void) {
    uint longs = 0u, busy = 0u, taken[SEQS] = {0};
    for (int place = 0; place < SEQS; place++) {
        int best = -1;
        for (int s = 0; s < SEQS; s++) {
            if (!taken[s] && (best < 0 || want[s * HEAD + 1] > want[best * HEAD + 1])) best = s;
        }
        taken[best] = 1u;
        want[place * HEAD + 4] = (uint)best;
        longs += want[best * HEAD + 1] > 64u;
        busy += want[best * HEAD + 1] > 0u;
    }
    for (int s = 0; s < SEQS; s++) {
        want[s * HEAD + 5] = longs;
        want[s * HEAD + 6] = busy;
        want[s * HEAD + 7] = 0u;
    }
}
// Every word the launch must leave, row by row.
static void listed(int rows) {
    uint *chunks = want + SEQS * HEAD, *links = chunks + CHUNKS(rows) * 16, id = 0u;
    for (uint s = 0u; s < SEQS; s++) {
        uint first = id, fresh = 0u, breaks = 0u, place = 4u, *tail = 0, *chunk = 0;
        int last = -1;
        for (int r = 0; r < rows; r++) if (slots[r] == s && (last < 0 || places[r] != places[last])) {
            breaks += fresh++ && !places[r];
            last = r;
        }
        uint many = fresh >= 64u && breaks < 2u;
        last = -1;
        for (int r = 0; r < rows; last = slots[r] == s ? r : last, r++) if (slots[r] == s) {
            if (last >= 0 && places[r] == places[last]) {
                *tail = (uint)r;
                *(tail = links + r) = ~0u;
                continue;
            }
            if (place == 4u || (many && !places[r])) {
                chunk = memset(chunks + id++ * 16u, 0xff, 64);
                place = 0u;
            }
            chunk[place] = (uint)r | (places[r] ? 0u : 1u << 31) | many << 30;
            tail = chunk + 4u + place++;
        }
        uint head[4] = {first, id - first, fresh >= 64u, 0u};
        memcpy(want + s * HEAD, head, sizeof(head));
    }
    for (int s = 0; s < SEQS; s++) want[s * HEAD + 3] = id;
    ordered();
}
static void launch(void) { LIST(slots, places, got, g_rows); }
int main(void) {
    int bad = 0, runs = 0;
    for (int i = 0; i < KINDS; i++) {
        int rows = 1 + (int)pick(i % 3 ? MOST : 90), words = WORDS(rows) + 1;
        scatter(rows, i % 4 ? 900u : 9u, i % 5 ? 4000u : 40u);
        memset(want, 0xab, sizeof(want));
        memset(got, 0xab, sizeof(got));
        listed(rows);
        g_rows = (uint)rows;
        run_grid(1u, 1u, SEQS * 16, launch);
        // The last word lies outside and must stay.
        for (int w = 0; w < words && bad < 9; w++) if (want[w] != got[w]) {
            fprintf(stderr, "kind %d, %d rows, word %d: %x, not %x\n", i, rows, w, got[w], want[w]);
            bad++;
            break;
        }
        runs++;
    }
    fprintf(stderr, "%d lists\n", runs);
    return bad != 0;
}
"#;

/// Adds the text by four, its list and vectors alone.
fn add_fours(drv: &mut String, units: &mut Units, sp: &DeltaRefSpec) {
    let text = fours_text(sp, SLOTS);
    let list = RunText::scan(SLOTS, MANY);
    let shim = format!("{CL_SHIM}\n{COUNTER}");
    units.push(("list".into(), format!("{shim}{}", list.source())));
    units.push(("fours".into(), format!("{shim}{}{VECTORS}", text.source())));
    drv.push_str(&format!(
        "static float *g_in;
static uint *g_table;
extern void {SCAN}(const uint*,const uint*,uint*,uint);
extern void {GATHER}(const void*,const void*,const void*,const void*,const void*,
    const uint*,float*);
extern void {FOURS}(const float*,const uint*,const float*,void*,float*,uint);
extern void probe_vectors(const void*,const void*,float*);
static void scan(void) {{ {SCAN}(g_sl,g_po,g_table,g_rows); }}
static void gather(void) {{ {GATHER}(g_q,g_k,g_v,g_d,g_r,g_table,g_in); }}
static void walk(void) {{ {FOURS}(g_in,g_table,g_st,g_out,g_st,g_rows); }}
static void vectors(void) {{ probe_vectors(g_q,g_k,g_in); }}
enum {{ FOURS = 0, g_steps = {}, CHUNK = {}, SHORT = {} }};
#define SCALE {:.17e}
",
        sp.householder,
        chunk_floats(&text),
        MANY - 1,
        f64::from(sp.scale),
    ));
}

/// Decode's four tiers, then its checks and commits.
const DECODES: [(u8, Keeping); 9] = [
    (0, Keeping::Stores),
    (1, Keeping::Stores),
    (2, Keeping::Stores),
    (3, Keeping::Stores),
    (0, Keeping::Peeks),
    (1, Keeping::Peeks),
    (2, Keeping::Peeks),
    (1, Keeping::Commits),
    (2, Keeping::Commits),
];

/// Runs a driver with the form by four and decode's `forms`.
fn run_forms(tag: &str, sp: DeltaRefSpec, forms: &[(u8, Keeping)], cases: &str) {
    let (mut drv, mut units) = (driver_globals(), Units::new());
    add_fours(&mut drv, &mut units, &sp);
    let mut list = String::new();
    for (i, &(tier, keeping)) in forms.iter().enumerate() {
        let sp = DeltaRefSpec {
            keep_write: keeping != Keeping::Peeks,
            ..sp
        };
        let key = key_from_spec(sp, tier, keeping == Keeping::Commits, [true; 4]);
        add_text(&mut drv, &mut units, key, &format!("decode{i}"));
        list.push_str(&format!("th_decode{i}, "));
    }
    drv.push_str(&format!(
        "typedef void (*launch)(void);\nstatic const launch form_decode[] = {{{list}0}};\n"
    ));
    drv.push_str(DRIVER);
    drv.push_str(cases);
    run_units(tag, &units, &drv);
}

/// One addition for four rows against F64, with `steps`.
pub fn errors_gate(steps: usize) {
    let tag = format!("hh_fours{steps}");
    run_forms(&tag, spec(steps, 0x1f), &DECODES[3..4], CASES);
}

/// One answer a slot row, in every form.
pub fn agree_gate() {
    run_forms("hh_agree", spec(3, 0x3f), &DECODES, AGREE);
}

/// Cores that share walks leave one core's bits.
pub fn shared_gate() {
    run_forms("hh_shared", spec(3, 0x1f), &[], COUNTS);
}

/// The list of every slot's rows, word for word.
pub fn list_gate() {
    let text = RunText::scan(SLOTS, MANY).source();
    let units = vec![("list".into(), format!("{CL_SHIM}\n{text}"))];
    let globals = driver_globals();
    let list = format!(
        "#define LIST {SCAN}\nenum {{ HEAD = 8 }};
extern void {SCAN}(const uint*,const uint*,uint*,uint);"
    );
    run_units("hh_list", &units, &format!("{globals}{list}\n{LISTS}"));
}

/// The card graph's gathered chunks, if nothing overwrites them.
pub fn gathered(plan: &Plan) -> Option<Slot> {
    let step = plan.steps.iter().find(|s| s.kernel.name() == GATHER)?;
    slot_readable(plan, step.write).then_some(step.write)
}

/// Sizes of the card graph: key heads, heads, columns, steps.
const CARD: [usize; 4] = [3, 6, 64, 3];

/// Columns of a head that the card's test compares.
const SOME: usize = 4;

/// One head's first columns in F64: state, then every answer.
pub struct Exact {
    state: Vec<f64>,
    answers: Vec<f64>,
}

/// One chain's inputs: its chunks, values, decays and gates.
#[derive(Clone, Copy)]
pub struct Chain<'a> {
    /// Chunks of one long slot, four rows in order each.
    pub chunks: &'a [f32],
    pub values: &'a [f32],
    pub decays: &'a [f32],
    pub gates: &'a [f32],
}

/// Head `h` after `rows` rows of a chain that starts empty.
fn exact_columns(chain: Chain<'_>, rows: usize, h: usize) -> Exact {
    let [kv, heads, width, steps] = CARD;
    let vecs = 2 * 16 * 128;
    let chunk = kv * vecs + heads * (width + 16) * 16;
    let scale = f64::from(128f32.sqrt().recip());
    let (mut state, mut answers) = (vec![0.0f64; 128 * SOME], Vec::new());
    for r in 0..rows {
        // The second copy has a vector a lane, queries first.
        let turned = r / 4 * chunk + h / (heads / kv) * vecs + 16 * 128;
        let keep = f64::from(chain.decays[r * heads + h]).exp();
        state.iter_mut().for_each(|x| *x *= keep);
        for m in 0..=steps {
            let place = r % 4;
            let lane = if m == steps {
                place
            } else {
                4 + place * steps + m
            };
            let vec: Vec<f64> = (0..128)
                .map(|e| f64::from(chain.chunks[turned + e * 16 + lane]))
                .collect();
            let at = (r * heads + h) * steps + m;
            for c in 0..SOME {
                let seen: f64 = (0..128).map(|e| state[e * SOME + c] * vec[e]).sum();
                if m == steps {
                    answers.push(seen * scale);
                    continue;
                }
                let value = f64::from(chain.values[at * width + c]);
                let change = (value - seen) * f64::from(chain.gates[at]);
                (0..128).for_each(|e| state[e * SOME + c] += vec[e] * change);
            }
        }
    }
    Exact { state, answers }
}

/// Every head's first columns after `rows` rows of one chain.
pub fn card_exact(chain: Chain<'_>, rows: usize) -> Vec<Exact> {
    let head = |h| exact_columns(chain, rows, h);
    (0..CARD[1]).map(head).collect()
}

/// Relative error of rows of `SOME` columns found by `at`.
fn relative(want: &[f64], got: &[f32], at: impl Fn(usize) -> usize) -> f64 {
    let (mut off, mut all) = (0.0, 0.0);
    for (i, x) in want.iter().enumerate() {
        off += (f64::from(got[at(i / SOME) + i % SOME]) - x).powi(2);
        all += x * x;
    }
    (off / all).sqrt()
}

/// Each head's relative errors: slot 1's state, the answers.
pub fn card_errors(want: &[Exact], state: &[f32], out: &[f32]) -> [Vec<f64>; 2] {
    let [_, heads, width, _] = CARD;
    let every = want.iter().enumerate();
    let states = every
        .clone()
        .map(|(h, want)| relative(&want.state, state, |r| ((heads + h) * 128 + r) * width));
    let answers = every.map(|(h, want)| relative(&want.answers, out, |r| (r * heads + h) * width));
    [states.collect(), answers.collect()]
}

/// Answers that differ from the exact ones after rounding.
pub fn card_changed(want: &[Exact], out: &[f32]) -> usize {
    let [_, heads, width, _] = CARD;
    let half = |vals: Vec<f32>| x_pair_of(vec![vals.len()], vals, true).1;
    let changed = |(h, want): (usize, &Exact)| {
        let n = want.answers.len();
        assert_eq!(out.len(), n / SOME * heads * width, "F32 answers");
        let at = |i: usize| (i / SOME * heads + h) * width + i % SOME;
        let got = half((0..n).map(|i| out[at(i)]).collect());
        let want = half(want.answers.iter().map(|&x| x as f32).collect());
        let pairs = got.bytes().chunks(2).zip(want.bytes().chunks(2));
        pairs.filter(|(got, want)| got != want).count()
    };
    want.iter().enumerate().map(changed).sum()
}
