//! Host parity and plans for the tile kernel of prompts.

use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;

use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::Rows;
use tessera_graph::{Dim, DimExpr, Graph, Op, Output, PathSeg, Role, Select};
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Backend, Compute, Device, Pins, Plan, Source, lower};
use tessera_testkit::graphs::push_node;

use super::live::lined;
use super::prefill::{build_meta, picked_graph};
use super::{
    CL_SHIM, HOST_RT, bf2f, e2m1_decode, e8m0_decode, f2bf, ref_relu2, run_host_cl, ze_fields,
};
use crate::prefill::{PF_BM, PF_BN, PF_THREADS, PfKey};
use crate::prefill_tile::{Cut, Fixed, Then, tile_entry, tile_text};

/// Picks of one token row.
pub const TOP: usize = 10;

/// Knob that turns the tile kernel off.
pub const OFF: &str = "intel_picked_mxfp4:pf_tile=0";

/// Knob that keeps both products in launches of their own.
pub const ON: &str = "intel_picked_mxfp4:pf_tile=1";

/// Bound of the epilogue's tanh.
const CAP: f32 = 16.0;

/// The `up` or `down` side of a card's experts.
#[derive(Clone, Copy, Debug)]
pub struct Side {
    /// One input row a token and the squared epilogue.
    pub up: bool,
    pub n: usize,
    pub k: usize,
    pub count: usize,
    pub first: usize,
    pub stride: usize,
    pub offset: usize,
    /// Whether the experts have a line for each input.
    pub lines: bool,
}

/// Inputs of a launch in stored form.
#[derive(Clone)]
pub struct Fed {
    pub x: Vec<u16>,
    pub w: Vec<u8>,
    pub ids: Vec<u32>,
}

/// Both sides as four cards hold them.
pub fn four_cards(count: usize) -> [Side; 2] {
    let up = Side {
        up: true,
        n: 1024,
        k: 768,
        count,
        first: 0,
        stride: 1024,
        offset: 0,
        lines: false,
    };
    let down = Side {
        up: false,
        n: 768,
        k: 1024,
        stride: 768,
        ..up
    };
    [up, down]
}

/// A repeatable stream of random words.
pub fn stream(mut state: u64) -> impl FnMut() -> u64 {
    move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state ^ (state >> 29)) >> 8
    }
}

impl Side {
    /// Outputs that share one input row.
    pub fn repeat(&self) -> usize {
        if self.up { TOP } else { 1 }
    }

    fn line(&self) -> usize {
        self.k / 32 * 17
    }

    fn key(&self) -> PfKey {
        PfKey {
            x_bf16: true,
            y_bf16: true,
            relu2: self.up,
            mid_bf16: self.up,
            clamp_bits: if self.up { CAP.to_bits() } else { 0 },
        }
    }

    fn fixed(&self) -> Fixed {
        Fixed {
            count: self.count,
            stride: self.stride,
            offset: self.offset,
            repeat: self.repeat(),
        }
    }

    /// This side as the second product of a launch.
    fn then(&self) -> Then {
        Then {
            n: self.n,
            k: self.k,
            stride: self.stride,
            offset: self.offset,
            lines: self.lines.then_some(true),
        }
    }

    /// The default cut with some numbers changed.
    fn cut(&self, [rows, parts]: [usize; 2]) -> Cut {
        Cut {
            n: self.n,
            k: self.k,
            rows,
            parts,
        }
    }

    /// Random weights with ordinary scales and a few empty blocks.
    pub fn weights(&self, seed: u64) -> Vec<u8> {
        let mut draw = stream(seed);
        let mut w = vec![0u8; self.count * self.stride * self.line()];
        for bytes in w.chunks_mut(7) {
            let word = draw().to_le_bytes();
            bytes.copy_from_slice(&word[..bytes.len()]);
        }
        for (b, block) in w.chunks_mut(17).enumerate() {
            block[0] = if b % 97 == 0 { 0 } else { 119 + block[0] % 10 };
        }
        w
    }

    /// The weights as numbers.
    pub fn values(&self, w: &[u8]) -> Vec<f32> {
        let block = |b: &[u8]| -> Vec<f32> {
            let code = |i: usize| e2m1_decode(b[1 + i / 2] >> (i % 2 * 4) & 15);
            (0..32).map(|i| code(i) * e8m0_decode(b[0])).collect()
        };
        w.chunks(17).flat_map(block).collect()
    }

    /// Uneven picks: few experts take most rows, some take none.
    pub fn picks(&self, rows: usize, seed: u64) -> Vec<u32> {
        let mut draw = stream(seed);
        let mut pick = || {
            let u = (draw() % 65_536) as f64 / 65_536.0;
            self.first as u32 + (u.powi(3) * (self.count as f64 - 0.5)) as u32
        };
        (0..rows).map(|_| pick()).collect()
    }

    /// Inputs in steps of 1/64, so block sums are exact.
    pub fn even(&self, rows: usize, seed: u64) -> Fed {
        let mut draw = stream(seed ^ 0x51);
        let len = rows.div_ceil(self.repeat()) * self.k;
        let step = |v: u64| ((v % 255) as f32 - 127.0) / 64.0;
        Fed {
            x: (0..len).map(|_| f2bf(step(draw()))).collect(),
            w: self.weights(seed),
            ids: self.picks(rows, seed ^ 0x77),
        }
    }

    /// Inputs of many sizes, zero and tiny ones too.
    pub fn wild(&self, rows: usize, seed: u64) -> Fed {
        let mut draw = stream(seed ^ 0x99);
        let mut fed = self.even(rows, seed);
        for v in &mut fed.x {
            let (word, kind) = (draw(), draw() % 5);
            let exponent = if kind == 0 {
                word % 100
            } else {
                100 + word % 24
            };
            *v = ((word >> 20) as u16 & 0x807f) | ((exponent as u16) << 7);
        }
        fed
    }

    /// The same with infinities and NaNs in some rows.
    pub fn strange(&self, rows: usize, seed: u64) -> Fed {
        let mut fed = self.wild(rows, seed);
        // Quiet and other NaNs, infinities, zeros, a subnormal.
        let odd = [
            0x7fc1, 0xffc0, 0x7f81, 0xffff, 0x7f80, 0xff80, 0x8000, 0x0001,
        ];
        for (at, x) in fed.x.iter_mut().step_by(4 * self.k + 77).enumerate() {
            *x = odd[at % odd.len()];
        }
        fed
    }

    /// One output from its own row and weights alone.
    fn cell(&self, x: &[u16], w: &[u8]) -> u16 {
        let blocks = x.chunks(32).zip(w.chunks(17));
        let sum = blocks.fold(0.0f32, |acc, (x, w)| {
            let code = |i: usize| e2m1_decode(w[1 + i / 2] >> (i % 2 * 4));
            // Halves times 64ths: whole numbers, so the sum is exact.
            let whole = |i: usize| (code(i) * 2.0) as i32 * (bf2f(x[i]) * 64.0) as i32;
            let part = (0..32).map(whole).sum::<i32>() as f32 / 128.0;
            e8m0_decode(w[0]).mul_add(part, acc)
        });
        let cap = if self.up { CAP.to_bits() } else { 0 };
        f2bf(ref_relu2(sum, self.up, self.up, cap))
    }

    /// The bits the kernels must give for inputs of `even`.
    pub fn expected(&self, fed: &Fed) -> Vec<u16> {
        let mut out = vec![0u16; fed.ids.len() * self.n];
        let share = fed.ids.len().div_ceil(16);
        thread::scope(|s| {
            for (part, out) in out.chunks_mut(share * self.n).enumerate() {
                s.spawn(move || {
                    for (i, out) in out.iter_mut().enumerate() {
                        let (row, col) = (part * share + i / self.n, i % self.n);
                        let Some(expert) = self.expert(fed.ids[row]) else {
                            continue;
                        };
                        let from = (expert * self.stride + self.offset + col) * self.line();
                        let x = row / self.repeat() * self.k;
                        *out = self.cell(&fed.x[x..x + self.k], &fed.w[from..from + self.line()]);
                    }
                });
            }
        });
        out
    }

    fn expert(&self, id: u32) -> Option<usize> {
        let expert = (id as usize).checked_sub(self.first)?;
        (expert < self.count).then_some(expert)
    }
}

/// Block reads and writes of the tile kernel on hosts.
const SHIM: &str = r#"
#undef __attribute__
#define EMULATED 1
extern const uchar *host_2d(
    const void *base, int w, int h, int pitch, int x, int y, int cols, int rows);
extern void host_ask(const void *p, uint bytes);
extern void host_list(const void *p);
extern void host_put(uint *p, uint v);
extern uint host_say(uint v, uint lane);
static inline uint max(uint a, uint b) { return a > b ? a : b; }
static inline uint sub_group_broadcast(uint v, uint lane) { return host_say(v, lane); }
static inline uint intel_sub_group_shuffle(uint v, uint lane) { return host_say(v, lane); }
static inline int8 vload8(size_t o, const int *p) {
    p += 8 * o;
    return (int8)(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]);
}
static inline void intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
    const void *b, int w, int h, int p, int2 c, uint *d) {
    const uchar *q = host_2d(b, w, h, p, c.x * 4, c.y, 32, 16) + (size_t)get_sub_group_local_id() * p;
    for (int i = 0; i < 8; i++) d[i] = ((const uint *)q)[i];
}
static inline void intel_sub_group_block_prefetch_us8(const ushort *p) { host_ask(p, 256u); }
static inline void intel_sub_group_block_prefetch_ui(const uint *p) { host_list(p); }
static inline void intel_sub_group_block_write_us8(ushort *p, ushort8 v) {
    p += get_sub_group_local_id();
    p[0] = v.s0; p[16] = v.s1; p[32] = v.s2; p[48] = v.s3;
    p[64] = v.s4; p[80] = v.s5; p[96] = v.s6; p[112] = v.s7;
}
static inline void intel_sub_group_block_write(uint *p, uint v) { host_put(p, v); }
static inline void intel_sub_group_block_write_us2(ushort *p, ushort2 v) {
    p[get_sub_group_local_id()] = v.x;
    p[get_sub_group_local_id() + 16u] = v.y;
}
#define __attribute__(x)
"#;

/// The chip's tanh hands arguments below 9.2e-4 back.
const TANH: &str = r#"
static inline float chip_tanh(float x) {
    return as_float(as_uint(x) & 0x7fffffffu) < 9.2e-4f ? x : tanh(x);
}
#define tanh chip_tanh
"#;

/// Runs launches of either kernel from a file.
const DRIVER: &str = r#"
#define PAD 64
typedef struct { uint old, rows, from, tiles, words; } Job;
static const ushort *g_x, *a_x;
static const uchar *g_w;
static const uint *a_meta;
static ushort *a_y;
static size_t g_xs, g_ws, a_len;
static uint a_tiles, a_words;
#ifdef THEN_AT
extern void NEW(const ushort *, const uchar *, const uchar *, const uint *, ushort *, uint);
static void call_new(void) { NEW(a_x, g_w, g_w + THEN_AT, a_meta, a_y, a_tiles); }
#else
extern void NEW(const ushort *, const uchar *, const uint *, ushort *, uint);
static void call_new(void) { NEW(a_x, g_w, a_meta, a_y, a_tiles); }
#endif
extern void OLD(const ushort *, const uchar *, const uint *, ushort *,
                uint, uint, uint, uint, uint, uint, uint);
static void call_old(void) {
    OLD(a_x, g_w, a_meta, a_y, N, K, COUNT, STRIDE, OFFSET, REPEAT, a_tiles);
}
static uint g_say[2][MAX_T], g_bank[MAX_T];
static void fail(const char *what) { fprintf(stderr, "%s\n", what); exit(5); }
uint host_say(uint v, uint lane) {
    uint bank = g_bank[g_tid];
    g_bank[g_tid] = bank ^ 1u;
    g_say[bank][g_tid] = v;
    g_state[g_tid] = 1;
    host_yield();
    return g_say[bank][(g_tid & ~15u) + lane];
}
// The rules of the 2D block extension, plus no overhang.
const uchar *host_2d(
    const void *b, int w, int h, int p, int x, int y, int cols, int rows) {
    const uchar *at = b;
    int legal = !((uintptr_t)b & 63u) && w >= 64 && !(w & 3) && h >= 1 && p >= w && !(p & 15);
    if (!legal || x < 0 || (x & 3) || y < 0 || x + cols > w || y + rows > h) fail("illegal read");
    if (at < g_w || at + (size_t)h * p > g_w + g_ws) fail("read past the weights");
    return at + (size_t)y * p + x;
}
void host_ask(const void *p, uint bytes) {
    const uchar *at = p, *from = (const uchar *)g_x;
    if (at < from || at + bytes > from + g_xs) fail("fetch past the inputs");
}
// A whole line, with a word of its groups.
void host_list(const void *p) {
    uintptr_t at = (uintptr_t)p, from = (uintptr_t)a_meta;
    if (at % 64u || at + 64u <= from || at >= from + 4u * a_words) fail("fetch past the lists");
}
void host_put(uint *p, uint v) {
    size_t at = (uchar *)p - (uchar *)a_y;
    if ((uintptr_t)p & 15u || at + 64 > a_len) fail("illegal write");
    p[g_tid & 15u] = v;
}
static void *part(FILE *f, size_t bytes) {
    void *p = aligned_alloc(64, (bytes + 127) / 64 * 64);
    if (fread(p, 1, bytes, f) != bytes) fail("short input");
    return p;
}
int main(void) {
    FILE *in = fopen(IN, "rb"), *out = fopen(OUT, "wb");
    g_xs = (size_t)XROWS * K * 2;
    g_ws = W_BYTES;
    g_x = part(in, g_xs);
    g_w = part(in, g_ws);
    Job j;
    while (fread(&j, sizeof j, 1, in) == 1) {
        void *meta = part(in, j.words * 4);
        a_len = (size_t)j.rows * N * 2;
        a_y = aligned_alloc(64, (a_len + PAD + 127) / 64 * 64);
        memset(a_y, 0x5a, a_len + PAD);
        a_meta = meta;
        a_tiles = j.tiles;
        a_words = j.words;
        a_x = g_x + (size_t)j.from * K;
        if (j.old) run_grid((N + OLD_COLS - 1) / OLD_COLS, j.tiles, OLD_THREADS, call_old);
        else run_grid(PARTS, j.tiles, THREADS, call_new);
        for (size_t i = a_len; i < a_len + PAD; i++) {
            if (((uchar *)a_y)[i] != 0x5a) fail("wrote past the end");
        }
        fwrite(a_y, 1, a_len, out);
        free(a_y);
        free(meta);
    }
    fclose(out);
    return 0;
}
"#;

/// One launch over rows `from..from + rows` of the inputs.
#[derive(Clone, Copy, Debug)]
struct Job {
    old: bool,
    from: usize,
    rows: usize,
}

/// Files that vanish with their owner.
struct Files([PathBuf; 2]);

impl Drop for Files {
    fn drop(&mut self) {
        for path in &self.0 {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Every launch's outputs from the kernel texts on the host.
fn host_runs(tag: &str, s: &Side, cut: Cut, fed: &Fed, jobs: &[Job]) -> Option<Vec<Vec<u16>>> {
    host_launches(tag, (s, None), cut, fed, jobs)
}

/// The same, with the weights of a second product behind.
fn host_launches(
    tag: &str,
    (s, then): (&Side, Option<&Side>),
    cut: Cut,
    fed: &Fed,
    jobs: &[Job],
) -> Option<Vec<Vec<u16>>> {
    let n = then.map_or(s.n, |t| t.n);
    let file = |end: &str| Path::new("/tmp").join(format!("{tag}-{}.{end}", std::process::id()));
    let files = Files([file("in"), file("out")]);
    let mut bytes: Vec<u8> = fed.x.iter().flat_map(|v| v.to_le_bytes()).collect();
    bytes.extend_from_slice(&fed.w);
    for job in jobs {
        let bm = if job.old { PF_BM } else { cut.rows };
        let ids = &fed.ids[job.from..job.from + job.rows];
        let (meta, tiles) = build_meta(ids, s.count, s.first, bm);
        let head = [
            job.old as usize,
            job.rows,
            job.from / s.repeat(),
            tiles,
            meta.len(),
        ];
        bytes.extend(head.iter().flat_map(|v| (*v as u32).to_le_bytes()));
        bytes.extend(meta.iter().flat_map(|v| v.to_le_bytes()));
    }
    std::fs::write(&files.0[0], bytes).expect("write inputs");
    let mut head = String::from("#define MAX_T 512\n");
    head.push_str(HOST_RT);
    for (name, value) in [
        ("N", n),
        ("K", s.k),
        ("W_BYTES", fed.w.len()),
        ("COUNT", s.count),
        ("STRIDE", s.stride),
        ("OFFSET", s.offset),
        ("REPEAT", s.repeat()),
        ("XROWS", fed.x.len() / s.k),
        ("PARTS", cut.parts),
        ("THREADS", s.n / 2 / cut.parts),
        ("OLD_COLS", PF_BN),
        ("OLD_THREADS", PF_THREADS),
    ] {
        let _ = writeln!(head, "#define {name} {value}");
    }
    if then.is_some() {
        let _ = writeln!(head, "#define THEN_AT {}", s.count * s.stride * s.line());
    }
    let (old, old_entry) = s.key().source();
    let new_entry = tile_entry(s.key(), then.is_some());
    let _ = writeln!(head, "#define NEW {new_entry}\n#define OLD {old_entry}");
    let _ = writeln!(
        head,
        "#define IN {:?}\n#define OUT {:?}",
        files.0[0], files.0[1]
    );
    let new = tile_text(cut, s.fixed(), s.key(), then.map(Side::then));
    let units = [
        ("new", format!("{CL_SHIM}{SHIM}{TANH}{new}")),
        ("old", format!("{CL_SHIM}{TANH}{old}")),
    ];
    run_host_cl(tag, &units, &format!("{head}{DRIVER}"));
    let raw = std::fs::read(&files.0[1]).ok()?;
    let mut vals = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b));
    let take = |job: &Job| vals.by_ref().take(job.rows * n).collect::<Vec<_>>();
    let runs: Vec<_> = jobs.iter().map(take).collect();
    assert_eq!(runs.last().map(Vec::len), jobs.last().map(|j| j.rows * n));
    Some(runs)
}

/// Fails at the first value whose bits differ.
pub fn same_bits(got: &[u16], want: &[u16], n: usize, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let off = || {
        got.iter()
            .zip(want)
            .enumerate()
            .filter(|(_, (a, b))| a != b)
    };
    if let Some((i, (a, b))) = off().next() {
        let (row, col, all) = (i / n, i % n, off().count());
        panic!("{what}: row {row} output {col} is {a:04x}, not {b:04x}, {all} differ");
    }
}

/// Every launch size gives each row its right bits.
pub fn tile_host_parity() {
    for s in four_cards(12) {
        let step = s.repeat();
        let most = 2048usize.next_multiple_of(step);
        let fed = s.even(most, 5);
        let want = s.expected(&fed);
        let mut jobs: Vec<Job> = [1, 7, 8, 9, 17, 63, 64, 65, 512, most]
            .map(|rows| (0, rows))
            .into_iter()
            .chain((0..12).map(|i| (i * 170, 1 + i % 3)))
            .map(|(from, rows)| Job {
                old: false,
                from,
                rows,
            })
            .collect();
        jobs.sort_by_key(|j| j.rows % 100);
        let cut = s.cut([64, 1]);
        let tag = format!("tile-rows-{}", s.up);
        let Some(runs) = host_runs(&tag, &s, cut, &fed, &jobs) else {
            return;
        };
        for (job, got) in jobs.iter().zip(&runs) {
            let want = &want[job.from * s.n..(job.from + job.rows) * s.n];
            same_bits(got, want, s.n, &format!("{s:?} {job:?}"));
        }
    }
}

/// Every cut gives the older kernel's bits on any inputs.
pub fn tile_cuts_agree() {
    let cuts = [[64, 1], [32, 2], [16, 1]];
    for s in four_cards(5) {
        // Another card holds the experts of some picks.
        let s = Side {
            first: 3,
            stride: s.stride + 128,
            offset: 64,
            ..s
        };
        let mut fed = s.wild(320, 23);
        for (at, id) in fed.ids.iter_mut().enumerate() {
            if at % 7 == 3 {
                *id = [0, 2, 8, 99][at % 4];
            }
        }
        let jobs = [true, false].map(|old| Job {
            old,
            from: 0,
            rows: 320,
        });
        for shape in cuts {
            let tag = format!("tile-cut-{}-{shape:?}", s.up);
            let tag = tag.replace([' ', ',', '[', ']'], "-");
            let Some(runs) = host_runs(&tag, &s, s.cut(shape), &fed, &jobs) else {
                return;
            };
            assert!(runs[0].iter().any(|v| *v != 0));
            same_bits(&runs[1], &runs[0], s.n, &format!("{s:?} {shape:?}"));
        }
    }
}

/// One launch of both products gives the bits of two.
pub fn both_host_parity() {
    both_agree(four_cards(12), 1300, &[64, 32]);
}

/// The same with the second product's experts in lines.
pub fn lines_host_parity() {
    let [up, down] = four_cards(12);
    let lines = Side {
        lines: true,
        ..down
    };
    both_agree([up, lines], 200, &[64]);
}

fn both_agree(sides: [Side; 2], most: usize, tiles: &[usize]) {
    let [up, down] = &sides;
    let mut fed = up.wild(most, 31);
    // Another card holds the experts of some picks.
    let apart = fed.ids.iter_mut().skip(5).step_by(23);
    apart.for_each(|id| *id = 99);
    let all = [Job {
        old: true,
        from: 0,
        rows: fed.ids.len(),
    }];
    let Some(mut hidden) = host_runs(&format!("both-up-{most}"), up, up.cut([64, 1]), &fed, &all)
    else {
        return;
    };
    let below = Fed {
        x: hidden.remove(0),
        w: down.weights(37),
        ids: fed.ids.clone(),
    };
    assert!(below.x.iter().any(|v| *v != 0));
    let cut = down.cut([64, 1]);
    let want = host_runs(&format!("both-down-{most}"), down, cut, &below, &all)
        .expect("the second product");
    if down.lines {
        fed.w.extend(lined([down.n, down.k], &below.w));
    } else {
        fed.w.extend_from_slice(&below.w);
    }
    let mut jobs: Vec<Job> = [1, 8, 9, 64, 170, most]
        .map(|rows| (0, rows))
        .into_iter()
        .chain((0..6).map(|i| (i * (most / 60) * 10, 1 + i % 3)))
        .map(|(from, rows)| Job {
            old: false,
            from,
            rows,
        })
        .collect();
    jobs.sort_by_key(|j| j.rows % 100);
    for &rows in tiles {
        let cut = up.cut([rows, 1]);
        let tag = format!("both-{rows}-{}", down.lines);
        let runs = host_launches(&tag, (up, Some(down)), cut, &fed, &jobs).expect("both");
        for (job, got) in jobs.iter().zip(&runs) {
            let want = &want[0][job.from * down.n..(job.from + job.rows) * down.n];
            same_bits(got, want, down.n, &format!("{tag} {job:?}"));
        }
    }
}

/// Strange inputs give hidden zeros, so outputs stay finite.
pub fn tile_strange() {
    let [up, down] = &four_cards(5);
    let mut fed = up.strange(320, 41);
    let jobs = [true, false].map(|old| Job {
        old,
        from: 0,
        rows: 320,
    });
    let cut = up.cut([64, 1]);
    let Some(runs) = host_runs("tile-strange", up, cut, &fed, &jobs) else {
        return;
    };
    same_bits(&runs[1], &runs[0], up.n, "strange inputs");
    // The clamp bounds hidden values, whatever the sums are.
    let most = f2bf(CAP * CAP);
    assert!(runs[1].iter().all(|v| *v <= most));
    assert!(runs[1].chunks(up.n).any(|row| row.iter().all(|v| *v == 0)));
    // So the second product stays finite at usual scales.
    fed.w.extend(down.weights(43));
    let runs = host_launches("both-strange", (up, Some(down)), cut, &fed, &jobs[1..]);
    let outputs = runs.expect("both").remove(0);
    assert!(outputs.iter().all(|v| v & 0x7fff < 0x7f80));
}

/// Sums of every BF16 value, one exponent a row.
pub fn every_mid(s: &Side) -> Fed {
    let mut w = vec![0u8; s.count * s.stride * s.line()];
    for (row, line) in w.chunks_mut(s.line()).enumerate() {
        line[0] = 127;
        // Weights 0 or 1 pick the column's mantissa bits.
        let bits = 128 | (row % s.stride % 128);
        for i in 0..8 {
            let code = if bits >> i & 1 == 1 { 2u8 } else { 0 };
            line[1 + i / 2] |= code << (i % 2 * 4);
        }
    }
    let mut x = vec![0u16; 512 * s.k];
    for (row, x) in x.chunks_mut(s.k).enumerate() {
        let (sign, exponent) = (row / 256, (row % 256) as i32);
        for (i, x) in x[..8].iter_mut().enumerate() {
            let size = 2f64.powi(exponent - 127 - 7 + i as i32);
            *x = f2bf(size as f32) | (sign as u16) << 15;
        }
    }
    let ids = (0..512 * s.repeat()).map(|i| (i % s.repeat() % s.count) as u32);
    Fed {
        ids: ids.collect(),
        x,
        w,
    }
}

/// The outputs of `every_mid` by the host's epilogue.
pub fn mid_outputs(s: &Side) -> Vec<u16> {
    let cell = |i: usize| {
        let (row, col) = (i / s.n / s.repeat(), i % s.n % 128);
        // The largest exponent adds up to infinity.
        let low = if row % 256 == 255 { 0 } else { col };
        let mid = bf2f((row << 7 | low) as u16);
        f2bf(ref_relu2(mid, true, true, CAP.to_bits()))
    };
    (0..512 * s.repeat() * s.n).map(cell).collect()
}

/// The epilogue's table agrees with the direct way everywhere.
pub fn tile_epilogue() {
    let [up, _] = four_cards(2);
    let s = Side {
        n: 128,
        stride: 128,
        k: 256,
        ..up
    };
    let fed = every_mid(&s);
    let jobs = [true, false].map(|old| Job {
        old,
        from: 0,
        rows: fed.ids.len(),
    });
    let Some(runs) = host_runs("tile-mid", &s, s.cut([64, 1]), &fed, &jobs) else {
        return;
    };
    let kinds: std::collections::BTreeSet<_> = runs[0].iter().collect();
    assert!(kinds.len() > 1500, "{} outputs", kinds.len());
    same_bits(&runs[1], &runs[0], s.n, "every mid value");
    let want = mid_outputs(&s);
    let far = runs[1].iter().zip(&want).map(|(a, b)| a.abs_diff(*b)).max();
    assert!(far <= Some(1), "{far:?} units from the host's epilogue");
}

/// Registers, local memory and spills of a text.
fn check_chip(tag: &str, text: &str, slm: usize) {
    let dir = Path::new("/tmp").join(format!("tessera-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a folder");
    std::fs::write(dir.join("kernel.cl"), text).expect("write kernel");
    let mut ocloc = Command::new("ocloc");
    ocloc.args(["compile", "-file", "kernel.cl", "-device", "0xe223"]);
    let Ok(run) = ocloc.args(["-output", "tile"]).current_dir(&dir).output() else {
        eprintln!("ocloc unavailable, skipping {tag}");
        return;
    };
    let log = String::from_utf8_lossy(&run.stdout) + String::from_utf8_lossy(&run.stderr);
    assert!(
        run.status.success() && !log.contains("warning:"),
        "{tag}: {log}"
    );
    let bins = std::fs::read_dir(&dir).expect("a folder").flatten();
    let bin = bins
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|x| x == "bin"));
    let mut elf = Command::new("readelf");
    let info = elf.args(["-p", ".ze_info"]).arg(bin.expect("a binary"));
    let info = info.output().expect("readelf").stdout;
    let _ = std::fs::remove_dir_all(&dir);
    let info = String::from_utf8_lossy(&info).to_lowercase();
    assert_eq!(ze_fields(&info, "grf_count:"), [256], "{tag}");
    assert_eq!(ze_fields(&info, "slm_size:"), [slm], "{tag}");
    for word in ["spill", "scratch", "private_size"] {
        assert!(!info.contains(word), "{tag}: {word}");
    }
}

/// Every cut fits the registers and its declared local memory.
pub fn tile_ocloc() {
    let [up, down] = four_cards(512);
    let cut = up.cut([64, 1]);
    let text = tile_text(cut, up.fixed(), up.key(), Some(down.then()));
    check_chip("both", text, 2 * 64 * down.k);
    let lines = Side {
        lines: true,
        ..down
    };
    let text = tile_text(cut, up.fixed(), up.key(), Some(lines.then()));
    check_chip("lines", text, 2 * 64 * down.k);
    for s in [up, down] {
        for shape in [[64, 1], [32, 2], [16, 1]] {
            let cut = s.cut(shape);
            let cells = if s.up { 0x4300 - 0x3b80 + 1 } else { 0 };
            let slm = (2 * (cut.rows * s.k + cells)).next_multiple_of(32);
            let tag = format!("tile-{}-{}-{}", s.up, shape[0], shape[1]);
            check_chip(&tag, tile_text(cut, s.fixed(), s.key(), None), slm);
        }
    }
}

/// `s` with `sheets` weights, an output for each.
pub fn sheets_graph(s: &Side, rows: usize, sheets: usize) -> Graph {
    let top = if s.up { TOP } else { 1 };
    let sizes = [s.count, s.n, s.k, top].map(|v| v as u64);
    let [count, n, k, top] = sizes;
    let mut g = picked_graph(count, n, k, top, false, true, s.up.then_some(CAP));
    g.dims[0] = Dim::bounded(Rows, rows as u64);
    let first = g.nodes.clone();
    for sheet in 1..sheets {
        let mut weight = g.weights[0].clone();
        for _ in 0..sheet {
            weight.path.push(weight.path[0].clone());
        }
        g.weights.push(weight);
        let mut moved: Vec<_> = Vec::new();
        for (at, node) in first.iter().enumerate() {
            let id = match node.op {
                Op::Input { .. } => tessera_graph::NodeId(at as u32),
                Op::Weight(_) => {
                    push_node(&mut g, Op::Weight(sheet as u32), vec![], node.ty.clone())
                }
                _ => {
                    let args = node.args.iter().map(|a| moved[a.0 as usize]).collect();
                    push_node(&mut g, node.op.clone(), args, node.ty.clone())
                }
            };
            moved.push(id);
        }
        let node = moved[g.entries[0].outputs[0].node.0 as usize];
        g.entries[0].outputs.push(Output {
            role: Role::Logits,
            node,
        });
    }
    g
}

/// Both products in a row, an output for each sheet.
pub fn both_graph(sides: &[Side; 2], toks: usize, sheets: usize) -> Graph {
    let [up, down] = sides;
    let mut g = sheets_graph(up, toks, sheets);
    let [top, n, k] = [TOP, down.n, down.k].map(|v| DimExpr::Const(v as u64));
    let row = DimExpr::from(Rows);
    for sheet in 0..sheets {
        let mut weight = g.weights[sheet].clone();
        weight.path.push(PathSeg::Field("then".into()));
        weight.ty.shape.0[1..].clone_from_slice(&[n.clone(), k.clone()]);
        let mut ty = weight.ty.clone();
        g.weights.push(weight);
        let from = Op::Weight((sheets + sheet) as u32);
        let w = push_node(&mut g, from, vec![], ty.clone());
        ty.shape.0 = vec![row.clone(), top.clone(), n.clone(), k.clone()];
        let ids = tessera_graph::NodeId(1);
        let pick = Op::Select(Select::Gather);
        let picked = push_node(&mut g, pick, vec![w, ids], ty.clone());
        ty.shape.0.pop();
        let hidden = g.entries[0].outputs[sheet].node;
        let out = push_node(&mut g, Op::Matmul, vec![hidden, picked], ty);
        g.entries[0].outputs[sheet].node = out;
    }
    g
}

/// Lowers `g` for `rows` input rows on the chip.
pub fn tile_plan(g: &Graph, rows: usize, knobs: &str) -> Plan {
    try_plan(g, rows, knobs, &[]).expect("a plan")
}

/// The same with other forms for weights a pattern names.
pub fn try_plan(
    g: &Graph,
    rows: usize,
    knobs: &str,
    forms: &[(&str, &str)],
) -> Result<Plan, tessera_lower::Error> {
    let mx4 = named("mxfp4").expect("mxfp4");
    let mut pins = Pins::all(mx4).activations(BF16_FORM).outputs(BF16_FORM);
    for (path, form) in forms {
        pins = pins.pin(path, named(form).expect("a form"));
    }
    let chip = Platform::preset("intel", "0xe223").expect("the chip");
    let mut dev = Device::default()
        .on(chip)
        .pinned(pins)
        .with_compute(Compute::Bf16);
    for knob in knobs.split_whitespace() {
        dev.knobs.parse(knob).expect("a knob");
    }
    lower(g, 0, &[(Rows, rows as u64)], &dev)
}

/// Steps of a plan by kernel name, ready to launch.
pub fn steps(plan: &Plan) -> Vec<&'static str> {
    let ready = plan.steps.iter().filter(|s| !s.launches().is_empty());
    ready.map(|s| s.kernel.name()).collect()
}

/// Text of a plan's last kernel.
pub fn last_text(plan: &Plan) -> &'static str {
    match plan.steps.last().expect("a step").kernel.source() {
        Source::Fixed { text, .. } => text[Backend::Intel],
        Source::Made(_) => panic!("a made text"),
    }
}

/// The kernel serves prompts wherever it fits.
pub fn tile_plans() {
    let old = ["intel_mxfp4_group", "intel_mxfp4_pf"];
    let new = ["intel_mxfp4_group", "intel_mxfp4_tile"];
    for s in four_cards(512) {
        let rows = |toks: usize| toks * TOP / s.repeat();
        let g = sheets_graph(&s, rows(4096), 1);
        for toks in [65, 66, 512, 2048, 4096] {
            assert_eq!(steps(&tile_plan(&g, rows(toks), "")), new);
            assert_eq!(steps(&tile_plan(&g, rows(toks), ON)), new);
            assert_eq!(steps(&tile_plan(&g, rows(toks), OFF)), old);
        }
        let few = steps(&tile_plan(&g, rows(64), ""));
        assert!(few.iter().all(|name| !new.contains(name)), "{few:?}");
        // Weights and outputs behind others start at whole blocks.
        let g = sheets_graph(&s, rows(65), 3);
        let all = steps(&tile_plan(&g, rows(65), ""));
        assert_eq!(all.iter().filter(|name| **name == new[1]).count(), 3);
        // An input count without whole 16 bytes in two rows.
        let odd = Side { k: 640, ..s };
        let g = sheets_graph(&odd, rows(65), 1);
        assert_eq!(steps(&tile_plan(&g, rows(65), "")), old);
    }
}

/// One launch does both products where the graph allows it.
pub fn both_plans() {
    let sides = four_cards(512);
    let g = both_graph(&sides, 4096, 1);
    let two = ["intel_mxfp4_group", "intel_mxfp4_tile", "intel_mxfp4_tile"];
    let one = ["intel_mxfp4_group", "intel_mxfp4_pair"];
    for toks in [65, 512, 2048, 4096] {
        assert_eq!(steps(&tile_plan(&g, toks, ON)), two);
        assert_eq!(steps(&tile_plan(&g, toks, "")), one);
    }
    // Hidden rows that something else reads need a buffer.
    let mut shared = g.clone();
    let hidden = shared.nodes.len() - 4;
    let node = tessera_graph::NodeId(hidden as u32);
    let ty = &shared.nodes[hidden].ty;
    assert_eq!(ty.shape.0.last(), Some(&DimExpr::Const(sides[0].n as u64)));
    let role = Role::Logits;
    shared.entries[0].outputs.push(Output { role, node });
    assert_eq!(steps(&tile_plan(&shared, 512, "")), two);
}
