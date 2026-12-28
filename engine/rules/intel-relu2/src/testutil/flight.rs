//! Host parity, error bounds and plans for the lanes kernels.

use std::fmt::Write;
use std::path::Path;
use std::thread;

use tessera_graph::{DType, DimExpr, Graph, NodeId, Op, Output, Port, Role, TensorType};
use tessera_lower::{Backend, Compute, Plan, Source, Step};
use tessera_testkit::graphs::{push_node, push_typed};

use super::base::{
    CL_SHIM, HOST_RT, b70_platform, check_ze_limits, e2m1_decode, e8m0_decode, other_platform,
    ref_relu2, round_bf16, run_host_cl,
};
use super::decode::{GraphCfg, dec_graph, lower_dec_at};
use super::down_mix::{dmix_graph, lower_dmix_at};
use super::group::{floats_bytes, gen_f32};
use crate::flight::{Cut, Fixed, Forms, MIX_ENTRY, UP_ENTRY, lanes_text};

/// Picks of one token row.
pub const TOP: usize = 10;

/// Launch sizes that must agree row by row.
pub const LAUNCHES: [usize; 6] = [1, 2, 3, 4, 8, 16];

/// Floats read before a timed launch, past every cache.
const LONG: [u64; 2] = [16_384, 2048];

/// One side of the picked experts at one width.
#[derive(Clone, Copy, Debug)]
pub struct Product {
    pub mix: bool,
    pub n: usize,
    pub k: usize,
    pub count: usize,
    pub first: usize,
    pub split: usize,
    /// Twice the threads, additions as before.
    pub fine: bool,
    /// Tiles that run side by side, where they fit.
    pub near: usize,
    pub bf16: bool,
}

/// Inputs of a launch.
#[derive(Clone)]
pub struct Data {
    pub x: Vec<f32>,
    pub w: Vec<u8>,
    pub ids: Vec<u32>,
    pub gates: Vec<f32>,
}

/// Up and down products as four cards hold them.
pub fn four_cards(count: usize, bf16: bool) -> [Product; 2] {
    let up = Product {
        mix: false,
        n: 1024,
        k: 768,
        count,
        first: 0,
        split: 3,
        fine: false,
        near: 4,
        bf16,
    };
    let down = Product {
        mix: true,
        n: 768,
        k: 1024,
        split: 2,
        ..up
    };
    [up, down]
}

impl Product {
    fn cut(&self) -> Cut {
        let cut = Cut::of([self.n, self.k], [self.n, 0], self.split).expect("a legal cut");
        let cut = if self.fine { cut.finer() } else { cut };
        cut.beside(self.near)
    }

    pub(super) fn fixed(&self) -> Fixed {
        Fixed {
            count: self.count,
            stride: self.n,
            offset: 0,
            repeat: TOP / self.x_rows(),
            first: self.first,
            top: self.mix.then_some(TOP),
        }
    }

    pub(super) fn forms(&self) -> Forms {
        Forms {
            x_bf16: self.bf16,
            y_bf16: self.bf16,
            g_bf16: self.bf16 && self.mix,
            relu2: self.bf16 && !self.mix,
            mid_bf16: self.bf16,
            clamp_bits: 0,
        }
    }

    fn entry(&self) -> &'static str {
        if self.mix { MIX_ENTRY } else { UP_ENTRY }
    }

    fn text(&self) -> &'static str {
        lanes_text(self.cut(), self.fixed(), self.forms())
    }

    /// Input rows of one token row.
    pub fn x_rows(&self) -> usize {
        if self.mix { TOP } else { 1 }
    }

    /// Output values of one token row.
    pub fn outs(&self) -> usize {
        if self.mix { self.n } else { self.n * TOP }
    }

    /// Random inputs. `holes` adds picks of absent experts.
    pub fn data(&self, toks: usize, seed: u64, holes: bool) -> Data {
        let mut state = seed;
        let mut draw = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            state ^ (state >> 29)
        };
        let mut w = vec![0u8; self.count * self.n * self.k / 32 * 17];
        for bytes in w.chunks_mut(8) {
            let word = draw().to_le_bytes();
            bytes.copy_from_slice(&word[..bytes.len()]);
        }
        for (b, block) in w.chunks_mut(17).enumerate() {
            block[0] = if b % 97 == 0 { 0 } else { 119 + block[0] % 10 };
        }
        let mut ids = Vec::with_capacity(toks * TOP);
        for at in 0..toks * TOP {
            let id = self.first + draw() as usize % self.count;
            let gone = holes && at % 7 == 3;
            ids.push(if gone { self.first + self.count } else { id } as u32);
        }
        let round = |v: Vec<f32>| match self.bf16 {
            true => v.into_iter().map(round_bf16).collect(),
            false => v,
        };
        Data {
            x: round(gen_f32(toks * self.x_rows() * self.k, seed ^ 3, 2.5)),
            w,
            ids,
            gates: round(gen_f32(toks * TOP, seed ^ 5, 0.3)),
        }
    }

    /// One output row of one expert times its inputs.
    fn cell<S>(&self, d: &Data, at: [usize; 2], sum: &impl Fn(&[f32], &[u8]) -> S) -> Option<S> {
        let [pick, col] = at;
        let expert = (d.ids[pick] as usize).checked_sub(self.first)?;
        if expert >= self.count {
            return None;
        }
        let row = self.k / 32 * 17;
        let from = (expert * self.n + col) * row;
        let x = pick * self.x_rows() / TOP * self.k;
        Some(sum(&d.x[x..x + self.k], &d.w[from..from + row]))
    }

    /// Every output, each row apart, from sums of one kind.
    fn outputs<S>(
        &self,
        d: &Data,
        sum: impl Fn(&[f32], &[u8]) -> S + Sync,
        finish: impl Fn(&[Option<S>], &[f32]) -> f64 + Sync,
    ) -> Vec<f64> {
        let groups = if self.mix { TOP } else { 1 };
        let rows = d.ids.len() / groups;
        let mut out = vec![0.0; rows * self.n];
        let share = rows.div_ceil(16);
        thread::scope(|s| {
            for (part, out) in out.chunks_mut(share * self.n).enumerate() {
                let (sum, finish) = (&sum, &finish);
                s.spawn(move || {
                    for (i, out) in out.iter_mut().enumerate() {
                        let from = (part * share + i / self.n) * groups;
                        let cells: Vec<_> = (from..from + groups)
                            .map(|pick| self.cell(d, [pick, i % self.n], sum))
                            .collect();
                        *out = finish(&cells, &d.gates[from..from + groups]);
                    }
                });
            }
        });
        out
    }

    /// The outputs the kernels must match bit for bit.
    pub fn expected(&self, d: &Data) -> Vec<f32> {
        let cut = self.cut();
        self.summed(d, |x, w| lane_row(x, w, cut))
    }

    /// The outputs for sums added in some order.
    pub(super) fn summed(&self, d: &Data, sum: impl Fn(&[f32], &[u8]) -> f32 + Sync) -> Vec<f32> {
        let forms = self.forms();
        let round = |on: bool, v: f32| if on { round_bf16(v) } else { v };
        let finish = |cells: &[Option<f32>], gates: &[f32]| {
            let done = match self.mix {
                true => cells.iter().zip(gates).fold(0.0, |acc, (c, g)| match c {
                    Some(v) => g.mul_add(round(forms.mid_bf16, *v), acc),
                    None => acc,
                }),
                false => cells[0].map_or(0.0, |v| ref_relu2(v, forms.relu2, forms.mid_bf16, 0)),
            };
            f64::from(round(forms.y_bf16, done))
        };
        let out = self.outputs(d, sum, finish);
        out.into_iter().map(|v| v as f32).collect()
    }

    /// The same outputs without rounding, for products in f32.
    pub(super) fn exact(&self, d: &Data) -> Vec<f64> {
        assert!(!self.bf16);
        self.outputs(d, exact_row, |cells, gates| {
            let gate = |g: &f32| if self.mix { f64::from(*g) } else { 1.0 };
            let each = cells.iter().zip(gates);
            each.map(|(c, g)| c.map_or(0.0, |v| gate(g) * v)).sum()
        })
    }
}

/// One product sum in the kernels' own order.
fn lane_row(x: &[f32], w: &[u8], cut: Cut) -> f32 {
    let run = cut.units * 128;
    let sums: Vec<f32> = x
        .chunks(run)
        .zip(w.chunks(run / 32 * 17))
        .map(|(x, w)| lane_chunk(x, w))
        .collect();
    let add = |v: &[f32]| v.iter().copied().reduce(|a, b| a + b).expect("a sum");
    let parts: Vec<f32> = sums.chunks(cut.chunks * cut.team).map(add).collect();
    add(&parts)
}

fn lane_chunk(x: &[f32], w: &[u8]) -> f32 {
    let blocks = x.chunks(32).zip(w.chunks(17));
    blocks.fold(0.0, |acc, (x, w)| {
        let mut s = [0.0f32; 4];
        for (i, &xi) in x.iter().enumerate() {
            let code = e2m1_decode(w[1 + i / 2] >> (i % 2 * 4));
            s[i % 4] = code.mul_add(xi, s[i % 4]);
        }
        e8m0_decode(w[0]).mul_add((s[0] + s[1]) + (s[2] + s[3]), acc)
    })
}

/// One product sum, one input after the other.
fn plain_row(x: &[f32], w: &[u8]) -> f32 {
    let weight = |i: usize| {
        let block = &w[i / 32 * 17..];
        e8m0_decode(block[0]) * e2m1_decode(block[1 + i % 32 / 2] >> (i % 2 * 4))
    };
    let each = x.iter().enumerate();
    each.fold(0.0, |acc, (i, xi)| weight(i).mul_add(*xi, acc))
}

/// One product sum in f64.
fn exact_row(x: &[f32], w: &[u8]) -> f64 {
    let blocks = x.chunks(32).zip(w.chunks(17));
    let sum = |(x, w): (&[f32], &[u8])| {
        let code = |i: usize| f64::from(e2m1_decode(w[1 + i / 2] >> (i % 2 * 4)));
        let each = x.iter().enumerate().map(|(i, &xi)| code(i) * f64::from(xi));
        f64::from(e8m0_decode(w[0])) * each.sum::<f64>()
    };
    blocks.map(sum).sum()
}

/// Block reads and lane exchange for the host.
pub(super) const SHIM: &str = r#"
#undef __attribute__
extern const uchar *host_2d(const void *base, int w, int h, int pitch, int x, int y);
extern float host_say(float v, uint lane);
extern float host_most(float v);
static inline uint max(uint a, uint b) { return a > b ? a : b; }
static inline float fabs(float v) { return as_float(as_uint(v) & 0x7fffffffu); }
static inline OV float sub_group_broadcast(float v, uint lane) { return host_say(v, lane); }
static inline OV uint sub_group_broadcast(uint v, uint lane) {
    return as_uint(host_say(as_float(v), lane));
}
static inline float sub_group_reduce_max(float v) { return host_most(v); }
static inline void intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
    const void *b, int w, int h, int p, int2 c, uint *d) {
    const uchar *q = host_2d(b, w, h, p, c.x * 4, c.y) + (size_t)get_sub_group_local_id() * p;
    for (int i = 0; i < 8; i++) d[i] = ((const uint *)q)[i];
}
#define intel_sub_group_block_prefetch_us8(p) (void)(p)
#define intel_sub_group_block_prefetch_ui8(p) (void)(p)
#define __attribute__(x)
"#;

/// Lets the lanes of a thread see each other's values.
pub(super) const EXCHANGE: &str = r#"
static uint g_bank[MAX_T];
static float g_say[2][MAX_T];
static uint publish(float v) {
    uint bank = g_bank[g_tid];
    g_bank[g_tid] = bank ^ 1u;
    g_say[bank][g_tid] = v;
    g_state[g_tid] = 1;
    host_yield();
    return bank;
}
float host_say(float v, uint lane) {
    uint bank = publish(v);
    return g_say[bank][(g_tid & ~15u) + lane];
}
float host_most(float v) {
    uint bank = publish(v);
    float most = v;
    for (uint i = 0; i < 16; i++) {
        float o = g_say[bank][(g_tid & ~15u) + i];
        most = o > most ? o : most;
    }
    return most;
}
uint host_ballot(int on) {
    uint bank = publish(on ? 1.0f : 0.0f), votes = 0;
    for (uint i = 0; i < 16; i++) {
        votes |= (uint)(g_say[bank][(g_tid & ~15u) + i] != 0.0f) << i;
    }
    return votes;
}
"#;

/// Runs the kernel over the rows of a file.
const DRIVER: &str = r#"
#define PICKS (MIX ? 1 : TOP)
#define XROWS (MIX ? TOP : 1)
#define PAD 64
static struct { const real *x; const uchar *w; const uint *ids; const real *g; real *y; } a, all;
#if MIX
#define PORTS const real *, const uchar *, const uint *, const real *, real *
#define PASS a.x, a.w, a.ids, a.g, a.y
#else
#define PORTS const real *, const uchar *, const uint *, real *
#define PASS a.x, a.w, a.ids, a.y
#endif
extern void ENTRY(PORTS);
static void call(void) { ENTRY(PASS); }
// The rules of the 2D block extension, plus no overhang.
const uchar *host_2d(const void *b, int w, int h, int p, int x, int y) {
    int legal = !((uintptr_t)b & 63u) && w >= 64 && !(w & 3) && h >= 1 && p >= w && !(p & 15);
    if (!legal || x < 0 || (x & 3) || y < 0 || x + 32 > w || y + 16 > h) {
        fprintf(stderr, "illegal read w=%d h=%d p=%d x=%d y=%d\n", w, h, p, x, y);
        exit(5);
    }
    return (const uchar *)b + (size_t)y * p + x;
}
static void run(int from, int toks, FILE *out) {
    size_t len = (size_t)toks * PICKS * N;
    real *y = malloc((len + PAD) * sizeof(real));
    memset(y, 0x5a, (len + PAD) * sizeof(real));
    a = all;
    a.x += (size_t)from * XROWS * K;
    a.ids += from * TOP;
    a.g += from * TOP;
    a.y = y;
    run_grid(toks * PICKS * NEAR, N / 16 / NEAR, THREADS, call);
    for (size_t i = len * sizeof(real); i < (len + PAD) * sizeof(real); i++) {
        if (((uchar *)y)[i] != 0x5a) { fprintf(stderr, "wrote past the end\n"); exit(6); }
    }
    fwrite(y, sizeof(real), len, out);
    free(y);
}
static void *part(FILE *f, size_t bytes) {
    void *p = aligned_alloc(64, (bytes + 127) / 64 * 64);
    if (fread(p, 1, bytes, f) != bytes) { fprintf(stderr, "short input\n"); exit(7); }
    return p;
}
int main(void) {
    FILE *in = fopen(IN, "rb"), *out = fopen(OUT, "wb");
    all.x = part(in, (size_t)ROWS * XROWS * K * sizeof(real));
    all.w = part(in, (size_t)COUNT * N * (K / 32) * 17);
    all.ids = part(in, ROWS * TOP * 4);
    all.g = part(in, ROWS * TOP * sizeof(real));
    int launches[] = {LAUNCHES};
    for (size_t i = 0; i < sizeof launches / sizeof *launches; i++) {
        run(0, launches[i], out);
    }
    for (int r = 0; r < ROWS; r++) run(r, 1, out);
    fclose(out);
    return 0;
}
"#;

/// Outputs of each launch, then of every row alone.
fn host_runs(p: &Product, d: &Data, launches: &[usize]) -> Option<Vec<Vec<f32>>> {
    let tag = format!("lanes-{}-{}-{}-{}", p.mix, p.n, p.k, p.bf16);
    let file = |end: &str| Path::new("/tmp").join(format!("{tag}-{}.{end}", std::process::id()));
    let (input, output) = (file("in"), file("out"));
    let rows = d.ids.len() / TOP;
    let mut bytes = Vec::new();
    bytes.extend(floats_bytes(&d.x, p.bf16));
    bytes.extend_from_slice(&d.w);
    bytes.extend(d.ids.iter().flat_map(|v| v.to_le_bytes()));
    bytes.extend(floats_bytes(&d.gates, p.bf16));
    std::fs::write(&input, bytes).expect("write inputs");
    let real = if p.bf16 { "ushort" } else { "float" };
    let sizes: Vec<String> = launches.iter().map(ToString::to_string).collect();
    let mut head = String::from("#define MAX_T 640\n");
    head.push_str(HOST_RT);
    let _ = writeln!(head, "typedef {real} real;");
    for (name, value) in [
        ("MIX", usize::from(p.mix)),
        ("N", p.n),
        ("K", p.k),
        ("COUNT", p.count),
        ("TOP", TOP),
        ("ROWS", rows),
        ("THREADS", 16 * p.cut().split * p.x_rows()),
        ("NEAR", p.cut().near),
    ] {
        let _ = writeln!(head, "#define {name} {value}");
    }
    let _ = writeln!(head, "#define ENTRY {}", p.entry());
    let _ = writeln!(head, "#define LAUNCHES {}", sizes.join(","));
    let _ = writeln!(head, "#define IN {input:?}\n#define OUT {output:?}");
    let units = [("lanes", format!("{CL_SHIM}{SHIM}{}", p.text()))];
    run_host_cl(&tag, &units, &format!("{head}{EXCHANGE}{DRIVER}"));
    let raw = std::fs::read(&output);
    let _ = std::fs::remove_file(&input);
    let _ = std::fs::remove_file(&output);
    let mut vals = floats(&raw.ok()?, p.bf16).into_iter();
    let mut take = |toks: usize| vals.by_ref().take(toks * p.outs()).collect::<Vec<_>>();
    let mut runs: Vec<_> = launches.iter().map(|&toks| take(toks)).collect();
    runs.push(take(rows));
    Some(runs)
}

/// Reads stored floats of either form.
pub(super) fn floats(raw: &[u8], bf16: bool) -> Vec<f32> {
    match bf16 {
        true => (raw.as_chunks::<2>().0.iter())
            .map(|b| super::base::bf2f(u16::from_le_bytes(*b)))
            .collect(),
        false => (raw.as_chunks::<4>().0.iter())
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
    }
}

/// Fails at the first value whose bits differ.
pub fn same_bits(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let bad = (got.iter().zip(want)).position(|(a, b)| a.to_bits() != b.to_bits());
    if let Some(i) = bad {
        panic!("{what}: value {i} is {}, not {}", got[i], want[i]);
    }
}

/// Root mean square distance to the exact sums.
pub(super) fn spread(got: &[f32], exact: &[f64]) -> f64 {
    let each = got.iter().zip(exact);
    let sum: f64 = each.map(|(g, e)| (f64::from(*g) - e).powi(2)).sum();
    (sum / got.len() as f64).sqrt()
}

/// Checks bits per row and split, in f32 the error.
fn check(p: Product, launches: &[usize]) {
    let rows = launches.iter().copied().max().expect("a launch");
    let d = p.data(rows, 11 + p.n as u64, true);
    let want = p.expected(&d);
    let fine = Product { fine: true, ..p };
    let more = (fine.cut() != p.cut()).then_some(fine);
    for p in [p].into_iter().chain(more) {
        let Some(runs) = host_runs(&p, &d, launches) else {
            return;
        };
        let whole = [rows];
        for (run, toks) in runs.iter().zip(launches.iter().chain(&whole)) {
            let what = format!("{p:?} at {toks} rows");
            same_bits(run, &want[..toks * p.outs()], &what);
        }
    }
    if let Some(fine) = more.filter(|_| !p.bf16) {
        let split = fine.cut().split;
        let other = Product { split, ..p }.expected(&d);
        assert!(other != want, "{p:?}: another order must show");
    }
    if !p.bf16 {
        let exact = p.exact(&d);
        let plain = p.summed(&d, plain_row);
        let [ours, plain] = [&want, &plain].map(|got| spread(got, &exact));
        println!("{p:?}: rms error {ours:.3e}, one after the other {plain:.3e}");
        assert!(2.0 * ours <= plain, "{p:?}: {ours:e} is no better");
    }
    let mut broken = d;
    let row = p.k / 32 * 17;
    let expert = (broken.ids[0] as usize - p.first) * p.n;
    for col in expert..expert + p.n {
        broken.w[col * row + 17] += 4;
    }
    let shows = p.expected(&broken) != want;
    assert!(shows, "{p:?}: a changed scale must show");
}

/// Rows never depend on the launch, at every width.
pub fn rows_agree() {
    for bf16 in [false, true] {
        let [up, down] = four_cards(5, bf16);
        check(Product { n: 64, ..up }, &LAUNCHES);
        check(
            Product {
                n: 32,
                first: 128,
                ..down
            },
            &LAUNCHES,
        );
        check(
            Product {
                n: 32,
                k: 4096,
                ..down
            },
            &[1, 3],
        );
        check(Product { count: 2, ..up }, &[1]);
        check(
            Product {
                count: 2,
                near: 1,
                ..down
            },
            &[1],
        );
    }
}

/// The same for cuts of few rows and 64 rows.
pub fn more_rows_agree() {
    // Sixteen users who draft launch 64 rows.
    let [up, down] = four_cards(5, true);
    check(Product { n: 32, ..up }, &[17, 64]);
    check(Product { n: 16, ..down }, &[17, 64]);
    let [up, down] = four_cards(3, false);
    check(
        Product {
            n: 64,
            split: 2,
            ..up
        },
        &[2],
    );
    check(
        Product {
            n: 32,
            split: 4,
            ..down
        },
        &[2],
    );
}

/// Every cut fits 128 registers without spills.
pub fn compile_gate() {
    for bf16 in [false, true] {
        let [up, down] = four_cards(512, bf16);
        let clamped = Forms {
            relu2: true,
            clamp_bits: 16f32.to_bits(),
            ..up.forms()
        };
        let text = lanes_text(up.cut(), up.fixed(), clamped);
        check_ze_limits(text, &format!("lanes-clamped-{bf16}"));
        for p in [
            up,
            Product { split: 2, ..up },
            Product { n: 4096, ..up },
            down,
            Product { split: 4, ..down },
            Product { fine: true, ..down },
            Product { k: 4096, ..down },
        ] {
            let (n, k, split, fine) = (p.n, p.k, p.split, p.fine);
            check_ze_limits(p.text(), &format!("lanes-{n}-{k}-{split}-{fine}-{bf16}"));
        }
    }
}

/// Puts a long read in front of the entry's outputs.
fn behind_a_read(mut g: Graph) -> Graph {
    let ty = TensorType::new(LONG.map(DimExpr::Const).to_vec(), DType::F32);
    let port = g.entries[0].inputs.len() as u32;
    let long = push_node(&mut g, Op::Input { entry: 0, port }, vec![], ty.clone());
    let node: NodeId = push_typed(&mut g, Op::Mean(1), &[long]);
    let role = Role::Logits;
    g.entries[0].inputs.push(Port { role, ty });
    let role = Role::Taps;
    g.entries[0].outputs.insert(0, Output { role, node });
    g
}

/// The step of the picked experts.
fn expert_step(plan: &Plan) -> &Step {
    let ours = |s: &&Step| matches!(s.rule, "intel_mxfp4_dec" | "intel_mxfp4_dmix");
    plan.steps.iter().find(ours).expect("a step of the experts")
}

impl Product {
    /// The weights as plain floats.
    pub fn weights(&self, d: &Data) -> Vec<f32> {
        let blocks = d.w.chunks(17).flat_map(|b| {
            let code = move |i: usize| e2m1_decode(b[1 + i / 2] >> (i % 2 * 4));
            (0..32).map(move |i| e8m0_decode(b[0]) * code(i))
        });
        blocks.collect()
    }

    fn up_graph(&self, x_bf16: bool) -> GraphCfg {
        let [count, top_k, n, k] = [self.count, TOP, self.n, self.k].map(|v| v as u64);
        GraphCfg::new([count, n, k, top_k], x_bf16, self.bf16, 0.0)
    }

    /// The product alone, with ports in bf16 or f32.
    pub fn graph(&self, bf16: bool) -> Graph {
        if !self.mix {
            return dec_graph(self.up_graph(bf16));
        }
        let [count, top, n, k] = [self.count, TOP, self.n, self.k].map(|v| v as u64);
        dmix_graph([count, top, n, k, n, 0], bf16, false)
    }

    /// The plan of one launch on the chip.
    pub fn plan(&self, toks: usize, knob: Option<&str>) -> Plan {
        self.plan_on(&b70_platform(), &self.graph(self.bf16), toks, knob)
    }

    /// The same launch behind a long read.
    pub fn cold_plan(&self, toks: usize, knob: Option<&str>) -> Plan {
        let g = behind_a_read(self.graph(self.bf16));
        let plan = self.plan_on(&b70_platform(), &g, toks, knob);
        assert_eq!(plan.steps[0].rule, "mean", "{toks} rows");
        plan
    }

    fn plan_on(
        &self,
        chip: &tessera_gpukit::platform::Platform,
        g: &Graph,
        toks: usize,
        knob: Option<&str>,
    ) -> Plan {
        let (toks, bf16) = (toks as u64, self.bf16);
        if self.mix {
            return lower_dmix_at(chip, g, toks, bf16, Compute::Bf16, None, knob);
        }
        let side = (g, self.up_graph(bf16));
        lower_dec_at(chip, side, toks, bf16, Compute::Bf16, knob)
    }

    /// Whether `plan` runs the text that `expected` describes.
    fn runs_in(&self, plan: &Plan) -> bool {
        // A plan may expand x to one row a pick.
        let fixed = Fixed {
            repeat: 1,
            ..self.fixed()
        };
        let texts = [self.text(), lanes_text(self.cut(), fixed, self.forms())];
        texts.contains(&self.lanes_in(plan))
    }

    /// The text of the kernel that `plan` runs.
    pub fn lanes_in(&self, plan: &Plan) -> &'static str {
        let step = expert_step(plan);
        assert_eq!(&*step.kernel.entry(), self.entry(), "{:?}", step.kernel);
        match step.kernel.source() {
            Source::Fixed { text, .. } => text[Backend::Intel],
            Source::Made(_) => panic!("a made text"),
        }
    }
}

/// These kernels take 1 to 64 rows on this chip.
pub fn plan_gate() {
    let runs = |p: &Product, plan: &Plan| {
        let ours = |s: &Step| *s.kernel.entry() == *p.entry();
        plan.steps.iter().any(ours)
    };
    for bf16 in [false, true] {
        let [up, down] = four_cards(512, bf16);
        for p in [
            up,
            down,
            Product { n: 4096, ..up },
            Product { k: 4096, ..down },
        ] {
            for toks in LAUNCHES.into_iter().chain([17, 48, 64]) {
                let fine = toks >= 2;
                let p = Product { fine, ..p };
                let plan = p.plan(toks, None);
                assert!(
                    p.runs_in(&plan),
                    "{p:?} at {toks} rows: {:?}",
                    expert_step(&plan).kernel
                );
            }
            for (knob, toks) in [("lane_min_rows=2", 1), ("lane_max_rows=63", 64)] {
                let knob = format!("intel_lined_mxfp4:{knob}");
                assert!(!runs(&p, &p.plan(toks, Some(&knob))), "{p:?} with {knob}");
            }
            for (chip, toks) in [(b70_platform(), 65), (other_platform(), 1)] {
                let plan = p.plan_on(&chip, &p.graph(bf16), toks, None);
                assert!(!runs(&p, &plan), "{p:?} at {toks} rows");
            }
        }
    }
}
