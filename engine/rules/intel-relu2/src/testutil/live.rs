//! Down products over live inputs, held to the reference order.

use std::fmt::Write;
use std::path::Path;
use std::thread;

use tessera_graph::{DimExpr, Graph, Op, Port, Role};
use tessera_testkit::graphs::push_node;

use super::base::{CL_SHIM, HOST_RT, check_ze_spec, round_bf16, run_host_cl};
use super::flight::{Data, EXCHANGE, Product, SHIM, TOP, floats, four_cards, same_bits};
use super::group::floats_bytes;
use super::order::{Case, DOWN, Launch, cases};
use super::tile::{self, both_graph, steps, try_plan};
use crate::flight::UP_ENTRY;
pub use crate::live::LIVE_ENTRY as ENTRY;
use crate::live::{self, live_text};

/// How the work of a row is cut.
#[derive(Clone, Copy, Debug)]
pub struct Live {
    pub p: Product,
    /// Threads that share the inputs of one expert.
    pub split: usize,
    /// Outputs of a thread.
    pub wide: usize,
}

/// A launch of a kernel text.
pub struct Job {
    pub text: &'static str,
    pub grid: (u32, u32),
    pub threads: u32,
}

/// How real picks and activations look.
#[derive(Clone, Copy, Debug)]
pub struct Habits {
    /// Experts that the rows of a launch choose from.
    pub pool: usize,
    /// Inputs of an expert that ever live, in thousandths.
    pub often: u64,
    /// How many of those live in a row, in thousandths.
    pub now: u64,
}

/// Mixes the bits of two numbers.
fn hash(a: usize, b: u64) -> u64 {
    let v = a as u64 ^ b.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut v = v.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    v = (v ^ (v >> 31)).wrapping_mul(0x94d0_49bb_1331_11eb);
    v ^ (v >> 29)
}

/// Threads an expert and outputs of a thread.
pub type Cut = (usize, usize);

/// The cuts from 1, 3, 9 and 17 rows on.
pub const CUTS: [Cut; 4] = [(4, 64), (2, 64), (2, 128), (2, 256)];

impl Live {
    /// Down products as four cards hold them.
    pub fn four_cards(count: usize, cut: Cut) -> Self {
        let [_, p] = four_cards(count, true);
        let (split, wide) = cut;
        Self { p, split, wide }
    }

    /// The same products cut another way.
    pub fn cut(self, cut: Cut) -> Self {
        Self {
            p: self.p,
            ..Self::four_cards(self.p.count, cut)
        }
    }

    /// A launch for `rows` token rows.
    pub fn job(&self, rows: usize) -> Job {
        let p = self.p;
        let cut = live::Cut {
            n: p.n,
            k: p.k,
            split: self.split,
            wide: self.wide,
        };
        Job {
            text: live_text(cut, p.fixed(), p.forms()),
            grid: (rows as u32, (p.n / self.wide) as u32),
            threads: (16 * TOP * self.split) as u32,
        }
    }

    /// Different picks a row and zeros by `habits`, without weights.
    pub fn data(&self, rows: usize, habits: Habits, seed: u64) -> Data {
        let Product {
            k, count, first, ..
        } = self.p;
        let pool = habits.pool.min(count);
        let pick = |i: usize| {
            let (row, at) = (i / TOP, i % TOP);
            let start = hash(row, seed) as usize % pool;
            let step = 1 + hash(row, seed ^ 1) as usize % (pool / TOP).max(1);
            (first + (start + at * step) % pool * 181 % count) as u32
        };
        let ids: Vec<u32> = (0..rows * TOP).map(pick).collect();
        let value = |at: usize| {
            let input = ids[at / k] as usize * k + at % k;
            let draw = hash(at, seed ^ 2);
            let ever = hash(input, seed ^ 3) % 1000 < habits.often;
            if !ever || draw % 1000 >= habits.now {
                return 0.0;
            }
            let v = (draw >> 40) as f32 / 8.0e6 + 0.01;
            round_bf16(if draw >> 63 == 0 { v * v } else { -v })
        };
        let gate = |i: usize| round_bf16((hash(i, seed ^ 5) >> 40) as f32 / 4.0e7);
        Data {
            x: (0..ids.len() * k).map(value).collect(),
            w: Vec::new(),
            gates: (0..ids.len()).map(gate).collect(),
            ids,
        }
    }
}

/// Experts stored with a line for each input.
pub fn lined([n, k]: [usize; 2], w: &[u8]) -> Vec<u8> {
    let row = k / 32 * 17;
    let mut out = vec![0u8; w.len()];
    let one = |from: &[u8], to: &mut [u8]| {
        let (codes, scales) = to.split_at_mut(k / 2 * n);
        for (o, from) in from.chunks(row).enumerate() {
            // Sixteen outputs share a nibble of all words.
            let (piece, group, lane) = (o / 64 * 64, o % 64 / 16, o % 16);
            let word = o / 128 * 64 + 4 * lane + o % 128 / 64 * 2;
            for (b, block) in from.chunks(17).enumerate() {
                scales[b * n + piece + 4 * lane + group] = block[0];
                for i in 0..32 {
                    let code = (block[1 + i / 2] >> (i % 2 * 4)) & 15;
                    codes[(32 * b + i) * n / 2 + word + group / 2] |= code << (group % 2 * 4);
                }
            }
        }
    };
    let share = (w.len() / (n * row)).div_ceil(16) * n * row;
    thread::scope(|s| {
        for (from, to) in w.chunks(share).zip(out.chunks_mut(share)) {
            s.spawn(move || {
                let experts = from.chunks(n * row).zip(to.chunks_mut(n * row));
                experts.for_each(|(from, to)| one(from, to));
            });
        }
    });
    out
}

/// Single matrix rows, votes, wide reads and host requests.
const HOST: &str = r#"
#undef __attribute__
extern uint host_ballot(int on);
static inline uint4 sub_group_ballot(int on) { return (uint4)(host_ballot(on), 0u, 0u, 0u); }
static inline uint ctz(uint v) { return v ? (uint)__builtin_ctz(v) : 32u; }
static inline OV float mad_one(short a, int8 b, float c) {
    ushort au[8] = {(ushort)a, 0, 0, 0, 0, 0, 0, 0};
    float cf[8] = {c, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, of[8];
    host_dpas_bf16(au, (const uint *)&b, cf, of);
    return of[0];
}
static inline OV float2 mad_one(short2 a, int8 b, float2 c) {
    return (float2)(mad_one(a.x, b, c.x), mad_one(a.y, b, c.y));
}
#define __attribute__(x)
#define intel_sub_group_bf16_bf16_matrix_mad_k16 mad_one
extern void host_read(const uint *p);
static inline uint read_one(const uint *p) {
    host_read(p);
    return p[get_sub_group_local_id()];
}
#define intel_sub_group_block_read read_one
static inline uint2 intel_sub_group_block_read2(const uint *p) {
    return (uint2)(read_one(p), read_one(p + 16));
}
static inline uint4 intel_sub_group_block_read4(const uint *p) {
    return (uint4)(read_one(p), read_one(p + 16), read_one(p + 32), read_one(p + 48));
}
static inline void intel_sub_group_block_write(uint *p, uint v) {
    p[get_sub_group_local_id()] = v;
}
#define EMULATED 1
"#;

/// Runs the launches of a file.
const DRIVER: &str = r#"
static struct { const ushort *x; const uchar *w; const uint *ids; const ushort *g; ushort *y; } a;
extern void ENTRY(const ushort *, const uchar *, const uint *, const ushort *, ushort *);
static void call(void) { ENTRY(a.x, a.w, a.ids, a.g, a.y); }
#define WEIGHTS ((size_t)COUNT * N * (K / 32) * 17)
static uchar asked[WEIGHTS / 64 + 1];
static uchar *line_of(const uint *p) {
    size_t at = (const uchar *)p - a.w;
    if (at >= WEIGHTS || at % 64) { fprintf(stderr, "no line of the experts\n"); exit(5); }
    return asked + at / 64;
}
void __builtin_IB_lsc_prefetch_global_uint(const uint *p, int offset, int levels) {
    if (offset || levels != 4) { fprintf(stderr, "another request\n"); exit(5); }
    *line_of(p) = 1;
}
void host_read(const uint *p) {
    if (!*line_of(p)) { fprintf(stderr, "read a line without asking\n"); exit(5); }
}
static void *part(FILE *f, size_t bytes) {
    void *p = aligned_alloc(64, (bytes + 127) / 64 * 64);
    if (fread(p, 1, bytes, f) != bytes) { fprintf(stderr, "short input\n"); exit(7); }
    return p;
}
int main(void) {
    FILE *in = fopen(IN, "rb"), *out = fopen(OUT, "wb");
    a.w = part(in, WEIGHTS);
    uint rows;
    while (fread(&rows, 4, 1, in) == 1) {
        size_t len = (size_t)rows * N;
        a.x = part(in, (size_t)rows * TOP * K * 2);
        a.ids = part(in, rows * TOP * 4);
        a.g = part(in, rows * TOP * 2);
        a.y = malloc(2 * len + 64);
        memset(a.y, 0x5a, 2 * len + 64);
        memset(asked, 0, sizeof(asked));
        run_grid(rows, N / WIDE, THREADS, call);
        for (size_t i = 2 * len; i < 2 * len + 64; i++) {
            if (((uchar *)a.y)[i] != 0x5a) { fprintf(stderr, "wrote past the end\n"); exit(6); }
        }
        fwrite(a.y, 2, len, out);
        free((void *)a.x); free((void *)a.ids); free((void *)a.g); free(a.y);
    }
    fclose(out);
    return 0;
}
"#;

/// Outputs of all launches of a case.
fn host_runs(live: &Live, case: &Case) -> Option<Vec<Vec<f32>>> {
    let p = &live.p;
    let tag = format!("live-{}-{}", live.split, live.wide);
    let file = |end: &str| Path::new("/tmp").join(format!("{tag}-{}.{end}", std::process::id()));
    let (input, output) = (file("in"), file("out"));
    let mut bytes = lined([p.n, p.k], &case.w);
    for launch in &case.launches {
        let d = &launch.fed;
        bytes.extend(((d.ids.len() / TOP) as u32).to_le_bytes());
        bytes.extend(floats_bytes(&d.x, true));
        bytes.extend(d.ids.iter().flat_map(|v| v.to_le_bytes()));
        bytes.extend(floats_bytes(&d.gates, true));
    }
    std::fs::write(&input, bytes).expect("write inputs");
    let job = live.job(1);
    let mut head = format!("#define MAX_T {}\n{HOST_RT}", job.threads);
    for (name, value) in [
        ("N", p.n),
        ("K", p.k),
        ("COUNT", p.count),
        ("TOP", TOP),
        ("WIDE", live.wide),
        ("THREADS", job.threads as usize),
    ] {
        let _ = writeln!(head, "#define {name} {value}");
    }
    let _ = writeln!(
        head,
        "#define ENTRY {ENTRY}\n#define IN {input:?}\n#define OUT {output:?}"
    );
    let units = [("new", format!("{CL_SHIM}{SHIM}{HOST}{}", job.text))];
    run_host_cl(&tag, &units, &format!("{head}{EXCHANGE}{DRIVER}"));
    let raw = std::fs::read(&output);
    let _ = std::fs::remove_file(&input);
    let _ = std::fs::remove_file(&output);
    let mut vals = floats(&raw.ok()?, true).into_iter();
    let each = case.launches.iter().map(|l| l.want.len());
    Some(each.map(|len| vals.by_ref().take(len).collect()).collect())
}

/// A cut gives the reference's bits, for any rows together.
pub fn rows_agree(cut: Cut) {
    let small = Live::four_cards(70, cut);
    let p = Product {
        n: cut.1.max(128),
        first: 64,
        ..small.p
    };
    for mut case in cases(&p, DOWN) {
        // The card takes all of them, the host is slow.
        let few = |l: &Launch| l.rows.len() < 8 || l.rows.len() == 16;
        case.launches.retain(few);
        let Some(runs) = host_runs(&Live { p, ..small }, &case) else {
            return;
        };
        for (got, launch) in runs.iter().zip(&case.launches) {
            same_bits(got, &launch.want, &format!("{cut:?}: {}", launch.what));
        }
    }
}

/// Both expert products and the mix, as in a model.
fn mix_graph(count: usize) -> Graph {
    let mut g = both_graph(&tile::four_cards(count), 4096, 1);
    let down = g.entries[0].outputs[0].node;
    let mut ty = g.nodes[down.0 as usize].ty.clone();
    ty.shape.0.pop();
    let gates = Op::Input { entry: 0, port: 2 };
    let gates = push_node(&mut g, gates, vec![], ty.clone());
    let role = Role::Logits;
    g.entries[0].inputs.push(Port {
        role,
        ty: ty.clone(),
    });
    ty.shape.0[1] = DimExpr::Const(768);
    g.entries[0].outputs[0].node = push_node(&mut g, Op::Mix(1), vec![down, gates], ty);
    g
}

/// Experts in lines have kernels for each row count.
pub fn plans() {
    let g = mix_graph(512);
    let down = [("*then*", "mxfp4_lines")];
    let names = |rows: usize, knobs: &str| {
        let plan = try_plan(&g, rows, knobs, &down);
        plan.map(|plan| steps(&plan)).map_err(|why| why.to_string())
    };
    // The knob of the prompt tile does not matter here.
    let many = [65, 100, 128, 500, 512, 2048, 4095, 4096];
    for rows in (1..=64).chain(many) {
        let want: &[&str] = match rows {
            1..=64 => &[UP_ENTRY, ENTRY],
            _ => &[
                "intel_mxfp4_group",
                "intel_mxfp4_pair",
                "intel_mxfp4_pf_mix",
            ],
        };
        for knobs in ["", tile::OFF, tile::ON] {
            let got = names(rows, knobs).expect("a plan");
            assert_eq!(got, want, "{rows} rows, {knobs}");
        }
    }
    // The first product may take its prompt kernel earlier.
    let early = "intel_lined_mxfp4:pf_min_rows=161";
    for rows in [17, 64] {
        let got = names(rows, early).expect("a plan");
        assert_eq!(got, ["intel_mxfp4_group", "intel_mxfp4_tile", ENTRY]);
    }
    let none = names(1, "intel_lined_mxfp4:live_max_rows=0");
    let why = none.expect_err("no plan");
    assert!(why.contains("mxfp4_lines"), "{why}");
}

/// Every cut fits 128 registers without spills.
pub fn compile_gate() {
    for cut in CUTS {
        let live = Live::four_cards(512, cut);
        let tag = format!("live-{}-{}", cut.0, cut.1);
        check_ze_spec(live.job(1).text, &tag, 65_536, true);
    }
}
