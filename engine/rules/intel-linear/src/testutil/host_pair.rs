//! Host runs of a bf16 kernel beside its f32 form.

use std::process::Command;

use tessera_testkit::Scratch;

use super::fix_constructors;
use super::gemv_mxfp8_v2::opencl::{FIBER_REFS, FIBER_RUNNER, FIBER_SHIM};

/// Sub-group exchange, scalar `exp` and fused adds.
const SHIM: &str = r##"
static inline float sub_group_shuffle_xor(float v, uint m) {
    uint sg = g_cur >> 4u;
    uint lane = g_cur & 15u;
    g_sg_f32[sg][lane] = v;
    sg_sync();
    float r = g_sg_f32[sg][lane ^ m];
    sg_sync();
    return r;
}
static inline uint sub_group_reduce_min(uint v) {
    uint sg = g_cur >> 4u;
    uint lane = g_cur & 15u;
    g_sg_u32[sg][lane] = v;
    sg_sync();
    uint r = g_sg_u32[sg][0];
    for (uint i = 1u; i < 16u; i++) r = min_u32(r, g_sg_u32[sg][i]);
    sg_sync();
    return r;
}
#define exp(x) expf(x)
static inline ushort4 U4(ushort a, ushort b, ushort c, ushort d) {
    return (ushort4){a, b, c, d};
}
static inline float fma1(float a, float b, float c) { return fmaf(a, b, c); }
static inline float4 fma4(float4 a, float4 b, float4 c) {
    return (float4){fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y),
                    fmaf(a.z, b.z, c.z), fmaf(a.w, b.w, c.w)};
}
#undef fma
#define fma(a, b, c) _Generic((c), float4: fma4, default: fma1)((a), (b), (c))
#undef local
#define local static
"##;

/// Clears the f32 macros before the bf16 text.
const UNDEF: &str = r##"
#undef A_PTR
#undef A_LD4
#undef OC_PTR
#undef O_LD4
#undef O_PTR
#undef O_ST4
"##;

/// Runs row batches through `launch`, then `reference`.
const PARITY: &str = r##"
static float draw(float lo, float hi) {
    return lo + (hi - lo) * ((float)(next_u32() & 0xffffffu) / 16777216.0f);
}
static float st0[STATE], st_b[STATE], st_w[STATE], st_c[STATE];
static ushort out_b[MAX_R * ROW_W], out_c[MAX_R * ROW_W];
static float out_w[MAX_R * ROW_W];

static void launch(uint wide, uint first, uint rows, float *keep, void *out);
static int reference(uint rows);

static int fails(const char *what, uint rows, int rc) {
    if (!CONTROL) fprintf(stderr, "%s rows=%u\n", what, rows);
    return rc;
}

static int check(uint rows, uint chain) {
    size_t n = (size_t)rows * ROW_W;
    memcpy(st_b, st0, sizeof st0);
    memcpy(st_w, st0, sizeof st0);
    memcpy(st_c, st0, sizeof st0);
    // A dropped row keeps these and mismatches.
    memset(out_b, 0x7f, sizeof out_b);
    memset(out_w, 0, sizeof out_w);
    memset(out_c, 0x7f, sizeof out_c);
    launch(0u, 0u, rows, st_b, out_b);
    launch(1u, 0u, rows, st_w, out_w);
    for (size_t i = 0u; i < n; i++)
        if (out_b[i] != f2bf(out_w[i])) return fails("WIDE_MISMATCH", rows, 4);
    if (memcmp(st_b, st_w, sizeof st_b) != 0) return fails("WIDE_STATE", rows, 4);
    if (!chain) return 0;
    for (uint r = 0u; r < rows; r++) launch(0u, r, 1u, st_c, out_c);
    if (memcmp(out_b, out_c, n * 2u) != 0) return fails("ROW_MISMATCH", rows, 6);
    if (memcmp(st_b, st_c, sizeof st_b) != 0) return fails("ROW_STATE", rows, 6);
    return reference(rows);
}

static uint g_caught, g_all;

static int batches(const uint *sizes, uint cases) {
    static uint slots[MAX_R], pos[MAX_R];
    g_slots = slots;
    g_pos = pos;
    // Each slot on its row, then slots with several rows.
    for (uint share = 1u; share <= 4u; share *= 4u) for (uint c = 0u; c < cases; c++) {
        uint rows = sizes[c];
        for (uint r = 0u; r < rows; r++) {
            slots[r] = ((r / share) * 5u + 11u) % SEQS;
            // Every fifth slot restarts at 0, the rest continue.
            uint fresh = slots[r] % 5u == 0u && (r / (SEQS * share)) % 2u == 0u;
            pos[r] = fresh ? r % share : 100u + r;
        }
        for (uint pad = 0u; pad < 2u; pad++) {
            // Padding rows repeat the last position.
            for (uint r = 1u; pad && r < rows; r++)
                if (slots[r] == slots[r - 1u]) pos[r] = pos[r - 1u];
            int rc = check(rows, !pad && !CONTROL);
            if (rc && !CONTROL) return rc;
            g_caught += rc != 0;
            g_all++;
        }
    }
    return 0;
}
"##;

/// A host program of the f32 and the bf16 kernels.
pub(super) struct Pair<'a> {
    /// Defines, then a shim after the shared ones.
    pub head: [&'a str; 2],
    pub wide: String,
    pub narrow: &'a str,
    /// One text replacement in `narrow`, for a control.
    pub edit: Option<(&'a str, &'a str)>,
    /// Fiber entries, then launches and `main`.
    pub tail: [&'a str; 2],
}

impl Pair<'_> {
    pub(super) fn source(&self) -> String {
        let fix = |s: &str| {
            let s = s.replace("local const float *", "const float *");
            let s = s.replace("local const uchar *", "const uchar *");
            fix_constructors(&s).replace("(ushort4)(", "U4(")
        };
        let mut narrow = self.narrow.to_string();
        if let Some((from, to)) = self.edit {
            assert!(narrow.contains(from), "the control edits {from}");
            narrow = narrow.replace(from, to);
        }
        let grid = FIBER_RUNNER.find("static void run_grid");
        [
            &format!("#define CONTROL {}", u8::from(self.edit.is_some())),
            self.head[0],
            FIBER_SHIM,
            SHIM,
            self.head[1],
            &fix(&self.wide),
            UNDEF,
            &fix(&narrow),
            self.tail[0],
            &FIBER_RUNNER[grid.expect("grid loop")..],
            FIBER_REFS,
            PARITY,
            self.tail[1],
        ]
        .join("\n")
    }
}

/// Runs one host program and checks its last line.
pub(super) fn run_host(tag: &str, src: &str, want: &str) {
    if Command::new("clang").arg("--version").output().is_err() {
        eprintln!("clang unavailable, skipping {tag}");
        return;
    }
    let dir = Scratch::new(tag);
    let (c, bin) = (dir.join("main.c"), dir.join("main"));
    std::fs::write(&c, src).unwrap();
    let cc = Command::new("clang")
        .args(["-O2", "-ffp-contract=off", "-w", "-x", "c"])
        .arg(&c)
        .arg("-o")
        .arg(&bin)
        .arg("-lm")
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&cc.stderr);
    assert!(cc.status.success(), "{tag}: {text}");
    let run = Command::new(&bin).output().unwrap();
    let out = String::from_utf8_lossy(&run.stdout);
    let err = String::from_utf8_lossy(&run.stderr);
    println!("{tag}\n{out}{err}");
    assert!(run.status.success() && out.ends_with(want), "{tag}: {want}");
}
