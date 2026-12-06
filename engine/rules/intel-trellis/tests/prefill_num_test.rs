use tessera_intel_trellis as _;

/// The kernel text these tests compile, verbatim.
const PREFILL: &str = include_str!("../src/prefill.kernel");
/// The rules that pick the rotated epilogue.
const RULE: &str = include_str!("../src/prefill.rs");

/// OpenCL names and a mutex plus condvar barrier.
const HEAD: &str = r#"
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef unsigned uint;
typedef unsigned long ulong;
typedef unsigned short ushort;
typedef unsigned char uchar;
typedef uint uint4 __attribute__((ext_vector_type(4)));
#define local
#define global
#define CLK_LOCAL_MEM_FENCE 1
static inline uint4 vload4(int o, const uint *p) {
    return (uint4){p[4 * o], p[4 * o + 1], p[4 * o + 2], p[4 * o + 3]};
}
#define THREADS 256
static pthread_mutex_t bar_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t bar_cv = PTHREAD_COND_INITIALIZER;
static int bar_cnt = 0, bar_gen = 0;
static inline void bar_wait(void) {
    pthread_mutex_lock(&bar_mu);
    int gen = bar_gen;
    if (++bar_cnt == THREADS) {
        bar_cnt = 0;
        bar_gen++;
        pthread_cond_broadcast(&bar_cv);
    } else {
        while (gen == bar_gen) pthread_cond_wait(&bar_cv, &bar_mu);
    }
    pthread_mutex_unlock(&bar_mu);
}
static void (*bar_pre)(void), (*bar_post)(void);
static inline void wg_barrier(void) {
    if (bar_pre) bar_pre();
    bar_wait();
    if (bar_post) bar_post();
}
#define barrier(x) wg_barrier()
"#;

/// Both drivers, dispatched on the first argument.
const DRIVERS: &str = r#"
#define PRE_FRAG 4096u
#define GUARD 128u
#define SENT 0x7f807f80u

static unsigned rng = 2463534242u;

static unsigned next(void) {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return rng;
}

static void spawn(void *(*fn)(void *)) {
    pthread_t th[THREADS];
    for (uint i = 0; i < THREADS; i++) pthread_create(&th[i], 0, fn, (void *)(size_t)i);
    for (uint i = 0; i < THREADS; i++) pthread_join(th[i], 0);
}

static ushort xrot[64 * 128];
static uint out[PRE_FRAG + GUARD], ref[PRE_FRAG];
static bool rot_out = 1;
static __thread uint sg, lane, t, ob, nblk;

static void *rot_run(void *arg) {
    uint tid = (uint)(size_t)arg;
    sg = tid >> 4u;
    lane = tid & 15u;
__ROT__
    return 0;
}

static int rot_main(uint rows) {
    uint nr = rows < 64u ? rows : 64u;
    for (uint r = 0; r < 64u; r++)
        for (uint j = 0; j < 128u; j++)
            xrot[r * 128u + j] = r < nr ? (ushort)(0x3c00u + (next() % 0x0200u)) : 0u;
    for (uint i = 0; i < PRE_FRAG; i++) { ref[i] = 0u; out[i] = SENT; }
    for (uint i = PRE_FRAG; i < PRE_FRAG + GUARD; i++) out[i] = SENT;
    for (uint s = 0; s < 16u; s++)
        for (uint l = 0; l < 16u; l++) prep_pack(xrot, s, l, ref);
    spawn(rot_run);
    uint bad = 0u, unwritten = 0u, spill = 0u;
    for (uint i = 0; i < PRE_FRAG; i++) {
        if (out[i] == SENT) unwritten++;
        if (out[i] != ref[i]) bad++;
    }
    for (uint i = PRE_FRAG; i < PRE_FRAG + GUARD; i++)
        if (out[i] != SENT) spill++;
    printf("rot rows=%u bad=%u unwritten=%u spill=%u\n", rows, bad, unwritten, spill);
    return (bad == 0u && unwritten == 0u && spill == 0u) ? 0 : 1;
}

int main(int argc, char **argv) {
    (void)argc;
    return rot_main((uint)atoi(argv[1]));
}
"#;

/// The source between `marker` and its matching closing brace.
fn braced(src: &str, marker: &str) -> String {
    let at = src.find(marker).expect("marker");
    let mut depth = 0i32;
    let mut end = at;
    for (i, c) in src[at..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    end = at + i + 1;
                    break;
                }
            }
            _ => {}
        }
    }
    src[at..end].to_string()
}

/// One `static inline void` kernel helper, verbatim.
fn helper(src: &str, name: &str) -> String {
    braced(src, &format!("static inline void {name}("))
}

/// The last `if (rot_out)` block, the fragment repack.
fn rot_block(src: &str) -> String {
    let at = src.rfind("    if (rot_out) {").expect("repack");
    braced(&src[at..], "if (rot_out) {")
}

/// The C file both harnesses compile.
fn harness() -> String {
    let mut c = String::from(HEAD);
    c.push_str(&helper(PREFILL, "prep_pack"));
    c.push('\n');
    c.push_str(&DRIVERS.replace("__ROT__", &rot_block(PREFILL)));
    c
}

/// Compiles one harness, returning its directory and binary.
fn build(tag: &str, body: &str, flags: &[&str]) -> (std::path::PathBuf, std::path::PathBuf) {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("prefill.c");
    std::fs::write(&src, body).unwrap();
    let bin = dir.join("prefill");
    let mut built = false;
    for cc in [
        "clang",
        "icx",
        "/opt/intel/oneapi/compiler/latest/bin/icx",
        "gcc",
    ] {
        if let Ok(out) = std::process::Command::new(cc)
            .arg(&src)
            .arg("-O2")
            .arg("-o")
            .arg(&bin)
            .arg("-lm")
            .arg("-lpthread")
            .args(flags)
            .output()
            && out.status.success()
        {
            built = true;
            break;
        }
    }
    assert!(built, "{tag}: the harness needs a C compiler");
    (dir, bin)
}

/// Runs one harness and returns what it printed.
fn run(bin: &std::path::Path, args: &[&str]) -> String {
    let out = std::process::Command::new(bin).args(args).output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    let err = String::from_utf8_lossy(&out.stderr).to_string();
    println!("{text}");
    assert!(out.status.success(), "{text}{err}");
    text
}

/// Repack and prep_pack, verbatim from the kernel.
#[test]
fn rot_repack_round_trips() {
    let (dir, bin) = build("rot", &harness(), &["-DTRELLIS_K2=6"]);
    for rows in ["32", "64"] {
        let text = run(&bin, &[rows]);
        let want = format!("rot rows={rows} bad=0 unwritten=0 spill=0");
        assert!(text.contains(&want), "rows={rows}: repack mismatch: {text}");
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        PREFILL.contains("uint row = sg * 4u + (lane >> 2u);"),
        "repack rows must cover the tile once"
    );
    assert!(
        PREFILL.contains("uint quad = (lane & 3u) << 1u;"),
        "repack must use the prep_pack quad"
    );
    assert!(
        RULE.contains("let gate_post = PTR_ROT_OUT"),
        "only the picked gate rotates"
    );
    assert!(
        !RULE.contains("post: PTR_ROT_OUT"),
        "dense plans never pick the rotated epilogue"
    );
}
