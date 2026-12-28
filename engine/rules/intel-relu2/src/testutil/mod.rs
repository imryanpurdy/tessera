//! Shared Intel Xe2 MXFP4 test utilities and parity harnesses.
#![allow(dead_code)]

pub mod decode;
pub mod down_mix;
pub mod group;
pub mod lanes;
pub mod live;
pub mod order;
pub mod pf_mix;
pub mod prefill;
pub mod tile;

use std::path::Path;
use std::process::Command;

use tessera_gpukit::platform::{Asked, Platform};
use tessera_lower::{Device, Limits};

/// Builds a synthetic Intel Xe2 platform for `arch`.
pub(crate) fn xe2_platform(arch: &str) -> Platform {
    let limits = Limits {
        lanes: 32,
        group_bytes: 64 * 1024,
        ..Limits::assumed()
    };
    let name = format!("Intel Xe2 ({arch})");
    Platform::new(Asked {
        arch: arch.into(),
        backend: "intel",
        bandwidth: 608e9,
        driver: String::new(),
        integrated: false,
        limits,
        memory: 30 << 30,
        name,
        units: 32,
    })
}

/// Builds a synthetic Intel Arc Pro B70 (`0xe223`) platform.
pub fn b70_platform() -> Platform {
    xe2_platform("0xe223")
}

/// Builds a non-B70 Xe2 platform for negative lowering gates.
pub(crate) fn other_platform() -> Platform {
    xe2_platform("0xe20b")
}

/// Knobs for prompts of 161 picks, each product alone.
pub(crate) const ALONE: &str = "intel_picked_mxfp4:pf_min_rows=161 intel_picked_mxfp4:pf_tile=0";

/// `dev` with some knobs turned.
pub(crate) fn with_knobs(mut dev: Device, knobs: &str) -> Device {
    for knob in knobs.split_whitespace() {
        dev.knobs.parse(knob).expect("a knob");
    }
    dev
}

/// Extracts integer values following `key` inside `.ze_info` text.
pub(crate) fn ze_fields(info: &str, key: &str) -> Vec<usize> {
    info.lines()
        .filter_map(|line| {
            let rest = line.split_once(key)?.1.trim_start();
            let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
            digits.parse::<usize>().ok()
        })
        .collect()
}

/// Compiles OpenCL text for `0xe223` and asserts zero spills.
pub(crate) fn check_ze_limits(text: &str, tag: &str) {
    check_ze_spec(text, tag, 65_536, false);
}

/// Compiles OpenCL text for `0xe223` with SLM and DPAS checks.
pub(crate) fn check_ze_spec(text: &str, tag: &str, max_slm: usize, need_dpas: bool) {
    let dir = Path::new("/tmp").join(format!("tessera-relu2-ze-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    let src = dir.join("kernel.cl");
    let out = dir.join("out");
    std::fs::write(&src, text).expect("write kernel");
    std::fs::create_dir_all(&out).expect("out dir");
    let Ok(run) = Command::new("ocloc")
        .args(["compile", "-file"])
        .arg(&src)
        .args(["-device", "0xe223", "-out_dir"])
        .arg(&out)
        .args(["-options", ""])
        .output()
    else {
        let _ = std::fs::remove_dir_all(&dir);
        eprintln!("ocloc unavailable, skipping ze gate for {tag}");
        return;
    };
    let log = format!(
        "{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(
        run.status.success() && !log.contains("Build failed"),
        "{tag}: ocloc failed:\n{log}"
    );
    for line in log.lines() {
        assert!(
            !line.contains("warning:") && !line.contains("error:"),
            "{tag}: ocloc diagnostic:\n{log}"
        );
    }
    let bin = std::fs::read_dir(&out)
        .expect("out dir")
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|x| x == "bin"))
        .unwrap_or_else(|| panic!("{tag}: ocloc emitted no .bin:\n{log}"));
    let Ok(elf) = Command::new("readelf")
        .args(["-p", ".ze_info"])
        .arg(&bin)
        .output()
    else {
        let _ = std::fs::remove_dir_all(&dir);
        return;
    };
    let info = String::from_utf8_lossy(&elf.stdout).to_string();
    let grfs = ze_fields(&info, "grf_count:");
    let slms = ze_fields(&info, "slm_size:");
    let spills = ze_fields(&info, "spill_size:");
    let spill_mem = ze_fields(&info, "spill_mem_size:");
    assert!(!grfs.is_empty(), "{tag}: missing grf_count in .ze_info");
    assert!(
        grfs.iter().all(|&g| g <= 128),
        "{tag}: grf_count {grfs:?} exceeds 128"
    );
    assert!(
        slms.iter().all(|&s| s <= max_slm),
        "{tag}: slm_size {slms:?} exceeds {max_slm}"
    );
    if need_dpas {
        assert!(
            info.contains("has_dpas:") && info.contains("true"),
            "{tag}: missing has_dpas: true in .ze_info"
        );
    }
    assert!(
        spills.iter().all(|&s| s == 0) && spill_mem.iter().all(|&s| s == 0),
        "{tag}: non-zero spill {spills:?} {spill_mem:?}"
    );
    assert!(
        !info.to_lowercase().contains("scratch"),
        "{tag}: .ze_info reports scratch:\n{info}"
    );
    let secs = Command::new("readelf")
        .args(["-S"])
        .arg(&bin)
        .output()
        .expect("readelf sections");
    assert!(
        !String::from_utf8_lossy(&secs.stdout)
            .to_lowercase()
            .contains("scratch"),
        "{tag}: scratch section in device binary"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Rounds f32 to BF16 bits using round-to-nearest-even.
pub(crate) fn f2bf(x: f32) -> u16 {
    let b = x.to_bits();
    ((b.wrapping_add(0x7fff).wrapping_add((b >> 16) & 1)) >> 16) as u16
}

/// Encodes an f32 slice into little-endian BF16 bytes.
pub fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f2bf(v).to_le_bytes());
    }
    out
}

/// Widens BF16 bits to f32.
pub(crate) fn bf2f(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

/// Rounds f32 through BF16 precision.
pub(crate) fn round_bf16(x: f32) -> f32 {
    bf2f(f2bf(x))
}

/// Exact OCP E2M1 4-bit nibble decode matching `widen_e2m1`.
pub(crate) fn e2m1_decode(nib: u8) -> f32 {
    let bits = u32::from(nib & 0x0f);
    let sign = (bits & 0x8) << 28;
    let mag = bits & 0x7;
    let body = match mag {
        0 => 0,
        1 => 0x3f00_0000,
        _ => (mag + 252) << 22,
    };
    f32::from_bits(sign | body)
}

/// Exact OCP UE8M0 scale decode matching `block.rs:e8m0_scale`.
pub(crate) fn e8m0_decode(eb: u8) -> f32 {
    f32::from_bits(u32::from(eb) << 23)
}

/// Packs one 32-element MXFP4 block (1 UE8M0 + 16 nibble bytes).
pub(crate) fn pack_mx4_block(eb: u8, nibs: &[u8; 32]) -> [u8; 17] {
    let mut out = [0u8; 17];
    out[0] = eb;
    for pair in 0..16 {
        out[1 + pair] = (nibs[2 * pair] & 0x0f) | ((nibs[2 * pair + 1] & 0x0f) << 4);
    }
    out
}

/// Generates deterministic MXFP4 weights exercising all nibbles and scales.
pub(crate) fn pack_mx4_edge(count: usize, stride: usize, k: usize, seed: u64) -> Vec<u8> {
    assert!(k.is_multiple_of(32), "k must be divisible by 32");
    let blks = k / 32;
    let scales: [u8; 6] = [0, 1, 100, 127, 134, 140];
    let mut out = Vec::with_capacity(count * stride * blks * 17);
    let mut st = seed ^ 0x9e37_79b9_7f4a_7c15;
    for e in 0..count {
        for c in 0..stride {
            for b in 0..blks {
                st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let eb = if e == 0 && c == 0 && b < scales.len() {
                    scales[b]
                } else {
                    124 + ((st >> 56) as u8 % 8)
                };
                let mut nibs = [0u8; 32];
                for (j, slot) in nibs.iter_mut().enumerate() {
                    if e == 0 && c == 0 && b == 0 {
                        *slot = (j & 15) as u8;
                    } else {
                        st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                        *slot = ((st >> 60) & 15) as u8;
                    }
                }
                out.extend_from_slice(&pack_mx4_block(eb, &nibs));
            }
        }
    }
    out
}

/// Exact f32 reference for optional clamped squared-ReLU epilogue.
pub(crate) fn ref_relu2(mut s: f32, relu2: bool, mid_bf16: bool, clamp_bits: u32) -> f32 {
    if !relu2 {
        return s;
    }
    if mid_bf16 {
        s = round_bf16(s);
    }
    if clamp_bits != 0 {
        let cap = f32::from_bits(clamp_bits);
        let scaled = (s * (1.0f32 / cap)).clamp(-8.0f32, 8.0f32);
        s = cap * scaled.tanh();
    }
    let r = s.max(0.0f32);
    r * r
}

/// Shape and option bundle for Rust MXFP4 reference evaluation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RefSpec {
    pub(crate) rows: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) count: usize,
    pub(crate) stride: usize,
    pub(crate) offset: usize,
    pub(crate) repeat: usize,
    pub(crate) first: usize,
    pub(crate) x_bf16: bool,
    pub(crate) y_bf16: bool,
    pub(crate) relu2: bool,
    pub(crate) mid_bf16: bool,
    pub(crate) clamp_bits: u32,
}

/// Exact f32 dot product for one MXFP4 weight row.
fn dot_mx4_row(x_row: &[f32], w_row: &[u8], x_bf16: bool) -> f32 {
    let blks = x_row.len() / 32;
    let mut acc = 0.0f32;
    for b in 0..blks {
        let blk = &w_row[b * 17..(b + 1) * 17];
        let sc = e8m0_decode(blk[0]);
        let mut sub = 0.0f32;
        for j in 0..32 {
            let byte = blk[1 + (j >> 1)];
            let nib = (byte >> ((j & 1) << 2)) & 0x0f;
            let xv = if x_bf16 {
                round_bf16(x_row[b * 32 + j])
            } else {
                x_row[b * 32 + j]
            };
            sub += e2m1_decode(nib) * xv;
        }
        acc += sc * sub;
    }
    acc
}

/// Exact Rust f32 reference for picked MXFP4 matmul + optional relu2.
pub(crate) fn ref_mx4_picked(x: &[f32], w: &[u8], ids: &[u32], spec: RefSpec) -> Vec<f32> {
    let row_bytes = (spec.k / 32) * 17;
    let mut out = vec![0.0f32; spec.rows * spec.n];
    for r in 0..spec.rows {
        let raw = ids[r] as usize;
        if raw < spec.first || raw - spec.first >= spec.count {
            continue;
        }
        let e = raw - spec.first;
        let x_row = &x[(r / spec.repeat) * spec.k..(r / spec.repeat + 1) * spec.k];
        for c in 0..spec.n {
            let w_off = (e * spec.stride + spec.offset + c) * row_bytes;
            let val = dot_mx4_row(x_row, &w[w_off..w_off + row_bytes], spec.x_bf16);
            let done = ref_relu2(val, spec.relu2, spec.mid_bf16, spec.clamp_bits);
            out[r * spec.n + c] = if spec.y_bf16 { round_bf16(done) } else { done };
        }
    }
    out
}

/// OpenCL C shim for compiling `.kernel` units on host CPU.
pub(crate) const CL_SHIM: &str = r#"
#define OV __attribute__((overloadable))
extern uint host_gid(uint d);
extern uint host_groups(void);
extern uint host_lid(void);
extern uint host_sg(void);
extern uint host_lane(void);
extern uint8 host_blk8(const uint *p);
extern void host_blk_us8(const ushort *p, ushort *out);
extern void host_bar(uint flags);
extern void host_dpas_bf16(const ushort *a, const uint *b, const float *c, float *out);
extern float host_tanhf(float x);
extern float host_fmaf(float a, float b, float c);
static inline uint get_group_id(uint d) { return host_gid(d); }
static inline uint get_num_groups(uint d) { (void)d; return host_groups(); }
static inline uint get_local_id(uint d) { (void)d; return host_lid(); }
static inline uint get_sub_group_id(void) { return host_sg(); }
static inline uint get_sub_group_local_id(void) { return host_lane(); }
static inline uint8 intel_sub_group_block_read8(const uint *p) { return host_blk8(p); }
static inline ushort8 intel_sub_group_block_read_us8(const ushort *p) {
    ushort t[8];
    host_blk_us8(p, t);
    return (ushort8)(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]);
}
static inline float8 intel_sub_group_bf16_bf16_matrix_mad_k16(short8 a, int8 b, float8 c) {
    ushort au[8] = {(ushort)a.s0, (ushort)a.s1, (ushort)a.s2, (ushort)a.s3,
                    (ushort)a.s4, (ushort)a.s5, (ushort)a.s6, (ushort)a.s7};
    uint bu[8] = {(uint)b.s0, (uint)b.s1, (uint)b.s2, (uint)b.s3,
                  (uint)b.s4, (uint)b.s5, (uint)b.s6, (uint)b.s7};
    float cf[8] = {c.s0, c.s1, c.s2, c.s3, c.s4, c.s5, c.s6, c.s7};
    float of[8];
    host_dpas_bf16(au, bu, cf, of);
    return (float8)(of[0], of[1], of[2], of[3], of[4], of[5], of[6], of[7]);
}
static inline void barrier(uint flags) { host_bar(flags); }
static inline uint atomic_inc(volatile uint *p) { uint o = *p; *p = o + 1u; return o; }
static inline float tanh(float x) { return host_tanhf(x); }
static inline float fma(float a, float b, float c) { return host_fmaf(a, b, c); }
static inline float fmax(float a, float b) { return a > b ? a : b; }
static inline float fmin(float a, float b) { return a < b ? a : b; }
static inline uint min(uint a, uint b) { return a < b ? a : b; }
static inline OV float2 vload2(size_t o, const float *p) {
    return (float2)(p[o * 2], p[o * 2 + 1]);
}
static inline OV ushort2 vload2(size_t o, const ushort *p) {
    return (ushort2)(p[o * 2], p[o * 2 + 1]);
}
static inline OV void vstore2(float2 v, size_t o, float *p) {
    p[o * 2] = v.x;
    p[o * 2 + 1] = v.y;
}
static inline OV void vstore2(ushort2 v, size_t o, ushort *p) {
    p[o * 2] = v.x;
    p[o * 2 + 1] = v.y;
}
static inline OV float4 vload4(size_t o, const float *p) {
    return (float4)(p[o * 4], p[o * 4 + 1], p[o * 4 + 2], p[o * 4 + 3]);
}
static inline OV ushort4 vload4(size_t o, const ushort *p) {
    return (ushort4)(p[o * 4], p[o * 4 + 1], p[o * 4 + 2], p[o * 4 + 3]);
}
static inline OV uint4 vload4(size_t o, const uint *p) {
    return (uint4)(p[o * 4], p[o * 4 + 1], p[o * 4 + 2], p[o * 4 + 3]);
}
#define __attribute__(x)
"#;

/// Cooperative C runtime executing OpenCL work-groups on host CPU.
pub(crate) const HOST_RT: &str = r#"
#define _XOPEN_SOURCE 700
#include <math.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ucontext.h>
typedef uint32_t uint;
typedef uint16_t ushort;
typedef uint8_t uchar;
typedef uint32_t uint8_v __attribute__((ext_vector_type(8)));
#ifndef MAX_T
#define MAX_T 256
#endif
#define STACK_SZ 16384
static ucontext_t g_ctx[MAX_T];
static jmp_buf g_sched_jb, g_jb[MAX_T];
static int g_fresh[MAX_T], g_state[MAX_T], g_dpas_tog[MAX_T];
static char g_stacks[MAX_T][STACK_SZ];
static uint g_tid, g_gid0, g_gid1, g_groups;
static ushort g_sg_a[MAX_T / 16][2][16][8];
static void (*g_fn)(void);
static float bf2f_h(ushort h) {
    uint u = (uint)h << 16u;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static void host_yield(void) {
    if (!_setjmp(g_jb[g_tid])) _longjmp(g_sched_jb, 1);
}
static void host_enter(int t) {
    if (_setjmp(g_sched_jb)) return;
    if (g_fresh[t]) { g_fresh[t] = 0; setcontext(&g_ctx[t]); }
    _longjmp(g_jb[t], 1);
}
uint host_gid(uint d) { return d == 0u ? g_gid0 : g_gid1; }
uint host_groups(void) { return g_groups; }
uint host_lid(void) { return g_tid; }
uint host_sg(void) { return g_tid >> 4u; }
uint host_lane(void) { return g_tid & 15u; }
uint8_v host_blk8(const uint *p) {
    uint l = g_tid & 15u;
    return (uint8_v){p[l], p[16+l], p[32+l], p[48+l], p[64+l], p[80+l], p[96+l], p[112+l]};
}
void host_blk_us8(const ushort *p, ushort *out) {
    uint l = g_tid & 15u;
    for (int i = 0; i < 8; i++) out[i] = p[i * 16 + l];
}
void host_bar(uint f) { (void)f; g_state[g_tid] = 2; host_yield(); }
// Infinities and NaNs in any order.
static float host_plain(float c, const ushort *x, const ushort *w) {
    double all = c;
    for (int i = 0; i < 16; i++) all += (double)bf2f_h(x[i]) * bf2f_h(w[i]);
    return (float)all;
}
// A matrix call as the chip adds, see `Unit::Grid`.
static float host_call(float c, const ushort *x, const ushort *w) {
    int top = -1000;
    long a = 0;
    for (int g = 0; g < 16; g += 4) {
        int e[4], old = top;
        long m[4];
        for (int i = 0; i < 4; i++) {
            ushort u = x[g + i], v = w[g + i];
            int p = (u >> 7) & 255, q = (v >> 7) & 255;
            if (p == 255 || q == 255) return host_plain(c, x, w);
            m[i] = (long)((u & 127) | (p ? 128 : 0)) * ((v & 127) | (q ? 128 : 0));
            m[i] = (u ^ v) >> 15 ? -m[i] : m[i];
            e[i] = (p ? p : 1) + (q ? q : 1) - 254;
            if (m[i] && e[i] > top) top = e[i];
        }
        a >>= top - old > 63 ? 63 : top - old;
        for (int i = 0; i < 4; i++) {
            int up = e[i] - top + 13;
            if (m[i]) a += up >= 0 ? m[i] * (1L << up) : m[i] >> (up < -63 ? 63 : -up);
        }
    }
    if (top == -1000) return c;
    double sum = ldexp((double)a, top - 27), all = sum + c, part = all - sum;
    double rest = (sum - (all - part)) + (c - part);
    long bits;
    memcpy(&bits, &all, 8);
    // An odd last bit keeps what the first sum lost.
    if (rest != 0.0 && !(bits & 1)) bits += (rest > 0.0) == (all > 0.0) ? 1 : -1;
    memcpy(&all, &bits, 8);
    return (float)all;
}
void host_dpas_bf16(const ushort *a, const uint *b, const float *c, float *out) {
    uint s = g_tid >> 4u, l = g_tid & 15u;
    int bk = g_dpas_tog[g_tid];
    g_dpas_tog[g_tid] = bk ^ 1;
    for (int r = 0; r < 8; r++) g_sg_a[s][bk][l][r] = a[r];
    g_state[g_tid] = 1;
    host_yield();
    for (int r = 0; r < 8; r++) {
        ushort x[16], w[16];
        for (int i = 0; i < 16; i++) {
            x[i] = g_sg_a[s][bk][i][r];
            w[i] = (ushort)(b[i / 2] >> (i % 2 * 16));
        }
        out[r] = host_call(c[r], x, w);
    }
}
float host_tanhf(float x) { return tanhf(x); }
float host_fmaf(float a, float b, float c) { return fmaf(a, b, c); }
static void tramp(void) {
    g_fn();
    g_state[g_tid] = 3;
    _longjmp(g_sched_jb, 1);
}
static void run_grid(uint g0, uint g1, int nt, void (*fn)(void)) {
    g_fn = fn;
    g_groups = g0;
    for (uint y = 0; y < g1; y++) {
        for (uint x = 0; x < g0; x++) {
            g_gid0 = x;
            g_gid1 = y;
            for (int t = 0; t < nt; t++) {
                getcontext(&g_ctx[t]);
                g_ctx[t].uc_stack.ss_sp = g_stacks[t];
                g_ctx[t].uc_stack.ss_size = STACK_SZ;
                g_ctx[t].uc_link = NULL;
                makecontext(&g_ctx[t], tramp, 0);
                g_fresh[t] = 1;
                g_state[t] = 0;
                g_dpas_tog[t] = 0;
            }
            for (;;) {
                int ran = 0;
                for (int t = 0; t < nt; t++) {
                    if (g_state[t] == 0) { g_tid = (uint)t; host_enter(t); ran = 1; }
                }
                if (ran) continue;
                int sg_w = 0, bar_w = 0, live = 0;
                for (int t = 0; t < nt; t++) {
                    if (g_state[t] == 1) sg_w = 1;
                    if (g_state[t] == 2) bar_w = 1;
                    if (g_state[t] != 3) live = 1;
                }
                if (!live) break;
                if (sg_w) {
                    for (int t = 0; t < nt; t++) if (g_state[t] == 1) g_state[t] = 0;
                } else if (bar_w) {
                    for (int t = 0; t < nt; t++) if (g_state[t] == 2) g_state[t] = 0;
                } else {
                    exit(2);
                }
            }
        }
    }
}
"#;

/// Compiles OpenCL units and runs the C driver on CPU.
pub(crate) fn run_host_cl(tag: &str, units: &[(&str, String)], driver: &str) {
    if Command::new("clang").arg("--version").output().is_err() {
        eprintln!("clang unavailable, skipping host parity {tag}");
        return;
    }
    let dir = Path::new("/tmp").join(format!("tessera-relu2-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    let run_cc = |cmd: &mut Command, what: &str| {
        let out = cmd.output().expect("run clang");
        assert!(
            out.status.success(),
            "{what}:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    };
    let flags = ["-O2", "-fno-fast-math", "-ffp-contract=off"];
    let front = ["-x", "cl", "-cl-std=CL2.0", "-S", "-emit-llvm"];
    let mut objs = Vec::with_capacity(units.len());
    for (name, text) in units {
        let (cl, ll, obj) = (
            dir.join(format!("{name}.cl")),
            dir.join(format!("{name}.ll")),
            dir.join(format!("{name}.o")),
        );
        std::fs::write(&cl, text).expect("write cl");
        let mut c = Command::new("clang");
        c.args(front).args(flags).arg(&cl).arg("-o").arg(&ll);
        run_cc(&mut c, &format!("clang {name}"));
        let ir = std::fs::read_to_string(&ll).expect("read ll");
        std::fs::write(&ll, ir.replace("spir_kernel ", "")).expect("rewrite ll");
        let mut c = Command::new("clang");
        c.args(flags).arg("-c").arg(&ll).arg("-o").arg(&obj);
        run_cc(&mut c, &format!("clang {name}.ll"));
        objs.push(obj);
    }
    let (drv, exe) = (dir.join("driver.c"), dir.join("runner"));
    std::fs::write(&drv, driver).expect("write driver");
    let mut c = Command::new("clang");
    c.args(flags)
        .arg(&drv)
        .args(&objs)
        .args(["-lm", "-o"])
        .arg(&exe);
    run_cc(&mut c, "link host parity");
    let run = Command::new(&exe).output().expect("run host parity");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        run.status.success(),
        "{tag} host parity failed:\n{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
}
