//! Shared Intel Xe2 test utilities, references, and host OpenCL runner.

pub mod audit;
pub mod audit_ops;
pub mod clamped_relu2;
pub mod norm_slice;
pub mod route;
pub mod route_row;
pub mod wide_residual;
pub mod wide_row;

use std::path::Path;
use std::process::Command;

use tessera_gpukit::platform::{Asked, Platform};
use tessera_lower::{Backend, Limits, Pick, Settings};

/// Settings selecting the Intel GPU backend for card tests.
pub fn intel_settings() -> Settings {
    Settings {
        backend: Pick::Gpu(Backend::Intel),
        ..Settings::default()
    }
}

/// Builds a synthetic Intel Xe2 platform for `chip`.
pub(crate) fn xe2_platform(chip: &str) -> Platform {
    let lim = Limits {
        lanes: 32,
        group_bytes: 64 * 1024,
        ..Limits::assumed()
    };
    let name = if chip == "0xe223" {
        "Intel(R) Arc(TM) Pro B70 Graphics".into()
    } else {
        format!("Intel Xe2 ({chip})")
    };
    Platform::new(Asked {
        arch: chip.into(),
        backend: "intel",
        bandwidth: 608e9,
        driver: String::new(),
        integrated: false,
        limits: lim,
        memory: 30 << 30,
        name,
        units: 32,
    })
}

/// Synthetic Intel Arc Pro B70 (`0xe223`) platform.
pub(crate) fn b70_platform() -> Platform {
    xe2_platform("0xe223")
}

/// Synthetic non-B70 Xe2 platform for negative lowering gates.
pub(crate) fn other_platform() -> Platform {
    xe2_platform("0xe20b")
}

/// Parses unsigned integer fields following `key` in `.ze_info`.
pub(crate) fn ze_fields(info: &str, key: &str) -> Vec<usize> {
    let mut vals = Vec::new();
    for line in info.lines() {
        let Some((_, rest)) = line.split_once(key) else {
            continue;
        };
        let trimmed = rest.trim_start();
        let end = trimmed
            .bytes()
            .position(|b| !b.is_ascii_digit())
            .unwrap_or(trimmed.len());
        if let Ok(parsed) = trimmed[..end].parse::<usize>() {
            vals.push(parsed);
        }
    }
    vals
}

/// Compiles OpenCL text for `0xe223` and enforces zero-spill limits.
pub(crate) fn check_ze_limits(src_text: &str, tag: &str) {
    let root = Path::new("/tmp").join(format!("tessera-ik-ze-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let out_dir = root.join("bin");
    std::fs::create_dir_all(&out_dir).expect("create ze temp dir");
    let cl_file = root.join("unit.cl");
    std::fs::write(&cl_file, src_text).expect("write opencl unit");
    let Ok(proc_out) = Command::new("ocloc")
        .args(["compile", "-file"])
        .arg(&cl_file)
        .args(["-device", "0xe223", "-out_dir"])
        .arg(&out_dir)
        .args(["-options", ""])
        .output()
    else {
        let _ = std::fs::remove_dir_all(&root);
        eprintln!("ocloc unavailable, skipping ze gate for {tag}");
        return;
    };
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&proc_out.stdout),
        String::from_utf8_lossy(&proc_out.stderr)
    );
    assert!(
        proc_out.status.success() && !combined.contains("Build failed"),
        "{tag}: ocloc build failed:\n{combined}"
    );
    for line in combined.lines() {
        assert!(
            !line.contains("warning:") && !line.contains("error:"),
            "{tag}: unexpected ocloc diagnostic:\n{combined}"
        );
    }
    let bin = std::fs::read_dir(&out_dir)
        .expect("read ocloc output dir")
        .flatten()
        .map(|entry| entry.path())
        .find(|p| p.extension().is_some_and(|ext| ext == "bin"))
        .unwrap_or_else(|| panic!("{tag}: ocloc produced no .bin:\n{combined}"));
    if let Ok(elf) = Command::new("readelf")
        .args(["-p", ".ze_info"])
        .arg(&bin)
        .output()
    {
        let meta = String::from_utf8_lossy(&elf.stdout);
        let grfs = ze_fields(&meta, "grf_count:");
        let slms = ze_fields(&meta, "slm_size:");
        let spills = ze_fields(&meta, "spill_size:");
        let spill_mem = ze_fields(&meta, "spill_mem_size:");
        assert!(!grfs.is_empty(), "{tag}: missing grf_count in .ze_info");
        assert!(
            grfs.iter().all(|&g| g <= 128),
            "{tag}: grf_count {grfs:?} > 128"
        );
        assert!(
            slms.iter().all(|&s| s <= 65_536),
            "{tag}: slm_size {slms:?} > 65536"
        );
        assert!(
            spills.iter().all(|&s| s == 0) && spill_mem.iter().all(|&s| s == 0),
            "{tag}: register spill detected {spills:?} {spill_mem:?}"
        );
        assert!(
            !meta.to_lowercase().contains("scratch"),
            "{tag}: scratch reported in .ze_info:\n{meta}"
        );
        // The driver walks every allocation for such a kernel.
        let untraced = ze_fields(&meta, "indirect_stateless_count:");
        assert!(
            untraced.iter().all(|&n| n == 0),
            "{tag}: {untraced:?} accesses past the arguments"
        );
    }
    if let Ok(sec) = Command::new("readelf").args(["-S"]).arg(&bin).output() {
        assert!(
            !String::from_utf8_lossy(&sec.stdout)
                .to_lowercase()
                .contains("scratch"),
            "{tag}: scratch section present in binary"
        );
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// Round-to-nearest-even f32 to BF16 bit representation.
pub fn f2bf(val: f32) -> u16 {
    let bits = val.to_bits();
    let rnd = bits.wrapping_add(0x7fff).wrapping_add((bits >> 16) & 1);
    (rnd >> 16) as u16
}

/// Widens BF16 bits to f32.
pub(crate) fn bf2f(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Rounds one f32 value through BF16 precision.
pub fn round_bf16(val: f32) -> f32 {
    bf2f(f2bf(val))
}

/// Rounds every f32 element of `vals` through BF16 precision.
pub fn round_bf16_vec(vals: &[f32]) -> Vec<f32> {
    vals.iter().map(|&v| round_bf16(v)).collect()
}

/// Exact f32 logistic sigmoid.
pub(crate) fn sigmoid_f32(val: f32) -> f32 {
    1.0f32 / (1.0f32 + (-val).exp())
}

/// Configuration for exact Rust MoE router reference evaluation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RouteRefSpec {
    pub(crate) rows: usize,
    pub(crate) width: usize,
    pub(crate) k: usize,
    pub(crate) route_scale: f32,
    pub(crate) in_bf16: bool,
    pub(crate) out_bf16: bool,
}

/// Reference output of MoE top-k routing.
#[derive(Clone, Debug)]
pub(crate) struct RouteRefOut {
    pub(crate) ids: Vec<u32>,
    pub(crate) gates: Vec<f32>,
}

/// Exact Rust f32 reference for MoE routing with tie-break.
pub(crate) fn ref_route(logits: &[f32], bias: &[f32], spec: RouteRefSpec) -> RouteRefOut {
    let mut ids = Vec::with_capacity(spec.rows * spec.k);
    let mut gates = Vec::with_capacity(spec.rows * spec.k);
    let stored = |v: f32, bf16: bool| if bf16 { round_bf16(v) } else { v };
    for row in logits.chunks(spec.width) {
        let score = |&v: &f32| sigmoid_f32(stored(v, spec.in_bf16));
        let scores: Vec<f32> = row.iter().map(score).collect();
        let keys: Vec<f32> = scores.iter().zip(bias).map(|(s, b)| s + b).collect();
        let mut order: Vec<usize> = (0..spec.width).collect();
        // The sort is stable: the lower expert wins a tie.
        order.sort_by(|&a, &b| keys[b].total_cmp(&keys[a]));
        let picks = &order[..spec.k];
        let sum: f32 = picks.iter().map(|&i| scores[i]).sum();
        let inv = if sum != 0.0 { 1.0f32 / sum } else { 0.0f32 };
        ids.extend(picks.iter().map(|&i| i as u32));
        let gate = |&i: &usize| stored(scores[i] * inv * spec.route_scale, spec.out_bf16);
        gates.extend(picks.iter().map(gate));
    }
    RouteRefOut { ids, gates }
}

/// Options for standalone clamped squared-ReLU reference evaluation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ClampedSpec {
    pub(crate) cap: f32,
    pub(crate) x_bf16: bool,
    pub(crate) y_bf16: bool,
}

/// Exact Rust f32 reference for clamped squared-ReLU activation.
pub(crate) fn ref_clamped_relu2(x: &[f32], spec: ClampedSpec) -> Vec<f32> {
    let inv = 1.0f32 / spec.cap;
    x.iter()
        .map(|&raw| {
            let v = if spec.x_bf16 { round_bf16(raw) } else { raw };
            let s = spec.cap * (v * inv).tanh();
            let r = s.max(0.0f32);
            let y = r * r;
            if spec.y_bf16 { round_bf16(y) } else { y }
        })
        .collect()
}

/// OpenCL C shim declarations for CPU host compilation.
pub(crate) const CL_SHIM: &str = r#"
#define IK_OV __attribute__((overloadable))
#ifndef CLK_LOCAL_MEM_FENCE
#define CLK_LOCAL_MEM_FENCE 1u
#endif
extern uint ik_host_gid(uint dim);
extern uint ik_host_lid(void);
extern uint ik_host_lsz(void);
extern uint ik_host_sg(void);
extern uint ik_host_lane(void);
extern float ik_host_sg_sum(float v);
extern float ik_host_sg_max(float v);
extern uint ik_host_sg_min_u(uint v);
extern uint ik_host_lanes(void);
extern float ik_host_sg_shfl_f(float v, uint lane);
extern uint ik_host_sg_shfl_u(uint v, uint lane);
extern void ik_host_sg_bar(void);
extern void ik_host_bar(uint flags);
extern float ik_host_expf(float x);
extern float ik_host_tanhf(float x);
extern float ik_host_sqrtf(float x);
extern float ik_host_fmaf(float a, float b, float c);
static inline uint get_group_id(uint d) { return ik_host_gid(d); }
static inline uint get_local_id(uint d) { (void)d; return ik_host_lid(); }
static inline uint get_local_size(uint d) { (void)d; return ik_host_lsz(); }
static inline uint get_global_id(uint d) { return ik_host_gid(d) * ik_host_lsz() + ik_host_lid(); }
static inline uint get_sub_group_id(void) { return ik_host_sg(); }
static inline uint get_sub_group_local_id(void) { return ik_host_lane(); }
static inline float sub_group_reduce_add(float v) { return ik_host_sg_sum(v); }
static inline IK_OV float sub_group_reduce_max(float v) { return ik_host_sg_max(v); }
static inline IK_OV int sub_group_reduce_max(int v) {
    return (int)(~ik_host_sg_min_u(~((uint)v ^ 0x80000000u)) ^ 0x80000000u);
}
static inline uint sub_group_reduce_min(uint v) { return ik_host_sg_min_u(v); }
static inline IK_OV float sub_group_shuffle(float v, uint l) { return ik_host_sg_shfl_f(v, l); }
static inline IK_OV uint sub_group_shuffle(uint v, uint l) { return ik_host_sg_shfl_u(v, l); }
static inline IK_OV float sub_group_broadcast(float v, uint l) { return ik_host_sg_shfl_f(v, l); }
static inline IK_OV uint sub_group_broadcast(uint v, uint l) { return ik_host_sg_shfl_u(v, l); }
static inline void sub_group_barrier(uint f) { (void)f; ik_host_sg_bar(); }
static inline void barrier(uint f) { ik_host_bar(f); }
static inline float exp(float x) { return ik_host_expf(x); }
static inline float tanh(float x) { return ik_host_tanhf(x); }
static inline float sqrt(float x) { return ik_host_sqrtf(x); }
static inline float rsqrt(float x) { return 1.0f / ik_host_sqrtf(x); }
static inline float fma(float a, float b, float c) { return ik_host_fmaf(a, b, c); }
static inline float fmax(float a, float b) { return a > b ? a : b; }
static inline float fmin(float a, float b) { return a < b ? a : b; }
static inline uint min(uint a, uint b) { return a < b ? a : b; }
static inline IK_OV uint max(uint a, uint b) { return a > b ? a : b; }
static inline IK_OV int max(int a, int b) { return a > b ? a : b; }
static inline uint4 intel_sub_group_block_read4(const uint *p) {
    uint n = ik_host_lanes(), l = ik_host_lane();
    return (uint4)(p[l], p[n + l], p[2 * n + l], p[3 * n + l]);
}
static inline ushort4 intel_sub_group_block_read_us4(const ushort *p) {
    uint n = ik_host_lanes(), l = ik_host_lane();
    return (ushort4)(p[l], p[n + l], p[2 * n + l], p[3 * n + l]);
}
static inline ulong intel_sub_group_block_read_ul(const ulong *p) { return p[ik_host_lane()]; }
static inline void intel_sub_group_block_write_ul(ulong *p, ulong v) { p[ik_host_lane()] = v; }
static inline ulong bitselect(ulong a, ulong b, ulong c) { return (a & ~c) | (b & c); }
static inline IK_OV float4 vload4(size_t o, const float *p) {
    size_t i = o * 4;
    return (float4)(p[i], p[i + 1], p[i + 2], p[i + 3]);
}
static inline IK_OV ushort4 vload4(size_t o, const ushort *p) {
    size_t i = o * 4;
    return (ushort4)(p[i], p[i + 1], p[i + 2], p[i + 3]);
}
static inline IK_OV void vstore4(float4 v, size_t o, float *p) {
    size_t i = o * 4;
    p[i] = v.s0; p[i + 1] = v.s1; p[i + 2] = v.s2; p[i + 3] = v.s3;
}
static inline IK_OV void vstore4(ushort4 v, size_t o, ushort *p) {
    size_t i = o * 4;
    p[i] = v.s0; p[i + 1] = v.s1; p[i + 2] = v.s2; p[i + 3] = v.s3;
}
#define __attribute__(x)
"#;

/// Cooperative C runtime for work-groups of `ik_lanes` wide subgroups.
pub(crate) const HOST_RT: &str = r#"
#define _XOPEN_SOURCE 700
#include <float.h>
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
#define IK_MAX_T 256
#define IK_STACK 16384
static ucontext_t ik_ctx[IK_MAX_T];
static jmp_buf ik_sched, ik_jb[IK_MAX_T];
static int ik_new[IK_MAX_T], ik_st[IK_MAX_T], ik_ftog[IK_MAX_T], ik_utog[IK_MAX_T];
static char ik_stk[IK_MAX_T][IK_STACK];
static uint ik_tid, ik_lsz, ik_gx, ik_gy, ik_lanes = 16u;
static float ik_sg_f[16][2][32];
static uint ik_sg_u[16][2][32];
static void (*ik_entry)(void);
static void ik_yield(void) {
    if (!_setjmp(ik_jb[ik_tid])) _longjmp(ik_sched, 1);
}
static void ik_resume(int t) {
    if (_setjmp(ik_sched)) return;
    if (ik_new[t]) { ik_new[t] = 0; setcontext(&ik_ctx[t]); }
    _longjmp(ik_jb[t], 1);
}
uint ik_host_gid(uint d) { return d == 0u ? ik_gx : ik_gy; }
uint ik_host_lid(void) { return ik_tid; }
uint ik_host_lsz(void) { return ik_lsz; }
uint ik_host_lanes(void) { return ik_lanes; }
uint ik_host_sg(void) { return ik_tid / ik_lanes; }
uint ik_host_lane(void) { return ik_tid % ik_lanes; }
float ik_host_sg_sum(float v) {
    uint s = ik_tid / ik_lanes, l = ik_tid % ik_lanes;
    int bk = ik_ftog[ik_tid];
    ik_ftog[ik_tid] = bk ^ 1;
    ik_sg_f[s][bk][l] = v;
    ik_st[ik_tid] = 1;
    ik_yield();
    float sum = 0.0f;
    for (uint i = 0; i < ik_lanes; i++) sum += ik_sg_f[s][bk][i];
    return sum;
}
float ik_host_sg_max(float v) {
    uint s = ik_tid / ik_lanes, l = ik_tid % ik_lanes;
    int bk = ik_ftog[ik_tid];
    ik_ftog[ik_tid] = bk ^ 1;
    ik_sg_f[s][bk][l] = v;
    ik_st[ik_tid] = 1;
    ik_yield();
    float mx = ik_sg_f[s][bk][0];
    for (uint i = 1; i < ik_lanes; i++) {
        if (ik_sg_f[s][bk][i] > mx) mx = ik_sg_f[s][bk][i];
    }
    return mx;
}
float ik_host_sg_shfl_f(float v, uint idx) {
    uint s = ik_tid / ik_lanes, l = ik_tid % ik_lanes;
    int bk = ik_ftog[ik_tid];
    ik_ftog[ik_tid] = bk ^ 1;
    ik_sg_f[s][bk][l] = v;
    ik_st[ik_tid] = 1;
    ik_yield();
    return ik_sg_f[s][bk][idx % ik_lanes];
}
uint ik_host_sg_shfl_u(uint v, uint idx) {
    uint s = ik_tid / ik_lanes, l = ik_tid % ik_lanes;
    int bk = ik_utog[ik_tid];
    ik_utog[ik_tid] = bk ^ 1;
    ik_sg_u[s][bk][l] = v;
    ik_st[ik_tid] = 1;
    ik_yield();
    return ik_sg_u[s][bk][idx % ik_lanes];
}
uint ik_host_sg_min_u(uint v) {
    uint s = ik_tid / ik_lanes, l = ik_tid % ik_lanes;
    int bk = ik_utog[ik_tid];
    ik_utog[ik_tid] = bk ^ 1;
    ik_sg_u[s][bk][l] = v;
    ik_st[ik_tid] = 1;
    ik_yield();
    for (uint i = 0; i < ik_lanes; i++) {
        if (ik_sg_u[s][bk][i] < v) v = ik_sg_u[s][bk][i];
    }
    return v;
}
void ik_host_sg_bar(void) { ik_st[ik_tid] = 1; ik_yield(); }
void ik_host_bar(uint f) { (void)f; ik_st[ik_tid] = 2; ik_yield(); }
float ik_host_expf(float x) { return expf(x); }
float ik_host_tanhf(float x) { return tanhf(x); }
float ik_host_sqrtf(float x) { return sqrtf(x); }
float ik_host_fmaf(float a, float b, float c) { return fmaf(a, b, c); }
static void ik_tramp(void) {
    ik_entry();
    ik_st[ik_tid] = 3;
    _longjmp(ik_sched, 1);
}
static void run_grid(uint g0, uint g1, int nt, void (*fn)(void)) {
    ik_entry = fn;
    ik_lsz = (uint)nt;
    for (uint y = 0; y < g1; y++) {
        for (uint x = 0; x < g0; x++) {
            ik_gx = x;
            ik_gy = y;
            for (int t = 0; t < nt; t++) {
                getcontext(&ik_ctx[t]);
                ik_ctx[t].uc_stack.ss_sp = ik_stk[t];
                ik_ctx[t].uc_stack.ss_size = IK_STACK;
                ik_ctx[t].uc_link = NULL;
                makecontext(&ik_ctx[t], ik_tramp, 0);
                ik_new[t] = 1;
                ik_st[t] = 0;
                ik_ftog[t] = 0;
                ik_utog[t] = 0;
            }
            for (;;) {
                int progressed = 0;
                for (int t = 0; t < nt; t++) {
                    if (ik_st[t] == 0) { ik_tid = (uint)t; ik_resume(t); progressed = 1; }
                }
                if (progressed) continue;
                int wait_sg = 0, wait_wg = 0, alive = 0;
                for (int t = 0; t < nt; t++) {
                    if (ik_st[t] == 1) wait_sg = 1;
                    if (ik_st[t] == 2) wait_wg = 1;
                    if (ik_st[t] != 3) alive = 1;
                }
                if (!alive) break;
                int wake = wait_sg ? 1 : (wait_wg ? 2 : 0);
                if (!wake) exit(2);
                for (int t = 0; t < nt; t++) if (ik_st[t] == wake) ik_st[t] = 0;
            }
        }
    }
}
"#;

/// Compiles OpenCL units with clang and executes the C driver.
pub(crate) fn run_host_cl(tag: &str, units: &[(&str, String)], driver_src: &str) {
    if Command::new("clang").arg("--version").output().is_err() {
        eprintln!("clang unavailable, skipping host parity {tag}");
        return;
    }
    let work = Path::new("/tmp").join(format!("tessera-ik-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).expect("create host temp dir");
    let cc_flags = ["-O2", "-fno-fast-math", "-ffp-contract=off"];
    let cl_front = ["-x", "cl", "-cl-std=CL2.0", "-S", "-emit-llvm"];
    let mut objs = Vec::with_capacity(units.len());
    for (stem, src) in units {
        let cl = work.join(format!("{stem}.cl"));
        let ll = work.join(format!("{stem}.ll"));
        let obj = work.join(format!("{stem}.o"));
        std::fs::write(&cl, src).expect("write cl unit");
        let emit = Command::new("clang")
            .args(cl_front)
            .args(cc_flags)
            .arg(&cl)
            .arg("-o")
            .arg(&ll)
            .output()
            .expect("invoke clang frontend");
        assert!(
            emit.status.success(),
            "{tag}: clang {stem}.cl failed:\n{}",
            String::from_utf8_lossy(&emit.stderr)
        );
        let ir = std::fs::read_to_string(&ll).expect("read llvm ir");
        std::fs::write(&ll, ir.replace("spir_kernel ", "")).expect("strip spir_kernel");
        let comp = Command::new("clang")
            .args(cc_flags)
            .arg("-c")
            .arg(&ll)
            .arg("-o")
            .arg(&obj)
            .output()
            .expect("compile llvm ir");
        assert!(
            comp.status.success(),
            "{tag}: clang {stem}.ll failed:\n{}",
            String::from_utf8_lossy(&comp.stderr)
        );
        objs.push(obj);
    }
    let drv = work.join("driver.c");
    let exe = work.join("host_bin");
    std::fs::write(&drv, driver_src).expect("write c driver");
    let link = Command::new("clang")
        .args(cc_flags)
        .arg(&drv)
        .args(&objs)
        .args(["-lm", "-o"])
        .arg(&exe)
        .output()
        .expect("link host driver");
    assert!(
        link.status.success(),
        "{tag}: link failed:\n{}",
        String::from_utf8_lossy(&link.stderr)
    );
    let exec = Command::new(&exe).output().expect("execute host runner");
    let _ = std::fs::remove_dir_all(&work);
    assert!(
        exec.status.success(),
        "{tag}: host parity failed:\n{}{}",
        String::from_utf8_lossy(&exec.stdout),
        String::from_utf8_lossy(&exec.stderr)
    );
}
